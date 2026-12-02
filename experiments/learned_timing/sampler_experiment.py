"""Paired timing interventions and end-to-end evaluation for the K562 benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dfm.alphabet import MASK_ID
from dfm.data import build_splits_with_manifest, load_table
from dfm.fbd import load_classifier
from dfm.guided_sampler import _motif_step_update, constant_policy
from dfm.model import CNNDenoiser
from dfm.motif import default_tal1_motif, evaluate_motif, motif_matches
from dfm.path import reveal_probability, time_grid

BASELINE = constant_policy(0.0)
SHARED = constant_policy(1.0)
STEPS = 16
GUIDANCE = 20_000.0
INTERVENTION_STEPS = (2, 5, 8, 11, 14)
GROUPS = {
    "train": (101, 102, 103, 104, 105, 106),
    "validation": (201, 202, 203),
    "test": (301, 302, 303),
    "feedback": (401, 402, 403, 404),
}


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def rng(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def confidence_bin(residual):
    weight = GUIDANCE * residual / (1 + GUIDANCE * residual)
    return (10 * weight).long().clamp(0, 9)


def checkpoint_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Replay:
    def __init__(self, checkpoint, device, batch_size):
        blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
        keys = ("embed_dim", "hidden_dim", "kernel_size", "dilations", "time_scale", "center_logits")
        self.model = CNNDenoiser(**{key: blob["hyper_parameters"][key] for key in keys})
        self.model.load_state_dict({k.removeprefix("model."): v for k, v in blob["state_dict"].items()})
        self.model.eval().requires_grad_(False).to(device)
        self.device = device
        self.batch_size = batch_size
        self.spec = default_tal1_motif()
        self.positions = torch.tensor(self.spec.positions, dtype=torch.long)
        self.target = torch.tensor(self.spec.target_ids, dtype=torch.long)
        self.first = torch.arange(len(self.spec.half1))
        self.second = torch.arange(len(self.first), len(self.positions))
        self.grid = time_grid(STEPS)

    def predict(self, x, k):
        batches = [self.model(batch.to(self.device), float(self.grid[k])).softmax(-1).cpu()
                   for batch in x.split(self.batch_size)]
        return torch.cat(batches)

    def step(self, x, p, k, policy, generator):
        return _motif_step_update(
            x=x, probs=p, t_k=float(self.grid[k]),
            d_k=float(reveal_probability(self.grid[k], self.grid[k + 1])),
            is_final_step=k == STEPS - 1, motif_pos=self.positions,
            half1_local=self.first, half2_local=self.second, target_ids=self.target,
            gamma=GUIDANCE, timing="shared", value="joint", policy=policy, generator=generator,
        )

    def resolved(self, x):
        motif = x[:, self.positions]
        masked = motif == MASK_ID
        mismatch = ~(masked | (motif == self.target)).all(1)
        return mismatch | ~masked.any(1)

    def rollout_pair(self, x, p, k, replicates, generator):
        x = x.repeat_interleave(replicates, dim=0)
        p = p.repeat_interleave(replicates, dim=0)
        common_randomness = generator.get_state()
        left, _ = self.step(x, p, k, BASELINE, generator)
        generator.set_state(common_randomness)
        right, _ = self.step(x, p, k, SHARED, generator)
        initially_diverged = (left != right).any(1)

        for j in range(k + 1, STEPS):
            active = ~(self.resolved(left) & self.resolved(right))
            if not active.any():
                break
            a, b = left[active], right[active]
            same = (a == b).all(1)
            p_a = self.predict(a, j)
            p_b = p_a.clone()
            if (~same).any():
                p_b[~same] = self.predict(b[~same], j)
            common_randomness = generator.get_state()
            left[active], _ = self.step(a, p_a, j, BASELINE, generator)
            generator.set_state(common_randomness)
            right[active], _ = self.step(b, p_b, j, BASELINE, generator)

        a = (left[:, self.positions] == self.target).all(1).reshape(-1, replicates)
        b = (right[:, self.positions] == self.target).all(1).reshape_as(a)
        return {
            "independent_hits": a.sum(1).tolist(),
            "shared_hits": b.sum(1).tolist(),
            "independent_only": (a & ~b).sum(1).tolist(),
            "shared_only": (b & ~a).sum(1).tolist(),
            "diverged_at_intervention": initially_diverged.reshape_as(a).sum(1).tolist(),
        }

    def capture(self, seed, count, states_per_step, behavior):
        generator, selection_rng = rng(seed), rng(100_000 + seed)
        x = torch.full((count, self.spec.seq_length), MASK_ID, dtype=torch.long)
        snapshots = []
        for k in range(STEPS - 1):
            p = self.predict(x, k)

            def record(t, m1, m2, r):
                if k in INTERVENTION_STEPS:
                    eligible = ((m1 + m2 >= 2) & (r > 0)).nonzero().flatten()
                    indices = eligible[torch.randperm(len(eligible), generator=selection_rng)[:states_per_step]]
                    features = torch.stack((m1[indices], m2[indices], confidence_bin(r[indices])), dim=1)
                    if len(indices):
                        snapshots.append((k, features.tolist(), x[indices], p[indices]))
                return behavior(t, m1, m2, r)

            x, _ = self.step(x, p, k, record, generator)
        return snapshots

    def generate(self, seed, count, policy):
        generator = rng(seed)
        x = torch.full((count, self.spec.seq_length), MASK_ID, dtype=torch.long)
        shared_branches = 0
        for k in range(STEPS):
            x, info = self.step(x, self.predict(x, k), k, policy, generator)
            shared_branches += int(info["use_shared"].sum())
        assert not (x == MASK_ID).any()
        return x.to(torch.int8).numpy(), shared_branches


def load_policy(path):
    if path is None:
        return BASELINE, False
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    table = torch.zeros((STEPS, 4, 5, 10), dtype=torch.float64)
    for row in cells:
        if row["shared"]:
            table[row["step"], row["left"], row["right"], row["confidence_bin"]] = 1.0

    def policy(t, m1, m2, r):
        return table[round(t * STEPS), m1, m2, confidence_bin(r)]

    return policy, bool(table.any())


def collect(args, replay, metadata):
    behavior, _ = load_policy(args.policy)
    config = {**metadata, "states_per_step": args.states_per_step, "prefix_count": args.samples,
              "replicates": args.replicates, "group": args.group,
              "behavior_sha256": checkpoint_sha256(args.policy) if args.policy else None,
              "continuation": "rho=0", "intervention_steps": INTERVENTION_STEPS}
    config = json.loads(json.dumps(config))
    result = {"config": config, "completed_seeds": [], "rows": []}
    if args.out.exists():
        result = json.loads(args.out.read_text(encoding="utf-8"))
        if result["config"] != config:
            raise ValueError("Existing output has a different configuration; choose a fresh output path.")

    for seed in GROUPS[args.group]:
        if seed in result["completed_seeds"]:
            continue
        snapshots = replay.capture(seed, args.samples, args.states_per_step, behavior)
        for k, features, states, probabilities in snapshots:
            counts = replay.rollout_pair(states, probabilities, k, args.replicates, rng(1_000_000 + seed * STEPS + k))
            for i, (left, right, confidence) in enumerate(features):
                result["rows"].append({
                    "seed": seed, "step": k, "left": left, "right": right, "confidence_bin": confidence,
                    "replicates": args.replicates, **{name: values[i] for name, values in counts.items()},
                })
        result["completed_seeds"].append(seed)
        save_json(args.out, result)
        print(f"{args.group} seed {seed} completed, {len(result['rows'])} states total", flush=True)


def evaluate(args, replay, metadata):
    raw = ROOT / "data/raw/dhs.txt"
    splits, manifest = build_splits_with_manifest(load_table(raw), raw_path=raw)
    classifier, _ = load_classifier(ROOT / "checkpoints/fbd_classifier.pt", device="cpu")
    policy, has_shared = load_policy(args.policy)
    rows, all_deltas = [], []
    for seed in args.seeds:
        independent, _ = replay.generate(seed, args.samples, BASELINE)
        learned, shared = replay.generate(seed, args.samples, policy) if has_shared else (independent, 0)
        row = {"seed": seed, "shared_branches": shared}
        hits = []
        for name, generated in [("independent_timing", independent), ("learned_timing", learned)]:
            report = evaluate_motif(generated, splits[args.split], replay.spec, train=splits["train"],
                                    fbd_model=classifier, device="cpu", kmer_sizes=(4,), seed=seed)
            row[name] = {
                "hit_rate": report["motif"]["hit_rate"], "fbd": report["fbd"],
                "full_4mer_jsd": report["kmer_jsd"]["4"],
                "outside_4mer_jsd": report["outside_kmer_jsd"]["4"],
                "spanning_4mer_jsd": report["spanning_kmer_jsd"]["4"],
                "diversity": report["mean_pairwise_hamming"],
            }
            hits.append(motif_matches(generated, replay.spec)["both"].astype(np.int8))
        all_deltas.append(hits[1] - hits[0])
        rows.append(row)
        print(f"{args.split} seed {seed}: independent={hits[0].mean():.3f}, learned={hits[1].mean():.3f}, shared choices={shared}", flush=True)

    deltas = np.concatenate(all_deltas)
    draws = np.random.default_rng(991).choice(deltas, size=(4000, len(deltas))).mean(axis=1)
    result = {
        "config": {**metadata, "reference_split": args.split, "samples_per_seed": args.samples,
                   "seeds": args.seeds, "policy_sha256": checkpoint_sha256(args.policy)},
        "reference_manifest": manifest, "by_seed": rows,
        "learned_minus_independent_hit": float(deltas.mean()),
        "paired_bootstrap_95_ci": np.quantile(draws, [0.025, 0.975]).tolist(),
        "learned_only_hits": int((deltas == 1).sum()),
        "independent_only_hits": int((deltas == -1).sum()),
    }
    save_json(args.out, result)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "evaluate"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--states-per-step", type=int, default=14)
    parser.add_argument("--replicates", type=int, default=12)
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--seeds", type=int, nargs="+", default=[501, 502, 503])
    args = parser.parse_args()
    if args.mode == "collect" and args.group is None:
        parser.error("collect requires --group")
    if args.mode == "evaluate" and args.policy is None:
        parser.error("evaluate requires --policy")
    if min(args.samples, args.batch_size, args.states_per_step, args.replicates) < 1:
        parser.error("sample, batch, state, and replicate counts must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    metadata = {"checkpoint": args.checkpoint.name, "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
                "steps": STEPS, "gamma": GUIDANCE, "value": "joint", "device": args.device,
                "batch_size": args.batch_size}
    replay = Replay(args.checkpoint, args.device, args.batch_size)
    if args.mode == "collect":
        collect(args, replay, metadata)
    else:
        evaluate(args, replay, metadata)


if __name__ == "__main__":
    main()
