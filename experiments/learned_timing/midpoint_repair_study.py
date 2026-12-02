"""A fixed K562 midpoint correction control tested before opening the new holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from advanced_kernel import Benchmark, CONTROL
from advanced_study import read_json
from regularized_study import benchmark_context
from repair_quality import incumbent, run_steps
from repair_quality_study import HOLDOUT_SEEDS, LIMITS, N, OUT, checked_group, source_digests
from sampler_experiment import MASK_ID, ROOT, STEPS, checkpoint_sha256, rng, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.fbd import embed, frechet_distance, load_classifier
from dfm.metrics import mean_pairwise_hamming
from dfm.motif import default_tal1_motif, held_out_motif_specs, motif_matches, spanning_motif_kmer_jsd

MIDPOINT = 8
BONUSES = {"mid_context": 0.0, "mid_25": 0.25}
SCREEN_SEEDS = {0: (3221, 3222, 3223), 1: (3231, 3232, 3233)}


def midpoint_draw(benchmark, partial, seed, bonuses):
    motif = partial[:, benchmark.positions]
    wrong = (motif != MASK_ID) & (motif != benchmark.target)
    count = wrong.sum(1)
    eligible = (count > 0) & (count <= 2)
    select = eligible.nonzero().flatten()
    if not len(select):
        return {m: partial for m in bonuses}, 0
    remasked = partial[select].clone()
    row, col = wrong[select].nonzero(as_tuple=True)
    positions = benchmark.positions[col]
    remasked[row, positions] = MASK_ID
    probs = benchmark.predict(remasked, MIDPOINT)[row, positions]
    engine = rng(seed + 39_000_000)
    proposal = torch.multinomial(probs, 1, generator=engine).squeeze(1)
    u = torch.rand(len(row), generator=engine)
    outputs = {}
    for name, chance in bonuses.items():
        revised = partial.clone()
        revised[select[row], positions] = torch.where(u < chance, benchmark.target[col], proposal)
        outputs[name] = revised
    return outputs, len(select)


def generate(benchmark, n, seed, bonuses):
    policy = incumbent()
    main, extra = rng(seed), rng(seed + 10_000_000)
    x = torch.full((n, benchmark.spec.seq_length), MASK_ID, dtype=torch.long)
    partial = run_steps(benchmark, x, range(MIDPOINT), policy, main, extra)
    shared_state = main.get_state(), extra.get_state()
    revisions, attempted = midpoint_draw(benchmark, partial, seed, bonuses)
    trajectories = {"qwen": (partial, range(MIDPOINT, STEPS)),
                    "draft": (partial, (*range(MIDPOINT, STEPS - 2), STEPS - 1)),
                    **{name: (x, (*range(MIDPOINT, STEPS - 2), STEPS - 1)) for name, x in revisions.items()}}
    output = {}
    for name, (prefix, steps) in trajectories.items():
        main.set_state(shared_state[0])
        extra.set_state(shared_state[1])
        x = run_steps(benchmark, prefix, steps, policy, main, extra)
        if (x == MASK_ID).any():
            raise RuntimeError("Incomplete trajectory")
        output[name] = x.numpy()
    output["original"] = benchmark.generate_advanced(seed, n, CONTROL)[0]
    return output, attempted


def digests():
    return {**source_digests(), Path(__file__).name: checkpoint_sha256(Path(__file__))}


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def run(benchmark, slot, checkpoint, mode):
    fitted = load("fitted_policies.json")
    chk = checkpoint_sha256(checkpoint)
    if mode == "validate":
        ref, schedule, bonuses = "val", {"canonical": SCREEN_SEEDS[slot]}, BONUSES
        if chk != fitted["checkpoint_sha256"][str(slot)] or (OUT / "mid_lock.json").exists():
            raise ValueError("Validation checkpoint mismatch or locked selection")
        locked = None
    else:
        lock = load("mid_lock.json")
        if chk != lock["checkpoint"] or lock["hashes"] != digests():
            raise ValueError("Holdout checkpoint or frozen source mismatch")
        ref, schedule = "test", HOLDOUT_SEEDS
        bonuses = {lock["selected"]: BONUSES[lock["selected"]]}
        locked = checkpoint_sha256(OUT / "mid_lock.json")

    path = OUT / f"mid_{mode}_seed{slot}.json"
    config = {"checkpoint": chk, "reference": ref, "methods": ["original", "qwen", "draft", *bonuses],
              "samples": N, "lock": locked, "seeds": {k: list(v) for k, v in schedule.items()}}
    study = load(path.name) if path.exists() else {"config": config, "rows": []}
    if study["config"] != config:
        raise ValueError("Cannot resume a different evaluation")
    raw = ROOT / "data/raw/dhs.txt"
    splits, _ = build_splits_with_manifest(load_table(raw), raw_path=raw)
    reference = splits[ref]
    classifier, _ = load_classifier(ROOT / "checkpoints/fbd_classifier.pt", device="cpu")
    reference_features = embed(classifier, reference)
    specs = {"canonical": default_tal1_motif(), "short_spacer": held_out_motif_specs()[2]}

    for context, seeds in schedule.items():
        benchmark_context(benchmark, specs[context])
        for seed in seeds:
            if any(r["context"] == context and r["seed"] == seed for r in study["rows"]):
                continue
            sequences, attempts = generate(benchmark, N, seed, bonuses)
            results = {}
            for name, generated in sequences.items():
                results[name] = {"hit": float(motif_matches(generated, benchmark.spec)["both"].mean()),
                                 "fbd": float(frechet_distance(embed(classifier, generated), reference_features)),
                                 "span": float(spanning_motif_kmer_jsd(generated, reference, benchmark.spec, 4)),
                                 "diversity": mean_pairwise_hamming(generated, 50_000, np.random.default_rng(seed))}
            study["rows"].append({"context": context, "seed": seed, "metrics": results, "attempts": attempts})
            save_json(path, study)
            print(f"Midpoint {mode} checkpoint {slot} {context} {seed}: "
                  + ", ".join(f"{m} {v['hit']:.2%}" for m, v in results.items()), flush=True)


def lock(checkpoint):
    if (OUT / "mid_lock.json").exists() or (OUT / "holdout_seed2.json").exists():
        raise ValueError("The midpoint study must be locked before opening either holdout")
    names = [f"mid_validate_seed{slot}.json" for slot in SCREEN_SEEDS]
    hashed_models = load("fitted_policies.json")["checkpoint_sha256"]
    ckpt = checkpoint_sha256(checkpoint)
    if ckpt in hashed_models.values():
        raise ValueError("Reserved checkpoint was used for fitting")
    summaries = []
    for slot, name in zip(SCREEN_SEEDS, names):
        report = load(name)
        if report["config"]["checkpoint"] != hashed_models[str(slot)] or report["config"]["reference"] != "val":
            raise ValueError("Midpoint validation file differs from the design")
        summaries.append(checked_group(report, {"canonical": SCREEN_SEEDS[slot]})["canonical"])
    passing = [m for m in BONUSES if all(x[m]["quality_pass"] for x in summaries)]
    best = max(passing or list(BONUSES), key=lambda m: np.mean([x[m]["hit"] for x in summaries]))
    save_json(OUT / "mid_lock.json", {"selected": best, "checkpoint": ckpt, "validation_pass": bool(passing),
                                     "hashes": digests(),
                                     "validation_hashes": {n: checkpoint_sha256(OUT / n) for n in names},
                                     "holdout_seeds": HOLDOUT_SEEDS, "quality_limits": LIMITS})
    save_json(OUT / "mid_validation_summary.json", {"groups": summaries, "selected": best, "validation_pass": bool(passing)})
    print("Locked midpoint repair", best, "validation pass", bool(passing), flush=True)


def report():
    lock = load("mid_lock.json")
    study = load("mid_holdout_seed2.json")
    config = study["config"]
    if (config["checkpoint"] != lock["checkpoint"] or config["reference"] != "test" or config["samples"] != N
            or config["lock"] != checkpoint_sha256(OUT / "mid_lock.json") or lock["hashes"] != digests()
            or any(checkpoint_sha256(OUT / n) != h for n, h in lock["validation_hashes"].items())):
        raise ValueError("The midpoint report inputs do not match the lock")
    groups = checked_group(study, HOLDOUT_SEEDS)
    method = lock["selected"]
    conditions = {"validation_quality": lock["validation_pass"],
                  "canonical_hit_gain": groups["canonical"][method]["paired"]["qwen"]["ci95"][0] > 0,
                  "both_quality_checks_pass": all(r[method]["quality_pass"] for r in groups.values()),
                  "no_large_transfer_loss": groups["short_spacer"][method]["paired"]["qwen"]["hit_delta"] >= -0.01}
    attempts = {c: sum(row["attempts"] for row in study["rows"] if row["context"] == c) for c in groups}
    save_json(OUT / "mid_report.json", {"selected": method, "groups": groups, "attempts": attempts,
                                       "qualification": conditions, "qualifies": all(conditions.values())})
    print(method, conditions, flush=True)
    for context, g in groups.items():
        for name, r in g.items():
            print(context, name, {m: r[m] for m in ("hit", "fbd", "span", "diversity", "quality_pass")})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "lock", "holdout", "report"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--slot", type=int, choices=(0, 1, 2))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.mode == "report":
        report()
    elif args.checkpoint is None:
        parser.error("This mode requires a checkpoint")
    elif args.mode == "lock":
        lock(args.checkpoint)
    else:
        if args.slot is None or (args.mode == "holdout") != (args.slot == 2):
            parser.error("Only the holdout may use checkpoint 2")
        torch.set_num_threads(4)
        run(Benchmark(args.checkpoint, args.device, 128), args.slot, args.checkpoint, args.mode)


if __name__ == "__main__":
    main()
