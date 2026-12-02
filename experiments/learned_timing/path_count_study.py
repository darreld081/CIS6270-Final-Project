"""Screen and lock learned reveal counts on the existing K562 benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from advanced_kernel import Action, Benchmark, CONTROL, fixed
from advanced_study import read_json
from path_count import CALIBRATE, FIT, OUT, collect, generate, load_counts
from regularized_study import benchmark_context
from repair_quality import QWEN, incumbent
from repair_quality_study import LIMITS, N, checked_group
from sampler_experiment import HERE, ROOT, STEPS, checkpoint_sha256, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.fbd import embed, frechet_distance, load_classifier
from dfm.metrics import mean_pairwise_hamming
from dfm.motif import default_tal1_motif, held_out_motif_specs, motif_matches, spanning_motif_kmer_jsd

SCREEN = {0: (4201, 4202, 4203), 1: (4211, 4212, 4213)}
HOLDOUT = {"canonical": tuple(range(4301, 4307)), "short_spacer": tuple(range(4311, 4315))}
METHODS = ("original", "slight", "qwen", "qwen_count", "qwen_feedback", "pooled_feedback")
SOURCES = (Path(__file__), HERE / "path_count.py", HERE / "path_count_qwen.py", HERE / "train_policy.py",
           HERE / "advanced_kernel.py", HERE / "advanced_study.py", HERE / "repair_quality.py",
           HERE / "repair_quality_study.py", HERE / "regularized_study.py", HERE / "sampler_experiment.py",
           QWEN, ROOT / "data/raw/dhs.txt", ROOT / "checkpoints/fbd_classifier.pt",
           *(ROOT / f"src/dfm/{name}.py" for name in ("model", "data", "path", "motif", "metrics", "fbd")),
           *(HERE / f"results/repair_quality_v1/replay_seed{i}.json" for i in (0, 1)))


def digests():
    artifacts = [OUT / f"replay_r{stage}_seed{slot}.json" for stage in FIT for slot in FIT[stage]]
    artifacts.extend(OUT / f"round{stage}" / name for stage in FIT
                     for name in ("policy.json", "pooled_policy.json", "training_report.json", "adapters.safetensors"))
    return {str(p.resolve().relative_to(ROOT)): checkpoint_sha256(p) for p in (*SOURCES, *artifacts)}


def fitting_checkpoints():
    hashes = {}
    first_policy = checkpoint_sha256(OUT / "round1/policy.json")
    for slot in SCREEN:
        for stage in FIT:
            replay = read_json(OUT / f"replay_r{stage}_seed{slot}.json")
            if replay["completed"] != list((*FIT[stage][slot], *CALIBRATE[stage][slot])):
                raise ValueError("Incomplete replay collection")
            if stage == 2 and replay["config"]["feedback_sha256"] != first_policy:
                raise ValueError("Feedback replays used a different first-round policy")
            hashes.setdefault(str(slot), replay["config"]["checkpoint"])
            if hashes[str(slot)] != replay["config"]["checkpoint"]:
                raise ValueError("Fitting checkpoint changed between rounds")
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Fitting requires distinct checkpoints")
    return hashes


def evaluate(bench, checkpoint, slot, mode):
    path = OUT / f"{mode}_seed{slot}.json"
    signature = digests()
    ckpt_hash = checkpoint_sha256(checkpoint)
    lock_path = OUT / "lock.json"
    if mode == "holdout":
        frozen = read_json(lock_path)
        if ckpt_hash != frozen["holdout_checkpoint"] or frozen["inputs"] != signature:
            raise ValueError("Holdout inputs changed after selection")
        reference, contexts, lock_hash = "test", frozen["holdout_seeds"], checkpoint_sha256(lock_path)
    else:
        if lock_path.exists() or ckpt_hash != fitting_checkpoints()[str(slot)]:
            raise ValueError("Validation is closed or the checkpoint is incorrect")
        reference, contexts, lock_hash = "val", {"canonical": list(SCREEN[slot])}, None
    config = {"checkpoint": ckpt_hash, "reference": reference, "methods": list(METHODS),
              "samples": N, "seeds": contexts, "inputs": signature, "lock": lock_hash}
    data = read_json(path) if path.exists() else {"config": config, "rows": []}
    if data["config"] != config:
        raise ValueError("Evaluation differs from the existing configuration")

    raw = ROOT / "data/raw/dhs.txt"
    splits, _ = build_splits_with_manifest(load_table(raw), raw_path=raw)
    ref = splits[reference]
    classifier, _ = load_classifier(ROOT / "checkpoints/fbd_classifier.pt", device="cpu")
    ref_features = embed(classifier, ref)
    specs = {"canonical": default_tal1_motif(), "short_spacer": held_out_motif_specs()[2]}
    qwen = incumbent()
    policies = {"original": (CONTROL, None), "slight": (fixed(Action(strength=1.15)), None), "qwen": (qwen, None),
                "qwen_count": (qwen, load_counts(OUT / "round1/policy.json")),
                "qwen_feedback": (qwen, load_counts(OUT / "round2/policy.json")),
                "pooled_feedback": (qwen, load_counts(OUT / "round2/pooled_policy.json"))}
    for context, seeds in contexts.items():
        benchmark_context(bench, specs[context])
        for seed in seeds:
            if any(r["context"] == context and r["seed"] == seed for r in data["rows"]):
                continue
            metrics, trajectories = {}, {}
            for name in METHODS:
                x, trajectory = generate(bench, N, seed, *policies[name])
                metrics[name] = {"hit": float(motif_matches(x, bench.spec)["both"].mean()),
                                 "fbd": float(frechet_distance(embed(classifier, x), ref_features)),
                                 "span": float(spanning_motif_kmer_jsd(x, ref, bench.spec, 4)),
                                 "diversity": mean_pairwise_hamming(x, 50_000, np.random.default_rng(seed))}
                trajectories[name] = trajectory
            data["rows"].append({"context": context, "seed": seed, "metrics": metrics, "trajectory": trajectories})
            save_json(path, data)
            print(f"{mode} {context} checkpoint {slot}, cohort {seed}: "
                  + ", ".join(f"{m} {v['hit']:.2%}" for m, v in metrics.items()), flush=True)


def lock(checkpoint):
    path = OUT / "lock.json"
    if path.exists() or (OUT / "holdout_seed2.json").exists():
        raise ValueError("Holdout is already locked or has started")
    training = fitting_checkpoints()
    digest = checkpoint_sha256(checkpoint)
    if digest in training.values():
        raise ValueError("The held-out checkpoint appeared during fitting")
    signatures = digests()
    validation, scores = {}, []
    for slot, seeds in SCREEN.items():
        val = OUT / f"validate_seed{slot}.json"
        data = read_json(val)
        config = data["config"]
        if (config["inputs"] != signatures or config["checkpoint"] != training[str(slot)]
                or config["reference"] != "val" or config["samples"] != N):
            raise ValueError("Validation inputs differ from the candidate policies")
        scores.append(checked_group(data, {"canonical": seeds})["canonical"])
        validation[val.name] = checkpoint_sha256(val)
    candidates = ("qwen_count", "qwen_feedback", "pooled_feedback")
    passed = [m for m in candidates if all(g[m]["quality_pass"] for g in scores)]
    selected = max(passed or candidates, key=lambda m: np.mean([g[m]["hit"] for g in scores]))
    save_json(path, {"inputs": signatures, "validation": validation, "fit_checkpoints": training,
                     "holdout_checkpoint": digest, "holdout_seeds": HOLDOUT, "methods": METHODS, "samples": N,
                     "selected": selected, "validation_pass": selected in passed, "quality_limits": LIMITS,
                     "selection": "Highest mean validation hits passing quality on both checkpoints, else exploratory."})
    save_json(OUT / "validation_summary.json", {"checkpoints": scores, "selected": selected, "passed": passed})
    print(f"Locked {selected}; quality on both validation checkpoints: {selected in passed}", flush=True)


def aggregate(rows, method):
    trajectory = {}
    for k in ("chosen", "changed", "eligible", "revealed"):
        trajectory[k] = np.sum([[r[k] for r in row["trajectory"][method]] for row in rows], axis=0).tolist()
    n = len(rows) * N
    trajectory["mean_revealed"] = [v / n for v in trajectory["revealed"]]
    trajectory["counts"] = np.sum([[s["counts"] for s in row["trajectory"][method]] for row in rows], axis=0).tolist()
    return trajectory


def contrast(rows, first, second):
    d = np.array([r["metrics"][first]["hit"] - r["metrics"][second]["hit"] for r in rows])
    draws = np.random.default_rng(61).integers(0, len(d), size=(10_000, len(d)))
    return {"hit_delta": float(d.mean()), "ci95": np.quantile(d[draws].mean(1), (0.025, 0.975)).tolist()}


def report():
    path = OUT / "lock.json"
    frozen = read_json(path)
    data = read_json(OUT / "holdout_seed2.json")
    c = data["config"]
    if (c["lock"] != checkpoint_sha256(path) or c["checkpoint"] != frozen["holdout_checkpoint"]
            or c["inputs"] != digests() or c["inputs"] != frozen["inputs"] or c["reference"] != "test"
            or c["methods"] != frozen["methods"] or c["samples"] != N
            or any(checkpoint_sha256(OUT / n) != h for n, h in frozen["validation"].items())):
        raise ValueError("The holdout report inputs differ from the lock")
    groups = checked_group(data, frozen["holdout_seeds"])
    paths, extra = {}, {}
    for context in groups:
        rows = [r for r in data["rows"] if r["context"] == context]
        paths[context] = {method: aggregate(rows, method) for method in METHODS}
        extra[context] = {"feedback_vs_round1": contrast(rows, "qwen_feedback", "qwen_count"),
                          "feedback_vs_pooled": contrast(rows, "qwen_feedback", "pooled_feedback")}
    m = frozen["selected"]
    criteria = {"validation": frozen["validation_pass"],
                "canonical_gain": groups["canonical"][m]["paired"]["qwen"]["ci95"][0] > 0,
                "both_quality": all(g[m]["quality_pass"] for g in groups.values()),
                "transfer": groups["short_spacer"][m]["paired"]["qwen"]["hit_delta"] >= -0.01}
    save_json(OUT / "report.json", {"lock_sha256": checkpoint_sha256(path), "selected": m, "groups": groups,
                                  "trajectories": paths, "additional_contrasts": extra, "qualification": criteria,
                                  "qualifies": all(criteria.values()), "seeds": frozen["holdout_seeds"], "samples": N})
    for context, g in groups.items():
        for method, v in g.items():
            print(context, method, f"hits {v['hit']:.2%} FBD {v['fbd']:.4f} span {v['span']:.5f} "
                  f"diversity {v['diversity']:.5f} quality {v['quality_pass']}", flush=True)
    print(m, criteria, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "validate", "lock", "holdout", "report"))
    parser.add_argument("--stage", type=int, choices=(1, 2))
    parser.add_argument("--slot", type=int, choices=(0, 1, 2))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "report":
        report()
    elif args.checkpoint is None:
        parser.error("This mode requires a checkpoint")
    elif args.mode == "lock":
        lock(args.checkpoint)
    else:
        if args.slot is None or (args.slot == 2) != (args.mode == "holdout"):
            parser.error("Only the holdout may use checkpoint 2")
        torch.set_num_threads(4)
        bench = Benchmark(args.checkpoint, args.device, 128)
        if args.mode == "collect":
            if args.stage is None or (OUT / "lock.json").exists():
                parser.error("Collect before the holdout lock and specify the fitting round")
            collect(bench, args.checkpoint, args.slot, args.stage)
        else:
            evaluate(bench, args.checkpoint, args.slot, args.mode)


if __name__ == "__main__":
    main()
