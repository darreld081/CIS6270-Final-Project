"""Prospective grouped evaluation of a small, regularized K562 value policy."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from advanced_kernel import Action, Benchmark, CONTROL, fixed
from advanced_study import capture, qwen_policy, read_json, replay_actions
from sampler_experiment import HERE, ROOT, STEPS, checkpoint_sha256, rng, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.fbd import embed, frechet_distance, load_classifier
from dfm.motif import default_tal1_motif, evaluate_motif, held_out_motif_specs, motif_matches

OUT = HERE / "results/generalization_v1"
QWEN = HERE / "results/advanced/qwen/policy.json"
ACTIONS = {"control": Action(), "early_boost": Action(strength=1.35),
           "coupled": Action(coupling=1), "boost_coupled": Action(coupling=1, strength=1.35)}
METHODS = ["control", "slight", "early_fixed", "qwen", "regularized"]
TRAIN_SEEDS = {0: tuple(range(2101, 2107)), 1: tuple(range(2111, 2117))}
SCREEN_SEEDS = {0: (2201, 2202, 2203), 1: (2211, 2212, 2213)}
TEST_SEEDS = {"canonical": tuple(range(2301, 2309)), "shifted": tuple(range(2311, 2317)),
              "short_spacer": tuple(range(2321, 2327))}
QUALITY = {"fbd": 0.025, "span": 0.006, "outside": 0.0003, "diversity_drop": 0.003}
SOURCES = [Path(__file__), HERE / "generalization_report.py", HERE / "advanced_study.py", HERE / "advanced_kernel.py",
           HERE / "sampler_experiment.py",
           ROOT / "src/dfm/guided_sampler.py", ROOT / "src/dfm/motif.py", ROOT / "src/dfm/fbd.py",
           ROOT / "src/dfm/metrics.py", ROOT / "src/dfm/path.py", ROOT / "src/dfm/model.py", ROOT / "src/dfm/data.py"]


def phase(step):
    return 0 if step < 4 else 1 if step < 8 else 2


def collect(benchmark, slot, checkpoint):
    path = OUT / f"replay_seed{slot}.json"
    config = {"slot": slot, "checkpoint_sha256": checkpoint_sha256(checkpoint),
              "control": "original joint value and independent timing", "actions": list(ACTIONS),
              "prefix_count": 128, "states_per_step": 8, "replicates": 8}
    data = read_json(path) if path.exists() else {"config": config, "seeds": [], "rows": []}
    if data["config"] != config:
        raise ValueError("The existing replay file uses a different checkpoint or protocol")
    for seed in TRAIN_SEEDS[slot]:
        if seed in data["seeds"]:
            continue
        for step, _, x, p in capture(benchmark, seed, 128, 8, CONTROL):
            hits, deltas = replay_actions(benchmark, x, p, step, 8, 2_000_000 + seed * STEPS + step, ACTIONS)
            data["rows"].extend({"seed": seed, "step": step, "phase": phase(step), "repeats": 8,
                                 "hits": h, "delta": d} for h, d in zip(hits, deltas))
        data["seeds"].append(seed)
        save_json(path, data)
        print(f"checkpoint {slot} paired replay seed {seed} complete", flush=True)


def group_rates(data, bucket, include):
    rates = []
    for seed in data["seeds"]:
        if not include(seed):
            continue
        selected = [r for r in data["rows"] if r["seed"] == seed and r["phase"] == bucket]
        if selected:
            rates.append(np.sum([r["delta"] for r in selected], axis=0) / sum(r["repeats"] for r in selected))
    return np.asarray(rates)


def fit_phases(datasets, include):
    phases = []
    for bucket in range(3):
        rates = [group_rates(dataset, bucket, include) for dataset in datasets]
        names = list(ACTIONS)[1:]
        if any(len(group) < 3 for group in rates):
            phases.append({"phase": bucket, "chosen": "control", "reason": "fewer than three fitting groups"})
            continue
        means = np.stack([group.mean(0) for group in rates])
        ses = np.stack([group.std(0, ddof=1) / np.sqrt(len(group)) for group in rates])
        conservative = (means - ses).min(0)
        winner = int(np.argmax(conservative))
        phases.append({"phase": bucket, "chosen": names[winner] if conservative[winner] > 0 else "control",
                       "checkpoint_mean_deltas": dict(zip(names, means.T.tolist())),
                       "minimum_one_standard_error_scores": dict(zip(names, conservative.tolist()))})
    return phases


def fit():
    paths = [OUT / f"replay_seed{slot}.json" for slot in TRAIN_SEEDS]
    data = [read_json(path) for path in paths]
    for slot, dataset in zip(TRAIN_SEEDS, data):
        if tuple(dataset["seeds"]) != TRAIN_SEEDS[slot] or dataset["config"]["slot"] != slot:
            raise ValueError("Training cohorts do not match the fixed protocol")
    if len({dataset["config"]["checkpoint_sha256"] for dataset in data}) != len(data):
        raise ValueError("The two fitting slots must use different denoiser checkpoints")
    cv = []
    for parity in (0, 1):
        fitted = fit_phases(data, lambda seed: seed % 2 == parity)
        fold = {"fit_seed_parity": parity, "choices": [rule["chosen"] for rule in fitted], "scored": []}
        for slot, dataset in zip(TRAIN_SEEDS, data):
            for seed in dataset["seeds"]:
                if seed % 2 == parity:
                    continue
                rows = [row for row in dataset["rows"] if row["seed"] == seed]
                net = sum(
                    row["delta"][list(ACTIONS).index(action) - 1]
                    for row in rows if (action := fitted[row["phase"]]["chosen"]) != "control"
                )
                fold["scored"].append({"checkpoint": slot, "seed": seed, "net_hits": net,
                                       "replicates": sum(row["repeats"] for row in rows)})
        cv.append(fold)
    final = fit_phases(data, lambda _: True)
    output = {"rule": "Use the strongest action with positive mean-minus-one-SE on both fitting checkpoints",
              "phases": final, "blocked_cv_diagnostic": cv,
              "replay_sha256": {path.name: checkpoint_sha256(path) for path in paths},
              "checkpoints": {str(slot): dataset["config"]["checkpoint_sha256"] for slot, dataset in zip(TRAIN_SEEDS, data)}}
    save_json(OUT / "policy.json", output)
    print("Frozen-design phase choices", [(p["phase"], p["chosen"]) for p in final], flush=True)


def digests():
    files = [*SOURCES, QWEN, OUT / "policy.json", OUT / "replay_seed0.json", OUT / "replay_seed1.json",
             ROOT / "data/raw/dhs.txt", ROOT / "checkpoints/fbd_classifier.pt"]
    return {str(path.relative_to(ROOT)): checkpoint_sha256(path) for path in files}


def lock(checkpoint):
    fitting = read_json(OUT / "policy.json")["checkpoints"]
    holdout_sha = checkpoint_sha256(checkpoint)
    if holdout_sha in fitting.values():
        raise ValueError("Holdout checkpoint must differ from both fitting checkpoints")
    if (OUT / "lock.json").exists():
        raise ValueError("The prospective evaluation is already locked")
    save_json(OUT / "lock.json", {"hashes": digests(), "fit_checkpoint_sha256": fitting,
                                 "holdout_checkpoint_sha256": holdout_sha, "fit_seeds": TRAIN_SEEDS,
                                 "screen_seeds": SCREEN_SEEDS, "holdout_seeds": TEST_SEEDS,
                                 "screen_reference": "val", "test_reference": "test", "samples": 256,
                                 "methods": METHODS, "quality_limits": QUALITY,
                                 "qualification": "Canonical grouped CI lower bounds above slight and qwen; all contexts pass quality; no transfer context more than 1 pp below qwen"})
    print("Locked one challenger, four controls, holdout checkpoint, seed groups, and quality limits.")


def benchmark_context(benchmark, spec):
    benchmark.spec = spec
    benchmark.positions = torch.tensor(spec.positions, dtype=torch.long)
    benchmark.target = torch.tensor(spec.target_ids, dtype=torch.long)
    benchmark.first = torch.arange(len(spec.half1))
    benchmark.second = torch.arange(len(spec.half1), len(spec.positions))


def evaluate(benchmark, checkpoint, slot, mode):
    freeze = read_json(OUT / "lock.json")
    if freeze["hashes"] != digests():
        raise ValueError("The frozen study hash has changed")
    required_sha = freeze["holdout_checkpoint_sha256"] if mode == "holdout" else freeze["fit_checkpoint_sha256"][str(slot)]
    if checkpoint_sha256(checkpoint) != required_sha:
        raise ValueError("Checkpoint does not match the locked slot")
    reference = "test" if mode == "holdout" else "val"
    raw = ROOT / "data/raw/dhs.txt"
    splits, _ = build_splits_with_manifest(load_table(raw), raw_path=raw)
    classifier, _ = load_classifier(ROOT / "checkpoints/fbd_classifier.pt", device="cpu")
    reference_features = embed(classifier, splits[reference])
    choices = [ACTIONS[rule["chosen"]] for rule in read_json(OUT / "policy.json")["phases"]]

    def fitted(state):
        choice = choices[phase(state["step"])]
        eligible = state["feasible"] & (state["masked"].sum(1) >= 2)
        return Action(coupling=eligible & bool(choice.coupling),
                      strength=torch.where(eligible, torch.full_like(state["residual"], choice.strength), 1.0))

    def early(state):
        return Action(strength=1.35 if state["step"] < 5 else 1.0)

    policies = {"control": CONTROL, "slight": fixed(Action(strength=1.15)), "early_fixed": early,
                "qwen": qwen_policy(QWEN, ("value",)), "regularized": fitted}
    # Only existing, predeclared placements of the same K562 benchmark target are used.
    shifted, _, short_spacer, _ = held_out_motif_specs()
    specs = {"canonical": default_tal1_motif(), "shifted": shifted, "short_spacer": short_spacer}
    cohorts = TEST_SEEDS if mode == "holdout" else {"canonical": SCREEN_SEEDS[slot]}
    path = OUT / f"{mode}_seed{slot}.json"
    data = read_json(path) if path.exists() else {"schema": "regularized_sampling_v1", "reference": reference,
                                                 "lock_sha256": checkpoint_sha256(OUT / "lock.json"), "runs": []}
    if data["lock_sha256"] != checkpoint_sha256(OUT / "lock.json"):
        raise ValueError("The existing output has a different lock")
    for context, seeds in cohorts.items():
        benchmark_context(benchmark, specs[context])
        for seed in seeds:
            if any(row["context"] == context and row["seed"] == seed for row in data["runs"]):
                continue
            results = {}
            for method, policy in policies.items():
                x, _ = benchmark.generate_advanced(seed, freeze["samples"], policy)
                report = evaluate_motif(x, splits[reference], benchmark.spec, train=splits["train"],
                                        kmer_sizes=(4,), num_pairs=50_000, seed=seed)
                hits = motif_matches(x, benchmark.spec)["both"].astype(int)
                score = frechet_distance(embed(classifier, x), reference_features)
                results[method] = {"hits": hits.tolist(), "hit": float(hits.mean()), "fbd": float(score),
                                   "span": float(report["spanning_kmer_jsd"]["4"]),
                                   "outside": float(report["outside_kmer_jsd"]["4"]),
                                   "diversity": float(report["mean_pairwise_hamming"])}
            data["runs"].append({"checkpoint": f"seed{slot}", "context": context, "seed": seed,
                                 "samples": freeze["samples"], "methods": results})
            save_json(path, data)
            print(f"{mode} seed{slot} {context} {seed}: " + ", ".join(f"{m} {r['hit']:.2%}" for m, r in results.items()), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "fit", "lock", "screen", "holdout"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--slot", type=int, choices=(0, 1, 2))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "lock.json").exists() and args.mode in {"collect", "fit"}:
        parser.error("Replay collection and fitting are closed for this locked study")
    if args.mode == "fit":
        fit()
    elif args.mode == "lock":
        if args.checkpoint is None:
            parser.error("lock requires the holdout checkpoint")
        lock(args.checkpoint)
    else:
        if args.checkpoint is None or args.slot is None:
            parser.error("choose the checkpoint and its locked slot")
        if (args.mode == "holdout") != (args.slot == 2):
            parser.error("only the final holdout may use checkpoint 2")
        torch.set_num_threads(4)
        benchmark = Benchmark(args.checkpoint, args.device, 128)
        if args.mode == "collect":
            collect(benchmark, args.slot, args.checkpoint)
        else:
            evaluate(benchmark, args.checkpoint, args.slot, args.mode)


if __name__ == "__main__":
    main()
