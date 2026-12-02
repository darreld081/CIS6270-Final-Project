"""Run and report the predeclared K562 correction and quality-aware comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from advanced_kernel import Benchmark, CONTROL
from advanced_study import read_json
from regularized_study import benchmark_context
from repair_quality import (OUT, PENALTIES, QWEN, REPAIR_BONUSES, REPLAY_SEEDS, collect, fit,
                            fitted_policy, incumbent, qwen_drafts, repair_candidates)
from sampler_experiment import HERE, ROOT, STEPS, checkpoint_sha256, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.fbd import embed, frechet_distance, load_classifier
from dfm.metrics import mean_pairwise_hamming
from dfm.motif import default_tal1_motif, held_out_motif_specs, motif_matches, spanning_motif_kmer_jsd

VALIDATION_SEEDS = {0: (3201, 3202, 3203), 1: (3211, 3212, 3213)}
HOLDOUT_SEEDS = {"canonical": tuple(range(3301, 3307)), "short_spacer": tuple(range(3311, 3315))}
N = 256
METRICS = ("hit", "fbd", "span", "diversity")
LIMITS = {"fbd": 0.025, "span": 0.006, "diversity_drop": 0.003}
VALIDATION_METHODS = ("original", "qwen", "draft", *REPAIR_BONUSES, *PENALTIES)
SOURCES = (Path(__file__), HERE / "repair_quality.py", HERE / "regularized_study.py", HERE / "advanced_kernel.py",
           HERE / "advanced_study.py", HERE / "sampler_experiment.py", ROOT / "src/dfm/model.py",
           ROOT / "src/dfm/path.py", ROOT / "src/dfm/metrics.py", ROOT / "src/dfm/motif.py",
           ROOT / "src/dfm/data.py", ROOT / "src/dfm/fbd.py", ROOT / "data/raw/dhs.txt",
           ROOT / "checkpoints/fbd_classifier.pt", QWEN, OUT / "fitted_policies.json",
           OUT / "replay_seed0.json", OUT / "replay_seed1.json")


def source_digests():
    return {str(Path(p).resolve().relative_to(ROOT)): checkpoint_sha256(p) for p in SOURCES}


def evaluate(benchmark, checkpoint, slot, mode):
    settings = read_json(OUT / "fitted_policies.json")
    ckpt_hash = checkpoint_sha256(checkpoint)
    if mode == "validate":
        ref_name, methods, cohorts = "val", VALIDATION_METHODS, {"canonical": VALIDATION_SEEDS[slot]}
        if (OUT / "lock.json").exists():
            raise ValueError("Validation is closed after the final lock")
        if ckpt_hash != settings["checkpoint_sha256"][str(slot)]:
            raise ValueError("Validation checkpoint differs from the noted fitting checkpoint")
        lock_hash = None
    else:
        lock = read_json(OUT / "lock.json")
        if lock["holdout_checkpoint_sha256"] != ckpt_hash or lock["sources"] != source_digests():
            raise ValueError("The holdout checkpoint or frozen inputs changed")
        ref_name, methods, cohorts = "test", tuple(lock["methods"]), lock["holdout_seeds"]
        lock_hash = checkpoint_sha256(OUT / "lock.json")

    path = OUT / f"{mode}_seed{slot}.json"
    config = {"slot": slot, "checkpoint_sha256": ckpt_hash, "reference": ref_name, "methods": list(methods),
              "samples": N, "lock_sha256": lock_hash, "policy_sha256": checkpoint_sha256(OUT / "fitted_policies.json"),
              "cohorts": {k: list(v) for k, v in cohorts.items()}}
    data = read_json(path) if path.exists() else {"config": config, "rows": []}
    if data["config"] != config:
        raise ValueError("Existing evaluation differs from the locked configuration")

    raw = ROOT / "data/raw/dhs.txt"
    splits, _ = build_splits_with_manifest(load_table(raw), raw_path=raw)
    reference = splits[ref_name]
    classifier, _ = load_classifier(ROOT / "checkpoints/fbd_classifier.pt", device="cpu")
    ref_features = embed(classifier, reference)
    qwen = incumbent()
    _, _, shorter, _ = held_out_motif_specs()
    specs = {"canonical": default_tal1_motif(), "short_spacer": shorter}

    for context, seeds in cohorts.items():
        benchmark_context(benchmark, specs[context])
        for seed in seeds:
            if any(row["context"] == context and row["seed"] == seed for row in data["rows"]):
                continue
            sequences = {"original": benchmark.generate_advanced(seed, N, CONTROL)[0]}
            full, draft = qwen_drafts(benchmark, N, seed, qwen)
            sequences.update({"qwen": full.numpy(), "draft": draft.numpy()})
            bonuses = {name: REPAIR_BONUSES[name] for name in methods if name in REPAIR_BONUSES}
            repairs, attempted = repair_candidates(benchmark, draft, seed, bonuses)
            sequences.update({method: repaired.numpy() for method, repaired in repairs.items()})

            generated = {("qwen", "qwen"): sequences["qwen"]}
            for method in methods:
                if method not in settings["policies"]:
                    continue
                actions = tuple(p["action"] for p in settings["policies"][method]["phases"])
                if actions not in generated:
                    generated[actions] = benchmark.generate_advanced(seed, N, fitted_policy(qwen, actions))[0]
                sequences[method] = generated[actions]

            metrics, cache = {}, {}
            for method in methods:
                x = sequences[method]
                if id(x) not in cache:
                    hits = motif_matches(x, benchmark.spec)["both"]
                    cache[id(x)] = {"hit": float(hits.mean()),
                                    "fbd": float(frechet_distance(embed(classifier, x), ref_features)),
                                    "span": float(spanning_motif_kmer_jsd(x, reference, benchmark.spec, 4)),
                                    "diversity": mean_pairwise_hamming(x, 50_000, np.random.default_rng(seed))}
                metrics[method] = cache[id(x)]
            draft_mismatches = (draft[:, benchmark.positions] != benchmark.target).sum(1)
            data["rows"].append({"context": context, "seed": seed, "metrics": metrics,
                                 "repair_attempts": attempted,
                                 "draft_exactly_one_mismatch": int((draft_mismatches == 1).sum())})
            save_json(path, data)
            print(f"{mode} checkpoint {slot} {context} seed {seed}: "
                  + ", ".join(f"{m} {v['hit']:.2%}" for m, v in metrics.items()), flush=True)


def quality_delta(metrics, base):
    return {k: metrics[k] - base[k] for k in METRICS[1:]}


def quality_pass(delta):
    return delta["fbd"] <= LIMITS["fbd"] and delta["span"] <= LIMITS["span"] and delta["diversity"] >= -LIMITS["diversity_drop"]


def group_metrics(rows):
    methods = list(rows[0]["metrics"])
    vals = {m: {k: float(np.mean([row["metrics"][m][k] for row in rows])) for k in METRICS} for m in methods}
    random = np.random.default_rng(61)
    weights = random.integers(0, len(rows), size=(10_000, len(rows)))
    for method, mean in vals.items():
        delta = quality_delta(mean, vals["original"])
        mean["quality_delta_vs_original"] = delta
        mean["quality_pass"] = quality_pass(delta)
        mean["paired"] = {}
        for baseline in ("original", "qwen", "draft", "hit_only"):
            if baseline not in vals or baseline == method:
                continue
            differences = np.array([r["metrics"][method]["hit"] - r["metrics"][baseline]["hit"] for r in rows])
            mean["paired"][baseline] = {
                "hit_delta": float(differences.mean()),
                "ci95": np.quantile(differences[weights].mean(1), (0.025, 0.975)).tolist(),
                **quality_delta(mean, vals[baseline]),
            }
    return vals


def checked_group(study, contexts):
    expected = {(context, seed) for context, seeds in contexts.items() for seed in seeds}
    actual = [(row["context"], row["seed"]) for row in study["rows"]]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Evaluation is incomplete or has duplicate seeds")
    for row in study["rows"]:
        if set(row["metrics"]) != set(study["config"]["methods"]):
            raise ValueError("Evaluation is missing methods")
    return {context: group_metrics([row for row in study["rows"] if row["context"] == context]) for context in contexts}


def lock(checkpoint):
    path = OUT / "lock.json"
    if path.exists():
        raise ValueError("This experiment is already locked")
    fit_settings = read_json(OUT / "fitted_policies.json")
    holdout_hash = checkpoint_sha256(checkpoint)
    if holdout_hash in fit_settings["checkpoint_sha256"].values():
        raise ValueError("Holdout checkpoint appeared in fitting")
    paths = [OUT / f"validate_seed{i}.json" for i in VALIDATION_SEEDS]
    validations = [read_json(p) for p in paths]
    screens = []
    for slot, v in zip(VALIDATION_SEEDS, validations):
        c = v["config"]
        if (c["reference"] != "val" or c["checkpoint_sha256"] != fit_settings["checkpoint_sha256"][str(slot)]
                or c["methods"] != list(VALIDATION_METHODS) or c["samples"] != N
                or c["policy_sha256"] != checkpoint_sha256(OUT / "fitted_policies.json")):
            raise ValueError("Validation used an unexpected configuration")
        screens.append(checked_group(v, {"canonical": VALIDATION_SEEDS[slot]})["canonical"])

    def select(options):
        qualified = [m for m in options if all(s[m]["quality_pass"] for s in screens)]
        best = max(qualified or tuple(options), key=lambda m: np.mean([s[m]["hit"] for s in screens]))
        return {"method": best, "passed_validation_limits": bool(qualified),
                "mean_validation_hit": float(np.mean([s[best]["hit"] for s in screens]))}

    repair = select(REPAIR_BONUSES)
    positive = [name for name, penalty in PENALTIES.items() if penalty > 0]
    hit_actions = [p["action"] for p in fit_settings["policies"]["hit_only"]["phases"]]
    distinct = [name for name in positive if [p["action"] for p in fit_settings["policies"][name]["phases"]] != hit_actions]
    quality = {**select(distinct or positive), "differs_from_hit_only": bool(distinct)}
    methods = ["original", "qwen", "draft", repair["method"], "hit_only", quality["method"]]
    save_json(path, {"sources": source_digests(), "validation": {p.name: checkpoint_sha256(p) for p in paths},
                     "holds_excluded_from_fit": [2], "holdout_checkpoint_sha256": holdout_hash,
                     "holdout_seeds": HOLDOUT_SEEDS, "methods": methods, "samples": N, "steps": STEPS,
                     "selected_repair": repair, "selected_quality": quality, "quality_limits": LIMITS,
                     "selection": "Highest mean hits passing quality on both validation checkpoints. If none pass, test highest hits as exploratory.",
                     "promotion": "Positive canonical paired 95% lower bound vs Qwen, quality on both layouts, and transfer hit delta >= -1 pp."})
    save_json(OUT / "validation_summary.json", {"checkpoints": screens, "selected_repair": repair, "selected_quality": quality})
    print("Locked final comparison", methods, repair, quality, flush=True)


def report():
    path = OUT / "lock.json"
    lock = read_json(path)
    if lock["sources"] != source_digests() or any(checkpoint_sha256(OUT / n) != h for n, h in lock["validation"].items()):
        raise ValueError("Sources or validation files changed after locking")
    test = read_json(OUT / "holdout_seed2.json")
    config = test["config"]
    if (config["lock_sha256"] != checkpoint_sha256(path) or config["methods"] != lock["methods"] or config["samples"] != N
            or config["reference"] != "test" or config["checkpoint_sha256"] != lock["holdout_checkpoint_sha256"]):
        raise ValueError("Holdout does not match the lock")
    groups = checked_group(test, lock["holdout_seeds"])
    decisions = {}
    for role in ("selected_repair", "selected_quality"):
        selection = lock[role]
        m = selection["method"]
        rules = {"passed_validation": selection["passed_validation_limits"],
                 "canonical_hit_gain": groups["canonical"][m]["paired"]["qwen"]["ci95"][0] > 0,
                 "both_quality_checks_pass": all(v[m]["quality_pass"] for v in groups.values()),
                 "no_large_transfer_loss": groups["short_spacer"][m]["paired"]["qwen"]["hit_delta"] >= -0.01}
        decisions[role] = {"method": m, "criteria": rules, "qualifies": all(rules.values())}
    diagnostics = {}
    for context in groups:
        rows = [r for r in test["rows"] if r["context"] == context]
        diagnostics[context] = {"sampling_seeds": [r["seed"] for r in rows], "samples_per_method": len(rows) * N,
                                "repair_attempts": sum(r["repair_attempts"] for r in rows),
                                "drafts_with_one_mismatch": sum(r["draft_exactly_one_mismatch"] for r in rows)}
    output = {"lock_sha256": checkpoint_sha256(path), "groups": groups, "diagnostics": diagnostics,
              "qualification": decisions, "quality_limits": LIMITS}
    save_json(OUT / "report.json", output)
    for context, methods in groups.items():
        print(context, diagnostics[context], flush=True)
        for name, r in methods.items():
            print(f"  {name:16} {r['hit']:.2%}  FBD {r['fbd']:.4f}  Spanning {r['span']:.5f}  Diversity {r['diversity']:.5f}  pass {r['quality_pass']}")
    print(decisions)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "fit", "validate", "lock", "holdout", "report"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--slot", type=int, choices=(0, 1, 2))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "lock.json").exists() and args.mode in {"collect", "fit", "validate"}:
        parser.error("Training and selection are closed for this locked study")
    if args.mode == "fit":
        fit()
    elif args.mode == "report":
        report()
    elif args.checkpoint is None:
        parser.error("This mode requires a checkpoint")
    elif args.mode == "lock":
        lock(args.checkpoint)
    else:
        if args.slot is None or (args.mode == "holdout") != (args.slot == 2):
            parser.error("Only the holdout may use checkpoint 2")
        torch.set_num_threads(4)
        benchmark = Benchmark(args.checkpoint, args.device, 128)
        if args.mode == "collect":
            collect(benchmark, args.checkpoint, args.slot)
        else:
            evaluate(benchmark, args.checkpoint, args.slot, args.mode)


if __name__ == "__main__":
    main()
