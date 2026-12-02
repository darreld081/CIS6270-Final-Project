"""Rank validation candidates and summarize the paired end-to-end comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from advanced_study import read_json
from sampler_experiment import HERE, save_json

METRICS = ("hit", "fbd", "span", "outside", "diversity")
ALLOWANCE = {"fbd": 0.025, "span": 0.006, "outside": 0.0003, "diversity": -0.003}
FAMILIES = {
    "timing": ("qwen", "shared", "stratified", "learned_timing", "qwen_timing", "earlier", "later"),
    "value": ("coupled", "slight", "slight_coupled", "mild", "mild_coupled", "stronger", "stronger_coupled", "learned_value",
              "learned_value_mild", "learned_value_dense", "learned_coupling", "qwen_value", "qwen_value_mild"),
    "both": ("stratified_coupled", "learned_both", "learned_both_mild", "learned_timing_coupling",
             "learned_value_stratified", "qwen_both", "qwen_both_mild", "later_coupled", "conditional_timing_coupled",
             "conditional_timing_coupled_dense", "priority_moderate", "priority_strong", "priority_learned"),
}


def summarize(files):
    runs = [read_json(f) for f in files]
    metrics, pairs, sample_counts = {}, {}, {}
    reference = {run["config"]["reference"] for run in runs}
    if len(reference) != 1 or len({run["config"]["steps"] for run in runs}) != 1:
        raise ValueError("Reference split and step count must match")
    for run in runs:
        n = run["config"]["samples"]
        digest = run["config"]["checkpoint_sha256"]
        for method, rows in run["results"].items():
            if set(rows) != set(map(str, run["config"]["seeds"])):
                raise ValueError(f"Incomplete evaluation for {method}")
            for seed, row in rows.items():
                key = digest, seed
                previous = metrics.setdefault(method, {}).setdefault(key, row)
                if previous != row:
                    raise ValueError("Conflicting results for the same condition")
                sample_counts.setdefault(method, {})[key] = n
                if method != "control":
                    pairs.setdefault(method, {})[key] = run["paired"][method][seed]
    control = metrics["control"]
    summary = {}
    for method, rows in metrics.items():
        means = {k: float(np.mean([row[k] for row in rows.values()])) for k in METRICS}
        base_means = {k: float(np.mean([control[key][k] for key in rows])) for k in METRICS}
        delta = {k: means[k] - base_means[k] for k in METRICS}
        quality_pass = all(delta[k] <= ALLOWANCE[k] for k in ("fbd", "span", "outside")) and delta["diversity"] >= ALLOWANCE["diversity"]
        action_names = {name for row in rows.values() for name in row["actions"]}
        counts = {k: sum(row["actions"].get(k, 0) for row in rows.values()) for k in sorted(action_names)}
        ci, negative, positive = (0.0, 0.0), 0, 0
        if method != "control":
            random = np.random.default_rng(22)
            draws = []
            for key, (lost, gained) in pairs[method].items():
                n = sample_counts[method][key]
                probability = np.array([lost, n - lost - gained, gained]) / n
                samples = random.multinomial(n, probability, size=4000)
                draws.append((samples[:, 2] - samples[:, 0]) / n)
                negative += lost
                positive += gained
            ci = np.quantile(np.mean(draws, axis=0), [0.025, 0.975]).tolist()
        summary[method] = {**means, "delta": delta, "quality_pass": quality_pass, "actions": counts,
                           "runs": len(rows), "samples": sum(sample_counts[method].values()),
                           "lost_hits": negative, "gained_hits": positive, "hit_delta_ci": ci}
    return summary


def select(summary):
    selected = {}
    for family, names in FAMILIES.items():
        candidates = [name for name in names if name in summary]
        for variant, eligible in (("all", candidates), ("learned", [n for n in candidates
                                                                     if n.startswith(("learned_", "qwen_", "conditional_"))
                                                                     or n == "priority_learned"])):
            feasible = [n for n in eligible if summary[n]["quality_pass"]]
            if eligible:
                selected[f"{family}_{variant}"] = (max(feasible, key=lambda n: summary[n]["hit"])
                                                       if feasible else None)
    qualified = [name for name, row in summary.items() if row["quality_pass"]]
    selected["overall"] = max(qualified, key=lambda n: (summary[n]["hit"], -summary[n]["fbd"]))
    selected["most_hits"] = max(summary, key=lambda n: summary[n]["hit"])
    return selected


def compare_to_anchor(files, anchor):
    """Use per-sample deltas to compare timing with a matched value-only arm."""
    rng = np.random.default_rng(23)
    groups = {}
    for file in files:
        study = read_json(file)
        for method, per_seed in study["paired_deltas"].items():
            if method == anchor:
                continue
            for seed, delta in per_seed.items():
                matched = np.array(delta) - np.array(study["paired_deltas"][anchor][seed])
                counts = np.bincount(matched + 1, minlength=3)
                boot = rng.multinomial(len(matched), counts / len(matched), size=4000)
                a, b = study["results"][anchor][seed], study["results"][method][seed]
                groups.setdefault(method, []).append((matched.mean(), (boot[:, 2] - boot[:, 0]) / len(matched),
                                                     {key: b[key] - a[key] for key in METRICS[1:]}))
    matches = {}
    for method, rows in groups.items():
        intervals = np.quantile(np.mean([row[1] for row in rows], axis=0), [0.025, 0.975])
        matches[method] = {"hit_delta": float(np.mean([row[0] for row in rows])),
                           "hit_delta_ci": intervals.tolist(),
                           **{key: float(np.mean([row[2][key] for row in rows])) for key in METRICS[1:]}}
    return {"anchor": anchor, "differences": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paired-anchor")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if HERE not in args.out.parents:
        parser.error("Output must stay inside the learned_timing experiment folder")
    results = summarize(args.runs)
    selected = select(results)
    report = {"values": results, "quality_allowance": ALLOWANCE, "selection": selected}
    if args.paired_anchor:
        report["matched_comparison"] = compare_to_anchor(args.runs, args.paired_anchor)
    save_json(args.out, report)
    for method, row in sorted(results.items(), key=lambda item: item[1]["hit"], reverse=True):
        print(f"{method:25} hit {row['hit']:.3%}, change {row['delta']['hit']:+.3%}, "
              f"FBD {row['fbd']:.3f}, span {row['span']:.4f}, quality pass {row['quality_pass']}")
    print("Selection", selected)


if __name__ == "__main__":
    main()
