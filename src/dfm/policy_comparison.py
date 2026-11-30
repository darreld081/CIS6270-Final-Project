"""Explicit metric contracts for policy screening and paired confirmation.

Screening uses point estimates, not a statistical equivalence claim. Confirmation
uses paired denoiser/seed blocks and multiplicity-adjusted, one-sided bootstrap
bounds. Raw sequence rows from two samplers are never assumed to be paired.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


METRIC_DIRECTIONS = {
    "hit_rate_mean": "max",
    "half1_hit_rate_mean": "max",
    "half2_hit_rate_mean": "max",
    **{f"{scope}_kmer_jsd_mean.{k}": "min"
       for scope in ("full", "outside", "spanning") for k in (3, 4, 6)},
    "fbd_mean": "min",
    "k562_prob_mean": "max",
    "diversity_mean": "max",
    "unique_mean": "max",
    "memorization_mean": "min",
    "valid_fraction": "max",
    "gc_abs_difference_mean": "min",
    "gc_std_ratio_error_mean": "min",
    "ms_per_seq_mean": "min",
}


def metric_value(summary: dict, path: str) -> float:
    value = summary
    for part in path.split("."):
        value = value[part]
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite metric: {path}")
    return value


def validate_contract(contract: dict) -> dict:
    if not isinstance(contract, dict) or contract.get("version") != 1:
        raise ValueError("metric contract version must be 1")
    comparators = contract.get("comparators", [])
    if not isinstance(comparators, list) or not comparators or any(not isinstance(x, str) or not x for x in comparators):
        raise ValueError("contract must name comparators explicitly")
    if len(set(comparators)) != len(comparators):
        raise ValueError("duplicate comparator names")
    metrics = contract.get("metrics", {})
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("contract must specify metrics")
    if not isinstance(contract.get("require_all_metrics", True), bool):
        raise ValueError("require_all_metrics must be an explicit boolean")
    if contract.get("require_all_metrics", True) and set(metrics) != set(METRIC_DIRECTIONS):
        raise ValueError("all-metric contract must cover the complete metric registry")
    for name, spec in metrics.items():
        if name not in METRIC_DIRECTIONS or not isinstance(spec, dict) or spec.get("direction") != METRIC_DIRECTIONS[name]:
            raise ValueError(f"unknown metric or incorrect direction: {name}")
        margin = spec.get("noninferiority_margin")
        if isinstance(margin, bool) or not isinstance(margin, (float, int)) or not math.isfinite(margin) or margin < 0:
            raise ValueError(f"invalid noninferiority margin: {name}")
    if contract.get("improvement_metric") not in metrics:
        raise ValueError("improvement_metric must be one of the contracted metrics")
    minimum = contract.get("minimum_improvement")
    if isinstance(minimum, bool) or not isinstance(minimum, (float, int)) or not math.isfinite(minimum) or minimum < 0:
        raise ValueError("minimum_improvement must be finite and nonnegative")
    alpha = contract.get("alpha", 0.05)
    if not isinstance(alpha, (float, int)) or not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    return contract


def _gains(candidate: dict, comparators: dict, contract: dict) -> np.ndarray:
    return np.asarray([
        [(metric_value(candidate, name) - metric_value(comparators[comp], name))
         * (1 if spec["direction"] == "max" else -1)
         for name, spec in contract["metrics"].items()]
        for comp in contract["comparators"]
    ], dtype=np.float64)


def assess_policy(summary: dict, comparators: dict, contract: dict) -> dict:
    """Positive gain is always favorable. Missing metrics fail closed."""
    validate_contract(contract)
    try:
        gains = _gains(summary, comparators, contract)
    except (KeyError, TypeError, ValueError) as exc:
        return {"qualifies": False, "noninferior": False, "improves": False,
                "reason": f"missing or invalid comparison data: {exc}", "comparisons": {}}
    names = list(contract["metrics"])
    target = names.index(contract["improvement_metric"])
    comparisons = {}
    for i, comp in enumerate(contract["comparators"]):
        comparisons[comp] = {
            name: {"gain": float(gains[i, j]),
                   "noninferior": bool(gains[i, j] >= -spec["noninferiority_margin"] - 1e-12)}
            for j, (name, spec) in enumerate(contract["metrics"].items())
        }
    noninferior = all(x["noninferior"] for c in comparisons.values() for x in c.values())
    improves = bool((gains[:, target] > contract["minimum_improvement"] + 1e-12).all())
    return {"qualifies": noninferior and improves, "noninferior": noninferior,
            "improves": improves, "comparisons": comparisons,
            "worst_target_gain": float(gains[:, target].min()),
            "reason": "qualifies on validation point estimates" if noninferior and improves
            else "noninferiority or improvement requirement failed"}


def select_noninferior_policy(candidates: list[dict], comparators: dict, contract: dict) -> dict:
    validate_contract(contract)
    # A malformed comparator must not silently eliminate every candidate.
    for comp in contract["comparators"]:
        if comp not in comparators:
            raise ValueError(f"missing comparator: {comp}")
        for name in contract["metrics"]:
            metric_value(comparators[comp], name)
    assessments = [{"name": c["name"], **assess_policy(c["summary"], comparators, contract)}
                   for c in candidates]
    eligible = [(c, a) for c, a in zip(candidates, assessments) if a["qualifies"]]
    winner = None
    if eligible:
        candidate, assessment = max(eligible, key=lambda pair: (
            pair[1]["worst_target_gain"], -pair[0].get("ast_nodes", 0), pair[0]["name"]))
        winner = {**candidate, "feasible": True, "assessment": assessment}
    return {"winner": winner, "any_feasible": bool(eligible),
            "num_feasible": len(eligible), "num_candidates": len(candidates),
            "contract": contract, "assessments": assessments,
            "evidence": "validation_point_estimates_only",
            "all_metrics_covered": set(contract["metrics"]) == set(METRIC_DIRECTIONS),
            "reason": "qualifying candidate found" if winner else "no qualifying policy"}


def confirm_policy(candidate_blocks: dict[str, dict[str, dict]],
                   comparator_blocks: dict[str, dict[str, dict[str, dict]]],
                   contract: dict, *, num_resamples: int = 50_000, seed: int = 0) -> dict[str, Any]:
    """Bootstrap expected per-run metric gains, pairing checkpoint and seed IDs.

    Inputs map checkpoint -> seed -> summary. A comparator adds an outer method
    key. Both samplers must have exactly the same blocks; partial joins are errors.
    Denoisers and shared seed IDs are resampled as crossed factors, preserving
    common-random-seed dependence across denoisers as well as across methods.
    Bonferroni adjustment covers all comparator/metric lower bounds, including the
    predeclared improvement metric. This is an approximate bootstrap assessment,
    not an assertion of population equivalence from nonsignificant differences.
    """
    validate_contract(contract)
    if num_resamples < 1:
        raise ValueError("num_resamples must be positive")
    denoisers = sorted(candidate_blocks)
    if not denoisers:
        raise ValueError("no confirmation blocks")
    seeds = sorted(candidate_blocks[denoisers[0]])
    if not seeds:
        raise ValueError("no sampling-seed blocks")
    expected = {d: set(seeds) for d in denoisers}
    if {d: set(s) for d, s in candidate_blocks.items()} != expected:
        raise ValueError("each denoiser must use the same sampling seeds")
    for comp in contract["comparators"]:
        blocks = comparator_blocks.get(comp, {})
        if {d: set(s) for d, s in blocks.items()} != expected:
            raise ValueError(f"unmatched confirmation blocks for {comp}")
    gains = np.asarray([[
        _gains(candidate_blocks[d][s],
               {c: comparator_blocks[c][d][s] for c in contract["comparators"]}, contract)
        for s in seeds] for d in denoisers])
    rng = np.random.default_rng(seed)
    draws = np.empty((num_resamples, len(contract["comparators"]), len(contract["metrics"])))
    for start in range(0, num_resamples, 256):
        stop = min(start + 256, num_resamples)
        ds = rng.integers(len(denoisers), size=(stop - start, len(denoisers)))
        ss = rng.integers(len(seeds), size=(stop - start, len(seeds)))
        draws[start:stop] = gains[ds[:, :, None], ss[:, None, :]].mean(axis=(1, 2))
    tests = len(contract["comparators"]) * len(contract["metrics"])
    tail = contract.get("alpha", 0.05) / tests
    lower = np.quantile(draws, tail, axis=0)
    point = gains.mean(axis=(0, 1))
    enough_blocks = len(denoisers) >= 2 and len(seeds) >= 2
    enough_draws = num_resamples * tail >= 10
    names = list(contract["metrics"])
    target = names.index(contract["improvement_metric"])
    noninferior = all(lower[i, j] >= -spec["noninferiority_margin"] - 1e-12
                     for i in range(len(contract["comparators"]))
                     for j, spec in enumerate(contract["metrics"].values()))
    improves = bool((lower[:, target] > contract["minimum_improvement"] + 1e-12).all())
    return {
        "qualifies": bool(enough_blocks and enough_draws and noninferior and improves),
        "noninferior": bool(noninferior), "improves": improves,
        "sufficient_blocks": enough_blocks, "sufficient_tail_resolution": enough_draws,
        "all_metrics_covered": set(contract["metrics"]) == set(METRIC_DIRECTIONS),
        "method": "paired crossed-factor percentile bootstrap; Bonferroni one-sided lower bounds",
        "alpha": contract.get("alpha", 0.05), "per_bound_tail_probability": tail,
        "num_resamples": num_resamples, "denoisers": denoisers, "sampling_seeds": seeds,
        "comparisons": {comp: {name: {"gain": float(point[i, j]),
                                      "gain_lower_bound": float(lower[i, j]),
                                      "noninferior": bool(lower[i, j] >= -spec["noninferiority_margin"] - 1e-12)}
                               for j, (name, spec) in enumerate(contract["metrics"].items())}
                        for i, comp in enumerate(contract["comparators"])},
        "limitations": "Approximate bounds; few denoisers limit precision. Sequence rows are not paired. "
                        "A test set previously inspected during development is exploratory evidence.",
    }
