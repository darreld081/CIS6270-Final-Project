"""Compare synthetic reveal order and one-step block repair at matched budgets."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from calibrate_symbol_joint import holdout_panels, metric_row, paired_difference, predict
from compare_symbol_sampling import HERE, WIDTH, WORDS, Case, digest, make_cases
from train_symbol_sampler_online import STATES, TOPOLOGY, case_law

BUDGETS = (2, 4, 8)
VALIDATION_SEED = 106001
VALIDATION_PER_FAMILY = 48
METHODS = ("bernoulli_independent", "balanced_independent", "greedy_dependency", "lookahead_dependency",
           "one_pair_repair", "one_triple_repair", "exact_joint")


def normalized_blocks(weight):
    topo = TOPOLOGY
    totals = np.add.reduceat(weight, topo.block_states)
    if (totals <= 0).any():
        raise RuntimeError("At least one state has no reveal action")
    return weight / totals[topo.block_source]


def best_blocks(cost, allowed):
    topo = TOPOLOGY
    minimum = np.minimum.reduceat(np.where(allowed, cost, np.inf), topo.block_states)
    return normalized_blocks(allowed & (cost <= minimum[topo.block_source] + 1e-12))


def reveal_plans(law):
    """Use the model table to forecast correlation lost by independent commits."""
    topo = TOPOLOGY
    log_error = np.log(np.maximum(law.joint, 1e-250)) - np.log(np.maximum(law.independent, 1e-250))
    local_kl = np.maximum(np.add.reduceat(law.joint * log_error, topo.block_starts), 0)
    future = np.zeros(len(STATES))
    plans = {name: [] for name in ("bernoulli_independent", "balanced_independent", "greedy_dependency", "lookahead_dependency")}
    for steps_left in range(1, max(BUDGETS) + 1):
        rate = 1.0 / steps_left
        independent = rate**topo.reveal_count * (1 - rate)**(topo.remaining_count - topo.reveal_count)
        count = (topo.remaining_count + steps_left - 1) // steps_left
        allowed = topo.reveal_count == count
        balanced = normalized_blocks(allowed)
        greedy = best_blocks(local_kl, allowed)
        expected_future = np.add.reduceat(law.joint * future[topo.destination], topo.block_starts)
        full_cost = local_kl + expected_future
        planned = best_blocks(full_cost, allowed)
        future = np.add.reduceat(planned * full_cost, topo.block_states)
        for name, block in zip(plans, (independent, balanced, greedy, planned), strict=True):
            plans[name].append(block)
    return plans


def propagate(law, steps):
    topo = TOPOLOGY
    state = np.zeros(len(STATES))
    state[-1] = 1.0
    for timing in reversed(steps):
        flow = state[topo.source] * timing[topo.edge_block] * law.independent
        state = np.bincount(topo.destination, weights=flow, minlength=len(STATES))
    return state[topo.word_states]


def block_refresh_matrix(model, block_size):
    """Resample a random block from the toy model conditional given its complement."""
    result = np.zeros((len(WORDS), len(WORDS)))
    same = WORDS[:, None] == WORDS[None, :]
    blocks = list(combinations(range(WIDTH), block_size))
    for block in blocks:
        keep = [i for i in range(WIDTH) if i not in block]
        conditioned = same[:, :, keep].all(axis=-1) * model[None, :]
        result += conditioned / conditioned.sum(axis=1, keepdims=True)
    return result / len(blocks)


def final_laws(law, plans, refresh, budget):
    output = {name: propagate(law, steps[:budget]) for name, steps in plans.items()}
    # The repair uses the same total lookup budget as the non-repair plans.
    before = propagate(law, plans["lookahead_dependency"][:budget - 1])
    output.update({"one_pair_repair": before @ refresh[0], "one_triple_repair": before @ refresh[1],
                   "exact_joint": law.case.prediction})
    if any(not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-10) for p in output.values()):
        raise RuntimeError("A reveal plan failed to complete all six bits")
    return output


def score_cases(cases, calibrator):
    predictions = np.stack([c.prediction for c in cases])
    sources = {"raw": predictions, "calibrated": predict(calibrator, predictions)}
    rows = []
    for i, c in enumerate(cases):
        scores = {}
        for label, entries in sources.items():
            p = entries[i]
            law = case_law(Case(c.family, c.seed, c.truth, p))
            plans = reveal_plans(law)
            refresh = tuple(block_refresh_matrix(p, size) for size in (2, 3))
            for budget in BUDGETS:
                for name, end in final_laws(law, plans, refresh, budget).items():
                    scores[f"{label}_{budget}_{name}"] = {**metric_row(c.truth, end),
                                                       "tv_to_predictor": float(0.5 * np.abs(end - p).sum())}
        rows.append({"family": c.family, "case_seed": c.seed, "scores": scores})
    return rows


def average(rows):
    return {name: {metric: float(np.mean([row["scores"][name][metric] for row in rows])) for metric in values}
            for name, values in rows[0]["scores"].items()}


def main():
    start = perf_counter()
    source = HERE / "symbol_joint_calibration_report.json"
    report = json.loads(source.read_text())
    selected = report["selected_models"]["draws"]
    calibrator = report["candidate_models"][selected]
    validation = list(make_cases(VALIDATION_SEED, VALIDATION_PER_FAMILY))
    validation_metrics = average(score_cases(validation, calibrator))
    chosen = {}
    chosen_marginal = {}
    for label in ("raw", "calibrated"):
        for budget in BUDGETS:
            key = f"{label}_{budget}"
            alternatives = [f"{key}_{name}" for name in METHODS if name != "exact_joint"]
            chosen[key] = min(alternatives, key=lambda name: validation_metrics[name]["tv"])
            marginal = [name for name in alternatives if "repair" not in name]
            chosen_marginal[key] = min(marginal, key=lambda name: validation_metrics[name]["tv"])
    print(f"Validation-selected schedules {chosen}", flush=True)

    panels = holdout_panels()
    validation_seeds = {c.seed for c in validation}
    if any(validation_seeds.intersection(c.seed for c in panel) for panel in panels.values()):
        raise RuntimeError("The budget validation split overlapped a holdout")
    rows = {label: score_cases(cases, calibrator) for label, cases in panels.items()}
    combined = [row for name, panel in rows.items() if name.startswith("matched_") for row in panel]
    results, comparisons = {}, {}
    for panel, cases in {**rows, "matched_combined": combined}.items():
        results[panel] = average(cases)
        comparisons[panel] = {}
        for key, best in chosen.items():
            independent = f"{key}_bernoulli_independent"
            comparisons[panel][key] = {"best_vs_independent": paired_difference(cases, independent, best),
                                       "best_marginal_vs_independent": paired_difference(cases, independent, chosen_marginal[key])}
    out = {
        "scope": "Budget-matched conditional reveal and repair for the synthetic six-bit sampler",
        "configuration": {"budgets": BUDGETS, "validation_seed": VALIDATION_SEED,
                          "validation_per_family": VALIDATION_PER_FAMILY,
                          "repair_budget": "One final conditional refresh replaces one reveal update",
                          "plans": METHODS},
        "runner_sha256": digest(Path(__file__)), "calibration_report_sha256": digest(source),
        "kernel_sha256": digest(HERE / "train_symbol_sampler_online.py"),
        "validation": validation_metrics, "selected_by_validation": chosen,
        "selected_marginal_only_by_validation": chosen_marginal,
        "results_by_panel": results, "paired_tv_comparisons": comparisons,
        "elapsed_seconds": perf_counter() - start,
    }
    output = HERE / "symbol_reveal_budget_report.json"
    stage = output.with_suffix(".json.tmp")
    stage.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(output)
    for key, name in chosen.items():
        r = results["matched_combined"]
        print(f"{key}, {name} TV {r[name]['tv']:.6f}, independent TV {r[key + '_bernoulli_independent']['tv']:.6f}, "
              f"joint TV {r[key + '_exact_joint']['tv']:.6f}", flush=True)


if __name__ == "__main__":
    main()
