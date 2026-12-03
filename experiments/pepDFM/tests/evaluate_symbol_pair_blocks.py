"""Test two-step sampling with joint draws restricted to disjoint pairs of bits."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from calibrate_symbol_joint import (
    PAIR_INDICATORS, holdout_panels, metric_row, paired_difference, predict,
)
from compare_symbol_sampling import (
    BIT_WEIGHTS, COMPATIBLE, DRAWS, HERE, STATES, STATE_WEIGHTS, WIDTH, WORDS, Case, digest, frozen_predictions, make_cases,
)
from evaluate_symbol_reveal_budgets import propagate, reveal_plans
from train_symbol_sampler_online import TOPOLOGY, CaseLaw, case_law

VALIDATION_SEED = 110701
CONFIRMATION_SEED = 111029
VALIDATION_PER_FAMILY = 48
CONFIRMATION_PER_FAMILY = 64
REPLAY_SEEDS = (111121, 111227)
BUDGET = 2
PLAN_NAMES = ("balanced_independent", "greedy_dependency", "lookahead_dependency")
PAIRS = tuple(combinations(range(WIDTH), 2))
PAIR_IDS = {pair: i for i, pair in enumerate(PAIRS)}
BLOCK_REVEALS = TOPOLOGY.new_values[TOPOLOGY.block_starts]
BLOCK_MASKS = BLOCK_REVEALS @ BIT_WEIGHTS


@lru_cache(maxsize=None)
def matchings(sites):
    if not sites:
        return ((),)
    first, rest = sites[0], sites[1:]
    output = list(matchings(rest))
    for second in rest:
        pair_id = PAIR_IDS[first, second]
        remaining = tuple(i for i in rest if i != second)
        output.extend((pair_id, *others) for others in matchings(remaining))
    return tuple(output)


@lru_cache(maxsize=None)
def matching_options(mask):
    sites = tuple(np.flatnonzero(WORDS[mask]))
    options = sorted(matchings(sites), key=len)
    matrix = np.zeros((len(options), len(PAIRS)), dtype=bool)
    for i, option in enumerate(options):
        matrix[i, list(option)] = True
    return matrix


@dataclass(frozen=True)
class PairKernels:
    law: CaseLaw
    marginals: np.ndarray
    pair_cdf: np.ndarray
    chosen: np.ndarray


def pair_kernels(law):
    """Pick the disjoint pairs with the highest total conditional mutual information."""
    topo = TOPOLOGY
    conditional = COMPATIBLE * law.case.prediction[None, :]
    conditional /= conditional.sum(axis=1, keepdims=True)
    marginals = conditional @ WORDS
    tables = (conditional @ PAIR_INDICATORS).reshape(len(STATES), len(PAIRS), 2, 2)
    products = tables.sum(axis=-1)[..., :, None] * tables.sum(axis=-2)[..., None, :]
    pair_information = (tables * (np.log(np.maximum(tables, 1e-250))
                                  - np.log(np.maximum(products, 1e-250)))).sum(axis=(-1, -2))
    ratios = (tables / np.maximum(products, 1e-250)).reshape(len(STATES), len(PAIRS), 4)

    matches = np.zeros((len(topo.block_starts), len(PAIRS)), dtype=bool)
    for mask in np.unique(BLOCK_MASKS):
        rows = BLOCK_MASKS == mask
        choices = matching_options(int(mask))
        information = pair_information[topo.block_source[rows]] @ choices.T
        best = information.max(axis=1, keepdims=True)
        # Prefer fewer pair draws when the information scores agree to numerical precision.
        matches[rows] = choices[(information >= best - 1e-12).argmax(axis=1)]
    paired = law.independent.copy()
    for pair_id, (first, second) in enumerate(PAIRS):
        selected = matches[topo.edge_block, pair_id]
        values = STATES[topo.destination[selected]]
        outcome = 2 * values[:, first] + values[:, second]
        paired[selected] *= ratios[topo.source[selected], pair_id, outcome]
    if not np.allclose(np.add.reduceat(paired, topo.block_starts), 1, rtol=0, atol=1e-10):
        raise RuntimeError("A disjoint-pair outcome distribution failed to normalize")
    pair_cdf = tables.reshape(len(STATES), len(PAIRS), 4).cumsum(axis=-1)
    pair_cdf /= pair_cdf[..., -1:]
    return PairKernels(replace(law, independent=paired), marginals, pair_cdf, matches)


def shifted_block_cdf(timing):
    topo = TOPOLOGY
    cumulative = timing.cumsum()
    after_state = np.r_[topo.block_states[1:] - 1, len(timing) - 1]
    before_state = np.r_[0.0, cumulative[after_state[:-1]]]
    local = np.clip(cumulative - before_state[topo.block_source], 0, 1)
    local[after_state] = 1.0
    return local + topo.block_source


def simulate(kernel, steps, seed, full_joint=False):
    """Draw bits in disjoint pairs (or a full-joint control) on the same timing path."""
    clocks, values, pairs, joints = map(np.random.default_rng, np.random.SeedSequence([
        kernel.law.case.seed, seed,
    ]).spawn(4))
    _, full_cdf = frozen_predictions(kernel.law.case.prediction)
    state = np.full((DRAWS, WIDTH), 2, dtype=np.int64)
    for timing in reversed(steps):
        state_id = state @ STATE_WEIGHTS
        block_u = np.minimum(state_id + clocks.random(DRAWS), np.nextafter(state_id + 1.0, state_id))
        block = np.searchsorted(shifted_block_cdf(timing), block_u, side="right")
        reveal = BLOCK_REVEALS[block]
        if full_joint:
            u = np.minimum(state_id + joints.random(DRAWS), np.nextafter(state_id + 1.0, state_id))
            proposal = WORDS[np.searchsorted(full_cdf, u, side="right") % len(WORDS)]
        else:
            proposal = (values.random(state.shape) < kernel.marginals[state_id]).astype(np.int64)
            for pair_id, (first, second) in enumerate(PAIRS):
                selected = kernel.chosen[block, pair_id]
                if selected.any():
                    u = pairs.random(DRAWS)[selected, None]
                    outcome = (u >= kernel.pair_cdf[state_id[selected], pair_id]).sum(axis=1)
                    proposal[selected, first] = outcome // 2
                    proposal[selected, second] = outcome % 2
        state[reveal] = proposal[reveal]
    if (state == 2).any():
        raise RuntimeError("The sampler left a partial sequence")
    return np.bincount(state @ BIT_WEIGHTS, minlength=len(WORDS))


def score_cases(cases, model, replay_method=None):
    posterior = predict(model, np.stack([c.prediction for c in cases]))
    results = []
    for i, (case, p) in enumerate(zip(cases, posterior, strict=True)):
        law = case_law(Case(case.family, case.seed, case.truth, p))
        restricted = pair_kernels(law)
        plans = reveal_plans(restricted.law)
        full = {name: propagate(restricted.law, plans[name][:BUDGET]) for name in PLAN_NAMES}
        full["exact_joint"] = p
        if any(not np.isclose(end.sum(), 1.0, rtol=0, atol=1e-10) for end in full.values()):
            raise RuntimeError("A pair-block plan did not complete a normalized law")
        scores = {name: {**metric_row(case.truth, end), "tv_to_predictor": float(0.5 * np.abs(end - p).sum())}
                  for name, end in full.items()}
        if replay_method is not None and i % 2 == 0:
            for name, joint in ((replay_method, False), ("exact_joint", True)):
                counts = sum(simulate(restricted, plans[replay_method][:BUDGET], seed, full_joint=joint)
                             for seed in REPLAY_SEEDS)
                scores[name]["sampled_tv"] = metric_row(case.truth, counts / counts.sum())["tv"]
        results.append({"family": case.family, "case_seed": case.seed, "scores": scores})
    return results


def summarize(rows):
    out = {}
    for k in rows[0]["scores"]:
        per_case = [row["scores"][k] for row in rows]
        out[k] = {metric: float(np.mean([s[metric] for s in per_case]))
                  for metric in ("tv", "forward_kl", "pair_tv", "tv_to_predictor")}
        samples = [s["sampled_tv"] for s in per_case if "sampled_tv" in s]
        if samples:
            out[k].update({"sampled_tv": float(np.mean(samples)), "sampled_cases": len(samples)})
    return out


def main():
    start = perf_counter()
    report_path = HERE / "symbol_joint_calibration_report.json"
    calibration = json.loads(report_path.read_text())
    model = calibration["candidate_models"][calibration["selected_models"]["draws"]]
    validation = list(make_cases(VALIDATION_SEED, VALIDATION_PER_FAMILY))
    seen = {c.seed for c in validation}
    validation_scores = summarize(score_cases(validation, model))
    best = min(validation_scores[k]["tv"] for k in PLAN_NAMES)
    selected = next(k for k in PLAN_NAMES if validation_scores[k]["tv"] <= best + 1e-12)
    print(f"Locked pair-block plan {selected}", flush=True)
    panels = {**holdout_panels(), "confirmation": list(make_cases(CONFIRMATION_SEED, CONFIRMATION_PER_FAMILY))}
    all_rows = {}
    for label, cases in panels.items():
        new = {c.seed for c in cases}
        if seen.intersection(new) or len(new) != len(cases):
            raise RuntimeError("Pair-block evaluation reused a case")
        seen.update(new)
        all_rows[label] = score_cases(cases, model, replay_method=selected)
    combined = [r for name, rows in all_rows.items() if name.startswith("matched_") for r in rows]
    rows_by_panel = {**all_rows, "matched_combined": combined}
    out = {"scope": "Two-step six-bit sampling using independent groups of at most two bits",
           "configuration": {"steps": BUDGET, "validation_seed": VALIDATION_SEED,
                             "confirmation_seed": CONFIRMATION_SEED, "validation_per_family": VALIDATION_PER_FAMILY,
                             "confirmation_per_family": CONFIRMATION_PER_FAMILY, "draws_per_seed": DRAWS,
                             "replay_seeds": REPLAY_SEEDS, "replay_selection": "Every second case of each panel"},
           "runner_sha256": digest(Path(__file__)), "calibration_report_sha256": digest(report_path),
           "budget_runner_sha256": digest(HERE / "evaluate_symbol_reveal_budgets.py"),
           "validation": validation_scores, "validation_selected_plan": selected,
           "by_panel": {name: summarize(rows) for name, rows in rows_by_panel.items()},
           "pair_plan_vs_exact_joint": {name: {metric: paired_difference(rows, "exact_joint", selected, metric)
                                               for metric in ("tv", "sampled_tv")}
                                        for name, rows in rows_by_panel.items()},
           "case_metrics": all_rows, "elapsed_seconds": perf_counter() - start}
    output = HERE / "symbol_pair_blocks_report.json"
    stage = output.with_suffix(".json.tmp")
    stage.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(output)
    for name, scores in out["by_panel"].items():
        print(f"{name}, selected two-step pair TV {scores[selected]['tv']:.6f}, full joint TV {scores['exact_joint']['tv']:.6f}",
              flush=True)


if __name__ == "__main__":
    main()
