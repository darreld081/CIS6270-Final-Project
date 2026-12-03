"""Preserve a calibrated six-bit distribution with selective three-bit draws."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from calibrate_symbol_joint import metric_row, overlap_cases, paired_difference, predict, shifted_cases
from compare_symbol_sampling import DRAWS, HERE, STATES, WORDS, Case, digest, make_cases
from evaluate_symbol_pair_blocks import pair_kernels
from evaluate_symbol_reveal_budgets import best_blocks, reveal_plans
from train_symbol_sampler_online import TOPOLOGY, CaseLaw, case_law

BUDGET = 2
PER_FAMILY = 64
MATCHED_SEED = 113293
OVERLAP_SEED = 113117
SHIFT_SEED = 113611
REPLAY_SEEDS = (114013, 114031)
TOLERANCES = {"adaptive_exact": 1e-10, "adaptive_tv_0.005": 0.005, "adaptive_tv_0.02": 0.02}


@dataclass(frozen=True)
class Plan:
    law: CaseLaw
    timing: list[np.ndarray]
    triple: np.ndarray


def adaptive_plan(pair_law, tolerance):
    """Minimize expected three-bit draws subject to a per-update TV tolerance."""
    topo = TOPOLOGY
    gap = 0.5 * np.add.reduceat(np.abs(pair_law.joint - pair_law.independent), topo.block_starts)
    require_joint = gap > tolerance
    if (require_joint & (topo.reveal_count < 3)).any():
        raise RuntimeError("A pair law differed from its exact two-bit conditional")
    proposal = np.where(require_joint[topo.edge_block], pair_law.joint, pair_law.independent)
    future = np.zeros(len(STATES))
    timing = []
    for remaining_steps in range(1, BUDGET + 1):
        size = (topo.remaining_count + remaining_steps - 1) // remaining_steps
        allowed = topo.reveal_count == size
        continuation = np.add.reduceat(proposal * future[topo.destination], topo.block_starts)
        cost = require_joint + continuation
        selected = best_blocks(cost, allowed)
        future = np.add.reduceat(selected * cost, topo.block_states)
        timing.append(selected)
    return Plan(replace(pair_law, independent=proposal), timing, require_joint)


def evaluate(plan):
    topo = TOPOLOGY
    # The second row tracks mass that has never used a three-bit draw.
    state = np.zeros((2, len(STATES)))
    state[:, -1] = 1.0
    used = 0.0
    for timing in reversed(plan.timing):
        used += (state[0, topo.block_source] * timing * plan.triple).sum()
        probability = timing[topo.edge_block] * plan.law.independent
        safe = probability * ~plan.triple[topo.edge_block]
        state = np.stack([np.bincount(topo.destination, weights=state[j, topo.source] * weights,
                                      minlength=len(STATES)) for j, weights in enumerate((probability, safe))])
    end = state[0, topo.word_states]
    if not np.isclose(end.sum(), 1.0, rtol=0, atol=1e-10):
        raise RuntimeError("The width plan failed to generate complete outcomes")
    return end, float(used), float(state[1, topo.word_states].sum())


def simulate(plan, seed):
    topo = TOPOLOGY
    rng = np.random.default_rng([plan.law.case.seed, seed])
    boundaries = np.r_[np.flatnonzero(np.diff(topo.source)), len(topo.source) - 1]
    state = np.full(DRAWS, len(STATES) - 1, dtype=np.int64)
    used = 0
    for timing in reversed(plan.timing):
        edge_p = timing[topo.edge_block] * plan.law.independent
        cumulative = edge_p.cumsum()
        prior = np.r_[0.0, cumulative[boundaries[:-1]]]
        conditional = np.clip(cumulative - prior[topo.source], 0, 1)
        conditional[boundaries] = 1.0
        u = np.minimum(state + rng.random(DRAWS), np.nextafter(state + 1.0, state))
        edge = np.searchsorted(topo.source + conditional, u, side="right")
        used += int(plan.triple[topo.edge_block[edge]].sum())
        state = topo.destination[edge]
    marginal = np.bincount(state, minlength=len(STATES))[topo.word_states]
    if marginal.sum() != DRAWS:
        raise RuntimeError("A sampled word remained incomplete")
    return marginal, used


def collect(cases, correction, pair_timing):
    p = predict(correction, np.stack([c.prediction for c in cases]))
    rows = []
    for i, (case, vector) in enumerate(zip(cases, p, strict=True)):
        model = case_law(Case(case.family, case.seed, case.truth, vector))
        pairs = pair_kernels(model).law
        timing = reveal_plans(pairs)[pair_timing][:BUDGET]
        pair = Plan(pairs, timing, np.zeros(len(TOPOLOGY.reveal_count), dtype=bool))
        full = Plan(replace(model, independent=model.joint), timing, TOPOLOGY.reveal_count >= 3)
        plans = {"pair_only": pair, "full_joint": full,
                 **{name: adaptive_plan(pairs, eps) for name, eps in TOLERANCES.items()}}
        scores = {}
        for name, plan in plans.items():
            final, used, no_triple = evaluate(plan)
            discrepancy = metric_row(vector, final)["tv"]
            if name in TOLERANCES and discrepancy > BUDGET * TOLERANCES[name] + 1e-10:
                raise RuntimeError("The adaptive transition exceeded its allowed probability error")
            row = {**metric_row(case.truth, final), "tv_to_predictor": discrepancy,
                   "expected_triple_draws": used, "no_triple_probability": no_triple}
            if i % 3 == 0 and name in ("pair_only", "adaptive_exact", "full_joint"):
                samples = [simulate(plan, seed) for seed in REPLAY_SEEDS]
                counts = sum(a for a, _ in samples)
                row["sampled_tv"] = metric_row(case.truth, counts / counts.sum())["tv"]
                row["sampled_triple_draws"] = sum(n for _, n in samples) / (DRAWS * len(REPLAY_SEEDS))
            scores[name] = row
        rows.append({"family": case.family, "case_seed": case.seed, "scores": scores})
    return rows


def summarize(rows):
    output = {}
    for name in rows[0]["scores"]:
        scores = [row["scores"][name] for row in rows]
        output[name] = {key: float(np.mean([s[key] for s in scores if key in s])) for key in scores[0]}
        output[name]["sampled_cases"] = sum("sampled_tv" in s for s in scores)
    return output


def main():
    start = perf_counter()
    calibration_path = HERE / "symbol_joint_calibration_report.json"
    pair_path = HERE / "symbol_pair_blocks_report.json"
    calibration = json.loads(calibration_path.read_text())
    pairs = json.loads(pair_path.read_text())
    correction = calibration["candidate_models"][calibration["selected_models"]["draws"]]
    pair_timing = pairs["validation_selected_plan"]
    seen = {row["case_seed"] for rows in pairs["case_metrics"].values() for row in rows}
    cases = {"matched": list(make_cases(MATCHED_SEED, PER_FAMILY)),
             "overlap": list(overlap_cases(OVERLAP_SEED, PER_FAMILY)),
             "scale_shift": list(shifted_cases(SHIFT_SEED, PER_FAMILY))}
    evaluations = {}
    for label, panel in cases.items():
        ids = {c.seed for c in panel}
        if seen.intersection(ids) or len(ids) != len(panel):
            raise RuntimeError("Adaptive-width testing reused a case seed")
        seen.update(ids)
        evaluations[label] = collect(panel, correction, pair_timing)
    results = {label: summarize(rows) for label, rows in evaluations.items()}
    differences = {label: {name: paired_difference(rows, "pair_only", name) for name in TOLERANCES}
                   for label, rows in evaluations.items()}
    report = {
        "scope": "Selective full-joint fallback for synthetic six-bit pair sampling",
        "configuration": {"steps": BUDGET, "matched_seed": MATCHED_SEED, "overlap_seed": OVERLAP_SEED,
                          "scale_shift_seed": SHIFT_SEED, "per_family": PER_FAMILY, "tolerances": TOLERANCES,
                          "replay_seeds": REPLAY_SEEDS, "draws_per_seed": DRAWS,
                          "replay_selection": "Every third case in each panel"},
        "runner_sha256": digest(Path(__file__)), "calibration_report_sha256": digest(calibration_path),
        "pair_report_sha256": digest(pair_path), "pair_runner_sha256": digest(HERE / "evaluate_symbol_pair_blocks.py"),
        "by_panel": results, "paired_vs_pair_only": differences, "case_metrics": evaluations,
        "elapsed_seconds": perf_counter() - start,
    }
    output = HERE / "symbol_adaptive_width_report.json"
    stage = output.with_suffix(".json.tmp")
    stage.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(output)
    for panel, summary in results.items():
        print(f"{panel}, TV and mean three-bit draws " + str({name: (round(r['tv'], 6), round(r['expected_triple_draws'], 4))
                                                                for name, r in summary.items()}), flush=True)


if __name__ == "__main__":
    main()
