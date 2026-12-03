"""Test whether an adaptive action gate adds value after six-bit joint calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from calibrate_symbol_joint import JOINT_POLICY, metric_row, overlap_cases, paired_difference, predict, summarize_rows
from compare_symbol_sampling import DRAWS, FAMILIES, HERE, STEPS, Case, digest, make_cases
from train_symbol_sampler_end_to_end import take_step
from train_symbol_sampler_normalized import folded_head, numpy_policy, rescale_features, save_folded, update_delta_policy
from train_symbol_sampler_online import (
    DRAW_SEEDS, NUM_FEATURES, TOPOLOGY, case_law, draw, feature_prompts, forward, frozen_qwen_features, policy_scores,
)

TRAIN_SEEDS = (107551, 107797, 108127, 108347, 108503)
VALIDATION_SEED = 108659
HOLDOUT_SEEDS = (109121, 109511)
OVERLAP_SEED = 110023
UPDATES_PER_ROUND = 12
TRAIN_PER_FAMILY = 7
VALIDATION_PER_FAMILY = 64
HOLDOUT_PER_FAMILY = 64
OVERLAP_PER_FAMILY = 48
INITIAL_JOINT_PROBABILITY = 0.98
QWEN_LEARNING_RATE = 0.035
LOOKUP_LEARNING_RATE = 0.025


def make_laws(cases, calibrator, seen):
    cases = list(cases)
    seeds = {c.seed for c in cases}
    if len(seeds) != len(cases) or seen.intersection(seeds):
        raise RuntimeError("A calibration gate case was reused")
    seen.update(seeds)
    model = predict(calibrator, np.stack([c.prediction for c in cases]))
    return [case_law(Case(c.family, c.seed, c.truth, source)) for c, source in zip(cases, model, strict=True)]


def score(laws, policies, replay):
    rows = []
    for i, law in enumerate(laws):
        values = {}
        for name, p in policies.items():
            final = forward(law, p)[-1, TOPOLOGY.word_states]
            if not np.isclose(final.sum(), 1.0, atol=1e-10, rtol=0):
                raise RuntimeError("A gate did not generate a normalized final law")
            row = metric_row(law.case.truth, final)
            if name in replay and i % 2 == 0:
                counts = sum(draw(law, p, key) for key in DRAW_SEEDS)
                row["sampled_tv"] = metric_row(law.case.truth, counts / counts.sum())["tv"]
            values[name] = row
        rows.append({"family": law.case.family, "case_seed": law.case.seed, "scores": values})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local Qwen2.5-0.5B-Instruct snapshot")
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(4)
    prior_path = HERE / "symbol_normalized_training_report.json"
    calibration_path = HERE / "symbol_joint_calibration_report.json"
    prior = json.loads(prior_path.read_text())
    calibration = json.loads(calibration_path.read_text())
    calibrator = calibration["candidate_models"][calibration["selected_models"]["draws"]]
    hashes = {name: digest(args.model_dir / name) for name in prior["qwen_file_sha256"]}
    if hashes != prior["qwen_file_sha256"]:
        raise RuntimeError("The local Qwen files differ from the prior synthetic run")
    name = prior["validation_selected"]["rescaled_qwen"]
    round_id = int(name.rsplit("_", 1)[1]) if name.startswith("rescaled_qwen_round_") else 0
    checkpoint = prior["rescaled_adapter_checkpoints"][round_id]
    if digest(HERE / checkpoint["file"]) != checkpoint["sha256"]:
        raise RuntimeError("The selected Qwen head differs from the prior run")
    parent = load_file(HERE / checkpoint["file"])
    hidden, logits, setup = frozen_qwen_features(args.model_dir, feature_prompts())
    features, center, projection = rescale_features(hidden)
    original_odds = (logits[:, 1] - logits[:, 0]).double()
    odds = original_odds + hidden.double() @ parent["weight"] + parent["bias"]
    shift = torch.logit(torch.tensor(INITIAL_JOINT_PROBABILITY, dtype=torch.float64)) - odds.mean()
    initial_odds = (odds + shift).float()

    coeff = torch.nn.Parameter(torch.zeros(features.shape[1]))
    table = torch.nn.Parameter(torch.ones(NUM_FEATURES))
    qwen_opt = torch.optim.AdamW([coeff], lr=QWEN_LEARNING_RATE)
    lookup_opt = torch.optim.AdamW([table], lr=LOOKUP_LEARNING_RATE, weight_decay=0.0)
    seen = {row["case_seed"] for panel in calibration["case_metrics"].values() for row in panel}
    validation = make_laws(make_cases(VALIDATION_SEED, VALIDATION_PER_FAMILY), calibrator, seen)

    policies = {"joint": JOINT_POLICY, "previous_qwen": numpy_policy(odds.sigmoid()),
                "qwen_round_0": numpy_policy(initial_odds.sigmoid())}
    validation_scores = policy_scores(validation, policies)
    checkpoints = []
    rounds = []
    for n, seed in enumerate(TRAIN_SEEDS, 1):
        batch_seeds = np.random.SeedSequence(seed).generate_state(UPDATES_PER_ROUND)
        for batch_seed in batch_seeds:
            laws = make_laws(make_cases(int(batch_seed), TRAIN_PER_FAMILY), calibrator, seen)
            p, _ = update_delta_policy(features, coeff, initial_odds)
            take_step(p, laws, qwen_opt, 0.00002 * coeff.square().mean())
            take_step(table, laws, lookup_opt)
            with torch.no_grad():
                table.clamp_(0, 1)
        current = {f"qwen_round_{n}": numpy_policy(update_delta_policy(features, coeff, initial_odds)[0]),
                   f"lookup_round_{n}": numpy_policy(table)}
        policies.update(current)
        validation_scores.update(policy_scores(validation, current))
        head = folded_head(coeff, center, projection, parent["weight"])
        head["bias"] = head["bias"] + parent["bias"] + shift
        checkpoints.append(head)
        rounds.append({"round": n, "batch_seeds": batch_seeds.tolist()})
        print(f"Round {n}, validation TV Qwen {validation_scores[f'qwen_round_{n}']:.6f}, "
              f"lookup {validation_scores[f'lookup_round_{n}']:.6f}", flush=True)
    qwen_name = min((f"qwen_round_{r}" for r in range(1, len(TRAIN_SEEDS) + 1)), key=validation_scores.get)
    lookup_name = min((f"lookup_round_{r}" for r in range(1, len(TRAIN_SEEDS) + 1)), key=validation_scores.get)
    chosen = min(("joint", qwen_name, lookup_name), key=validation_scores.get)
    print(f"Locked on validation {qwen_name}, {lookup_name}, best overall {chosen}", flush=True)
    directory = HERE / "symbol_calibrated_gate_checkpoints"
    directory.mkdir(exist_ok=True)
    chosen_round = int(qwen_name.rsplit("_", 1)[1])
    checkpoint_out = save_folded(checkpoints[chosen_round - 1], directory, chosen_round)

    case_panels = {f"matched_{seed}": make_cases(seed, HOLDOUT_PER_FAMILY) for seed in HOLDOUT_SEEDS}
    case_panels["overlap"] = overlap_cases(OVERLAP_SEED, OVERLAP_PER_FAMILY)
    all_rows = {}
    for key, cases in case_panels.items():
        laws = make_laws(cases, calibrator, seen)
        all_rows[key] = score(laws, policies, {"joint", qwen_name, lookup_name})
    combined = [row for name, rows in all_rows.items() if name.startswith("matched_") for row in rows]
    panels = {**all_rows, "matched_combined": combined}
    summaries = {key: summarize_rows(rows) for key, rows in panels.items()}
    comparison = {key: {name: {metric: paired_difference(rows, "joint", name, metric)
                              for metric in ("tv", "sampled_tv")} for name in (qwen_name, lookup_name)}
                  for key, rows in panels.items()}
    if hashes != {name: digest(args.model_dir / name) for name in hashes}:
        raise RuntimeError("Frozen Qwen changed during the gate test")
    report = {
        "scope": "Evaluate trained action gates on calibrated synthetic six-bit tables",
        "configuration": {"train_seeds": TRAIN_SEEDS, "validation_seed": VALIDATION_SEED, "holdout_seeds": HOLDOUT_SEEDS,
                          "overlap_seed": OVERLAP_SEED, "updates_per_round": UPDATES_PER_ROUND,
                          "training_per_family_per_update": TRAIN_PER_FAMILY, "validation_per_family": VALIDATION_PER_FAMILY,
                          "heldout_per_family": HOLDOUT_PER_FAMILY, "overlap_per_family": OVERLAP_PER_FAMILY,
                          "initial_target_joint_probability": INITIAL_JOINT_PROBABILITY, "steps": STEPS,
                          "draw_seeds": DRAW_SEEDS, "replay_draws_per_seed": DRAWS},
        "runner_sha256": digest(Path(__file__)), "calibration_report_sha256": digest(calibration_path),
        "prior_report_sha256": digest(prior_path), "qwen_file_sha256": hashes, "qwen_setup": setup,
        "selected_checkpoint": checkpoint_out, "training_rounds": rounds,
        "joint_probabilities": {name: p.tolist() for name, p in policies.items()},
        "validation_tv": validation_scores, "validation_qwen": qwen_name, "validation_lookup": lookup_name,
        "validation_best_overall": chosen, "results_by_panel": summaries,
        "paired_tv_comparisons": comparison, "case_metrics": all_rows, "elapsed_seconds": perf_counter() - start,
    }
    output = HERE / "symbol_calibrated_gate_report.json"
    staged = output.with_suffix(".json.tmp")
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(output)
    summary = summaries["matched_combined"]
    print(json.dumps({key: summary[key] for key in ("joint", "previous_qwen", qwen_name, lookup_name)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
