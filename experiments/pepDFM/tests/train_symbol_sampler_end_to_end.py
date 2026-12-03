"""Fit the same six-bit action adapter from paired end-to-end distribution feedback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from compare_symbol_sampling import DRAWS, FAMILIES, HERE, STATES, STEPS, digest, make_cases, paired_interval
from train_symbol_sampler_online import (
    ActionLoRA, DRAW_SEEDS, NUM_FEATURES, RANK, TOPOLOGY, case_law, draw, feature_prompts,
    forward, frozen_qwen_features, policy_scores, probabilities, save_adapter, summarize_test, total_variation,
)

TRAIN_SEEDS = (81307, 81421, 81517, 81611)
VALIDATION_SEED = 82457
HOLDOUT_SEED = 83549
UPDATES_PER_ROUND = 12
TRAIN_CASES_PER_FAMILY_PER_UPDATE = 5
VALIDATION_CASES_PER_FAMILY = 16
HOLDOUT_CASES_PER_FAMILY = 24
QWEN_LEARNING_RATE = 0.004
TABLE_LEARNING_RATE = 0.065
TV_SMOOTHING = 0.0001
MIX_GRID = np.linspace(0.0, 1.0, 21)


def global_feedback(law, policy):
    """Propagate paired action effects back from the complete sampling distribution."""
    topo = TOPOLOGY
    visits = forward(law, policy)
    error = visits[-1, topo.word_states] - law.case.truth
    smoothed = np.sqrt(error**2 + TV_SMOOTHING**2)
    continuation = np.zeros(len(STATES))
    continuation[topo.word_states] = 0.5 * error / smoothed
    gradient = np.zeros(NUM_FEATURES)
    for step in reversed(range(STEPS)):
        tail = continuation[topo.destination]
        independent = np.add.reduceat(law.independent * tail, topo.block_starts)
        joint = np.add.reduceat(law.joint * tail, topo.block_starts)
        difference = joint - independent
        feature = law.feature_ids[step]
        timing = topo.timing[step]
        occupied = visits[step, topo.block_source] * timing
        gradient += np.bincount(feature, weights=occupied * difference, minlength=NUM_FEATURES)
        continuation = np.add.reduceat(timing * (independent + policy[feature] * difference), topo.block_states)
    return gradient


def take_step(policy, laws, optimizer, penalty=None):
    # These coefficients are the exact first derivative at the current policy.
    detached = policy.detach().cpu().numpy().astype(np.float64)
    gradient = np.mean([global_feedback(law, detached) for law in laws], axis=0)
    cost = (policy * torch.tensor(gradient, dtype=policy.dtype)).sum()
    if penalty is not None:
        cost = cost + penalty
    optimizer.zero_grad(set_to_none=True)
    cost.backward()
    optimizer.step()


def heldout_scores(laws, policies, sampled):
    rows = []
    for law in laws:
        scores = {}
        for name, policy in policies.items():
            score = {"tv": total_variation(law, policy)}
            if name in sampled:
                counts = sum(draw(law, policy, seed) for seed in DRAW_SEEDS)
                score["sampled_tv"] = float(0.5 * np.abs(counts / counts.sum() - law.case.truth).sum())
            scores[name] = score
        rows.append({"family": law.case.family, "case_seed": law.case.seed, "scores": scores})
    return rows


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local Qwen2.5-0.5B-Instruct snapshot")
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = perf_counter()
    prior_path = HERE / "symbol_online_learning_report.json"
    prior = json.loads(prior_path.read_text())
    hashes = {name: digest(args.model_dir / name) for name in prior["qwen_file_sha256"]}
    if hashes != prior["qwen_file_sha256"]:
        raise RuntimeError("The local-feedback comparison used different frozen Qwen weights")
    if set((*TRAIN_SEEDS, VALIDATION_SEED, HOLDOUT_SEED)) & set((
        *prior["configuration"]["train_seeds"], prior["configuration"]["validation_seed"],
        prior["configuration"]["holdout_seed"],
    )):
        raise RuntimeError("The follow-up requires fresh training and evaluation seeds")
    hidden, frozen_logits, setup = frozen_qwen_features(args.model_dir, feature_prompts())
    adapter = ActionLoRA(hidden.shape[1])
    qwen_optimizer = torch.optim.AdamW(adapter.parameters(), lr=QWEN_LEARNING_RATE)
    table = torch.nn.Parameter(torch.zeros(NUM_FEATURES))
    table_optimizer = torch.optim.AdamW([table], lr=TABLE_LEARNING_RATE)
    validation = [case_law(c) for c in make_cases(VALIDATION_SEED, VALIDATION_CASES_PER_FAMILY)]
    fixed = {"independent": np.zeros(NUM_FEATURES), "fixed_joint": np.ones(NUM_FEATURES)}
    mix_candidates = {f"{p:.2f}": np.full(NUM_FEATURES, p) for p in MIX_GRID}
    mix_scores = policy_scores(validation, mix_candidates)
    best_mix = min(mix_scores, key=mix_scores.get)
    fixed["validation_constant_mix"] = mix_candidates[best_mix]
    qwen = {"qwen_round_0": probabilities(adapter, hidden, frozen_logits)}
    numeric = {"table_round_0": table.detach().sigmoid().numpy().astype(np.float64)}
    validation_scores = policy_scores(validation, {**fixed, **qwen, **numeric})
    directory = HERE / "symbol_online_end_to_end_checkpoints"
    directory.mkdir(exist_ok=True)
    checkpoints = [save_adapter(adapter, directory, 0)]
    rounds = []
    for n, seed in enumerate(TRAIN_SEEDS, 1):
        round_start = perf_counter()
        batches = np.random.SeedSequence(seed).generate_state(UPDATES_PER_ROUND)
        for batch_seed in batches:
            laws = [case_law(c) for c in make_cases(int(batch_seed), TRAIN_CASES_PER_FAMILY_PER_UPDATE)]
            logits = adapter(hidden, frozen_logits)
            penalty = 0.00015 * (logits - frozen_logits).square().mean()
            take_step(logits.softmax(dim=-1)[:, 1], laws, qwen_optimizer, penalty)
            take_step(table.sigmoid(), laws, table_optimizer)
        qwen_name, table_name = f"qwen_round_{n}", f"table_round_{n}"
        qwen[qwen_name] = probabilities(adapter, hidden, frozen_logits)
        numeric[table_name] = table.detach().sigmoid().numpy().astype(np.float64)
        validation_scores.update(policy_scores(validation, {qwen_name: qwen[qwen_name], table_name: numeric[table_name]}))
        checkpoints.append(save_adapter(adapter, directory, n))
        rounds.append({"round": n, "batch_seeds": batches.tolist(), "seconds": perf_counter() - round_start})
        print(f"End-to-end round {n}: Qwen validation TV {validation_scores[qwen_name]:.6f}, "
              f"learned table {validation_scores[table_name]:.6f}", flush=True)
    best_qwen = min(qwen, key=validation_scores.get)
    best_table = min(numeric, key=validation_scores.get)
    print(f"Locked {best_qwen}, {best_table}, constant joint probability {best_mix}", flush=True)

    holdout = [case_law(c) for c in make_cases(HOLDOUT_SEED, HOLDOUT_CASES_PER_FAMILY)]
    policies = {**fixed, **qwen, best_table: numeric[best_table]}
    sampled = {"independent", "fixed_joint", "validation_constant_mix", "qwen_round_0", best_qwen, best_table}
    rows = heldout_scores(holdout, policies, sampled)
    summary = summarize_test(rows)
    comparisons = {}
    for name in qwen:
        for baseline in ("qwen_round_0", "fixed_joint", "validation_constant_mix", best_table):
            comparisons[f"{baseline}_to_{name}"] = {
                "tv_reduction": summary[baseline]["tv"] - summary[name]["tv"],
                "paired_case_ci95": paired_interval(rows, baseline, name),
            }
    if hashes != {name: digest(args.model_dir / name) for name in hashes}:
        raise RuntimeError("Frozen Qwen weights changed during testing")
    report = {
        "scope": "Six-bit synthetic action LoRA trained from exact end-to-end TV gradients",
        "configuration": {"train_seeds": TRAIN_SEEDS, "validation_seed": VALIDATION_SEED, "holdout_seed": HOLDOUT_SEED,
                          "updates_per_round": UPDATES_PER_ROUND,
                          "train_cases_per_family_per_update": TRAIN_CASES_PER_FAMILY_PER_UPDATE,
                          "validation_cases_per_family": VALIDATION_CASES_PER_FAMILY,
                          "holdout_cases_per_family": HOLDOUT_CASES_PER_FAMILY,
                          "qwen_learning_rate": QWEN_LEARNING_RATE, "table_learning_rate": TABLE_LEARNING_RATE,
                          "tv_smoothing": TV_SMOOTHING, "steps": STEPS, "lora_rank": RANK,
                          "draws_per_seed_and_case": DRAWS, "draw_seeds": DRAW_SEEDS},
        "runner_sha256": digest(Path(__file__)), "paired_runner_sha256": digest(HERE / "train_symbol_sampler_online.py"),
        "benchmark_sha256": digest(HERE / "compare_symbol_sampling.py"), "parent_report_sha256": digest(prior_path),
        "qwen_file_sha256": hashes, "qwen_setup": setup,
        "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
        "adapter_checkpoints": checkpoints, "rounds": rounds,
        "validation_tv": validation_scores, "constant_mix_validation_tv": mix_scores,
        "validation_selected_qwen": best_qwen, "validation_selected_table": best_table,
        "validation_selected_constant_joint_probability": float(best_mix),
        "qwen_joint_probabilities": {name: p.tolist() for name, p in qwen.items()},
        "selected_table_joint_probabilities": numeric[best_table].tolist(),
        "holdout": summary, "paired_tv_comparisons": comparisons, "case_metrics": rows,
        "elapsed_seconds": perf_counter() - start,
    }
    out = HERE / "symbol_online_end_to_end_report.json"
    staged = out.with_suffix(".json.tmp")
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(out)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    run()
