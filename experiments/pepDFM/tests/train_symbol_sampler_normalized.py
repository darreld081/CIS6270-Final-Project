"""Continue synthetic sampler training with a rescaled Qwen action readout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from compare_symbol_sampling import DRAWS, FAMILIES, HERE, STEPS, digest, make_cases, paired_interval
from train_symbol_sampler_end_to_end import MIX_GRID, heldout_scores, take_step
from train_symbol_sampler_online import (
    ActionLoRA, DRAW_SEEDS, NUM_FEATURES, RANK, case_law, feature_prompts, frozen_qwen_features,
    policy_scores, probabilities, save_adapter, summarize_test,
)

TRAIN_SEEDS = (90107, 90223, 90373, 90437, 90547, 90617, 90731, 90847, 90931, 91009)
VALIDATION_SEED = 92111
HOLDOUT_SEEDS = (93133, 93617)
UPDATES_PER_ROUND = 16
TRAIN_CASES_PER_FAMILY_PER_UPDATE = 8
VALIDATION_CASES_PER_FAMILY = 36
HOLDOUT_CASES_PER_FAMILY = 36
COVARIANCE_SHRINKAGE = 0.2
LEARNING_RATES = {"raw_qwen": 0.004, "rescaled_qwen": 0.025, "lookup": 0.065}
LOGIT_PENALTY = 0.00015


def rescale_features(hidden, shrinkage=COVARIANCE_SHRINKAGE):
    """Reparameterize the Qwen readout in its centered, regularized feature basis."""
    center = hidden.double().mean(dim=0)
    centered = hidden.double() - center
    _, singular, vectors = torch.linalg.svd(centered, full_matrices=False)
    keep = singular > 1e-8 * singular.max()
    eigenvalues = singular[keep].square() / len(hidden)
    regularizer = shrinkage * eigenvalues.mean()
    projection = vectors[keep] / (eigenvalues + regularizer).sqrt()[:, None]
    design = centered @ projection.T
    return torch.column_stack((design, torch.ones(len(hidden), dtype=design.dtype))).float(), center, projection


def mean_absolute_cosine(features):
    unit = F.normalize(features, dim=1)
    similarities = (unit @ unit.T).abs()
    return float((similarities.sum() - similarities.diag().sum()) / (len(unit) * (len(unit) - 1)))


def folded_head(offset_coefficients, center, projection, prior_action_weight):
    coefficients = offset_coefficients.detach().double()
    added_weight = coefficients[:-1] @ projection
    return {"weight": prior_action_weight + added_weight, "bias": coefficients[-1] - added_weight @ center}


def save_folded(head, directory, round_number):
    output = directory / f"round_{round_number}.safetensors"
    stage = output.with_suffix(".safetensors.tmp")
    save_file({k: v.detach().contiguous() for k, v in head.items()}, str(stage),
              metadata={"scope": "Six-bit synthetic action log-odds only", "round": str(round_number)})
    stage.replace(output)
    return {"file": str(output.relative_to(HERE)), "sha256": digest(output)}


def update_delta_policy(features, coefficients, prior_log_odds):
    delta = features @ coefficients
    return (prior_log_odds + delta).sigmoid(), delta


def numpy_policy(p):
    return p.detach().cpu().numpy().astype(np.float64)


def make_training_batch(seed, seen):
    cases = list(make_cases(int(seed), TRAIN_CASES_PER_FAMILY_PER_UPDATE))
    new = {c.seed for c in cases}
    if len(new) != len(cases) or seen.intersection(new):
        raise RuntimeError("A training case seed was reused")
    seen.update(new)
    return [case_law(c) for c in cases]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local Qwen2.5-0.5B-Instruct snapshot")
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = perf_counter()
    prior_path = HERE / "symbol_online_end_to_end_report.json"
    prior = json.loads(prior_path.read_text())
    hashes = {name: digest(args.model_dir / name) for name in prior["qwen_file_sha256"]}
    if hashes != prior["qwen_file_sha256"]:
        raise RuntimeError("The local Qwen files differ from the earlier training run")
    parent_name = prior["validation_selected_qwen"]
    parent_checkpoint = prior["adapter_checkpoints"][int(parent_name.rsplit("_", 1)[1])]
    checkpoint_path = HERE / parent_checkpoint["file"]
    if digest(checkpoint_path) != parent_checkpoint["sha256"]:
        raise RuntimeError("The previous validation-selected adapter changed")

    hidden, base_logits, setup = frozen_qwen_features(args.model_dir, feature_prompts())
    raw = ActionLoRA(hidden.shape[1])
    raw.load_state_dict(load_file(checkpoint_path), strict=True)
    with torch.no_grad():
        parent_logits = raw(hidden, base_logits)
        parent_log_odds = parent_logits[:, 1] - parent_logits[:, 0]
        frozen_log_odds = base_logits[:, 1] - base_logits[:, 0]
        parent_weight = (raw.output[1].double() - raw.output[0].double()) @ raw.input.double() / RANK
    design, center, projection = rescale_features(hidden)
    feature_cosine = {"raw": mean_absolute_cosine(hidden), "rescaled": mean_absolute_cosine(design)}
    coefficients = torch.nn.Parameter(torch.zeros(design.shape[1]))
    previous_table = torch.tensor(prior["selected_table_joint_probabilities"], dtype=torch.float32)
    table_logits = torch.nn.Parameter(torch.logit(previous_table.clamp(1e-6, 1 - 1e-6)))
    optimizers = {
        "raw_qwen": torch.optim.AdamW(raw.parameters(), lr=LEARNING_RATES["raw_qwen"]),
        "rescaled_qwen": torch.optim.AdamW([coefficients], lr=LEARNING_RATES["rescaled_qwen"]),
        "lookup": torch.optim.AdamW([table_logits], lr=LEARNING_RATES["lookup"]),
    }

    validation = [case_law(c) for c in make_cases(VALIDATION_SEED, VALIDATION_CASES_PER_FAMILY)]
    seen = {law.case.seed for law in validation}
    fixed = {"independent": np.zeros(NUM_FEATURES), "fixed_joint": np.ones(NUM_FEATURES),
             "frozen_qwen": numpy_policy(frozen_log_odds.sigmoid()),
             "prior_qwen": numpy_policy(parent_log_odds.sigmoid()), "prior_lookup": numpy_policy(table_logits.sigmoid())}
    mix_values = {f"{p:.2f}": np.full(NUM_FEATURES, p) for p in MIX_GRID}
    mix_validation = policy_scores(validation, mix_values)
    best_mix = min(mix_validation, key=mix_validation.get)
    fixed["constant_mix"] = mix_values[best_mix]
    validation_scores = policy_scores(validation, fixed)
    print(f"Continued from {parent_name}, validation TV {validation_scores['prior_qwen']:.6f}", flush=True)

    policies = dict(fixed)
    directory = HERE / "symbol_normalized_checkpoints"
    raw_directory, rescaled_directory = directory / "raw", directory / "rescaled"
    raw_directory.mkdir(parents=True, exist_ok=True)
    rescaled_directory.mkdir(parents=True, exist_ok=True)
    raw_files = [save_adapter(raw, raw_directory, 0)]
    rescaled_files = [save_folded(folded_head(coefficients, center, projection, parent_weight), rescaled_directory, 0)]
    rounds = []

    for n, seed in enumerate(TRAIN_SEEDS, 1):
        round_start = perf_counter()
        batch_seeds = np.random.SeedSequence(seed).generate_state(UPDATES_PER_ROUND)
        for batch_seed in batch_seeds:
            laws = make_training_batch(batch_seed, seen)
            logits = raw(hidden, base_logits)
            raw_penalty = LOGIT_PENALTY * (logits - base_logits).square().mean()
            take_step(logits.softmax(dim=-1)[:, 1], laws, optimizers["raw_qwen"], raw_penalty)
            p_joint, extra_log_odds = update_delta_policy(design, coefficients, parent_log_odds)
            full_log_odds_delta = extra_log_odds + parent_log_odds - frozen_log_odds
            rescaled_penalty = LOGIT_PENALTY / 4 * full_log_odds_delta.square().mean()
            take_step(p_joint, laws, optimizers["rescaled_qwen"], rescaled_penalty)
            take_step(table_logits.sigmoid(), laws, optimizers["lookup"])

        names = (f"raw_qwen_round_{n}", f"rescaled_qwen_round_{n}", f"lookup_round_{n}")
        current = dict(zip(names, (probabilities(raw, hidden, base_logits),
                                   numpy_policy(update_delta_policy(design, coefficients, parent_log_odds)[0]),
                                   numpy_policy(table_logits.sigmoid())), strict=True))
        policies.update(current)
        validation_scores.update(policy_scores(validation, current))
        raw_files.append(save_adapter(raw, raw_directory, n))
        rescaled_files.append(save_folded(folded_head(coefficients, center, projection, parent_weight), rescaled_directory, n))
        rounds.append({"round": n, "batch_seeds": batch_seeds.tolist(), "seconds": perf_counter() - round_start})
        print(f"Round {n}, validation TV raw {validation_scores[names[0]]:.6f}, "
              f"rescaled {validation_scores[names[1]]:.6f}, lookup {validation_scores[names[2]]:.6f}", flush=True)

    selected = {
        name: min([parent, *(f"{name}_round_{n}" for n in range(1, len(rounds) + 1))], key=validation_scores.get)
        for name, parent in (("raw_qwen", "prior_qwen"), ("rescaled_qwen", "prior_qwen"), ("lookup", "prior_lookup"))
    }
    print(f"Locked validation choices {selected}", flush=True)
    sampled = {"fixed_joint", "constant_mix", "frozen_qwen", "prior_qwen", "prior_lookup", *selected.values()}
    by_repeat, rows = {}, []
    for seed in HOLDOUT_SEEDS:
        holdout = [case_law(c) for c in make_cases(seed, HOLDOUT_CASES_PER_FAMILY)]
        current_seeds = {law.case.seed for law in holdout}
        if seen.intersection(current_seeds) or len(current_seeds) != len(holdout):
            raise RuntimeError("A holdout case seed overlapped an earlier case")
        seen.update(current_seeds)
        repeated = heldout_scores(holdout, policies, sampled)
        for row in repeated:
            row["holdout_seed"] = seed
        rows.extend(repeated)
        by_repeat[str(seed)] = summarize_test(repeated)

    full = summarize_test(rows)
    controls = ("fixed_joint", "constant_mix", "frozen_qwen", "prior_qwen", "prior_lookup",
                selected["raw_qwen"], selected["lookup"])
    comparisons = {}
    for baseline in dict.fromkeys(controls):
        for candidate in dict.fromkeys(selected.values()):
            comparisons[f"{baseline}_to_{candidate}"] = {
                "tv_reduction": full[baseline]["tv"] - full[candidate]["tv"],
                "paired_case_ci95": paired_interval(rows, baseline, candidate),
                "per_holdout_tv_reduction": {key: stats[baseline]["tv"] - stats[candidate]["tv"]
                                             for key, stats in by_repeat.items()},
            }
    if hashes != {name: digest(args.model_dir / name) for name in hashes}:
        raise RuntimeError("Frozen Qwen files changed during the experiment")

    report = {
        "scope": "Longer action-readout training on synthetic six-bit reveal policies",
        "configuration": {"train_seeds": TRAIN_SEEDS, "validation_seed": VALIDATION_SEED, "holdout_seeds": HOLDOUT_SEEDS,
                          "updates_per_round": UPDATES_PER_ROUND, "learning_rates": LEARNING_RATES,
                          "train_cases_per_family_per_update": TRAIN_CASES_PER_FAMILY_PER_UPDATE,
                          "validation_cases_per_family": VALIDATION_CASES_PER_FAMILY,
                          "holdout_cases_per_family_per_repeat": HOLDOUT_CASES_PER_FAMILY,
                          "steps": STEPS, "covariance_shrinkage": COVARIANCE_SHRINKAGE, "logit_penalty": LOGIT_PENALTY,
                          "draws_per_seed_and_case": DRAWS, "draw_seeds": DRAW_SEEDS},
        "runner_sha256": digest(Path(__file__)), "parent_report_sha256": digest(prior_path),
        "parent_qwen_adapter": parent_checkpoint,
        "benchmark_sha256": {name: digest(HERE / name) for name in (
            "compare_symbol_sampling.py", "train_symbol_sampler_online.py", "train_symbol_sampler_end_to_end.py")},
        "qwen_file_sha256": hashes, "qwen_setup": setup, "feature_mean_absolute_cosine": feature_cosine,
        "trainable_parameters": {"raw_qwen": sum(p.numel() for p in raw.parameters()),
                                 "rescaled_qwen": coefficients.numel(), "lookup": table_logits.numel()},
        "raw_adapter_checkpoints": raw_files, "rescaled_adapter_checkpoints": rescaled_files,
        "rounds": rounds, "training_distributions": len(TRAIN_SEEDS) * UPDATES_PER_ROUND * TRAIN_CASES_PER_FAMILY_PER_UPDATE * len(FAMILIES),
        "validation_tv": validation_scores, "validation_selected": selected,
        "validation_selected_constant_joint_probability": float(best_mix), "constant_mix_validation_tv": mix_validation,
        "joint_probabilities": {name: p.tolist() for name, p in policies.items()},
        "holdout": full, "by_holdout": by_repeat, "paired_tv_comparisons": comparisons, "case_metrics": rows,
        "elapsed_seconds": perf_counter() - start,
    }
    output = HERE / "symbol_normalized_training_report.json"
    staged = output.with_suffix(".json.tmp")
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(output)
    print(json.dumps({name: full[name] for name in sorted(sampled)}, indent=2), flush=True)


if __name__ == "__main__":
    run()
