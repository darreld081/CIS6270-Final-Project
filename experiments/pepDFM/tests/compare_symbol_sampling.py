"""Compare reveal policies on six-bit toy distributions with known probabilities."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
WIDTH = 6
WORD_IDS = np.arange(2**WIDTH)
BIT_WEIGHTS = 2 ** np.arange(WIDTH)
STATE_WEIGHTS = 3 ** np.arange(WIDTH)
WORDS = (WORD_IDS[:, None] // BIT_WEIGHTS) % 2
STATES = (np.arange(3**WIDTH)[:, None] // STATE_WEIGHTS) % 3
COMPATIBLE = ((STATES[:, None] == 2) | (STATES[:, None] == WORDS[None])).all(axis=-1)
FAMILIES = ("independent bits", "paired bits", "three-bit interactions")
STEPS = 8
DRAWS = 8192
VALIDATION_SEED = 41013
HOLDOUT_SEED = 51719
VALIDATION_STREAMS = (61031, 61043)
HOLDOUT_STREAMS = (62297, 62303, 62311, 62323)
VALIDATION_CASES_PER_FAMILY = 6
HOLDOUT_CASES_PER_FAMILY = 12


@dataclass(frozen=True)
class Policy:
    early_joint: float = 0.0
    late_joint: float = 0.0
    shared_clock: float = 0.0


OPTIONS = {
    "independent": Policy(),
    "always_joint": Policy(1.0, 1.0),
    "half_joint": Policy(0.5, 0.5),
    "early_joint": Policy(1.0, 0.0),
    "late_joint": Policy(0.0, 1.0),
    "shared_timing": Policy(shared_clock=0.25),
}


@dataclass(frozen=True)
class Case:
    family: str
    seed: int
    truth: np.ndarray
    prediction: np.ndarray


def distribution(energy):
    weight = np.exp(energy - energy.max())
    return weight / weight.sum()


def make_cases(seed, n_per_family):
    """Use the same case recipe on independent validation and holdout seeds."""
    spin = 2 * WORDS - 1
    for family_id, family in enumerate(FAMILIES):
        for i in range(n_per_family):
            case_seed = int(np.random.SeedSequence([seed, family_id, i]).generate_state(1)[0])
            rng = np.random.default_rng(case_seed)
            fields = rng.normal(0, 0.25, size=WIDTH)
            energy = spin @ fields
            if family_id == 0:
                yield Case(family, case_seed, distribution(energy), distribution(energy))
                continue
            order = rng.permutation(WIDTH)
            groups = order.reshape(3, 2) if family_id == 1 else order.reshape(2, 3)
            terms = np.prod(spin[:, groups], axis=2)
            coupling = rng.uniform(0.55, 1.35, size=len(groups)) * rng.choice([-1, 1], size=len(groups))
            truth = energy + terms @ coupling
            prediction = (spin @ (fields + rng.normal(0, 0.035, size=WIDTH))
                          + terms @ (coupling * rng.uniform(0.65, 1.55, size=len(groups))))
            yield Case(family, case_seed, distribution(truth), distribution(prediction))


def frozen_predictions(probability):
    posterior = COMPATIBLE * probability[None, :]
    posterior /= posterior.sum(axis=1, keepdims=True)
    cdf = np.cumsum(posterior, axis=1)
    cdf /= cdf[:, -1:]
    shifted = (np.arange(len(cdf))[:, None] + cdf).ravel()
    return posterior @ WORDS, shifted


def sample(predictions, policy, case_seed, stream, draws=DRAWS, steps=STEPS):
    """Run the masked reveal process with paired random streams across policies."""
    marginal, shifted_cdf = predictions
    clocks, values, choices, joint = map(np.random.default_rng, np.random.SeedSequence([case_seed, stream]).spawn(4))
    state = np.full((draws, WIDTH), 2, dtype=np.int64)
    for step in range(steps):
        state_id = state @ STATE_WEIGHTS
        clock = clocks.random(state.shape)
        if policy.shared_clock > 0.0 and step + 1 < steps:
            shared = choices.random(draws) < policy.shared_clock
            clock[shared] = clock[shared, :1]
        reveal = (state == 2) & (clock < 1 / (steps - step))
        proposal = (values.random(state.shape) < marginal[state_id]).astype(np.int64)
        weight = policy.early_joint if step < steps / 2 else policy.late_joint
        if weight > 0.0:
            # Draw only the chosen block's values from the fixed conditional table.
            use_joint = reveal.sum(axis=1) > 1
            if weight < 1.0:
                use_joint &= choices.random(draws) < weight
            u = joint.random(draws)[use_joint]
            index = np.searchsorted(shifted_cdf, state_id[use_joint] + u, side="right")
            proposal[use_joint] = WORDS[index % len(WORDS)]
        state[reveal] = proposal[reveal]
    valid = ((state == 0) | (state == 1)).all(axis=1)
    return np.where(valid, state @ BIT_WEIGHTS, len(WORDS))


def case_scores(case, policies, streams):
    counts = {name: np.zeros(len(WORDS) + 1, dtype=np.int64) for name in policies}
    runtime = dict.fromkeys(policies, 0.0)
    distinct = dict.fromkeys(policies, 0)
    predictions = frozen_predictions(case.prediction)
    for stream in streams:
        ordering = np.random.default_rng([case.seed, stream, 211]).permutation(list(policies))
        for name in ordering:
            start = perf_counter()
            sampled = sample(predictions, policies[name], case.seed, stream)
            runtime[name] += perf_counter() - start
            observed = np.bincount(sampled, minlength=len(WORDS) + 1)
            counts[name] += observed
            distinct[name] += int(np.count_nonzero(observed[:-1]))
    target = np.r_[case.truth, 0.0]
    return {name: {
        "tv": float(np.abs(counts[name] / (DRAWS * len(streams)) - target).sum() / 2),
        "valid": int(counts[name][:-1].sum()), "distinct_per_batch_total": distinct[name],
        "sampling_seconds": runtime[name],
    } for name in policies}


def validation_summary():
    results = {family: [] for family in FAMILIES}
    for case in make_cases(VALIDATION_SEED, VALIDATION_CASES_PER_FAMILY):
        results[case.family].append(case_scores(case, OPTIONS, VALIDATION_STREAMS))
    return {family: {name: float(np.mean([r[name]["tv"] for r in rows])) for name in OPTIONS}
            for family, rows in results.items()}


def qwen_choices(model_dir, validation):
    """Ask the frozen local model to choose from validation evidence only."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=torch.float32).eval()
    load_seconds = perf_counter() - start
    labels = tuple("ABCDEF")
    answer_ids = [[tokenizer.encode(prefix + label, add_special_tokens=False) for prefix in ("", " ")]
                  for label in labels]
    if any(len(ids) != 1 for pair in answer_ids for ids in pair):
        raise RuntimeError("Expected each decision code to be one token")
    ids = torch.tensor([[v[0] for v in pair] for pair in answer_ids])
    choices, prompts = {}, []
    start = perf_counter()
    for family, metrics in validation.items():
        evidence = {name: 0.0 for name in OPTIONS}
        for order in (tuple(OPTIONS), tuple(reversed(OPTIONS))):
            lines = [f"{label}: {round(10000 * metrics[name])} error points"
                     for label, name in zip(labels, order, strict=True)]
            body = (
                "Select the option with the smallest validation error. Smaller numbers are better. "
                "Read all six numbers, then answer with one option letter. "
                "For example, if A has 142 points and B has 63 points, choose B.\n\n"
                + "\n".join(lines) + "\n\nWhich option has the lowest error?"
            )
            tokens = tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=True,
                                                   add_generation_prompt=True, return_tensors="pt", return_dict=True)
            with torch.inference_mode():
                logits = model(**tokens, logits_to_keep=1, use_cache=False).logits[0, -1]
                scores = torch.log_softmax(torch.logsumexp(logits[ids], dim=-1), dim=-1).tolist()
            for name, score in zip(order, scores, strict=True):
                evidence[name] += score
            prompts.append({"family": family, "options_in_order": order, "prompt": body,
                            "allowed_code_log_probabilities": dict(zip(labels, scores, strict=True))})
        choices[family] = max(evidence, key=evidence.get)
    return choices, {"load_seconds": load_seconds, "planning_seconds": perf_counter() - start,
                     "model_calls": len(prompts), "prompts": prompts}


def paired_interval(rows, reference, candidate):
    rng = np.random.default_rng(75419)
    blocks = []
    for family in FAMILIES:
        values = np.array([r["scores"][reference]["tv"] - r["scores"][candidate]["tv"]
                           for r in rows if r["family"] == family])
        blocks.append(values[rng.integers(0, len(values), size=(4000, len(values)))])
    sampled = np.concatenate(blocks, axis=1).mean(axis=1)
    return np.quantile(sampled, (0.025, 0.975)).tolist()


def summarize(rows, qwen):
    n_batches = len(rows) * len(HOLDOUT_STREAMS)
    summary = {}
    for name in rows[0]["scores"]:
        scores = [r["scores"][name] for r in rows]
        elapsed = sum(s["sampling_seconds"] for s in scores)
        overhead = qwen["load_seconds"] + qwen["planning_seconds"] if name == "qwen_selector" else 0.0
        valid = sum(s["valid"] for s in scores)
        distinct = sum(s["distinct_per_batch_total"] for s in scores)
        summary[name] = {
            "tv": float(np.mean([s["tv"] for s in scores])),
            "valid_fraction": valid / (n_batches * DRAWS),
            "mean_distinct_valid_per_batch": distinct / n_batches,
            "sampling_seconds": elapsed,
            "sampling_plus_policy_setup_seconds": elapsed + overhead,
            "valid_draws_per_second_including_policy_setup": valid / (elapsed + overhead),
            "distinct_valid_per_minute_including_policy_setup": 60 * distinct / (elapsed + overhead),
            "tv_by_family": {family: float(np.mean([r["scores"][name]["tv"] for r in rows if r["family"] == family]))
                             for family in FAMILIES},
        }
    return summary


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local Qwen2.5-0.5B-Instruct snapshot")
    args = parser.parse_args()
    validation = validation_summary()
    print(f"Validation TV by policy and case family: {validation}", flush=True)
    by_score = {family: min(row, key=row.get) for family, row in validation.items()}
    by_qwen, qwen = qwen_choices(args.model_dir, validation)
    print(f"Locked policy by validation score: {by_score}", flush=True)
    print(f"Locked policy by Qwen: {by_qwen}", flush=True)

    rows = []
    for case in make_cases(HOLDOUT_SEED, HOLDOUT_CASES_PER_FAMILY):
        policies = {"independent": OPTIONS["independent"], "always_joint": OPTIONS["always_joint"],
                    "shared_timing": OPTIONS["shared_timing"], "validation_selector": OPTIONS[by_score[case.family]],
                    "qwen_selector": OPTIONS[by_qwen[case.family]]}
        scores = case_scores(case, policies, HOLDOUT_STREAMS)
        exact_draw_count = DRAWS * len(HOLDOUT_STREAMS)
        exact = np.random.default_rng([case.seed, 9481]).multinomial(exact_draw_count, case.truth)
        rows.append({"family": case.family, "case_seed": case.seed, "scores": scores,
                     "direct_target_sample_tv": float(np.abs(exact / exact_draw_count - case.truth).sum() / 2)})
    overall = summarize(rows, qwen)
    comparisons = {}
    for reference, candidate in (("independent", "shared_timing"), ("independent", "always_joint"),
                                 ("independent", "qwen_selector"), ("always_joint", "qwen_selector"),
                                 ("validation_selector", "qwen_selector")):
        comparisons[f"{reference}_to_{candidate}"] = {
            "tv_reduction": overall[reference]["tv"] - overall[candidate]["tv"],
            "paired_case_ci95": paired_interval(rows, reference, candidate),
        }
    model_files = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
    report = {
        "scope": "Aggregate sampling results from generated six-bit toy distributions",
        "configuration": {"width": WIDTH, "steps": STEPS, "draws_per_seed_and_case": DRAWS,
                          "validation_seed": VALIDATION_SEED, "holdout_seed": HOLDOUT_SEED,
                          "validation_cases_per_family": VALIDATION_CASES_PER_FAMILY,
                          "holdout_cases_per_family": HOLDOUT_CASES_PER_FAMILY,
                          "validation_streams": VALIDATION_STREAMS, "holdout_streams": HOLDOUT_STREAMS,
                          "options": {name: vars(option) for name, option in OPTIONS.items()}},
        "runner_sha256": digest(Path(__file__)),
        "qwen_base_model": "Qwen2.5-0.5B-Instruct",
        "qwen_file_sha256": {name: digest(args.model_dir / name) for name in model_files},
        "validation_tv_by_family": validation, "validation_selected_policy": by_score,
        "qwen_selected_policy": by_qwen, "qwen_inference": qwen,
        "holdout": overall, "paired_tv_comparisons": comparisons,
        "direct_target_sample_mean_tv": float(np.mean([r["direct_target_sample_tv"] for r in rows])),
        "case_metrics": rows,
    }
    out = HERE / "symbol_sampling_ab_report.json"
    staged = out.with_suffix(".json.tmp")
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(out)
    print(json.dumps({"holdout": overall, "paired_tv_comparisons": comparisons}, indent=2), flush=True)


if __name__ == "__main__":
    main()
