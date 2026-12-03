"""Fit a Qwen action adapter between rounds of paired six-bit sampling feedback."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from compare_symbol_sampling import (
    BIT_WEIGHTS, COMPATIBLE, DRAWS, FAMILIES, HERE, STATES, STATE_WEIGHTS, STEPS, WIDTH, WORDS, Case,
    digest, frozen_predictions, make_cases, paired_interval,
)

TRAIN_SEEDS = (70423, 70507, 70619, 70717)
VALIDATION_SEED = 71563
HOLDOUT_SEED = 72613
TRAIN_CASES_PER_FAMILY = 12
VALIDATION_CASES_PER_FAMILY = 8
HOLDOUT_CASES_PER_FAMILY = 18
DRAW_SEEDS = (73133, 73141)
FEATURE_SHAPE = (2, 2, 4, 2)
NUM_FEATURES = int(np.prod(FEATURE_SHAPE))
DEPENDENCE_THRESHOLDS = (0.02, 0.12, 0.28)
RANK = 2
ADAPTER_SEED = 74377
OPTIMIZER_STEPS = 72
LEARNING_RATE = 0.006


@dataclass(frozen=True)
class Topology:
    source: np.ndarray
    destination: np.ndarray
    new_values: np.ndarray
    edge_block: np.ndarray
    block_starts: np.ndarray
    block_source: np.ndarray
    block_states: np.ndarray
    reveal_count: np.ndarray
    remaining_count: np.ndarray
    timing: np.ndarray
    block_lookup: np.ndarray
    word_states: np.ndarray


def build_topology():
    """Enumerate the original eight-step reveal process on all partial bit strings."""
    allowable = ((STATES[:, None] == 2) | (STATES[:, None] == STATES[None])).all(axis=2)
    source, destination = np.nonzero(allowable)
    changed = (STATES[source] == 2) & (STATES[destination] < 2)
    key = source * len(WORDS) + changed @ BIT_WEIGHTS
    order = np.argsort(key, kind="stable")
    block_keys, starts, edges = np.unique(key[order], return_index=True, return_inverse=True)
    source, destination = source[order], destination[order]
    changed = changed[order]
    block_source = source[starts]
    block_states = np.unique(block_source, return_index=True)[1]
    reveal_count = changed[starts].sum(axis=1)
    remaining_count = (STATES[block_source] == 2).sum(axis=1)
    reveal_rate = 1 / np.arange(STEPS, 0, -1, dtype=np.float64)[:, None]
    timing = reveal_rate**reveal_count * (1 - reveal_rate)**(remaining_count - reveal_count)
    lookup = np.full(len(STATES) * len(WORDS), -1, dtype=np.int64)
    lookup[block_keys] = np.arange(len(block_keys))
    return Topology(source, destination, changed, edges, starts, block_source, block_states,
                    reveal_count, remaining_count, timing, lookup, WORDS @ STATE_WEIGHTS)


TOPOLOGY = build_topology()


@dataclass(frozen=True)
class CaseLaw:
    case: Case
    independent: np.ndarray
    joint: np.ndarray
    feature_ids: np.ndarray


def case_law(case):
    topo = TOPOLOGY
    conditional = COMPATIBLE * case.prediction[None, :]
    mass = conditional.sum(axis=1)
    marginals = (conditional / mass[:, None]) @ WORDS
    one = marginals[topo.source]
    probabilities = np.where(STATES[topo.destination] == 1, one, 1 - one)
    independent = np.where(topo.new_values, probabilities, 1.0).prod(axis=1)
    joint = mass[topo.destination] / mass[topo.source]
    gap = 0.5 * np.add.reduceat(np.abs(joint - independent), topo.block_starts)
    strength = np.searchsorted(DEPENDENCE_THRESHOLDS, gap, side="right")
    phases = np.arange(STEPS)[:, None] >= STEPS // 2
    feature_ids = np.ravel_multi_index(
        np.broadcast_arrays(phases, topo.reveal_count >= 3, strength, topo.reveal_count == topo.remaining_count),
        FEATURE_SHAPE,
    )
    return CaseLaw(case, independent, joint, feature_ids)


def forward(law, policy):
    """Propagate exact probabilities with independent reveal timing in both arms."""
    topo = TOPOLOGY
    states = np.zeros((STEPS + 1, len(STATES)))
    states[0, -1] = 1.0
    edge_difference = law.joint - law.independent
    for step, timing in enumerate(topo.timing):
        choice = policy[law.feature_ids[step]][topo.edge_block]
        edge_probability = law.independent + choice * edge_difference
        flow = states[step, topo.source] * timing[topo.edge_block] * edge_probability
        states[step + 1] = np.bincount(topo.destination, weights=flow, minlength=len(STATES))
    return states


def total_variation(law, policy):
    completion = forward(law, policy)[-1, TOPOLOGY.word_states]
    if not np.isclose(completion.sum(), 1.0, rtol=0, atol=1e-10) or (completion < -1e-12).any():
        raise RuntimeError("The reveal process failed to produce a normalized complete distribution")
    return float(0.5 * np.abs(completion - law.case.truth).sum())


def paired_feedback(law, behavior):
    """Exactly replay both actions with shared state, reveal block, and continuation."""
    topo = TOPOLOGY
    visits = forward(law, behavior)
    conditional_truth = COMPATIBLE * law.case.truth[None, :]
    conditional_truth /= conditional_truth.sum(axis=1, keepdims=True)
    truth_by_block = conditional_truth[topo.block_source]

    tails = np.zeros_like(conditional_truth)
    tails[topo.word_states] = np.eye(len(WORDS))
    evidence = np.zeros((NUM_FEATURES, 2))
    decisions = 0.0
    for step in reversed(range(STEPS)):
        next_outcomes = tails[topo.destination]
        independent_end = np.add.reduceat(law.independent[:, None] * next_outcomes, topo.block_starts, axis=0)
        joint_end = np.add.reduceat(law.joint[:, None] * next_outcomes, topo.block_starts, axis=0)
        conditional_gain = 0.5 * (np.abs(independent_end - truth_by_block).sum(axis=1)
                                 - np.abs(joint_end - truth_by_block).sum(axis=1))
        feature = law.feature_ids[step]
        timing = topo.timing[step]
        occupancy = visits[step, topo.block_source] * timing * (topo.reveal_count >= 2)
        decisions += occupancy.sum()
        evidence[:, 0] += np.bincount(feature, weights=occupancy * np.maximum(-conditional_gain, 0),
                                      minlength=NUM_FEATURES)
        evidence[:, 1] += np.bincount(feature, weights=occupancy * np.maximum(conditional_gain, 0),
                                      minlength=NUM_FEATURES)
        choice = behavior[feature][:, None]
        continued = independent_end + choice * (joint_end - independent_end)
        tails = np.add.reduceat(timing[:, None] * continued, topo.block_states, axis=0)
    if not np.isclose(tails[-1].sum(), 1.0, rtol=0, atol=1e-10):
        raise RuntimeError("The paired continuation failed to normalize")
    return evidence, float(decisions)


def feature_prompts():
    prompts = []
    for phase, count, strength, finish in np.ndindex(FEATURE_SHAPE):
        stage = ("early", "late")[phase]
        count_text = ("two", "three or more")[count]
        dependence = ("negligible", "small", "moderate", "strong")[strength]
        finish_text = ("more bits remain after this draw", "this draw finishes the string")[finish]
        prompts.append(
            "Choose a value-sampling action for a synthetic six-bit string. The predicted distribution is imperfect. "
            f"This is an {stage} step. Reveal {count_text} bits at once. The predicted dependence among the "
            f"chosen bits is {dependence}, and {finish_text}. "
            "A means draw each bit independently from its predicted marginal. "
            "B means draw the block together from its predicted joint distribution. Answer with one letter."
        )
    return prompts


def frozen_qwen_features(model_dir, prompts):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=torch.float32)
    model.eval().requires_grad_(False)
    encoded_labels = [tokenizer.encode(code, add_special_tokens=False) for code in (" A", " B")]
    if any(len(ids) != 1 for ids in encoded_labels):
        raise RuntimeError("Each synthetic action must map to a single token")
    ids = [token[0] for token in encoded_labels]
    # Use a fixed assistant prefix so both action codes are continuations in the same format.
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                          add_generation_prompt=True) + "Answer:" for p in prompts]
    features = []
    with torch.inference_mode():
        for offset in range(0, len(texts), 8):
            inputs = tokenizer(texts[offset:offset + 8], padding=True, return_tensors="pt", add_special_tokens=False)
            output = model.model(**inputs, use_cache=False).last_hidden_state
            final = (inputs["attention_mask"] * torch.arange(output.shape[1])).amax(dim=1)
            features.append(output[torch.arange(len(final)), final].float())
        features = torch.cat(features, dim=0)
        head = model.get_output_embeddings().weight[ids]
        logits = features @ head.T
    hidden, starting_logits = features.clone(), logits.clone()
    return hidden, starting_logits, {"action_token_ids": ids, "prompts": len(prompts), "cpu_seconds": perf_counter() - start}


class ActionLoRA(torch.nn.Module):
    """Rank-two update to the two selected rows of Qwen's output projection."""

    def __init__(self, width):
        super().__init__()
        rng = torch.Generator().manual_seed(ADAPTER_SEED)
        self.input = torch.nn.Parameter(torch.randn((RANK, width), generator=rng) * 0.015)
        self.output = torch.nn.Parameter(torch.zeros((2, RANK)))

    def forward(self, hidden, base_logits):
        return base_logits + (hidden @ self.input.T) @ self.output.T / RANK


def fit_adapter(adapter, optimizer, hidden, base_logits, evidence):
    weights = torch.tensor(evidence, dtype=torch.float32)
    weights /= weights.sum()
    for _ in range(OPTIMIZER_STEPS):
        logits = adapter(hidden, base_logits)
        delta = logits - base_logits
        loss = -(weights * F.log_softmax(logits, dim=-1)).sum() + 0.002 * delta.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return float(loss.detach())


@torch.inference_mode()
def probabilities(adapter, hidden, base_logits):
    return adapter(hidden, base_logits).softmax(dim=-1)[:, 1].numpy().astype(np.float64)


def save_adapter(adapter, directory, round_number):
    out = directory / f"round_{round_number}.safetensors"
    staged = out.with_suffix(".safetensors.tmp")
    save_file({name: tensor.detach().contiguous() for name, tensor in adapter.state_dict().items()}, str(staged),
              metadata={"scope": "Six-bit synthetic actions only", "round": str(round_number), "rank": str(RANK)})
    staged.replace(out)
    return {"file": str(out.relative_to(HERE)), "sha256": digest(out)}


def policy_scores(laws, policies):
    return {name: float(np.mean([total_variation(law, p) for law in laws])) for name, p in policies.items()}


def draw(law, policy, seed):
    """Check the exact calculation against sampled completions with paired seeds."""
    topo = TOPOLOGY
    marginal, cdf = frozen_predictions(law.case.prediction)
    clocks, values, choices, joint = map(np.random.default_rng, np.random.SeedSequence([law.case.seed, seed]).spawn(4))
    state = np.full((DRAWS, WIDTH), 2, dtype=np.int64)
    for step in range(STEPS):
        state_id = state @ STATE_WEIGHTS
        reveal = (state == 2) & (clocks.random(state.shape) < 1 / (STEPS - step))
        block = topo.block_lookup[state_id * len(WORDS) + reveal @ BIT_WEIGHTS]
        if (block < 0).any():
            raise RuntimeError("An impossible reveal block was sampled")
        use_joint = (reveal.sum(axis=1) >= 2) & (choices.random(DRAWS) < policy[law.feature_ids[step, block]])
        proposal = (values.random(state.shape) < marginal[state_id]).astype(np.int64)
        positions = np.searchsorted(cdf, state_id[use_joint] + joint.random(DRAWS)[use_joint], side="right")
        proposal[use_joint] = WORDS[positions % len(WORDS)]
        state[reveal] = proposal[reveal]
    if (state == 2).any():
        raise RuntimeError("A simulated sequence remained incomplete")
    return np.bincount(state @ BIT_WEIGHTS, minlength=len(WORDS))


def test_policies(laws, policies, selected, numeric):
    rows = []
    sampled_names = {"independent", "fixed_joint", "qwen_round_0", selected, numeric}
    for law in laws:
        # This test uses the same paired continuation for every checkpoint.
        feedback, decisions = paired_feedback(law, policies["fixed_joint"])
        scores = {}
        for name, policy in policies.items():
            regret = (feedback[:, 0] @ policy + feedback[:, 1] @ (1 - policy)) / decisions
            row = {"tv": total_variation(law, policy), "paired_decision_regret": float(regret)}
            if name in sampled_names:
                draws = sum(draw(law, policy, seed) for seed in DRAW_SEEDS)
                row["sampled_tv"] = float(0.5 * np.abs(draws / draws.sum() - law.case.truth).sum())
            scores[name] = row
        rows.append({"family": law.case.family, "case_seed": law.case.seed, "scores": scores})
    return rows


def summarize_test(rows):
    output = {}
    for name, first in rows[0]["scores"].items():
        scores = [row["scores"][name] for row in rows]
        output[name] = {k: float(np.mean([s[k] for s in scores])) for k in first}
        output[name]["tv_by_family"] = {
            family: float(np.mean([r["scores"][name]["tv"] for r in rows if r["family"] == family]))
            for family in FAMILIES
        }
    return output


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local Qwen2.5-0.5B-Instruct snapshot")
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = perf_counter()
    model_files = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
    hashes = {name: digest(args.model_dir / name) for name in model_files}
    old = json.loads((HERE / "symbol_sampling_ab_report.json").read_text())
    if hashes != old["qwen_file_sha256"]:
        raise RuntimeError("Use the Qwen base weights from the earlier synthetic experiment")
    prompts = feature_prompts()
    hidden, base_logits, setup = frozen_qwen_features(args.model_dir, prompts)
    print(f"Computed Qwen features for {len(prompts)} toy state descriptions", flush=True)
    adapter = ActionLoRA(hidden.shape[1])
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=LEARNING_RATE)
    directory = HERE / "symbol_online_checkpoints"
    directory.mkdir(exist_ok=True)
    validation = [case_law(case) for case in make_cases(VALIDATION_SEED, VALIDATION_CASES_PER_FAMILY)]
    controls = {"independent": np.zeros(NUM_FEATURES), "fixed_joint": np.ones(NUM_FEATURES)}
    qwen_policies = {"qwen_round_0": probabilities(adapter, hidden, base_logits)}
    numeric_policies = {}
    validation_scores = policy_scores(validation, {**controls, **qwen_policies})
    weights = np.zeros((NUM_FEATURES, 2))
    checkpoints = [save_adapter(adapter, directory, 0)]
    rounds = []
    for n, seed in enumerate(TRAIN_SEEDS, 1):
        behavior = qwen_policies[f"qwen_round_{n - 1}"]
        round_start = perf_counter()
        collected = np.zeros_like(weights)
        visits = 0.0
        for case in make_cases(seed, TRAIN_CASES_PER_FAMILY):
            new, expected_decisions = paired_feedback(case_law(case), behavior)
            collected += new
            visits += expected_decisions
        weights = 0.5 * weights + collected
        fit_loss = fit_adapter(adapter, optimizer, hidden, base_logits, weights)
        qwen_name, numeric_name = f"qwen_round_{n}", f"feedback_table_round_{n}"
        next_policy = probabilities(adapter, hidden, base_logits)
        table = (weights[:, 1] + 1e-12 >= weights[:, 0]).astype(np.float64)
        qwen_policies[qwen_name], numeric_policies[numeric_name] = next_policy, table
        validation_scores.update(policy_scores(validation, {qwen_name: next_policy, numeric_name: table}))
        checkpoints.append(save_adapter(adapter, directory, n))
        rounds.append({"round": n, "train_seed": seed, "training_cases": len(FAMILIES) * TRAIN_CASES_PER_FAMILY,
                       "expected_decision_visits": visits, "feedback_by_action": collected.tolist(),
                       "weighted_fit_loss": fit_loss, "cpu_seconds": perf_counter() - round_start})
        print(f"Round {n}, Qwen validation TV {validation_scores[qwen_name]:.6f}, "
              f"feedback table {validation_scores[numeric_name]:.6f}, {rounds[-1]['cpu_seconds']:.1f}s", flush=True)
    selected_qwen = min(qwen_policies, key=validation_scores.get)
    selected_numeric = min(numeric_policies, key=validation_scores.get)
    print(f"Locked validation choices {selected_qwen}, {selected_numeric}", flush=True)

    holdout = [case_law(case) for case in make_cases(HOLDOUT_SEED, HOLDOUT_CASES_PER_FAMILY)]
    policies = {**controls, **qwen_policies, selected_numeric: numeric_policies[selected_numeric]}
    cases = test_policies(holdout, policies, selected_qwen, selected_numeric)
    summary = summarize_test(cases)
    comparisons = {}
    for name in qwen_policies:
        for baseline in ("qwen_round_0", "fixed_joint", selected_numeric):
            comparisons[f"{baseline}_to_{name}"] = {
                "tv_reduction": summary[baseline]["tv"] - summary[name]["tv"],
                "paired_case_ci95": paired_interval(cases, baseline, name),
            }
    if hashes != {name: digest(args.model_dir / name) for name in model_files}:
        raise RuntimeError("The frozen Qwen files changed during the experiment")
    report = {
        "scope": "Qwen action-output LoRA trained from exact six-bit paired feedback",
        "configuration": {"train_seeds": TRAIN_SEEDS, "validation_seed": VALIDATION_SEED, "holdout_seed": HOLDOUT_SEED,
                          "train_cases_per_family_per_round": TRAIN_CASES_PER_FAMILY,
                          "validation_cases_per_family": VALIDATION_CASES_PER_FAMILY,
                          "holdout_cases_per_family": HOLDOUT_CASES_PER_FAMILY, "steps": STEPS,
                          "draw_seeds": DRAW_SEEDS, "draws_per_seed_and_case": DRAWS, "lora_rank": RANK,
                          "adapter_seed": ADAPTER_SEED, "optimizer_steps_per_round": OPTIMIZER_STEPS,
                          "learning_rate": LEARNING_RATE, "feature_shape": FEATURE_SHAPE,
                          "dependence_thresholds": DEPENDENCE_THRESHOLDS},
        "runner_sha256": digest(Path(__file__)), "benchmark_sha256": digest(HERE / "compare_symbol_sampling.py"),
        "qwen_file_sha256": hashes, "qwen_setup": setup, "feature_prompts": prompts,
        "trainable_parameters": sum(p.numel() for p in adapter.parameters()), "adapter_checkpoints": checkpoints,
        "rounds": rounds, "validation_tv": validation_scores, "validation_selected_qwen": selected_qwen,
        "validation_selected_feedback_table": selected_numeric,
        "qwen_joint_probabilities": {name: p.tolist() for name, p in qwen_policies.items()},
        "selected_table_joint_probabilities": numeric_policies[selected_numeric].tolist(),
        "holdout": summary, "paired_tv_comparisons": comparisons, "case_metrics": cases,
        "elapsed_seconds": perf_counter() - start,
    }
    out = HERE / "symbol_online_learning_report.json"
    staged = out.with_suffix(".json.tmp")
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(out)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    run()
