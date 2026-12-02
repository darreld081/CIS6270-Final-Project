"""Fine-tune Qwen's A/B timing decisions using discordant paired outcomes."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
import numpy as np

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LAYERS = 4
LORA_CONFIG = {"rank": 8, "scale": 8.0, "dropout": 0.0,
               "keys": ["self_attn.q_proj", "self_attn.v_proj"]}
FEATURES = ("step", "left", "right", "confidence_bin")
COUNT_FIELDS = ("replicates", "independent_hits", "shared_hits", "independent_only",
                "shared_only", "diverged_at_intervention")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_groups(paths):
    cases, cohorts, configs = defaultdict(lambda: np.zeros(len(COUNT_FIELDS), dtype=np.int64)), set(), []
    for path in paths:
        blob = json.loads(path.read_text(encoding="utf-8"))
        new_cohorts = set(blob["completed_seeds"])
        if cohorts & new_cohorts:
            raise ValueError(f"Duplicate cohorts in {path}")
        cohorts |= new_cohorts
        configs.append(blob["config"])
        for row in blob["rows"]:
            key = tuple(row[name] for name in FEATURES)
            counts = np.array([row[name] for name in COUNT_FIELDS])
            if row["shared_hits"] - row["independent_hits"] != row["shared_only"] - row["independent_only"]:
                raise ValueError(f"Inconsistent paired outcomes for {key} in {path}")
            cases[key] += counts
    return cases, cohorts, configs


def stats(cases, probabilities, threshold=0.5):
    total = sum(cases.values())
    trial_count, independent, shared, only_a, only_b, diverged = total.tolist()
    selected = [key for key in cases if probabilities[key] > threshold]
    gained = int(sum(cases[key][4] - cases[key][3] for key in selected))
    nll = 0.0
    for key, (_, _, _, a, b, _) in cases.items():
        p = float(np.clip(probabilities[key], 1e-7, 1 - 1e-7))
        nll -= a * np.log1p(-p) + b * np.log(p)
    return {
        "pairs": trial_count, "initially_diverged": diverged, "discordant": only_a + only_b,
        "independent_hits": independent, "shared_hits": shared,
        "independent_only": only_a, "shared_only": only_b,
        "independent_hit_rate": independent / trial_count, "always_shared_hit_rate": shared / trial_count,
        "preference_nll": float(nll / (only_a + only_b)) if only_a + only_b else None,
        "policy_hit_rate": (independent + gained) / trial_count,
        "policy_gain": gained / trial_count,
        "policy_shared_fraction": float(sum(cases[key][0] for key in selected) / trial_count),
    }


class QwenTiming:
    def __init__(self, model_path, steps):
        self.model, self.tokenizer = load(str(model_path))
        if self.model.model_type != "qwen2" or not self.model.args.tie_word_embeddings:
            raise ValueError("Expected the unquantized Qwen2.5-0.5B-Instruct checkpoint with tied embeddings")
        targets = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
        if any(len(ids) != 1 for ids in targets) or targets[0] == targets[1]:
            raise ValueError("A and B must be distinct single tokens")
        self.head = self.model.model.embed_tokens.weight[mx.array([ids[0] for ids in targets])]
        self.steps = steps

    def prompt(self, key):
        step, left, right, confidence = key
        messages = [{"role": "user", "content": (
            "Choose reveal timing to maximize exact matches. Reply A for independent or B for shared. "
            f"Step {step} of {self.steps}; masked left {left}, right {right}; confidence bin {confidence} of 9."
        )}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def batch(self, prompts):
        width = max(map(len, prompts))
        lengths = mx.array([len(row) - 1 for row in prompts])
        tokens = mx.array([row + [0] * (width - len(row)) for row in prompts])
        return tokens, lengths

    def logits(self, model, tokens, lengths):
        hidden = model.model(tokens)
        return (hidden[mx.arange(len(lengths)), lengths] @ self.head.T).astype(mx.float32)

    def scores(self, keys):
        self.model.eval()
        keys = sorted(keys)
        probabilities = {}
        for start in range(0, len(keys), 16):
            part = keys[start:start + 16]
            args = self.batch([self.prompt(key) for key in part])
            logits = self.logits(self.model, *args)
            probabilities.update(zip(part, mx.sigmoid(logits[:, 1] - logits[:, 0]).tolist()))
        return probabilities

    def attach(self, adapter):
        self.model.freeze()
        linear_to_lora_layers(self.model, LAYERS, LORA_CONFIG)
        params = tree_flatten(self.model.trainable_parameters())
        if not params or any(not key.endswith(("lora_a", "lora_b")) for key, _ in params):
            raise ValueError("Trainable weights should contain only LoRA adapter parameters")
        if adapter is not None:
            self.model.load_weights(list(mx.load(str(adapter)).items()), strict=False)
        return sum(value.size for _, value in params)

    def train(self, cases, validation, epochs, seed, lr, path):
        keys = sorted(key for key, row in cases.items() if row[3] + row[4])
        prompts = [self.prompt(key) for key in keys]
        labels = np.array([cases[key][3:5] for key in keys], dtype=np.float32)
        optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)
        sampler = np.random.default_rng(seed)

        def loss(model, tokens, lengths, counts):
            logp = nn.log_softmax(self.logits(model, tokens, lengths), axis=-1)
            return -(counts * logp).sum() / counts.sum()

        grad = nn.value_and_grad(self.model, loss)
        best, best_epoch, history, updates = float("inf"), None, [], 0
        for epoch in range(1, epochs + 1):
            self.model.train()
            order = sampler.permutation(len(keys))
            epoch_loss = []
            for start in range(0, len(order), 8):
                batch = order[start:start + 8]
                token_args = self.batch([prompts[i] for i in batch])
                value, gradient = grad(self.model, *token_args, mx.array(labels[batch]))
                optimizer.update(self.model, gradient)
                mx.eval(self.model.parameters(), optimizer.state, value)
                epoch_loss.append(value.item())
                updates += 1
            metrics = stats(validation, self.scores(validation))
            score = metrics["preference_nll"]
            if not np.isfinite(score):
                raise RuntimeError("Non-finite validation preference loss")
            if score < best:
                best, best_epoch = score, epoch
                mx.save_safetensors(str(path), dict(tree_flatten(self.model.trainable_parameters())))
            history.append({"epoch": epoch, "training_loss": float(np.mean(epoch_loss)),
                            "validation": metrics})
            print(f"epoch {epoch}: training loss={np.mean(epoch_loss):.4f}, validation loss={score:.4f}", flush=True)
        self.model.load_weights(list(mx.load(str(path)).items()), strict=False)
        return history, best_epoch, updates


def make_table(scores, threshold):
    return {"model": MODEL_ID, "revision": MODEL_REVISION, "threshold": threshold,
            "cells": [{**dict(zip(FEATURES, key)), "shared_probability": probability,
                       "shared": probability > threshold} for key, probability in sorted(scores.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--from-adapter", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0:
        parser.error("epochs and learning rate must be positive")

    train, train_cohorts, train_config = read_groups(args.train)
    validation, val_cohorts, val_config = read_groups([args.validation])
    test, test_cohorts, test_config = read_groups([args.test]) if args.test else ({}, set(), [])
    if train_cohorts & val_cohorts or train_cohorts & test_cohorts or val_cohorts & test_cohorts:
        raise ValueError("Training, validation, and test cohorts must be disjoint")
    for field in ("steps", "gamma", "checkpoint_sha256", "continuation"):
        if len({c[field] for c in train_config + val_config + test_config}) != 1:
            raise ValueError(f"Mismatched rollout configuration for {field}")
    if any(sum(row[3] + row[4] for row in split.values()) == 0 for split in [train, validation]):
        raise ValueError("Training and validation each require discordant paired outcomes")

    mx.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    policy = QwenTiming(args.model, train_config[0]["steps"])
    steps = train_config[0]["intervention_steps"]
    all_keys = {(k, m1, m2, conf) for k in steps for m1 in range(4) for m2 in range(5)
                if m1 + m2 >= 2 for conf in range(10)}
    keys = set(train) | set(validation) | set(test)
    base = policy.scores(keys)
    parameters = policy.attach(args.from_adapter)
    initial_weights = dict(tree_flatten(policy.model.trainable_parameters()))
    mx.eval(initial_weights)
    print(f"{MODEL_ID}: training {parameters:,} LoRA parameters on {len(train)} state groups", flush=True)
    adapter_path = args.out / "adapters.safetensors"
    trace, best_epoch, updates = policy.train(
        train, validation, args.epochs, args.seed, args.learning_rate, adapter_path,
    )
    fitted_weights = dict(tree_flatten(policy.model.trainable_parameters()))
    weight_change = mx.sqrt(sum(mx.sum((initial_weights[key] - value) ** 2)
                                for key, value in fitted_weights.items())).item()
    # The sampler table covers possible states at the measured decision steps. Unobserved
    # state groups use independent timing, so the LLM is deployed within its evidence.
    raw_scores = policy.scores(keys)
    learned = {**dict.fromkeys(all_keys, 0.0),
               **{key: raw_scores[key] for key in set(train) | set(validation)}}
    thresholds = [0.5, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0]
    threshold_results = [{"threshold": threshold, **stats(validation, learned, threshold)}
                         for threshold in thresholds]
    best = max(threshold_results, key=lambda result: (result["policy_gain"], result["threshold"]))
    write_json(args.out / "policy.json", make_table(learned, best["threshold"]))
    write_json(args.out / "policy_unthresholded.json", make_table(learned, 0.5))
    write_json(args.out / "adapter_config.json", {
        "fine_tune_type": "lora", "num_layers": LAYERS, "lora_parameters": LORA_CONFIG,
        "base_model": MODEL_ID, "base_revision": MODEL_REVISION,
    })

    summary = {
        "model": MODEL_ID, "revision": MODEL_REVISION, "trainable_parameters": parameters,
        "specialization": "supervised two-action preference tuning on discordant paired rollouts",
        "fit_seed": args.seed, "learning_rate": args.learning_rate, "best_epoch": best_epoch, "updates": updates,
        "adapter_weight_change_l2": weight_change,
        "train_cohorts": sorted(train_cohorts), "validation_cohorts": sorted(val_cohorts),
        "test_cohorts": sorted(test_cohorts), "history": trace, "threshold_results": threshold_results,
        "selected_threshold": best["threshold"], "started_from_adapter": args.from_adapter is not None,
    }
    for label, split in (("train", train), ("validation", validation), ("test", test)):
        if split:
            summary[label] = {
                "base_llm": stats(split, base), "adapter": stats(split, raw_scores),
                "adapter_calibrated_policy": stats(split, learned, best["threshold"]),
            }
    write_json(args.out / "training_report.json", summary)
    print(f"selected threshold={best['threshold']:.2f}, validation gain={best['policy_gain']:+.3%}", flush=True)


if __name__ == "__main__":
    main()
