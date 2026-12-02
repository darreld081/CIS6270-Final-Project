"""Fine-tune Qwen on expanded paired timing and value actions, then export a table."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from train_policy import LAYERS, LORA_CONFIG, MODEL_ID, MODEL_REVISION, QwenTiming, write_json

HERE = Path(__file__).resolve().parent
AXES = {"timing": ("control", "shared", "stratified"),
        "value": ("control", "coupled", "stronger", "stronger_coupled")}
CHOICES = "ABCD"


def grouped(paths):
    buckets = defaultdict(lambda: np.zeros(7))
    cohorts, config = set(), None
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if cohorts.intersection(data["seeds"]):
            raise ValueError("Each replay cohort may appear only once")
        cohorts.update(data["seeds"])
        current = data["config"]
        if config is None:
            config = current
        for name in ("actions", "replay_steps", "steps", "checkpoint_sha256"):
            if config[name] != current[name]:
                raise ValueError(f"Replay cohorts disagree on {name}")
        for row in data["rows"]:
            _, left, right, log_r, *_ = row["features"]
            residual = 20_000 * np.exp(log_r)
            confidence = min(9, int(10 * residual / (1 + residual)))
            key = row["step"], int(left), int(right), confidence
            buckets[key] += [*row["hits"], row["repeats"]]
    return buckets, cohorts, config


class MultiActionQwen(QwenTiming):
    def __init__(self, model_path, steps):
        super().__init__(model_path, steps)
        ids = [self.tokenizer.encode(char, add_special_tokens=False) for char in CHOICES]
        if any(len(ids) != 1 for ids in ids) or len({ids[0] for ids in ids}) != len(CHOICES):
            raise ValueError("Expected distinct single-token action labels")
        self.head = self.model.model.embed_tokens.weight[mx.array([ids[0] for ids in ids])]

    def encode(self, axis, state):
        step, left, right, confidence = state
        options = ("A independent, B shared, C stratified" if axis == "timing" else
                   "A original joint, B common coupling, C stronger joint, D stronger common coupling")
        prompt = f"Choose {axis} for the next step. {options}. Reply with the best letter. " \
                 f"Step {step} of {self.steps}. Masked left {left}, right {right}. Confidence bin {confidence} of 9."
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                  add_generation_prompt=True)
        return self.tokenizer.encode(text, add_special_tokens=False)


def examples(buckets, actions, model):
    result = []
    for axis, names in AXES.items():
        columns = [actions.index(n) for n in names]
        for state, hits in sorted(buckets.items()):
            relative = hits[columns] - hits[0]
            # Smooth close rollout scores instead of assigning a hard winner to a noisy tie.
            scaled = 8.0 * relative / hits[-1]
            target = np.exp(scaled - scaled.max())
            probs = np.pad(target / target.sum(), (0, len(CHOICES) - len(names)))
            result.append((axis, state, model.encode(axis, state), relative, probs))
    return result


def predict(model, rows):
    model.model.eval()
    result = []
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        tensors = model.batch([r[2] for r in batch])
        logits = model.logits(model.model, *tensors).tolist()
        for row, scores in zip(batch, logits):
            x = np.asarray(scores[:len(AXES[row[0]])])
            weight = np.exp(x - x.max())
            result.append(weight / weight.sum())
    return result


def evaluated(rows, predictions):
    nll = np.mean([-np.sum(row[4][:len(p)] * np.log(np.clip(p, 1e-9, None)))
                   for row, p in zip(rows, predictions)])
    options = {}
    for axis in AXES:
        trials = []
        focus = [(r, p) for r, p in zip(rows, predictions) if r[0] == axis]
        for threshold in (0.0, 0.02, 0.04, 0.08, 0.12, 0.2, 1.0):
            choices = [int(np.argmax(p)) if p.max() - p[0] > threshold else 0 for _, p in focus]
            gains = sum(float(row[3][choice]) for (row, _), choice in zip(focus, choices))
            trials.append({"margin": threshold, "validation_net_hits": gains,
                           "switches": sum(choice > 0 for choice in choices)})
        options[axis] = max(trials, key=lambda r: (r["validation_net_hits"], -r["switches"]))
    return float(nll), options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--from-adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if HERE not in args.out.parents or args.epochs < 1:
        parser.error("Use a positive epoch count and an experiment-folder output")
    args.out.mkdir(parents=True, exist_ok=True)
    train, train_seeds, config = grouped(args.train)
    val, val_seeds, val_config = grouped([args.validation])
    if train_seeds & val_seeds or config["actions"] != val_config["actions"] or config["steps"] != val_config["steps"]:
        raise ValueError("Need matching action spaces and distinct fitting/validation cohorts")
    mx.random.seed(21)
    m = MultiActionQwen(args.model, config["steps"])
    params = m.attach(args.from_adapter)
    training = examples(train, config["actions"], m)
    validation = examples(val, config["actions"], m)
    initial = dict(tree_flatten(m.model.trainable_parameters()))
    before_nll, before = evaluated(validation, predict(m, validation))
    optimizer = optim.AdamW(learning_rate=0.00006, weight_decay=0.01)

    def loss(model, tokens, positions, labels, counts):
        logits = m.logits(model, tokens, positions)
        logits = mx.where(mx.arange(len(CHOICES))[None, :] < counts[:, None], logits, -1e6)
        return -(labels * nn.log_softmax(logits, axis=1)).sum(1).mean()

    gradient = nn.value_and_grad(m.model, loss)
    sampler = np.random.default_rng(21)
    best, history = float("inf"), []
    adapter = args.out / "adapters.safetensors"
    for epoch in range(1, args.epochs + 1):
        m.model.train()
        order = sampler.permutation(len(training))
        for offset in range(0, len(order), 8):
            batch = [training[i] for i in order[offset:offset + 8]]
            value, grads = gradient(m.model, *m.batch([row[2] for row in batch]),
                                    mx.array(np.stack([row[4] for row in batch]), dtype=mx.float32),
                                    mx.array([len(AXES[row[0]]) for row in batch]))
            optimizer.update(m.model, grads)
            mx.eval(m.model.parameters(), optimizer.state, value)
        nll, tuning = evaluated(validation, predict(m, validation))
        history.append({"epoch": epoch, "loss": nll, "choices": tuning})
        if nll < best:
            best = nll
            mx.save_safetensors(str(adapter), dict(tree_flatten(m.model.trainable_parameters())))
        print(f"advanced Qwen epoch {epoch}: validation loss {nll:.4f}, selected replay results {tuning}", flush=True)

    m.model.load_weights(list(mx.load(str(adapter)).items()), strict=False)
    after_nll, after = evaluated(validation, predict(m, validation))
    fitting = examples({**train, **val}, config["actions"], m)
    cells = []
    for row, p in zip(fitting, predict(m, fitting)):
        axis, (step, left, right, confidence) = row[:2]
        choice = int(np.argmax(p)) if p.max() - p[0] > after[axis]["margin"] else 0
        cells.append(dict(axis=axis, step=step, left=left, right=right, confidence=confidence,
                          action=AXES[axis][choice], scores=p.tolist()))
    change = sum(mx.sum((v - initial[k]) ** 2).item() for k, v in tree_flatten(m.model.trainable_parameters())) ** 0.5
    write_json(args.out / "policy.json", {"model": MODEL_ID, "revision": MODEL_REVISION, "cells": cells})
    write_json(args.out / "training_report.json", {"model": MODEL_ID, "revision": MODEL_REVISION,
                                                  "train_seeds": sorted(train_seeds), "validation_seeds": sorted(val_seeds),
                                                  "trainable_parameters": params, "train_examples": len(training),
                                                  "weight_change_l2": change, "before_nll": before_nll,
                                                  "after_nll": after_nll, "before": before, "after": after,
                                                  "history": history, "warm_started": args.from_adapter is not None})
    write_json(args.out / "adapter_config.json", {"fine_tune_type": "lora", "num_layers": LAYERS,
                                                 "lora_parameters": LORA_CONFIG, "base_model": MODEL_ID,
                                                 "base_revision": MODEL_REVISION})


if __name__ == "__main__":
    main()
