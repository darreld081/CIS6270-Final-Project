"""Fit Qwen's per-step reveal-count choices on complete paired rollouts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from train_policy import LAYERS, LORA_CONFIG, MODEL_ID, MODEL_REVISION, QwenTiming, write_json

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/path_count_v1"
LABELS = "ABCDE"
LOCAL_PENALTY = 4.0


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def replay_rows(stage):
    files, train, validation = [], [], []
    seen = set()
    for round_number in range(1, stage + 1):
        for slot in (0, 1):
            path = OUT / f"replay_r{round_number}_seed{slot}.json"
            raw = read(path)
            c = raw["config"]
            groups = c["fit"] + c["calibration"]
            if (seen.intersection(groups) or raw["completed"] != groups or c["slot"] != slot
                    or c["stage"] != round_number or len(c["counts"]) != len(LABELS)):
                raise ValueError(f"Invalid replay configuration in {path.name}")
            if files:
                first = read(files[0])["config"]
                if any(c[k] != first[k] for k in ("steps", "counts", "bins", "repeats")):
                    raise ValueError("Replay files use different action spaces")
            seen.update(groups)
            files.append(path)
            for row in raw["rows"]:
                count = c["repeats"]
                hits = (np.asarray(row["hits"], dtype=np.float64) - row["hits"][0]) / count
                utility = hits - LOCAL_PENALTY * np.asarray(row["span_delta"], dtype=np.float64)
                item = (slot, row["seed"], tuple(row["key"]), count, hits, utility)
                if row["seed"] in c["fit"]:
                    train.append(item)
                elif round_number == stage and row["seed"] in c["calibration"]:
                    validation.append(item)
    if not train or not validation:
        raise ValueError("Replays supplied no examples")
    return train, validation, read(files[0])["config"], {p.name: sha(p) for p in files}


def valid_actions(keys, counts):
    return np.asarray(counts)[None, :] <= np.asarray([key[1] + key[2] for key in keys])[:, None]


def pooled(records, group):
    totals = defaultdict(lambda: (0, np.zeros(len(LABELS))))
    for _, _, key, count, _, delta in records:
        g = group(key)
        n, sums = totals[g]
        totals[g] = (n + count, sums + count * delta)
    return totals


def targets(keys, totals, counts):
    # Shrink scores for sparsely observed states and keep close outcomes as soft labels.
    logits = np.stack([8 * totals[key][1] / (totals[key][0] + 12) for key in keys])
    logits = np.where(valid_actions(keys, counts), logits, -1e6)
    weights = np.exp(logits - logits.max(1, keepdims=True))
    return weights / weights.sum(1, keepdims=True)


class CountQwen(QwenTiming):
    def __init__(self, model, steps, bins):
        super().__init__(model, steps)
        self.bins = bins
        tokens = [self.tokenizer.encode(c, add_special_tokens=False) for c in LABELS]
        if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(LABELS):
            raise ValueError("Qwen requires five distinct single-token choices")
        self.head = self.model.model.embed_tokens.weight[mx.array([t[0] for t in tokens])]

    def encode(self, key):
        step, left, right, confidence = key
        prompt = ("Choose how many masked motif letters to reveal together now. "
                  "Reply A for the regular draw, B for zero, C for one, D for two, or E for three. "
                  f"Step {step + 1} of {self.steps}. Masked left {left}, right {right}. "
                  f"Confidence bin {confidence} of {self.bins - 1}.")
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                  add_generation_prompt=True)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def probabilities(self, prompts, masks):
        self.model.eval()
        result = []
        for start in range(0, len(prompts), 16):
            args = self.batch(prompts[start:start + 16])
            logits = self.logits(self.model, *args)
            logits = mx.where(mx.array(masks[start:start + 16]), logits, -1e6)
            result.extend(mx.softmax(logits, axis=1).tolist())
        return np.asarray(result)


def step_remaining(key):
    return key[0], key[1] + key[2]


def gated_pick(scores, margin, supported):
    best = int(np.argmax(scores))
    return best if supported and scores[best] - scores[0] > margin else 0


def tune(records, scores, support, thresholds):
    results = []
    for threshold in thresholds:
        cohorts = defaultdict(lambda: np.zeros(4))
        for slot, seed, key, n, hits, utility in records:
            a = gated_pick(scores[key], threshold, step_remaining(key) in support)
            cohorts[slot, seed] += [n * utility[a], n * hits[a], n, int(a != 0)]
        by_slot = [[v[0] / v[2] for (s, _), v in cohorts.items() if s == slot] for slot in (0, 1)]
        if any(not c for c in by_slot):
            raise ValueError("Calibration must cover both fitting checkpoints")
        utilities = [float(np.mean(c)) for c in by_slot]
        results.append({"margin": threshold, "min_checkpoint_utility": min(utilities),
                        "checkpoint_utility": utilities, "net_hits": int(sum(v[1] for v in cohorts.values())),
                        "switches": int(sum(v[3] for v in cohorts.values()))})
    return max(results, key=lambda r: (r["min_checkpoint_utility"], -r["switches"])), results


def export(path, keys, scores, support, margin, counts, metadata):
    decisions = []
    for key in keys:
        a = gated_pick(scores[key], margin, step_remaining(key) in support)
        if a != 0:
            decisions.append([*key, counts[a]])
    write_json(path, {**metadata, "decisions": decisions})


def fit(stage, model_path, epochs):
    train, val, config, hashes = replay_rows(stage)
    folder = OUT / f"round{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    starting = (HERE / "results/advanced/qwen/adapters.safetensors" if stage == 1
                else OUT / "round1/adapters.safetensors")
    counts = config["counts"]
    groups = defaultdict(set)
    for slot, seed, key, *_ in train:
        groups[step_remaining(key)].add((slot, seed))
    support = {k for k, cohorts in groups.items() if len(cohorts) >= 3 and len({s for s, _ in cohorts}) == 2}
    if not support:
        raise ValueError("No step and remaining-count group is supported across checkpoints")

    training, calibration = [pooled(rows, lambda k: k) for rows in (train, val)]
    tk, vk = sorted(training), sorted(calibration)
    tp, vp = [targets(keys, total, counts) for keys, total in ((tk, training), (vk, calibration))]
    tm, vm = [valid_actions(keys, counts) for keys in (tk, vk)]
    mx.random.seed(47)
    qwen = CountQwen(model_path, config["steps"], config["bins"])
    params = qwen.attach(starting)
    initial = dict(tree_flatten(qwen.model.trainable_parameters()))
    prompts, held = [[qwen.encode(key) for key in keys] for keys in (tk, vk)]
    optimizer = optim.AdamW(learning_rate=0.00006, weight_decay=0.01)

    def loss(model, tokens, positions, expected, mask):
        logits = qwen.logits(model, tokens, positions)
        logits = mx.where(mask, logits, -1e6)
        return -(expected * nn.log_softmax(logits, axis=1)).sum(1).mean()

    def validate():
        p = qwen.probabilities(held, vm)
        return float((-vp * np.log(p.clip(min=1e-9))).sum(1).mean()), dict(zip(vk, p))

    gradient = nn.value_and_grad(qwen.model, loss)
    sampler = np.random.default_rng(47 + stage)
    before, _ = validate()
    best, trace = float("inf"), []
    adapter = folder / "adapters.safetensors"
    for epoch in range(1, epochs + 1):
        qwen.model.train()
        order = sampler.permutation(len(tk))
        for start in range(0, len(order), 8):
            i = order[start:start + 8]
            value, grads = gradient(qwen.model, *qwen.batch([prompts[j] for j in i]),
                                    mx.array(tp[i], dtype=mx.float32), mx.array(tm[i]))
            optimizer.update(qwen.model, grads)
            mx.eval(qwen.model.parameters(), optimizer.state, value)
        score, _ = validate()
        trace.append({"epoch": epoch, "validation_nll": score})
        if score < best:
            best = score
            mx.save_safetensors(str(adapter), dict(tree_flatten(qwen.model.trainable_parameters())))
        print(f"Qwen round {stage}, epoch {epoch}: validation loss {score:.4f}", flush=True)

    qwen.model.load_weights(list(mx.load(str(adapter)).items()), strict=False)
    after, predictions = validate()
    q_choice, q_options = tune(val, predictions, support, (0., .02, .04, .08, .12, .2, 1.))
    simple = pooled(train, step_remaining)
    keys = [(t, left, right, c) for (t, remaining) in sorted(support) for left in range(4)
            for right in range(5) if left + right == remaining for c in range(config["bins"])]
    all_keys = sorted(set(keys) | set(vk))
    valid = valid_actions(all_keys, counts)
    base = np.stack([simple.get(step_remaining(k), (0, np.zeros(len(LABELS))))[1] /
                    (simple.get(step_remaining(k), (0, None))[0] + 12) for k in all_keys])
    base = dict(zip(all_keys, np.where(valid, base, -1e6)))
    b_choice, b_options = tune(val, base, support, (0., .005, .01, .02, .04, .08, 1.))
    q_scores = qwen.probabilities([qwen.encode(k) for k in keys], valid_actions(keys, counts))
    metadata = {"stage": stage, "actions": counts, "penalty": LOCAL_PENALTY, "training_hashes": hashes}
    export(folder / "policy.json", keys, dict(zip(keys, q_scores)), support, q_choice["margin"], counts,
           {**metadata, "model": MODEL_ID, "revision": MODEL_REVISION, "selector": "Qwen"})
    export(folder / "pooled_policy.json", keys, base, support, b_choice["margin"], counts,
           {**metadata, "selector": "Rollouts pooled by step and number still masked"})
    write_json(folder / "adapter_config.json", {"fine_tune_type": "lora", "num_layers": LAYERS,
                                               "lora_parameters": LORA_CONFIG, "base_model": MODEL_ID,
                                               "base_revision": MODEL_REVISION})
    changed = sum(mx.sum((v - initial[k]) ** 2).item() for k, v in tree_flatten(qwen.model.trainable_parameters())) ** 0.5
    write_json(folder / "training_report.json", {**metadata, "trainable_parameters": params,
                                                "starting_adapter": sha(starting),
                                                "local_model": sha(model_path / "model.safetensors"),
                                                "fit_seeds": sorted({r[1] for r in train}),
                                                "calibration_seeds": sorted({r[1] for r in val}),
                                                "fit_states": len(train), "fit_cells": len(tk),
                                                "calibration_states": len(val),
                                                "supported_step_counts": sorted(support), "before_nll": before,
                                                "after_nll": after, "weight_change_l2": changed, "history": trace,
                                                "qwen": q_choice, "qwen_thresholds": q_options,
                                                "pooled": b_choice, "pooled_thresholds": b_options})
    print(f"Round {stage}: Qwen calibration {q_choice}; pooled calibration {b_choice}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=int, choices=(1, 2))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--epochs", default=4, type=int)
    args = parser.parse_args()
    if args.epochs < 1 or (OUT / "lock.json").exists():
        parser.error("Use a positive epoch count before the holdout is locked")
    fit(args.stage, args.model, args.epochs)
