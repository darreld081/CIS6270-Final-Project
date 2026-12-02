"""Train Qwen and a numerical ranker on the same paired repair decisions."""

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

from path_count_qwen import gated_pick, sha
from train_policy import LAYERS, LORA_CONFIG, MODEL_ID, MODEL_REVISION, QwenTiming, write_json

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/adaptive_repair_v1"
LABELS = "ABCD"
LOCAL_PENALTY = 8.0


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replays(stage):
    fit, cal, hashes, seen = [], [], {}, set()
    design = None
    for round_number in range(1, stage + 1):
        for slot in (0, 1):
            path = OUT / f"replay_r{round_number}_seed{slot}.json"
            data = read(path)
            c = data["config"]
            cohorts = c["fit"] + c["calibration"]
            settings = (c["window"], c["steps"], c["actions"])
            if (data["seeds"] != cohorts or c["slot"] != slot or c["stage"] != round_number
                    or set(cohorts) & seen or (design is not None and design != settings)):
                raise ValueError(f"Incompatible replay data in {path.name}")
            design = settings
            seen.update(cohorts)
            hashes[path.name] = sha(path)
            for row in data["rows"]:
                n = row["repeats"]
                hits = (np.asarray(row["hits"], dtype=np.float64) - row["hits"][0]) / n
                reward = hits - LOCAL_PENALTY * np.asarray(row["span_delta"], dtype=np.float64)
                item = (slot, row["seed"], tuple(row["key"]), n, hits, reward)
                if row["seed"] in c["fit"]:
                    fit.append(item)
                elif round_number == stage and row["seed"] in c["calibration"]:
                    cal.append(item)
    if not fit or not cal or len(design[-1]) != len(LABELS):
        raise ValueError("No compatible fitting and calibration examples")
    return fit, cal, design, hashes


def group(key):
    phase, remaining, wrong, _ = key
    return phase, remaining, wrong.bit_count()


def labels(records, keys):
    counts = defaultdict(int)
    sums = defaultdict(lambda: np.zeros(len(LABELS)))
    for _, _, key, n, _, reward in records:
        counts[key] += n
        sums[key] += n * reward
    # Preserve close choices in the targets and shrink low-replicate estimates.
    logits = np.stack([10 * sums[key] / (counts[key] + 8) for key in keys])
    weight = np.exp(logits - logits.max(1, keepdims=True))
    return weight / weight.sum(1, keepdims=True)


class RepairQwen(QwenTiming):
    def __init__(self, model_path, steps, window):
        super().__init__(model_path, steps)
        first, _, self.width = window
        self.first = first
        ids = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in LABELS]
        if any(len(a) != 1 for a in ids) or len({x[0] for x in ids}) != len(ids):
            raise ValueError("Expected four distinct single-token action labels")
        self.head = self.model.model.embed_tokens.weight[mx.array([x[0] for x in ids])]

    def prompt(self, key):
        phase, remaining, wrong, conf = key
        start = self.first + self.width * phase + 1
        sites = ", ".join(str(i + 1) for i in range(7) if wrong & (1 << i))
        belief = ("under 20%", "20 to 30%", "at least 30%")[conf]
        content = (f"Sampling steps {start} to {start + self.width - 1}. "
                   f"Motif positions already written incorrectly: {sites}. "
                   f"Other motif positions still masked: {remaining}. "
                   f"The smallest denoiser target probability when the incorrect letters were written was {belief}. "
                   "Choose one action for exact hits and local sequence quality. "
                   "A continue for now, B redraw the incorrect letters using the denoiser, "
                   "C redraw with a 25% chance per letter of using the target, "
                   "D remask the incorrect letters for ordinary sampling. "
                   "Reply with one letter.")
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def probabilities(self, prompts):
        self.model.eval()
        results = []
        for i in range(0, len(prompts), 16):
            logits = self.logits(self.model, *self.batch(prompts[i:i + 16]))
            results.extend(mx.softmax(logits, axis=1).tolist())
        return np.asarray(results)


def features(keys):
    a = np.asarray(keys)
    phase, remaining, wrong, confidence = a.T
    bit = (wrong[:, None] & (1 << np.arange(7))) != 0
    z = np.column_stack((np.eye(3)[phase], remaining / 7, bit,
                         bit.sum(1) / 2, np.eye(3)[confidence]))
    i, j = np.triu_indices(z.shape[1], k=1)
    return np.column_stack((np.ones(len(z)), z, z[:, i] * z[:, j]))


def numeric_fit(train, keys):
    x = features([r[2] for r in train])
    weight = np.asarray([np.sqrt(r[3] / 12) for r in train])
    y = np.stack([r[5] for r in train])
    coefficient = np.linalg.solve(x.T @ (weight[:, None] * x) + np.eye(x.shape[1]) * 20,
                                  x.T @ (weight[:, None] * y))
    return dict(zip(keys, features(keys) @ coefficient))


def calibrate(records, scores, support, thresholds):
    trials = []
    for threshold in thresholds:
        cohorts = defaultdict(list)
        acted = 0
        for slot, seed, key, _, hit, utility in records:
            decision = gated_pick(scores[key], threshold, group(key) in support)
            cohorts[slot, seed].append((utility[decision], hit[decision]))
            acted += int(decision != 0)
        d = [np.asarray([np.mean(rows, axis=0) for (k, _), rows in cohorts.items() if k == slot]).mean(0)
             for slot in (0, 1)]
        trials.append({"margin": threshold, "checkpoint_utility": [float(x[0]) for x in d],
                       "mean_hit_gain": float(np.mean([x[1] for x in d])), "actions": acted,
                       "minimum_utility": float(min(x[0] for x in d))})
    return max(trials, key=lambda t: (t["minimum_utility"], -t["actions"])), trials


def output_policy(path, keys, scores, support, selected, metadata):
    rows = []
    for key in keys:
        a = gated_pick(scores[key], selected["margin"], group(key) in support)
        if a:
            rows.append([*key, a])
    write_json(path, {**metadata, "decisions": rows})
    return len(rows)


def fit(stage, model_path, epochs):
    train, cal, (window, steps, actions), hashes = replays(stage)
    folder = OUT / f"round{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    starting = (HERE / "results/advanced/qwen/adapters.safetensors" if stage == 1
                else OUT / "round1/adapters.safetensors")
    support_cohorts = defaultdict(set)
    for slot, seed, key, *_ in train:
        support_cohorts[group(key)].add((slot, seed))
    support = {k for k, cohorts in support_cohorts.items() if len(cohorts) >= 3 and len({s for s, _ in cohorts}) == 2}
    if not support:
        raise ValueError("No repair state groups are supported across the two checkpoints")
    keys = [(phase, remaining, bits, c) for phase, remaining, wrong in sorted(support)
            for bits in range(1, 128) if bits.bit_count() == wrong for c in range(3)]
    tk, vk = [sorted({r[2] for r in part}) for part in (train, cal)]
    tp, vp = labels(train, tk), labels(cal, vk)
    mx.random.seed(59 + stage)
    model = RepairQwen(model_path, steps, window)
    parameters = model.attach(starting)
    initial = dict(tree_flatten(model.model.trainable_parameters()))
    prompts, held = [[model.prompt(key) for key in k] for k in (tk, vk)]
    optimizer = optim.AdamW(learning_rate=0.00006, weight_decay=0.01)

    def loss(network, token, length, expected):
        return -(expected * nn.log_softmax(model.logits(network, token, length), axis=1)).sum(1).mean()

    def validate():
        p = model.probabilities(held)
        return float((-vp * np.log(p.clip(min=1e-9))).sum(1).mean()), dict(zip(vk, p))

    gradient = nn.value_and_grad(model.model, loss)
    sampler = np.random.default_rng(59 + stage)
    before, _ = validate()
    best, history = float("inf"), []
    adapter = folder / "adapters.safetensors"
    for epoch in range(1, epochs + 1):
        model.model.train()
        order = sampler.permutation(len(tk))
        for i in range(0, len(order), 8):
            idx = order[i:i + 8]
            value, grads = gradient(model.model, *model.batch([prompts[j] for j in idx]),
                                    mx.array(tp[idx], dtype=mx.float32))
            optimizer.update(model.model, grads)
            mx.eval(model.model.parameters(), optimizer.state, value)
        nll, _ = validate()
        history.append({"epoch": epoch, "validation_nll": nll})
        if nll < best:
            best = nll
            mx.save_safetensors(str(adapter), dict(tree_flatten(model.model.trainable_parameters())))
        print(f"Repair Qwen round {stage} epoch {epoch}, validation loss {nll:.4f}", flush=True)

    model.model.load_weights(list(mx.load(str(adapter)).items()), strict=False)
    after, val_probs = validate()
    q_choice, q_trials = calibrate(cal, val_probs, support, (0., .02, .05, .1, .2, .35, .5, 1.))
    numeric = numeric_fit(train, sorted(set(keys) | set(vk)))
    n_choice, n_trials = calibrate(cal, numeric, support, (0., .01, .025, .05, .10, .20, 10.))
    probabilities = dict(zip(keys, model.probabilities([model.prompt(k) for k in keys])))
    metadata = {"stage": stage, "actions": actions, "training_hashes": hashes, "local_penalty": LOCAL_PENALTY}
    if stage == 2:
        write_json(folder / "reopen_scores.json", {**metadata, "rows": [
            [*key, float(probabilities[key][3] - probabilities[key][0]), float(numeric[key][3])]
            for key in keys
        ]})
    q_cells = output_policy(folder / "qwen.json", keys, probabilities, support, q_choice,
                            {**metadata, "model": MODEL_ID, "revision": MODEL_REVISION})
    n_cells = output_policy(folder / "numerical.json", keys, numeric, support, n_choice, metadata)
    scores = {"qwen": q_choice, "numerical": n_choice}
    active = [name for name, count in (("qwen", q_cells), ("numerical", n_cells)) if count > 0]
    feedback = max(active or list(scores), key=lambda name: scores[name]["minimum_utility"])
    change = sum(mx.sum((v - initial[k]) ** 2).item() for k, v in tree_flatten(model.model.trainable_parameters())) ** 0.5
    write_json(folder / "adapter_config.json", {"fine_tune_type": "lora", "num_layers": LAYERS,
                                               "lora_parameters": LORA_CONFIG, "base_model": MODEL_ID,
                                               "base_revision": MODEL_REVISION})
    write_json(folder / "training_report.json", {**metadata, "fit_states": len(train), "calibration_states": len(cal),
               "fit_seeds": sorted({r[1] for r in train}), "calibration_seeds": sorted({r[1] for r in cal}),
               "training_branches": len(LABELS) * sum(r[3] for r in train),
               "starting_adapter_sha256": sha(starting), "model_sha256": sha(model_path / "model.safetensors"),
               "trainable_parameters": parameters, "weight_change_l2": change, "history": history,
               "before_nll": before, "after_nll": after, "qwen": q_choice, "qwen_trials": q_trials,
               "numerical": n_choice, "numerical_trials": n_trials, "qwen_cells": q_cells,
               "numerical_cells": n_cells, "feedback_policy": feedback})
    print(f"Round {stage}: Qwen {q_choice}; numerical {n_choice}; feedback {feedback}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or (OUT / "lock.json").exists():
        parser.error("Fit before final selection and use a positive epoch count")
    fit(args.stage, args.model, args.epochs)
