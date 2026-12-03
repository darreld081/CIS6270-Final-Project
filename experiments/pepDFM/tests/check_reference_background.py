"""Compare reference-pair scores against length- and distance-aware data baselines."""

from __future__ import annotations

import argparse
from itertools import groupby
import json
from statistics import mean

import numpy as np
import torch

from check_reference_calibration import TEMPERATURES, WEIGHTS, score_mix
from evaluate_reference_pairs import (
    CHECKPOINT, CNNModel, DISTANCES, HERE, MODEL_SOURCE, TIMES, VAL_SEED, VOCAB,
    bootstrap, digest, eligible_records, pair_loss, read_split, score_panels,
)

LENGTH_BOUNDS = (10, 20, 35)
LENGTH_SMOOTHING = (64, 256, 1024)
PAIR_SMOOTHING = (128, 512, 2048)
SEEDS = (8841, 8842)
PRIOR_REPORT = HERE / "reference_calibration_report.json"


def length_group(length):
    return np.searchsorted(LENGTH_BOUNDS, length, side="left")


def training_counts(records):
    groups = len(LENGTH_BOUNDS) + 1
    residues = np.zeros((groups, VOCAB), dtype=np.float64)
    pairs = {d: np.zeros((groups, VOCAB, VOCAB), dtype=np.float64) for d in DISTANCES}
    for length, rows in groupby(sorted(records, key=len), key=len):
        seq = np.asarray(list(rows), dtype=np.int64)[:, 1:-1]
        bucket = length_group(length - 2)
        residues[bucket] += np.bincount(seq.flatten(), minlength=VOCAB)
        left, right = np.triu_indices(length - 2, k=1)
        for distance in DISTANCES:
            use = right - left == 1 if distance == "adjacent" else right - left >= 4
            observed = seq[:, left[use]] * VOCAB + seq[:, right[use]]
            # Every training record contributes the same total count per distance class.
            counts = np.bincount(observed.flatten(), minlength=VOCAB**2).reshape(VOCAB, VOCAB)
            pairs[distance][bucket] += counts / observed.shape[1]
    return residues, pairs


def residue_frequencies(counts, frequency, strength):
    smoothed = counts + strength * frequency
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def joint_frequencies(counts, residue, strength):
    background = residue[:, :, None] * residue[:, None, :]
    return {d: (c + strength * background) / (c.sum(axis=(1, 2), keepdims=True) + strength)
            for d, c in counts.items()}


def length_scores(panels, buckets, freqs):
    return {key: -np.log(freqs[buckets[:, None], p.observed]).sum(axis=1) for key, p in panels.items()}


def pair_scores(panels, buckets, freqs):
    return {key: -np.log(freqs[key[0]][buckets, p.observed[:, 0], p.observed[:, 1]])
            for key, p in panels.items()}


def panel_mean(scores):
    return mean(float(x.mean()) for x in scores.values())


def fit_mix(validation, background):
    settings = {}
    for t in TIMES:
        keys = [(d, t) for d in DISTANCES]
        prior = np.stack([background[k] for k in keys])
        conditional = {temp: np.stack([pair_loss(validation[k], "conditional", temp) for k in keys])
                       for temp in TEMPERATURES}
        loss, weight, temperature = min(
            (float(score_mix(prior, v, w).mean()), w, temp) for temp, v in conditional.items() for w in WEIGHTS
        )
        settings[str(t)] = {"temperature": temperature, "checkpoint_weight": weight, "validation_pair_nll": loss}
    return settings


def combined(panels, background, settings):
    scores = {}
    for key, p in panels.items():
        config = settings[str(key[1])]
        frozen = pair_loss(p, "conditional", config["temperature"])
        scores[key] = score_mix(background[key], frozen, config["checkpoint_weight"])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("Metal is unavailable. Use --device cpu on this machine.")
    torch.set_num_threads(4)
    split = {name: read_split(name) for name in ("train", "val", "test")}
    train, val_raw, test_raw = [split[name][0] for name in ("train", "val", "test")]
    val, _ = eligible_records(val_raw, set(train), None)
    test, _ = eligible_records(test_raw, set(train) | set(val_raw), None)
    val_bins = np.array([length_group(len(s) - 2) for s in val])
    test_bins = np.array([length_group(len(s) - 2) for s in test])
    sources = [CHECKPOINT, MODEL_SOURCE, PRIOR_REPORT, *[f for data in split.values() for f in data[1]]]
    frozen = {str(p.relative_to(HERE.parent)): digest(p) for p in sources}

    counts, joint = training_counts(train)
    frequency = counts.sum(axis=0) + 0.5
    frequency /= frequency.sum()
    device = torch.device(args.device)
    model = CNNModel(alphabet_size=VOCAB, embed_dim=512, hidden_dim=256)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    model.eval().requires_grad_(False).to(device)
    validation = score_panels(model, val, device, 96, VAL_SEED, "background validation")
    length_strength = min(LENGTH_SMOOTHING,
                          key=lambda n: panel_mean(length_scores(validation, val_bins,
                                                                 residue_frequencies(counts, frequency, n))))
    residue = residue_frequencies(counts, frequency, length_strength)
    pair_strength = min(PAIR_SMOOTHING,
                        key=lambda n: panel_mean(pair_scores(validation, val_bins, joint_frequencies(joint, residue, n))))
    joint_prior = joint_frequencies(joint, residue, pair_strength)
    prior_val = pair_scores(validation, val_bins, joint_prior)
    settings = fit_mix(validation, prior_val)
    incumbent = json.loads(PRIOR_REPORT.read_text())["parameters"]["conditional"]
    print(f"Validation selected length smoothing {length_strength}, pair smoothing {pair_strength}.", flush=True)
    del validation

    pooled, repeats = {}, {}
    for seed in SEEDS:
        panels = score_panels(model, test, device, 96, seed, f"background holdout {seed}")
        global_score = {k: -np.log(frequency[p.observed]).sum(axis=1) for k, p in panels.items()}
        prior = pair_scores(panels, test_bins, joint_prior)
        losses = {"global_frequency": global_score,
                  "existing_calibrated_score": combined(panels, global_score, incumbent),
                  "length_frequency": length_scores(panels, test_bins, residue),
                  "length_and_distance_prior": prior,
                  "calibrated_score_with_new_prior": combined(panels, prior, settings)}
        repeats[str(seed)] = {name: panel_mean(scores) for name, scores in losses.items()}
        for name, scores in losses.items():
            pooled.setdefault(name, []).extend(scores.values())

    overall = {name: float(np.mean(rows)) for name, rows in pooled.items()}
    base = np.stack(pooled["existing_calibrated_score"])
    differences = {name: (base - np.stack(v)).mean(axis=0) for name, v in pooled.items()}
    paired = {name: {"lower_nll_gain": float(d.mean()), "ci95": bootstrap(d)}
              for name, d in differences.items() if name != "existing_calibrated_score"}
    if frozen != {str(p.relative_to(HERE.parent)): digest(p) for p in sources}:
        raise RuntimeError("An evaluation input changed")
    report = {"scope": "Aggregate evaluation of observed pairs",
              "validation_peptides": len(val), "holdout_peptides": len(test),
              "validation_seed": VAL_SEED, "holdout_seeds": SEEDS, "inputs_sha256": frozen,
              "runner_sha256": digest(HERE / "evaluate_reference_pairs.py"),
              "calibration_runner_sha256": digest(HERE / "check_reference_background.py"),
              "length_bounds": LENGTH_BOUNDS, "length_smoothing_candidates": LENGTH_SMOOTHING,
              "pair_smoothing_candidates": PAIR_SMOOTHING, "selected_length_smoothing": length_strength,
              "selected_pair_smoothing": pair_strength, "validation_mix": settings,
              "nll_by_seed": repeats, "mean_pair_nll": overall, "paired_vs_existing_score": paired}
    path = HERE / "reference_background_report.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"Saved {path.name}. Pair NLL {overall}", flush=True)


if __name__ == "__main__":
    main()
