"""Check validation-fitted calibration of scores for the existing reference pairs."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from evaluate_reference_pairs import (
    CHECKPOINT, CNNModel, DISTANCES, HERE, MODEL_SOURCE, TIMES, VAL_SEED, VOCAB,
    bootstrap, digest, eligible_records, pair_loss, read_split, score_panels,
)

TEMPERATURES = (0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEEDS = (8821, 8822)
KINDS = ("independent", "conditional")


def score_mix(background, frozen, weight):
    if weight == 0:
        return background
    if weight == 1:
        return frozen
    return -np.logaddexp(np.log1p(-weight) - background, np.log(weight) - frozen)


def validation_choice(panels, frequency, kind, time):
    comparisons = [panels[g, time] for g in DISTANCES]
    background = np.stack([-np.log(frequency[p.observed]).sum(axis=1) for p in comparisons])
    scores = {t: np.stack([pair_loss(p, kind, t) for p in comparisons]) for t in TEMPERATURES}
    loss, weight, temperature = min(
        (float(score_mix(background, v, w).mean()), w, t) for t, v in scores.items() for w in WEIGHTS
    )
    return {"temperature": temperature, "checkpoint_weight": weight, "validation_pair_nll": loss}


def check(panels, params, frequency):
    baseline, adjusted = [], {kind: [] for kind in KINDS}
    for (_, t), p in panels.items():
        background = -np.log(frequency[p.observed]).sum(axis=1)
        baseline.append(background)
        for kind in KINDS:
            config = params[kind][str(t)]
            adjusted[kind].append(score_mix(background, pair_loss(p, kind, config["temperature"]),
                                            config["checkpoint_weight"]))
    return baseline, adjusted


def summary(baseline, models):
    base = np.stack(baseline)
    results = {"frequency_pair_nll": float(base.mean())}
    for name, vals in models.items():
        loss = np.stack(vals)
        gain = (base - loss).mean(axis=0)
        results[name] = {"pair_nll": float(loss.mean()), "gain_vs_frequency": float(gain.mean()),
                         "gain_vs_frequency_ci95": bootstrap(gain)}
    gain = (np.stack(models["independent"]) - np.stack(models["conditional"])).mean(axis=0)
    results["conditional_gain_vs_independent"] = float(gain.mean())
    results["conditional_gain_vs_independent_ci95"] = bootstrap(gain)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Run the check with --device cpu.")
    torch.set_num_threads(4)
    train, tr_files, _ = read_split("train")
    valid, v_files, _ = read_split("val")
    test, te_files, _ = read_split("test")
    val, _ = eligible_records(valid, set(train), None)
    holdout, _ = eligible_records(test, set(train) | set(valid), None)
    inputs = [CHECKPOINT, MODEL_SOURCE, *tr_files, *v_files, *te_files]
    signatures = {str(p.relative_to(HERE.parent)): digest(p) for p in inputs}
    bases = np.bincount([x for row in train for x in row[1:-1]], minlength=VOCAB) + 0.5
    frequency = bases / bases.sum()
    device = torch.device(args.device)
    model = CNNModel(alphabet_size=VOCAB, embed_dim=512, hidden_dim=256)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    model.eval().requires_grad_(False).to(device)
    evidence = score_panels(model, val, device, 96, VAL_SEED, "calibration validation")
    params = {kind: {str(t): validation_choice(evidence, frequency, kind, t) for t in TIMES} for kind in KINDS}
    del evidence

    repeats, baseline, models = {}, [], {kind: [] for kind in KINDS}
    for seed in SEEDS:
        panels = score_panels(model, holdout, device, 96, seed, f"calibration holdout {seed}")
        base, adjusted = check(panels, params, frequency)
        repeats[str(seed)] = summary(base, adjusted)
        baseline.extend(base)
        for kind in KINDS:
            models[kind].extend(adjusted[kind])
    overall = summary(baseline, models)
    if signatures != {str(p.relative_to(HERE.parent)): digest(p) for p in inputs}:
        raise RuntimeError("Evaluation inputs changed during scoring")

    path = HERE / "reference_calibration_report.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"scope": "Aggregate scores for existing reference records",
                               "temperature_grid": TEMPERATURES, "model_weight_grid": WEIGHTS,
                               "validation_seed": VAL_SEED, "new_holdout_seeds": SEEDS,
                               "validation_peptides": len(val), "holdout_peptides": len(holdout),
                               "inputs_sha256": signatures, "runner_sha256": digest(HERE / "evaluate_reference_pairs.py"),
                               "parameters": params, "repeats": repeats, "overall": overall},
                              indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"Saved {path.name}. {overall}", flush=True)


if __name__ == "__main__":
    main()
