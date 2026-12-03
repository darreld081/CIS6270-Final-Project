"""Evaluate support-aware scores for the same observed pairs and a fixed record bank."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import groupby
import json

import numpy as np
import torch

from check_reference_background import joint_frequencies, length_group, residue_frequencies, training_counts
from check_reference_calibration import TEMPERATURES
from evaluate_reference_pairs import CHECKPOINT, CNNModel, HERE, MODEL_SOURCE, VOCAB, bootstrap, digest, read_split
from matched_reference_context import (
    DISTANCES, HOLDOUT_SEEDS, TIMES, VALIDATION_SEED, choose_layouts, filtered_records,
    matched_inputs, one_site_signatures, score_panels,
)

PRIOR_REPORT = HERE / "matched_reference_report.json"
CONFIRMATION_SEEDS = (8871, 8872)
STATISTIC_WEIGHTS = (0.0, 0.5, 1.0)
MODEL_WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)
BANK_WEIGHTS = (0.0, 0.10, 0.25, 0.50, 0.75)
BANK_SCALES = (0.35, 0.70, 1.0)


@dataclass(frozen=True)
class Evidence:
    observed: np.ndarray
    wrong: np.ndarray
    positions: np.ndarray
    visible_counts: np.ndarray
    bank_observed_mass: dict[float, np.ndarray]


def position_class(index, length):
    return np.where(index < 3, index, np.maximum(3, 7 - length + index))


def fit_position_counts(train, marginal):
    counts = np.zeros((len(marginal), 7, VOCAB))
    for row in train:
        body = np.array(row[1:-1])
        bucket = length_group(len(body))
        np.add.at(counts[bucket], (position_class(np.arange(len(body)), len(body)), body), 1)
    counts += 256 * marginal[:, None, :]
    return counts / counts.sum(axis=-1, keepdims=True)


def fixed_bank_scores(bank, visible, slots, observed, time):
    """Evaluate observed outcomes against weighted members of the supplied training bank."""
    n = len(visible)
    results = {scale: np.full(n, np.nan) for scale in BANK_SCALES}
    if not len(bank):
        return results
    bodies = visible[:, 1:-1]
    hidden = np.zeros_like(bodies, dtype=bool)
    hidden[np.arange(n)[:, None], slots[:, [0, 1, 3]] - 1] = True
    compare = (bodies[:, None, :] == bank[None, :, :]) & ~hidden[:, None, :]
    matches = compare.sum(axis=2)
    context = slots[:, 2] - 1
    left, right = slots[:, :2].T - 1
    left_bank, right_bank = bank[:, left].T, bank[:, right].T
    wrong = bodies[np.arange(n)[:, None], slots[:, :2] - 1]
    eligible = ((bank[:, context].T == bodies[np.arange(n), context][:, None])
                & (left_bank != wrong[:, :1]) & (right_bank != wrong[:, 1:]))
    correct = (left_bank == observed[:, :1]) & (right_bank == observed[:, 1:])
    best = np.max(np.where(eligible, matches, 0), axis=1, keepdims=True)
    coefficient = np.log1p(VOCAB * time**2 / (1 - time**2))
    for scale in BANK_SCALES:
        shifted = np.where(eligible, (matches - best) * coefficient * scale, -np.inf)
        weights = np.exp(shifted)
        totals = weights.sum(axis=1)
        np.divide((weights * correct).sum(axis=1), totals, out=results[scale], where=totals > 0)
    return results


def replay_evidence(records, bank, seed):
    """Reuse the matched experiment's draws so each score sees the same evidence."""
    groups = [np.asarray(list(rows), dtype=np.int64) for _, rows in groupby(records, key=len)]
    random = np.random.default_rng(seed)
    output = {}
    for gap in DISTANCES:
        slot_groups = [choose_layouts(x.shape[1], gap, len(x), random) for x in groups]
        for t in TIMES:
            known, wrong, positions, counts = [], [], [], []
            masses = {scale: [] for scale in BANK_SCALES}
            for x, slots in zip(groups, slot_groups, strict=True):
                _, nearby, observed = matched_inputs(x, slots, t, random)
                rows = np.arange(len(x))[:, None]
                excluded = np.zeros_like(x, dtype=bool)
                excluded[rows, slots[:, [0, 1, 3]]] = True
                excluded[:, (0, -1)] = True
                histogram = ((nearby[:, :, None] == np.arange(VOCAB)) & ~excluded[:, :, None]).sum(axis=1)
                known.append(observed)
                wrong.append(nearby[rows, slots[:, :2]])
                positions.append(position_class(slots[:, :2] - 1, x.shape[1] - 2))
                counts.append(histogram)
                probabilities = fixed_bank_scores(bank.get(x.shape[1], np.empty((0, x.shape[1] - 2))),
                                                 nearby, slots, observed, t)
                for s, v in probabilities.items():
                    masses[s].append(v)
            output[gap, t] = Evidence(np.concatenate(known), np.concatenate(wrong), np.concatenate(positions),
                                      np.concatenate(counts), {s: np.concatenate(v) for s, v in masses.items()})
    return output


def allowed_symbols(evidence):
    allowed = (np.arange(VOCAB) >= 4) & (np.arange(VOCAB) != evidence.wrong[:, :, None])
    if not np.take_along_axis(allowed, evidence.observed[..., None], axis=-1).all():
        raise RuntimeError("A reference outcome contradicts the fixed corruption rules")
    return allowed


def joint_mass(table, evidence, support):
    left, right = evidence.observed.T
    observed = table[np.arange(len(table)), left, right]
    total = np.einsum("ni,nij,nj->n", support[:, 0], table, support[:, 1])
    return observed / total, total


def model_mass(panel, support, temperature):
    z = panel.logits["nearby"].astype(np.float64) / temperature
    z -= z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    ref = np.take_along_axis(p, panel.observed[..., None], axis=-1).squeeze(-1)
    valid = (p * support).sum(axis=-1)
    return ref.prod(axis=1) / valid.prod(axis=1), valid.prod(axis=1)


def statistical_scores(table, evidence, support, frequency, position_profile, time):
    ratios = position_profile / frequency[:, None, :]
    counts = evidence.visible_counts.copy()
    counts[:, :4] = 0
    composition = time**2 * counts + 16 * frequency
    composition /= composition.sum(axis=1, keepdims=True)
    ratio_comp = composition / frequency
    output = {}
    for position_power in STATISTIC_WEIGHTS:
        for composition_power in STATISTIC_WEIGHTS:
            factors = ratios**position_power * ratio_comp[:, None, :]**composition_power
            weighted = table * factors[:, 0, :, None] * factors[:, 1, None, :]
            output[position_power, composition_power] = joint_mass(weighted, evidence, support)[0]
    return output


def score_components(panels, evidence, buckets, marginal, joint, position, old_settings):
    core, replay, support_reference, new = {}, {}, {}, {}
    for key, p in panels.items():
        gap, time = key
        ev = evidence[key]
        if not np.array_equal(p.observed, ev.observed):
            raise ValueError("The evaluation and the observable context disagree")
        support = allowed_symbols(ev)
        table = joint[gap][buckets]
        prior, prior_z = joint_mass(table, ev, support)
        old = old_settings[str(time)]["aware"]
        old_model, model_z = model_mass(p, support, old["temperature"])
        mix = old["checkpoint_weight"]
        raw = (1 - mix) * prior * prior_z + mix * old_model * model_z
        replay[key] = -np.log(raw)
        support_reference[key] = -np.log(raw / ((1 - mix) * prior_z + mix * model_z))
        core[key] = {temp: model_mass(p, support, temp)[0] for temp in TEMPERATURES}
        profile = position[buckets[:, None], ev.positions]
        new[key] = statistical_scores(table, ev, support, marginal[buckets], profile, time)
    return replay, support_reference, core, new


def fit_scores(core, statistics, evidence):
    """Select the reference scoring settings on validation, before either report test."""
    selected = {}
    for t in TIMES:
        keys = [(gap, t) for gap in DISTANCES]
        stats = {k: np.stack([statistics[p][k] for p in keys]) for k in statistics[keys[0]]}
        checkpoint = {k: np.stack([core[p][k] for p in keys]) for k in TEMPERATURES}
        banks = {k: np.stack([evidence[p].bank_observed_mass[k] for p in keys]) for k in BANK_SCALES}
        _, stat = min((float(-np.log(p).mean()), k) for k, p in stats.items())
        loss, options, no_bank = float("inf"), None, (float("inf"), None, None)
        for temp, prob in checkpoint.items():
            for weight in MODEL_WEIGHTS:
                base = (1 - weight) * stats[stat] + weight * prob
                no_bank = min(no_bank, (float(-np.log(base).mean()), temp, weight))
                for scale, prior in banks.items():
                    available = np.where(np.isfinite(prior), prior, base)
                    for bank_weight in BANK_WEIGHTS:
                        score = (1 - bank_weight) * base + bank_weight * available
                        mean_loss = float(-np.log(score).mean())
                        if mean_loss < loss:
                            loss = mean_loss
                            options = (temp, weight, scale, bank_weight)
        temp, weight, scale, bank_weight = options
        selected[str(t)] = {"position_weight": stat[0], "composition_weight": stat[1],
                             "temperature": temp, "checkpoint_weight": weight,
                             "bank_scale": scale, "bank_weight": bank_weight, "validation_nll": loss,
                             "without_bank": {"temperature": no_bank[1], "checkpoint_weight": no_bank[2],
                                              "validation_nll": no_bank[0]}}
    return selected


def evaluate(components, evidence, settings):
    old, restricted, core, stats = components
    output = {}
    for key in old:
        s = settings[str(key[1])]
        stat = stats[key][s["position_weight"], s["composition_weight"]]
        weight = s["checkpoint_weight"]
        background = (1 - weight) * stat + weight * core[key][s["temperature"]]
        b = s["bank_weight"]
        bank = evidence[key].bank_observed_mass[s["bank_scale"]]
        combined = (1 - b) * background + b * np.where(np.isfinite(bank), bank, background)
        ref = s["without_bank"]
        w = ref["checkpoint_weight"]
        without_bank = (1 - w) * stat + w * core[key][ref["temperature"]]
        output[key] = {"previous": old[key], "same_score_with_known_support": restricted[key],
                       "calibrated_reference_score": -np.log(without_bank),
                       "calibrated_reference_score_with_bank": -np.log(combined)}
    return output


def summarize(rows):
    old = np.stack([p["previous"] for p in rows])
    support = np.stack([p["same_score_with_known_support"] for p in rows])
    out = {}
    for name in rows[0]:
        scores = np.stack([p[name] for p in rows])
        difference = (old - scores).mean(axis=0)
        support_difference = (support - scores).mean(axis=0)
        out[name] = {"pair_nll": float(scores.mean()), "gain_vs_previous": float(difference.mean()),
                     "paired_ci95": bootstrap(difference), "gain_vs_known_support": float(support_difference.mean()),
                     "paired_ci95_vs_known_support": bootstrap(support_difference)}
    return out


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("Metal is unavailable. Try --device cpu.")
    torch.set_num_threads(4)
    splits = {name: read_split(name) for name in ("train", "val", "test")}
    train, val_raw, test_raw = [splits[name][0] for name in ("train", "val", "test")]
    signatures = {k for row in train for k in one_site_signatures(row)}
    validation, _ = filtered_records(val_raw, signatures)
    signatures.update(k for row in val_raw for k in one_site_signatures(row))
    test, _ = filtered_records(test_raw, signatures)
    del signatures
    old = json.loads(PRIOR_REPORT.read_text())
    if len(validation) != old["validation_peptides"] or len(test) != old["holdout_peptides"]:
        raise ValueError("The existing matched benchmark's peptide counts differ")
    if args.smoke:
        validation, test = validation[:20], test[:20]
    sources = [CHECKPOINT, MODEL_SOURCE, PRIOR_REPORT, HERE / "matched_reference_context.py",
               HERE / "check_reference_background.py", HERE / "check_reference_calibration.py",
               HERE / "evaluate_reference_pairs.py", *[p for _, paths, _ in splits.values() for p in paths]]
    hashes = {str(p.relative_to(HERE.parent)): digest(p) for p in sources}
    if any(hashes[k] != v for k, v in old["inputs_sha256"].items()):
        raise ValueError("Benchmark inputs differ from the previous matched evaluation")
    if hashes["tests/matched_reference_context.py"] != old["runner_sha256"]:
        raise ValueError("The previous panel construction code has changed")

    counts, pair_counts = training_counts(train)
    global_frequency = counts.sum(axis=0) + 0.5
    global_frequency /= global_frequency.sum()
    settings = old["statistical_settings"]
    marginal = residue_frequencies(counts, global_frequency, settings["length_smoothing"])
    joint = joint_frequencies(pair_counts, marginal, settings["pair_smoothing"])
    position = fit_position_counts(train, marginal)
    bank = {length: np.asarray(list(rows), dtype=np.int64)[:, 1:-1]
            for length, rows in groupby(sorted(train, key=len), key=len)}

    device = torch.device(args.device)
    model = CNNModel(alphabet_size=VOCAB, embed_dim=512, hidden_dim=256)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    model.eval().requires_grad_(False).to(device)

    def collect(records, seed, label):
        panels = score_panels(model, records, device, 96, seed, label)
        evidence = replay_evidence(records, bank, seed)
        bins = length_group(np.array([len(x) - 2 for x in records]))
        return score_components(panels, evidence, bins, marginal, joint, position, old["validation_calibration"]), evidence

    v, e = collect(validation, VALIDATION_SEED, "score validation")
    chosen = fit_scores(v[2], v[3], e)
    val = summarize(list(evaluate(v, e, chosen).values()))
    del v, e
    print(f"Validation fitted score settings. NLL {val}", flush=True)

    comparisons, repeats = {}, {}
    for label, seeds in (("matched", HOLDOUT_SEEDS), ("confirmation", CONFIRMATION_SEEDS)):
        rows = []
        for seed in seeds:
            values, evidence = collect(test, seed, f"{label} {seed}")
            scored = list(evaluate(values, evidence, chosen).values())
            rows.extend(scored)
            repeats[str(seed)] = summarize(scored)
        comparisons[label] = summarize(rows)
    reproduced = comparisons["matched"]["previous"]["pair_nll"]
    if not args.smoke and abs(reproduced - old["holdout_metrics"]["aware_nearby"]["pair_nll"]) > 1e-5:
        raise RuntimeError("The previous reported score did not reproduce")
    if hashes != {str(p.relative_to(HERE.parent)): digest(p) for p in sources}:
        raise RuntimeError("A frozen evaluation input changed")
    out = HERE / ("reference_score_ceiling_smoke.json" if args.smoke else "reference_score_ceiling_report.json")
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({
        "scope": "Aggregate likelihood scores of observed reference pairs",
        "inputs_sha256": hashes, "runner_sha256": digest(HERE / "check_reference_score_ceiling.py"),
        "validation_peptides": len(validation), "holdout_peptides": len(test), "validation_seed": VALIDATION_SEED,
        "matched_seeds": HOLDOUT_SEEDS, "confirmation_seeds": CONFIRMATION_SEEDS,
        "configuration": {"temperatures": TEMPERATURES, "statistic_weights": STATISTIC_WEIGHTS,
                          "model_weights": MODEL_WEIGHTS, "bank_weights": BANK_WEIGHTS, "bank_scales": BANK_SCALES},
        "validation_settings": chosen, "validation_scores": val, "scores": comparisons, "by_seed": repeats,
    }, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(f"Saved {out.name}. {comparisons}", flush=True)


if __name__ == "__main__":
    run()
