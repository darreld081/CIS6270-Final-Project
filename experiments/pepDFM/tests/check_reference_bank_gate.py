"""Validate confidence-weighted likelihood of fixed reference pairs against the supplied bank."""

from itertools import groupby
import json

import numpy as np

from check_reference_background import joint_frequencies, length_group, residue_frequencies, training_counts
from check_reference_neighbor_counts import (
    MINIMUM_GAIN, VALIDATION_REPEATS, context_ratios, score_panels, training_context_counts,
)
from check_reference_score_ceiling import BANK_SCALES, CONFIRMATION_SEEDS, PRIOR_REPORT, fit_position_counts
from evaluate_reference_pairs import HERE, VOCAB, bootstrap, digest, read_split
from matched_reference_context import (
    DISTANCES, HOLDOUT_SEEDS, TIMES, VALIDATION_SEED, choose_layouts, filtered_records, matched_inputs,
    one_site_signatures,
)

NEIGHBOR_REPORT = HERE / "reference_neighbor_counts_report.json"
THRESHOLDS = (0.0, 2.0, 4.0, 6.0, 8.0)
WEIGHTS = (0.0, 0.10, 0.25, 0.50, 0.75)


def bank_likelihood(bank, noisy, slots, observed, time, frequency):
    count = len(noisy)
    confidence = np.full(count, -np.inf)
    probabilities = {scale: np.zeros(count) for scale in BANK_SCALES}
    if len(bank) == 0:
        return confidence, probabilities
    body = noisy[:, 1:-1]
    left, right, known, changed = slots.T - 1
    row = np.arange(count)
    used = np.ones_like(body, dtype=bool)
    used[row[:, None], slots - 1] = False
    eligible = (bank[:, known].T == body[row, known, None]) & (bank[:, left].T != body[row, left, None])
    eligible &= (bank[:, right].T != body[row, right, None]) & (bank[:, changed].T != body[row, changed, None])
    match_count = ((body[:, None] == bank[None]) & used[:, None]).sum(axis=-1)
    correct = (bank[:, left].T == observed[:, :1]) & (bank[:, right].T == observed[:, 1:])
    top = np.max(np.where(eligible, match_count, 0), axis=1)
    displacement = match_count - top[:, None]
    random_match = (1 - time**2) / VOCAB
    coefficient = np.log1p(time**2 / random_match)
    n_eligible = eligible.sum(axis=1)
    ordinary_log_likelihood = (np.log(random_match + time**2 * frequency[body]) * used).sum(axis=1)
    for scale in BANK_SCALES:
        reference_weight = np.exp(np.where(eligible, displacement * coefficient * scale, -np.inf))
        normalizer = reference_weight.sum(axis=1)
        has_support = normalizer > 0
        np.divide((reference_weight * correct).sum(axis=1), normalizer, out=probabilities[scale], where=has_support)
        if scale == 1.0:
            log_average = np.log(normalizer[has_support] / n_eligible[has_support])
            confidence[has_support] = (log_average + top[has_support] * coefficient
                                       + used[has_support].sum(axis=1) * np.log(random_match)
                                       - ordinary_log_likelihood[has_support])
    return confidence, probabilities


def bank_panels(records, bank, frequency, seed):
    groups = [np.asarray(list(rows), dtype=np.int64) for _, rows in groupby(records, key=len)]
    rng = np.random.default_rng(seed)
    for gap in DISTANCES:
        layouts = [choose_layouts(x.shape[1], gap, len(x), rng) for x in groups]
        for time in TIMES:
            scores = []
            for x, slots in zip(groups, layouts, strict=True):
                _, nearby, observed = matched_inputs(x, slots, time, rng)
                width = x.shape[1]
                fixed = bank.get(width, np.empty((0, width - 2)))
                scores.append(bank_likelihood(fixed, nearby, slots, observed, time, frequency[length_group(width - 2)]))
            yield (gap, time), (np.concatenate([p[0] for p in scores]),
                                {scale: np.concatenate([p[1][scale] for p in scores]) for scale in BANK_SCALES})


def adjusted_probability(baseline, confidence, bank, setting):
    weight, threshold, scale = setting
    amount = weight * (confidence >= threshold)
    return (1 - amount) * baseline + amount * bank[scale]


def choose_gate(panels):
    settings = {}
    for time in TIMES:
        candidates = {}
        for weight in WEIGHTS:
            for threshold in THRESHOLDS:
                for scale in BANK_SCALES:
                    setting = weight, threshold, scale
                    probabilities = [adjusted_probability(*panels[gap, time][:3], setting) for gap in DISTANCES]
                    candidates[setting] = float(-np.log(probabilities).mean())
        settings[time] = min(candidates, key=candidates.get)
    return settings


def metrics(panel_sets, settings, record_mask=slice(None)):
    plain, original, modified, active = [], [], [], []
    for panels in panel_sets:
        for (_, time), (baseline, confidence, bank, unconditioned) in panels.items():
            setting = settings[time]
            plain.append(-np.log(unconditioned[record_mask]))
            original.append(-np.log(baseline[record_mask]))
            modified.append(-np.log(adjusted_probability(baseline, confidence, bank, setting)[record_mask]))
            active.append((setting[0] > 0) & (confidence[record_mask] >= setting[1]))
    difference = (np.array(original) - np.array(modified)).mean(axis=0)
    neighbor_gain = (np.array(plain) - np.array(original)).mean(axis=0)
    return {"plain_pair_nll": float(np.mean(plain)), "neighbor_pair_nll": float(np.mean(original)),
            "neighbor_gain": float(neighbor_gain.mean()), "neighbor_paired_ci95": bootstrap(neighbor_gain),
            "gated_pair_nll": float(np.mean(modified)),
            "usage": float(np.mean(active)), "gain": float(difference.mean()), "paired_ci95": bootstrap(difference)}


def same_length_separation(records, bank):
    enough = []
    for width, rows in groupby(records, key=len):
        body = np.asarray(list(rows), dtype=np.int64)[:, 1:-1]
        comparison = bank.get(width, np.empty((0, width - 2)))
        mismatch = (body[:, None, :] != comparison[None, :, :]).sum(axis=-1)
        enough.append((mismatch >= 4).all(axis=-1))
    return np.concatenate(enough)


def run():
    splits = {name: read_split(name) for name in ("train", "val", "test")}
    train, raw_validation, raw_test = [splits[name][0] for name in ("train", "val", "test")]
    original = json.loads(PRIOR_REPORT.read_text())
    reference = json.loads(NEIGHBOR_REPORT.read_text())
    sources = {**reference["inputs_sha256"], "tests/check_reference_neighbor_counts.py": reference["runner_sha256"],
               "tests/reference_neighbor_counts_report.json": digest(NEIGHBOR_REPORT)}

    def verify_inputs():
        if any(digest(HERE.parent / path) != expected for path, expected in sources.items()):
            raise RuntimeError("A matched reference input differed from the earlier count experiment")

    verify_inputs()
    signatures = {key for row in train for key in one_site_signatures(row)}
    validation, _ = filtered_records(raw_validation, signatures)
    signatures.update(key for row in raw_validation for key in one_site_signatures(row))
    test, _ = filtered_records(raw_test, signatures)
    del signatures
    if (len(validation), len(test)) != (reference["validation_peptides"], reference["holdout_peptides"]):
        raise RuntimeError("The matched reference record counts changed")
    bank = {width: np.asarray(list(rows), dtype=np.int64)[:, 1:-1]
            for width, rows in groupby(sorted(train, key=len), key=len)}
    counts, joints = training_counts(train)
    global_frequency = counts.sum(axis=0) + 0.5
    global_frequency /= global_frequency.sum()
    strengths = original["statistical_settings"]
    frequency = residue_frequencies(counts, global_frequency, strengths["length_smoothing"])
    priors = joint_frequencies(joints, frequency, strengths["pair_smoothing"])
    position = fit_position_counts(train, frequency)
    ratios = context_ratios(training_context_counts(train, len(frequency)), priors)
    base_settings = {float(t): choice for t, choice in reference["base_settings"].items()}
    neighbor_settings = {float(t): choice for t, choice in reference["context_settings"].items()}

    def collect(records, seed):
        baseline = score_panels(records, seed, priors, frequency, position, ratios, base_settings)
        panels = {}
        for key, (confidence, supported) in bank_panels(records, bank, frequency, seed):
            plain, conditional = baseline[key]
            weight, strength = neighbor_settings[key[1]]
            calibrated = (1 - weight) * plain + weight * conditional[strength]
            panels[key] = calibrated, confidence, supported, plain
        return panels

    fit = collect(validation, VALIDATION_SEED)
    settings = choose_gate(fit)
    fit_metrics = metrics([fit], settings)
    repeated = metrics([collect(validation, s) for s in VALIDATION_REPEATS], settings)
    if abs(repeated["neighbor_pair_nll"] - reference["validation_repeats"]["neighbor_pair_nll"]) > 1e-10:
        raise RuntimeError("The validation neighbor score did not reproduce")
    print(f"Bank gate validation fit {fit_metrics}", flush=True)
    print(f"Bank gate extra validation corruptions {repeated}", flush=True)
    scores, audit = {}, {}
    if repeated["gain"] >= MINIMUM_GAIN and repeated["paired_ci95"][0] > 0:
        separated = same_length_separation(test, bank)
        audit["minimum_same_length_training_mismatches"] = 4
        audit["peptides_audited"] = int(separated.sum())
        for label, seeds in (("matched", HOLDOUT_SEEDS), ("confirmation", CONFIRMATION_SEEDS)):
            panels = [collect(test, s) for s in seeds]
            scores[label] = metrics(panels, settings)
            if abs(scores[label]["neighbor_pair_nll"] - reference["scores"][label]["neighbor_pair_nll"]) > 1e-10:
                raise RuntimeError("The held-out neighbor score did not reproduce")
            print(f"Bank gate {label} scores {scores[label]}", flush=True)
            if separated.any():
                audit[label] = metrics(panels, settings, separated)
                print(f"Bank gate {label}, four-substitution audit {audit[label]}", flush=True)
    verify_inputs()
    output = HERE / "reference_bank_gate_report.json"
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({
        "scope": "Aggregate scores of observed reference pairs using a gated fixed-record comparison",
        "inputs_sha256": sources, "runner_sha256": digest(HERE / "check_reference_bank_gate.py"),
        "validation_seed": VALIDATION_SEED, "validation_repeat_seeds": VALIDATION_REPEATS,
        "matched_seeds": HOLDOUT_SEEDS, "confirmation_seeds": CONFIRMATION_SEEDS,
        "holdout_minimum_validation_gain": MINIMUM_GAIN, "thresholds": THRESHOLDS, "weights": WEIGHTS,
        "bank_scales": BANK_SCALES, "validation_peptides": len(validation), "holdout_peptides": len(test),
        "settings": settings, "validation_fit": fit_metrics, "validation_repeats": repeated, "scores": scores,
        "same_length_similarity_audit": audit,
    }, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(output)


if __name__ == "__main__":
    run()
