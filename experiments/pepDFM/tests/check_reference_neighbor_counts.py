"""Check whether a known neighbor improves evaluation of fixed reference pairs."""

import json
from itertools import groupby

import numpy as np

from check_reference_background import joint_frequencies, length_group, residue_frequencies, training_counts
from check_reference_score_ceiling import (
    CONFIRMATION_SEEDS, Evidence, PRIOR_REPORT, allowed_symbols, fit_position_counts, joint_mass,
    position_class, statistical_scores,
)
from evaluate_reference_pairs import HERE, VOCAB, bootstrap, digest, read_split
from matched_reference_context import (
    DISTANCES, FIRST_LENGTH, HOLDOUT_SEEDS, TIMES, VALIDATION_SEED, choose_layouts, context_layouts,
    filtered_records, matched_inputs, one_site_signatures,
)

STRENGTHS = (4.0, 16.0, 64.0)
CONTEXT_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
VALIDATION_REPEATS = (8867, 8868)
MINIMUM_GAIN = 0.01


def side_of_neighbor(targets, neighbor):
    offsets = neighbor[..., None] - targets
    nearest = np.argmin(np.abs(offsets), axis=-1)
    direction = np.take_along_axis(offsets, nearest[..., None], axis=-1).squeeze(-1) > 0
    return 2 * nearest + direction


def training_context_counts(train, bucket_count):
    counts = {gap: np.zeros((bucket_count, 4, VOCAB, VOCAB, VOCAB)) for gap in DISTANCES}
    for width, group in groupby(sorted(train, key=len), key=len):
        if width - 2 < FIRST_LENGTH:
            continue
        rows = np.asarray(list(group), dtype=np.int64)
        bucket = length_group(width - 2)
        for gap in DISTANCES:
            layouts = context_layouts(width, gap)
            slots = np.array([(a, b, c) for a, b, near, _ in layouts for c in near])
            weights = np.array([1 / (len(layouts) * len(near)) for _, _, near, _ in layouts for _ in near])
            side = side_of_neighbor(slots[:, :2], slots[:, 2])
            a, b, c = slots.T
            shape = counts[gap].shape[1:]
            for chunk in np.array_split(rows, max(1, (len(rows) + 63) // 64)):
                codes = np.ravel_multi_index((side[None], chunk[:, c], chunk[:, a], chunk[:, b]), shape)
                counts[gap][bucket] += np.bincount(codes.ravel(), np.broadcast_to(weights, codes.shape).ravel(),
                                                  minlength=int(np.prod(shape))).reshape(shape)
    return counts


def normalize(table):
    return table / table.sum(axis=(-2, -1), keepdims=True)


def context_ratios(counts, priors):
    output = {}
    for gap, local in counts.items():
        pooled = local.sum(axis=0)
        pooled_base = normalize(pooled.sum(axis=1) + 32 * priors[gap].mean(axis=0))
        pooled_effect = normalize(pooled + 32 * pooled_base[:, None]) / pooled_base[:, None]
        local_base = normalize(local.sum(axis=2) + 32 * priors[gap][:, None])
        backoff = normalize(local_base[:, :, None] * pooled_effect[None, :])
        output[gap] = {strength: normalize(local + strength * backoff) / local_base[:, :, None]
                       for strength in STRENGTHS}
    return output


def observable_panels(records, seed):
    """Replay the matched corruption and collect statistics of only the supplied context."""
    groups = [np.asarray(list(rows), dtype=np.int64) for _, rows in groupby(records, key=len)]
    rng = np.random.default_rng(seed)
    for gap in DISTANCES:
        layouts = [choose_layouts(x.shape[1], gap, len(x), rng) for x in groups]
        for time in TIMES:
            columns = []
            for x, slots in zip(groups, layouts, strict=True):
                _, nearby, observed = matched_inputs(x, slots, time, rng)
                rows = np.arange(len(x))[:, None]
                visible = np.ones_like(x, dtype=bool)
                visible[rows, slots[:, [0, 1, 3]]] = False
                visible[:, (0, -1)] = False
                composition = ((nearby[:, :, None] == np.arange(VOCAB)) & visible[:, :, None]).sum(axis=1)
                columns.append((observed, nearby[rows, slots[:, :2]], position_class(slots[:, :2] - 1, x.shape[1] - 2),
                                composition, nearby[rows[:, 0], slots[:, 2]], side_of_neighbor(slots[:, :2], slots[:, 2])))
            observed, wrong, positions, composition, neighbor, side = (np.concatenate(v) for v in zip(*columns, strict=True))
            yield (gap, time), Evidence(observed, wrong, positions, composition, {}), neighbor, side


def score_panels(records, seed, priors, frequencies, positions, ratios, base_settings=None):
    buckets = length_group(np.array([len(x) - 2 for x in records]))
    panels = {}
    for (gap, time), evidence, neighbor, side in observable_panels(records, seed):
        table = priors[gap][buckets]
        freq = frequencies[buckets]
        profile = positions[buckets[:, None], evidence.positions]
        support = allowed_symbols(evidence)
        if base_settings is None:
            panels[gap, time] = statistical_scores(table, evidence, support, freq, profile, time)
            continue
        pos, comp = base_settings[time]
        counts = evidence.visible_counts.copy()
        counts[:, :4] = 0
        composition = time**2 * counts + 16 * freq
        composition /= composition.sum(axis=1, keepdims=True)
        factors = (profile / freq[:, None, :])**pos * (composition[:, None, :] / freq[:, None, :])**comp
        weighted = table * factors[:, 0, :, None] * factors[:, 1, None, :]
        base, _ = joint_mass(weighted, evidence, support)
        conditioned = {strength: joint_mass(weighted * effect[buckets, side, neighbor], evidence, support)[0]
                       for strength, effect in ratios[gap].items()}
        panels[gap, time] = base, conditioned
    return panels


def fit_base(panels):
    return {t: min((float(np.mean([-np.log(panels[g, t][k]) for g in DISTANCES])), k)
                   for k in panels[DISTANCES[0], t])[1] for t in TIMES}


def fit_context(panels):
    settings = {}
    for t in TIMES:
        baseline = np.stack([panels[g, t][0] for g in DISTANCES])
        score = {}
        for strength in STRENGTHS:
            context = np.stack([panels[g, t][1][strength] for g in DISTANCES])
            for weight in CONTEXT_WEIGHTS:
                prediction = (1 - weight) * baseline + weight * context
                score[weight, strength] = float(-np.log(prediction).mean())
        settings[t] = min(score, key=score.get)
    return settings


def compare(panel_sets, settings):
    plain, conditional, by_time = [], [], {time: [] for time in TIMES}
    for panels in panel_sets:
        for (_, time), (baseline, components) in panels.items():
            weight, strength = settings[time]
            original = -np.log(baseline)
            adjusted = -np.log((1 - weight) * baseline + weight * components[strength])
            plain.append(original)
            conditional.append(adjusted)
            by_time[time].append(adjusted)
    difference = (np.stack(plain) - np.stack(conditional)).mean(axis=0)
    return {"plain_pair_nll": float(np.mean(plain)), "neighbor_pair_nll": float(np.mean(conditional)),
            "gain": float(difference.mean()), "paired_ci95": bootstrap(difference),
            "neighbor_pair_nll_by_time": {time: float(np.mean(v)) for time, v in by_time.items()}}


def run():
    splits = {name: read_split(name) for name in ("train", "val", "test")}
    train, raw_validation, raw_test = [splits[name][0] for name in ("train", "val", "test")]
    signatures = {key for row in train for key in one_site_signatures(row)}
    validation, _ = filtered_records(raw_validation, signatures)
    signatures.update(key for row in raw_validation for key in one_site_signatures(row))
    test, _ = filtered_records(raw_test, signatures)
    del signatures
    earlier = json.loads(PRIOR_REPORT.read_text())
    if (len(validation), len(test)) != (earlier["validation_peptides"], earlier["holdout_peptides"]):
        raise RuntimeError("The matched reference records changed")
    sources = [PRIOR_REPORT, HERE / "check_reference_score_ceiling.py", HERE / "matched_reference_context.py",
               HERE / "check_reference_background.py", HERE / "evaluate_reference_pairs.py",
               *(p for _, paths, _ in splits.values() for p in paths)]
    hashes = {str(p.relative_to(HERE.parent)): digest(p) for p in sources}
    if any(hashes[k] != v for k, v in earlier["inputs_sha256"].items() if k in hashes):
        raise RuntimeError("The original benchmark data changed")
    if hashes["tests/matched_reference_context.py"] != earlier["runner_sha256"]:
        raise RuntimeError("The matched benchmark runner changed")

    counts, joints = training_counts(train)
    global_frequency = counts.sum(axis=0) + 0.5
    global_frequency /= global_frequency.sum()
    strengths = earlier["statistical_settings"]
    frequency = residue_frequencies(counts, global_frequency, strengths["length_smoothing"])
    priors = joint_frequencies(joints, frequency, strengths["pair_smoothing"])
    positions = fit_position_counts(train, frequency)
    ratios = context_ratios(training_context_counts(train, len(frequency)), priors)

    def collect(records, seed, settings=None):
        return score_panels(records, seed, priors, frequency, positions, ratios, settings)

    base = fit_base(collect(validation, VALIDATION_SEED))
    validation_panels = collect(validation, VALIDATION_SEED, base)
    context = fit_context(validation_panels)
    validation_fit = compare([validation_panels], context)
    validation_repeats = compare([collect(validation, seed, base) for seed in VALIDATION_REPEATS], context)
    print(f"Known-neighbor validation fit {validation_fit}", flush=True)
    print(f"Known-neighbor extra validation corruptions {validation_repeats}", flush=True)
    scores = {}
    if validation_repeats["gain"] >= MINIMUM_GAIN and validation_repeats["paired_ci95"][0] > 0:
        for name, seeds in (("matched", HOLDOUT_SEEDS), ("confirmation", CONFIRMATION_SEEDS)):
            scores[name] = compare([collect(test, seed, base) for seed in seeds], context)
            print(f"Known-neighbor {name} results {scores[name]}", flush=True)
    if hashes != {str(p.relative_to(HERE.parent)): digest(p) for p in sources}:
        raise RuntimeError("A reference scoring input changed")
    output = HERE / "reference_neighbor_counts_report.json"
    staged = output.with_suffix(".json.tmp")
    staged.write_text(json.dumps({
        "scope": "Aggregate evaluation of observed reference pairs conditional on the known neighbor",
        "validation_peptides": len(validation), "holdout_peptides": len(test), "validation_seed": VALIDATION_SEED,
        "validation_repeat_seeds": VALIDATION_REPEATS, "matched_seeds": HOLDOUT_SEEDS,
        "confirmation_seeds": CONFIRMATION_SEEDS, "minimum_validation_gain": MINIMUM_GAIN,
        "inputs_sha256": hashes, "runner_sha256": digest(HERE / "check_reference_neighbor_counts.py"),
        "candidate_context_weights": CONTEXT_WEIGHTS, "candidate_smoothing_strengths": STRENGTHS,
        "base_settings": base, "context_settings": context, "validation_fit": validation_fit,
        "validation_repeats": validation_repeats, "scores": scores,
    }, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    staged.replace(output)


if __name__ == "__main__":
    run()
