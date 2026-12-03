"""Compare validation-fitted reference scoring and matched observed context in PepDFM."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
import json
from statistics import mean

import numpy as np
import torch

from check_reference_background import (
    LENGTH_SMOOTHING, PAIR_SMOOTHING, joint_frequencies, length_group,
    residue_frequencies, training_counts,
)
from check_reference_calibration import TEMPERATURES, WEIGHTS, score_mix
from evaluate_reference_pairs import (
    CHECKPOINT, CNNModel, DISTANCES, HERE, MODEL_SOURCE, TIMES, VOCAB,
    bootstrap, digest, observed_logp, read_split,
)

FIRST_LENGTH = 9
VALIDATION_SEED = 8860
HOLDOUT_SEEDS = (8861, 8862)
CONTEXTS = ("distant", "nearby")


@dataclass(frozen=True)
class MatchedPanel:
    observed: np.ndarray
    logits: dict[str, np.ndarray]


@dataclass(frozen=True)
class ReferencePrior:
    pair_nll: np.ndarray
    marginals: np.ndarray


def one_site_signatures(row):
    residues = bytes(row[1:-1])
    for i in range(len(residues)):
        yield i, residues[:i] + residues[i + 1:]


def filtered_records(records, earlier):
    unique = list(dict.fromkeys(records))
    long_enough = [row for row in unique if len(row) - 2 >= FIRST_LENGTH]
    kept = [row for row in long_enough if not any(key in earlier for key in one_site_signatures(row))]
    counts = {"within_split_duplicates": len(records) - len(unique),
              "too_short_for_matched_context": len(unique) - len(long_enough),
              "within_one_substitution_of_earlier_record": len(long_enough) - len(kept),
              "eligible": len(kept)}
    return sorted(kept, key=len), counts


@lru_cache(maxsize=None)
def context_layouts(width, gap):
    body = np.arange(1, width - 1)
    layouts = []
    for i in body:
        for j in body[body > i]:
            matches_gap = j - i == 1 if gap == "adjacent" else j - i >= 4
            if not matches_gap:
                continue
            distance = np.minimum(np.abs(body - i), np.abs(body - j))
            nearby, distant = body[distance == 1], body[distance >= 4]
            if len(nearby) and len(distant):
                layouts.append((i, j, nearby, distant))
    if not layouts:
        raise ValueError("No matched contexts are available at this length")
    return layouts


def choose_layouts(width, gap, size, random):
    possible = context_layouts(width, gap)
    rows = []
    for n in random.integers(len(possible), size=size):
        left, right, nearby, distant = possible[n]
        rows.append((left, right, random.choice(nearby), random.choice(distant)))
    return np.asarray(rows, dtype=np.int64)


def matched_inputs(clean, slots, time, random):
    """Corrupt the same four sites, then restore one different known context site per arm."""
    base = clean.copy()
    interior = base[:, 1:-1]
    source = random.integers(VOCAB, size=interior.shape)
    interior[:] = np.where(random.random(interior.shape) < time**2, interior, source)
    rows = np.arange(len(clean))
    correct = clean[rows[:, None], slots]
    different = random.integers(VOCAB - 1, size=slots.shape)
    different += different >= correct
    base[rows[:, None], slots] = different
    nearby, distant = base.copy(), base.copy()
    nearby[rows, slots[:, 2]] = correct[:, 2]
    distant[rows, slots[:, 3]] = correct[:, 3]
    return distant, nearby, correct[:, :2]


@torch.inference_mode()
def score_panels(model, records, device, batch_size, seed, label):
    groups = [np.asarray(list(rows), dtype=np.int64) for _, rows in groupby(records, key=len)]
    random = np.random.default_rng(seed)
    panels = {}
    for gap in DISTANCES:
        slots_by_group = [choose_layouts(x.shape[1], gap, len(x), random) for x in groups]
        for time in TIMES:
            observed, logits = [], {ctx: [] for ctx in CONTEXTS}
            for x, slots in zip(groups, slots_by_group, strict=True):
                distant, nearby, answers = matched_inputs(x, slots, time, random)
                observed.append(answers)
                for start in range(0, len(x), batch_size):
                    stop = min(start + batch_size, len(x))
                    both = np.concatenate((distant[start:stop], nearby[start:stop]))
                    tokens = torch.from_numpy(both).to(device)
                    t = torch.full((len(tokens),), time, dtype=torch.float32, device=device)
                    scores = model(tokens, t).float().cpu().numpy()
                    windows = slots[start:stop, :2]
                    indices = np.arange(stop - start)[:, None]
                    for context, p in zip(CONTEXTS, np.split(scores, 2), strict=True):
                        logits[context].append(p[indices, windows])
            panel = MatchedPanel(np.concatenate(observed),
                                 {k: np.concatenate(v) for k, v in logits.items()})
            if len(panel.observed) != len(records) or any(not np.isfinite(v).all() for v in panel.logits.values()):
                raise RuntimeError("A panel is incomplete or has invalid scores")
            panels[gap, time] = panel
            print(f"{label}, {gap} targets, t={time:.2f}: {len(records)} matched pairs", flush=True)
    return panels


def prior_scores(panels, bins, frequency, joint):
    marginals = {gap: np.stack((m.sum(axis=2), m.sum(axis=1)), axis=1) for gap, m in joint.items()}
    output = {}
    for key, p in panels.items():
        a, b = p.observed.T
        m = joint[key[0]]
        output[key] = {
            "global": ReferencePrior(-np.log(frequency[p.observed]).sum(axis=1),
                                     np.broadcast_to(frequency, (len(a), 2, VOCAB))),
            "aware": ReferencePrior(-np.log(m[bins, a, b]), marginals[key[0]][bins]),
        }
    return output


def fit_statistics(counts, joint_counts, frequency, panels, bins):
    def validation_loss(residue, strength):
        probability = joint_frequencies(joint_counts, residue, strength)
        scores = []
        for (gap, _), panel in panels.items():
            left, right = panel.observed.T
            scores.append(float(-np.log(probability[gap][bins, left, right]).mean()))
        return mean(scores)

    possibilities = [(validation_loss(residue_frequencies(counts, frequency, length), pair), length, pair)
                     for length in LENGTH_SMOOTHING for pair in PAIR_SMOOTHING]
    loss, length, pair = min(possibilities)
    residue = residue_frequencies(counts, frequency, length)
    return joint_frequencies(joint_counts, residue, pair), {
        "length_smoothing": length, "pair_smoothing": pair, "validation_pair_nll": loss,
    }


def fit_calibration(panels, priors):
    """Share one set of calibration settings between nearby and distant context."""
    output = {}
    for time in TIMES:
        keys = [(gap, time) for gap in DISTANCES]
        scores = {}
        for temp in TEMPERATURES:
            scores[temp] = np.stack([
                -observed_logp(panels[k].logits[ctx], panels[k].observed, temp).sum(axis=1)
                for k in keys for ctx in CONTEXTS
            ])
        output[str(time)] = {}
        for method in ("global", "aware"):
            background = np.stack([priors[k][method].pair_nll for k in keys for _ in CONTEXTS])
            loss, weight, temp = min((float(score_mix(background, v, w).mean()), w, t)
                                     for t, v in scores.items() for w in WEIGHTS)
            output[str(time)][method] = {"temperature": temp, "checkpoint_weight": weight,
                                         "validation_pair_nll": loss}
    return output


def record_metrics(pair_nll, marginals, observed):
    top = np.argsort(marginals, axis=-1)[..., -5:]
    return np.column_stack((pair_nll, (top[..., -1] == observed).mean(axis=1),
                            (top == observed[..., None]).any(axis=-1).mean(axis=1)))


def score_all(panels, priors, calibration):
    output = {}
    for key, panel in panels.items():
        records = {}
        for name, prior in priors[key].items():
            records[f"{name}_prior"] = record_metrics(prior.pair_nll, prior.marginals, panel.observed)
        for ctx, logits in panel.logits.items():
            for method, settings in calibration[str(key[1])].items():
                reference = priors[key][method]
                temp, weight = settings["temperature"], settings["checkpoint_weight"]
                values = logits.astype(np.float64) / temp
                values -= values.max(axis=-1, keepdims=True)
                probs = np.exp(values)
                probs /= probs.sum(axis=-1, keepdims=True)
                marginals = (1 - weight) * reference.marginals + weight * probs
                pair_nll = -observed_logp(logits, panel.observed, temp).sum(axis=1)
                mixture = score_mix(reference.pair_nll, pair_nll, weight)
                records[f"{method}_{ctx}"] = record_metrics(mixture, marginals, panel.observed)
            raw = np.exp(logits - logits.max(axis=-1, keepdims=True))
            raw /= raw.sum(axis=-1, keepdims=True)
            records[f"frozen_{ctx}"] = record_metrics(
                -observed_logp(logits, panel.observed, 1.0).sum(axis=1), raw, panel.observed,
            )
        output[key] = records
    return output


def means(rows):
    values = np.stack([np.stack([p[name] for p in rows]) for name in rows[0]])
    return {name: dict(zip(("pair_nll", "residue_top1", "residue_top5"), x.mean(axis=(0, 1)).tolist()))
            for name, x in zip(rows[0], values, strict=True)}


def gain(rows, before, after):
    d = np.stack([p[before][:, 0] - p[after][:, 0] for p in rows]).mean(axis=0)
    return {"nll_reduction": float(d.mean()), "ci95": bootstrap(d)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("Metal is unavailable. Try --device cpu.")
    torch.set_num_threads(4)
    splits = {s: read_split(s) for s in ("train", "val", "test")}
    train = splits["train"][0]
    val_raw, test_raw = splits["val"][0], splits["test"][0]
    train_signatures = {k for row in train for k in one_site_signatures(row)}
    val, val_counts = filtered_records(val_raw, train_signatures)
    train_signatures.update(k for row in val_raw for k in one_site_signatures(row))
    test, test_counts = filtered_records(test_raw, train_signatures)
    del train_signatures
    if args.smoke:
        val, test = val[:20], test[:20]
    if not val or not test:
        raise RuntimeError("The matched evaluation requires distinct eligible records in both splits")
    val_bins = length_group(np.array([len(x) - 2 for x in val]))
    test_bins = length_group(np.array([len(x) - 2 for x in test]))
    inputs = [CHECKPOINT, MODEL_SOURCE, *[p for _, names, _ in splits.values() for p in names],
              *(HERE / name for name in ("evaluate_reference_pairs.py", "check_reference_calibration.py",
                                         "check_reference_background.py"))]
    hashes = {str(p.relative_to(HERE.parent)): digest(p) for p in inputs}

    counts, c_pairs = training_counts(train)
    frequency = counts.sum(0) + 0.5
    frequency /= frequency.sum()
    model = CNNModel(alphabet_size=VOCAB, embed_dim=512, hidden_dim=256)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    device = torch.device(args.device)
    model.eval().requires_grad_(False).to(device)
    validation = score_panels(model, val, device, 96, VALIDATION_SEED, "matched validation")
    joint, statistical_settings = fit_statistics(counts, c_pairs, frequency, validation, val_bins)
    val_priors = prior_scores(validation, val_bins, frequency, joint)
    calibration = fit_calibration(validation, val_priors)
    val_metrics = means(list(score_all(validation, val_priors, calibration).values()))
    candidates = ("aware_distant", "global_nearby", "aware_nearby")
    chosen = min(candidates, key=lambda k: val_metrics[k]["pair_nll"])
    print(f"Validation choice: {chosen}", flush=True)

    rows, repeats, by_gap = [], {}, {gap: [] for gap in DISTANCES}
    for seed in HOLDOUT_SEEDS:
        panels = score_panels(model, test, device, 96, seed, f"matched holdout {seed}")
        scores = score_all(panels, prior_scores(panels, test_bins, frequency, joint), calibration)
        repeats[str(seed)] = means(list(scores.values()))
        rows.extend(scores.values())
        for (gap, _), summary in scores.items():
            by_gap[gap].append(summary)
    comparisons = {
        "option1_vs_control": gain(rows, "global_distant", "aware_distant"),
        "option2_vs_control": gain(rows, "global_distant", "global_nearby"),
        "option1_vs_option2": gain(rows, "global_nearby", "aware_distant"),
        "combined_vs_option1": gain(rows, "aware_distant", "aware_nearby"),
        "combined_vs_control": gain(rows, "global_distant", "aware_nearby"),
        "frozen_nearby_vs_distant": gain(rows, "frozen_distant", "frozen_nearby"),
    }
    if hashes != {str(p.relative_to(HERE.parent)): digest(p) for p in inputs}:
        raise RuntimeError("The checkpoint, original source, or data changed during evaluation")
    report = {"scope": "Fixed-reference evaluation with frozen PepDFM",
              "inputs_sha256": hashes, "runner_sha256": digest(HERE / "matched_reference_context.py"),
              "validation_seed": VALIDATION_SEED, "holdout_seeds": HOLDOUT_SEEDS, "smoke": args.smoke,
              "minimum_length": FIRST_LENGTH, "validation_filter": val_counts, "holdout_filter": test_counts,
              "validation_peptides": len(val), "holdout_peptides": len(test), "times": TIMES, "target_gaps": DISTANCES,
              "validation_calibration": calibration, "statistical_settings": statistical_settings,
              "validation_metrics": val_metrics, "validation_choice": chosen, "holdout_metrics": means(rows),
              "comparison": comparisons, "holdout_repeats": repeats,
              "context_effect_by_gap": {gap: gain(v, "aware_distant", "aware_nearby") for gap, v in by_gap.items()}}
    name = "matched_reference_smoke.json" if args.smoke else "matched_reference_report.json"
    path = HERE / name
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"Saved {name}. {comparisons}", flush=True)


if __name__ == "__main__":
    main()
