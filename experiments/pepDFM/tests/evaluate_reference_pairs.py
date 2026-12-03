"""Measure frozen PepDFM's pair scores on the supplied, observed peptide records."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from itertools import groupby
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pyarrow as pa
from pyarrow import ipc
import torch

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / "MOG-DFM"
DATA = BUNDLE / "dataset/tokenized_peptide"
CHECKPOINT = BUNDLE / "ckpt/peptide/cnn_epoch200_lr0.0001_embed512_hidden256_loss3.1051.ckpt"
MODEL_SOURCE = BUNDLE / "models/peptide_models.py"
sys.path.insert(0, str(BUNDLE))
from models.peptide_models import CNNModel

VOCAB = 24
TIMES = (0.35, 0.60, 0.85)
DISTANCES = ("adjacent", "separated")
TEMPERATURES = (0.70, 0.85, 1.00, 1.15, 1.35, 1.60, 2.00)
VAL_SEED, TEST_SEEDS = 8801, (8811, 8812)


@dataclass(frozen=True)
class Panel:
    observed: np.ndarray
    independent: np.ndarray
    partner_shown: np.ndarray


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_split(name):
    """Flatten the supplied, dynamically batched Arrow records and drop padding."""
    peptides, paths = [], sorted((DATA / name).glob("*.arrow"))
    counts = Counter({"records": 0, "unsupported": 0})
    if not paths:
        raise FileNotFoundError(DATA / name)
    for path in paths:
        with pa.memory_map(str(path), "r") as stream:
            for batch in ipc.open_stream(stream):
                for batch_ids, batch_mask in zip(batch["input_ids"].to_pylist(),
                                                 batch["attention_mask"].to_pylist(), strict=True):
                    for ids, mask in zip(batch_ids, batch_mask, strict=True):
                        counts["records"] += 1
                        tokens = tuple(t for t, keep in zip(ids, mask, strict=True) if keep)
                        if (len(tokens) >= 8 and tokens[0] == 0 and tokens[-1] == 2
                                and all(4 <= t < VOCAB for t in tokens[1:-1])):
                            peptides.append(tokens)
                        else:
                            counts["unsupported"] += 1
    return peptides, paths, dict(counts)


def eligible_records(records, previous, limit):
    unique = list(dict.fromkeys(records))
    eligible = [tokens for tokens in unique if tokens not in previous]
    counts = {"within_split_duplicates": len(records) - len(unique),
              "excluded_prior_split_duplicates": len(unique) - len(eligible), "eligible": len(eligible)}
    return sorted(eligible[:limit], key=len), counts


@torch.inference_mode()
def score_panels(model, references, device, batch_size, seed, label):
    """Score the original pairs and restore only their actual observed partners."""
    groups = [np.asarray(list(rows), dtype=np.int64) for _, rows in groupby(references, key=len)]
    output = {}
    random = np.random.default_rng(seed)
    for distance in DISTANCES:
        for time in TIMES:
            observed, independent, partner_shown = [], [], []
            for clean in groups:
                n, width = clean.shape
                pairs = np.array([(i, j) for i in range(1, width - 1) for j in range(i + 1, width - 1)
                                  if (j - i == 1 if distance == "adjacent" else j - i >= 4)])
                positions = pairs[random.integers(len(pairs), size=n)]
                r = np.arange(n)
                left, right = positions.T
                labels = clean[r[:, None], positions]

                noisy = clean.copy()
                interior = noisy[:, 1:-1]
                uniform = random.integers(VOCAB, size=interior.shape)
                interior[:] = np.where(random.random(interior.shape) < time**2, interior, uniform)
                noisy[r[:, None], positions] = random.integers(VOCAB, size=positions.shape)
                left_shown, right_shown = noisy.copy(), noisy.copy()
                left_shown[r, left], right_shown[r, right] = labels.T

                observed.append(labels)
                for start in range(0, n, batch_size):
                    stop = min(start + batch_size, n)
                    count = stop - start
                    paths = np.concatenate([v[start:stop] for v in (noisy, left_shown, right_shown)])
                    x = torch.from_numpy(paths).to(device)
                    t = torch.full((len(x),), time, dtype=torch.float32, device=device)
                    logits = model(x, t).float().cpu().numpy()
                    both, given_left, given_right = np.split(logits, 3, axis=0)
                    i = np.arange(count)
                    a, b = positions[start:stop].T
                    independent.append(np.stack((both[i, a], both[i, b]), axis=1))
                    partner_shown.append(np.stack((given_right[i, a], given_left[i, b]), axis=1))
            panel = Panel(*(np.concatenate(x) for x in (observed, independent, partner_shown)))
            if len(panel.observed) != len(references) or not np.isfinite(panel.independent).all() or not np.isfinite(panel.partner_shown).all():
                raise RuntimeError("The panel is incomplete or has nonfinite logits")
            output[distance, time] = panel
            print(f"{label}, {distance}, t={time:.2f}: scored {len(panel.observed)} existing pairs", flush=True)
    return output


def observed_logp(logits, observed, temperature):
    z = logits.astype(np.float64) / temperature
    z -= z.max(axis=-1, keepdims=True)
    z -= np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return np.take_along_axis(z, observed[..., None], axis=-1).squeeze(-1)


def pair_loss(panel, kind, temperature):
    fixed = observed_logp(panel.independent, panel.observed, temperature)
    if kind == "independent":
        return -fixed.sum(axis=1)
    shown = observed_logp(panel.partner_shown, panel.observed, temperature)
    return np.log(2.0) - np.logaddexp(fixed[:, 0] + shown[:, 1], fixed[:, 1] + shown[:, 0])


def choose_temperature(panels, kind):
    losses = {t: float(np.mean([pair_loss(panel, kind, t).mean() for panel in panels.values()]))
              for t in TEMPERATURES}
    return min(losses, key=losses.__getitem__), losses


def bootstrap(values):
    random = np.random.default_rng(8831)
    draws = [values[random.integers(len(values), size=(25, len(values)))].mean(axis=1) for _ in range(80)]
    return np.quantile(np.concatenate(draws), (0.025, 0.975)).tolist()


def summarize(panels, frequency, temperatures):
    pair_losses = {
        "uniform_residue": np.stack([np.full(len(p.observed), 2 * np.log(20)) for p in panels]),
        "training_frequency": np.stack([-np.log(frequency[p.observed]).sum(axis=1) for p in panels]),
        "frozen_independent": np.stack([pair_loss(p, "independent", 1.0) for p in panels]),
        "frozen_conditional": np.stack([pair_loss(p, "conditional", 1.0) for p in panels]),
        "calibrated_independent": np.stack([pair_loss(p, "independent", temperatures["independent"]) for p in panels]),
        "calibrated_conditional": np.stack([pair_loss(p, "conditional", temperatures["conditional"]) for p in panels]),
    }
    ind_hit = np.stack([p.independent.argmax(-1) == p.observed for p in panels])
    conditional_hit = np.stack([p.partner_shown.argmax(-1) == p.observed for p in panels])
    top5 = np.stack([(np.argsort(p.independent, axis=-1)[..., -5:] == p.observed[..., None]).any(-1)
                     for p in panels])
    improvement = (pair_losses["frozen_independent"] - pair_losses["frozen_conditional"]).mean(axis=0)
    return {"pairs_scored": int(sum(len(p.observed) for p in panels)),
            "mean_pair_nll": {k: float(v.mean()) for k, v in pair_losses.items()},
            "conditional_nll_reduction": float(improvement.mean()),
            "conditional_nll_reduction_ci95": bootstrap(improvement),
            "uniform_expected_residue_top1": 1 / 20,
            "training_frequency_residue_top1": float(np.mean([np.mean(p.observed == frequency.argmax()) for p in panels])),
            "independent_residue_top1": float(ind_hit.mean()),
            "independent_residue_top5": float(top5.mean()),
            "independent_pair_top1": float(ind_hit.all(axis=-1).mean()),
            "residue_top1_with_true_partner_given": float(conditional_hit.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--smoke", action="store_true", help="Use 24 records per evaluation split")
    args = parser.parse_args()
    if args.batch_size < 1 or args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("Provide a positive batch size and an available device")
    start = perf_counter()
    torch.set_num_threads(4)
    data = {}
    files, split_counts = [CHECKPOINT, MODEL_SOURCE], {}
    for split in ("train", "val", "test"):
        data[split], paths, split_counts[split] = read_split(split)
        files.extend(paths)
    inputs = {str(p.relative_to(HERE.parent)): digest(p) for p in files}
    limit = 24 if args.smoke else None
    val, val_counts = eligible_records(data["val"], set(data["train"]), limit)
    test, test_counts = eligible_records(data["test"], set(data["train"]) | set(data["val"]), limit)
    split_counts["val"].update(val_counts)
    split_counts["test"].update(test_counts)
    if not val or not test:
        raise RuntimeError("Both evaluation splits need distinct, supported sequences")
    frequency = np.full(VOCAB, 0.5)
    frequency += np.bincount([x for s in data["train"] for x in s[1:-1]], minlength=VOCAB)
    frequency /= frequency.sum()

    device = torch.device(args.device)
    model = CNNModel(alphabet_size=VOCAB, embed_dim=512, hidden_dim=256)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    model.eval().requires_grad_(False).to(device)
    validation = score_panels(model, val, device, args.batch_size, VAL_SEED, "validation")
    selected = {k: choose_temperature(validation, k) for k in ("independent", "conditional")}
    temps = {k: v[0] for k, v in selected.items()}
    print(f"Validation-fitted scoring temperatures {temps}", flush=True)

    repeat_scores, all_panels = {}, {}
    for seed in TEST_SEEDS:
        panels = score_panels(model, test, device, args.batch_size, seed, f"holdout {seed}")
        all_panels[seed] = panels
        repeat_scores[str(seed)] = summarize(list(panels.values()), frequency, temps)
    by_panel = {f"{g}_t{t:.2f}": summarize([all_panels[s][g, t] for s in TEST_SEEDS], frequency, temps)
                for g in DISTANCES for t in TIMES}
    overall = summarize([p for panels in all_panels.values() for p in panels.values()], frequency, temps)
    lengths = Counter(len(x) - 2 for x in test)
    if inputs != {str(p.relative_to(HERE.parent)): digest(p) for p in files}:
        raise RuntimeError("A checkpoint, dataset file, or model source changed during evaluation")
    report = {"scope": "Reference-only scoring on supplied peptide records",
              "configuration": {"device": args.device, "batch_size": args.batch_size, "noise_times": TIMES,
                                "validation_seed": VAL_SEED, "test_seeds": TEST_SEEDS, "smoke": args.smoke,
                                "temperature_grid": TEMPERATURES, "torch": torch.__version__, "numpy": np.__version__,
                                "pyarrow": pa.__version__, "runner_sha256": digest(Path(__file__))},
              "inputs_sha256": inputs, "split_counts": split_counts, "holdout_lengths": dict(sorted(lengths.items())),
              "validation_temperatures": temps, "validation_temperature_losses": {k: v[1] for k, v in selected.items()},
              "holdout_peptides": len(test), "overall": overall, "panels": by_panel, "repeats": repeat_scores,
              "seconds": round(perf_counter() - start, 2)}
    path = HERE / ("smoke_report.json" if args.smoke else "reference_pair_report.json")
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"Saved {path.name}. {len(test)} holdout records. Pair scores {overall['mean_pair_nll']}", flush=True)


if __name__ == "__main__":
    main()
