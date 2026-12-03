"""Run the frozen PepDFM checkpoint on the bundled reference split and noise path."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from time import perf_counter

import numpy as np
import pyarrow as pa
from pyarrow import ipc
import torch

from evaluate_reference_pairs import (
    BUNDLE, CHECKPOINT, CNNModel, HERE, MODEL_SOURCE, VOCAB, digest, eligible_records, read_split,
)
from matched_reference_context import one_site_signatures

from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler

PANELS = {"training_time_distribution": None, "0.35": 0.35, "0.60": 0.60, "0.85": 0.85}
SEEDS = (9187, 9203)
TRAINING_TIME_MAX = 0.999


def padded_batches(test_files, expected, earlier_signatures, batch_size):
    """Preserve each reference's original input width, including its stored padding."""
    groups = defaultdict(list)
    seen = set()
    for file in test_files:
        with pa.memory_map(str(file), "r") as stream:
            for block in ipc.open_stream(stream):
                for ids, mask in zip(block["input_ids"].to_pylist(), block["attention_mask"].to_pylist(), strict=True):
                    for row, keep in zip(ids, mask, strict=True):
                        clean = tuple(token for token, include in zip(row, keep, strict=True) if include)
                        if clean not in expected or clean in seen:
                            continue
                        if any(token != 1 for token, include in zip(row, keep, strict=True) if not include):
                            raise ValueError("A stored padding slot has an unexpected label")
                        seen.add(clean)
                        distant = not any(key in earlier_signatures for key in one_site_signatures(clean))
                        groups[len(row)].append((row, distant))
    if seen != expected:
        raise RuntimeError("The padded holdout rows differ from the bundled reference split")

    batches = []
    for _, group in sorted(groups.items()):
        for start in range(0, len(group), batch_size):
            rows, distant = zip(*group[start:start + batch_size], strict=True)
            batches.append((torch.tensor(rows, dtype=torch.long), np.array(distant)))
    return batches


def score(logits, labels, selected):
    """Return per-record numerators and counts for observed reference labels."""
    logp = torch.log_softmax(logits, dim=-1)
    nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    hits = logits.argmax(dim=-1) == labels
    top5 = (logits.topk(5, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1)
    return torch.stack((selected.sum(dim=1), (selected & hits).sum(dim=1), (selected & top5).sum(dim=1),
                        nll.masked_fill(~selected, 0).sum(dim=1)), dim=-1).cpu().numpy()


def measure(logits, labels, noisy, times, log_frequency, native_loss):
    is_residue = labels >= 4
    changed = is_residue & (noisy != labels)
    residue_labels = (labels - 4).clamp_min(0)
    amino_logits = logits[..., 4:]
    observed_label = noisy[..., None] == torch.arange(4, VOCAB, device=noisy.device)
    signal = times[:, None, None].square()
    channel_logp = torch.log((1 - signal) / VOCAB + signal * observed_label)
    context_free = log_frequency + channel_logp
    known_changed_model = amino_logits.masked_fill(observed_label, -torch.inf)
    known_changed_frequency = log_frequency.expand_as(amino_logits).masked_fill(observed_label, -torch.inf)

    return {
        "raw": score(logits, labels, is_residue),
        "raw_changed": score(logits, labels, changed),
        "residue_only": score(amino_logits, residue_labels, is_residue),
        "frequency_and_copy": score(context_free, residue_labels, is_residue),
        "known_changed_model": score(known_changed_model, residue_labels, changed),
        "known_changed_frequency": score(known_changed_frequency, residue_labels, changed),
        "copy_correct": (is_residue & (noisy == labels)).sum(dim=1).cpu().numpy(),
        "predicted_special": (is_residue & (logits.argmax(dim=-1) < 4)).sum(dim=1).cpu().numpy(),
        "native_residue_loss": native_loss.masked_fill(~is_residue, 0).sum(dim=1).cpu().numpy(),
    }


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def collect(model, batches, path, loss_fn, log_frequency, fixed_time, seed, device):
    torch.manual_seed(seed)
    values = defaultdict(list)
    forward_seconds = 0.0
    for clean, _ in batches:
        labels = clean.to(device)
        source = torch.randint_like(labels, high=VOCAB)
        if fixed_time is None:
            times = torch.rand(len(labels), device=device) * TRAINING_TIME_MAX
        else:
            times = torch.full((len(labels),), fixed_time, dtype=torch.float32, device=device)
        sample = path.sample(x_0=source, x_1=labels, t=times)
        synchronize(device)
        start = perf_counter()
        logits = model(x=sample.x_t, t=sample.t).float()
        synchronize(device)
        forward_seconds += perf_counter() - start
        if logits.shape != (*labels.shape, VOCAB) or not torch.isfinite(logits).all():
            raise RuntimeError("Unexpected denoiser output on the holdout")
        native_loss = loss_fn(logits=logits, x_1=labels, x_t=sample.x_t, t=sample.t)
        for name, summary in measure(logits, labels, sample.x_t, times, log_frequency, native_loss).items():
            values[name].append(summary)
    return {name: np.concatenate(rows).astype(np.float64) for name, rows in values.items()}, forward_seconds


def paired_gain(model, baseline, column):
    counts = model[:, 0]
    if not np.array_equal(counts, baseline[:, 0]):
        raise ValueError("Model and baseline were scored on different positions")
    diff = baseline[:, column] - model[:, column] if column == 3 else model[:, column] - baseline[:, column]
    rng = np.random.default_rng(11843)
    replicates = []
    for _ in range(40):
        rows = rng.integers(len(counts), size=(50, len(counts)))
        replicates.extend(diff[rows].sum(axis=1) / counts[rows].sum(axis=1))
    return {"gain": float(diff.sum() / counts.sum()), "paired_peptide_ci95": np.quantile(replicates, (0.025, 0.975)).tolist()}


def summarize(raw, included):
    values = {name: x[included] for name, x in raw.items()}
    output = {}
    for name, rows in values.items():
        if rows.ndim == 2:
            n, top1, top5, nll = rows.sum(axis=0)
            output[name] = {"scored_residues": int(n), "top1": float(top1 / n), "top5": float(top5 / n),
                            "nll_per_residue": float(nll / n)}

    total = output["raw"]["scored_residues"]
    output.update({
        "peptides": int(included.sum()),
        "changed_fraction": output["raw_changed"]["scored_residues"] / total,
        "copy_top1": float(values["copy_correct"].sum() / total),
        "special_token_top1_fraction": float(values["predicted_special"].sum() / total),
        "native_generalized_kl_per_residue": float(values["native_residue_loss"].sum() / total),
        "residue_model_nll_gain_vs_frequency_and_copy": paired_gain(values["residue_only"], values["frequency_and_copy"], 3),
        "known_changed_nll_gain_vs_frequency": paired_gain(values["known_changed_model"], values["known_changed_frequency"], 3),
        "known_changed_top1_gain_vs_frequency": paired_gain(values["known_changed_model"], values["known_changed_frequency"], 1),
    })
    return output


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=96)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.batch_size < 1 or (device.type == "mps" and not torch.backends.mps.is_available()):
        parser.error("Provide a positive batch size and an available device")
    torch.set_num_threads(4)

    splits = {name: read_split(name) for name in ("train", "val", "test")}
    train, validation, test = [splits[name][0] for name in ("train", "val", "test")]
    earlier = set(train) | set(validation)
    eligible, filters = eligible_records(test, earlier, None)
    signatures = {key for row in earlier for key in one_site_signatures(row)}
    batches = padded_batches(splits["test"][1], set(eligible), signatures, args.batch_size)
    covered = np.concatenate([distant for _, distant in batches])
    del signatures
    if len(covered) != len(eligible) or not covered.any():
        raise RuntimeError("Unexpected test split coverage")

    old_report = HERE / "reference_pair_report.json"
    sources = [CHECKPOINT, MODEL_SOURCE, BUNDLE / "PepDFM_train.py", BUNDLE / "PepDFM_test.py", old_report,
               BUNDLE / "flow_matching/path/mixture.py", BUNDLE / "flow_matching/path/scheduler/scheduler.py",
               BUNDLE / "flow_matching/loss/generalized_loss.py", HERE / "evaluate_reference_pairs.py",
               HERE / "matched_reference_context.py", *[p for _, paths, _ in splits.values() for p in paths]]
    hashes = {str(p.relative_to(HERE.parent)): digest(p) for p in sources}
    if any(hashes.get(k) != v for k, v in json.loads(old_report.read_text())["inputs_sha256"].items()):
        raise RuntimeError("The checkpoint or bundled reference inputs differ from the previous evaluation")

    counts = np.bincount(np.array([token - 4 for row in train for token in row[1:-1]]), minlength=VOCAB - 4) + 0.5
    log_frequency = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=device)
    model = CNNModel(alphabet_size=VOCAB, embed_dim=512, hidden_dim=256)
    start = perf_counter()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    model.eval().requires_grad_(False).to(device)
    load_seconds = perf_counter() - start
    with torch.inference_mode():
        warm = batches[0][0][:2].to(device)
        model(x=warm, t=torch.full((len(warm),), 0.6, device=device))
        synchronize(device)

    path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.0))
    loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
    by_panel = {}
    for panel, fixed_time in PANELS.items():
        repetitions = []
        elapsed = 0.0
        for seed in SEEDS:
            result, seconds = collect(model, batches, path, loss_fn, log_frequency, fixed_time, seed, device)
            repetitions.append(result)
            elapsed += seconds
            print(f"{panel}, seed {seed}, {len(covered)} references, {seconds:.2f}s forward time", flush=True)
        paired = {name: sum(r[name] for r in repetitions) for name in repetitions[0]}
        full = summarize(paired, np.ones(len(covered), dtype=bool))
        by_panel[panel] = {
            "all_heldout": full,
            "exclude_same_length_one_substitution_neighbors": summarize(paired, covered),
            "forward_seconds": elapsed,
            "reference_passes_per_second": len(covered) * len(SEEDS) / elapsed,
        }

    if hashes != {str(p.relative_to(HERE.parent)): digest(p) for p in sources}:
        raise RuntimeError("A frozen evaluation input changed")
    report = {
        "scope": "Frozen PepDFM denoising on the original, padded held-out reference records",
        "inputs_sha256": hashes,
        "runner_sha256": digest(HERE / "evaluate_native_denoising.py"),
        "configuration": {"device": args.device, "threads": 4, "batch_size_limit": args.batch_size,
                          "noise_times": PANELS, "training_time_upper_bound": TRAINING_TIME_MAX, "seeds": SEEDS,
                          "torch": torch.__version__, "numpy": np.__version__},
        "split_filter": filters, "holdout_peptides": len(covered), "well_separated_peptides": int(covered.sum()),
        "parameters": sum(p.numel() for p in model.parameters()), "checkpoint_load_seconds": load_seconds,
        "batches_per_pass": len(batches), "panels": by_panel,
    }
    output = HERE / "native_denoising_report.json"
    staged = output.with_suffix(".json.tmp")
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(output)
    print(f"Saved {output.name}", flush=True)


if __name__ == "__main__":
    run()
