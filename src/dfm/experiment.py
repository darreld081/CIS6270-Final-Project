"""Shared Stage 2 experiment execution, aggregation, and bootstrap helpers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .data import build_splits_with_manifest, download, load_table
from .fbd import CellTypeCNN, load_classifier
from .guided_sampler import (
    ControlPolicyFn,
    PolicyFn,
    TimingMode,
    ValueMode,
    apply_overwrite,
    constant_policy,
    sample_clamp,
    sample_motif_dfm,
)
from .module import MaskedDFM
from .motif import MotifSpec, evaluate_motif
from .sampler import sample as sample_unguided

__all__ = [
    "load_experiment_assets",
    "aggregate_run_metrics",
    "paired_bootstrap_diff_ci",
    "run_method_seeds",
    "format_summary_markdown",
    "benchmark_method",
]


def load_experiment_assets(
    checkpoint_path: Path | str,
    raw_dir: Path | str,
    fbd_checkpoint_path: Path | str | None = None,
    device: str | None = None,
) -> tuple[MaskedDFM, CellTypeCNN | None, dict[str, np.ndarray], dict, str]:
    """Load frozen denoiser, optional FBD classifier, and K562 splits + manifest."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = MaskedDFM.load_from_checkpoint(checkpoint_path, map_location=dev)
    model.eval()

    fbd_model = None
    if fbd_checkpoint_path is not None and Path(fbd_checkpoint_path).exists():
        fbd_model, _ = load_classifier(fbd_checkpoint_path, device=dev)

    raw_path = download(raw_dir)
    splits, manifest = build_splits_with_manifest(load_table(raw_path), raw_path=raw_path)
    return model, fbd_model, splits, manifest, dev


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def aggregate_run_metrics(
    per_run: list[dict[str, Any]],
    kmer_sizes: tuple[int, ...] = (3, 4, 6),
) -> dict[str, Any]:
    """Aggregate per-seed evaluation dicts into mean +/- std summary statistics."""
    hit_m, hit_s = _mean_std([r["motif"]["hit_rate"] for r in per_run])
    h1_m, h1_s = _mean_std([r["motif"]["half1_hit_rate"] for r in per_run])
    h2_m, h2_s = _mean_std([r["motif"]["half2_hit_rate"] for r in per_run])
    div_m, div_s = _mean_std([r["mean_pairwise_hamming"] for r in per_run])
    uniq_m, uniq_s = _mean_std([r["unique_fraction"] for r in per_run])
    gc_m, gc_s = _mean_std([r["gc_generated_mean"] for r in per_run])
    ms_m, ms_s = _mean_std([r["ms_per_seq"] for r in per_run])

    full_jsd_m, full_jsd_s = {}, {}
    out_jsd_m, out_jsd_s = {}, {}
    span_jsd_m, span_jsd_s = {}, {}
    for k in kmer_sizes:
        ks = str(k)
        full_jsd_m[ks], full_jsd_s[ks] = _mean_std([r["kmer_jsd"][ks] for r in per_run])
        out_jsd_m[ks], out_jsd_s[ks] = _mean_std([r["outside_kmer_jsd"][ks] for r in per_run])
        span_jsd_m[ks], span_jsd_s[ks] = _mean_std([r["spanning_kmer_jsd"][ks] for r in per_run])

    summary: dict[str, Any] = {
        "num_runs": len(per_run),
        "hit_rate_mean": hit_m,
        "hit_rate_std": hit_s,
        "half1_hit_rate_mean": h1_m,
        "half1_hit_rate_std": h1_s,
        "half2_hit_rate_mean": h2_m,
        "half2_hit_rate_std": h2_s,
        "full_kmer_jsd_mean": full_jsd_m,
        "full_kmer_jsd_std": full_jsd_s,
        "outside_kmer_jsd_mean": out_jsd_m,
        "outside_kmer_jsd_std": out_jsd_s,
        "spanning_kmer_jsd_mean": span_jsd_m,
        "spanning_kmer_jsd_std": span_jsd_s,
        "diversity_mean": div_m,
        "diversity_std": div_s,
        "unique_mean": uniq_m,
        "unique_std": uniq_s,
        "gc_mean": gc_m,
        "gc_std": gc_s,
        "ms_per_seq_mean": ms_m,
        "ms_per_seq_std": ms_s,
    }
    # Derived GC errors have a meaningful direction; raw GC mean does not.
    for raw, name in (("gc_abs_difference", "gc_abs_difference"),
                      ("gc_std_ratio", "gc_std_ratio_error")):
        if all(raw in r for r in per_run):
            vals = [abs(r[raw] - 1.0) if raw == "gc_std_ratio" else r[raw] for r in per_run]
            summary[f"{name}_mean"], summary[f"{name}_std"] = _mean_std(vals)
    if all("valid" in r for r in per_run):
        summary["valid_fraction"] = float(np.mean([bool(r["valid"]) for r in per_run]))

    if "memorization_fraction" in per_run[0]:
        mem_m, mem_s = _mean_std([r["memorization_fraction"] for r in per_run])
        summary["memorization_mean"] = mem_m
        summary["memorization_std"] = mem_s

    if "fbd" in per_run[0]:
        fbd_m, fbd_s = _mean_std([r["fbd"] for r in per_run])
        k562_m, k562_s = _mean_std([r["k562_prob_mean"] for r in per_run])
        summary["fbd_mean"] = fbd_m
        summary["fbd_std"] = fbd_s
        summary["k562_prob_mean"] = k562_m
        summary["k562_prob_std"] = k562_s

    if "diagnostics" in per_run[0] and per_run[0]["diagnostics"] is not None:
        mm_vals = [
            r["diagnostics"]["ever_mismatched_fraction"]
            for r in per_run
            if "ever_mismatched_fraction" in r["diagnostics"]
        ]
        if mm_vals:
            mm_m, mm_s = _mean_std(mm_vals)
            summary["ever_mismatched_mean"] = mm_m
            summary["ever_mismatched_std"] = mm_s

    return summary


def paired_bootstrap_diff_ci(
    seqs_a: np.ndarray,
    seqs_b: np.ndarray,
    metric_fn,
    *,
    paired: bool = False,
    num_resamples: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap confidence interval for ``metric_fn(seqs_a) - metric_fn(seqs_b)``."""
    rng = np.random.default_rng(seed)
    na, nb = len(seqs_a), len(seqs_b)
    if paired and na != nb:
        raise ValueError(f"paired bootstrap requires equal lengths, got {na} and {nb}")

    point = float(metric_fn(seqs_a) - metric_fn(seqs_b))
    diffs = np.empty(num_resamples, dtype=np.float64)
    for b in range(num_resamples):
        idx_a = rng.integers(0, na, size=na)
        idx_b = idx_a if paired else rng.integers(0, nb, size=nb)
        diffs[b] = float(metric_fn(seqs_a[idx_a]) - metric_fn(seqs_b[idx_b]))

    lo = float(np.quantile(diffs, alpha / 2.0))
    hi = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    return {"diff": point, "ci_low": lo, "ci_high": hi}


def benchmark_method(method: str, model: nn.Module, spec: MotifSpec, *,
                     num_samples: int, num_steps: int, batch_size: int,
                     seed: int, device: str, gamma: float = 0.0,
                     timing: TimingMode = "independent", value: ValueMode = "independent",
                     policy: PolicyFn | None = None, repeats: int = 3,
                     control_policy: ControlPolicyFn | None = None,
                     gamma_max: float = 250000.0) -> list[float]:
    """One warmup plus repeated, synchronized inference-only timings in ms/seq.

    Every method uses the same repeat count, sample count, and model-call budget.
    Metrics, trajectory diagnostics, and file writes are outside the timed region.
    Overwrite includes the cost of generating its unconditional starting sequences.
    """
    if repeats < 3:
        raise ValueError("runtime comparisons require at least three timed repeats")
    if control_policy is not None and (method != "motif_dfm" or policy is not None):
        raise ValueError("control_policy requires motif_dfm and may not be combined with policy")
    kwargs = dict(num_samples=num_samples, num_steps=num_steps,
                  batch_size=batch_size, device=device, seed=seed)

    def generate():
        if method in ("unguided", "overwrite"):
            seqs = sample_unguided(model, seq_length=spec.seq_length, **kwargs)
            return apply_overwrite(seqs, spec) if method == "overwrite" else seqs
        if method == "clamp":
            return sample_clamp(model, spec=spec, return_diagnostics=False, **kwargs)
        if method == "motif_dfm":
            return sample_motif_dfm(model, spec=spec, gamma=gamma, timing=timing,
                                    value=value, policy=policy, control_policy=control_policy,
                                    gamma_max=gamma_max, return_diagnostics=False, **kwargs)
        raise ValueError(f"unknown method: {method}")

    def synchronize():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)

    generate()
    synchronize()
    measurements = []
    for _ in range(repeats):
        synchronize()
        start = time.perf_counter()
        generate()
        synchronize()
        measurements.append(1000 * (time.perf_counter() - start) / num_samples)
    return measurements


def run_method_seeds(
    method: str,
    model: nn.Module,
    spec: MotifSpec,
    reference: np.ndarray,
    *,
    train: np.ndarray | None = None,
    fbd_model: CellTypeCNN | None = None,
    num_samples: int = 512,
    num_steps: int = 128,
    batch_size: int = 256,
    seeds: tuple[int, ...] | list[int] = (0, 1, 2),
    gamma: float = 0.0,
    timing: TimingMode = "independent",
    value: ValueMode = "independent",
    policy: PolicyFn | None = None,
    device: str = "cpu",
    kmer_sizes: tuple[int, ...] = (3, 4, 6),
    num_pairs: int = 50_000,
    precomputed_unguided: dict[int, tuple[np.ndarray, float]] | None = None,
    return_sequences: bool = False,
    control_policy: ControlPolicyFn | None = None,
    gamma_max: float = 250000.0,
) -> dict[str, Any]:
    """Run one sampler configuration across independent seeds and aggregate metrics.

    Supported ``method`` values:
        - ``"unguided"``
        - ``"overwrite"`` (reuses ``precomputed_unguided[seed]`` if supplied)
        - ``"clamp"``
        - ``"motif_dfm"`` (controlled 2x2 sampler with ``gamma, timing, value, policy``)
    """
    per_run: list[dict[str, Any]] = []
    if control_policy is not None and (method != "motif_dfm" or policy is not None):
        raise ValueError("control_policy requires motif_dfm and may not be combined with policy")
    sequences_by_seed: dict[int, np.ndarray] = {}

    for seed in seeds:
        diag_dict = None
        if method == "unguided":
            t0 = time.perf_counter()
            seqs = sample_unguided(
                model,
                num_samples=num_samples,
                seq_length=spec.seq_length,
                num_steps=num_steps,
                batch_size=batch_size,
                device=device,
                seed=seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            ms_per_seq = 1000.0 * elapsed / num_samples

        elif method == "overwrite":
            if precomputed_unguided is not None and seed in precomputed_unguided:
                base_seqs, base_elapsed = precomputed_unguided[seed]
            else:
                t0 = time.perf_counter()
                base_seqs = sample_unguided(
                    model,
                    num_samples=num_samples,
                    seq_length=spec.seq_length,
                    num_steps=num_steps,
                    batch_size=batch_size,
                    device=device,
                    seed=seed,
                )
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize(device)
                base_elapsed = time.perf_counter() - t0
            t_ow = time.perf_counter()
            seqs = apply_overwrite(base_seqs, spec)
            elapsed = base_elapsed + (time.perf_counter() - t_ow)
            ms_per_seq = 1000.0 * elapsed / num_samples

        elif method == "clamp":
            seqs, diag = sample_clamp(
                model,
                num_samples=num_samples,
                spec=spec,
                num_steps=num_steps,
                batch_size=batch_size,
                device=device,
                seed=seed,
                return_diagnostics=True,
            )
            ms_per_seq = diag.ms_per_seq
            diag_dict = diag.to_dict()

        elif method == "motif_dfm":
            seqs, diag = sample_motif_dfm(
                model,
                num_samples=num_samples,
                spec=spec,
                num_steps=num_steps,
                gamma=gamma,
                timing=timing,
                value=value,
                policy=(policy or constant_policy(0.0 if timing == "independent" else 1.0)) if control_policy is None else None,
                control_policy=control_policy,
                gamma_max=gamma_max,
                batch_size=batch_size,
                device=device,
                seed=seed,
                return_diagnostics=True,
            )
            ms_per_seq = diag.ms_per_seq
            diag_dict = diag.to_dict()
        else:
            raise ValueError(f"unknown method: {method!r}")

        metrics = evaluate_motif(
            seqs,
            reference,
            spec,
            train=train,
            fbd_model=fbd_model,
            device=device,
            kmer_sizes=kmer_sizes,
            num_pairs=num_pairs,
            seed=seed,
        )
        metrics["seed"] = int(seed)
        metrics["ms_per_seq"] = float(ms_per_seq)
        if diag_dict is not None:
            metrics["diagnostics"] = diag_dict
        per_run.append(metrics)

        if return_sequences:
            sequences_by_seed[int(seed)] = seqs

    out: dict[str, Any] = {
        "method": method,
        "summary": aggregate_run_metrics(per_run, kmer_sizes=kmer_sizes),
        "per_run": per_run,
    }
    if return_sequences:
        out["sequences_by_seed"] = sequences_by_seed
    return out


def format_summary_markdown(rows: list[tuple[str, dict[str, Any]]], kmer_k: str = "4") -> str:
    """Format a list of ``(label, summary_dict)`` rows as a Markdown table."""
    lines = [
        f"| Method | Hit (%) ↑ | Full {kmer_k}-mer JS ↓ | Out {kmer_k}-mer JS ↓ | Span {kmer_k}-mer JS ↓ | FBD ↓ | K562 Prob ↑ | Div ↑ | ms/seq ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, s in rows:
        hit = f"{100.0 * s['hit_rate_mean']:.1f} ± {100.0 * s['hit_rate_std']:.1f}"
        fjs = f"{s['full_kmer_jsd_mean'][kmer_k]:.4f}"
        ojs = f"{s['outside_kmer_jsd_mean'][kmer_k]:.4f}"
        sjs = f"{s['spanning_kmer_jsd_mean'][kmer_k]:.4f}"
        fbd_str = (
            f"{s['fbd_mean']:.3f} ± {s['fbd_std']:.3f}"
            if "fbd_mean" in s
            else "n/a"
        )
        k562_str = (
            f"{s['k562_prob_mean']:.3f}"
            if "k562_prob_mean" in s
            else "n/a"
        )
        div = f"{s['diversity_mean']:.4f}"
        ms = f"{s['ms_per_seq_mean']:.2f}"
        lines.append(
            f"| {label} | {hit} | {fjs} | {ojs} | {sjs} | {fbd_str} | {k562_str} | {div} | {ms} |"
        )
    return "\n".join(lines)
