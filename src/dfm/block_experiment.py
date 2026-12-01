"""Multi-seed execution for programmed block structures (Stage 3).

Reuses :func:`dfm.experiment.aggregate_run_metrics` and
:func:`dfm.experiment.format_summary_markdown` so Stage 3 arms are reported in exactly
the same table shape as the Stage 2 baselines, and adds grammar-level baselines
(unguided, post-generation overwrite) for the multi-element setting.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch import nn

from .alphabet import MASK_ID
from .block_sampler import sample_block_dfm
from .blocks import BlockStructure
from .constraints import ConstraintSet
from .experiment import aggregate_run_metrics
from .fbd import CellTypeCNN
from .grammar_eval import evaluate_grammar
from .guided_sampler import PolicyFn, TimingMode, ValueMode, constant_policy
from .sampler import sample as sample_unguided

__all__ = ["apply_grammar_overwrite", "run_structure_seeds"]


def apply_grammar_overwrite(sequences: np.ndarray, constraints: ConstraintSet) -> np.ndarray:
    """Post-generation overwrite: stamp every element's target onto finished samples."""
    out = np.asarray(sequences).copy()
    if out.shape[1] != constraints.seq_length:
        raise ValueError(
            f"sequence length {out.shape[1]} does not match seq_length={constraints.seq_length}"
        )
    if (out == MASK_ID).any():
        raise ValueError("cannot overwrite sequences that still contain masked positions")
    for e in constraints.elements:
        out[:, list(e.positions)] = e.target_ids[None, :].astype(out.dtype)
    return out


def run_structure_seeds(
    arm: str,
    model: nn.Module,
    constraints: ConstraintSet,
    reference: np.ndarray,
    *,
    structure: BlockStructure | None = None,
    eval_constraints: ConstraintSet | None = None,
    train: np.ndarray | None = None,
    fbd_model: CellTypeCNN | None = None,
    num_samples: int = 512,
    num_steps: int = 32,
    batch_size: int = 256,
    seeds: tuple[int, ...] | list[int] = (0, 1, 2),
    gamma: float | None = None,
    w_ref: float | None = None,
    timing: TimingMode = "independent",
    value: ValueMode = "joint",
    policy: PolicyFn | None = None,
    corrector_eta: float = 0.0,
    corrector_steps: int = 0,
    corrector_mode: str = "uniform",
    corrector_block_aware: bool = True,
    device: str = "cpu",
    kmer_sizes: tuple[int, ...] = (3, 4, 6),
    num_pairs: int = 50_000,
    precomputed_unguided: dict[int, tuple[np.ndarray, float]] | None = None,
    return_sequences: bool = False,
) -> dict[str, Any]:
    """Run one arm across seeds and aggregate.

    ``arm`` is ``"unguided"``, ``"overwrite"``, or ``"blocks"`` (a programmed
    :class:`BlockStructure`, required for that arm).

    ``constraints`` is what the sampler is *steered toward*; ``eval_constraints`` is what
    samples are *scored against*, defaulting to the same grammar. They differ only for
    the LLM-authored-objective control, where the model may steer toward the wrong
    content and must still be scored against the intended grammar.
    """
    scoring = eval_constraints if eval_constraints is not None else constraints
    if scoring.seq_length != constraints.seq_length:
        raise ValueError("steering and scoring grammars must share seq_length")
    per_run: list[dict[str, Any]] = []
    sequences_by_seed: dict[int, np.ndarray] = {}

    for seed in seeds:
        diag_dict = None
        if arm == "unguided":
            t0 = time.perf_counter()
            seqs = sample_unguided(
                model,
                num_samples=num_samples,
                seq_length=constraints.seq_length,
                num_steps=num_steps,
                batch_size=batch_size,
                device=device,
                seed=seed,
            )
            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
            ms_per_seq = 1000.0 * (time.perf_counter() - t0) / num_samples

        elif arm == "overwrite":
            if precomputed_unguided is not None and seed in precomputed_unguided:
                base_seqs, base_elapsed = precomputed_unguided[seed]
            else:
                t0 = time.perf_counter()
                base_seqs = sample_unguided(
                    model,
                    num_samples=num_samples,
                    seq_length=constraints.seq_length,
                    num_steps=num_steps,
                    batch_size=batch_size,
                    device=device,
                    seed=seed,
                )
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize(device)
                base_elapsed = time.perf_counter() - t0
            t_ow = time.perf_counter()
            seqs = apply_grammar_overwrite(base_seqs, scoring)
            elapsed = base_elapsed + (time.perf_counter() - t_ow)
            ms_per_seq = 1000.0 * elapsed / num_samples

        elif arm == "blocks":
            if structure is None:
                raise ValueError("arm 'blocks' requires a BlockStructure")
            seqs, diag = sample_block_dfm(
                model,
                num_samples=num_samples,
                constraints=constraints,
                structure=structure,
                num_steps=num_steps,
                gamma=gamma,
                w_ref=w_ref,
                timing=timing,
                value=value,
                policy=policy or constant_policy(0.0 if timing == "independent" else 1.0),
                corrector_eta=corrector_eta,
                corrector_steps=corrector_steps,
                corrector_mode=corrector_mode,
                corrector_block_aware=corrector_block_aware,
                batch_size=batch_size,
                device=device,
                seed=seed,
                return_diagnostics=True,
            )
            ms_per_seq = diag.ms_per_seq
            diag_dict = diag.to_dict()
        else:
            raise ValueError(f"unknown arm: {arm!r}")

        metrics = evaluate_grammar(
            seqs,
            reference,
            scoring,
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

    summary = aggregate_run_metrics(per_run, kmer_sizes=kmer_sizes)
    element_names = [e.name for e in scoring.elements]
    for name in element_names:
        vals = np.asarray([r["elements"][name] for r in per_run], dtype=np.float64)
        summary[f"element_{name}_hit_mean"] = float(vals.mean())
        summary[f"element_{name}_hit_std"] = float(
            vals.std(ddof=1) if len(vals) > 1 else 0.0
        )

    out: dict[str, Any] = {
        "arm": arm,
        "structure": structure.to_dict() if (arm == "blocks" and structure) else None,
        "steering_grammar": constraints.to_dict() if eval_constraints is not None else None,
        "summary": summary,
        "per_run": per_run,
    }
    if return_sequences:
        out["sequences_by_seed"] = sequences_by_seed
    return out
