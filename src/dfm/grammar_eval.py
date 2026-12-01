"""Evaluation for multi-element grammars (Stage 3).

Mirrors :func:`dfm.motif.evaluate_motif` for a :class:`~dfm.constraints.ConstraintSet`,
keeping the exact result-dict shape so :func:`dfm.experiment.aggregate_run_metrics` and
:func:`dfm.experiment.format_summary_markdown` work unchanged.

Two context metrics generalize from the single-motif case:

* **outside** k-mers: windows that do not overlap *any* element span -- measures whether
  guidance leaked into the flanks (it should not).
* **spanning** k-mers: windows overlapping an element span, pooled across elements --
  the motif-flank junction distribution, which is where guided sampling beats
  post-generation overwriting (0.035 vs 0.109 at k=4 in Stage 2).
"""

from __future__ import annotations

import numpy as np

from .alphabet import NUM_BASES
from .constraints import ConstraintSet
from .fbd import CellTypeCNN, fbd, k562_probability
from .metrics import evaluate, jensen_shannon_divergence, kmer_counts, kmer_frequencies

__all__ = [
    "element_spans",
    "outside_grammar_kmer_jsd",
    "spanning_grammar_kmer_jsd",
    "evaluate_grammar",
]


def element_spans(constraints: ConstraintSet) -> list[tuple[int, int]]:
    """Half-open ``[start, end)`` spans of each element, sorted by start."""
    spans = [(e.start, e.start + e.length) for e in constraints.elements]
    return sorted(spans)


def _outside_segments(constraints: ConstraintSet, k: int) -> list[tuple[int, int]]:
    """Maximal segments containing no k-mer window that touches an element span."""
    segments: list[tuple[int, int]] = []
    cursor = 0
    for start, end in element_spans(constraints):
        seg_end = start  # a k-mer ending at `start` would not overlap the element
        if seg_end - cursor >= k:
            segments.append((cursor, seg_end))
        cursor = max(cursor, end)
    if constraints.seq_length - cursor >= k:
        segments.append((cursor, constraints.seq_length))
    return segments


def _spanning_windows(constraints: ConstraintSet, k: int) -> list[tuple[int, int]]:
    """Merged windows covering every k-mer that overlaps some element span."""
    raw = [
        (max(0, s - k + 1), min(constraints.seq_length, e + k - 1))
        for s, e in element_spans(constraints)
    ]
    merged: list[tuple[int, int]] = []
    for start, end in raw:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _validate(sequences: np.ndarray, constraints: ConstraintSet) -> np.ndarray:
    arr = np.asarray(sequences)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"expected non-empty (N, L) array, got shape {arr.shape}")
    if arr.shape[1] != constraints.seq_length:
        raise ValueError(
            f"sequence length {arr.shape[1]} does not match seq_length={constraints.seq_length}"
        )
    return arr


def _outside_frequencies(
    sequences: np.ndarray, constraints: ConstraintSet, k: int
) -> np.ndarray:
    arr = _validate(sequences, constraints)
    total = np.zeros(NUM_BASES**k, dtype=np.int64)
    for start, end in _outside_segments(constraints, k):
        total += kmer_counts(arr[:, start:end], k)
    if total.sum() == 0:
        raise ValueError(f"no {k}-mers fit strictly outside the grammar's element spans")
    return total.astype(np.float64) / total.sum()


def _spanning_frequencies(
    sequences: np.ndarray, constraints: ConstraintSet, k: int
) -> np.ndarray:
    arr = _validate(sequences, constraints)
    total = np.zeros(NUM_BASES**k, dtype=np.int64)
    for start, end in _spanning_windows(constraints, k):
        total += kmer_counts(arr[:, start:end], k)
    if total.sum() == 0:
        raise ValueError(f"no {k}-mers overlap the grammar's element spans")
    return total.astype(np.float64) / total.sum()


def outside_grammar_kmer_jsd(
    generated: np.ndarray, reference: np.ndarray, constraints: ConstraintSet, k: int
) -> float:
    """JSD (bits) on k-mers that touch no element span."""
    return jensen_shannon_divergence(
        _outside_frequencies(generated, constraints, k),
        _outside_frequencies(reference, constraints, k),
    )


def spanning_grammar_kmer_jsd(
    generated: np.ndarray, reference: np.ndarray, constraints: ConstraintSet, k: int
) -> float:
    """JSD (bits) between generated element-spanning k-mers and the held-out reference.

    As in Stage 2, the reference is the *full-sequence* k-mer distribution so reference
    counts stay stable for larger k.
    """
    return jensen_shannon_divergence(
        _spanning_frequencies(generated, constraints, k),
        kmer_frequencies(reference, k),
    )


def evaluate_grammar(
    generated: np.ndarray,
    reference: np.ndarray,
    constraints: ConstraintSet,
    train: np.ndarray | None = None,
    fbd_model: CellTypeCNN | None = None,
    device: str = "cpu",
    kmer_sizes: tuple[int, ...] = (3, 4, 6),
    num_pairs: int = 100_000,
    seed: int = 0,
) -> dict:
    """Full Stage 3 evaluation for a multi-element grammar."""
    results = evaluate(
        generated,
        reference,
        train=train,
        kmer_sizes=kmer_sizes,
        num_pairs=num_pairs,
        seed=seed,
    )
    rates = constraints.hit_rates(generated)
    element_names = [e.name for e in constraints.elements]

    # Keep the Stage 2 key shape so aggregation/formatting is shared: half1/half2 map to
    # the first and last element, with every element also reported under "elements".
    results["motif_spec"] = constraints.name
    results["motif"] = {
        "hit_rate": rates["hit_rate"],
        "half1_hit_rate": rates[f"{element_names[0]}_hit_rate"],
        "half2_hit_rate": rates[f"{element_names[-1]}_hit_rate"],
    }
    results["elements"] = {name: rates[f"{name}_hit_rate"] for name in element_names}
    results["outside_kmer_jsd"] = {
        str(k): outside_grammar_kmer_jsd(generated, reference, constraints, k)
        for k in kmer_sizes
    }
    results["spanning_kmer_jsd"] = {
        str(k): spanning_grammar_kmer_jsd(generated, reference, constraints, k)
        for k in kmer_sizes
    }

    if fbd_model is not None:
        results["fbd"] = fbd(fbd_model, generated, reference, device=device)
        gen_probs = k562_probability(fbd_model, generated, device=device)
        ref_probs = k562_probability(fbd_model, reference, device=device)
        results["k562_prob_mean"] = float(gen_probs.mean())
        results["k562_prob_std"] = float(gen_probs.std())
        results["k562_prob_reference_mean"] = float(ref_probs.mean())

    return results
