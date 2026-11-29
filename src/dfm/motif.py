"""Composite motif specification and motif-context evaluation metrics.

Defines the fixed-position composite motif-pair conditioning task (Section 3.1)
and the Stage 2 evaluation metrics (Section 5.3):
- exact motif-pair and per-half hit rates,
- outside-motif k-mer JSD (substrings wholly outside the motif span),
- motif-spanning k-mer JSD (substrings overlapping the motif boundaries and spacer),
- optional biological/regulatory scoring via FBD and K562 cell-type probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .alphabet import NUM_BASES, SEQ_LENGTH, encode, is_valid
from .fbd import CellTypeCNN, fbd, k562_probability
from .metrics import (
    evaluate,
    jensen_shannon_divergence,
    kmer_counts,
    kmer_frequencies,
)

__all__ = [
    "DEFAULT_MOTIF_START",
    "DEFAULT_HALF1",
    "DEFAULT_HALF2",
    "DEFAULT_SPACER",
    "MotifSpec",
    "default_tal1_motif",
    "held_out_motif_specs",
    "motif_matches",
    "motif_hit_rates",
    "outside_motif_kmer_counts",
    "outside_motif_kmer_frequencies",
    "outside_motif_kmer_jsd",
    "spanning_motif_kmer_counts",
    "spanning_motif_kmer_frequencies",
    "spanning_motif_kmer_jsd",
    "evaluate_motif",
]

DEFAULT_HALF1 = "CTG"
DEFAULT_HALF2 = "GATA"
DEFAULT_SPACER = 9
# Centered in a 200-bp sequence: span [92, 108) has 92 bases on both flanks.
DEFAULT_MOTIF_START = 92


@dataclass(frozen=True)
class MotifSpec:
    """Composite two-half motif at a fixed start index and spacer length.

    For the default TAL1/GATA1 composite pattern:
        half1="CTG", spacer=9, half2="GATA", start=92
        -> half1_positions = (92, 93, 94)
        -> half2_positions = (104, 105, 106, 107)
        -> span = (92, 108)  # half-open [92, 108), length 16
    """

    half1: str = DEFAULT_HALF1
    half2: str = DEFAULT_HALF2
    spacer: int = DEFAULT_SPACER
    start: int = DEFAULT_MOTIF_START
    seq_length: int = SEQ_LENGTH

    def __post_init__(self) -> None:
        h1 = self.half1.upper()
        h2 = self.half2.upper()
        object.__setattr__(self, "half1", h1)
        object.__setattr__(self, "half2", h2)

        if not is_valid(h1, allow_mask=False):
            raise ValueError(f"half1 must be non-empty ACGT nucleotides, got {self.half1!r}")
        if not is_valid(h2, allow_mask=False):
            raise ValueError(f"half2 must be non-empty ACGT nucleotides, got {self.half2!r}")
        if self.spacer < 0:
            raise ValueError(f"spacer must be non-negative, got {self.spacer}")
        if self.start < 0:
            raise ValueError(f"start must be non-negative, got {self.start}")
        if self.span_end > self.seq_length:
            raise ValueError(
                f"motif span [{self.span_start}, {self.span_end}) exceeds seq_length={self.seq_length}"
            )

    @property
    def span_start(self) -> int:
        return self.start

    @property
    def span_length(self) -> int:
        return len(self.half1) + self.spacer + len(self.half2)

    @property
    def span_end(self) -> int:
        return self.start + self.span_length

    @property
    def span(self) -> tuple[int, int]:
        return (self.span_start, self.span_end)

    @property
    def half1_positions(self) -> tuple[int, ...]:
        return tuple(range(self.start, self.start + len(self.half1)))

    @property
    def half2_positions(self) -> tuple[int, ...]:
        h2_start = self.start + len(self.half1) + self.spacer
        return tuple(range(h2_start, h2_start + len(self.half2)))

    @property
    def positions(self) -> tuple[int, ...]:
        return self.half1_positions + self.half2_positions

    @property
    def half1_ids(self) -> np.ndarray:
        return encode(self.half1)

    @property
    def half2_ids(self) -> np.ndarray:
        return encode(self.half2)

    @property
    def target_ids(self) -> np.ndarray:
        return np.concatenate([self.half1_ids, self.half2_ids])

    @property
    def name(self) -> str:
        return f"{self.half1}_{self.spacer}_{self.half2}@{self.start}"


def default_tal1_motif(
    start: int = DEFAULT_MOTIF_START,
    spacer: int = DEFAULT_SPACER,
    seq_length: int = SEQ_LENGTH,
) -> MotifSpec:
    """Default CTG + spacer + GATA composite motif."""
    return MotifSpec(
        half1=DEFAULT_HALF1,
        half2=DEFAULT_HALF2,
        spacer=spacer,
        start=start,
        seq_length=seq_length,
    )


def held_out_motif_specs(seq_length: int = SEQ_LENGTH) -> list[MotifSpec]:
    """Held-out motif placements and spacer lengths for generalization tests."""
    return [
        default_tal1_motif(start=40, spacer=DEFAULT_SPACER, seq_length=seq_length),
        default_tal1_motif(start=144, spacer=DEFAULT_SPACER, seq_length=seq_length),
        default_tal1_motif(start=93, spacer=6, seq_length=seq_length),
        default_tal1_motif(start=90, spacer=12, seq_length=seq_length),
    ]


def _validate_sequences(sequences: np.ndarray, spec: MotifSpec) -> np.ndarray:
    arr = np.asarray(sequences)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"expected non-empty (N, L) array, got shape {arr.shape}")
    if arr.shape[1] != spec.seq_length:
        raise ValueError(
            f"sequence length {arr.shape[1]} does not match spec.seq_length={spec.seq_length}"
        )
    return arr


def motif_matches(sequences: np.ndarray, spec: MotifSpec) -> dict[str, np.ndarray]:
    """Per-sequence boolean match arrays for half 1, half 2, and both halves."""
    arr = _validate_sequences(sequences, spec)
    h1_ok = (arr[:, spec.half1_positions] == spec.half1_ids[None, :]).all(axis=1)
    h2_ok = (arr[:, spec.half2_positions] == spec.half2_ids[None, :]).all(axis=1)
    return {
        "half1": h1_ok,
        "half2": h2_ok,
        "both": h1_ok & h2_ok,
    }


def motif_hit_rates(sequences: np.ndarray, spec: MotifSpec) -> dict[str, float]:
    """Fraction of sequences matching both motif halves and each half individually."""
    matches = motif_matches(sequences, spec)
    return {
        "hit_rate": float(matches["both"].mean()),
        "half1_hit_rate": float(matches["half1"].mean()),
        "half2_hit_rate": float(matches["half2"].mean()),
    }


def outside_motif_kmer_counts(
    sequences: np.ndarray,
    spec: MotifSpec,
    k: int,
) -> np.ndarray:
    """Counts of k-mers strictly outside ``[spec.span_start, spec.span_end)``."""
    arr = _validate_sequences(sequences, spec)
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")

    total = np.zeros(NUM_BASES**k, dtype=np.int64)
    if spec.span_start >= k:
        total += kmer_counts(arr[:, : spec.span_start], k)
    if spec.seq_length - spec.span_end >= k:
        total += kmer_counts(arr[:, spec.span_end :], k)
    if total.sum() == 0:
        raise ValueError(
            f"no k-mers of length {k} fit strictly outside span {spec.span}"
        )
    return total


def outside_motif_kmer_frequencies(
    sequences: np.ndarray,
    spec: MotifSpec,
    k: int,
) -> np.ndarray:
    counts = outside_motif_kmer_counts(sequences, spec, k).astype(np.float64)
    return counts / counts.sum()


def outside_motif_kmer_jsd(
    generated: np.ndarray,
    reference: np.ndarray,
    spec: MotifSpec,
    k: int,
) -> float:
    """JSD (bits) on k-mers strictly outside the motif span."""
    return jensen_shannon_divergence(
        outside_motif_kmer_frequencies(generated, spec, k),
        outside_motif_kmer_frequencies(reference, spec, k),
    )


def spanning_motif_kmer_counts(
    sequences: np.ndarray,
    spec: MotifSpec,
    k: int,
) -> np.ndarray:
    """Counts of k-mers whose window overlaps ``[spec.span_start, spec.span_end)``.

    Includes k-mers crossing the left flank->half1 boundary, inside the motif
    and spacer, and crossing the half2->right flank boundary.
    """
    arr = _validate_sequences(sequences, spec)
    if k < 1 or k > spec.seq_length:
        raise ValueError(f"k must be in [1, {spec.seq_length}], got {k}")

    win_start = max(0, spec.span_start - k + 1)
    win_end = min(spec.seq_length, spec.span_end + k - 1)
    return kmer_counts(arr[:, win_start:win_end], k)


def spanning_motif_kmer_frequencies(
    sequences: np.ndarray,
    spec: MotifSpec,
    k: int,
) -> np.ndarray:
    counts = spanning_motif_kmer_counts(sequences, spec, k).astype(np.float64)
    return counts / counts.sum()


def spanning_motif_kmer_jsd(
    generated: np.ndarray,
    reference: np.ndarray,
    spec: MotifSpec,
    k: int,
) -> float:
    """JSD (bits) between generated motif-spanning k-mers and held-out K562 k-mers.

    Compares the generated motif-spanning window against the full-sequence
    held-out reference k-mer distribution so reference counts remain stable for
    larger k (e.g., k=6).
    """
    return jensen_shannon_divergence(
        spanning_motif_kmer_frequencies(generated, spec, k),
        kmer_frequencies(reference, k),
    )


def evaluate_motif(
    generated: np.ndarray,
    reference: np.ndarray,
    spec: MotifSpec,
    train: np.ndarray | None = None,
    fbd_model: CellTypeCNN | None = None,
    device: str = "cpu",
    kmer_sizes: tuple[int, ...] = (3, 4, 6),
    num_pairs: int = 100_000,
    seed: int = 0,
) -> dict:
    """Full Stage 2 evaluation: sequence stats, motif hits, context fit, and FBD."""
    results = evaluate(
        generated,
        reference,
        train=train,
        kmer_sizes=kmer_sizes,
        num_pairs=num_pairs,
        seed=seed,
    )
    results["motif_spec"] = spec.name
    results["motif"] = motif_hit_rates(generated, spec)
    results["outside_kmer_jsd"] = {
        str(k): outside_motif_kmer_jsd(generated, reference, spec, k)
        for k in kmer_sizes
    }
    results["spanning_kmer_jsd"] = {
        str(k): spanning_motif_kmer_jsd(generated, reference, spec, k)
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
