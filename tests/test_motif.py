from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from dfm.alphabet import SEQ_LENGTH, encode, encode_many
from dfm.fbd import k562_probability, load_classifier
from dfm.metrics import kmer_counts, uniform_random_sequences
from dfm.motif import (
    MotifSpec,
    default_tal1_motif,
    evaluate_motif,
    held_out_motif_specs,
    motif_hit_rates,
    motif_matches,
    outside_motif_kmer_counts,
    outside_motif_kmer_jsd,
    spanning_motif_kmer_counts,
    spanning_motif_kmer_jsd,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FBD_CKPT = REPO_ROOT / "checkpoints" / "fbd_classifier.pt"


def test_default_tal1_motif_spec_and_held_out_specs():
    spec = default_tal1_motif()
    assert spec.half1 == "CTG"
    assert spec.half2 == "GATA"
    assert spec.spacer == 9
    assert spec.start == 92
    assert spec.span == (92, 108)
    assert spec.span_length == 16
    assert spec.half1_positions == (92, 93, 94)
    assert spec.half2_positions == (104, 105, 106, 107)
    assert spec.positions == (92, 93, 94, 104, 105, 106, 107)
    assert np.array_equal(spec.target_ids, encode("CTGGATA"))

    held_out = held_out_motif_specs()
    assert len(held_out) == 4
    assert all(h.name != spec.name for h in held_out)


def test_motif_spec_validation():
    with pytest.raises(ValueError):
        MotifSpec(half1="CTN")
    with pytest.raises(ValueError):
        MotifSpec(half2="GAT", spacer=-1)
    with pytest.raises(ValueError):
        MotifSpec(start=190, seq_length=200)


def test_motif_matches_and_hit_rates():
    spec = MotifSpec(half1="CTG", half2="GATA", spacer=2, start=2, seq_length=12)
    # positions: half1=(2,3,4), spacer=(5,6), half2=(7,8,9,10)
    seqs = encode_many(
        [
            "AACTGTTGATAA",  # both match
            "AACTGTTAAAAA",  # half1 only
            "AAAAATTGATAT",  # half2 only
            "AACTATTGATAA",  # 1-base mismatch in half1 -> half2 only
        ]
    )
    m = motif_matches(seqs, spec)
    assert m["half1"].tolist() == [True, True, False, False]
    assert m["half2"].tolist() == [True, False, True, True]
    assert m["both"].tolist() == [True, False, False, False]

    rates = motif_hit_rates(seqs, spec)
    assert math.isclose(rates["hit_rate"], 0.25)
    assert math.isclose(rates["half1_hit_rate"], 0.50)
    assert math.isclose(rates["half2_hit_rate"], 0.75)


def test_outside_and_spanning_kmers_partition_all_kmers():
    """Every k-mer in the sequence is either strictly outside or spanning the motif."""
    rng = np.random.default_rng(42)
    seqs = uniform_random_sequences(64, SEQ_LENGTH, rng=rng)
    for spec in [default_tal1_motif(), *held_out_motif_specs()]:
        for k in (3, 4, 6):
            total = kmer_counts(seqs, k)
            outside = outside_motif_kmer_counts(seqs, spec, k)
            spanning = spanning_motif_kmer_counts(seqs, spec, k)
            assert np.array_equal(outside + spanning, total)


def test_outside_kmer_invariance_and_spanning_kmer_sensitivity():
    rng = np.random.default_rng(7)
    spec = default_tal1_motif()
    base = uniform_random_sequences(128, SEQ_LENGTH, rng=rng)
    ref = uniform_random_sequences(128, SEQ_LENGTH, rng=np.random.default_rng(8))

    # Overwriting inside the motif span must leave outside-motif k-mers identical.
    edited = base.copy()
    edited[:, spec.positions] = spec.target_ids[None, :]
    edited[:, spec.span_start + 3 : spec.span_start + 12] = 0  # overwrite spacer too

    for k in (3, 4, 6):
        assert np.array_equal(
            outside_motif_kmer_counts(base, spec, k),
            outside_motif_kmer_counts(edited, spec, k),
        )
        assert outside_motif_kmer_jsd(base, ref, spec, k) == outside_motif_kmer_jsd(
            edited, ref, spec, k
        )
        assert not np.array_equal(
            spanning_motif_kmer_counts(base, spec, k),
            spanning_motif_kmer_counts(edited, spec, k),
        )

    # Mutating far away from the motif span must leave spanning k-mers identical.
    far_edited = base.copy()
    far_edited[:, :20] = 3
    far_edited[:, -20:] = 1
    for k in (3, 4, 6):
        assert np.array_equal(
            spanning_motif_kmer_counts(base, spec, k),
            spanning_motif_kmer_counts(far_edited, spec, k),
        )
        assert spanning_motif_kmer_jsd(base, ref, spec, k) == spanning_motif_kmer_jsd(
            far_edited, ref, spec, k
        )


def test_evaluate_motif_and_k562_probability():
    spec = default_tal1_motif()
    rng = np.random.default_rng(0)
    gen = uniform_random_sequences(32, SEQ_LENGTH, rng=rng)
    ref = uniform_random_sequences(32, SEQ_LENGTH, rng=np.random.default_rng(1))
    gen[:, spec.positions] = spec.target_ids[None, :]

    fbd_model = None
    if FBD_CKPT.exists():
        fbd_model, _ = load_classifier(FBD_CKPT, device="cpu")
        probs = k562_probability(fbd_model, gen, device="cpu")
        assert probs.shape == (32,)
        assert (probs >= 0.0).all() and (probs <= 1.0).all()

    out = evaluate_motif(
        gen,
        ref,
        spec,
        train=ref,
        fbd_model=fbd_model,
        device="cpu",
        kmer_sizes=(3, 4),
        num_pairs=500,
        seed=0,
    )
    assert out["motif_spec"] == spec.name
    assert out["motif"]["hit_rate"] == 1.0
    assert set(out["outside_kmer_jsd"].keys()) == {"3", "4"}
    assert set(out["spanning_kmer_jsd"].keys()) == {"3", "4"}
    if fbd_model is not None:
        assert out["fbd"] >= 0.0
        assert 0.0 <= out["k562_prob_mean"] <= 1.0
        assert 0.0 <= out["k562_prob_reference_mean"] <= 1.0
