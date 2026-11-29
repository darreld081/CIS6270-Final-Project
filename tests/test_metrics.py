from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from dfm.alphabet import SEQ_LENGTH, encode_many, revcomp
from dfm.fbd import fbd, load_classifier
from dfm.metrics import (
    evaluate,
    frechet_distance,
    gc_content,
    jensen_shannon_divergence,
    mean_pairwise_hamming,
    memorization_fraction,
    uniform_random_sequences,
    unique_fraction,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FBD_CKPT = REPO_ROOT / "checkpoints" / "fbd_classifier.pt"


def test_jsd_properties():
    p = np.array([0.25, 0.25, 0.25, 0.25])
    q = np.array([0.5, 0.5, 0.0, 0.0])
    r = np.array([0.0, 0.0, 0.5, 0.5])

    assert jensen_shannon_divergence(p, p) == 0.0
    assert math.isclose(
        jensen_shannon_divergence(p, q),
        jensen_shannon_divergence(q, p),
        abs_tol=1e-12,
    )
    assert math.isclose(jensen_shannon_divergence(q, r), 1.0, abs_tol=1e-12)


def test_gc_unique_hamming_and_strand_agnostic_memorization():
    seqs = encode_many(["GGGGCCCC", "AAAATTTT", "AACGTTGC"])
    assert np.allclose(gc_content(seqs), [1.0, 0.0, 0.5])
    assert unique_fraction(seqs) == 1.0

    dup = np.vstack([seqs, seqs[:1]])
    assert math.isclose(unique_fraction(dup), 0.75)

    identical = np.repeat(seqs[:1], 10, axis=0)
    assert mean_pairwise_hamming(identical, num_pairs=200) == 0.0

    rng = np.random.default_rng(0)
    rand = uniform_random_sequences(256, 64, rng=rng)
    assert abs(mean_pairwise_hamming(rand, num_pairs=5000, rng=rng) - 0.75) < 0.02

    # Reverse complement of a training sequence must count as memorized.
    train_seqs = encode_many(["AACGTTGC", "CCCCGGGG"])
    gen_seqs = encode_many([revcomp("AACGTTGC"), "TTTTTTTT"])
    assert math.isclose(memorization_fraction(gen_seqs, train_seqs), 0.5)


def test_frechet_distance_and_evaluate():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(128, 16))
    assert frechet_distance(emb, emb) < 1e-10
    assert frechet_distance(emb, emb + 2.0) > 10.0

    gen = uniform_random_sequences(64, 32, rng=np.random.default_rng(1))
    ref = uniform_random_sequences(64, 32, rng=np.random.default_rng(2))
    out = evaluate(gen, ref, train=ref, kmer_sizes=(3, 4), num_pairs=1000, seed=0)
    assert out["valid"] is True
    assert set(out["kmer_jsd"].keys()) == {"3", "4"}
    assert "memorization_fraction" in out


@pytest.mark.skipif(not FBD_CKPT.exists(), reason="FBD classifier checkpoint not present")
def test_fbd_checkpoint_loads_and_scores():
    model, metrics = load_classifier(FBD_CKPT, device="cpu")
    assert metrics.get("test_acc", 0.0) > 0.5
    rng = np.random.default_rng(0)
    s1 = uniform_random_sequences(16, SEQ_LENGTH, rng=rng)
    s2 = uniform_random_sequences(16, SEQ_LENGTH, rng=rng)
    assert fbd(model, s1, s1, device="cpu") < 1e-5
    assert fbd(model, s1, s2, device="cpu") >= 0.0
