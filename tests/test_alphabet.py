from __future__ import annotations

import numpy as np
import pytest

from dfm.alphabet import (
    MASK_CHAR,
    MASK_ID,
    NUM_BASES,
    VOCAB_SIZE,
    canonical,
    decode,
    decode_many,
    encode,
    encode_many,
    is_valid,
    revcomp,
)


def test_vocab_layout():
    assert NUM_BASES == 4
    assert VOCAB_SIZE == 5
    assert MASK_ID == 4


def test_encode_decode_roundtrip_and_lowercase():
    seq = "ACGTMACGT"
    ids = encode(seq)
    assert ids.dtype == np.int8
    assert decode(ids) == seq
    assert np.array_equal(encode(seq.lower()), ids)


def test_encode_rejects_unknown_characters():
    with pytest.raises(ValueError):
        encode("ACGTN")


def test_encode_decode_many():
    seqs = ["ACGT", "TGCA", "AAAA"]
    arr = encode_many(seqs)
    assert arr.shape == (3, 4)
    assert arr.dtype == np.int8
    assert decode_many(arr) == seqs


def test_is_valid():
    assert is_valid("ACGT", length=4)
    assert not is_valid("ACG", length=4)
    assert not is_valid("ACGN", length=4)
    assert not is_valid(f"ACG{MASK_CHAR}", length=4, allow_mask=False)
    assert is_valid(f"ACG{MASK_CHAR}", length=4, allow_mask=True)


def test_revcomp_and_canonical():
    seq = "AACGTTGC"
    rc = revcomp(seq)
    assert rc == "GCAACGTT"
    assert revcomp(rc) == seq
    assert canonical(seq) == canonical(rc)
    assert canonical(seq) == min(seq, rc)
