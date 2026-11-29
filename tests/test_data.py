from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dfm.alphabet import NUM_BASES, SEQ_LENGTH, canonical, decode_many, revcomp
from dfm.data import (
    CELL_TAGS,
    K562_TAG,
    RAW_FILENAME,
    build_labeled_splits,
    build_splits_with_manifest,
    load_table,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DHS_PATH = REPO_ROOT / "data" / "raw" / RAW_FILENAME


def test_synthetic_splits_prevent_duplicate_and_revcomp_leakage():
    s_test_train = "ACGTACGT"
    s_val_train = "CCCCAAAA"
    s_train_only = "GGGGTTTT"

    frame = pd.DataFrame(
        [
            # Exact duplicate across chr1 (test) and chr3 (train) -> must go to test only
            {"chr": "chr3", "sequence": s_test_train, "TAG": K562_TAG},
            {"chr": "chr1", "sequence": s_test_train, "TAG": K562_TAG},
            # Reverse complement across chr2 (val) and chr4 (train) -> must go to val only
            {"chr": "chr4", "sequence": s_val_train, "TAG": K562_TAG},
            {"chr": "chr2", "sequence": revcomp(s_val_train), "TAG": K562_TAG},
            # Clean train-only sequence
            {"chr": "chr5", "sequence": s_train_only, "TAG": K562_TAG},
            # Invalid rows that must be dropped
            {"chr": "chr5", "sequence": "ACGTNNNN", "TAG": K562_TAG},
            {"chr": "chr5", "sequence": "ACGT", "TAG": K562_TAG},
            {"chr": "chr5", "sequence": s_train_only, "TAG": "OTHER_CELL"},
        ]
    )

    splits, manifest = build_splits_with_manifest(frame, seq_length=8)

    assert manifest["counts"]["raw_rows"] == 8
    assert manifest["counts"]["cell_tag_rows"] == 7
    assert manifest["counts"]["valid_rows"] == 5
    assert manifest["counts"]["dropped_invalid"] == 2
    assert manifest["counts"]["dedup_rows"] == 3
    assert manifest["counts"]["dropped_duplicates_or_revcomp"] == 2
    assert manifest["counts"]["cross_split_groups_reassigned"] == 2
    assert manifest["split_sizes"] == {"train": 1, "val": 1, "test": 1}

    sets = {
        name: {canonical(s) for s in decode_many(arr)}
        for name, arr in splits.items()
    }
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])


@pytest.mark.skipif(not RAW_DHS_PATH.exists(), reason="raw DHS table not present")
def test_real_dhs_splits_have_no_leakage_and_valid_tokens():
    frame = load_table(RAW_DHS_PATH)
    splits, manifest = build_splits_with_manifest(frame, raw_path=RAW_DHS_PATH)

    assert manifest["raw_sha256"] is not None
    assert len(manifest["raw_sha256"]) == 64

    canon_sets = {}
    for name, arr in splits.items():
        assert arr.dtype == np.int8
        assert arr.ndim == 2 and arr.shape[1] == SEQ_LENGTH
        assert len(arr) == manifest["split_sizes"][name]
        assert (arr >= 0).all() and (arr < NUM_BASES).all()
        canon_sets[name] = {canonical(s) for s in decode_many(arr)}

    assert canon_sets["train"].isdisjoint(canon_sets["val"])
    assert canon_sets["train"].isdisjoint(canon_sets["test"])
    assert canon_sets["val"].isdisjoint(canon_sets["test"])

    labeled = build_labeled_splits(frame)
    labeled_sets = {
        name: {canonical(s) for s in decode_many(x)}
        for name, (x, y) in labeled.items()
    }
    for name, (x, y) in labeled.items():
        assert len(x) == len(y)
        assert (y >= 0).all() and (y < len(CELL_TAGS)).all()
    assert labeled_sets["train"].isdisjoint(labeled_sets["val"])
    assert labeled_sets["train"].isdisjoint(labeled_sets["test"])
    assert labeled_sets["val"].isdisjoint(labeled_sets["test"])
