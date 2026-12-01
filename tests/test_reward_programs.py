"""Stage 3 tests: the De Santi-style LLM-authored-objective control arm.

The control is only informative if a wrong objective is *measurably* wrong, so these
tests pin the two properties that guarantee that: invalid objectives are rejected and
counted rather than repaired, and samples steered by an authored objective are still
scored against the intended grammar.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from dfm.alphabet import SEQ_LENGTH, encode
from dfm.constraints import ConstraintSet, Element, composite_plus_gata_grammar
from dfm.grammar_eval import evaluate_grammar
from dfm.reward_programs import (
    DEFAULT_GOAL,
    build_reward_prompt,
    describe_objective_error,
    load_reward_programs,
)


def _write(tmp_path, payload) -> str:
    path = tmp_path / "reward.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_rejects_invalid_objectives_and_counts_them(tmp_path) -> None:
    payload = {
        "model": "test",
        "candidates": [
            {"name": "ok", "elements": [{"name": "a", "motif": "CTG", "start": 10}]},
            {"name": "bad_base", "elements": [{"name": "a", "motif": "CTX", "start": 10}]},
            {"name": "overlap", "elements": [
                {"name": "a", "motif": "CTG", "start": 10},
                {"name": "b", "motif": "GATA", "start": 11},
            ]},
            {"name": "off_end", "elements": [{"name": "a", "motif": "CTG", "start": 199}]},
            {"name": "no_elements", "elements": []},
        ],
    }
    accepted, meta = load_reward_programs(_write(tmp_path, payload), seq_length=SEQ_LENGTH)
    assert [c.name for c in accepted] == ["ok"]
    assert meta["num_valid"] == 1
    assert meta["num_rejected"] == 4
    assert {r["name"] for r in meta["rejected"]} == {
        "bad_base", "overlap", "off_end", "no_elements"
    }


def test_budget_truncates_candidates(tmp_path) -> None:
    payload = {
        "candidates": [
            {"name": f"r{i}", "elements": [{"name": "a", "motif": "CTG", "start": 10 * i + 1}]}
            for i in range(6)
        ]
    }
    accepted, meta = load_reward_programs(
        _write(tmp_path, payload), seq_length=SEQ_LENGTH, budget=2
    )
    assert len(accepted) == 2
    assert meta["num_submitted"] == 2


def test_objective_error_distinguishes_exact_near_and_wrong() -> None:
    intended = composite_plus_gata_grammar()

    exact = describe_objective_error(intended, intended)
    assert exact["exact_match"]
    assert exact["fraction_intended_covered"] == pytest.approx(1.0)

    near = ConstraintSet(
        elements=(
            Element(name="ebox", motif="CTG", start=92),
            Element(name="gata_core", motif="GATA", start=104),
            Element(name="gata_distal", motif="GATA", start=44),  # misplaced by 4 bp
        ),
        name="near_miss",
    )
    near_err = describe_objective_error(near, intended)
    assert not near_err["exact_match"]
    assert near_err["positions_agreeing"] == 7  # composite right, distal wrong

    wrong = ConstraintSet(
        elements=(Element(name="ebox", motif="CACGTG", start=90),), name="wrong"
    )
    assert describe_objective_error(wrong, intended)["positions_agreeing"] < 7


def test_scoring_uses_intended_grammar_not_authored() -> None:
    """A sequence satisfying the authored objective but not the intended grammar scores 0."""
    intended = composite_plus_gata_grammar()
    authored = ConstraintSet(
        elements=(Element(name="e", motif="CACGTG", start=90),), name="authored"
    )
    rng = np.random.default_rng(0)
    seqs = rng.integers(0, 4, size=(64, SEQ_LENGTH)).astype(np.int8)
    for pos, base in zip(authored.positions, authored.target_ids, strict=True):
        seqs[:, pos] = base

    metrics = evaluate_grammar(seqs, seqs.copy(), intended, kmer_sizes=(4,), num_pairs=100)
    assert metrics["motif"]["hit_rate"] < 0.05
    assert metrics["motif_spec"] == intended.name

    # And the authored objective really was satisfied, so the 0 is about scoring.
    assert authored.hit_rates(seqs)["hit_rate"] == pytest.approx(1.0)


def test_reward_prompt_withholds_positions_but_states_the_goal() -> None:
    prompt = build_reward_prompt(DEFAULT_GOAL, {"unguided": {"hit_rate_mean": 0.0}},
                                 seq_length=SEQ_LENGTH, budget=8)
    assert DEFAULT_GOAL in prompt
    assert "exactly 8" in prompt
    # The goal names the biology (a "GATA core" is what the factor is called) but must
    # not leak the answer: no exact placements, no spacer length, no E-box half-site.
    for leak in ("CTG", "92", "104", "40", "9-bp", "9 bp"):
        assert leak not in DEFAULT_GOAL
    assert "IRREVERSIBLE" in prompt
    # The whole prompt, format example included, must not contain the answer: this arm
    # has to derive the motifs and placements from the goal alone.
    intended = composite_plus_gata_grammar()
    for element in intended.elements:
        assert element.motif not in prompt or element.motif == "GATA"
        assert str(element.start) not in prompt


def test_default_goal_is_shared_between_arms() -> None:
    assert "E-box" in DEFAULT_GOAL and "GATA" in DEFAULT_GOAL
    assert encode("CTG").shape == (3,)
