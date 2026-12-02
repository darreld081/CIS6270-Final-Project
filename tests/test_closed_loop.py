"""Stage 4 (Idea 4) tests: richer sampler programs, mechanistic diagnostics, and closed-loop refinement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from dfm.alphabet import MASK_ID, NUM_BASES, SEQ_LENGTH
from dfm.block_sampler import sample_block_dfm
from dfm.blocks import BlockStructure, BlockStructureError, per_element_blocks
from dfm.closed_loop import (
    FidelityGuards,
    build_closed_loop_prompt,
    compute_pareto_frontier,
    decode_kmer_index,
    extract_mechanistic_diagnostics,
    load_closed_loop_candidates,
    propose_search_round,
    select_best_program,
    top_deviating_spanning_kmers,
)
from dfm.constraints import ConstraintSet, Element, composite_plus_gata_grammar
from dfm.guided_sampler import constant_policy
from dfm.path import time_grid

SHORT_LEN = 24


class TinyDenoiser(nn.Module):
    """Deterministic stand-in denoiser: fixed logits shaped by position and time."""

    def __init__(self, seq_length: int = SEQ_LENGTH) -> None:
        super().__init__()
        self.seq_length = seq_length
        gen = torch.Generator().manual_seed(1234)
        self.register_buffer("bias", torch.randn(seq_length, NUM_BASES, generator=gen))
        self.scale = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        b, length = x.shape
        t_val = float(t.reshape(-1)[0].item()) if torch.is_tensor(t) else float(t)
        masked = (x == MASK_ID).float().unsqueeze(-1)
        logits = self.bias[:length].unsqueeze(0).expand(b, length, NUM_BASES).clone()
        return logits * (0.5 + t_val) + masked * 0.1


@pytest.fixture
def three_elem() -> ConstraintSet:
    return composite_plus_gata_grammar()


@pytest.fixture
def short_grammar() -> ConstraintSet:
    return ConstraintSet(
        elements=(
            Element(name="a", motif="CTG", start=4),
            Element(name="b", motif="GATA", start=14),
        ),
        seq_length=SHORT_LEN,
        name="short",
    )


# --- richer BlockStructure validation & serialization -----------------------------


def test_block_structure_w_refs_and_time_windows_roundtrip(three_elem: ConstraintSet) -> None:
    base = per_element_blocks(three_elem)
    rich = BlockStructure(
        blocks=base.blocks,
        name="rich_prog",
        abort="global",
        w_refs=(0.85, 0.92, 0.78),
        time_windows=((0.0, 1.0), (0.05, 0.95), (0.1, 1.0)),
        rationale="test richer program",
    ).validate(three_elem)

    d = rich.to_dict()
    assert d["w_refs"] == [0.85, 0.92, 0.78]
    assert d["time_windows"] == [[0.0, 1.0], [0.05, 0.95], [0.1, 1.0]]
    reloaded = BlockStructure.from_dict(d).validate(three_elem)
    assert reloaded == rich


def test_block_structure_rejects_invalid_w_refs_and_time_windows(
    three_elem: ConstraintSet,
) -> None:
    base = per_element_blocks(three_elem)
    with pytest.raises(BlockStructureError, match="w_refs length"):
        BlockStructure(blocks=base.blocks, w_refs=(0.9, 0.9))
    with pytest.raises(BlockStructureError, match="w_refs"):
        BlockStructure(blocks=base.blocks, w_refs=(0.9, 1.0, 0.9))
    with pytest.raises(BlockStructureError, match="w_refs"):
        BlockStructure(blocks=base.blocks, w_refs=(0.9, -0.1, 0.9))
    with pytest.raises(BlockStructureError, match="time_windows length"):
        BlockStructure(blocks=base.blocks, time_windows=((0.0, 1.0),))
    with pytest.raises(BlockStructureError, match="time_windows"):
        BlockStructure(
            blocks=base.blocks,
            time_windows=((0.5, 0.2), (0.0, 1.0), (0.0, 1.0)),
        )
    with pytest.raises(BlockStructureError, match="time_windows"):
        BlockStructure(
            blocks=base.blocks,
            time_windows=((0.0, 1.2), (0.0, 1.0), (0.0, 1.0)),
        )


def test_time_window_disables_tilt_outside_window(short_grammar: ConstraintSet) -> None:
    model = TinyDenoiser(seq_length=SHORT_LEN)
    base = per_element_blocks(short_grammar)
    # Block 0 active only at t in [0.5, 1.0], Block 1 active only at t in [0.0, 0.4].
    prog = BlockStructure(
        blocks=base.blocks,
        name="staggered",
        abort="block",
        w_refs=(0.9, 0.85),
        time_windows=((0.5, 1.0), (0.0, 0.4)),
    ).validate(short_grammar)

    _, diag = sample_block_dfm(
        model,
        64,
        short_grammar,
        prog,
        num_steps=10,
        batch_size=64,
        seed=0,
        return_diagnostics=True,
    )
    w = np.asarray(diag.mean_w_per_block)  # (10, 2) at t = 0.0, 0.1, ..., 0.9
    # Block 0 must have zero tilt for steps 0..4 (t = 0.0..0.4)
    assert np.allclose(w[:5, 0], 0.0)
    assert w[5, 0] > 0.0
    # Block 1 must have zero tilt for steps 5..9 (t = 0.5..0.9)
    assert w[0, 1] > 0.0
    assert np.allclose(w[5:, 1], 0.0)


def test_mask_survival_preserved_with_per_block_w_refs_and_time_windows(
    short_grammar: ConstraintSet,
) -> None:
    """Exact marginal invariant Pr(X_{k,i} = M) = 1 - t_k holds for rich adversarial programs."""
    pos = list(short_grammar.positions)
    adversarial_rich = BlockStructure(
        blocks=(tuple(pos[0::2]), tuple(pos[1::2])),
        name="adv_rich",
        abort="global",
        w_refs=(0.95, 0.2),
        time_windows=((0.25, 0.75), (0.0, 0.5)),
    ).validate(short_grammar)

    model = TinyDenoiser(seq_length=SHORT_LEN)
    num_steps, n = 8, 4096
    observed = np.zeros(num_steps, dtype=np.float64)
    for k_stop in range(num_steps):
        _, diag = sample_block_dfm(
            model,
            n,
            short_grammar,
            adversarial_rich,
            num_steps=num_steps,
            timing="shared",
            value="joint",
            policy=constant_policy(0.85),
            batch_size=n,
            seed=300 + k_stop,
            return_diagnostics=True,
        )
        observed[k_stop] = diag.mean_masked_fraction[k_stop]

    expected = 1.0 - time_grid(num_steps).numpy()[:num_steps]
    assert np.allclose(observed, expected, atol=0.02), f"{observed} vs {expected}"


def test_per_block_mismatch_and_quartile_diagnostics(short_grammar: ConstraintSet) -> None:
    model = TinyDenoiser(seq_length=SHORT_LEN)
    base = per_element_blocks(short_grammar)
    # w_ref=0 -> unguided -> nearly every sequence mismatches; verify attribution sums sensibly.
    prog = BlockStructure(
        blocks=base.blocks, name="unguided_blocks", w_refs=(0.0, 0.0)
    ).validate(short_grammar)
    _, diag = sample_block_dfm(
        model,
        256,
        short_grammar,
        prog,
        num_steps=8,
        batch_size=256,
        seed=42,
        return_diagnostics=True,
    )
    d = diag.to_dict()
    assert len(d["first_mismatch_block_fraction"]) == 2
    assert len(d["mismatch_quartile_fractions"]) == 4
    # Sum of quartiles equals ever_mismatched_fraction.
    assert sum(d["mismatch_quartile_fractions"]) == pytest.approx(
        d["ever_mismatched_fraction"], abs=1e-9
    )
    # Sum of block first-mismatch fractions >= ever_mismatched_fraction (ties can credit both).
    assert sum(d["first_mismatch_block_fraction"]) >= d["ever_mismatched_fraction"] - 1e-9


# --- closed_loop utilities --------------------------------------------------------


def test_decode_kmer_and_spanning_deviations(short_grammar: ConstraintSet) -> None:
    assert decode_kmer_index(0, 4) == "AAAA"
    assert decode_kmer_index(NUM_BASES**4 - 1, 4) == "TTTT"

    rng = np.random.default_rng(0)
    ref = rng.integers(0, NUM_BASES, size=(128, SHORT_LEN), dtype=np.int8)
    gen = ref.copy()
    # Stamp GATA at positions 14..17 so GATA becomes heavily over-represented.
    gen[:, 14:18] = np.array([2, 0, 3, 0], dtype=np.int8)
    dev = top_deviating_spanning_kmers(gen, ref, short_grammar, k=4, top_n=3)
    assert len(dev["over_represented"]) == 3
    assert dev["over_represented"][0]["kmer"] == "GATA"
    assert dev["over_represented"][0]["delta"] > 0.0


def test_fidelity_guards_pareto_and_selection() -> None:
    guards = FidelityGuards(unguided_outside_4mer_jsd=0.002, overwrite_fbd=1.20)

    records = {
        "high_hit_bad_fbd": {
            "hit_rate_mean": 0.90,
            "spanning_4mer_jsd": 0.18,
            "outside_4mer_jsd": 0.002,
            "fbd_mean": 1.65,
            **guards.check(
                {"outside_kmer_jsd_mean": {"4": 0.002}, "fbd_mean": 1.65}
            ),
            "program": {"blocks": [[0]], "name": "high_hit_bad_fbd", "abort": "block"},
        },
        "good_elig": {
            "hit_rate_mean": 0.78,
            "spanning_4mer_jsd": 0.12,
            "outside_4mer_jsd": 0.002,
            "fbd_mean": 1.05,
            **guards.check(
                {"outside_kmer_jsd_mean": {"4": 0.002}, "fbd_mean": 1.05}
            ),
            "program": {"blocks": [[0]], "name": "good_elig", "abort": "global"},
        },
        "dominated_elig": {
            "hit_rate_mean": 0.65,
            "spanning_4mer_jsd": 0.15,
            "outside_4mer_jsd": 0.002,
            "fbd_mean": 1.10,
            **guards.check(
                {"outside_kmer_jsd_mean": {"4": 0.002}, "fbd_mean": 1.10}
            ),
            "program": {"blocks": [[0]], "name": "dominated_elig", "abort": "global"},
        },
    }

    assert records["high_hit_bad_fbd"]["eligible"] is False
    assert records["good_elig"]["eligible"] is True
    assert compute_pareto_frontier(records, only_eligible=True) == ["good_elig"]
    assert compute_pareto_frontier(records, only_eligible=False) == [
        "high_hit_bad_fbd",
        "good_elig",
    ]
    winner, met = select_best_program(records)
    assert winner == "good_elig"
    assert met is True


def test_load_closed_loop_candidates_records_rejections(
    tmp_path: Path, three_elem: ConstraintSet
) -> None:
    payload = {
        "model": "test-llm",
        "round": 1,
        "candidates": [
            {
                "name": "valid_rich",
                "blocks": [[40, 41, 42, 43], [92, 93, 94], [104, 105, 106, 107]],
                "abort": "global",
                "w_refs": [0.9, 0.88, 0.92],
                "time_windows": [[0.0, 1.0], [0.05, 1.0], [0.0, 0.95]],
                "rationale": "ok",
            },
            {
                "name": "bad_w_ref",
                "blocks": [[40, 41, 42, 43], [92, 93, 94], [104, 105, 106, 107]],
                "abort": "global",
                "w_refs": [0.9, 1.5, 0.9],
            },
            {
                "name": "bad_partition",
                "blocks": [[40, 41, 42, 43], [92, 93, 94]],
                "abort": "global",
            },
        ],
    }
    p = tmp_path / "r1.json"
    p.write_text(json.dumps(payload), encoding="utf-8")

    accepted, meta = load_closed_loop_candidates(p, three_elem, budget=3)
    assert len(accepted) == 1
    assert accepted[0].name == "valid_rich"
    assert meta["num_submitted"] == 3
    assert meta["num_valid"] == 1
    assert meta["num_rejected"] == 2


def test_build_closed_loop_prompt_includes_prior_round_diagnostics(
    three_elem: ConstraintSet,
) -> None:
    guards = FidelityGuards(unguided_outside_4mer_jsd=0.0019, overwrite_fbd=1.15)
    baselines = {
        "per_element": {
            "hit_rate_mean": 0.68,
            "spanning_4mer_jsd": 0.19,
            "outside_4mer_jsd": 0.0015,
            "fbd_mean": 1.45,
            "eligible": False,
            "fbd_margin_vs_overwrite": -0.30,
            "program": per_element_blocks(three_elem).to_dict(),
        }
    }
    round1_hist = [
        {
            "round": 1,
            "results": {
                "r1_cand0": {
                    "hit_rate_mean": 0.74,
                    "spanning_4mer_jsd": 0.13,
                    "outside_4mer_jsd": 0.0015,
                    "fbd_mean": 1.02,
                    "eligible": True,
                    "fbd_margin_vs_overwrite": 0.13,
                    "first_mismatch_per_block": [0.11, 0.05, 0.10],
                    "program": per_element_blocks(three_elem).to_dict(),
                }
            },
            "rejected": [],
        }
    ]
    prompt = build_closed_loop_prompt(
        three_elem,
        guards,
        baselines,
        round_idx=2,
        num_candidates=3,
        total_rounds=3,
        round_history=round1_hist,
    )
    assert "ROUND 2 OF 3" in prompt
    assert "r1_cand0" in prompt
    assert "first_mismatch_per_block" in prompt
    assert "Cumulative Progress Summary" in prompt


def test_propose_search_round_returns_valid_unique_programs(
    three_elem: ConstraintSet,
) -> None:
    evaluated = {
        "per_element": {
            "hit_rate_mean": 0.68,
            "spanning_4mer_jsd": 0.19,
            "outside_4mer_jsd": 0.0015,
            "fbd_mean": 1.45,
            "eligible": False,
            "fbd_margin_vs_overwrite": -0.30,
            "first_mismatch_per_block": [0.12, 0.08, 0.15],
            "program": per_element_blocks(three_elem).to_dict(),
        }
    }
    r1 = propose_search_round(three_elem, evaluated, round_idx=1, num_candidates=3, seed=0)
    assert len(r1) == 3
    for s in r1:
        s.validate(three_elem)
        evaluated[s.name] = {
            "hit_rate_mean": 0.72,
            "spanning_4mer_jsd": 0.14,
            "outside_4mer_jsd": 0.0015,
            "fbd_mean": 1.05,
            "eligible": True,
            "fbd_margin_vs_overwrite": 0.10,
            "first_mismatch_per_block": [0.1 / s.num_blocks] * s.num_blocks,
            "program": s.to_dict(),
        }
    r2 = propose_search_round(three_elem, evaluated, round_idx=2, num_candidates=3, seed=0)
    assert len(r2) == 3
    for s in r2:
        s.validate(three_elem)


def test_extract_mechanistic_diagnostics_smoke(short_grammar: ConstraintSet) -> None:
    model = TinyDenoiser(seq_length=SHORT_LEN)
    prog = per_element_blocks(short_grammar)
    rng = np.random.default_rng(7)
    ref = rng.integers(0, NUM_BASES, size=(64, SHORT_LEN), dtype=np.int8)

    from dfm.block_experiment import run_structure_seeds

    res = run_structure_seeds(
        "blocks",
        model,
        short_grammar,
        ref,
        structure=prog,
        num_samples=32,
        num_steps=8,
        batch_size=32,
        seeds=(0, 1),
        w_ref=0.85,
        device="cpu",
        num_pairs=500,
        return_sequences=True,
    )
    guards = FidelityGuards(unguided_outside_4mer_jsd=0.05, overwrite_fbd=None)
    diag = extract_mechanistic_diagnostics(
        res,
        short_grammar,
        guards,
        reference=ref,
        sequences_by_seed=res["sequences_by_seed"],
    )
    assert "mismatch_by_t_quartile" in diag
    assert "first_mismatch_per_block" in diag
    assert "mean_w_early_per_block" in diag
    assert "spanning_4mer_deviations" in diag
    assert diag["program"]["name"] == "per_element"
