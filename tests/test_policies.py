from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from dfm.alphabet import NUM_BASES
from dfm.experiment import (
    format_summary_markdown,
    paired_bootstrap_diff_ci,
    run_method_seeds,
)
from dfm.metrics import uniform_random_sequences
from dfm.motif import MotifSpec, motif_hit_rates
from dfm.policies import (
    DEFAULT_MAX_AST_NODES,
    MOTIF_SOURCE_EXCERPTS,
    ExpressionPolicy,
    PolicyValidationError,
    build_llm_prompt,
    constant_candidates,
    hand_written_candidates,
    load_llm_candidates,
    select_best_policy,
    simple_searched_candidates,
)


class _FastDummyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        return torch.zeros((x.shape[0], x.shape[1], NUM_BASES), device=x.device)


def test_expression_policy_eval_clamping_and_safe_ops():
    pol = ExpressionPolicy("1.0 if (m1 > 0 and m2 > 0) else clip(2.0 * t, 0.0, 0.5)")
    m1 = torch.tensor([2, 0, 1], dtype=torch.long)
    m2 = torch.tensor([3, 2, 0], dtype=torch.long)
    r = torch.tensor([1e-3, 1e-2, 1e-2], dtype=torch.float64)

    out = pol(0.4, m1, m2, r)
    assert out.shape == (3,)
    assert torch.allclose(out, torch.tensor([1.0, 0.5, 0.5], dtype=torch.float64))

    # Safe division by zero and clamping to [0, 1]
    div_pol = ExpressionPolicy("1.0 / r")
    div_out = div_pol(0.5, m1, m2, torch.tensor([0.0, 2.0, -5.0], dtype=torch.float64))
    assert torch.isfinite(div_out).all()
    assert ((div_out >= 0.0) & (div_out <= 1.0)).all()


@pytest.mark.parametrize(
    "bad_expr",
    [
        "",
        "__import__('os').system('echo hi')",
        "t.__class__",
        "x + 1",  # unknown variable
        "eval('0.5')",
        "(lambda z: z)(t)",
        "clip(t, 0.0, max=1.0)",  # kwargs not allowed
        "'string'",
        " + ".join(["t"] * 30),  # exceeds AST node limit
    ],
)
def test_expression_policy_rejects_unsafe_or_oversized_expressions(bad_expr: str):
    with pytest.raises(PolicyValidationError):
        ExpressionPolicy(bad_expr, max_ast_nodes=DEFAULT_MAX_AST_NODES)


def test_equal_budget_candidate_families_compile_and_return_unit_interval():
    budget = 8
    m1 = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    m2 = torch.tensor([4, 2, 2, 0], dtype=torch.long)
    r = torch.tensor([1e-4, 5e-3, 1e-2, 0.0], dtype=torch.float64)

    families = [
        constant_candidates(budget),
        hand_written_candidates(budget),
        simple_searched_candidates(budget, seed=0),
    ]
    for specs in families:
        assert len(specs) == budget
        for spec in specs:
            pol = spec.compile(max_ast_nodes=DEFAULT_MAX_AST_NODES)
            assert pol.ast_nodes <= DEFAULT_MAX_AST_NODES
            out = pol(0.35, m1, m2, r)
            assert out.shape == (4,)
            assert torch.isfinite(out).all()
            assert ((out >= 0.0) & (out <= 1.0)).all()


def test_llm_prompt_and_budgeted_loader(tmp_path: Path):
    spec = MotifSpec()
    summary = {"unguided": {"hit_rate_mean": 0.001}}

    p_with = build_llm_prompt(spec, summary, include_excerpts=True, num_candidates=4)
    p_without = build_llm_prompt(spec, summary, include_excerpts=False, num_candidates=4)
    assert MOTIF_SOURCE_EXCERPTS in p_with
    assert MOTIF_SOURCE_EXCERPTS not in p_without

    # 3 submitted against budget=3: 2 valid, 1 invalid -> rejected counts against budget
    payload = {
        "model": "test-llm",
        "include_excerpts": True,
        "candidates": [
            {"name": "llm_0", "expr": "0.9 if (m1 > 0 and m2 > 0) else 0.2"},
            {"name": "llm_bad", "expr": "__import__('os')"},
            {"name": "llm_1", "expr": "clip(1.0 - t, 0.1, 0.9)"},
            {"name": "llm_over_budget", "expr": "0.5"},
        ],
    }
    json_path = tmp_path / "llm_batch.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    valid, rejected, meta = load_llm_candidates(json_path, budget=3)
    assert len(valid) == 2
    assert len(rejected) == 1
    assert meta["num_submitted"] == 3
    assert meta["num_valid"] == 2
    assert meta["num_rejected"] == 1


def test_select_best_policy_enforces_tolerances():
    unguided = {
        "outside_kmer_jsd_mean": {"4": 0.002},
        "diversity_mean": 0.750,
    }
    candidates = [
        {
            "name": "high_hit_but_drifted",
            "family": "test",
            "expr": "1.0",
            "summary": {
                "hit_rate_mean": 0.95,
                "outside_kmer_jsd_mean": {"4": 0.020},  # +0.018 > 0.005 -> infeasible!
                "spanning_kmer_jsd_mean": {"4": 0.05},
                "diversity_mean": 0.745,
                "fbd_mean": 0.60,
            },
        },
        {
            "name": "feasible_winner",
            "family": "test",
            "expr": "0.7",
            "summary": {
                "hit_rate_mean": 0.80,
                "outside_kmer_jsd_mean": {"4": 0.003},  # +0.001 <= 0.005 -> feasible
                "spanning_kmer_jsd_mean": {"4": 0.03},
                "diversity_mean": 0.745,
                "fbd_mean": 0.45,
            },
        },
    ]
    sel = select_best_policy(
        candidates,
        unguided,
        max_outside_jsd_delta=0.005,
        max_diversity_drop=0.02,
    )
    assert sel["any_feasible"] is True
    assert sel["num_feasible"] == 1
    assert sel["winner"]["name"] == "feasible_winner"


def test_run_method_seeds_bootstrap_and_markdown_smoke():
    spec = MotifSpec(half1="CG", half2="AT", spacer=2, start=6, seq_length=24)
    model = _FastDummyDenoiser()
    ref = uniform_random_sequences(32, spec.seq_length, rng=np.random.default_rng(0))

    ung = run_method_seeds(
        "unguided",
        model,
        spec,
        ref,
        num_samples=16,
        num_steps=8,
        batch_size=16,
        seeds=(0, 1),
        kmer_sizes=(3, 4),
        num_pairs=100,
        return_sequences=True,
    )
    precomp = {
        int(r["seed"]): (ung["sequences_by_seed"][int(r["seed"])], 0.01)
        for r in ung["per_run"]
    }
    ow = run_method_seeds(
        "overwrite",
        model,
        spec,
        ref,
        num_samples=16,
        num_steps=8,
        batch_size=16,
        seeds=(0, 1),
        kmer_sizes=(3, 4),
        num_pairs=100,
        precomputed_unguided=precomp,
        return_sequences=True,
    )
    pol = ExpressionPolicy("0.8 if (m1 > 0 and m2 > 0) else 0.2")
    jj = run_method_seeds(
        "motif_dfm",
        model,
        spec,
        ref,
        num_samples=16,
        num_steps=8,
        batch_size=16,
        seeds=(0, 1),
        gamma=50.0,
        timing="shared",
        value="joint",
        policy=pol,
        kmer_sizes=(3, 4),
        num_pairs=100,
    )

    assert math.isclose(ow["summary"]["hit_rate_mean"], 1.0)
    assert ow["summary"]["outside_kmer_jsd_mean"]["4"] == ung["summary"]["outside_kmer_jsd_mean"]["4"]
    assert "ever_mismatched_mean" in jj["summary"]

    ci = paired_bootstrap_diff_ci(
        ow["sequences_by_seed"][0],
        ung["sequences_by_seed"][0],
        lambda s: motif_hit_rates(s, spec)["hit_rate"],
        paired=True,
        num_resamples=50,
    )
    assert ci["ci_low"] <= ci["diff"] <= ci["ci_high"]

    md = format_summary_markdown([("Unguided", ung["summary"]), ("Overwrite", ow["summary"])])
    assert "| Unguided |" in md and "| Overwrite |" in md
