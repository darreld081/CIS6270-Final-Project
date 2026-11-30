from __future__ import annotations

import itertools
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from dfm.alphabet import MASK_ID, NUM_BASES
from dfm.guided_sampler import (_motif_step_update, constant_policy,
                                exact_motif_step_kernel, sample_motif_dfm)
from dfm.motif import MotifSpec
from dfm.policies import (AdaptiveExpressionPolicy, PolicyValidationError,
                          adaptive_constant_candidates, adaptive_hand_written_candidates,
                          adaptive_searched_candidates, build_llm_prompt, load_llm_candidates)


class CountingDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.calls = 0

    def forward(self, x, t):
        self.calls += 1
        return torch.zeros((*x.shape, 4), device=x.device)


def state():
    return {"t": torch.tensor([0.2, 0.7]), "m1": torch.tensor([3, 0]),
            "m2": torch.tensor([4, 1]), "r": torch.tensor([0.000061, 0.25]),
            "q": torch.tensor([0.25, 0.25]), "w": torch.tensor([0.55, 0.999]),
            "entropy": torch.tensor([1.0, 1.0]), "p_min": torch.tensor([0.25, 0.25])}


def test_two_outputs_have_independent_bounds_and_safe_grammar():
    policy = AdaptiveExpressionPolicy("2.0", "1000 * t", gamma_max=500)
    rho, gamma = policy(state())
    assert torch.equal(rho, torch.ones(2, dtype=torch.float64))
    assert torch.allclose(gamma, torch.tensor([200.0, 500.0], dtype=torch.float64))
    for expr, gamma_expr in [("bad_name", "100"), ("0", "__import__('os')"),
                             ("0", " + ".join(["t"] * 30))]:
        with pytest.raises(PolicyValidationError):
            AdaptiveExpressionPolicy(expr, gamma_expr)
    with pytest.raises(PolicyValidationError):
        AdaptiveExpressionPolicy("0", "10", gamma_max=float("inf"))


def test_constant_controller_matches_legacy_samples_without_extra_model_calls():
    spec = MotifSpec(half1="CTG", half2="GATA", spacer=2, start=3, seq_length=24)
    model = CountingDenoiser()
    kwargs = dict(num_samples=65, spec=spec, num_steps=8, gamma=60, batch_size=32, seed=42)
    legacy = sample_motif_dfm(model, policy=constant_policy(0.4), **kwargs)
    assert model.calls == 24
    model.calls = 0
    adaptive, diag = sample_motif_dfm(model, control_policy=AdaptiveExpressionPolicy("0.4", "60"),
                                      return_diagnostics=True, **kwargs)
    assert model.calls == 24
    np.testing.assert_array_equal(adaptive, legacy)
    assert all(g == pytest.approx(60) for g, eligible in
               zip(diag.mean_gamma_eligible, diag.guidance_eligible_fraction) if eligible)
    assert set(diag.control_feature_means) == {"r", "q", "w", "entropy", "p_min"}


def test_confidence_features_use_nominal_gamma_and_fallback_is_preserved():
    spec = MotifSpec(half1="C", half2="G", spacer=1, start=1, seq_length=6)
    x = torch.full((3, 6), MASK_ID, dtype=torch.long)
    x[0, 1] = 0  # irreversible mismatch
    x[1, 1] = 1  # one remaining motif site
    _, info = _motif_step_update(x, torch.full((3, 6, 4), 0.25), 0.5, 0.2, False,
        torch.tensor(spec.positions), torch.tensor([0]), torch.tensor([1]),
        torch.tensor(spec.target_ids, dtype=torch.long), 10, "shared", "joint", constant_policy(0),
        torch.Generator().manual_seed(1),
        control_policy=AdaptiveExpressionPolicy("1", "5 if m1 == 0 else 50", gamma_max=50), gamma_max=50)
    assert info["rho"].tolist() == [0, 0, 1]
    assert info["effective_gamma"].tolist() == [5, 5, 50]
    assert info["feature_q"].tolist() == pytest.approx([0, 0.25, 0.25])
    assert info["feature_p_min"].tolist() == pytest.approx([0, 0.25, 0.25])
    assert info["feature_entropy"].tolist() == pytest.approx([0, 1, 1])
    assert info["feature_w"].tolist() == pytest.approx([0, 2.5 / 3.5, 0.625 / 1.625])


@pytest.mark.parametrize("sites", [2, 3])
@pytest.mark.parametrize("timing", ["independent", "shared"])
@pytest.mark.parametrize("value", ["independent", "joint"])
def test_adaptive_exact_kernel_preserves_normalization_and_site_marginals(sites, timing, value):
    p = np.full((sites, 4), 0.25)
    target = np.arange(sites)
    policy = AdaptiveExpressionPolicy("0.7 if entropy > 0.9 else 0.1", "80 if q > 0.2 else 10")
    d = 0.03
    kernel = exact_motif_step_kernel(p, target, visible_match=True, gamma=20, rho=0,
        d_k=d, timing=timing, value=value, control_policy=policy, t_k=0.4, masked_half1=1)
    assert sum(kernel.values()) == pytest.approx(1.0)
    assert min(kernel.values()) >= 0
    r = 0.25 ** sites
    w = 80 * r / (1 + 80 * r)
    for i in range(sites):
        assert sum(prob for state, prob in kernel.items() if state[i] == MASK_ID) == pytest.approx(1 - d)
        for a in range(4):
            expected = d * ((1 - w) * 0.25 + (w if a == target[i] else 0))
            assert sum(prob for state, prob in kernel.items() if state[i] == a) == pytest.approx(expected)


def test_live_adaptive_transition_matches_exact_enumeration():
    model = CountingDenoiser()
    spec = MotifSpec(half1="C", half2="G", spacer=1, start=1, seq_length=6)
    policy = AdaptiveExpressionPolicy("0.6 * entropy", "50 if p_min < 0.3 else 10")
    count = 20000
    x = torch.full((count, 6), MASK_ID, dtype=torch.long)
    next_x, _ = _motif_step_update(x, torch.full((count, 6, 4), 0.25), 0.25, 0.2, False,
        torch.tensor(spec.positions), torch.tensor([0]), torch.tensor([1]),
        torch.tensor(spec.target_ids, dtype=torch.long), 20, "shared", "joint", constant_policy(0),
        torch.Generator().manual_seed(7), control_policy=policy)
    exact = exact_motif_step_kernel(np.full((2, 4), 0.25), np.array(spec.target_ids),
        visible_match=True, gamma=20, rho=0, d_k=0.2, timing="shared", value="joint",
        control_policy=policy, t_k=0.25, masked_half1=1)
    samples = next_x[:, spec.positions].numpy()
    for state in itertools.product(range(5), repeat=2):
        probability = exact.get(state, 0)
        observed = np.all(samples == state, axis=1).mean()
        tolerance = max(0.004, 5 * math.sqrt(probability * (1 - probability) / count))
        assert abs(observed - probability) < tolerance
    assert model.calls == 0  # transition controls use existing probabilities only


def test_singleton_and_mismatch_kernels_with_adaptive_gamma():
    policy = AdaptiveExpressionPolicy("1", "100")
    kwargs = dict(d_k=0.2, timing="shared", value="joint")
    adaptive = exact_motif_step_kernel(np.full((1, 4), 0.25), np.array([1]),
        visible_match=True, gamma=20, rho=0, control_policy=policy, masked_half1=0, **kwargs)
    legacy = exact_motif_step_kernel(np.full((1, 4), 0.25), np.array([1]),
        visible_match=True, gamma=100, rho=0, **kwargs)
    assert adaptive == legacy
    adaptive = exact_motif_step_kernel(np.full((2, 4), 0.25), np.array([1, 2]),
        visible_match=False, gamma=20, rho=0, control_policy=policy, masked_half1=1, **kwargs)
    unguided = exact_motif_step_kernel(np.full((2, 4), 0.25), np.array([1, 2]),
        visible_match=False, gamma=0, rho=0, **kwargs)
    assert adaptive == unguided


def test_state_dependent_guidance_preserves_trajectory_mask_survival():
    spec = MotifSpec(half1="CTG", half2="GATA", spacer=3, start=2, seq_length=24)
    policy = AdaptiveExpressionPolicy("0.8 if t < 0.5 else 0.1", "40 if entropy > 0.8 and t < 0.5 else 400")
    model = CountingDenoiser()
    _, diag = sample_motif_dfm(model, 1800, spec, num_steps=12, gamma=100,
                               control_policy=policy, seed=4, return_diagnostics=True)
    assert model.calls == 12
    for k in range(12):
        assert abs(diag.mean_masked_fraction[k] - (1 - k / 12)) < 0.02


def test_all_competing_families_have_same_control_limits():
    for generator in (adaptive_constant_candidates, adaptive_hand_written_candidates, adaptive_searched_candidates):
        specs = generator(8, gamma=100, gamma_max=1000)
        assert len(specs) == 8
        for spec in specs:
            policy = spec.compile(gamma_max=1000)
            assert policy.rho_policy.ast_nodes <= 40 and policy.gamma_policy.ast_nodes <= 40
            rho, gamma = policy(state())
            assert ((rho >= 0) & (rho <= 1)).all()
            assert ((gamma >= 0) & (gamma <= 1000)).all()
    at_cap = adaptive_constant_candidates(8, gamma=1000, gamma_max=1000)
    assert len({(p.expr, p.gamma_expr) for p in at_cap}) == 8


@pytest.mark.parametrize("bad_gamma", [None, {"not": "an expression"}])
def test_loader_deduplicates_the_pair_not_rho_alone(tmp_path, bad_gamma):
    payload = {"model": "test fixture", "policy_controls": "rho_gamma", "prompt_sha256": "hash",
        "candidates": [{"name": "a", "expr": "0.0", "gamma_expr": "20.0"},
                       {"name": "b", "expr": "0.0", "gamma_expr": "40"},
                       {"name": "duplicate", "expr": " 0.00 ", "gamma_expr": " 20.00 "},
                       {"name": "bad", "expr": "0.1", "gamma_expr": bad_gamma}]}
    path = tmp_path / "response.json"
    path.write_text(json.dumps(payload))
    valid, rejected, meta = load_llm_candidates(path, budget=4, expected_count=4,
        expected_prompt_sha256="hash", policy_controls="rho_gamma")
    assert [p.name for p in valid] == ["a", "b"]
    assert len(rejected) == 2 and meta["num_submitted"] == 4
    with pytest.raises(ValueError, match="policy_controls"):
        load_llm_candidates(path)
    prompt = build_llm_prompt(MotifSpec(), {}, gamma=20, num_steps=16,
                              policy_controls="rho_gamma", gamma_max=1000)
    assert '"gamma_expr"' in prompt and "FROZEN nominal gamma" in prompt and "entropy" in prompt


def test_ambiguous_controls_and_bad_shapes_are_rejected():
    model = CountingDenoiser()
    spec = MotifSpec(half1="C", half2="G", spacer=1, start=1, seq_length=6)
    with pytest.raises(ValueError, match="either"):
        sample_motif_dfm(model, 2, spec, policy=constant_policy(0),
                         control_policy=AdaptiveExpressionPolicy("0", "10"))
    with pytest.raises(ValueError, match="shape"):
        sample_motif_dfm(model, 2, spec, num_steps=1,
                         control_policy=lambda state: (0.0, torch.zeros((2, 1))))


def test_frozen_adaptive_policy_is_loaded_and_dispatched_by_final_evaluator(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / "scripts/run_policy_and_eval.py"
    spec = importlib.util.spec_from_file_location("final_evaluator", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    policy = AdaptiveExpressionPolicy("0.1", "20000 * (0.5 + t)", name="frozen", family="llm")
    calls = []
    def fake_run(method, model, motif, reference, **kwargs):
        calls.append(kwargs)
        result = {"summary": {}, "per_run": [{"seed": seed, "ms_per_seq": 1.0} for seed in kwargs["seeds"]]}
        if kwargs.get("return_sequences"):
            result["sequences_by_seed"] = {seed: np.zeros((8, motif.seq_length), dtype=np.int8) for seed in kwargs["seeds"]}
        return result
    monkeypatch.setattr(script, "run_method_seeds", fake_run)
    motif = MotifSpec(half1="C", half2="G", spacer=1, start=1, seq_length=6)
    reference = np.zeros((8, 6), dtype=np.int8)
    script._eval_suite_for_spec(None, None, motif, reference, reference, num_samples=8,
        num_steps=2, batch_size=8, seeds=[0, 1], gamma=20000, policies={"llm": policy}, device="cpu")
    assert calls[-1]["control_policy"] is policy
    assert calls[-1]["policy"] is None
    assert calls[-1]["gamma_max"] == 250000
    frozen = tmp_path / "selected.json"
    frozen.write_text(json.dumps({"gamma": 20000, "gamma_max": 250000, "policy_controls": "rho_gamma",
                                  "winners": {"llm": policy.to_dict()}}))
    args = SimpleNamespace(checkpoints=None, checkpoint="unused", selected_policies=frozen,
        gamma=5000, max_ast_nodes=40)
    with pytest.raises(ValueError, match="frozen nominal"):
        script._run_final_evaluation(args)
    captured = []
    monkeypatch.setattr(script, "load_experiment_assets", lambda **kw: (None, None,
        {"test": reference, "train": reference}, {}, "cpu"))
    def fake_suite(*args, **kwargs):
        captured.append(kwargs["policies"]["llm"])
        return {}
    monkeypatch.setattr(script, "_eval_suite_for_spec", fake_suite)
    args = SimpleNamespace(checkpoints=None, checkpoint=tmp_path / "unused.ckpt", selected_policies=frozen,
        gamma=20000, max_ast_nodes=40, raw_dir=tmp_path, fbd_checkpoint=tmp_path / "unused.pt",
        device="cpu", steps=2, second_steps=None, held_out_motifs=False,
        num_samples=8, batch_size=8, seeds=[0, 1], out_dir=tmp_path)
    script._run_final_evaluation(args)
    assert isinstance(captured[0], AdaptiveExpressionPolicy)
    result = json.loads((tmp_path / "final_results.json").read_text())
    assert result["config"]["policies"]["llm"]["gamma_expr"] == policy.gamma_expr
