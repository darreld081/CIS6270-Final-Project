from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from dfm.alphabet import MASK_ID, NUM_BASES, SEQ_LENGTH
from dfm.guided_sampler import (
    _motif_step_update,
    apply_overwrite,
    constant_policy,
    exact_motif_step_kernel,
    sample_clamp,
    sample_independent_guidance,
    sample_motif_dfm,
)
from dfm.metrics import uniform_random_sequences
from dfm.module import MaskedDFM
from dfm.motif import (
    MotifSpec,
    default_tal1_motif,
    motif_hit_rates,
    outside_motif_kmer_jsd,
)
from dfm.path import time_grid

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CKPT = REPO_ROOT / "checkpoints" / "base_dfm_20261127_020259.ckpt"


class _BiasedDummyDenoiser(nn.Module):
    """Constant-logit denoiser with controllable base distribution."""

    def __init__(self, logits: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)):
        super().__init__()
        self.register_buffer("base_logits", torch.tensor(logits, dtype=torch.float32))
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        return self.base_logits.view(1, 1, NUM_BASES).expand(x.shape[0], x.shape[1], NUM_BASES)


@pytest.mark.parametrize("num_sites", [2, 3])
@pytest.mark.parametrize("timing", ["independent", "shared"])
@pytest.mark.parametrize("value", ["independent", "joint", "common"])
def test_exact_kernel_normalization_marginals_and_first_order_rates(
    num_sites: int, timing: str, value: str
):
    """Appendices A.2/A.9: enumerate all timing/value kernels for |B| in {2, 3}."""
    rng = np.random.default_rng(10 + num_sites)
    p = rng.dirichlet([2.0, 2.0, 2.0, 2.0], size=num_sites)
    tgt = np.arange(num_sites, dtype=np.int64) % NUM_BASES
    gamma = 25.0
    rho = 0.65
    t_val = 0.4
    lam_t = 1.0 / (1.0 - t_val)
    dt = 1e-4
    d_k = lam_t * dt

    kernel = exact_motif_step_kernel(
        p,
        tgt,
        visible_match=True,
        gamma=gamma,
        rho=rho,
        d_k=d_k,
        timing=timing,
        value=value,
    )

    # 1. Valid normalized probability distribution
    assert all(prob >= -1e-15 for prob in kernel.values())
    assert math.isclose(sum(kernel.values()), 1.0, abs_tol=1e-12)

    # 2. Exact per-site mask survival (1 - d_k) and base marginal d_k * Q_i(a)
    r = float(np.prod([p[i, tgt[i]] for i in range(num_sites)]))
    w = (gamma * r) / (1.0 + gamma * r)
    q_marg = (1.0 - w) * p
    for i in range(num_sites):
        q_marg[i, tgt[i]] += w

    for i in range(num_sites):
        p_mask_i = sum(prob for state, prob in kernel.items() if state[i] == MASK_ID)
        assert math.isclose(p_mask_i, 1.0 - d_k, abs_tol=1e-12)
        for a in range(NUM_BASES):
            p_a_i = sum(prob for state, prob in kernel.items() if state[i] == a)
            assert math.isclose(p_a_i, d_k * q_marg[i, a], abs_tol=1e-12)

    # 3. First-order transition rates match Equations (5)-(6)
    eff_rho = rho if timing == "shared" else 0.0
    for i in range(num_sites):
        for a in range(NUM_BASES):
            state = tuple(a if j == i else MASK_ID for j in range(num_sites))
            expected_rate = (1.0 - eff_rho) * lam_t * q_marg[i, a]
            assert math.isclose(kernel[state] / dt, expected_rate, abs_tol=2e-3)

    tgt_tuple = tuple(int(x) for x in tgt)
    if value == "joint":
        q_block_tgt = (1.0 - w) * r + w
    elif value == "common":
        q_block_tgt = min(q_marg[i, tgt[i]] for i in range(num_sites))
    else:
        q_block_tgt = float(np.prod([q_marg[i, tgt[i]] for i in range(num_sites)]))

    expected_joint_rate = eff_rho * lam_t * q_block_tgt
    assert math.isclose(kernel[tgt_tuple] / dt, expected_joint_rate, abs_tol=2e-3)


def test_single_remaining_motif_site_forces_rho_zero_and_preserves_rate():
    """Rate-accounting fix: when |B| = 1, rho must be 0 so rate stays lambda_t Q_i."""
    p = np.array([[0.15, 0.35, 0.25, 0.25]], dtype=np.float64)
    tgt = np.array([1], dtype=np.int64)
    gamma = 10.0
    d_k = 0.2

    k_shared = exact_motif_step_kernel(
        p, tgt, visible_match=True, gamma=gamma, rho=0.9, d_k=d_k, timing="shared", value="joint"
    )
    k_ind = exact_motif_step_kernel(
        p, tgt, visible_match=True, gamma=gamma, rho=0.0, d_k=d_k, timing="independent", value="independent"
    )
    for state in k_ind:
        assert math.isclose(k_shared[state], k_ind[state], abs_tol=1e-12)
    assert math.isclose(k_shared[(MASK_ID,)], 1.0 - d_k, abs_tol=1e-12)

    # Also verify live PyTorch _motif_step_update forces rho = 0 when |B| = 1
    spec = MotifSpec(half1="CG", half2="AT", spacer=1, start=1, seq_length=8)
    # positions: (1, 2, 4, 5), target: C=1, G=2, A=0, T=3
    bs = 64
    x = torch.full((bs, spec.seq_length), MASK_ID, dtype=torch.long)
    # Reveal 3 of 4 motif positions correctly; leave only position 5 masked (|B| = 1)
    x[:, 1] = 1
    x[:, 2] = 2
    x[:, 4] = 0
    probs = torch.full((bs, spec.seq_length, NUM_BASES), 0.25, dtype=torch.float32)

    _, info = _motif_step_update(
        x=x,
        probs=probs,
        t_k=0.5,
        d_k=0.2,
        is_final_step=False,
        motif_pos=torch.tensor(spec.positions),
        half1_local=torch.tensor([0, 1]),
        half2_local=torch.tensor([2, 3]),
        target_ids=torch.tensor(spec.target_ids, dtype=torch.long),
        gamma=50.0,
        timing="shared",
        value="joint",
        policy=constant_policy(0.95),
        generator=torch.Generator().manual_seed(0),
    )
    assert not info["eligible_joint"].any()
    assert (info["rho"] == 0.0).all()
    assert not info["use_shared"].any()


def test_irreversible_mismatch_and_edge_cases():
    """Verify r = w = 0 on mismatch, rho = 0/1, gamma = 0, and final step d_k = 1."""
    p = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]], dtype=np.float64)
    tgt = np.array([0, 1], dtype=np.int64)

    # 1. Irreversible mismatch -> reverts to unguided independent reveals (rho=0, w=0)
    k_mm = exact_motif_step_kernel(
        p, tgt, visible_match=False, gamma=1e5, rho=1.0, d_k=0.3, timing="shared", value="joint"
    )
    k_unguided = exact_motif_step_kernel(
        p, tgt, visible_match=True, gamma=0.0, rho=0.0, d_k=0.3, timing="independent", value="independent"
    )
    for state in set(k_mm) | set(k_unguided):
        assert math.isclose(k_mm.get(state, 0.0), k_unguided.get(state, 0.0), abs_tol=1e-12)

    # 2. rho = 1 with shared timing -> zero partial reveals (either 0 or all |B| revealed)
    k_rho1 = exact_motif_step_kernel(
        p, tgt, visible_match=True, gamma=20.0, rho=1.0, d_k=0.3, timing="shared", value="joint"
    )
    for state, prob in k_rho1.items():
        n_masked = sum(s == MASK_ID for s in state)
        if 0 < n_masked < 2:
            assert prob == 0.0

    # 3. Final step d_k = 1.0 -> zero probability on any state containing MASK_ID
    k_final = exact_motif_step_kernel(
        p, tgt, visible_match=True, gamma=20.0, rho=0.7, d_k=1.0, timing="shared", value="joint"
    )
    assert math.isclose(sum(k_final.values()), 1.0, abs_tol=1e-12)
    for state, prob in k_final.items():
        if MASK_ID in state:
            assert prob == 0.0


@pytest.mark.parametrize("timing", ["independent", "shared"])
@pytest.mark.parametrize("value", ["independent", "joint", "common"])
def test_pytorch_step_matches_exact_kernel_monte_carlo(timing: str, value: str):
    """Empirical transitions from _motif_step_update must match exact_motif_step_kernel."""
    spec = MotifSpec(half1="A", half2="C", spacer=1, start=1, seq_length=6)
    # 2 motif sites at indices (1, 3), targets (0, 1)
    bs = 20_000
    p0 = [0.15, 0.25, 0.35, 0.25]
    p1 = [0.30, 0.20, 0.10, 0.40]
    p_arr = np.array([p0, p1], dtype=np.float64)
    gamma = 20.0
    rho = 0.7
    d_k = 0.35

    exact = exact_motif_step_kernel(
        p_arr,
        spec.target_ids,
        visible_match=True,
        gamma=gamma,
        rho=rho,
        d_k=d_k,
        timing=timing,
        value=value,
    )

    x = torch.full((bs, spec.seq_length), MASK_ID, dtype=torch.long)
    probs = torch.full((bs, spec.seq_length, NUM_BASES), 0.25, dtype=torch.float32)
    probs[:, 1, :] = torch.tensor(p0, dtype=torch.float32)
    probs[:, 3, :] = torch.tensor(p1, dtype=torch.float32)

    x_next, _ = _motif_step_update(
        x=x,
        probs=probs,
        t_k=0.25,
        d_k=d_k,
        is_final_step=False,
        motif_pos=torch.tensor(spec.positions),
        half1_local=torch.tensor([0]),
        half2_local=torch.tensor([1]),
        target_ids=torch.tensor(spec.target_ids, dtype=torch.long),
        gamma=gamma,
        timing=timing,
        value=value,
        policy=constant_policy(rho),
        generator=torch.Generator().manual_seed(42),
    )

    next_m = x_next[:, spec.positions].numpy()
    emp_counts: dict[tuple[int, int], int] = {}
    for row in next_m:
        key = (int(row[0]), int(row[1]))
        emp_counts[key] = emp_counts.get(key, 0) + 1

    # Compare every possible state in {0..4}^2 against exact kernel (4-sigma tolerance)
    for s0, s1 in itertools.product(range(NUM_BASES + 1), repeat=2):
        expected_p = exact.get((s0, s1), 0.0)
        emp_p = emp_counts.get((s0, s1), 0) / bs
        tol = max(0.012, 4.5 * math.sqrt(max(expected_p * (1.0 - expected_p), 1e-6) / bs))
        assert abs(emp_p - expected_p) < tol, (
            f"state {(s0, s1)} mismatch for ({timing}, {value}): emp={emp_p:.4f} vs exact={expected_p:.4f}"
        )


@pytest.mark.parametrize("timing", ["independent", "shared"])
@pytest.mark.parametrize("value", ["independent", "joint", "common"])
def test_full_trajectory_mask_survival_across_all_configs(timing: str, value: str):
    """Empirical mask survival Pr(X_{k,i} = M) = 1 - t_k holds across all modes."""
    spec = MotifSpec(half1="CTG", half2="GATA", spacer=4, start=6, seq_length=24)
    model = _BiasedDummyDenoiser()
    num_steps = 16
    seqs, diag = sample_motif_dfm(
        model,
        num_samples=1500,
        spec=spec,
        num_steps=num_steps,
        gamma=100.0,
        timing=timing,
        value=value,
        policy=constant_policy(0.8 if timing == "shared" else 0.0),
        seed=7,
        return_diagnostics=True,
    )

    assert seqs.shape == (1500, spec.seq_length)
    assert seqs.dtype == np.int8
    assert (seqs >= 0).all() and (seqs < NUM_BASES).all()

    grid = time_grid(num_steps)
    for k in range(num_steps):
        expected = 1.0 - float(grid[k].item())
        assert abs(diag.mean_masked_fraction[k] - expected) < 0.02
        assert abs(diag.motif_masked_fraction[k] - expected) < 0.035


def test_joint_draw_dominance_and_analytical_hit_rate_on_dummy_denoiser():
    """Appendix A.2: joint Q_B strictly beats independent Q_i on multi-site steps.

    On a static uniform denoiser (p = 0.25, |B| = 4, gamma = 200), a one-shot
    joint draw completes the motif with exact probability
    w + (1 - w) * r = (1 + gamma) * r / (1 + gamma * r) = 201 / 456 ~= 0.4408,
    whereas independent marginal draws in one step achieve only
    (w + (1 - w) * 0.25)^4 ~= 0.1124.
    """
    spec = MotifSpec(half1="CG", half2="AT", spacer=2, start=2, seq_length=12)
    model = _BiasedDummyDenoiser()
    gamma = 200.0
    r4 = 0.25**4
    expected_joint = (1.0 + gamma) * r4 / (1.0 + gamma * r4)
    w4 = (gamma * r4) / (1.0 + gamma * r4)
    expected_ind_1step = (w4 + (1.0 - w4) * 0.25) ** 4

    # 1-step (exact Appendix A.2 single-draw comparison)
    ind_1 = sample_independent_guidance(
        model, num_samples=2000, spec=spec, num_steps=1, gamma=gamma, seed=0
    )
    joint_1 = sample_motif_dfm(
        model,
        num_samples=2000,
        spec=spec,
        num_steps=1,
        gamma=gamma,
        timing="shared",
        value="joint",
        policy=constant_policy(1.0),
        seed=0,
    )
    ind_hit_1 = motif_hit_rates(ind_1, spec)["hit_rate"]
    joint_hit_1 = motif_hit_rates(joint_1, spec)["hit_rate"]
    assert abs(joint_hit_1 - expected_joint) < 0.035
    assert abs(ind_hit_1 - expected_ind_1step) < 0.03
    assert joint_hit_1 > ind_hit_1 + 0.25

    # Coarse multi-step budget (K = 4): simultaneous independent reveals still lose to joint Q_B
    ind_4 = sample_independent_guidance(
        model, num_samples=2000, spec=spec, num_steps=4, gamma=gamma, seed=1
    )
    joint_4 = sample_motif_dfm(
        model,
        num_samples=2000,
        spec=spec,
        num_steps=4,
        gamma=gamma,
        timing="shared",
        value="joint",
        policy=constant_policy(1.0),
        seed=1,
    )
    assert motif_hit_rates(joint_4, spec)["hit_rate"] > motif_hit_rates(ind_4, spec)["hit_rate"] + 0.05


@pytest.mark.parametrize("gamma", [0.0, 25.0, 20_000.0])
def test_common_coupling_attains_target_intersection_bound(gamma: float):
    """At a fixed feasible state, common coupling maximizes all-target probability."""
    p = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1],
                  [0.2, 0.1, 0.3, 0.4]])
    tgt = np.array([0, 1, 2])
    kernels = {
        value: exact_motif_step_kernel(
            p, tgt, visible_match=True, gamma=gamma, rho=0.0,
            d_k=1.0, timing="independent", value=value,
        )
        for value in ("independent", "joint", "common")
    }
    r = np.prod(p[np.arange(3), tgt])
    w = gamma * r / (1.0 + gamma * r)
    u = w + (1.0 - w) * p[np.arange(3), tgt]
    # Check every subset, including pairs with distinct thresholds.
    for n in (1, 2, 3):
        for subset in itertools.combinations(range(3), n):
            hits = {
                value: sum(prob for state, prob in kernel.items()
                           if all(state[i] == tgt[i] for i in subset))
                for value, kernel in kernels.items()
            }
            assert hits["common"] == pytest.approx(min(u[list(subset)]))
            assert hits["common"] >= hits["joint"] - 1e-12
            assert hits["joint"] >= hits["independent"] - 1e-12


@pytest.mark.parametrize("visible_match", [False, True])
@pytest.mark.parametrize("d_k", [0.0, 0.35, 1.0])
@pytest.mark.parametrize("p,tgt", [
    ([[0.1, 0.2, 0.3, 0.4]], [2]),  # singleton
    ([[1.0, 0.0, 0.0, 0.0], [0.2, 0.3, 0.1, 0.4]], [0, 1]),
    ([[0.0, 0.2, 0.3, 0.5], [0.2, 0.3, 0.1, 0.4]], [0, 1]),
])
def test_common_kernel_edge_cases(p, tgt, d_k: float, visible_match: bool):
    p, tgt = np.asarray(p), np.asarray(tgt)
    common = exact_motif_step_kernel(
        p, tgt, visible_match=visible_match, gamma=25.0, rho=1.0,
        d_k=d_k, timing="shared", value="common",
    )
    independent = exact_motif_step_kernel(
        p, tgt, visible_match=visible_match, gamma=25.0, rho=1.0,
        d_k=d_k, timing="shared", value="independent",
    )
    assert sum(common.values()) == pytest.approx(1.0)
    assert all(prob >= 0.0 for prob in common.values())
    # These cases are independent in law: at most one stochastic target
    # indicator, or coupling disabled because completion is impossible.
    for state in set(common) | set(independent):
        assert common.get(state, 0.0) == pytest.approx(independent.get(state, 0.0))


def test_common_live_step_handles_degenerate_and_infeasible_states():
    spec = MotifSpec(half1="A", half2="C", spacer=1, start=1, seq_length=6)
    bs = 12_000
    x = torch.full((bs, 6), MASK_ID, dtype=torch.long)
    # Mix feasible states with a deterministic target, visible mismatches,
    # singleton states, and states with no remaining motif masks.
    x[3000:6000, 1] = 2
    x[6000:9000, 1] = 0
    x[9000:, 1] = 0
    x[9000:, 3] = 1
    probs = torch.full((bs, 6, NUM_BASES), 0.25)
    probs[:, 1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    probs[:, 3] = torch.tensor([0.2, 0.3, 0.1, 0.4])
    kwargs = dict(
        x=x, probs=probs, t_k=0.5, d_k=1.0, is_final_step=True,
        motif_pos=torch.tensor(spec.positions), half1_local=torch.tensor([0]),
        half2_local=torch.tensor([1]), target_ids=torch.tensor(spec.target_ids).long(),
        gamma=25.0, timing="shared", value="common", policy=constant_policy(1.0),
    )
    nxt, info = _motif_step_update(**kwargs, generator=torch.Generator().manual_seed(8))
    replay, _ = _motif_step_update(**kwargs, generator=torch.Generator().manual_seed(8))
    assert torch.equal(nxt, replay)
    assert torch.equal(nxt[x != MASK_ID], x[x != MASK_ID])
    assert not (nxt == MASK_ID).any()
    assert not info["rho"][3000:].any()
    # Mismatched sequences retain the unguided categorical law.
    empirical = torch.bincount(nxt[3000:6000, 3], minlength=4).double() / 3000
    torch.testing.assert_close(empirical, probs[0, 3].double(), atol=0.03, rtol=0)


def test_common_coupling_preserves_denoiser_budget_with_partial_batch():
    class CountingDenoiser(_BiasedDummyDenoiser):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, x, t):
            self.calls.append(len(x))
            return super().forward(x, t)

    model = CountingDenoiser()
    spec = MotifSpec(half1="A", half2="C", spacer=1, start=1, seq_length=6)
    seqs = sample_motif_dfm(
        model, num_samples=5, spec=spec, num_steps=4, batch_size=2,
        gamma=25.0, timing="shared", value="common", seed=0,
    )
    assert model.calls == [2] * 8 + [1] * 4
    assert sum(model.calls) == 5 * 4
    assert seqs.shape == (5, 6)
    assert model.training  # sampling restores the caller's mode


def test_overwrite_and_clamp_baselines():
    spec = default_tal1_motif()
    rng = np.random.default_rng(0)
    unguided = uniform_random_sequences(128, SEQ_LENGTH, rng=rng)
    ref = uniform_random_sequences(128, SEQ_LENGTH, rng=np.random.default_rng(1))

    # Overwrite changes ONLY spec.positions and preserves outside-motif JSD exactly
    overwritten = apply_overwrite(unguided, spec)
    assert motif_hit_rates(overwritten, spec)["hit_rate"] == 1.0
    non_motif = [i for i in range(SEQ_LENGTH) if i not in set(spec.positions)]
    assert np.array_equal(overwritten[:, non_motif], unguided[:, non_motif])
    for k in (3, 4, 6):
        assert outside_motif_kmer_jsd(overwritten, ref, spec, k) == outside_motif_kmer_jsd(
            unguided, ref, spec, k
        )

    # Hard clamp guarantees 100% motif completion and valid sequences
    model = _BiasedDummyDenoiser()
    clamped, diag = sample_clamp(
        model, num_samples=64, spec=spec, num_steps=16, seed=0, return_diagnostics=True
    )
    assert clamped.shape == (64, SEQ_LENGTH)
    assert (clamped >= 0).all() and (clamped < NUM_BASES).all()
    assert motif_hit_rates(clamped, spec)["hit_rate"] == 1.0
    assert all(m == 0.0 for m in diag.mismatch_fraction)


@pytest.mark.skipif(not BASE_CKPT.exists(), reason="base DFM checkpoint not present")
def test_real_checkpoint_smoke_all_samplers():
    spec = default_tal1_motif()
    module = MaskedDFM.load_from_checkpoint(BASE_CKPT, map_location="cpu").eval()

    for kwargs in [
        dict(timing="independent", value="independent", gamma=500.0),
        dict(timing="shared", value="joint", gamma=500.0, policy=constant_policy(0.8)),
        dict(timing="independent", value="common", gamma=500.0),
        dict(timing="shared", value="common", gamma=500.0, policy=constant_policy(0.8)),
    ]:
        seqs, diag = sample_motif_dfm(
            module,
            num_samples=4,
            spec=spec,
            num_steps=8,
            seed=0,
            return_diagnostics=True,
            **kwargs,
        )
        assert seqs.shape == (4, SEQ_LENGTH)
        assert (seqs >= 0).all() and (seqs < NUM_BASES).all()
        assert diag.ms_per_seq > 0.0

    clamped = sample_clamp(module, num_samples=4, spec=spec, num_steps=8, seed=0)
    assert motif_hit_rates(clamped, spec)["hit_rate"] == 1.0
