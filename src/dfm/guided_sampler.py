"""Controlled motif samplers for masked discrete flow matching (Stage 2).

Implements all baselines and the 2x2 timing-by-value joint-jump sampler from
Sections 4.2, 4.4, 5.2, and 5.5:
- Post-generation motif overwriting (:func:`apply_overwrite`)
- Hard motif clamping (:func:`sample_clamp`)
- Matched-marginal single-base guidance (:func:`sample_independent_guidance`)
- Unified 2x2 timing x value motif sampler (:func:`sample_motif_dfm`), crossing
  ``timing in {"independent", "shared"}`` with ``value in {"independent", "joint"}``

Rate-accounting safety (Equations 5-6):
    Whenever fewer than two motif positions remain masked (``|B| < 2``) or a
    visible motif mismatch makes completion infeasible (``r == 0``), the
    coupling policy is explicitly forced to ``rho = 0``. This guarantees that
    single remaining motif sites retain their full reveal rate ``lambda_t Q_i``
    and every masked position preserves marginal reveal probability ``d_k``.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn

from .alphabet import MASK_ID, NUM_BASES
from .motif import MotifSpec
from .path import reveal_probability, time_grid

__all__ = [
    "TimingMode",
    "ValueMode",
    "PolicyFn",
    "ControlPolicyFn",
    "SamplerDiagnostics",
    "constant_policy",
    "apply_overwrite",
    "sample_clamp",
    "sample_motif_dfm",
    "sample_independent_guidance",
    "exact_motif_step_kernel",
]

TimingMode = Literal["independent", "shared"]
ValueMode = Literal["independent", "joint"]

# Policy signature: (t_k, masked_half1, masked_half2, r) -> rho tensor of shape (B,)
PolicyFn = Callable[[float, Tensor, Tensor, Tensor], Tensor]
ControlPolicyFn = Callable[[dict[str, Tensor]], tuple[Tensor, Tensor]]


def _control_state(t_k: float, m1: Tensor, m2: Tensor, r: Tensor,
                   p_motif: Tensor, p_target: Tensor, is_masked: Tensor,
                   nominal_gamma: float) -> dict[str, Tensor]:
    """Features from one existing forward pass; w uses nominal, not adaptive gamma."""
    count = (m1 + m2).clamp(min=1).to(torch.float64)
    feasible = r > 0
    q = torch.exp(torch.log(r.clamp(min=1e-300)) / count)
    minimum = torch.where(is_masked, p_target, torch.ones_like(p_target)).min(dim=1).values
    site_entropy = -(p_motif * torch.log(p_motif.clamp(min=1e-300))).sum(dim=-1) / math.log(4)
    entropy = (site_entropy * is_masked).sum(dim=1) / count
    return {
        "t": torch.full_like(r, t_k), "m1": m1.to(torch.float64), "m2": m2.to(torch.float64), "r": r,
        "q": torch.where(feasible, q, torch.zeros_like(q)).clamp(0, 1),
        "p_min": torch.where(feasible, minimum, torch.zeros_like(minimum)).clamp(0, 1),
        "entropy": torch.where(feasible, entropy, torch.zeros_like(entropy)).clamp(0, 1),
        "w": (nominal_gamma * r) / (1.0 + nominal_gamma * r),
    }


def _bounded_control(value: Tensor | float, ref: Tensor, upper: float) -> Tensor:
    result = torch.as_tensor(value, device=ref.device, dtype=torch.float64)
    if result.ndim == 0:
        result = result.expand_as(ref)
    if result.shape != ref.shape:
        raise ValueError(f"control must return shape {tuple(ref.shape)} or scalar, got {tuple(result.shape)}")
    return torch.nan_to_num(result, nan=0.0, posinf=upper, neginf=0.0).clamp(0, upper)


def constant_policy(rho_value: float) -> PolicyFn:
    """Constant coupling policy returning ``rho_value`` in [0, 1]."""
    val = float(rho_value)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"rho_value must be in [0, 1], got {rho_value}")

    def _policy(t_k: float, m1: Tensor, m2: Tensor, r: Tensor) -> Tensor:
        return torch.full_like(r, val, dtype=torch.float64)

    return _policy


@dataclass
class SamplerDiagnostics:
    """Runtime and trajectory diagnostics collected during sampling."""

    num_samples: int
    num_steps: int
    elapsed_seconds: float
    ms_per_seq: float
    # Per-step fractions (length num_steps):
    mean_masked_fraction: list[float] = field(default_factory=list)
    motif_masked_fraction: list[float] = field(default_factory=list)
    half1_complete_fraction: list[float] = field(default_factory=list)
    half2_complete_fraction: list[float] = field(default_factory=list)
    mismatch_fraction: list[float] = field(default_factory=list)
    joint_branch_fraction: list[float] = field(default_factory=list)
    joint_reveal_fraction: list[float] = field(default_factory=list)
    mean_rho_eligible: list[float] = field(default_factory=list)
    mean_gamma_eligible: list[float] = field(default_factory=list)
    guidance_eligible_fraction: list[float] = field(default_factory=list)
    joint_eligible_fraction: list[float] = field(default_factory=list)
    control_feature_means: dict[str, list[float]] = field(default_factory=dict)
    # First step index k at which an irreversible mismatch occurred (-1 if never)
    first_mismatch_step: np.ndarray | None = None

    def to_dict(self) -> dict:
        out = {
            "num_samples": self.num_samples,
            "num_steps": self.num_steps,
            "elapsed_seconds": self.elapsed_seconds,
            "ms_per_seq": self.ms_per_seq,
            "mean_masked_fraction": self.mean_masked_fraction,
            "motif_masked_fraction": self.motif_masked_fraction,
            "half1_complete_fraction": self.half1_complete_fraction,
            "half2_complete_fraction": self.half2_complete_fraction,
            "mismatch_fraction": self.mismatch_fraction,
            "joint_branch_fraction": self.joint_branch_fraction,
            "joint_reveal_fraction": self.joint_reveal_fraction,
            "mean_rho_eligible": self.mean_rho_eligible,
            "mean_gamma_eligible": self.mean_gamma_eligible,
            "guidance_eligible_fraction": self.guidance_eligible_fraction,
            "joint_eligible_fraction": self.joint_eligible_fraction,
            "control_feature_means": self.control_feature_means,
        }
        if self.first_mismatch_step is not None:
            mismatched = self.first_mismatch_step[self.first_mismatch_step >= 0]
            out["ever_mismatched_fraction"] = float(len(mismatched) / self.num_samples)
            out["mean_first_mismatch_step"] = (
                float(mismatched.mean()) if len(mismatched) > 0 else None
            )
            out["median_first_mismatch_step"] = (
                float(np.median(mismatched)) if len(mismatched) > 0 else None
            )
        return out


def apply_overwrite(sequences: np.ndarray, spec: MotifSpec) -> np.ndarray:
    """Post-generation motif overwrite baseline.

    Copies ``sequences`` and replaces only the required motif positions
    ``spec.positions`` with ``spec.target_ids``, leaving every other position
    (including the spacer and flanking regions) untouched.
    """
    arr = np.asarray(sequences, dtype=np.int8).copy()
    if arr.ndim != 2 or arr.shape[1] != spec.seq_length:
        raise ValueError(
            f"expected shape (N, {spec.seq_length}), got {tuple(arr.shape)}"
        )
    arr[:, spec.positions] = spec.target_ids[None, :]
    return arr


def _make_generator(device: torch.device, seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return gen


def _motif_step_update(
    x: Tensor,
    probs: Tensor,
    t_k: float,
    d_k: float,
    is_final_step: bool,
    motif_pos: Tensor,
    half1_local: Tensor,
    half2_local: Tensor,
    target_ids: Tensor,
    gamma: float,
    timing: TimingMode,
    value: ValueMode,
    policy: PolicyFn,
    generator: torch.Generator | None,
    control_policy: ControlPolicyFn | None = None,
    gamma_max: float = 250000.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Apply one parallel discrete-time transition step to batch ``x``.

    Returns updated ``x_next`` and per-sample step diagnostics.
    """
    batch_size, seq_length = x.shape
    device = x.device
    num_motif = motif_pos.shape[0]

    # 1. Unguided base proposal at all L positions from P_i = probs
    y_base = torch.multinomial(
        probs.reshape(-1, NUM_BASES), num_samples=1, generator=generator
    ).reshape(batch_size, seq_length)

    # 2. Motif state, feasibility, and tilted mixture weight w (Eqs. 3-4)
    motif_state = x[:, motif_pos]  # (B, M)
    is_masked = motif_state == MASK_ID  # (B, M)
    num_masked = is_masked.sum(dim=1)  # (B,)
    m1 = is_masked[:, half1_local].sum(dim=1)  # (B,)
    m2 = is_masked[:, half2_local].sum(dim=1)  # (B,)

    target_row = target_ids.unsqueeze(0)  # (1, M)
    visible_match = (is_masked | (motif_state == target_row)).all(dim=1)  # (B,)

    p_motif = probs[:, motif_pos, :].to(torch.float64)  # (B, M, 4)
    p_target = p_motif.gather(
        -1, target_ids.view(1, num_motif, 1).expand(batch_size, num_motif, 1)
    ).squeeze(-1)  # (B, M)

    factors = torch.where(is_masked, p_target, torch.ones_like(p_target))
    r = factors.prod(dim=1) * visible_match.to(torch.float64)
    r = torch.where(num_masked > 0, r, torch.zeros_like(r))

    state = None
    control_rho = None
    effective_gamma = torch.full_like(r, gamma)
    if control_policy is not None:
        if not math.isfinite(gamma_max) or not 0 < gamma_max or not 0 <= gamma <= gamma_max:
            raise ValueError("adaptive controls require 0 <= nominal gamma <= finite positive gamma_max")
        state = _control_state(t_k, m1, m2, r, p_motif, p_target, is_masked, gamma)
        raw_rho, raw_gamma = control_policy(state)
        control_rho = _bounded_control(raw_rho, r, 1.0)
        effective_gamma = _bounded_control(raw_gamma, r, gamma_max)
        w = (effective_gamma * r) / (1.0 + effective_gamma * r)
    elif gamma > 0.0:
        w = (gamma * r) / (1.0 + gamma * r)
    else:
        w = torch.zeros_like(r)

    # 3. Value draw on motif positions (independent of reveal timing)
    y_motif_base = y_base[:, motif_pos]  # (B, M)
    target_grid = target_row.expand(batch_size, num_motif)

    if value == "joint":
        u_val = torch.rand(
            (batch_size,), device=device, generator=generator, dtype=torch.float64
        )
        take_target = (u_val < w).unsqueeze(1)  # (B, 1)
        y_motif = torch.where(take_target, target_grid, y_motif_base)
    elif value == "independent":
        u_val = torch.rand(
            (batch_size, num_motif),
            device=device,
            generator=generator,
            dtype=torch.float64,
        )
        take_target = u_val < w.unsqueeze(1)  # (B, M)
        y_motif = torch.where(take_target, target_grid, y_motif_base)
    else:
        raise ValueError(f"unknown value mode: {value!r}")

    # 4. Reveal timing on motif positions with explicit |B|<2 or r==0 fallback
    eligible_joint = (num_masked >= 2) & (r > 0.0)
    if timing == "independent":
        rho = torch.zeros((batch_size,), device=device, dtype=torch.float64)
    elif timing == "shared":
        raw_rho = control_rho if control_rho is not None else policy(t_k, m1, m2, r).to(device=device, dtype=torch.float64)
        if raw_rho.ndim == 0:
            raw_rho = raw_rho.expand(batch_size)
        if raw_rho.shape != (batch_size,):
            raise ValueError(
                f"policy must return shape ({batch_size},) or scalar, got {tuple(raw_rho.shape)}"
            )
        rho = torch.where(eligible_joint, raw_rho.clamp(0.0, 1.0), torch.zeros_like(raw_rho))
    else:
        raise ValueError(f"unknown timing mode: {timing!r}")

    use_shared = (
        torch.rand((batch_size,), device=device, generator=generator, dtype=torch.float64)
        < rho
    )

    if is_final_step or d_k >= 1.0:
        reveal_all = x == MASK_ID
        reveal_motif = is_masked
        shared_fired = use_shared & (num_masked > 0)
    else:
        u_all = torch.rand((batch_size, seq_length), device=device, generator=generator)
        reveal_all = (u_all < d_k) & (x == MASK_ID)

        u_shared = torch.rand((batch_size,), device=device, generator=generator)
        shared_fired = use_shared & (u_shared < d_k)

        u_ind = torch.rand((batch_size, num_motif), device=device, generator=generator)
        reveal_ind = (u_ind < d_k) & is_masked
        reveal_shared = shared_fired.unsqueeze(1) & is_masked
        reveal_motif = torch.where(use_shared.unsqueeze(1), reveal_shared, reveal_ind)

    # 5. Assemble proposals and reveal masks across all L positions
    proposal = y_base.clone()
    proposal[:, motif_pos] = y_motif

    reveal = reveal_all.clone()
    reveal[:, motif_pos] = reveal_motif

    x_next = torch.where(reveal, proposal, x)

    # 6. Diagnostics on post-step state
    next_motif = x_next[:, motif_pos]
    h1_done = (next_motif[:, half1_local] == target_ids[half1_local].unsqueeze(0)).all(dim=1)
    h2_done = (next_motif[:, half2_local] == target_ids[half2_local].unsqueeze(0)).all(dim=1)
    next_masked = next_motif == MASK_ID
    next_mismatch = ~(next_masked | (next_motif == target_row)).all(dim=1)

    step_info = {
        "eligible_joint": eligible_joint,
        "rho": rho,
        "use_shared": use_shared,
        "shared_fired": shared_fired,
        "h1_done": h1_done,
        "h2_done": h2_done,
        "next_mismatch": next_mismatch,
        "masked_frac": (x == MASK_ID).float().mean(dim=1),
        "motif_masked_frac": is_masked.float().mean(dim=1),
        "effective_gamma": effective_gamma,
        "guidance_eligible": r > 0,
    }
    if state is not None:
        step_info.update({f"feature_{name}": state[name] for name in ("r", "q", "w", "entropy", "p_min")})
    return x_next, step_info


@torch.no_grad()
def sample_motif_dfm(
    model: nn.Module,
    num_samples: int,
    spec: MotifSpec,
    *,
    num_steps: int = 128,
    gamma: float = 0.0,
    timing: TimingMode = "shared",
    value: ValueMode = "joint",
    policy: PolicyFn | None = None,
    control_policy: ControlPolicyFn | None = None,
    gamma_max: float = 250000.0,
    batch_size: int | None = None,
    device: torch.device | str | None = None,
    seed: int | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, SamplerDiagnostics]:
    """Generate sequences using the controlled 2x2 motif-jump DFM sampler.

    Args:
        model: frozen denoiser taking ``(x, t)`` and returning ``(B, L, 4)`` logits.
        num_samples: number of sequences to sample.
        spec: target composite motif specification.
        num_steps: denoiser-call budget ``K``.
        gamma: guidance tilt strength ``gamma >= 0``.
        timing: ``"independent"`` (``rho = 0``) or ``"shared"`` (policy-controlled).
        value: ``"independent"`` (``prod Q_i``) or ``"joint"`` (``Q_B``).
        policy: coupling policy ``rho_psi(t, m1, m2, r) -> rho in [0, 1]``;
            defaults to ``constant_policy(0.0)`` when ``timing == "independent"``
            and ``constant_policy(1.0)`` when ``timing == "shared"``.
        control_policy: optional state -> (rho, gamma) controller, mutually exclusive
            with policy. Uses t,m1,m2,r,q,w,entropy,p_min, with no extra model calls.
        gamma_max: finite positive cap on adaptive gamma. The nominal gamma must
            not exceed it. Fixed-gamma legacy sampling is not capped by this option.
        batch_size: sequences per forward pass; defaults to ``num_samples``.
        device: defaults to ``model``'s parameter device.
        seed: random seed for reproducibility.
        return_diagnostics: if True, returns ``(sequences, SamplerDiagnostics)``.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1, got {num_steps}")
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")

    if control_policy is not None:
        if policy is not None:
            raise ValueError("supply either policy or control_policy, not both")
        if not math.isfinite(gamma_max) or not 0 < gamma_max or gamma > gamma_max:
            raise ValueError("adaptive controls require nominal gamma <= finite positive gamma_max")
    if policy is None:
        policy = constant_policy(0.0 if timing == "independent" else 1.0)

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    generator = _make_generator(dev, seed)
    batch_size = batch_size or num_samples

    motif_pos = torch.tensor(spec.positions, dtype=torch.long, device=dev)
    n_h1 = len(spec.half1_positions)
    half1_local = torch.arange(0, n_h1, dtype=torch.long, device=dev)
    half2_local = torch.arange(n_h1, len(spec.positions), dtype=torch.long, device=dev)
    target_ids = torch.tensor(spec.target_ids, dtype=torch.long, device=dev)

    grid = time_grid(num_steps, device=dev)

    # Accumulators across chunks for diagnostics
    sum_masked = np.zeros(num_steps, dtype=np.float64)
    sum_motif_masked = np.zeros(num_steps, dtype=np.float64)
    sum_h1 = np.zeros(num_steps, dtype=np.float64)
    sum_h2 = np.zeros(num_steps, dtype=np.float64)
    sum_mismatch = np.zeros(num_steps, dtype=np.float64)
    sum_joint_branch = np.zeros(num_steps, dtype=np.float64)
    sum_joint_reveal = np.zeros(num_steps, dtype=np.float64)
    sum_rho_elig = np.zeros(num_steps, dtype=np.float64)
    cnt_elig = np.zeros(num_steps, dtype=np.float64)
    sum_gamma = np.zeros(num_steps, dtype=np.float64)
    cnt_guidance = np.zeros(num_steps, dtype=np.float64)
    sum_features = {key: np.zeros(num_steps, dtype=np.float64)
                    for key in ("r", "q", "w", "entropy", "p_min")} if control_policy else {}
    first_mismatch_chunks: list[np.ndarray] = []

    was_training = model.training
    model.eval()
    start_time = time.perf_counter()
    try:
        chunks: list[Tensor] = []
        remaining = num_samples
        while remaining > 0:
            bs = min(batch_size, remaining)
            x = torch.full((bs, spec.seq_length), MASK_ID, dtype=torch.long, device=dev)
            first_mm = torch.full((bs,), -1, dtype=torch.long, device=dev)

            for k in range(num_steps):
                t_k = float(grid[k].item())
                d_k = float(reveal_probability(grid[k], grid[k + 1]).item())
                probs = torch.softmax(model(x, grid[k]), dim=-1)

                x, info = _motif_step_update(
                    x=x,
                    probs=probs,
                    t_k=t_k,
                    d_k=d_k,
                    is_final_step=(k == num_steps - 1),
                    motif_pos=motif_pos,
                    half1_local=half1_local,
                    half2_local=half2_local,
                    target_ids=target_ids,
                    gamma=gamma,
                    timing=timing,
                    value=value,
                    policy=policy,
                    generator=generator,
                    control_policy=control_policy,
                    gamma_max=gamma_max,
                )

                newly_mm = info["next_mismatch"] & (first_mm < 0)
                first_mm = torch.where(newly_mm, torch.full_like(first_mm, k), first_mm)

                if return_diagnostics:
                    sum_masked[k] += float(info["masked_frac"].sum().item())
                    sum_motif_masked[k] += float(info["motif_masked_frac"].sum().item())
                    sum_h1[k] += float(info["h1_done"].sum().item())
                    sum_h2[k] += float(info["h2_done"].sum().item())
                    sum_mismatch[k] += float(info["next_mismatch"].sum().item())
                    sum_joint_branch[k] += float(info["use_shared"].sum().item())
                    sum_joint_reveal[k] += float(info["shared_fired"].sum().item())
                    elig = info["eligible_joint"]
                    cnt_elig[k] += float(elig.sum().item())
                    if elig.any():
                        sum_rho_elig[k] += float(info["rho"][elig].sum().item())
                    guidance_elig = info["guidance_eligible"]
                    cnt_guidance[k] += float(guidance_elig.sum().item())
                    sum_gamma[k] += float(info["effective_gamma"][guidance_elig].sum().item())
                    for key in sum_features:
                        sum_features[key][k] += float(info[f"feature_{key}"][guidance_elig].sum().item())

            chunks.append(x)
            if return_diagnostics:
                first_mismatch_chunks.append(first_mm.cpu().numpy())
            remaining -= bs

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - start_time
        x_all = torch.cat(chunks, dim=0)
    finally:
        model.train(was_training)

    if (x_all == MASK_ID).any():
        raise RuntimeError("sampling finished with masked positions remaining")

    seqs = x_all.to(torch.int8).cpu().numpy()
    if not return_diagnostics:
        return seqs

    diag = SamplerDiagnostics(
        num_samples=num_samples,
        num_steps=num_steps,
        elapsed_seconds=elapsed,
        ms_per_seq=1000.0 * elapsed / num_samples,
        mean_masked_fraction=(sum_masked / num_samples).tolist(),
        motif_masked_fraction=(sum_motif_masked / num_samples).tolist(),
        half1_complete_fraction=(sum_h1 / num_samples).tolist(),
        half2_complete_fraction=(sum_h2 / num_samples).tolist(),
        mismatch_fraction=(sum_mismatch / num_samples).tolist(),
        joint_branch_fraction=(sum_joint_branch / num_samples).tolist(),
        joint_reveal_fraction=(sum_joint_reveal / num_samples).tolist(),
        mean_rho_eligible=[
            float(sum_rho_elig[k] / cnt_elig[k]) if cnt_elig[k] > 0 else 0.0
            for k in range(num_steps)
        ],
        mean_gamma_eligible=[float(sum_gamma[k] / cnt_guidance[k]) if cnt_guidance[k] else 0.0
                             for k in range(num_steps)],
        guidance_eligible_fraction=(cnt_guidance / num_samples).tolist(),
        joint_eligible_fraction=(cnt_elig / num_samples).tolist(),
        control_feature_means={key: [float(vals[k] / cnt_guidance[k]) if cnt_guidance[k] else 0.0
                                     for k in range(num_steps)] for key, vals in sum_features.items()},
        first_mismatch_step=np.concatenate(first_mismatch_chunks, axis=0),
    )
    return seqs, diag


def sample_independent_guidance(
    model: nn.Module,
    num_samples: int,
    spec: MotifSpec,
    *,
    num_steps: int = 128,
    gamma: float = 0.0,
    batch_size: int | None = None,
    device: torch.device | str | None = None,
    seed: int | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, SamplerDiagnostics]:
    """Matched-marginal single-base guidance baseline (``rho = 0``, ``Q_i``)."""
    return sample_motif_dfm(
        model=model,
        num_samples=num_samples,
        spec=spec,
        num_steps=num_steps,
        gamma=gamma,
        timing="independent",
        value="independent",
        policy=constant_policy(0.0),
        batch_size=batch_size,
        device=device,
        seed=seed,
        return_diagnostics=return_diagnostics,
    )


@torch.no_grad()
def sample_clamp(
    model: nn.Module,
    num_samples: int,
    spec: MotifSpec,
    *,
    num_steps: int = 128,
    batch_size: int | None = None,
    device: torch.device | str | None = None,
    seed: int | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, SamplerDiagnostics]:
    """Hard motif clamp baseline: fix target motif bases at ``t = 0``."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1, got {num_steps}")

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    generator = _make_generator(dev, seed)
    batch_size = batch_size or num_samples

    motif_pos = torch.tensor(spec.positions, dtype=torch.long, device=dev)
    target_ids = torch.tensor(spec.target_ids, dtype=torch.long, device=dev)
    grid = time_grid(num_steps, device=dev)

    sum_masked = np.zeros(num_steps, dtype=np.float64)

    was_training = model.training
    model.eval()
    start_time = time.perf_counter()
    try:
        chunks: list[Tensor] = []
        remaining = num_samples
        while remaining > 0:
            bs = min(batch_size, remaining)
            x = torch.full((bs, spec.seq_length), MASK_ID, dtype=torch.long, device=dev)
            x[:, motif_pos] = target_ids.unsqueeze(0)

            for k in range(num_steps):
                if return_diagnostics:
                    sum_masked[k] += float((x == MASK_ID).float().mean(dim=1).sum().item())

                d_k = float(reveal_probability(grid[k], grid[k + 1]).item())
                probs = torch.softmax(model(x, grid[k]), dim=-1)
                proposal = torch.multinomial(
                    probs.reshape(-1, NUM_BASES), num_samples=1, generator=generator
                ).reshape(bs, spec.seq_length)

                if k == num_steps - 1 or d_k >= 1.0:
                    reveal = x == MASK_ID
                else:
                    reveal = (
                        torch.rand((bs, spec.seq_length), device=dev, generator=generator) < d_k
                    ) & (x == MASK_ID)
                x = torch.where(reveal, proposal, x)

            chunks.append(x)
            remaining -= bs

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - start_time
        x_all = torch.cat(chunks, dim=0)
    finally:
        model.train(was_training)

    if (x_all == MASK_ID).any():
        raise RuntimeError("sampling finished with masked positions remaining")

    seqs = x_all.to(torch.int8).cpu().numpy()
    if not return_diagnostics:
        return seqs

    diag = SamplerDiagnostics(
        num_samples=num_samples,
        num_steps=num_steps,
        elapsed_seconds=elapsed,
        ms_per_seq=1000.0 * elapsed / num_samples,
        mean_masked_fraction=(sum_masked / num_samples).tolist(),
        motif_masked_fraction=[0.0] * num_steps,
        half1_complete_fraction=[1.0] * num_steps,
        half2_complete_fraction=[1.0] * num_steps,
        mismatch_fraction=[0.0] * num_steps,
        joint_branch_fraction=[0.0] * num_steps,
        joint_reveal_fraction=[0.0] * num_steps,
        mean_rho_eligible=[0.0] * num_steps,
        first_mismatch_step=np.full(num_samples, -1, dtype=np.int64),
    )
    return seqs, diag


def exact_motif_step_kernel(
    p_masked: np.ndarray,
    target_ids: np.ndarray,
    *,
    visible_match: bool,
    gamma: float,
    rho: float,
    d_k: float,
    timing: TimingMode,
    value: ValueMode,
    control_policy: ControlPolicyFn | None = None,
    t_k: float = 0.0,
    masked_half1: int | None = None,
    gamma_max: float = 250000.0,
) -> dict[tuple[int, ...], float]:
    """Exact discrete transition distribution over masked motif sites ``B``.

    Used for Appendix A.2 correctness checks on small ``|B|`` (1, 2, or 3 sites).
    Returns a dict mapping each next-state tuple in ``{0, 1, 2, 3, MASK_ID}^|B|``
    to its exact one-step transition probability.
    """
    p = np.asarray(p_masked, dtype=np.float64)
    tgt = np.asarray(target_ids, dtype=np.int64)
    m = p.shape[0]
    if p.ndim != 2 or p.shape[1] != NUM_BASES or tgt.shape != (m,):
        raise ValueError("shape mismatch between p_masked and target_ids")
    if m < 1 or m > 4:
        raise ValueError(f"exact enumeration supports 1 <= |B| <= 4, got {m}")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and nonnegative")

    r = float(np.prod([p[i, tgt[i]] for i in range(m)])) if visible_match else 0.0
    if control_policy is not None:
        if masked_half1 is None or not 0 <= masked_half1 <= m:
            raise ValueError("adaptive enumeration requires masked_half1 in [0, |B|]")
        if not math.isfinite(gamma_max) or not 0 < gamma_max or gamma > gamma_max:
            raise ValueError("invalid adaptive guidance bounds")
        p_tensor = torch.from_numpy(p).unsqueeze(0)
        targets = p_tensor.gather(-1, torch.from_numpy(tgt).view(1, m, 1)).squeeze(-1)
        ref = torch.tensor([r], dtype=torch.float64)
        state = _control_state(t_k, torch.tensor([masked_half1]), torch.tensor([m - masked_half1]),
                               ref, p_tensor, targets, torch.ones((1, m), dtype=torch.bool), gamma)
        raw_rho, raw_gamma = control_policy(state)
        rho = float(_bounded_control(raw_rho, ref, 1.0).item())
        gamma = float(_bounded_control(raw_gamma, ref, gamma_max).item())
    w = (gamma * r) / (1.0 + gamma * r) if gamma > 0.0 else 0.0

    # Enforce explicit fallback: rho = 0 whenever |B| < 2 or r == 0 or independent timing
    eff_rho = float(np.clip(rho, 0.0, 1.0)) if (timing == "shared" and m >= 2 and r > 0.0) else 0.0

    # Marginal Q_i for each site i in B
    q_marg = (1.0 - w) * p
    for i in range(m):
        q_marg[i, tgt[i]] += w

    # Exact distribution over full base proposals Y_B in {0..3}^m
    y_probs: dict[tuple[int, ...], float] = {}
    tgt_tuple = tuple(int(x) for x in tgt)
    for y in itertools.product(range(NUM_BASES), repeat=m):
        if value == "joint":
            p_base = float(np.prod([p[i, y[i]] for i in range(m)]))
            prob = (1.0 - w) * p_base + (w if y == tgt_tuple else 0.0)
        elif value == "independent":
            prob = float(np.prod([q_marg[i, y[i]] for i in range(m)]))
        else:
            raise ValueError(f"unknown value mode: {value!r}")
        y_probs[y] = prob

    # Exact distribution over reveal masks R in {0, 1}^m
    r_probs: dict[tuple[int, ...], float] = {}
    for mask in itertools.product((0, 1), repeat=m):
        k_rev = sum(mask)
        p_ind = (d_k**k_rev) * ((1.0 - d_k) ** (m - k_rev))
        if k_rev == m:
            p_shared = d_k
        elif k_rev == 0:
            p_shared = 1.0 - d_k
        else:
            p_shared = 0.0
        r_probs[mask] = (1.0 - eff_rho) * p_ind + eff_rho * p_shared

    # Push forward independent (R, Y_B) -> next state X'_B
    kernel: dict[tuple[int, ...], float] = {}
    for mask, pm in r_probs.items():
        if pm == 0.0:
            continue
        for y, py in y_probs.items():
            nxt = tuple(y[i] if mask[i] else MASK_ID for i in range(m))
            kernel[nxt] = kernel.get(nxt, 0.0) + pm * py
    return kernel
