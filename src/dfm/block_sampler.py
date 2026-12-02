"""Block-structured joint-jump sampler for masked DFM (Stage 3).

Generalizes :func:`dfm.guided_sampler.sample_motif_dfm` from a single hard-coded motif
block to an arbitrary programmed :class:`~dfm.blocks.BlockStructure` over a
:class:`~dfm.constraints.ConstraintSet`. Each block gets:

* its own feasibility score ``r_b`` (product of target probabilities over the block's
  masked positions, gated by the block's visible match),
* its own tilt weight ``w_b = gamma_b r_b / (1 + gamma_b r_b)``,
* **one shared value draw** when ``value="joint"`` -- coherent adoption within the
  block, independent across blocks,
* its own reveal-timing coin when ``timing="shared"``, with the Stage 2 fallbacks
  (``rho = 0`` whenever the block has fewer than two masked positions or ``r_b == 0``).

Invariants preserved for *any* accepted block structure, including adversarial ones:
every position -- constrained or not -- is revealed with marginal probability ``d_k``,
so ``Pr(X_{k,i} = M) = 1 - t_k`` holds regardless of what was programmed. This is what
makes an untrusted LLM-authored structure safe to execute.

Guidance strength may be given either as a raw ``gamma`` (Stage 2 compatible) or as
``w_ref``, the *early tilt weight* a fully-masked block receives. ``w_ref`` removes the
scale confound in the Stage 2 sweep, where ``r ~ 4^-7`` meant ``gamma = 2e4`` silently
corresponded to ``w ~ 0.55`` at the most consequential reveals.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .alphabet import MASK_ID, NUM_BASES
from .blocks import BlockStructure
from .constraints import ConstraintSet
from .guided_sampler import PolicyFn, TimingMode, ValueMode, constant_policy
from .path import reveal_probability, time_grid

__all__ = [
    "BlockSamplerDiagnostics",
    "gamma_from_w_ref",
    "sample_block_dfm",
]


def gamma_from_w_ref(w_ref: float, block_size: int) -> float:
    """``gamma`` giving tilt weight ``w_ref`` to a fully-masked block of ``block_size``.

    Solves ``w_ref = gamma * r_ref / (1 + gamma * r_ref)`` at ``r_ref = 4^-block_size``,
    the probability a uniform denoiser assigns to the block's exact target.
    """
    if not (0.0 <= w_ref < 1.0):
        raise ValueError(f"w_ref must be in [0, 1), got {w_ref}")
    if block_size < 1:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if w_ref == 0.0:
        return 0.0
    return (w_ref / (1.0 - w_ref)) * float(NUM_BASES**block_size)


@dataclass
class BlockSamplerDiagnostics:
    """Runtime and trajectory diagnostics for the block-structured sampler."""

    num_samples: int
    num_steps: int
    num_blocks: int
    elapsed_seconds: float
    ms_per_seq: float
    denoiser_calls_per_seq: int = 0
    corrector_eta: float = 0.0
    corrector_steps: int = 0
    block_sizes: tuple[int, ...] = ()
    gammas: tuple[float, ...] = ()
    mean_masked_fraction: list[float] = field(default_factory=list)
    constrained_masked_fraction: list[float] = field(default_factory=list)
    mismatch_fraction: list[float] = field(default_factory=list)
    mean_w_per_block: list[list[float]] = field(default_factory=list)
    first_mismatch_step: np.ndarray | None = None
    first_mismatch_block_fraction: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "num_samples": self.num_samples,
            "num_steps": self.num_steps,
            "num_blocks": self.num_blocks,
            "elapsed_seconds": self.elapsed_seconds,
            "ms_per_seq": self.ms_per_seq,
            "denoiser_calls_per_seq": self.denoiser_calls_per_seq,
            "corrector_eta": self.corrector_eta,
            "corrector_steps": self.corrector_steps,
            "block_sizes": list(self.block_sizes),
            "gammas": list(self.gammas),
            "mean_masked_fraction": self.mean_masked_fraction,
            "constrained_masked_fraction": self.constrained_masked_fraction,
            "mismatch_fraction": self.mismatch_fraction,
            "mean_w_per_block": self.mean_w_per_block,
        }
        if self.first_mismatch_block_fraction:
            out["first_mismatch_block_fraction"] = list(self.first_mismatch_block_fraction)
        if self.first_mismatch_step is not None:
            mm = self.first_mismatch_step[self.first_mismatch_step >= 0]
            out["ever_mismatched_fraction"] = float(len(mm) / self.num_samples)
            out["mean_first_mismatch_step"] = float(mm.mean()) if len(mm) else None
            out["median_first_mismatch_step"] = float(np.median(mm)) if len(mm) else None
            if len(mm) and self.num_steps > 0:
                q_idx = np.minimum((mm * 4) // self.num_steps, 3)
                out["mismatch_quartile_fractions"] = [
                    float((q_idx == q).sum() / self.num_samples) for q in range(4)
                ]
            else:
                out["mismatch_quartile_fractions"] = [0.0, 0.0, 0.0, 0.0]
        return out


def _make_generator(device: torch.device, seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return gen


def _block_step_update(
    x: Tensor,
    probs: Tensor,
    t_k: float,
    d_k: float,
    is_final_step: bool,
    cons_pos: Tensor,
    cons_target: Tensor,
    block_local: list[Tensor],
    gammas: Tensor,
    abort: str,
    timing: TimingMode,
    value: ValueMode,
    policy: PolicyFn,
    generator: torch.Generator | None,
    time_windows: tuple[tuple[float, float], ...] | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """One parallel transition step under a programmed block structure."""
    batch_size, seq_length = x.shape
    device = x.device
    num_cons = cons_pos.shape[0]
    num_blocks = len(block_local)

    # 1. Unguided base proposal at every position.
    y_base = torch.multinomial(
        probs.reshape(-1, NUM_BASES), num_samples=1, generator=generator
    ).reshape(batch_size, seq_length)

    cons_state = x[:, cons_pos]  # (B, C)
    is_masked = cons_state == MASK_ID
    target_row = cons_target.unsqueeze(0)  # (1, C)
    p_cons = probs[:, cons_pos, :].to(torch.float64)
    p_target = p_cons.gather(
        -1, cons_target.view(1, num_cons, 1).expand(batch_size, num_cons, 1)
    ).squeeze(-1)  # (B, C)

    # 2. Per-block feasibility r_b and tilt weight w_b.
    visible_ok_cons = is_masked | (cons_state == target_row)  # (B, C)
    global_ok = visible_ok_cons.all(dim=1)  # (B,)

    r_blocks = torch.zeros((batch_size, num_blocks), device=device, dtype=torch.float64)
    w_blocks = torch.zeros_like(r_blocks)
    m_blocks = torch.zeros((batch_size, num_blocks), device=device, dtype=torch.float64)
    active_blocks = [
        True if time_windows is None else (time_windows[b][0] <= t_k <= time_windows[b][1])
        for b in range(num_blocks)
    ]
    for b, idx in enumerate(block_local):
        masked_b = is_masked[:, idx]
        num_masked_b = masked_b.sum(dim=1)
        m_blocks[:, b] = num_masked_b.to(torch.float64)
        if abort == "global":
            ok_b = global_ok
        elif abort == "block":
            ok_b = visible_ok_cons[:, idx].all(dim=1)
        else:  # "none"
            ok_b = torch.ones((batch_size,), device=device, dtype=torch.bool)
        factors = torch.where(masked_b, p_target[:, idx], torch.ones_like(p_target[:, idx]))
        r_b = factors.prod(dim=1) * ok_b.to(torch.float64)
        r_b = torch.where(num_masked_b > 0, r_b, torch.zeros_like(r_b))
        r_blocks[:, b] = r_b
        g_b = gammas[b]
        if active_blocks[b] and float(g_b) > 0.0:
            w_blocks[:, b] = (g_b * r_b) / (1.0 + g_b * r_b)

    m_total = m_blocks.sum(dim=1)  # (B,)

    # 3. Value draws: one shared coin per block ("joint") or per position.
    y_cons_base = y_base[:, cons_pos]
    target_grid = target_row.expand(batch_size, num_cons)
    if value == "joint":
        u_val = torch.rand(
            (batch_size, num_blocks), device=device, generator=generator, dtype=torch.float64
        )
        take_target = torch.zeros((batch_size, num_cons), device=device, dtype=torch.bool)
        for b, idx in enumerate(block_local):
            take_target[:, idx] = (u_val[:, b] < w_blocks[:, b]).unsqueeze(1)
    elif value == "independent":
        u_val = torch.rand(
            (batch_size, num_cons), device=device, generator=generator, dtype=torch.float64
        )
        w_per_pos = torch.zeros((batch_size, num_cons), device=device, dtype=torch.float64)
        for b, idx in enumerate(block_local):
            w_per_pos[:, idx] = w_blocks[:, b].unsqueeze(1)
        take_target = u_val < w_per_pos
    else:
        raise ValueError(f"unknown value mode: {value!r}")
    y_cons = torch.where(take_target, target_grid, y_cons_base)

    # 4. Reveal timing: per-block shared coin with the |B| < 2 / r == 0 / inactive fallbacks.
    rho = torch.zeros((batch_size, num_blocks), device=device, dtype=torch.float64)
    if timing == "shared":
        for b in range(num_blocks):
            if not active_blocks[b]:
                continue
            eligible = (m_blocks[:, b] >= 2) & (r_blocks[:, b] > 0.0)
            raw = policy(t_k, m_blocks[:, b], m_total, r_blocks[:, b])
            raw = raw.to(device=device, dtype=torch.float64)
            if raw.ndim == 0:
                raw = raw.expand(batch_size)
            if raw.shape != (batch_size,):
                raise ValueError(
                    f"policy must return shape ({batch_size},) or scalar, got {tuple(raw.shape)}"
                )
            rho[:, b] = torch.where(eligible, raw.clamp(0.0, 1.0), torch.zeros_like(raw))
    elif timing != "independent":
        raise ValueError(f"unknown timing mode: {timing!r}")

    use_shared = (
        torch.rand(
            (batch_size, num_blocks), device=device, generator=generator, dtype=torch.float64
        )
        < rho
    )

    if is_final_step or d_k >= 1.0:
        reveal_all = x == MASK_ID
        reveal_cons = is_masked
    else:
        u_all = torch.rand((batch_size, seq_length), device=device, generator=generator)
        reveal_all = (u_all < d_k) & (x == MASK_ID)

        u_shared = torch.rand(
            (batch_size, num_blocks), device=device, generator=generator, dtype=torch.float32
        )
        shared_fired = u_shared < d_k

        u_ind = torch.rand((batch_size, num_cons), device=device, generator=generator)
        reveal_ind = (u_ind < d_k) & is_masked
        reveal_cons = reveal_ind.clone()
        for b, idx in enumerate(block_local):
            shared_b = (shared_fired[:, b] & use_shared[:, b]).unsqueeze(1) & is_masked[:, idx]
            reveal_cons[:, idx] = torch.where(
                use_shared[:, b].unsqueeze(1), shared_b, reveal_ind[:, idx]
            )

    proposal = y_base.clone()
    proposal[:, cons_pos] = y_cons
    reveal = reveal_all.clone()
    reveal[:, cons_pos] = reveal_cons
    x_next = torch.where(reveal, proposal, x)

    next_cons = x_next[:, cons_pos]
    next_masked = next_cons == MASK_ID
    next_visible_ok = next_masked | (next_cons == target_row)
    next_mismatch = ~next_visible_ok.all(dim=1)
    next_block_mismatch = torch.stack(
        [~next_visible_ok[:, idx].all(dim=1) for idx in block_local], dim=1
    )

    return x_next, {
        "next_mismatch": next_mismatch,
        "next_block_mismatch": next_block_mismatch,
        "masked_frac": (x == MASK_ID).float().mean(dim=1),
        "cons_masked_frac": is_masked.float().mean(dim=1),
        "w_blocks": w_blocks,
    }


def corrector_rates(masked_fraction: float, eta: float) -> tuple[float, float, float]:
    """Re-mask / re-reveal rates for one corrector step, and the matching time.

    A corrector step re-masks a fraction ``eta`` of currently-revealed positions and
    then re-reveals, so a committed base gets a second chance. For the step to leave
    the mask path alone, the re-reveal probability must undo the re-masking exactly::

        m'  = m + (1 - m) * eta        # masked fraction after re-masking
        b   = 1 - m / m'               # re-reveal probability
        =>  m' * (1 - b) = m           # marginal restored

    so ``Pr(X_i = M) = 1 - t_k`` is preserved per position, exactly as in the
    predictor. The denoiser is queried at ``t_eff = 1 - m'`` rather than at the nominal
    ``t_k``, so the time it is given matches the mask density it actually sees — which
    keeps repair steps in distribution even at the end of the trajectory, where the
    nominal time is 1 but the re-masked state looks like time ``1 - eta``.

    Returns ``(remask_prob, reveal_prob, t_eff)``.
    """
    if not (0.0 <= eta <= 1.0):
        raise ValueError(f"corrector eta must be in [0, 1], got {eta}")
    m = float(min(max(masked_fraction, 0.0), 1.0))
    m_prime = m + (1.0 - m) * eta
    if m_prime <= 0.0:
        return 0.0, 0.0, 1.0 - m
    return eta, 1.0 - m / m_prime, 1.0 - m_prime


def _remask(
    x: Tensor,
    eta: float,
    cons_pos: Tensor,
    block_local: list[Tensor],
    cons_target: Tensor,
    *,
    mode: str,
    block_aware: bool,
    generator: torch.Generator | None,
) -> Tensor:
    """Re-mask revealed positions so they can be re-proposed.

    ``mode="uniform"`` re-masks each position with probability ``eta``, independent of
    the state. With ``block_aware`` a whole *block* is chosen with probability ``eta``
    and all its revealed positions go back together, which still leaves every position's
    re-mask probability equal to ``eta`` -- so the marginal argument in
    :func:`corrector_rates` holds exactly -- while making the proposal a block move.

    ``mode="repair"`` additionally re-masks, with probability 1, every block that
    currently shows a visible mismatch. This is **not** marginal-preserving: the
    re-mask probability now depends on the state. It is included because uniform
    re-masking cannot in practice clear a broken block -- doing so requires every
    offending position to be drawn in the same step, probability ``eta**k`` -- while the
    feasibility gate meanwhile sets that block's tilt to zero, so its re-revealed
    positions are written unguided. Uniform correctors therefore spend denoiser calls
    re-proposing intact blocks and injecting fresh damage into broken ones.
    """
    batch_size, seq_length = x.shape
    device = x.device
    u_all = torch.rand((batch_size, seq_length), device=device, generator=generator)
    remask = u_all < eta

    if (block_aware or mode == "repair") and block_local:
        u_blk = torch.rand(
            (batch_size, len(block_local)), device=device, generator=generator
        )
        cons_state = x[:, cons_pos]
        visible_ok = (cons_state == MASK_ID) | (cons_state == cons_target.unsqueeze(0))
        for b, idx in enumerate(block_local):
            abs_pos = cons_pos[idx]
            take = u_blk[:, b] < eta if block_aware else remask[:, abs_pos].any(dim=1)
            if mode == "repair":
                take = take | ~visible_ok[:, idx].all(dim=1)
            remask[:, abs_pos] = take.unsqueeze(1)

    return torch.where(remask & (x != MASK_ID), torch.full_like(x, MASK_ID), x)


@torch.no_grad()
def sample_block_dfm(
    model: nn.Module,
    num_samples: int,
    constraints: ConstraintSet,
    structure: BlockStructure,
    *,
    num_steps: int = 32,
    gamma: float | None = None,
    w_ref: float | None = None,
    timing: TimingMode = "independent",
    value: ValueMode = "joint",
    policy: PolicyFn | None = None,
    corrector_eta: float = 0.0,
    corrector_steps: int = 0,
    corrector_mode: str = "uniform",
    corrector_block_aware: bool = True,
    batch_size: int | None = None,
    device: torch.device | str | None = None,
    seed: int | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, BlockSamplerDiagnostics]:
    """Sample under a programmed block structure.

    Exactly one of ``gamma`` (applied to every block) or ``w_ref`` (per-block gamma
    calibrated to block size) must be given.

    ``corrector_mode`` selects ``"uniform"`` (state-independent, exactly
    marginal-preserving) or ``"repair"`` (also re-masks blocks that currently show a
    visible mismatch; targeted, but no longer marginal-preserving).

    ``corrector_steps`` > 0 makes generation *reversible*: after each predictor step,
    that many remasking corrector steps run, each re-masking a fraction
    ``corrector_eta`` of revealed positions and re-revealing them (see
    :func:`corrector_rates`). This costs denoiser calls -- total NFE is
    ``num_steps * (1 + corrector_steps)`` -- so corrector arms must be compared against
    predictor-only arms on the *call* axis, not the step axis. ``corrector_steps = 0``
    (the default) is the irreversible sampler, bit-for-bit unchanged.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1, got {num_steps}")
    if gamma is not None and w_ref is not None:
        raise ValueError("provide at most one of gamma or w_ref")
    if structure.w_refs is not None:
        if gamma is not None:
            raise ValueError("cannot combine raw gamma with per-block structure.w_refs")
    elif (gamma is None) == (w_ref is None):
        raise ValueError("provide exactly one of gamma or w_ref")

    structure.validate(constraints)
    if policy is None:
        policy = constant_policy(0.0 if timing == "independent" else 1.0)

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    generator = _make_generator(dev, seed)
    batch_size = batch_size or num_samples

    cons_pos = torch.tensor(constraints.positions, dtype=torch.long, device=dev)
    cons_target = torch.tensor(
        np.asarray(constraints.target_ids), dtype=torch.long, device=dev
    )
    local = structure.local_blocks(constraints)
    block_local = [torch.tensor(b, dtype=torch.long, device=dev) for b in local]

    if structure.w_refs is not None:
        gamma_list = [
            gamma_from_w_ref(float(w_b), len(b))
            for w_b, b in zip(structure.w_refs, local, strict=True)
        ]
    elif gamma is not None:
        if gamma < 0.0:
            raise ValueError(f"gamma must be non-negative, got {gamma}")
        gamma_list = [float(gamma)] * structure.num_blocks
    else:
        gamma_list = [gamma_from_w_ref(float(w_ref), len(b)) for b in local]
    gammas = torch.tensor(gamma_list, dtype=torch.float64, device=dev)

    grid = time_grid(num_steps, device=dev)
    sum_masked = np.zeros(num_steps, dtype=np.float64)
    sum_cons_masked = np.zeros(num_steps, dtype=np.float64)
    sum_mismatch = np.zeros(num_steps, dtype=np.float64)
    sum_w = np.zeros((num_steps, structure.num_blocks), dtype=np.float64)
    sum_first_mm_block = np.zeros(structure.num_blocks, dtype=np.float64)
    first_mismatch_chunks: list[np.ndarray] = []
    num_calls = 0

    was_training = model.training
    model.eval()
    start_time = time.perf_counter()
    try:
        chunks: list[Tensor] = []
        remaining = num_samples
        while remaining > 0:
            bs = min(batch_size, remaining)
            x = torch.full(
                (bs, constraints.seq_length), MASK_ID, dtype=torch.long, device=dev
            )
            first_mm = torch.full((bs,), -1, dtype=torch.long, device=dev)
            first_mm_block = torch.zeros(
                (bs, structure.num_blocks), dtype=torch.bool, device=dev
            )

            for k in range(num_steps):
                t_k = float(grid[k].item())
                d_k = float(reveal_probability(grid[k], grid[k + 1]).item())
                probs = torch.softmax(model(x, grid[k]), dim=-1)
                num_calls += 1

                x, info = _block_step_update(
                    x=x,
                    probs=probs,
                    t_k=t_k,
                    d_k=d_k,
                    is_final_step=(k == num_steps - 1),
                    cons_pos=cons_pos,
                    cons_target=cons_target,
                    block_local=block_local,
                    gammas=gammas,
                    abort=structure.abort,
                    timing=timing,
                    value=value,
                    policy=policy,
                    generator=generator,
                    time_windows=structure.time_windows,
                )

                # Recorded before any corrector runs, so mean_masked_fraction[k] is the
                # density entering step k (nominally 1 - t_k) and remains the quantity
                # the mask-survival invariant is checked against.
                pred_info = info

                for _ in range(corrector_steps):
                    if corrector_eta <= 0.0:
                        break
                    nominal_masked = 1.0 - float(grid[k + 1].item())
                    a, b, t_eff = corrector_rates(nominal_masked, corrector_eta)
                    if a <= 0.0:
                        break
                    x = _remask(
                        x,
                        a,
                        cons_pos,
                        block_local,
                        cons_target,
                        mode=corrector_mode,
                        block_aware=corrector_block_aware,
                        generator=generator,
                    )
                    if corrector_mode == "repair":
                        # State-dependent re-masking, so the analytic rates no longer
                        # apply: re-derive them from the density actually produced.
                        actual = float((x == MASK_ID).to(torch.float64).mean().item())
                        t_eff = 1.0 - actual
                        b = 1.0 - nominal_masked / actual if actual > 0.0 else 0.0
                        b = float(min(max(b, 0.0), 1.0))
                    t_tensor = torch.tensor(t_eff, device=dev, dtype=grid.dtype)
                    probs = torch.softmax(model(x, t_tensor), dim=-1)
                    x, info = _block_step_update(
                        x=x,
                        probs=probs,
                        t_k=t_eff,
                        d_k=b,
                        is_final_step=(b >= 1.0),
                        cons_pos=cons_pos,
                        cons_target=cons_target,
                        block_local=block_local,
                        gammas=gammas,
                        abort=structure.abort,
                        timing=timing,
                        value=value,
                        policy=policy,
                        generator=generator,
                        time_windows=structure.time_windows,
                    )
                    num_calls += 1

                # A mismatch that a corrector step later repaired is no longer the
                # sequence's fate, so first-mismatch is recomputed from the live state
                # rather than latched forever as in the irreversible sampler.
                newly_mm = info["next_mismatch"] & (first_mm < 0)
                if corrector_steps > 0 and corrector_eta > 0.0:
                    still_broken = info["next_mismatch"]
                    first_mm = torch.where(
                        newly_mm, torch.full_like(first_mm, k), first_mm
                    )
                    first_mm = torch.where(
                        ~still_broken, torch.full_like(first_mm, -1), first_mm
                    )
                    first_mm_block = torch.where(
                        newly_mm.unsqueeze(1), info["next_block_mismatch"], first_mm_block
                    )
                    first_mm_block = torch.where(
                        ~still_broken.unsqueeze(1),
                        torch.zeros_like(first_mm_block),
                        first_mm_block,
                    )
                else:
                    first_mm = torch.where(newly_mm, torch.full_like(first_mm, k), first_mm)
                    first_mm_block = torch.where(
                        newly_mm.unsqueeze(1), info["next_block_mismatch"], first_mm_block
                    )

                if return_diagnostics:
                    sum_masked[k] += float(pred_info["masked_frac"].sum().item())
                    sum_cons_masked[k] += float(pred_info["cons_masked_frac"].sum().item())
                    sum_mismatch[k] += float(info["next_mismatch"].sum().item())
                    sum_w[k] += info["w_blocks"].sum(dim=0).cpu().numpy()

            chunks.append(x)
            if return_diagnostics:
                first_mismatch_chunks.append(first_mm.cpu().numpy())
                sum_first_mm_block += first_mm_block.sum(dim=0).cpu().numpy()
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

    diag = BlockSamplerDiagnostics(
        num_samples=num_samples,
        num_steps=num_steps,
        num_blocks=structure.num_blocks,
        elapsed_seconds=elapsed,
        ms_per_seq=1000.0 * elapsed / num_samples,
        denoiser_calls_per_seq=num_steps * (1 + (corrector_steps if corrector_eta > 0 else 0)),
        corrector_eta=float(corrector_eta),
        corrector_steps=int(corrector_steps),
        block_sizes=structure.sizes,
        gammas=tuple(gamma_list),
        mean_masked_fraction=(sum_masked / num_samples).tolist(),
        constrained_masked_fraction=(sum_cons_masked / num_samples).tolist(),
        mismatch_fraction=(sum_mismatch / num_samples).tolist(),
        mean_w_per_block=(sum_w / num_samples).tolist(),
        first_mismatch_step=np.concatenate(first_mismatch_chunks, axis=0),
        first_mismatch_block_fraction=(sum_first_mm_block / num_samples).tolist(),
    )
    return seqs, diag
