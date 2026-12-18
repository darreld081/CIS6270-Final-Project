"""Common target-event coupling for PepDFM's revisable categorical updates.

Unlike the DNA sampler, this module has no mask token or irreversible-mismatch
fallback. It supports the native 24-token distribution, including special tokens.
"""
from __future__ import annotations
import torch
from torch import Tensor


def common_target_draw(probabilities: Tensor, targets: Tensor, *, generator=None) -> Tensor:
    """Draw with shared target indicators and unchanged categorical marginals.

    probabilities: (batch, sites, alphabet), normalized categorical probabilities.
    targets: (sites,) or (batch, sites), designating one preferred token per site.
    Each sequence gets its own shared uniform, independently of other sequences.
    Residual letters are independently drawn conditional on being non-target.
    """
    if probabilities.ndim != 3:
        raise ValueError('Expected (batch, sites, alphabet) probabilities')
    b, m, a = probabilities.shape
    if min(b, m, a) < 1:
        raise ValueError('All dimensions must be positive')
    p = probabilities.to(torch.float64)
    if not torch.isfinite(p).all() or (p < 0).any():
        raise ValueError('Probabilities must be finite and nonnegative')
    if not torch.allclose(p.sum(-1), torch.ones_like(p[..., 0]), atol=1e-6, rtol=1e-6):
        raise ValueError('Probabilities must sum to one')
    target = torch.as_tensor(targets, device=p.device, dtype=torch.long)
    if target.shape == (m,):
        target = target.expand(b, m)
    if target.shape != (b, m) or (target < 0).any() or (target >= a).any():
        raise ValueError('Targets must have shape (sites,) or (batch, sites) and be in the alphabet')
    u = p.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    residual = p.clone().scatter_(-1, target.unsqueeze(-1), 0)
    weights = torch.where(residual.sum(-1, keepdim=True) > 0, residual, torch.ones_like(residual))
    alternatives = torch.multinomial(weights.reshape(-1, a), 1, generator=generator).reshape(b, m)
    v = torch.rand((b, 1), device=p.device, dtype=torch.float64, generator=generator)
    return torch.where(v < u, target, alternatives)


def native_attempt_probability(t: float, dt: float, *, final: bool = False) -> float:
    """Native quadratic-path, zero-divergence-free PepDFM update probability.

    For a proposed endpoint different from the current token, the native
    intensity is alpha'(t)/(1-alpha(t)) = 2*t/(1-t*t). Proposing the current
    token is a no-op. The upstream solver replaces all sites on its final step.
    """
    if not (0 <= t < 1) or dt < 0:
        raise ValueError('Require 0 <= t < 1 and dt >= 0')
    if final:
        return 1.0
    return float(-torch.expm1(torch.tensor(-dt * 2 * t / (1-t*t), dtype=torch.float64)))


def coupled_property_updates(current: Tensor, candidates: Tensor, jump_probabilities: Tensor,
                             *, generator=None) -> Tensor:
    """Couple property-selected stay/update distributions at several positions.

    A designated candidate comes from the original property scorer/hypercone
    filter. Each position keeps its original update probability. This only has
    a nontrivial dependence effect when several positions are selected together;
    the original one-position MOG-DFM update is a required control.
    """
    if current.shape != candidates.shape or current.shape != jump_probabilities.shape:
        raise ValueError('Current tokens, candidates and jump probabilities must have equal shapes')
    if current.ndim != 2:
        raise ValueError('Expected (batch, sites) arrays')
    if not torch.isfinite(jump_probabilities).all() or ((jump_probabilities < 0) | (jump_probabilities > 1)).any():
        raise ValueError('Update probabilities must lie in [0,1]')
    uniform = torch.rand((len(current), 1), device=current.device, dtype=torch.float64, generator=generator)
    return torch.where(uniform < jump_probabilities, candidates, current)
