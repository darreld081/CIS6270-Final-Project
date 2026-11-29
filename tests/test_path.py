from __future__ import annotations

import math

import torch

from dfm.alphabet import MASK_ID, NUM_BASES
from dfm.path import (
    masked_cross_entropy,
    reveal_probability,
    sample_t,
    sample_x_t,
    time_grid,
)


def test_sample_x_t_boundary_and_marginal_mask_rate():
    x_1 = torch.zeros((2000, 50), dtype=torch.long)

    # t = 0 -> everything masked
    x_0 = sample_x_t(x_1, 0.0)
    assert (x_0 == MASK_ID).all()

    # t = 1 -> nothing masked
    x_clean = sample_x_t(x_1, 1.0)
    assert torch.equal(x_clean, x_1)

    # Interior t -> empirical masked fraction matches (1 - t)
    for t_val in (0.25, 0.7):
        gen = torch.Generator().manual_seed(42)
        x_t = sample_x_t(x_1, t_val, generator=gen)
        masked_frac = (x_t == MASK_ID).float().mean().item()
        assert abs(masked_frac - (1.0 - t_val)) < 0.01


def test_sample_t_range():
    gen = torch.Generator().manual_seed(0)
    t = sample_t(1024, generator=gen)
    assert t.shape == (1024,)
    assert (t >= 0.0).all() and (t < 1.0).all()


def test_masked_cross_entropy_unmasked_zero_and_uniform_value():
    x_1 = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)
    logits = torch.zeros((2, 4, NUM_BASES), dtype=torch.float32)

    # All visible -> contributes exact zero
    assert masked_cross_entropy(logits, x_1, x_1).item() == 0.0

    # Uniform logits over 4 bases with masks -> exact log(4)
    x_t = x_1.clone()
    x_t[:, :2] = MASK_ID
    loss = masked_cross_entropy(logits, x_1, x_t).item()
    assert math.isclose(loss, math.log(NUM_BASES), rel_tol=1e-5)


def test_time_grid_and_reveal_probability():
    for steps in (1, 16, 128):
        grid = time_grid(steps)
        assert grid.shape == (steps + 1,)
        assert grid[0].item() == 0.0
        assert grid[-1].item() == 1.0

        for k in range(steps):
            d_k = reveal_probability(grid[k], grid[k + 1]).item()
            assert 0.0 <= d_k <= 1.0
        assert math.isclose(
            reveal_probability(grid[-2], grid[-1]).item(), 1.0, abs_tol=1e-6
        )
