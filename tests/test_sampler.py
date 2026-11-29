from __future__ import annotations

import numpy as np
import torch
from torch import nn

from dfm.alphabet import MASK_ID, NUM_BASES, SEQ_LENGTH
from dfm.path import reveal_probability, time_grid
from dfm.sampler import sample


class _UniformDummyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        return torch.zeros(
            (x.shape[0], x.shape[1], NUM_BASES),
            device=x.device,
            dtype=torch.float32,
        )


def test_sampler_produces_valid_deterministic_sequences():
    model = _UniformDummyDenoiser()
    s1 = sample(model, num_samples=16, seq_length=SEQ_LENGTH, num_steps=16, seed=123)
    s2 = sample(model, num_samples=16, seq_length=SEQ_LENGTH, num_steps=16, seed=123)

    assert s1.shape == (16, SEQ_LENGTH)
    assert s1.dtype == np.int8
    assert (s1 >= 0).all() and (s1 < NUM_BASES).all()
    assert not (s1 == MASK_ID).any()
    assert np.array_equal(s1, s2)


def test_empirical_mask_survival_matches_one_minus_t():
    """Verify the unguided reveal schedule preserves Pr(X_{k,i} = M) = 1 - t_k."""
    batch_size, seq_length, num_steps = 2000, 32, 16
    gen = torch.Generator().manual_seed(0)
    x = torch.full((batch_size, seq_length), MASK_ID, dtype=torch.long)
    grid = time_grid(num_steps)

    for k in range(num_steps):
        expected_masked = 1.0 - grid[k].item()
        empirical_masked = (x == MASK_ID).float().mean().item()
        assert abs(empirical_masked - expected_masked) < 0.01

        d_k = reveal_probability(grid[k], grid[k + 1])
        proposal = torch.randint(0, NUM_BASES, x.shape, generator=gen)
        reveal = (torch.rand(x.shape, generator=gen) < d_k) & (x == MASK_ID)
        x = torch.where(reveal, proposal, x)

    assert (x == MASK_ID).sum().item() == 0
