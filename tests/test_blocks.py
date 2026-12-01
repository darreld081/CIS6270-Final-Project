"""Stage 3 tests: programmed block structures and the block-structured sampler.

Two claims are asserted here:

1. **Regression**: the one-block structure over a two-element grammar built from a
   :class:`MotifSpec` reproduces the Stage 2 sampler bit-for-bit under the same seed,
   so all previously reported results remain the ``one_block`` arm of the new sampler.
2. **Safety**: for *any* accepted partition -- including adversarial ones that scatter
   mutually-constraining positions across blocks -- every position keeps marginal
   reveal probability ``d_k``, i.e. ``Pr(X_{k,i} = M) = 1 - t_k``. An untrusted
   LLM-authored structure can degrade quality but cannot break the mask path.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from dfm.alphabet import MASK_ID, NUM_BASES, SEQ_LENGTH
from dfm.block_sampler import gamma_from_w_ref, sample_block_dfm
from dfm.blocks import (
    BlockStructure,
    BlockStructureError,
    enumerate_element_partitions,
    independent_blocks,
    one_block,
    per_element_blocks,
)
from dfm.constraints import ConstraintSet, Element, composite_plus_gata_grammar
from dfm.guided_sampler import constant_policy, sample_motif_dfm
from dfm.motif import default_tal1_motif
from dfm.path import time_grid

SHORT_LEN = 24


class TinyDenoiser(nn.Module):
    """Deterministic stand-in denoiser: fixed logits shaped by position and time."""

    def __init__(self, seq_length: int = SEQ_LENGTH) -> None:
        super().__init__()
        self.seq_length = seq_length
        gen = torch.Generator().manual_seed(1234)
        self.register_buffer("bias", torch.randn(seq_length, NUM_BASES, generator=gen))
        # A parameter so samplers can infer the device from model.parameters().
        self.scale = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        b, length = x.shape
        t_val = float(t.reshape(-1)[0].item()) if torch.is_tensor(t) else float(t)
        masked = (x == MASK_ID).float().unsqueeze(-1)
        logits = self.bias[:length].unsqueeze(0).expand(b, length, NUM_BASES).clone()
        return logits * (0.5 + t_val) + masked * 0.1


@pytest.fixture
def grammar() -> ConstraintSet:
    return ConstraintSet.from_motif_spec(default_tal1_motif())


# --- structural validation --------------------------------------------------------


def test_from_motif_spec_matches_spec_positions(grammar: ConstraintSet) -> None:
    spec = default_tal1_motif()
    assert grammar.positions == spec.positions
    assert np.array_equal(np.asarray(grammar.target_ids), np.asarray(spec.target_ids))


def test_builders_are_valid_partitions(grammar: ConstraintSet) -> None:
    for build in (independent_blocks, one_block, per_element_blocks):
        structure = build(grammar)
        assert sorted(structure.positions) == sorted(grammar.positions)
    assert one_block(grammar).num_blocks == 1
    assert per_element_blocks(grammar).num_blocks == 2
    assert independent_blocks(grammar).num_blocks == grammar.num_positions


def test_rejects_non_partition(grammar: ConstraintSet) -> None:
    pos = list(grammar.positions)
    with pytest.raises(BlockStructureError, match="missing"):
        BlockStructure(blocks=(tuple(pos[:-1]),)).validate(grammar)
    with pytest.raises(BlockStructureError, match="more than one block"):
        BlockStructure(blocks=(tuple(pos), (pos[0],))).validate(grammar)
    with pytest.raises(BlockStructureError, match="not-constrained"):
        BlockStructure(blocks=(tuple(pos) + (0,),)).validate(grammar)
    with pytest.raises(BlockStructureError, match="abort"):
        BlockStructure(blocks=(tuple(pos),), abort="sometimes")  # type: ignore[arg-type]


def test_enumerate_element_partitions_is_bell_number() -> None:
    three = composite_plus_gata_grammar()
    parts = enumerate_element_partitions(three)
    assert len(parts) == 5  # Bell(3)
    assert len({p.name for p in parts}) == 5
    for p in parts:
        p.validate(three)


def test_gamma_from_w_ref_round_trips() -> None:
    for size in (3, 4, 7):
        g = gamma_from_w_ref(0.9, size)
        r_ref = float(NUM_BASES) ** (-size)
        assert g * r_ref / (1.0 + g * r_ref) == pytest.approx(0.9)
    assert gamma_from_w_ref(0.0, 4) == 0.0


# --- regression against the Stage 2 sampler ---------------------------------------


@pytest.mark.parametrize("timing,value", [("independent", "joint"), ("shared", "joint")])
def test_one_block_matches_stage2_sampler(
    grammar: ConstraintSet, timing: str, value: str
) -> None:
    model = TinyDenoiser()
    spec = default_tal1_motif()
    kwargs = dict(num_steps=8, gamma=2.0e4, batch_size=16, seed=7)

    legacy = sample_motif_dfm(
        model, 16, spec, timing=timing, value=value, policy=constant_policy(0.7), **kwargs
    )
    blocked = sample_block_dfm(
        model,
        16,
        grammar,
        one_block(grammar),
        timing=timing,
        value=value,
        policy=constant_policy(0.7),
        **kwargs,
    )
    assert np.array_equal(legacy, blocked), "one-block structure must reproduce Stage 2"


def test_independent_value_mode_matches_stage2(grammar: ConstraintSet) -> None:
    model = TinyDenoiser()
    legacy = sample_motif_dfm(
        model,
        16,
        default_tal1_motif(),
        num_steps=8,
        gamma=2.0e4,
        timing="independent",
        value="independent",
        batch_size=16,
        seed=3,
    )
    blocked = sample_block_dfm(
        model,
        16,
        grammar,
        one_block(grammar),
        num_steps=8,
        gamma=2.0e4,
        timing="independent",
        value="independent",
        batch_size=16,
        seed=3,
    )
    assert np.array_equal(legacy, blocked)


# --- the safety guarantee ---------------------------------------------------------


def _adversarial_structure(constraints: ConstraintSet) -> BlockStructure:
    """Interleave mutually-constraining positions across blocks (a bad program)."""
    pos = list(constraints.positions)
    return BlockStructure(
        blocks=(tuple(pos[0::2]), tuple(pos[1::2])),
        name="adversarial_interleaved",
        rationale="Deliberately splits each element across two blocks.",
    ).validate(constraints)


def _mask_survival(
    structure: BlockStructure, constraints: ConstraintSet, num_steps: int, n: int
) -> np.ndarray:
    """Empirical Pr(masked) per step, recorded by truncating the reveal schedule."""
    model = TinyDenoiser(seq_length=constraints.seq_length)
    survival = np.zeros(num_steps, dtype=np.float64)
    for k_stop in range(num_steps):
        seqs = sample_block_dfm(
            model,
            n,
            constraints,
            structure,
            num_steps=num_steps,
            w_ref=0.9,
            timing="shared",
            value="joint",
            policy=constant_policy(0.85),
            batch_size=n,
            seed=100 + k_stop,
            return_diagnostics=True,
        )[1]
        survival[k_stop] = seqs.mean_masked_fraction[k_stop]
    return survival


@pytest.mark.parametrize(
    "build",
    [one_block, per_element_blocks, independent_blocks, _adversarial_structure],
    ids=["one_block", "per_element", "independent", "adversarial"],
)
def test_mask_survival_preserved_for_any_structure(build) -> None:
    """Pr(X_k = M) = 1 - t_k for every programmed structure, good or adversarial."""
    constraints = ConstraintSet(
        elements=(
            Element(name="a", motif="CTG", start=4),
            Element(name="b", motif="GATA", start=14),
        ),
        seq_length=SHORT_LEN,
        name="short",
    )
    structure = build(constraints)
    num_steps, n = 8, 4096
    observed = _mask_survival(structure, constraints, num_steps, n)
    grid = time_grid(num_steps).numpy()
    expected = 1.0 - grid[:num_steps]
    assert np.allclose(observed, expected, atol=0.02), (
        f"mask survival violated for {structure.name}: {observed} vs {expected}"
    )


def test_constrained_positions_fully_resolved(grammar: ConstraintSet) -> None:
    model = TinyDenoiser()
    seqs = sample_block_dfm(
        model,
        32,
        grammar,
        _adversarial_structure(grammar),
        num_steps=8,
        w_ref=0.9,
        timing="shared",
        value="joint",
        policy=constant_policy(1.0),
        batch_size=32,
        seed=11,
    )
    assert not (seqs == MASK_ID).any()
    assert seqs.shape == (32, grammar.seq_length)
