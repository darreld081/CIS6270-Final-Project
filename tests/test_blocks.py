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
from dfm.block_sampler import (
    _remask,
    corrector_rates,
    gamma_from_w_ref,
    sample_block_dfm,
)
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


# --- reversible generation: the remasking corrector ------------------------------


def test_corrector_rates_restore_the_marginal() -> None:
    """m' * (1 - b) == m for every masked fraction and every eta."""
    for m in (0.0, 0.1, 0.5, 0.9, 1.0):
        for eta in (0.05, 0.25, 0.5, 1.0):
            a, b, t_eff = corrector_rates(m, eta)
            m_prime = m + (1.0 - m) * eta
            assert m_prime * (1.0 - b) == pytest.approx(m, abs=1e-12)
            # The denoiser is queried at the time matching the re-masked density.
            assert t_eff == pytest.approx(1.0 - m_prime)
            assert 0.0 <= b <= 1.0
    with pytest.raises(ValueError):
        corrector_rates(0.5, 1.5)


def test_corrector_is_a_noop_when_disabled(grammar: ConstraintSet) -> None:
    """corrector_steps=0 and eta=0 leave the irreversible sampler bit-for-bit alone."""
    model = TinyDenoiser()
    base = sample_block_dfm(
        model, 16, grammar, one_block(grammar), num_steps=8, w_ref=0.9,
        batch_size=16, seed=5,
    )
    for kwargs in ({"corrector_steps": 0, "corrector_eta": 0.5},
                   {"corrector_steps": 3, "corrector_eta": 0.0}):
        same = sample_block_dfm(
            model, 16, grammar, one_block(grammar), num_steps=8, w_ref=0.9,
            batch_size=16, seed=5, **kwargs,
        )
        assert np.array_equal(base, same)


@pytest.mark.parametrize("block_aware", [True, False], ids=["block_move", "site_move"])
def test_mask_survival_preserved_under_corrector(block_aware: bool) -> None:
    """The corrector may revise committed bases without disturbing the mask path."""
    constraints = ConstraintSet(
        elements=(
            Element(name="a", motif="CTG", start=4),
            Element(name="b", motif="GATA", start=14),
        ),
        seq_length=SHORT_LEN,
        name="short",
    )
    structure = per_element_blocks(constraints)
    model = TinyDenoiser(seq_length=SHORT_LEN)
    num_steps, n = 8, 4096

    observed = np.zeros(num_steps, dtype=np.float64)
    for k_stop in range(num_steps):
        _, diag = sample_block_dfm(
            model, n, constraints, structure, num_steps=num_steps, w_ref=0.9,
            timing="shared", value="joint", policy=constant_policy(0.85),
            corrector_eta=0.3, corrector_steps=2, corrector_block_aware=block_aware,
            batch_size=n, seed=200 + k_stop, return_diagnostics=True,
        )
        observed[k_stop] = diag.mean_masked_fraction[k_stop]

    expected = 1.0 - time_grid(num_steps).numpy()[:num_steps]
    assert np.allclose(observed, expected, atol=0.02), f"{observed} vs {expected}"


def test_corrector_counts_its_denoiser_calls(grammar: ConstraintSet) -> None:
    model = TinyDenoiser()
    _, diag = sample_block_dfm(
        model, 8, grammar, one_block(grammar), num_steps=8, w_ref=0.9,
        corrector_eta=0.25, corrector_steps=2, batch_size=8, seed=1,
        return_diagnostics=True,
    )
    assert diag.denoiser_calls_per_seq == 8 * (1 + 2)
    assert diag.to_dict()["corrector_eta"] == pytest.approx(0.25)


def test_repair_mode_clears_every_broken_block(grammar: ConstraintSet) -> None:
    """A repair re-mask must leave no block holding a visible mismatch.

    This is a *mechanism* test, not a benefit test. Whether reversibility improves the
    final samples depends on how informative the denoiser's proposals are and is an
    empirical question for the experiment, not something to assert here.
    """
    structure = per_element_blocks(grammar)
    local = [torch.tensor(b, dtype=torch.long) for b in structure.local_blocks(grammar)]
    cons_pos = torch.tensor(grammar.positions, dtype=torch.long)
    cons_target = torch.tensor(np.asarray(grammar.target_ids), dtype=torch.long)

    # Start from fully-correct sequences, then corrupt one base in each element.
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.integers(0, 4, size=(64, grammar.seq_length)).astype(np.int64))
    x[:, cons_pos] = cons_target.unsqueeze(0)
    for element in grammar.elements:
        bad = (cons_target[grammar.position_index[element.start]] + 1) % NUM_BASES
        x[:32, element.start] = bad

    out = _remask(
        x, 0.0, cons_pos, local, cons_target,
        mode="repair", block_aware=False, generator=None,
    )
    state = out[:, cons_pos]
    visible_ok = (state == MASK_ID) | (state == cons_target.unsqueeze(0))
    assert visible_ok.all(), "repair mode left a visible mismatch in place"
    # Intact sequences are untouched at eta = 0; only the broken ones are re-masked.
    assert (out[32:] == x[32:]).all()
    assert (out[:32, cons_pos] == MASK_ID).any()


def test_uniform_corrector_cannot_clear_a_broken_block(grammar: ConstraintSet) -> None:
    """The failure mode that motivates repair mode: uniform re-masking leaves damage.

    Clearing a block with k broken positions requires drawing all k in one step, so at
    small eta the mismatch persists, the feasibility gate holds that block's tilt at
    zero, and its re-revealed positions are written unguided.
    """
    structure = per_element_blocks(grammar)
    local = [torch.tensor(b, dtype=torch.long) for b in structure.local_blocks(grammar)]
    cons_pos = torch.tensor(grammar.positions, dtype=torch.long)
    cons_target = torch.tensor(np.asarray(grammar.target_ids), dtype=torch.long)

    rng = np.random.default_rng(1)
    x = torch.from_numpy(rng.integers(0, 4, size=(512, grammar.seq_length)).astype(np.int64))
    x[:, cons_pos] = cons_target.unsqueeze(0)
    x[:, grammar.elements[0].start] = (cons_target[0] + 1) % NUM_BASES

    gen = torch.Generator().manual_seed(0)
    out = _remask(
        x, 0.1, cons_pos, local, cons_target,
        mode="uniform", block_aware=False, generator=gen,
    )
    first = out[:, grammar.elements[0].start]
    still_broken = (first != MASK_ID).float().mean().item()
    assert still_broken > 0.8, "uniform re-masking should rarely touch the broken base"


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
