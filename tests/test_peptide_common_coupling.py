from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import numpy as np
import pytest
import torch

spec = spec_from_file_location('peptide_coupling_kernel', Path(__file__).parents[1] / 'experiments/pepDFM/common_coupling/kernel.py')
kernel = module_from_spec(spec)
spec.loader.exec_module(kernel)


@pytest.mark.parametrize('alphabet', [20, 24])
def test_peptide_common_marginals_and_target_bound(alphabet):
    b, m = 30000, 3
    p = np.random.default_rng(42).dirichlet(np.ones(alphabet), size=m)
    p = torch.tensor(p).expand(b, m, alphabet)
    targets = torch.tensor([0, 7, alphabet - 1])
    y = kernel.common_target_draw(p, targets, generator=torch.Generator().manual_seed(42))
    hits = y == targets
    u = p[0].gather(-1, targets[:, None]).squeeze(-1)
    torch.testing.assert_close(hits.double().mean(0), u, atol=.012, rtol=0)
    assert float(hits.all(1).double().mean()) == pytest.approx(float(u.min()), abs=.012)
    for i in range(m):
        empirical = torch.bincount(y[:, i], minlength=alphabet).double() / b
        torch.testing.assert_close(empirical, p[0, i], atol=.012, rtol=0)


def test_peptide_degenerate_targets_and_independent_sequences():
    p = torch.tensor([[[1., 0., 0.], [0., .3, .7], [.2, .5, .3]]]).expand(2000, -1, -1)
    target = torch.tensor([0, 0, 1])
    a = kernel.common_target_draw(p, target, generator=torch.Generator().manual_seed(4))
    b = kernel.common_target_draw(p, target, generator=torch.Generator().manual_seed(4))
    assert torch.equal(a, b)
    assert (a[:, 0] == 0).all()
    assert (a[:, 1] != 0).all()
    assert len(a.unique(dim=0)) > 2


def test_quadratic_peptide_schedule_and_final_projection():
    assert kernel.native_attempt_probability(0, .1) == 0
    assert kernel.native_attempt_probability(.5, .1) == pytest.approx(1-np.exp(-.1/ .75))
    assert kernel.native_attempt_probability(.99, .009, final=True) == 1


def test_property_event_coupling_preserves_update_rates():
    current = torch.zeros((30000, 3), dtype=torch.long)
    candidates = torch.tensor([4, 8, 15]).expand_as(current)
    rates = torch.tensor([.1, .4, .8]).double().expand_as(current)
    out = kernel.coupled_property_updates(current, candidates, rates, generator=torch.Generator().manual_seed(12))
    changed = out != current
    torch.testing.assert_close(changed.double().mean(0), rates[0], atol=.012, rtol=0)
    assert float(changed.all(1).double().mean()) == pytest.approx(.1, abs=.012)
    assert not (changed[:, 0] & ~changed[:, 1]).any()
    assert not (changed[:, 1] & ~changed[:, 2]).any()
