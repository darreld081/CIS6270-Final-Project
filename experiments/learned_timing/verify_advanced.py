"""Executable parity, marginal-probability, and replay checks for the benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from advanced_kernel import Action, Benchmark, CONTROL, model_state, stratified_reveals
from advanced_study import COUPLED_TIMING, replay_actions
from sampler_experiment import BASELINE, GUIDANCE, MASK_ID, STEPS, rng


@torch.inference_mode()
def verify(checkpoint):
    torch.set_num_threads(2)
    bench = Benchmark(checkpoint, "cpu", 8)
    original, _ = bench.generate(716, 8, BASELINE)
    control, _ = bench.generate_advanced(716, 8, CONTROL)
    np.testing.assert_array_equal(original, control)

    n = 25_000
    x = torch.zeros((n, bench.spec.seq_length), dtype=torch.long)
    x[:, bench.positions] = bench.target
    selected = bench.positions[:2]
    x[:, selected] = MASK_ID
    p = torch.full((*x.shape, 4), 0.25)
    for pos, target, probability in zip(selected, bench.target[:2], (0.003, 0.012)):
        p[:, pos, :] = (1 - probability) / 3
        p[:, pos, target] = probability
    state = model_state(bench, x, p, STEPS - 1)
    odds = GUIDANCE * state["residual"][0]
    weight = odds / (1 + odds)
    target_rates = weight + (1 - weight) * state["target_p"][0, :2]
    out = bench.advance(x, p, STEPS - 1, state, Action(coupling=1), rng(74), rng(75))
    hits = out[:, selected] == bench.target[:2]
    torch.testing.assert_close(hits.double().mean(0), target_rates, atol=0.012, rtol=0)
    torch.testing.assert_close(hits.all(1).double().mean(), target_rates.min(), atol=0.012, rtol=0)

    masks = torch.ones((n, 5), dtype=torch.bool)
    reveals = stratified_reveals(masks, torch.rand(n, generator=rng(31)),
                                 torch.rand(masks.shape, generator=rng(32)), torch.full((n,), 0.24))
    assert set(reveals.sum(1).tolist()) == {1, 2}
    torch.testing.assert_close(reveals.float().mean(0), torch.full((5,), 0.24), atol=0.012, rtol=0)

    x = torch.full((2, bench.spec.seq_length), MASK_ID, dtype=torch.long)
    p = bench.predict(x, 14)
    hits, deltas = replay_actions(bench, x, p, 14, 3, 11, COUPLED_TIMING)
    np.testing.assert_array_equal(np.array(hits)[:, 1:] - np.array(hits)[:, [0]], deltas)
    state = model_state(bench, x, p, 14)
    mixed = Action(coupling=1, schedule=torch.tensor([0.85, 1.2]))
    output = bench.advance(x, p, 14, state, mixed, rng(18), rng(19))
    for index, schedule in enumerate((0.85, 1.2)):
        single_schedule_output = bench.advance(x, p, 14, state, Action(coupling=1, schedule=schedule),
                                               rng(18), rng(19))
        torch.testing.assert_close(single_schedule_output[index], output[index])

    large = x[:1].expand(128, -1)
    proposals = p[:1].expand(128, -1, -1)
    state = model_state(bench, large, proposals, 8)
    independent = bench.advance(large, proposals, 8, state, Action(coupling=1), rng(40), rng(41))
    for strength in (3, 4):
        ranked = bench.advance(large, proposals, 8, state, Action(timing=strength, coupling=1), rng(40), rng(41))
        torch.testing.assert_close((ranked[:, bench.positions] != MASK_ID).sum(1),
                                   (independent[:, bench.positions] != MASK_ID).sum(1))
    print("Passed seeded control parity, reveal and letter marginals, conditional replay checks, and ranked reveal counts.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    verify(cli.parse_args().checkpoint)
