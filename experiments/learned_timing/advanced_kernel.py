"""K562 benchmark interventions with fixed per-position reveal probabilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sampler_experiment import GUIDANCE, MASK_ID, STEPS, Replay, load_policy, rng
from dfm.path import reveal_probability


@dataclass(frozen=True)
class Action:
    timing: int = 0
    coupling: int = 0
    strength: float = 1.0
    schedule: float = 1.0


def fixed(action):
    def policy(state):
        return action

    return policy


CONTROL = fixed(Action())


def model_state(replay, x, p, step):
    motif = x[:, replay.positions]
    masked = motif == MASK_ID
    target_p = p[:, replay.positions].double().gather(
        2, replay.target.expand(len(x), -1).unsqueeze(2),
    ).squeeze(2)
    feasible = (masked | (motif == replay.target)).all(1) & masked.any(1)
    residual = torch.where(masked, target_p, 1.0).prod(1) * feasible
    return {
        "step": step, "masked": masked, "target_p": target_p, "feasible": feasible,
        "left": masked[:, replay.first].sum(1), "right": masked[:, replay.second].sum(1),
        "residual": residual,
    }


def stratified_reveals(masked, u_group, u_position, probability):
    """Round the expected count stochastically and select a uniform subset."""
    count = (masked.sum(1) * probability + u_group).floor().long()
    ranks = u_position.masked_fill(~masked, float("inf")).argsort(1).argsort(1)
    return masked & (ranks < count[:, None])


class Benchmark(Replay):
    def advance(self, x, p, step, state, action, generator, extra_generator):
        """Keep all baseline draws in the repository kernel's order."""
        batch_size = len(x)
        masked = state["masked"]
        base = torch.multinomial(p.reshape(-1, p.shape[-1]), 1, generator=generator).reshape_as(x)
        target_weight = (GUIDANCE * state["residual"] * action.strength)
        target_weight = target_weight / (1 + target_weight)
        value_coin = torch.rand(batch_size, dtype=torch.float64, generator=generator)[:, None]
        target = self.target.expand(batch_size, -1)
        base_motif = base[:, self.positions]
        joint = torch.where(value_coin < target_weight[:, None], target, base_motif)

        if torch.as_tensor(action.coupling).any():
            # Draw from the denoiser conditional on choosing a non-target letter.
            residual_p = p[:, self.positions].clone()
            residual_p.scatter_(2, target.unsqueeze(2), 0)
            empty = residual_p.sum(2, keepdim=True) == 0
            residual_p = torch.where(empty, torch.ones_like(residual_p), residual_p)
            alternatives = torch.multinomial(residual_p.reshape(-1, p.shape[-1]), 1,
                                             generator=extra_generator).reshape_as(target)
            target_p = target_weight[:, None] + (1 - target_weight[:, None]) * state["target_p"]
            coupled = torch.where(value_coin < target_p, target, alternatives)
            use_coupling = torch.as_tensor(action.coupling).expand(batch_size).bool() & state["feasible"]
            joint = torch.where(use_coupling[:, None], coupled, joint)

        torch.rand(batch_size, dtype=torch.float64, generator=generator)
        base[:, self.positions] = joint
        if step == STEPS - 1:
            return torch.where(x == MASK_ID, base, x)

        d = float(reveal_probability(self.grid[step], self.grid[step + 1]))
        reveal = torch.rand(x.shape, generator=generator) < d
        group_coin = torch.rand(batch_size, generator=generator)
        position_coins = torch.rand(masked.shape, generator=generator)
        schedule = torch.as_tensor(action.schedule, dtype=torch.float32).expand(batch_size)
        motif_d = torch.full_like(schedule, d)
        if (schedule != 1).any():
            a, b = self.grid[step] ** schedule, self.grid[step + 1] ** schedule
            motif_d = torch.where(schedule == 1, motif_d, reveal_probability(a, b))
        independent = masked & (position_coins < motif_d[:, None])
        shared = masked & (group_coin[:, None] < motif_d[:, None])
        timing = torch.as_tensor(action.timing).expand(batch_size)
        timing = torch.where(state["feasible"] & (masked.sum(1) > 1), timing, 0)
        reveal_motif = torch.where((timing == 1)[:, None], shared, independent)
        if (timing == 2).any():
            stratified = stratified_reveals(masked, group_coin, position_coins, motif_d)
            reveal_motif = torch.where((timing == 2)[:, None], stratified, reveal_motif)
        if (timing >= 3).any():
            # Keep the independent draw's reveal count and change which positions are selected.
            uniform = torch.rand(masked.shape, dtype=torch.float64, generator=extra_generator).clamp_(1e-12, 1 - 1e-12)
            jitter = -(-uniform.log()).log()
            coefficient = torch.where(timing == 3, 1.5, 6.0)[:, None]
            order = (coefficient * state["target_p"].clamp_min(1e-12).log() + jitter)
            ranks = order.masked_fill(~masked, -float("inf")).argsort(1, descending=True).argsort(1)
            ranked = masked & (ranks < independent.sum(1)[:, None])
            reveal_motif = torch.where((timing >= 3)[:, None], ranked, reveal_motif)
        reveal[:, self.positions] = reveal_motif
        return torch.where(reveal & (x == MASK_ID), base, x)

    def generate_advanced(self, seed, count, policy):
        generator, extra = rng(seed), rng(seed + 10_000_000)
        x = torch.full((count, self.spec.seq_length), MASK_ID, dtype=torch.long)
        action_counts = torch.zeros(6, dtype=torch.long)
        for step in range(STEPS):
            p = self.predict(x, step)
            state = model_state(self, x, p, step)
            action = policy(state)
            active = state["feasible"]
            timing_eligible = active & (state["masked"].sum(1) > 1) & (step < STEPS - 1)
            timing = torch.as_tensor(action.timing)
            action_counts += torch.stack(((timing_eligible & (timing == 1)).sum(),
                                          (timing_eligible & (timing == 2)).sum(),
                                          (active & torch.as_tensor(action.coupling).bool()).sum(),
                                          (active & (torch.as_tensor(action.strength) != 1)).sum(),
                                          (active & (step < STEPS - 1) & (torch.as_tensor(action.schedule) != 1)).sum(),
                                          (timing_eligible & (timing >= 3)).sum()))
            x = self.advance(x, p, step, state, action, generator, extra)
        assert not (x == MASK_ID).any()
        names = ("shared", "stratified", "coupled", "adjusted_strength", "schedule_changes", "ranked")
        return x.to(torch.int8).numpy(), {key: value for key, value in zip(names, action_counts.tolist())
                                          if key not in {"schedule_changes", "ranked"} or value}


def original_qwen(path):
    table, _ = load_policy(path)

    def policy(state):
        timing = table(state["step"] / STEPS, state["left"], state["right"], state["residual"]).long()
        return Action(timing)

    return policy
