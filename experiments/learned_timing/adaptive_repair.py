"""One early repair opportunity for the fixed K562 motif benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from advanced_kernel import CONTROL, model_state
from advanced_study import read_json
from midpoint_repair_study import BONUSES, MIDPOINT, midpoint_draw
from path_count import training_slope
from repair_quality import incumbent
from sampler_experiment import HERE, MASK_ID, STEPS, checkpoint_sha256, rng, save_json
from dfm.motif import spanning_motif_kmer_counts

OUT = HERE / "results/adaptive_repair_v1"
WAIT, REDRAW, GUIDED, REOPEN = range(4)
CHOICES = ("wait", "redraw", "guided_redraw", "reopen")
FIRST, LAST, STRIDE = 3, 11, 3
REPEATS, STATES, PREFIXES = 12, 4, 128
FIT = {1: {0: tuple(range(6101, 6107)), 1: tuple(range(6111, 6117))},
       2: {0: tuple(range(6141, 6145)), 1: tuple(range(6151, 6155))}}
CAL = {1: {0: (6121, 6122), 1: (6131, 6132)},
       2: {0: (6161, 6162), 1: (6171, 6172)}}


@dataclass
class Track:
    x: torch.Tensor
    confidence: torch.Tensor
    action: torch.Tensor
    when: torch.Tensor

    def repeat(self, indices, times):
        return Track(*(x[indices].repeat_interleave(times, 0)
                       for x in (self.x, self.confidence, self.action, self.when)))


def initial(bench, n):
    return Track(torch.full((n, bench.spec.seq_length), MASK_ID, dtype=torch.long),
                 torch.full((n, len(bench.positions)), 0.25, dtype=torch.float64),
                 torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long))


def mismatches(bench, x):
    motif = x[:, bench.positions]
    return (motif != MASK_ID) & (motif != bench.target)


def repair_state(bench, track, step):
    wrong = mismatches(bench, track.x)
    count = wrong.sum(1)
    remaining = (track.x[:, bench.positions] == MASK_ID).sum(1)
    eligible = ((track.action == WAIT) & (count > 0) & (count <= 2) & (remaining > 0)
                & (FIRST <= step <= LAST))
    bits = (wrong * (1 << torch.arange(len(bench.positions)))).sum(1)
    confidence = track.confidence.masked_fill(~wrong, 1.0).amin(1)
    conf_bin = (confidence >= 0.20).long() + (confidence >= 0.30).long()
    phase = torch.full_like(count, max(0, (step - FIRST) // STRIDE))
    return eligible, torch.stack((phase, remaining, bits, conf_bin), dim=1)


def fixed_repair(action, first=FIRST):
    def policy(step, keys):
        return torch.full((len(keys),), action if step >= first else WAIT, dtype=torch.long)

    return policy


def load_policy(path):
    data = read_json(path)
    table = {tuple(cell[:4]): cell[4] for cell in data["decisions"]}
    if any(a not in (REDRAW, GUIDED, REOPEN) for a in table.values()):
        raise ValueError("Unknown action in the learned repair policy")
    def policy(step, keys):
        return torch.tensor([table.get(tuple(row), WAIT) for row in keys.tolist()], dtype=torch.long)

    return policy


def choose(bench, track, step, policy):
    action = torch.zeros_like(track.action)
    if policy is not None:
        eligible, keys = repair_state(bench, track, step)
        if eligible.any():
            action[eligible] = policy(step, keys[eligible])
    return action


def predict_many(bench, inputs, step):
    combined = torch.cat(inputs)
    unique, inverse = np.unique(combined.numpy(), axis=0, return_inverse=True)
    return bench.predict(torch.from_numpy(unique), step)[torch.from_numpy(inverse)].split([len(x) for x in inputs])


def prepare_repairs(bench, tracks, decisions, step, seed):
    contexts, redraws = [], []
    for i, (track, a) in enumerate(zip(tracks, decisions)):
        if not a.any():
            continue
        rows = a.nonzero().flatten()
        original = track.x[rows]
        wrong = mismatches(bench, original)
        context = original.clone()
        context[:, bench.positions] = original[:, bench.positions].masked_fill(wrong, MASK_ID)
        reopen = a[rows] == REOPEN
        track.x[rows[reopen]] = context[reopen]
        if (~reopen).any():
            contexts.append(context[~reopen])
            redraws.append((i, rows[~reopen], wrong[~reopen]))
        track.action[rows] = a[rows]
        track.when[rows] = step + 1
    if not contexts:
        return

    # A common resampling draw pairs the two direct repair options.
    engine = rng(seed + 39_000_000 + step)
    uniform = torch.rand((len(tracks[0].x), len(bench.positions), 2), generator=engine)
    for (i, rows, wrong), probabilities in zip(redraws, predict_many(bench, contexts, step)):
        track = tracks[i]
        cdf = probabilities[:, bench.positions].cumsum(2)
        draw = (uniform[rows, :, :1] > cdf[:, :, :-1]).sum(2)
        bonus = ((track.action[rows] == GUIDED)[:, None] & (uniform[rows, :, 1] < BONUSES["mid_25"]))
        base = torch.where(bonus, bench.target, draw)
        track.x[rows[:, None], bench.positions] = torch.where(wrong, base, track.x[rows[:, None], bench.positions])


def step_paths(bench, tracks, step, decisions, generators, value_policies, seed, midpoint=()):
    for i in midpoint:
        track = tracks[i]
        if step == MIDPOINT:
            wrong = mismatches(bench, track.x).sum(1)
            attempted = (wrong > 0) & (wrong <= 2)
            repaired, _ = midpoint_draw(bench, track.x, seed, {"mid_25": BONUSES["mid_25"]})
            track.x = repaired["mid_25"]
            track.action[attempted] = GUIDED
            track.when[attempted] = step + 1
    prepare_repairs(bench, tracks, decisions, step, seed)

    active, inputs = [], []
    for i, track in enumerate(tracks):
        if step == STEPS - 2 and i in midpoint:
            continue
        retained = torch.ones(len(track.x), dtype=torch.bool)
        if step == STEPS - 2:
            retained = (track.action != REDRAW) & (track.action != GUIDED)
        if retained.any():
            active.append((i, retained))
            inputs.append(track.x[retained])
    if not inputs:
        return

    for (i, retained), probs in zip(active, predict_many(bench, inputs, step)):
        track = tracks[i]
        if not retained.all():
            full = torch.full((len(track.x), *probs.shape[1:]), 0.25, dtype=probs.dtype)
            full[retained] = probs
            probs = full
        current = model_state(bench, track.x, probs, step)
        main, extra = generators[i]
        nxt = bench.advance(track.x, probs, step, current, value_policies[i](current), main, extra)
        newly_written = current["masked"] & (nxt[:, bench.positions] != MASK_ID) & retained[:, None]
        track.confidence = torch.where(newly_written, current["target_p"], track.confidence)
        track.x = torch.where(retained[:, None], nxt, track.x)


def generators_for(seed, n):
    return [(rng(seed), rng(seed + 10_000_000)) for _ in range(n)]


def generate(bench, methods, n, seed):
    tracks = [initial(bench, n) for _ in methods]
    generator = generators_for(seed, len(methods))
    qwen = incumbent()
    values = [CONTROL if name == "original" else qwen for name in methods]
    midpoint = tuple(i for i, name in enumerate(methods) if name == "midpoint")
    for step in range(STEPS):
        actions = [choose(bench, track, step, behavior) for track, behavior in zip(tracks, methods.values())]
        step_paths(bench, tracks, step, actions, generator, values, seed, midpoint)
    if any((tr.x == MASK_ID).any() for tr in tracks):
        raise RuntimeError("Generation left a masked site")
    return {name: (tr.x.to(torch.int8).numpy(), {
        "actions": tr.action.bincount(minlength=len(CHOICES)).tolist(),
        "steps": tr.when.bincount(minlength=STEPS + 1).tolist(),
        "denoiser_calls": n * STEPS - (int((tr.action == WAIT).sum()) if name == "midpoint" else 0),
    }) for name, tr in zip(methods, tracks)}


def replays(bench, track, indices, first, repeats, seed, behavior, slope, value):
    tracks = [track.repeat(indices, repeats) for _ in CHOICES]
    gens = generators_for(seed, len(tracks))
    for step in range(first, STEPS):
        if step == first:
            decisions = [torch.full_like(t.action, a) for a, t in enumerate(tracks)]
        else:
            decisions = [choose(bench, t, step, behavior) for t in tracks]
        step_paths(bench, tracks, step, decisions, gens, [value] * len(tracks), seed)
    hits, span = [], []
    for t in tracks:
        hits.append((t.x[:, bench.positions] == bench.target).all(1).reshape(len(indices), repeats).numpy())
        hist = np.asarray([spanning_motif_kmer_counts(rows.numpy(), bench.spec, 4)
                           for rows in t.x.split(repeats)], dtype=np.float64)
        span.append((hist / hist.sum(1, keepdims=True)) @ slope)
    hit = np.stack(hits, axis=1)
    local = np.stack(span, axis=1)
    return hit, local - local[:, :1]


def collect(bench, checkpoint, slot, stage):
    path = OUT / f"replay_r{stage}_seed{slot}.json"
    first = OUT / "round1"
    feedback = None
    if stage == 2:
        training = read_json(first / "training_report.json")
        feedback = first / f"{training['feedback_policy']}.json"
    behavior = load_policy(feedback) if feedback else fixed_repair(GUIDED, first=MIDPOINT)
    config = {"checkpoint": checkpoint_sha256(checkpoint), "stage": stage, "slot": slot,
              "fit": list(FIT[stage][slot]), "calibration": list(CAL[stage][slot]),
              "actions": list(CHOICES), "window": [FIRST, LAST, STRIDE], "steps": STEPS,
              "feedback": checkpoint_sha256(feedback) if feedback else None}
    data = read_json(path) if path.exists() else {"config": config, "seeds": [], "rows": []}
    if data["config"] != config:
        raise ValueError("Replay inputs differ from the current configuration")
    if stage == 2 and read_json(OUT / f"replay_r1_seed{slot}.json")["config"]["checkpoint"] != config["checkpoint"]:
        raise ValueError("Feedback requires the same fitting denoiser")
    slope, qwen = training_slope(), incumbent()
    for seed in (*FIT[stage][slot], *CAL[stage][slot]):
        if seed in data["seeds"]:
            continue
        start = len(data["rows"])
        track, gen, selection = initial(bench, PREFIXES), generators_for(seed, 1), rng(seed + 20_000_000)
        for step in range(LAST + 1):
            eligible, keys = repair_state(bench, track, step)
            rows = eligible.nonzero().flatten()
            rows = rows[torch.randperm(len(rows), generator=selection)[:STATES]]
            if len(rows):
                key = 4_000_000 + 10_000 * seed + 64 * step
                hits, local = replays(bench, track, rows, step, REPEATS, key, behavior, slope, qwen)
                totals = hits.sum(2)
                rank = np.sort(totals, axis=1)
                disagree = (hits != hits[:, :1]).any(axis=(1, 2))
                close = np.flatnonzero(disagree & (rank[:, -1] - rank[:, -2] <= 2))
                repeats = np.full(len(rows), REPEATS)
                if len(close):
                    more, other = replays(bench, track, rows[close], step, REPEATS, key + 7_000_000,
                                          behavior, slope, qwen)
                    totals[close] += more.sum(2)
                    local[close] = (local[close] + other) / 2
                    repeats[close] *= 2
                data["rows"].extend({"seed": seed, "step": step, "key": k, "repeats": int(n),
                                     "hits": h.tolist(), "span_delta": q.tolist()}
                                    for k, n, h, q in zip(keys[rows].tolist(), repeats, totals, local))
            actions = choose(bench, track, step, behavior)
            step_paths(bench, [track], step, [actions], gen, [qwen], seed)
        data["seeds"].append(seed)
        save_json(path, data)
        print(f"Repair round {stage}, checkpoint {slot}, seed {seed}: {len(data['rows']) - start} states", flush=True)
