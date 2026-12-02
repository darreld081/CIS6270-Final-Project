"""Paired K562 replays for choosing a joint motif reveal count at each step."""

from __future__ import annotations

import numpy as np
import torch

from advanced_kernel import model_state
from advanced_study import read_json
from repair_quality import incumbent, span_slope
from sampler_experiment import GUIDANCE, HERE, MASK_ID, ROOT, STEPS, checkpoint_sha256, rng, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.metrics import kmer_counts
from dfm.motif import spanning_motif_kmer_counts

OUT = HERE / "results/path_count_v1"
COUNTS = (-1, 0, 1, 2, 3)
BINS = 5
FIT = {1: {0: tuple(range(4101, 4106)), 1: tuple(range(4111, 4116))},
       2: {0: tuple(range(4141, 4145)), 1: tuple(range(4151, 4155))}}
CALIBRATE = {1: {0: (4121, 4122), 1: (4131, 4132)},
             2: {0: (4161, 4162), 1: (4171, 4172)}}
SAMPLES, STATES, REPEATS = 128, 4, 6


def state_key(state):
    weight = GUIDANCE * state["residual"]
    conf = (BINS * weight / (1 + weight)).long().clamp(0, BINS - 1)
    return state["left"], state["right"], conf


def load_counts(path):
    table = torch.full((STEPS, 4, 5, BINS), -1, dtype=torch.long)
    for step, left, right, confidence, count in read_json(path)["decisions"]:
        if count not in COUNTS or count > left + right or step >= STEPS - 1:
            raise ValueError("Invalid reveal count in the exported policy")
        table[step, left, right, confidence] = count

    def policy(state):
        return table[state["step"], *state_key(state)]

    return policy


def advance_counts(benchmark, x, p, state, values, counts, main, extra, selection):
    """Draw the usual joint proposal and write exactly the selected subset."""
    step = state["step"]
    counts = torch.as_tensor(counts, dtype=torch.long).expand(-1, len(x))
    can_choose = (counts >= 0) & state["feasible"][None, :] & (step < STEPS - 1)
    if not can_choose.any():
        result = benchmark.advance(x, p, step, state, values, main, extra)
        return result.expand(len(counts), -1, -1), torch.zeros_like(can_choose)

    old_main, old_extra = main.clone_state(), extra.clone_state()
    independent = benchmark.advance(x, p, step, state, values, main, extra)
    motif = x[:, benchmark.positions]
    masked = state["masked"]
    independently_revealed = masked & (independent[:, benchmark.positions] != MASK_ID)
    old_count = independently_revealed.sum(1)
    count = torch.where(can_choose, torch.minimum(counts, masked.sum(1)), old_count)
    changed = count != old_count
    if not changed.any():
        return independent.expand(len(counts), -1, -1), changed

    # The final-step branch exposes the proposals from the same probabilities and random draws.
    # It makes no denoiser call and leaves the continuation generators untouched.
    proposals = benchmark.advance(x, p, STEPS - 1, state, values, old_main, old_extra)
    order = torch.rand(masked.shape, generator=selection) + 2 * ~independently_revealed
    rank = order.masked_fill(~masked, float("inf")).argsort(1).argsort(1)
    write = masked & (rank < count[:, :, None])
    output = independent.expand(len(counts), -1, -1).clone()
    output[:, :, benchmark.positions] = torch.where(write, proposals[:, benchmark.positions], motif)
    return output, changed


def move(bench, x, p, state, values, policy, main, extra, seed):
    counts = policy(state) if policy is not None else torch.full_like(state["left"], -1)
    next_x, changed = advance_counts(bench, x, p, state, values(state), counts[None], main, extra, rng(seed))
    chosen = (counts >= 0) & state["feasible"] & (state["step"] < STEPS - 1)
    return next_x[0], chosen, changed[0]


def generate(bench, n, seed, values, count_policy):
    x = torch.full((n, bench.spec.seq_length), MASK_ID, dtype=torch.long)
    main, extra = rng(seed), rng(seed + 10_000_000)
    trajectory = []
    for step in range(STEPS):
        p = bench.predict(x, step)
        state = model_state(bench, x, p, step)
        x, chosen, changed = move(bench, x, p, state, values, count_policy, main, extra, seed + 30_000_000 + step)
        count = (state["masked"] & (x[:, bench.positions] != MASK_ID)).sum(1)
        trajectory.append({"chosen": int(chosen.sum()), "changed": int(changed.sum()),
                           "eligible": int(state["feasible"].sum()), "revealed": int(count.sum()),
                           "counts": count.bincount(minlength=len(bench.positions) + 1).tolist()})
    if (x == MASK_ID).any():
        raise RuntimeError("Generation left masked positions")
    return x.to(torch.int8).numpy(), trajectory


def paired(bench, x, p, step, seed, values, policy, gradient):
    starts, probabilities = [a.repeat_interleave(REPEATS, 0) for a in (x, p)]
    state = model_state(bench, starts, probabilities, step)
    counts = torch.tensor(COUNTS)[:, None]
    first, _ = advance_counts(bench, starts, probabilities, state, values(state), counts,
                              rng(seed), rng(seed + 10_000_000), rng(seed + 30_000_000))
    arms = list(first.unbind())
    for t in range(step + 1, STEPS):
        merged = torch.cat(arms)
        unique, inverse = np.unique(merged.numpy(), axis=0, return_inverse=True)
        predictions = bench.predict(torch.from_numpy(unique), t)[torch.from_numpy(inverse)].chunk(len(arms))
        for j, (sample, probs) in enumerate(zip(arms, predictions)):
            current = model_state(bench, sample, probs, t)
            arms[j] = move(bench, sample, probs, current, values, policy, rng(seed + t - step),
                           rng(seed + 10_000_000 + t - step), seed + 30_000_000 + t - step)[0]

    hits, span = [], []
    for arm in arms:
        hits.append((arm[:, bench.positions] == bench.target).all(1).reshape(len(x), REPEATS).sum(1).tolist())
        counts = [spanning_motif_kmer_counts(rows.numpy(), bench.spec, 4) for rows in arm.split(REPEATS)]
        distributions = np.asarray(counts, dtype=np.float64)
        distributions /= distributions.sum(1, keepdims=True)
        span.append(distributions @ gradient)
    span = np.stack(span, axis=1)
    return np.asarray(hits).T.tolist(), (span - span[:, :1]).tolist()


def training_slope():
    sources = HERE / "results/repair_quality_v1"
    replay = [read_json(sources / f"replay_seed{i}.json") for i in (0, 1)]
    baseline = np.sum([r["span_counts"][0] for study in replay for r in study["rows"]], axis=0)
    raw = ROOT / "data/raw/dhs.txt"
    splits, _ = build_splits_with_manifest(load_table(raw), raw_path=raw)
    return span_slope(baseline, kmer_counts(splits["train"], 4))


def collect(bench, checkpoint, slot, stage):
    path = OUT / f"replay_r{stage}_seed{slot}.json"
    feedback = OUT / "round1" / "policy.json"
    values = incumbent()
    policy = load_counts(feedback) if stage == 2 else None
    config = {"checkpoint": checkpoint_sha256(checkpoint), "slot": slot, "stage": stage, "steps": STEPS,
              "counts": list(COUNTS), "bins": BINS, "fit": list(FIT[stage][slot]),
              "calibration": list(CALIBRATE[stage][slot]), "states": STATES, "repeats": REPEATS,
              "feedback_sha256": checkpoint_sha256(feedback) if stage == 2 else None}
    data = read_json(path) if path.exists() else {"config": config, "completed": [], "rows": []}
    if data["config"] != config:
        raise ValueError("Replay configuration differs from the existing output")
    if stage == 2 and config["checkpoint"] != read_json(OUT / f"replay_r1_seed{slot}.json")["config"]["checkpoint"]:
        raise ValueError("Feedback must use the designated fitting checkpoint")
    gradient = training_slope()
    for seed in (*FIT[stage][slot], *CALIBRATE[stage][slot]):
        if seed in data["completed"]:
            continue
        main, extra, choose = rng(seed), rng(seed + 10_000_000), rng(seed + 20_000_000)
        x = torch.full((SAMPLES, bench.spec.seq_length), MASK_ID, dtype=torch.long)
        for step in range(STEPS - 1):
            p = bench.predict(x, step)
            state = model_state(bench, x, p, step)
            eligible = state["feasible"].nonzero().flatten()
            indices = eligible[torch.randperm(len(eligible), generator=choose)[:STATES if step else 1]]
            if len(indices):
                keys = torch.stack(state_key(state), 1)[indices].tolist()
                hits, span = paired(bench, x[indices], p[indices], step, 4_000_000 + 1000 * seed + 16 * step,
                                    values, policy, gradient)
                data["rows"].extend({"seed": seed, "key": [step, *key], "hits": h, "span_delta": q}
                                    for key, h, q in zip(keys, hits, span))
            x, _, _ = move(bench, x, p, state, values, policy, main, extra, seed + 30_000_000 + step)
        data["completed"].append(seed)
        save_json(path, data)
        print(f"Replay round {stage}, checkpoint {slot}, cohort {seed}, {len(data['rows'])} states", flush=True)
