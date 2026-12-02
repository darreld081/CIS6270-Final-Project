"""Correction and quality-aware replay fitting for the fixed K562 benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from advanced_kernel import Action, model_state
from advanced_study import capture, qwen_policy, read_json
from sampler_experiment import HERE, MASK_ID, ROOT, STEPS, checkpoint_sha256, rng, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.metrics import kmer_counts
from dfm.motif import motif_matches, spanning_motif_kmer_counts

OUT = HERE / "results/repair_quality_v1"
QWEN = HERE / "results/advanced/qwen/policy.json"
REPLAY_SEEDS = {0: tuple(range(3101, 3107)), 1: tuple(range(3111, 3117))}
ACTION_NAMES = ("qwen", "original", "mild", "moderate", "moderate_coupled")
OVERRIDES = {"original": Action(), "mild": Action(strength=1.15), "moderate": Action(strength=1.35),
             "moderate_coupled": Action(coupling=1, strength=1.35)}
PENALTIES = {"hit_only": 0.0, "quality_4": 4.0, "quality_12": 12.0, "quality_24": 24.0}
REPAIR_BONUSES = {"repair_context": 0.0, "repair_15": 0.15, "repair_30": 0.30}


def incumbent():
    return qwen_policy(QWEN, ("value",))


def run_steps(benchmark, x, steps, policy, main, extra):
    for step in steps:
        p = benchmark.predict(x, step)
        state = model_state(benchmark, x, p, step)
        x = benchmark.advance(x, p, step, state, policy(state), main, extra)
    return x


def qwen_drafts(benchmark, num_samples, seed, qwen):
    main, extra = rng(seed), rng(seed + 10_000_000)
    x = torch.full((num_samples, benchmark.spec.seq_length), MASK_ID, dtype=torch.long)
    prefix = run_steps(benchmark, x, range(STEPS - 2), qwen, main, extra)
    saved = main.get_state(), extra.get_state()
    full = run_steps(benchmark, prefix, (STEPS - 2, STEPS - 1), qwen, main, extra)
    main.set_state(saved[0])
    extra.set_state(saved[1])
    draft = run_steps(benchmark, prefix, (STEPS - 1,), qwen, main, extra)
    if (full == MASK_ID).any() or (draft == MASK_ID).any():
        raise RuntimeError("Both draft paths must end with all positions filled")
    return full, draft


def repair_candidates(benchmark, draft, seed, bonuses):
    """Try a single new draw on one mismatch in the existing K562 target."""
    mismatch = draft[:, benchmark.positions] != benchmark.target
    selected = mismatch.any(1).nonzero().flatten()
    if not len(selected):
        return {name: draft for name in bonuses}, 0

    choose = rng(seed + 20_000_000)
    keys = torch.rand(mismatch.shape, generator=choose).masked_fill(~mismatch, float("inf"))
    column = keys[selected].argmin(1)
    position = benchmark.positions[column]
    target = benchmark.target[column]
    row = torch.arange(len(selected))
    context = draft[selected].clone()
    context[row, position] = MASK_ID
    probs = benchmark.predict(context, STEPS - 1)[row, position]
    draw = torch.multinomial(probs, 1, generator=choose).squeeze(1)
    decision = torch.rand(len(row), generator=choose)
    out = {}
    for name, chance in bonuses.items():
        sequence = draft.clone()
        sequence[selected, position] = torch.where(decision < chance, target, draw)
        out[name] = sequence
    return out, len(selected)


def override(state, original, name):
    if name == "qwen":
        return original
    choice = OVERRIDES[name]
    eligible = state["feasible"] & (state["masked"].sum(1) >= 2)
    return Action(coupling=torch.where(eligible, choice.coupling, original.coupling),
                  strength=torch.where(eligible, choice.strength, original.strength))


def complete_replays(benchmark, x, p, k, repeats, seed, qwen):
    """Full sequence outcomes are needed even after the exact motif is settled."""
    start = x.repeat_interleave(repeats, 0)
    first_p = p.repeat_interleave(repeats, 0)
    state = model_state(benchmark, start, first_p, k)
    original = qwen(state)
    arms = [benchmark.advance(start, first_p, k, state, override(state, original, name),
                              rng(seed), rng(seed + 10_000_000)) for name in ACTION_NAMES]

    for step in range(k + 1, STEPS):
        # Reuse a forward pass when paired arms still contain the same partial sequence.
        merged = torch.cat(arms)
        distinct, lookup = np.unique(merged.numpy(), axis=0, return_inverse=True)
        probs = benchmark.predict(torch.from_numpy(distinct), step)[torch.from_numpy(lookup)].chunk(len(arms))
        next_arms = []
        for arm, arm_p in zip(arms, probs):
            current = model_state(benchmark, arm, arm_p, step)
            next_arms.append(benchmark.advance(arm, arm_p, step, current, qwen(current),
                                               rng(seed + step), rng(seed + step + 10_000_000)))
        arms = next_arms

    hits, kmers = [], []
    for arm in arms:
        array = arm.numpy()
        hits.append(int(motif_matches(array, benchmark.spec)["both"].sum()))
        kmers.append(spanning_motif_kmer_counts(array, benchmark.spec, 4).tolist())
    return hits, kmers


def phase(step):
    return step // 4 if step < 8 else None


def collect(benchmark, checkpoint, slot):
    file = OUT / f"replay_seed{slot}.json"
    settings = {"checkpoint": checkpoint_sha256(checkpoint), "qwen": checkpoint_sha256(QWEN),
                "actions": list(ACTION_NAMES), "steps": [0, 2, 4, 6], "prefixes": 128, "states": 8, "repeats": 8}
    report = read_json(file) if file.exists() else {"settings": settings, "completed": [], "rows": []}
    if report["settings"] != settings:
        raise ValueError("The existing replay data uses different settings")
    qwen = incumbent()
    for seed in REPLAY_SEEDS[slot]:
        if seed in report["completed"]:
            continue
        for step, _, x, p in capture(benchmark, seed, settings["prefixes"], settings["states"], qwen):
            if step > 6:
                break
            hits, kmers = complete_replays(benchmark, x, p, step, settings["repeats"],
                                           2_000_000 + seed * STEPS**2 + step * STEPS, qwen)
            report["rows"].append({"seed": seed, "step": step, "states": len(x),
                                   "pairs": len(x) * settings["repeats"], "hits": hits, "span_counts": kmers})
            if step == 6:
                break
        report["completed"].append(seed)
        save_json(file, report)
        print(f"Replay checkpoint {slot}, cohort {seed} completed", flush=True)


def distribution(counts):
    smoothed = np.asarray(counts, dtype=np.float64) + 1
    return smoothed / smoothed.sum(axis=-1, keepdims=True)


def span_slope(qwen_counts, train_counts):
    """Gradient of Jensen–Shannon divergence in bits at the training Qwen histogram."""
    p, q = distribution(qwen_counts), distribution(train_counts)
    return 0.5 * np.log2(2 * p / (p + q))


def fit():
    files = [OUT / f"replay_seed{slot}.json" for slot in REPLAY_SEEDS]
    replays = [read_json(f) for f in files]
    for slot, replay in zip(REPLAY_SEEDS, replays):
        if tuple(replay["completed"]) != REPLAY_SEEDS[slot] or replay["settings"]["actions"] != list(ACTION_NAMES):
            raise ValueError("Training replay cohorts or actions differ from the protocol")
    if len({r["settings"]["checkpoint"] for r in replays}) != len(replays):
        raise ValueError("Fitting requires distinct denoiser checkpoints")
    raw = ROOT / "data/raw/dhs.txt"
    splits, manifest = build_splits_with_manifest(load_table(raw), raw_path=raw)
    all_rows = [row for replay in replays for row in replay["rows"]]
    totals = np.sum([row["span_counts"][0] for row in all_rows], axis=0)
    gradient = span_slope(totals, kmer_counts(splits["train"], 4))

    settings = {}
    for name, penalty in PENALTIES.items():
        phases = []
        for segment in (0, 1):
            checkpoint_stats = []
            for replay in replays:
                cohorts = []
                for seed in replay["completed"]:
                    rows = [r for r in replay["rows"] if r["seed"] == seed and phase(r["step"]) == segment]
                    if not rows:
                        continue
                    hits = np.sum([r["hits"] for r in rows], axis=0) / sum(r["pairs"] for r in rows)
                    counts = np.sum([r["span_counts"] for r in rows], axis=0)
                    proxy = (counts / counts.sum(1, keepdims=True)) @ gradient
                    cohorts.append(np.stack((hits - hits[0], proxy - proxy[0])))
                checkpoint_stats.append(np.asarray(cohorts))
            if any(len(v) < 3 for v in checkpoint_stats):
                raise ValueError("Each training checkpoint and phase needs at least three seed cohorts")
            pooled = [v[:, 0] - penalty * v[:, 1] for v in checkpoint_stats]
            score = np.min([v.mean(0) - v.std(0, ddof=1) / np.sqrt(len(v)) for v in pooled], axis=0)
            action = ACTION_NAMES[int(score.argmax())]
            phases.append({"phase": segment, "action": action, "scores": dict(zip(ACTION_NAMES, score.tolist())),
                           "mean_paired_hit_delta": [v[:, 0].mean(0).tolist() for v in checkpoint_stats],
                           "mean_paired_span_proxy_delta": [v[:, 1].mean(0).tolist() for v in checkpoint_stats]})
        settings[name] = {"penalty": penalty, "phases": phases}
        print(name, [v["action"] for v in phases], flush=True)
    save_json(OUT / "fitted_policies.json", {"policies": settings, "actions": ACTION_NAMES,
                                            "captured_states": sum(r["states"] for r in all_rows),
                                            "replay_branches": sum(r["pairs"] for r in all_rows) * len(ACTION_NAMES),
                                            "reference_sha256": manifest["raw_sha256"], "reference_split": "train",
                                            "checkpoint_sha256": {str(slot): r["settings"]["checkpoint"]
                                                                  for slot, r in zip(REPLAY_SEEDS, replays)},
                                            "replay_sha256": {p.name: checkpoint_sha256(p) for p in files}})


def fitted_policy(qwen, phases):
    def policy(state):
        bucket = phase(state["step"])
        action = phases[bucket] if bucket is not None else "qwen"
        return override(state, qwen(state), action)

    return policy
