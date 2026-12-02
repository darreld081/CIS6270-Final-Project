"""Compare and fit K562 timing and joint-value policies with paired replays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from advanced_kernel import Action, Benchmark, CONTROL, fixed, model_state, original_qwen
from sampler_experiment import GUIDANCE, HERE, MASK_ID, ROOT, STEPS, checkpoint_sha256, rng, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.fbd import embed, frechet_distance, load_classifier
from dfm.motif import evaluate_motif, motif_matches

QWEN_PATH = HERE / "results/round2/policy.json"
REPLAY_STEPS = (0, 2, 4, 6, 8, 10, 12, 14)
ACTIONS = {
    "control": Action(),
    "shared": Action(timing=1),
    "stratified": Action(timing=2),
    "coupled": Action(coupling=1),
    "stronger": Action(strength=2.0),
    "stronger_coupled": Action(coupling=1, strength=2.0),
}
COUPLED_TIMING = {
    "control": Action(coupling=1),
    "shared_coupled": Action(timing=1, coupling=1),
    "stratified_coupled": Action(timing=2, coupling=1),
    "earlier_coupled": Action(coupling=1, schedule=0.85),
    "later_coupled": Action(coupling=1, schedule=1.2),
}
PRIORITY_TIMING = {"control": Action(), "priority_moderate": Action(timing=3), "priority_strong": Action(timing=4)}
ACTION_SPACES = {"control": ACTIONS, "coupled": COUPLED_TIMING, "priority": PRIORITY_TIMING}
AXES = {"timing": ("shared", "stratified"), "value": ("coupled", "stronger", "stronger_coupled"),
        "coupling": ("coupled",)}
STATIC = {
    **ACTIONS, "mild": Action(strength=1.4), "mild_coupled": Action(coupling=1, strength=1.4),
    "stratified_coupled": Action(timing=2, coupling=1),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def features(state):
    mask = state["masked"]
    p = state["target_p"]
    count = mask.sum(1).clamp_min(1)
    log_r = state["residual"].clamp_min(1e-15).log()
    return torch.stack((torch.full_like(log_r, state["step"] / STEPS), state["left"], state["right"],
                        log_r, p.masked_fill(~mask, 1.0).amin(1), (p * mask).sum(1) / count), 1)


def capture(bench, seed, prefixes, per_step, behavior):
    main, extra, selection = rng(seed), rng(seed + 10_000_000), rng(seed + 20_000_000)
    x = torch.full((prefixes, bench.spec.seq_length), MASK_ID, dtype=torch.long)
    for step in range(REPLAY_STEPS[-1] + 1):
        p = bench.predict(x, step)
        state = model_state(bench, x, p, step)
        if step in REPLAY_STEPS:
            indices = (state["feasible"] & (state["masked"].sum(1) >= 2)).nonzero().flatten()
            indices = indices[torch.randperm(len(indices), generator=selection)[:per_step]]
            if step == 0:
                indices = indices[:1]
            if len(indices):
                yield step, features(state)[indices].numpy(), x[indices], p[indices]
        x = bench.advance(x, p, step, state, behavior(state), main, extra)


def replay_actions(bench, x, p, step, repeats, seed, actions=ACTIONS, value_policy=None):
    """One-step interventions with common randomness and a control continuation."""
    starts = x.repeat_interleave(repeats, 0)
    probs = p.repeat_interleave(repeats, 0)
    state = model_state(bench, starts, probs, step)
    values = value_policy(state) if value_policy else None

    def layered(timing, values):
        return Action(timing.timing, values.coupling, values.strength, timing.schedule) if values else timing

    first = [bench.advance(starts, probs, step, state, layered(action, values), rng(seed), rng(seed + 10_000_000))
             for action in actions.values()]
    generator = rng(seed)
    default = actions["control"]
    bench.advance(starts, probs, step, state, layered(default, values), generator, rng(seed + 10_000_000))
    extras = rng(seed + 20_000_000)
    for t in range(step + 1, STEPS):
        active = ~torch.stack([bench.resolved(arm) for arm in first]).all(0)
        if not active.any():
            break
        arms = [arm[active] for arm in first]
        # Exact duplicate partial states share a denoiser forward pass.
        merged = torch.cat(arms)
        # MPS embeddings use integer ids. Row deduplication stays on the CPU.
        distinct, index = np.unique(merged.numpy(), axis=0, return_inverse=True)
        probabilities = bench.predict(torch.from_numpy(distinct), t)[torch.from_numpy(index)].chunk(len(arms))
        main_state, extra_state = generator.get_state(), extras.get_state()
        for arm, sample, probs in zip(first, arms, probabilities):
            generator.set_state(main_state)
            extras.set_state(extra_state)
            current = model_state(bench, sample, probs, t)
            action = layered(default, value_policy(current) if value_policy else None)
            arm[active] = bench.advance(sample, probs, t, current, action, generator, extras)

    outcomes = [(arm[:, bench.positions] == bench.target).all(1).reshape(-1, repeats) for arm in first]
    baseline = outcomes[0].to(torch.int8)
    delta = torch.stack([(arm.to(torch.int8) - baseline).sum(1) for arm in outcomes[1:]], 1)
    return torch.stack([arm.sum(1) for arm in outcomes], 1).tolist(), delta.tolist()


def collect(args, bench):
    actions = ACTION_SPACES[args.background]
    value_policy = None
    if args.background == "priority":
        if args.policy is None:
            raise ValueError("Priority replays require the frozen learned-value policy")
        value_policy = learned_policy(args.policy, enabled=("value",), max_strength=1.4)
    behavior = value_policy or (fixed(actions["control"]) if args.policy is None else learned_policy(args.policy))
    config = {"checkpoint_sha256": checkpoint_sha256(args.checkpoint), "prefixes": args.samples,
              "per_step": args.per_step, "repeats": args.repeats, "actions": list(actions),
              "behavior_sha256": checkpoint_sha256(args.policy) if args.policy else None,
              "replay_steps": list(REPLAY_STEPS), "steps": STEPS, "device": args.device,
              "batch_size": args.batch_size}
    if args.background != "control":
        config["background"] = args.background
    data = read_json(args.out) if args.out.exists() else {"config": config, "seeds": [], "rows": []}
    if data["config"] != config:
        raise ValueError("Output exists with a different collection configuration")
    for seed in args.seeds:
        if seed in data["seeds"]:
            continue
        for step, x_features, x, p in capture(bench, seed, args.samples, args.per_step, behavior):
            hits, differences = replay_actions(bench, x, p, step, args.repeats,
                                               1_000_000 + seed * STEPS + step, actions, value_policy)
            data["rows"].extend({"seed": seed, "step": step, "features": row.tolist(),
                                 "hits": sample_hits, "delta": sample_deltas, "repeats": args.repeats}
                                for row, sample_hits, sample_deltas in zip(x_features, hits, differences))
        data["seeds"].append(seed)
        save_json(args.out, data)
        print(f"replay seed {seed}: {len(data['rows'])} total states", flush=True)


def expand(x, center, scale):
    z = (x - center) / scale
    a, b = np.triu_indices(z.shape[1])
    return np.column_stack((np.ones(len(z)), z, z[:, a] * z[:, b]))


def fit_model(x, y, weights, kind):
    if kind == "ridge":
        center, scale = x.mean(0), x.std(0).clip(min=1e-5)
        matrix = expand(x, center, scale)
        lhs = matrix.T @ (weights[:, None] * matrix) + np.eye(matrix.shape[1]) * 36.0
        coeffs = np.linalg.solve(lhs, matrix.T @ (weights[:, None] * y))
        return {"kind": kind, "center": center.tolist(), "scale": scale.tolist(), "coefficients": coeffs.tolist()}

    from sklearn.tree import DecisionTreeRegressor

    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=24, random_state=71)
    tree.fit(x, y, sample_weight=weights)
    model = tree.tree_
    return {"kind": kind, "left": model.children_left.tolist(), "right": model.children_right.tolist(),
            "feature": model.feature.tolist(), "threshold": model.threshold.tolist(),
            "prediction": model.value[..., 0].tolist()}


def predict(model, x):
    if model["kind"] == "ridge":
        return expand(x, np.asarray(model["center"]), np.asarray(model["scale"])) @ model["coefficients"]
    nodes = np.zeros(len(x), dtype=np.int64)
    left, right, col, cut = (np.asarray(model[k]) for k in ("left", "right", "feature", "threshold"))
    while (active := left[nodes] >= 0).any():
        current = nodes[active]
        nodes[active] = np.where(x[active, col[current]] <= cut[current], left[current], right[current])
    return np.asarray(model["prediction"])[nodes]


def choose(prediction, threshold):
    if threshold >= 1:
        return np.zeros(len(prediction), dtype=np.int64)
    best = prediction.argmax(1)
    return np.where(prediction[np.arange(len(best)), best] > threshold, best + 1, 0)


def arrays(data):
    rows = data["rows"]
    x = np.asarray([row["features"] for row in rows])
    counts = np.asarray([row["repeats"] for row in rows])
    differences = np.asarray([row["delta"] for row in rows])
    return x, differences / counts[:, None], counts


def fit(args):
    train_sets = [read_json(p) for p in args.train]
    val = read_json(args.validation)
    all_seeds = [seed for data in [*train_sets, val] for seed in data["seeds"]]
    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError("Fitting and validation seeds must be disjoint")
    background = val["config"].get("background", "control")
    actions = ACTION_SPACES[background]
    axes = {"timing": tuple(list(actions)[1:])} if background != "control" else AXES
    if any(data["config"]["actions"] != list(actions) for data in [*train_sets, val]):
        raise ValueError("Unexpected replay action order")
    train = {"rows": [row for data in train_sets for row in data["rows"]]}
    x, y, counts = arrays(train)
    val_x, val_y, val_counts = arrays(val)
    configs = {}
    for axis, names in axes.items():
        columns = [list(actions).index(name) - 1 for name in names]
        options = []
        for kind in ("ridge", "tree"):
            model = fit_model(x, y[:, columns], counts, kind)
            predicted = predict(model, val_x)
            for cutoff in (0.0, 0.005, 0.01, 0.02, 0.04, 1.0):
                decision = choose(predicted, cutoff)
                gains = np.column_stack((np.zeros(len(val_x)), val_y[:, columns]))
                empirical = float(np.average(gains[np.arange(len(val_x)), decision], weights=val_counts))
                options.append({"model": model, "threshold": cutoff, "paired_gain": empirical,
                                "actions": list(names), "switch_rate": float((decision > 0).mean())})
        configs[axis] = max(options, key=lambda p: (p["paired_gain"], -p["switch_rate"]))
        configs[axis]["validation_candidates"] = [
            {"kind": p["model"]["kind"], **{k: p[k] for k in ("threshold", "paired_gain", "switch_rate")}}
            for p in options]
        print(axis, configs[axis]["model"]["kind"], "cutoff", configs[axis]["threshold"],
              "paired gain", configs[axis]["paired_gain"], flush=True)
    save_json(args.out, {"heads": configs, "steps": list(REPLAY_STEPS), "train_states": len(x),
                         "background": background,
                         "validation_states": len(val_x), "train_pairs": int(counts.sum()),
                         "validation_pairs": int(val_counts.sum()), "train_seeds": sorted(all_seeds[:-len(val["seeds"])]),
                         "validation_seeds": val["seeds"]})


def learned_policy(path, enabled=("timing", "value"), starting=Action(), max_strength=float("inf"), dense=False):
    config = read_json(path)
    action_space = ACTION_SPACES[config.get("background", "control")]
    default = fixed(starting)

    def policy(state):
        if not dense and state["step"] not in config["steps"]:
            return default(state)
        eligible = state["feasible"] & (state["masked"].sum(1) >= 2)
        if not eligible.any():
            return default(state)
        x = features(state)[eligible].numpy()
        timing, coupling, strength, schedule = starting.timing, starting.coupling, starting.strength, starting.schedule
        if "timing" in enabled:
            head = config["heads"]["timing"]
            choices = choose(predict(head["model"], x), head["threshold"])
            timing = torch.full_like(state["left"], starting.timing)
            options = [starting] + [action_space[name] for name in head["actions"]]
            timing[eligible] = torch.tensor([a.timing for a in options])[choices]
            schedule = torch.full_like(state["residual"], starting.schedule)
            schedule[eligible] = torch.tensor([a.schedule for a in options], dtype=schedule.dtype)[choices]
        value_head = next((axis for axis in ("value", "coupling") if axis in enabled), None)
        if value_head:
            head = config["heads"][value_head]
            choices = choose(predict(head["model"], x), head["threshold"])
            actions = [starting] + [ACTIONS[name] for name in head["actions"]]
            coupling = torch.full_like(state["left"], starting.coupling)
            strength = torch.full_like(state["residual"], starting.strength)
            coupling[eligible] = torch.tensor([a.coupling for a in actions])[choices]
            strength[eligible] = torch.tensor([min(max_strength, a.strength) for a in actions], dtype=torch.float64)[choices]
        return Action(timing, coupling, strength, schedule)

    return policy


def qwen_policy(path, enabled=("timing", "value"), max_strength=float("inf")):
    timing = torch.zeros((STEPS, 4, 5, 10), dtype=torch.long)
    coupling = torch.zeros_like(timing)
    strength = torch.ones_like(timing, dtype=torch.float64)
    for row in read_json(path)["cells"]:
        key = tuple(row[name] for name in ("step", "left", "right", "confidence"))
        action = ACTIONS[row["action"]]
        if row["axis"] == "timing" and "timing" in enabled:
            timing[key] = action.timing
        if row["axis"] == "value" and "value" in enabled:
            coupling[key] = action.coupling
            strength[key] = min(max_strength, action.strength)

    def policy(state):
        residual = GUIDANCE * state["residual"]
        confidence = (10 * residual / (1 + residual)).long().clamp(0, 9)
        key = state["step"], state["left"], state["right"], confidence
        return Action(timing[key], coupling[key], strength[key])

    return policy


def combine(timing_policy, value_policy):
    def policy(state):
        timing, values = timing_policy(state), value_policy(state)
        return Action(timing.timing, values.coupling, values.strength, timing.schedule)

    return policy


def policies(policy_path, qwen_path, conditional_path, priority_path):
    options = {name: fixed(action) for name, action in STATIC.items()}
    options.update({"slight": fixed(Action(strength=1.15)),
                    "slight_coupled": fixed(Action(coupling=1, strength=1.15)),
                    "earlier": fixed(Action(schedule=0.85)),
                    "later": fixed(Action(schedule=1.2)),
                    "later_coupled": fixed(Action(coupling=1, schedule=1.2))})
    options["qwen"] = original_qwen(QWEN_PATH)
    if policy_path:
        options.update({"learned_timing": learned_policy(policy_path, enabled=("timing",)),
                        "learned_coupling": learned_policy(policy_path, enabled=("coupling",)),
                        "learned_timing_coupling": learned_policy(policy_path, enabled=("timing", "coupling")),
                        "learned_value": learned_policy(policy_path, enabled=("value",)),
                        "learned_both": learned_policy(policy_path),
                        "learned_value_mild": learned_policy(policy_path, enabled=("value",), max_strength=1.4),
                        "learned_both_mild": learned_policy(policy_path, max_strength=1.4),
                        "learned_value_stratified": learned_policy(policy_path, enabled=("value",),
                                                                   starting=Action(timing=2))})
    if qwen_path:
        options.update({"qwen_timing": qwen_policy(qwen_path, ("timing",)),
                        "qwen_value": qwen_policy(qwen_path, ("value",)),
                        "qwen_value_mild": qwen_policy(qwen_path, ("value",), 1.4),
                        "qwen_both": qwen_policy(qwen_path),
                        "qwen_both_mild": qwen_policy(qwen_path, max_strength=1.4)})
    if conditional_path:
        options["conditional_timing_coupled"] = learned_policy(conditional_path, enabled=("timing",),
                                                               starting=Action(coupling=1))
        options["conditional_timing_coupled_dense"] = learned_policy(conditional_path, enabled=("timing",),
                                                                     starting=Action(coupling=1), dense=True)
    if policy_path:
        options["learned_value_dense"] = learned_policy(policy_path, enabled=("value",), max_strength=1.4, dense=True)
        value = options["learned_value_mild"]
        options["priority_moderate"] = combine(fixed(Action(timing=3)), value)
        options["priority_strong"] = combine(fixed(Action(timing=4)), value)
        if priority_path:
            options["priority_learned"] = combine(learned_policy(priority_path, enabled=("timing",)), value)
    return options


def evaluate(args, bench):
    study = policies(args.policy, args.qwen, args.conditional, args.priority)
    if args.methods[0] != "control" or len(set(args.methods)) != len(args.methods):
        raise ValueError("Methods must be unique and start with control")
    raw = ROOT / "data/raw/dhs.txt"
    splits, manifest = build_splits_with_manifest(load_table(raw), raw_path=raw)
    classifier, _ = load_classifier(ROOT / "checkpoints/fbd_classifier.pt", device="cpu")
    reference_features = embed(classifier, splits[args.reference])
    cfg = {"checkpoint": args.checkpoint.name, "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
           "reference": args.reference, "methods": args.methods, "seeds": args.seeds, "samples": args.samples,
           "policy_sha256": checkpoint_sha256(args.policy) if args.policy else None,
           "steps": STEPS, "base_guidance": GUIDANCE, "device": args.device, "batch_size": args.batch_size}
    if args.qwen:
        cfg["qwen_sha256"] = checkpoint_sha256(args.qwen)
    if args.conditional:
        cfg["conditional_sha256"] = checkpoint_sha256(args.conditional)
    if args.priority:
        cfg["priority_sha256"] = checkpoint_sha256(args.priority)
    data = read_json(args.out) if args.out.exists() else {"config": cfg, "results": {}, "sample_counts": {},
                                                          "paired": {}, "data_sha256": manifest["raw_sha256"]}
    if data["config"] != cfg:
        raise ValueError("Output exists with a different evaluation configuration")

    for seed in args.seeds:
        tag = str(seed)
        # Keep only per-sample hit booleans in the result, never the generated strings.
        for method in args.methods:
            if tag in data["results"].get(method, {}):
                continue
            sequences, counts = bench.generate_advanced(seed, args.samples, study[method])
            result = evaluate_motif(sequences, splits[args.reference], bench.spec, train=splits["train"],
                                    kmer_sizes=(4,), seed=seed)
            fbd_value = frechet_distance(embed(classifier, sequences), reference_features)
            hits = motif_matches(sequences, bench.spec)["both"].astype(np.int8)
            data["results"].setdefault(method, {})[tag] = dict(
                hit=float(hits.mean()), fbd=float(fbd_value), span=float(result["spanning_kmer_jsd"]["4"]),
                outside=float(result["outside_kmer_jsd"]["4"]), diversity=float(result["mean_pairwise_hamming"]),
                actions=counts,
            )
            if method == "control":
                data["sample_counts"][tag] = hits.tolist()
            else:
                delta = hits - np.asarray(data["sample_counts"][tag], dtype=np.int8)
                data["paired"].setdefault(method, {})[tag] = [(delta == -1).sum().item(), (delta == 1).sum().item()]
                data.setdefault("paired_deltas", {}).setdefault(method, {})[tag] = delta.tolist()
            save_json(args.out, data)
            print(f"{args.checkpoint.name} seed {seed} {method}: hit {hits.mean():.3%}, FBD {fbd_value:.3f}", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "collect", "evaluate"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--conditional", type=Path)
    parser.add_argument("--priority", type=Path)
    parser.add_argument("--background", choices=ACTION_SPACES, default="control")
    parser.add_argument("--train", type=Path, nargs="+")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--reference", choices=("val", "test"), default="val")
    parser.add_argument("--methods", nargs="+", default=list(STATIC))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--per-step", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if HERE not in args.out.parents:
        parser.error("Output must be inside the learned_timing experiment folder")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "fit":
        if not args.train or not args.validation:
            parser.error("fit requires --train and --validation")
        fit(args)
    else:
        if not args.checkpoint or not args.seeds:
            parser.error("collect and evaluate require --checkpoint and --seeds")
        if min(args.samples, args.repeats, args.per_step, args.batch_size) < 1 or len(set(args.seeds)) != len(args.seeds):
            parser.error("counts must be positive and seeds unique")
        torch.set_num_threads(4)
        benchmark = Benchmark(args.checkpoint, args.device, args.batch_size)
        (collect if args.mode == "collect" else evaluate)(args, benchmark)


if __name__ == "__main__":
    main()
