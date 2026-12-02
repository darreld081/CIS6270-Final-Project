"""Evaluate occasional joint groups of three or four on the existing K562 benchmark."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from advanced_kernel import Benchmark, CONTROL, model_state
from advanced_study import read_json
from path_count import advance_counts
from regularized_study import benchmark_context
from repair_quality import QWEN, incumbent
from repair_quality_study import LIMITS, N, checked_group
from sampler_experiment import HERE, MASK_ID, ROOT, STEPS, checkpoint_sha256, rng, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.fbd import embed, frechet_distance, load_classifier
from dfm.metrics import mean_pairwise_hamming
from dfm.motif import default_tal1_motif, held_out_motif_specs, motif_matches, spanning_motif_kmer_jsd
from dfm.path import reveal_probability

OUT = HERE / "results/joint_burst_v1"
VALIDATION = {0: {"canonical": (5101, 5102, 5103), "short_spacer": (5111, 5112)},
              1: {"canonical": (5121, 5122, 5123), "short_spacer": (5131, 5132)}}
HOLDOUT = {"canonical": tuple(range(5201, 5207)), "short_spacer": tuple(range(5211, 5215))}
CONTROLS = ("original", "qwen")


@dataclass(frozen=True)
class Burst:
    size: int
    probability: float
    first_step: int = 0
    preserve_mean: bool = False


VARIANTS = {f"g{size}_p{pct:02}": Burst(size, pct / 100)
            for size in (3, 4) for pct in (5, 10, 20)}
VARIANTS.update({"g3_p10_after2": Burst(3, 0.10, first_step=2),
                 "g3_p10_matched": Burst(3, 0.10, preserve_mean=True)})
REQUESTED = ("g3_p10", "g4_p10", "g3_p10_matched")
SOURCES = (Path(__file__), HERE / "path_count.py", HERE / "advanced_kernel.py", HERE / "advanced_study.py",
           HERE / "repair_quality.py", HERE / "repair_quality_study.py", HERE / "regularized_study.py",
           HERE / "sampler_experiment.py", QWEN, ROOT / "data/raw/dhs.txt", ROOT / "checkpoints/fbd_classifier.pt",
           *(ROOT / f"src/dfm/{name}.py" for name in ("model", "data", "path", "motif", "metrics", "fbd")))


def digests():
    return {str(p.resolve().relative_to(ROOT)): checkpoint_sha256(p) for p in SOURCES}


def burst_counts(state, rule, step_probability, coin, fallback_coin):
    n = len(state["left"])
    remaining = state["masked"].sum(1)
    eligible = (torch.zeros(n, dtype=torch.bool) if rule is None else
                (state["feasible"] & (remaining >= rule.size)
                 & (rule.first_step <= state["step"] < STEPS - 1)))
    counts = torch.full((n,), -1, dtype=torch.long)
    if not eligible.any():
        return counts, eligible, eligible

    probability = torch.full((n,), rule.probability, dtype=torch.float64)
    if rule.preserve_mean:
        mean = remaining.double() * step_probability
        probability = torch.minimum(probability, mean / rule.size)
        # Lower the tails-branch reveal probability so the expected count stays at m*d.
        ordinary = (mean - probability * rule.size) / ((1 - probability) * remaining.clamp_min(1))
        ordinary = ordinary.clamp(0, 1)
        fallback = (state["masked"] & (fallback_coin < ordinary[:, None])).sum(1)
        counts[eligible] = fallback[eligible]
    heads = eligible & (coin < probability)
    counts[heads] = rule.size
    return counts, eligible, heads


def generate(benchmark, methods, seed, n):
    x = torch.full((n, benchmark.spec.seq_length), MASK_ID, dtype=torch.long)
    sequences = [x for _ in methods]
    generators = [(rng(seed), rng(seed + 10_000_000)) for _ in methods]
    coin_rng, ordinary_rng = rng(seed + 40_000_000), rng(seed + 50_000_000)
    events = torch.zeros((len(methods), n), dtype=torch.long)
    first = torch.zeros_like(events)
    trajectories = {m: [] for m in methods}
    qwen = incumbent()
    for step in range(STEPS):
        # Run the denoiser once per distinct partial state, with paired draws across methods.
        unique, inverse = np.unique(torch.cat(sequences).numpy(), axis=0, return_inverse=True)
        probs = benchmark.predict(torch.from_numpy(unique), step)[torch.from_numpy(inverse)].chunk(len(methods))
        coin = torch.rand(n, generator=coin_rng, dtype=torch.float64)
        fallback_coin = torch.rand((n, len(benchmark.positions)), generator=ordinary_rng, dtype=torch.float64)
        d = float(reveal_probability(benchmark.grid[step], benchmark.grid[step + 1]))
        for i, (method, p, (main, extra)) in enumerate(zip(methods, probs, generators)):
            current = sequences[i]
            state = model_state(benchmark, current, p, step)
            count, eligible, heads = burst_counts(state, VARIANTS.get(method), d, coin, fallback_coin)
            joint = CONTROL(state) if method == "original" else qwen(state)
            new, changed = advance_counts(benchmark, current, p, state, joint, count[None, :], main, extra,
                                          rng(seed + 30_000_000 + step))
            sequences[i] = new[0]
            revealed = state["masked"] & (sequences[i][:, benchmark.positions] != MASK_ID)
            if method in VARIANTS and not (revealed.sum(1)[heads] == VARIANTS[method].size).all():
                raise RuntimeError("A heads event wrote an incorrect group size")
            first[i, heads & (events[i] == 0)] = step + 1
            events[i] += heads
            trajectories[method].append({"eligible": int(eligible.sum()), "heads": int(heads.sum()),
                                         "changed": int(changed.sum()), "revealed": int(revealed.sum())})
    if any((x == MASK_ID).any() for x in sequences):
        raise RuntimeError("The final step left a mask")
    return {m: {"samples": x.to(torch.int8).numpy(), "steps": trajectories[m],
                "used": int((events[i] > 0).sum()), "first_step_sum": int(first[i].sum())}
            for i, (m, x) in enumerate(zip(methods, sequences))}


def evaluate(benchmark, checkpoint, slot, mode):
    identity = checkpoint_sha256(checkpoint)
    inputs = digests()
    lock_path = OUT / "lock.json"
    if mode == "holdout":
        locked = read_json(lock_path)
        if locked["checkpoint"] != identity or locked["inputs"] != inputs:
            raise ValueError("The holdout inputs differ from the lock")
        cohorts, methods = locked["seeds"], locked["methods"]
        reference, lock_hash = "test", checkpoint_sha256(lock_path)
    else:
        if lock_path.exists():
            raise ValueError("Validation has already been locked")
        cohorts = {name: list(seeds) for name, seeds in VALIDATION[slot].items()}
        methods = [*CONTROLS, *VARIANTS]
        reference, lock_hash = "val", None
    path = OUT / f"{mode}_seed{slot}.json"
    config = {"slot": slot, "checkpoint": identity, "inputs": inputs, "reference": reference, "seeds": cohorts,
              "methods": methods, "samples": N, "lock": lock_hash}
    data = read_json(path) if path.exists() else {"config": config, "rows": []}
    if data["config"] != config:
        raise ValueError("The existing evaluation differs from this configuration")

    raw = ROOT / "data/raw/dhs.txt"
    splits, _ = build_splits_with_manifest(load_table(raw), raw_path=raw)
    ref = splits[reference]
    classifier, _ = load_classifier(ROOT / "checkpoints/fbd_classifier.pt", device="cpu")
    ref_features = embed(classifier, ref)
    specs = {"canonical": default_tal1_motif(), "short_spacer": held_out_motif_specs()[2]}
    for context, seeds in cohorts.items():
        benchmark_context(benchmark, specs[context])
        for seed in seeds:
            if any(row["context"] == context and row["seed"] == seed for row in data["rows"]):
                continue
            metrics, usage = {}, {}
            for method, bundle in generate(benchmark, methods, seed, N).items():
                x = bundle.pop("samples")
                metrics[method] = {"hit": float(motif_matches(x, benchmark.spec)["both"].mean()),
                                   "fbd": float(frechet_distance(embed(classifier, x), ref_features)),
                                   "span": float(spanning_motif_kmer_jsd(x, ref, benchmark.spec, 4)),
                                   "diversity": mean_pairwise_hamming(x, 50_000, np.random.default_rng(seed))}
                usage[method] = bundle
            data["rows"].append({"context": context, "seed": seed, "metrics": metrics, "usage": usage})
            save_json(path, data)
            print(f"{mode} checkpoint {slot} {context} {seed}: "
                  + ", ".join(f"{m} {r['hit']:.2%}" for m, r in metrics.items()), flush=True)


def lock(checkpoint):
    path = OUT / "lock.json"
    if path.exists() or (OUT / "holdout_seed2.json").exists():
        raise ValueError("The comparison has already been locked")
    inputs, checkpoint_hash = digests(), checkpoint_sha256(checkpoint)
    validation, valid_checkpoints, groups = {}, [], {}
    for slot, seeds in VALIDATION.items():
        file = OUT / f"validate_seed{slot}.json"
        data = read_json(file)
        cfg = data["config"]
        if (cfg["slot"] != slot or cfg["reference"] != "val" or cfg["inputs"] != inputs
                or cfg["methods"] != [*CONTROLS, *VARIANTS] or cfg["samples"] != N):
            raise ValueError("Validation did not run the agreed comparison")
        validation[file.name] = checkpoint_sha256(file)
        valid_checkpoints.append(cfg["checkpoint"])
        groups[str(slot)] = checked_group(data, seeds)
    if len(set([checkpoint_hash, *valid_checkpoints])) != 3:
        raise ValueError("Validation and holdout require three distinct checkpoints")
    profiles = [g for by_context in groups.values() for g in by_context.values()]
    passed = [method for method in VARIANTS if all(g[method]["quality_pass"] for g in profiles)]
    scores = {method: float(np.mean([g[method]["paired"]["qwen"]["hit_delta"] for g in profiles]))
              for method in VARIANTS}
    winner = max(passed or list(VARIANTS), key=scores.__getitem__)
    methods = list(dict.fromkeys((*CONTROLS, *REQUESTED, winner)))
    save_json(path, {"checkpoint": checkpoint_hash, "validation_checkpoints": valid_checkpoints,
                     "inputs": inputs, "validation": validation, "seeds": HOLDOUT, "methods": methods,
                     "selected": winner, "validation_quality": winner in passed, "samples": N,
                     "rules": {m: asdict(rule) for m, rule in VARIANTS.items()}, "quality_limits": LIMITS})
    save_json(OUT / "validation_summary.json", {"groups": groups, "hit_delta_vs_qwen": scores,
                                                "selected": winner, "passed": passed})
    print(f"Locked {winner}; mean validation hit change {scores[winner]:+.2%}; "
          f"passed all validation quality checks {winner in passed}", flush=True)


def report():
    path = OUT / "lock.json"
    frozen = read_json(path)
    data = read_json(OUT / "holdout_seed2.json")
    cfg = data["config"]
    if (frozen["inputs"] != digests() or cfg["inputs"] != frozen["inputs"]
            or cfg["checkpoint"] != frozen["checkpoint"] or cfg["lock"] != checkpoint_sha256(path)
            or cfg["reference"] != "test" or cfg["samples"] != N or cfg["methods"] != frozen["methods"]
            or any(checkpoint_sha256(OUT / n) != h for n, h in frozen["validation"].items())):
        raise ValueError("Holdout and validation inputs differ from the lock")
    groups = checked_group(data, frozen["seeds"])
    usage = {}
    for context, group in groups.items():
        rows = [row["usage"] for row in data["rows"] if row["context"] == context]
        usage[context] = {}
        for method, metrics in group.items():
            runs = [row[method] for row in rows]
            counts = {key: np.sum([[s[key] for s in run["steps"]] for run in runs], axis=0).tolist()
                      for key in ("eligible", "heads", "changed", "revealed")}
            used = sum(r["used"] for r in runs)
            n = N * len(runs)
            usage[context][method] = {"used": used, "samples": n, "used_fraction": used / n, "steps": counts,
                                      "first_step_mean": sum(r["first_step_sum"] for r in runs) / used if used else None,
                                      "mean_revealed_by_step8": sum(counts["revealed"][:8]) / n}
            print(f"{context} {method}: {metrics['hit']:.2%} hits, FBD {metrics['fbd']:.4f}, "
                  f"local 4-mer {metrics['span']:.5f}, diversity {metrics['diversity']:.5f}, "
                  f"quality {metrics['quality_pass']}, heads in {used}/{n} sequences", flush=True)
    selected = frozen["selected"]
    qualification = {"validation_quality": frozen["validation_quality"],
                     "canonical_gain": groups["canonical"][selected]["paired"]["qwen"]["ci95"][0] > 0,
                     "both_quality": all(group[selected]["quality_pass"] for group in groups.values()),
                     "transfer": groups["short_spacer"][selected]["paired"]["qwen"]["hit_delta"] >= -0.01}
    save_json(OUT / "report.json", {"groups": groups, "usage": usage, "selected": selected,
                                  "qualification": qualification, "qualifies": all(qualification.values()),
                                  "lock_sha256": checkpoint_sha256(path)})
    print(qualification, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "lock", "holdout", "report"))
    parser.add_argument("--slot", type=int, choices=(0, 1, 2))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "report":
        report()
    elif args.checkpoint is None:
        parser.error("Provide a denoiser checkpoint")
    elif args.mode == "lock":
        lock(args.checkpoint)
    else:
        if args.slot is None or (args.slot == 2) != (args.mode == "holdout"):
            parser.error("Only the holdout may use checkpoint 2")
        torch.set_num_threads(4)
        benchmark = Benchmark(args.checkpoint, args.device, 128)
        evaluate(benchmark, args.checkpoint, args.slot, args.mode)


if __name__ == "__main__":
    main()
