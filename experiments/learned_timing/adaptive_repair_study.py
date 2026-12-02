"""Lock and evaluate adaptive repairs on fresh K562 sampler paths."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from adaptive_repair import (CAL, FIT, OUT, REDRAW, REOPEN, WAIT, collect, fixed_repair, generate, load_policy)
from advanced_kernel import Benchmark
from advanced_study import read_json
from path_count_study import contrast
from regularized_study import benchmark_context
from repair_quality import QWEN
from repair_quality_study import LIMITS, N, checked_group
from sampler_experiment import HERE, ROOT, STEPS, checkpoint_sha256, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.fbd import embed, frechet_distance, load_classifier
from dfm.metrics import mean_pairwise_hamming
from dfm.motif import default_tal1_motif, held_out_motif_specs, motif_matches, spanning_motif_kmer_jsd

VALIDATION = {0: {"canonical": (6201, 6202, 6203), "short_spacer": (6211, 6212)},
              1: {"canonical": (6221, 6222, 6223), "short_spacer": (6231, 6232)}}
HOLDOUT = {"canonical": tuple(range(6301, 6308)), "short_spacer": tuple(range(6311, 6316))}
CONTROLS = ("original", "qwen", "midpoint")
LIMITED = {"qwen_three": (0, 0.0125), "numeric_three": (1, 0.0125),
           "qwen_limited": (0, 0.025), "numeric_limited": (1, 0.025)}
CANDIDATES = ("first_redraw", "first_reopen", "qwen_round1", "qwen_repair", "numeric_repair", "agreed_repair",
              *LIMITED)
SOURCES = (Path(__file__), HERE / "adaptive_repair.py", HERE / "adaptive_repair_fit.py", HERE / "path_count.py",
           HERE / "path_count_qwen.py", HERE / "path_count_study.py", HERE / "train_policy.py",
           HERE / "advanced_kernel.py", HERE / "advanced_study.py", HERE / "repair_quality.py",
           HERE / "repair_quality_study.py", HERE / "midpoint_repair_study.py", HERE / "regularized_study.py",
           HERE / "sampler_experiment.py", QWEN, HERE / "results/advanced/qwen/adapters.safetensors",
           ROOT / "data/raw/dhs.txt", ROOT / "checkpoints/fbd_classifier.pt",
           *(ROOT / f"src/dfm/{k}.py" for k in ("model", "data", "path", "motif", "metrics", "fbd")),
           *(HERE / f"results/repair_quality_v1/replay_seed{i}.json" for i in (0, 1)))


def inputs():
    artifacts = [OUT / f"replay_r{stage}_seed{slot}.json" for stage in FIT for slot in FIT[stage]]
    artifacts.extend(OUT / f"round{i}" / name for i in (1, 2)
                     for name in ("adapters.safetensors", "qwen.json", "numerical.json", "training_report.json"))
    artifacts.append(OUT / "round2/reopen_scores.json")
    return {str(p.resolve().relative_to(ROOT)): checkpoint_sha256(p) for p in (*SOURCES, *artifacts)}


def fit_checkpoints():
    checkpoints = {}
    feedback = read_json(OUT / "round1/training_report.json")["feedback_policy"]
    policy_hash = checkpoint_sha256(OUT / f"round1/{feedback}.json")
    for slot in VALIDATION:
        for stage in FIT:
            data = read_json(OUT / f"replay_r{stage}_seed{slot}.json")
            c = data["config"]
            if data["seeds"] != list((*FIT[stage][slot], *CAL[stage][slot])):
                raise ValueError("Replay collection is incomplete")
            if stage == 2 and c["feedback"] != policy_hash:
                raise ValueError("The feedback policy changed after replay collection")
            checkpoints.setdefault(str(slot), c["checkpoint"])
            if checkpoints[str(slot)] != c["checkpoint"]:
                raise ValueError("The fitting checkpoint changed during the study")
    if len(set(checkpoints.values())) != len(checkpoints):
        raise ValueError("Fitting requires distinct checkpoints")
    return checkpoints


def limited_reopening(scores, size, fraction=0.025):
    remaining = int(size * fraction)

    def choose(step, keys):
        nonlocal remaining
        actions = torch.zeros(len(keys), dtype=torch.long)
        if remaining:
            scored = [(i, scores[tuple(row)]) for i, row in enumerate(keys.tolist())
                      if row[2].bit_count() == 1 and tuple(row) in scores]
            chosen = [i for i, _ in sorted(scored, key=lambda x: x[1], reverse=True)[:remaining]]
            actions[chosen] = REOPEN
            remaining -= len(chosen)
        return actions

    return choose


def selectors(size, reopening_scores):
    qwen = load_policy(OUT / "round2/qwen.json")
    numeric = load_policy(OUT / "round2/numerical.json")

    def agreement(step, keys):
        a, b = qwen(step, keys), numeric(step, keys)
        return torch.where(a == b, a, WAIT)

    return {"original": None, "qwen": None, "midpoint": None,
            "first_redraw": fixed_repair(REDRAW), "first_reopen": fixed_repair(REOPEN),
            "qwen_round1": load_policy(OUT / "round1/qwen.json"),
            "qwen_repair": qwen, "numeric_repair": numeric, "agreed_repair": agreement,
            **{name: limited_reopening(reopening_scores[head], size, fraction)
               for name, (head, fraction) in LIMITED.items()}}


def evaluate(bench, checkpoint, slot, mode):
    signature, identity = inputs(), checkpoint_sha256(checkpoint)
    lock_path = OUT / "lock.json"
    if mode == "holdout":
        frozen = read_json(lock_path)
        if frozen["inputs"] != signature or frozen["holdout_checkpoint"] != identity:
            raise ValueError("Holdout inputs differ from the lock")
        reference, seeds, methods = "test", frozen["seeds"], frozen["methods"]
        lock_hash = checkpoint_sha256(lock_path)
    else:
        if lock_path.exists() or identity != fit_checkpoints()[str(slot)]:
            raise ValueError("Validation is closed or the checkpoint is incorrect")
        reference, seeds, methods = "val", {k: list(v) for k, v in VALIDATION[slot].items()}, [*CONTROLS, *CANDIDATES]
        lock_hash = None
    config = {"inputs": signature, "checkpoint": identity, "slot": slot, "reference": reference, "seeds": seeds,
              "methods": methods, "samples": N, "lock": lock_hash}
    path = OUT / f"{mode}_seed{slot}.json"
    data = read_json(path) if path.exists() else {"config": config, "rows": []}
    if data["config"] != config:
        raise ValueError("Existing evaluation uses a different configuration")
    ranked = read_json(OUT / "round2/reopen_scores.json")["rows"]
    reopening_scores = [{tuple(row[:4]): row[k] for row in ranked} for k in (4, 5)]
    raw = ROOT / "data/raw/dhs.txt"
    splits, _ = build_splits_with_manifest(load_table(raw), raw_path=raw)
    ref = splits[reference]
    classifier, _ = load_classifier(ROOT / "checkpoints/fbd_classifier.pt", device="cpu")
    features = embed(classifier, ref)
    specs = {"canonical": default_tal1_motif(), "short_spacer": held_out_motif_specs()[2]}
    for context, group in seeds.items():
        benchmark_context(bench, specs[context])
        for seed in group:
            if any(row["context"] == context and row["seed"] == seed for row in data["rows"]):
                continue
            policies = selectors(N, reopening_scores)
            policies = {k: policies[k] for k in methods}
            results, actions = {}, {}
            for name, (x, usage) in generate(bench, policies, N, seed).items():
                results[name] = {"hit": float(motif_matches(x, bench.spec)["both"].mean()),
                                 "fbd": float(frechet_distance(embed(classifier, x), features)),
                                 "span": float(spanning_motif_kmer_jsd(x, ref, bench.spec, 4)),
                                 "diversity": mean_pairwise_hamming(x, 50_000, np.random.default_rng(seed))}
                actions[name] = usage
            data["rows"].append({"context": context, "seed": seed, "metrics": results, "usage": actions})
            save_json(path, data)
            print(f"{mode} {context} checkpoint {slot} seed {seed}: "
                  + ", ".join(f"{m} {s['hit']:.2%}" for m, s in results.items()), flush=True)


def lock(checkpoint):
    path = OUT / "lock.json"
    if path.exists() or (OUT / "holdout_seed2.json").exists():
        raise ValueError("Holdout selection is already closed")
    training = fit_checkpoints()
    identity = checkpoint_sha256(checkpoint)
    if identity in training.values():
        raise ValueError("The holdout checkpoint appeared in training")
    signatures, validation, profiles = inputs(), {}, {}
    for slot, contexts in VALIDATION.items():
        file = OUT / f"validate_seed{slot}.json"
        data = read_json(file)
        cfg = data["config"]
        if (cfg["inputs"] != signatures or cfg["checkpoint"] != training[str(slot)]
                or cfg["reference"] != "val" or cfg["samples"] != N or cfg["methods"] != [*CONTROLS, *CANDIDATES]):
            raise ValueError("Validation did not use the designated candidates")
        validation[file.name] = checkpoint_sha256(file)
        profiles[str(slot)] = checked_group(data, contexts)
    groups = [g for layouts in profiles.values() for g in layouts.values()]
    stats = {m: {"quality_groups": sum(g[m]["quality_pass"] for g in groups),
                 "hit_gain": float(np.mean([g[m]["paired"]["qwen"]["hit_delta"] for g in groups]))}
             for m in CANDIDATES}
    winner = max(CANDIDATES, key=lambda m: (stats[m]["quality_groups"], stats[m]["hit_gain"]))
    qualifies = stats[winner]["quality_groups"] == len(groups)
    methods = list(dict.fromkeys((*CONTROLS, "first_reopen", "qwen_repair", "numeric_repair", *LIMITED, winner)))
    save_json(path, {"inputs": signatures, "validation": validation, "training_checkpoints": training,
                     "holdout_checkpoint": identity, "seeds": HOLDOUT, "methods": methods, "samples": N,
                     "selected": winner, "validation_quality": qualifies, "quality_limits": LIMITS,
                     "selection": "Highest validation hit gain among candidates passing the most quality groups."})
    save_json(OUT / "validation_summary.json", {"groups": profiles, "selection": stats,
                                               "selected": winner, "validation_quality": qualifies})
    print(f"Locked {winner}: {stats[winner]}, all validation quality groups passed {qualifies}", flush=True)


def report():
    path = OUT / "lock.json"
    frozen = read_json(path)
    data = read_json(OUT / "holdout_seed2.json")
    c = data["config"]
    if (c["lock"] != checkpoint_sha256(path) or c["checkpoint"] != frozen["holdout_checkpoint"]
            or c["inputs"] != frozen["inputs"] or c["inputs"] != inputs() or c["reference"] != "test"
            or c["samples"] != N or c["methods"] != frozen["methods"]
            or any(checkpoint_sha256(OUT / n) != h for n, h in frozen["validation"].items())):
        raise ValueError("Holdout or validation sources differ from the locked comparison")
    groups = checked_group(data, frozen["seeds"])
    usage, versus_midpoint, versus_numeric, limited_comparison = {}, {}, {}, {}
    for context, group in groups.items():
        rows = [r for r in data["rows"] if r["context"] == context]
        versus_midpoint[context] = {m: contrast(rows, m, "midpoint") for m in group if m != "midpoint"}
        versus_numeric[context] = contrast(rows, "qwen_repair", "numeric_repair")
        limited_comparison[context] = {"three": contrast(rows, "qwen_three", "numeric_three"),
                                       "six": contrast(rows, "qwen_limited", "numeric_limited")}
        usage[context] = {}
        for method, metrics in group.items():
            records = [row["usage"][method] for row in rows]
            actions = np.sum([row["actions"] for row in records], axis=0).tolist()
            steps = np.sum([row["steps"] for row in records], axis=0).tolist()
            calls = sum(row["denoiser_calls"] for row in records)
            if sum(actions) != len(rows) * N or sum(steps) != len(rows) * N or calls > STEPS * len(rows) * N:
                raise ValueError("A report violates the repair or call budget")
            usage[context][method] = {"actions": actions, "steps": steps, "denoiser_calls": calls}
            print(f"{context} {method}: hits {metrics['hit']:.2%}, FBD {metrics['fbd']:.4f}, "
                  f"span {metrics['span']:.5f}, diversity {metrics['diversity']:.5f}, quality {metrics['quality_pass']}, "
                  f"repairs {sum(actions[1:])}", flush=True)
    m = frozen["selected"]
    criteria = {"validation_quality": frozen["validation_quality"],
                "canonical_gain": groups["canonical"][m]["paired"]["qwen"]["ci95"][0] > 0,
                "both_quality": all(g[m]["quality_pass"] for g in groups.values()),
                "transfer": groups["short_spacer"][m]["paired"]["qwen"]["hit_delta"] >= -0.01}
    save_json(OUT / "report.json", {"lock_sha256": checkpoint_sha256(path), "selected": m, "groups": groups,
                                  "usage": usage, "versus_midpoint": versus_midpoint,
                                  "qwen_versus_numeric": versus_numeric, "limited_qwen_versus_numeric": limited_comparison,
                                  "qualification": criteria,
                                  "qualifies": all(criteria.values()), "seeds": frozen["seeds"], "samples": N})
    print(m, criteria, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "validate", "lock", "holdout", "report"))
    parser.add_argument("--slot", type=int, choices=(0, 1, 2))
    parser.add_argument("--stage", type=int, choices=(1, 2))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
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
        b = Benchmark(args.checkpoint, args.device, 128)
        if args.mode == "collect":
            if args.stage is None or (OUT / "lock.json").exists():
                parser.error("Replay collection requires a stage and an open validation study")
            collect(b, args.checkpoint, args.slot, args.stage)
        else:
            evaluate(b, args.checkpoint, args.slot, args.mode)


if __name__ == "__main__":
    main()
