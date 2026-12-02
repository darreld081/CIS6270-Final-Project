"""Compare ranked motif repairs under the previously validated mild guidance."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from adaptive_repair import OUT as REPAIR_OUT, choose, generators_for, initial, step_paths
from adaptive_repair_study import fit_checkpoints, inputs as repair_inputs, limited_reopening
from advanced_kernel import Action, Benchmark, CONTROL, fixed
from advanced_study import read_json
from path_count_study import contrast
from regularized_study import benchmark_context
from repair_quality import incumbent
from repair_quality_study import LIMITS, N, checked_group
from sampler_experiment import HERE, MASK_ID, ROOT, STEPS, checkpoint_sha256, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.fbd import embed, frechet_distance, load_classifier
from dfm.metrics import mean_pairwise_hamming
from dfm.motif import default_tal1_motif, held_out_motif_specs, motif_matches, spanning_motif_kmer_jsd

OUT = HERE / "results/mild_repair_v1"
VALIDATION = {0: {"canonical": (6401, 6402, 6403), "short_spacer": (6411, 6412)},
              1: {"canonical": (6421, 6422, 6423), "short_spacer": (6431, 6432)}}
HOLDOUT = {"canonical": tuple(range(6501, 6509)), "short_spacer": tuple(range(6511, 6517))}
CONTROLS = ("original", "qwen", "mild", "midpoint")
VARIANTS = {f"{kind}_{cap}": (head, cap) for kind, head in (("qwen", 0), ("numeric", 1)) for cap in (4, 8, 12)}
MILD = fixed(Action(strength=1.15))


def signatures():
    return {**repair_inputs(), str(Path(__file__).resolve().relative_to(ROOT)): checkpoint_sha256(Path(__file__))}


def generate(bench, methods, scores, seed):
    tracks = [initial(bench, N) for _ in methods]
    gen = generators_for(seed, len(methods))
    qwen = incumbent()
    values = [CONTROL if m == "original" else qwen if m in ("qwen", "midpoint") else MILD for m in methods]
    mid = tuple(i for i, m in enumerate(methods) if m == "midpoint")
    policies = {m: limited_reopening(scores[head], N, cap / N) for m, (head, cap) in VARIANTS.items() if m in methods}
    for step in range(STEPS):
        actions = [choose(bench, tr, step, policies.get(m)) for tr, m in zip(tracks, methods)]
        step_paths(bench, tracks, step, actions, gen, values, seed, mid)
    if any((tr.x == MASK_ID).any() for tr in tracks):
        raise RuntimeError("An output is incomplete")
    return {m: (t.x.to(torch.int8).numpy(), {
        "actions": t.action.bincount(minlength=4).tolist(), "steps": t.when.bincount(minlength=STEPS + 1).tolist(),
        "denoiser_calls": N * STEPS - (int((t.action == 0).sum()) if m == "midpoint" else 0),
    }) for m, t in zip(methods, tracks)}


def evaluate(bench, checkpoint, slot, mode):
    identity, sources = checkpoint_sha256(checkpoint), signatures()
    path = OUT / "lock.json"
    if mode == "holdout":
        locked = read_json(path)
        if locked["inputs"] != sources or locked["checkpoint"] != identity:
            raise ValueError("The held-out checkpoint or frozen inputs differ")
        reference, seeds, methods = "test", locked["seeds"], locked["methods"]
        lock_hash = checkpoint_sha256(path)
    else:
        if path.exists() or identity != fit_checkpoints()[str(slot)]:
            raise ValueError("Validation is closed or uses a different checkpoint")
        reference, methods = "val", [*CONTROLS, *VARIANTS]
        seeds, lock_hash = {k: list(v) for k, v in VALIDATION[slot].items()}, None
    config = {"inputs": sources, "checkpoint": identity, "reference": reference, "seeds": seeds,
              "methods": methods, "samples": N, "lock": lock_hash}
    out = OUT / f"{mode}_seed{slot}.json"
    data = read_json(out) if out.exists() else {"config": config, "rows": []}
    if data["config"] != config:
        raise ValueError("Existing rows differ from this evaluation configuration")

    rows = read_json(REPAIR_OUT / "round2/reopen_scores.json")["rows"]
    scores = [{tuple(row[:4]): row[i] for row in rows} for i in (4, 5)]
    raw = ROOT / "data/raw/dhs.txt"
    splits, _ = build_splits_with_manifest(load_table(raw), raw_path=raw)
    ref = splits[reference]
    classifier, _ = load_classifier(ROOT / "checkpoints/fbd_classifier.pt", device="cpu")
    features = embed(classifier, ref)
    specs = {"canonical": default_tal1_motif(), "short_spacer": held_out_motif_specs()[2]}
    for context, cohort in seeds.items():
        benchmark_context(bench, specs[context])
        for seed in cohort:
            if any(r["context"] == context and r["seed"] == seed for r in data["rows"]):
                continue
            metrics, usage = {}, {}
            for method, (x, u) in generate(bench, methods, scores, seed).items():
                metrics[method] = {"hit": float(motif_matches(x, bench.spec)["both"].mean()),
                                   "fbd": float(frechet_distance(embed(classifier, x), features)),
                                   "span": float(spanning_motif_kmer_jsd(x, ref, bench.spec, 4)),
                                   "diversity": mean_pairwise_hamming(x, 50_000, np.random.default_rng(seed))}
                usage[method] = u
            data["rows"].append({"context": context, "seed": seed, "metrics": metrics, "usage": usage})
            save_json(out, data)
            print(f"Mild {mode} checkpoint {slot} {context} {seed}: "
                  + ", ".join(f"{m} {v['hit']:.2%}" for m, v in metrics.items()), flush=True)


def lock(checkpoint):
    path = OUT / "lock.json"
    if path.exists() or (OUT / "holdout_seed2.json").exists():
        raise ValueError("The held-out comparison is already locked")
    signature = signatures()
    train = fit_checkpoints()
    previous = read_json(REPAIR_OUT / "lock.json")["holdout_checkpoint"]
    identity = checkpoint_sha256(checkpoint)
    if identity in (*train.values(), previous):
        raise ValueError("The mild-guidance study requires a fourth distinct checkpoint")
    validation, profiles = {}, {}
    for slot, groups in VALIDATION.items():
        val = OUT / f"validate_seed{slot}.json"
        data = read_json(val)
        c = data["config"]
        if (c["inputs"] != signature or c["checkpoint"] != train[str(slot)] or c["reference"] != "val"
                or c["samples"] != N or c["methods"] != [*CONTROLS, *VARIANTS]):
            raise ValueError("Validation inputs differ from the designated candidates")
        profiles[str(slot)] = checked_group(data, groups)
        validation[val.name] = checkpoint_sha256(val)
    groups = [g for by_checkpoint in profiles.values() for g in by_checkpoint.values()]
    scores = {m: {"quality_groups": sum(g[m]["quality_pass"] for g in groups),
                  "hit_gain": float(np.mean([g[m]["paired"]["qwen"]["hit_delta"] for g in groups]))}
              for m in VARIANTS}
    selected = max(VARIANTS, key=lambda m: (scores[m]["quality_groups"], scores[m]["hit_gain"]))
    cap = VARIANTS[selected][1]
    methods = [*CONTROLS, f"qwen_{cap}", f"numeric_{cap}"]
    save_json(path, {"inputs": signature, "validation": validation, "training_checkpoints": train,
                     "previous_holdout_checkpoint": previous, "checkpoint": identity, "seeds": HOLDOUT,
                     "selected": selected, "methods": methods, "cap": cap, "samples": N,
                     "quality_limits": LIMITS, "validation_quality": scores[selected]["quality_groups"] == len(groups),
                     "selection": "Highest mean validation hit gain among candidates passing the most quality groups."})
    save_json(OUT / "validation_summary.json", {"groups": profiles, "selection": scores, "selected": selected})
    print(f"Mild locked {selected}: {scores[selected]}", flush=True)


def report():
    path = OUT / "lock.json"
    frozen, data = read_json(path), read_json(OUT / "holdout_seed2.json")
    c = data["config"]
    if (c["lock"] != checkpoint_sha256(path) or c["inputs"] != frozen["inputs"] or c["inputs"] != signatures()
            or c["checkpoint"] != frozen["checkpoint"] or c["reference"] != "test" or c["samples"] != N
            or c["methods"] != frozen["methods"]
            or any(checkpoint_sha256(OUT / n) != h for n, h in frozen["validation"].items())):
        raise ValueError("Held-out metrics or sources differ from the lock")
    groups = checked_group(data, frozen["seeds"])
    contrasts, usage = {}, {}
    cap = frozen["cap"]
    for context, g in groups.items():
        rows = [r for r in data["rows"] if r["context"] == context]
        contrasts[context] = {name: contrast(rows, a, b) for name, a, b in (
            ("qwen_rank_vs_mild", f"qwen_{cap}", "mild"), ("numeric_rank_vs_mild", f"numeric_{cap}", "mild"),
            ("qwen_vs_numeric", f"qwen_{cap}", f"numeric_{cap}"), ("selected_vs_midpoint", frozen["selected"], "midpoint"))}
        usage[context] = {}
        for method, metrics in g.items():
            spent = [sum(r["usage"][method]["actions"][1:]) for r in rows]
            if method in VARIANTS and any(n > cap for n in spent):
                raise ValueError("A ranked policy exceeded the cap")
            usage[context][method] = sum(spent)
            print(f"{context} {method}: hits {metrics['hit']:.2%}, FBD {metrics['fbd']:.4f}, "
                  f"span {metrics['span']:.5f}, diversity {metrics['diversity']:.5f}, quality {metrics['quality_pass']}",
                  flush=True)
    m = frozen["selected"]
    criteria = {"validation_quality": frozen["validation_quality"],
                "canonical_gain": groups["canonical"][m]["paired"]["qwen"]["ci95"][0] > 0,
                "both_quality": all(g[m]["quality_pass"] for g in groups.values()),
                "transfer": groups["short_spacer"][m]["paired"]["qwen"]["hit_delta"] >= -0.01}
    save_json(OUT / "report.json", {"lock_sha256": checkpoint_sha256(path), "selected": m,
                                  "groups": groups, "contrasts": contrasts, "usage": usage, "seeds": frozen["seeds"],
                                  "qualification": criteria, "qualifies": all(criteria.values()), "samples": N})
    print(m, criteria, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "lock", "holdout", "report"))
    parser.add_argument("--slot", choices=(0, 1, 2), type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "report":
        report()
    elif args.checkpoint is None:
        parser.error("Specify a denoiser checkpoint")
    elif args.mode == "lock":
        lock(args.checkpoint)
    else:
        if args.slot is None or (args.slot == 2) != (args.mode == "holdout"):
            parser.error("Only the holdout may use slot 2")
        torch.set_num_threads(4)
        evaluate(Benchmark(args.checkpoint, args.device, 128), args.checkpoint, args.slot, args.mode)


if __name__ == "__main__":
    main()
