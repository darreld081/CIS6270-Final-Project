"""Evaluate the previously locked midpoint retry on the count study's fresh seeds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from advanced_kernel import Benchmark
from advanced_study import read_json
from midpoint_repair_study import BONUSES, digests as midpoint_inputs, generate
from path_count import OUT
from path_count_study import contrast
from regularized_study import benchmark_context
from repair_quality_study import N, OUT as MIDPOINT_OUT, checked_group
from sampler_experiment import ROOT, checkpoint_sha256, save_json
from dfm.data import build_splits_with_manifest, load_table
from dfm.fbd import embed, frechet_distance, load_classifier
from dfm.metrics import mean_pairwise_hamming
from dfm.motif import default_tal1_motif, held_out_motif_specs, motif_matches, spanning_motif_kmer_jsd


@torch.inference_mode()
def run(checkpoint, device):
    lock_path, old_path = OUT / "lock.json", MIDPOINT_OUT / "mid_lock.json"
    lock, previous = read_json(lock_path), read_json(old_path)
    source = read_json(OUT / "holdout_seed2.json")
    ckpt_hash = checkpoint_sha256(checkpoint)
    if (ckpt_hash != lock["holdout_checkpoint"] or ckpt_hash != previous["checkpoint"]
            or previous["hashes"] != midpoint_inputs()
            or source["config"]["lock"] != checkpoint_sha256(lock_path)):
        raise ValueError("A previously locked input differs")
    checked_group(source, lock["holdout_seeds"])
    name = previous["selected"]
    config = {**source["config"], "methods": [*source["config"]["methods"], "midpoint"],
              "midpoint_lock": checkpoint_sha256(old_path), "midpoint_policy": name,
              "source_holdout": checkpoint_sha256(OUT / "holdout_seed2.json")}
    path = OUT / "matched_midpoint.json"
    data = read_json(path) if path.exists() else {"config": config, "rows": []}
    if data["config"] != config:
        raise ValueError("The fixed midpoint comparison differs from the existing output")

    torch.set_num_threads(4)
    bench = Benchmark(checkpoint, device, 128)
    raw = ROOT / "data/raw/dhs.txt"
    splits, _ = build_splits_with_manifest(load_table(raw), raw_path=raw)
    ref = splits["test"]
    classifier, _ = load_classifier(ROOT / "checkpoints/fbd_classifier.pt", device="cpu")
    features = embed(classifier, ref)
    specs = {"canonical": default_tal1_motif(), "short_spacer": held_out_motif_specs()[2]}
    for row in source["rows"]:
        context, seed = row["context"], row["seed"]
        if any(r["context"] == context and r["seed"] == seed for r in data["rows"]):
            continue
        benchmark_context(bench, specs[context])
        samples, attempted = generate(bench, N, seed, {name: BONUSES[name]})
        for baseline in ("original", "qwen"):
            hit = motif_matches(samples[baseline], bench.spec)["both"].mean()
            if hit != row["metrics"][baseline]["hit"]:
                raise ValueError(f"Matched control differs for {context}, seed {seed}, {baseline}")
        x = samples[name]
        metrics = {"hit": float(motif_matches(x, bench.spec)["both"].mean()),
                   "fbd": float(frechet_distance(embed(classifier, x), features)),
                   "span": float(spanning_motif_kmer_jsd(x, ref, bench.spec, 4)),
                   "diversity": mean_pairwise_hamming(x, 50_000, np.random.default_rng(seed))}
        data["rows"].append({"context": context, "seed": seed, "attempts": attempted, "metrics": {
            **row["metrics"], "midpoint": metrics}})
        save_json(path, data)
        print(f"Matched midpoint, {context} seed {seed}: {metrics['hit']:.2%} hits", flush=True)
    data["groups"] = checked_group(data, lock["holdout_seeds"])
    data["vs_midpoint"] = {
        context: {method: contrast([r for r in data["rows"] if r["context"] == context], method, "midpoint")
                  for method in ("qwen_count", "qwen_feedback", "pooled_feedback")}
        for context in lock["holdout_seeds"]
    }
    save_json(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    run(args.checkpoint, args.device)
