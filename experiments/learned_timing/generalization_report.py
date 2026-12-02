"""Summarize locked K562 policy comparisons by complete sampling-seed blocks."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


HERE = Path(__file__).resolve().parent
METHODS = ("control", "slight", "early_fixed", "qwen", "regularized")
ANCHORS = METHODS[:-1]
METRICS = ("hit", "fbd", "span", "outside", "diversity")
ALLOWANCES = {"fbd": 0.025, "span": 0.006, "outside": 0.0003, "diversity": -0.003}
TRANSFER_FLOOR = -0.01
BOOTSTRAPS = 10_000
EPSILON = 1e-12


def group_runs(studies):
    groups = defaultdict(dict)
    for study in studies:
        reference = study.get("reference")
        if study.get("schema") != "regularized_sampling_v1" or reference not in {"val", "test"}:
            raise ValueError("Expected regularized_sampling_v1 with a val or test reference")
        for run in study["runs"]:
            key = reference, run["checkpoint"], run["context"]
            seed, samples = run["seed"], run["samples"]
            if type(seed) is not int or type(samples) is not int or samples < 1:
                raise ValueError(f"Invalid seed or sample count for {key}")
            if seed in groups[key]:
                raise ValueError(f"Duplicate sampling seed {seed} for {key}")
            scores = []
            for method in METHODS:
                row = run["methods"][method]
                hits = np.asarray(row["hits"])
                if hits.shape != (samples,) or hits.dtype.kind not in "biuf" or not np.isin(hits, (0, 1)).all():
                    raise ValueError(f"Invalid binary hits for {key}, seed {seed}, method {method}")
                values = np.asarray([row[k] for k in METRICS], dtype=float)
                if not np.isfinite(values).all() or not np.isclose(values[0], hits.mean(), rtol=0, atol=1e-9):
                    raise ValueError(f"Invalid metric or hit rate for {key}, seed {seed}, method {method}")
                scores.append(values)
            groups[key][seed] = samples, scores
    if not groups:
        raise ValueError("No sampling runs supplied")
    return groups


def summarize(seed_groups):
    matrices = [np.asarray([group[seed][1] for seed in sorted(group)])
                for group in seed_groups]
    means = np.mean([matrix.mean(axis=0) for matrix in matrices], axis=0)
    seed_ids = [seed for group in seed_groups for seed in group]
    interval_status = "available"
    if len(set(seed_ids)) != len(seed_ids):
        interval_status = "shared_seeds_across_groups"
    elif any(len(group) < 2 for group in seed_groups):
        interval_status = "insufficient_seeds"

    # Each sampled block retains the same paired seed for every method.
    bootstrap = None
    if interval_status == "available":
        random = np.random.default_rng(7291)
        draws = [matrix[random.integers(len(matrix), size=(BOOTSTRAPS, len(matrix))), :, 0].mean(1)
                 for matrix in matrices]
        bootstrap = np.mean(draws, axis=0)

    methods = {}
    for index, method in enumerate(METHODS):
        quality_deltas = dict(zip(METRICS[1:], (means[index, 1:] - means[0, 1:]).tolist()))
        passes = {k: (delta >= ALLOWANCES[k] - EPSILON if k == "diversity"
                      else delta <= ALLOWANCES[k] + EPSILON) for k, delta in quality_deltas.items()}
        contrasts = {}
        for anchor_index, anchor in enumerate(ANCHORS):
            if method == anchor:
                continue
            interval = None
            if bootstrap is not None:
                interval = np.quantile(bootstrap[:, index] - bootstrap[:, anchor_index], [0.025, 0.975]).tolist()
            contrasts[anchor] = {"delta": float(means[index, 0] - means[anchor_index, 0]), "ci95": interval}
        methods[method] = {
            **dict(zip(METRICS, means[index].tolist())), "paired_hit": contrasts,
            "quality_deltas_from_control": quality_deltas, "quality_pass_by_metric": passes,
            "quality_pass": all(passes.values()),
        }
    return {
        "groups": len(seed_groups), "seed_blocks": len(seed_ids),
        "samples_per_method": sum(samples for group in seed_groups for samples, _ in group.values()),
        "interval_status": interval_status, "methods": methods,
    }


def qualification(test, complete):
    if not test or test["canonical"] is None:
        return {"passed": None, "reason": "No canonical test runs"}
    if not complete:
        return {"passed": None, "reason": "The complete locked holdout is required for qualification"}
    canonical = test["canonical"]["methods"]["regularized"]["paired_hit"]
    quality_failures, transfer_failures = [], []
    for group in test["groups"]:
        tag = {"checkpoint": group["checkpoint"], "context": group["context"]}
        policy = group["methods"]["regularized"]
        if not policy["quality_pass"]:
            quality_failures.append({**tag, "metrics": [k for k, passed in policy["quality_pass_by_metric"].items()
                                                        if not passed]})
        qwen_delta = policy["paired_hit"]["qwen"]["delta"]
        if group["context"] != "canonical" and qwen_delta < TRANSFER_FLOOR - EPSILON:
            transfer_failures.append({**tag, "hit_delta_from_qwen": qwen_delta})
    criteria = {
        f"canonical_lower_interval_above_{anchor}": canonical[anchor]["ci95"] is not None
        and canonical[anchor]["ci95"][0] > 0 for anchor in ("qwen", "slight")
    }
    criteria.update(all_test_groups_pass_quality=not quality_failures, no_transfer_loss_over_1pp=not transfer_failures)
    return {
        "passed": all(criteria.values()), "criteria": criteria,
        "transfer_groups_evaluated": sum(group["context"] != "canonical" for group in test["groups"]),
        "quality_failures": quality_failures, "transfer_failures": transfer_failures,
    }


def build_report(studies, lock=None):
    studies = list(studies)
    complete = False
    if lock is not None:
        protocol, digest = lock
        expected = {
            ("test", "seed2", context, seed) for context, seeds in protocol["holdout_seeds"].items() for seed in seeds
        } | {
            ("val", f"seed{slot}", "canonical", seed) for slot, seeds in protocol["screen_seeds"].items() for seed in seeds
        }
        actual = set()
        for input_study in studies:
            if input_study["lock_sha256"] != digest:
                raise ValueError("The evaluation file was not generated under the supplied lock")
            for row in input_study["runs"]:
                if row["samples"] != protocol["samples"] or set(row["methods"]) != set(protocol["methods"]):
                    raise ValueError("Run sample count or methods differ from the locked protocol")
                actual.add((input_study["reference"], row["checkpoint"], row["context"], row["seed"]))
        if not actual <= expected:
            raise ValueError("Evaluation includes checkpoint, context, or seed groups outside the lock")
        complete = {group for group in expected if group[0] == "test"} <= actual
    by_reference = defaultdict(dict)
    for (reference, checkpoint, context), group in sorted(group_runs(studies).items()):
        by_reference[reference][checkpoint, context] = group
    reports = {}
    for reference, groups in by_reference.items():
        canonical = [group for (_, context), group in groups.items() if context == "canonical"]
        reports[reference] = {
            "groups": [{"checkpoint": checkpoint, "context": context, "seeds": sorted(group), **summarize([group])}
                       for (checkpoint, context), group in groups.items()],
            "overall": summarize(list(groups.values())),
            "canonical": summarize(canonical) if canonical else None,
        }
    return {
        "schema": "regularized_sampling_report_v1", "quality_allowance": ALLOWANCES,
        "transfer_floor_vs_qwen": TRANSFER_FLOOR,
        "interval_method": "Paired whole-seed percentile bootstrap within fixed checkpoint and context groups",
        "aggregate_weighting": "Equal weight across groups and across sampling seeds within each group",
        "references": reports, "qualification": qualification(reports.get("test"), complete),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lock", type=Path, help="Require the complete, digest-matched holdout for qualification")
    args = parser.parse_args()
    destination = args.out.resolve()
    if HERE not in destination.parents:
        parser.error("Output must stay inside the learned_timing experiment folder")
    if any(path.resolve() == destination for path in args.runs):
        parser.error("Output must be a separate file from the sampling records")
    lock = None
    if args.lock:
        contents = args.lock.read_bytes()
        lock = json.loads(contents), hashlib.sha256(contents).hexdigest()
    report = build_report((json.loads(path.read_text(encoding="utf-8")) for path in args.runs), lock)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as temporary:
        json.dump(report, temporary, indent=2, allow_nan=False)
        temporary.write("\n")
    Path(temporary.name).replace(destination)
    print(json.dumps(report["qualification"], indent=2))


if __name__ == "__main__":
    main()
