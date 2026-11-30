"""Reproducible offline LLM policy search: baselines -> 4 proposals -> 4 revisions.

This command never calls an LLM API or invents response provenance. Supply the
actual JSON response to each exported prompt using --mode evaluate --response.
Historical scripts/results retain their original behavior. See README for usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import sys
from datetime import datetime, timezone

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dfm.alphabet import canonical, decode_many
from dfm.experiment import aggregate_run_metrics, benchmark_method, load_experiment_assets, run_method_seeds
from dfm.motif import default_tal1_motif
from dfm.policies import (AdaptiveExpressionPolicy, DEFAULT_GAMMA_MAX, ExpressionPolicy,
                          adaptive_constant_candidates, adaptive_hand_written_candidates,
                          adaptive_searched_candidates, build_llm_prompt, constant_candidates,
                          hand_written_candidates, load_llm_candidates,
                          policy_fingerprint, select_best_policy, simple_searched_candidates)
from dfm.policy_comparison import (assess_policy, confirm_policy, select_noninferior_policy,
                                   validate_contract)


def sha(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


def write(path: Path, data: dict) -> None:
    """Immutable artifacts prevent accidental replacement of a search protocol."""
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=("baselines", "prepare", "evaluate", "confirm"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--contract", type=Path)
    p.add_argument("--baseline-results", type=Path)
    p.add_argument("--checkpoints", type=Path, nargs="+", default=[ROOT / "checkpoints/base_dfm_20261127_020259.ckpt"])
    p.add_argument("--fbd-checkpoint", type=Path, default=ROOT / "checkpoints/fbd_classifier.pt")
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--gamma", type=float, default=20000)
    p.add_argument("--policy-controls", choices=("rho", "rho_gamma"), default="rho")
    p.add_argument("--gamma-max", type=float, default=DEFAULT_GAMMA_MAX)
    p.add_argument("--num-samples", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--timing-repeats", type=int, default=3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--include-excerpts", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--round", type=int, choices=(1, 2))
    p.add_argument("--response", type=Path)
    p.add_argument("--confirmation-seeds", type=int, nargs="+", default=[101, 102, 103])
    p.add_argument("--confirmation-steps", type=int, nargs="+")
    p.add_argument("--confirmation-samples", type=int, default=1024)
    p.add_argument("--bootstrap-resamples", type=int, default=100000)
    p.add_argument("--fresh-reference", type=Path,
                   help="Optional .npz with 'sequences', disjoint from all existing K562 splits.")
    return p


def validate_config(config: dict) -> None:
    if config["budget"] not in (2, 4, 6, 8):
        raise ValueError("two equal rounds require an even proposal budget between 2 and 8")
    if config["timing_repeats"] < 3:
        raise ValueError("at least three timed repeats are required for every approach")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("sampling seeds must be nonempty and unique")
    if not config["checkpoints"] or len(set(config["checkpoints"])) != len(config["checkpoints"]):
        raise ValueError("checkpoints must be unique")
    if config["steps"] < 1 or config["num_samples"] < 2 or config["batch_size"] < 1 or not math.isfinite(config["gamma"]) or config["gamma"] < 0:
        raise ValueError("invalid sampling configuration")
    if config.get("policy_controls", "rho") not in ("rho", "rho_gamma"):
        raise ValueError("unknown policy controls")
    if config.get("policy_controls") == "rho_gamma":
        cap = config.get("gamma_max", DEFAULT_GAMMA_MAX)
        if not math.isfinite(cap) or not 0 < config["gamma"] <= cap:
            raise ValueError("rho_gamma search requires 0 < nominal gamma <= finite gamma_max")
    if not Path(config["fbd_checkpoint"]).is_file():
        raise ValueError("FBD checkpoint is required; metrics may not be silently omitted")


def verify_inputs(config: dict) -> None:
    validate_config(config)
    for path, expected in config["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError(f"input changed after protocol freeze: {path}")
    checkpoint_hashes = [config["input_sha256"][p] for p in config["checkpoints"]]
    if len(set(checkpoint_hashes)) != len(checkpoint_hashes):
        raise ValueError("duplicate checkpoint contents cannot count as independent denoisers")


def rule(name: str, method: str = "motif_dfm", *, expr: str | None = None,
         timing: str = "shared", value: str = "joint", family: str = "baseline",
         gamma_expr: str | None = None) -> dict:
    return dict(name=name, method=method, expr=expr, timing=timing, value=value, family=family,
                gamma_expr=gamma_expr)


def control_diagnostics(records: list[dict]) -> dict:
    """Weighted validation curves, not new performance objectives."""
    diagnostics = [r["diagnostics"] for r in records if r.get("diagnostics")]
    if not diagnostics:
        return {}
    output = {}
    def weighted(values, weight_name):
        pairs = [(np.asarray(v), np.asarray(d[weight_name]))
                 for v, d in zip(values, diagnostics) if len(v) and len(d.get(weight_name, []))]
        if not pairs:
            return []
        numerator = np.sum([v * w for v, w in pairs], axis=0)
        denominator = np.sum([w for _, w in pairs], axis=0)
        return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0).tolist()
    for key, weights in (("mean_gamma_eligible", "guidance_eligible_fraction"),
                          ("mean_rho_eligible", "joint_eligible_fraction")):
        output[key] = weighted([d.get(key, []) for d in diagnostics], weights)
    for key in ("r", "q", "w", "entropy", "p_min"):
        values = [d.get("control_feature_means", {}).get(key, []) for d in diagnostics]
        curve = weighted(values, "guidance_eligible_fraction")
        if curve:
            output[f"mean_{key}_eligible"] = curve
    output["description"] = "Per-step means conditional on eligibility, pooled across runs. Zero where no eligible examples."
    return output


def evaluate_rule(item: dict, config: dict, out: Path, *, split: str = "val",
                  reference_override: np.ndarray | None = None) -> dict:
    """All approaches receive identical sampling/benchmark resources."""
    spec = default_tal1_motif()
    adaptive = item.get("gamma_expr") is not None
    if adaptive and config.get("policy_controls", "rho") != "rho_gamma":
        raise ValueError("adaptive rules require a frozen rho_gamma experiment")
    if adaptive:
        pol = AdaptiveExpressionPolicy(item["expr"], item["gamma_expr"], name=item["name"],
            family=item["family"], gamma_max=config.get("gamma_max", DEFAULT_GAMMA_MAX))
    else:
        pol = ExpressionPolicy(item["expr"], name=item["name"], family=item["family"]) if item["expr"] is not None else None
    if config.get("policy_controls") == "rho_gamma" and item["family"] != "baseline" and not adaptive:
        raise ValueError("every competing policy family must supply both controls in rho_gamma mode")
    records, archives = [], []
    for index, checkpoint in enumerate(config["checkpoints"]):
        model, fbd, splits, manifest, device = load_experiment_assets(
            checkpoint, config["raw_dir"], config["fbd_checkpoint"], config["device"])
        reference = reference_override if reference_override is not None else splits[split]
        kwargs = dict(num_samples=config["num_samples"], num_steps=config["steps"],
                      batch_size=config["batch_size"], gamma=config["gamma"],
                      timing=item["timing"], value=item["value"], policy=None if adaptive else pol,
                      control_policy=pol if adaptive else None,
                      gamma_max=config.get("gamma_max", DEFAULT_GAMMA_MAX), device=device)
        result = run_method_seeds(item["method"], model, spec, reference,
                                  train=splits["train"], fbd_model=fbd,
                                  seeds=config["seeds"], return_sequences=True, **kwargs)
        out.mkdir(parents=True, exist_ok=True)
        archive = out / f"denoiser_{index}.npz"
        if archive.exists():
            raise FileExistsError(f"samples already exist: {archive}; use a fresh output directory")
        np.savez_compressed(archive, **{f"seed_{s}": v for s, v in result["sequences_by_seed"].items()})
        archives.append({"path": str(archive.resolve()), "sha256": sha(archive)})
        for rec in result["per_run"]:
            measurements = benchmark_method(item["method"], model, spec,
                seed=rec["seed"], repeats=config["timing_repeats"], **kwargs)
            rec.update(ms_per_seq=float(np.median(measurements)), timing_repeats_ms=measurements,
                       checkpoint_id=f"denoiser_{index}")
            records.append(rec)
        del model, fbd
    summary = aggregate_run_metrics(records)
    if not all(np.isfinite(v) for v in [summary["gc_abs_difference_mean"], summary["gc_std_ratio_error_mean"]]):
        raise ValueError("reference has undefined GC statistics")
    return {**item, "summary": summary, "per_run": records, "sample_archives": archives,
            "ast_nodes": pol.ast_nodes if pol else 0, "manifest": manifest,
            "control_diagnostics": control_diagnostics(records)}


def baselines(args) -> None:
    if not args.contract:
        raise ValueError("--contract is required for baselines")
    contract = validate_contract(read(args.contract))
    contract_sha256 = sha(args.contract)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if (args.out_dir / "baseline_results.json").exists():
        raise FileExistsError("baseline results already exist; use --mode prepare or a new directory")
    config = {key: getattr(args, key) for key in
              ("steps", "gamma", "num_samples", "batch_size", "seeds", "budget", "timing_repeats", "device",
               "policy_controls", "gamma_max")}
    config.update(checkpoints=[str(p.resolve()) for p in args.checkpoints],
                  raw_dir=str(args.raw_dir.resolve()), fbd_checkpoint=str(args.fbd_checkpoint.resolve()), split="val")
    validate_config(config)
    inputs = [*config["checkpoints"], config["fbd_checkpoint"], str(args.raw_dir.resolve() / "dhs.txt")]
    config["input_sha256"] = {p: sha(p) for p in inputs}
    verify_inputs(config)
    definitions = [rule("unguided", "unguided"), rule("overwrite", "overwrite"), rule("clamp", "clamp"),
                   rule("ind_qi", timing="independent", value="independent"),
                   rule("ind_qb", timing="independent"),
                   rule("shared_qi", expr="1.0 if (m1 > 0 and m2 > 0) else 0.25", value="independent"),
                   rule("shared_qb", expr="1.0 if (m1 > 0 and m2 > 0) else 0.25")]
    known = {x["name"] for x in definitions} | {"constant", "hand_written", "searched"}
    if set(contract["comparators"]) - known:
        raise ValueError("contract names unsupported baselines")
    results = {}
    for item in definitions:
        print(f"Evaluating baseline {item['name']}", flush=True)
        results[item["name"]] = evaluate_rule(item, config, args.out_dir / "samples" / item["name"])
    candidates = {}
    if args.policy_controls == "rho_gamma":
        bounds = dict(gamma=args.gamma, gamma_max=args.gamma_max)
        families = (("constant", adaptive_constant_candidates(args.budget, **bounds)),
                    ("hand_written", adaptive_hand_written_candidates(args.budget, **bounds)),
                    ("searched", adaptive_searched_candidates(args.budget, seed=0, **bounds)))
    else:
        families = (("constant", constant_candidates(args.budget)),
                    ("hand_written", hand_written_candidates(args.budget)),
                    ("searched", simple_searched_candidates(args.budget, seed=0)))
    for family, specs in families:
        candidates[family] = []
        for spec in specs:
            print(f"Evaluating {family}: {spec.name}", flush=True)
            candidates[family].append(evaluate_rule(rule(spec.name, expr=spec.expr, family=family,
                                                       gamma_expr=spec.gamma_expr),
                config, args.out_dir / "samples" / family / spec.name))
        selection = select_best_policy(candidates[family], results["unguided"]["summary"])
        chosen = next(c for c in candidates[family] if c["name"] == selection["winner"]["name"])
        results[family] = chosen
    artifact = args.out_dir / "baseline_results.json"
    write(artifact, {"config": config, "results": results, "candidates": candidates,
                     "contract": contract, "contract_sha256": contract_sha256,
                     "baseline_selection": "legacy hit-rate objective, same candidate count/resources for every family",
                     "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                     "cuda": torch.version.cuda}})
    args.baseline_results = artifact
    prepare(args)


def prompt_round(out: Path, plan: dict, baseline: dict, round_index: int, feedback: list[dict]) -> None:
    context = {name: {**r["summary"], "control_diagnostics": r.get("control_diagnostics", {})}
               for name, r in baseline["results"].items()}
    text = build_llm_prompt(default_tal1_motif(), context,
        include_excerpts=plan["include_excerpts"], num_candidates=plan["config"]["budget"] // 2,
        gamma=plan["config"]["gamma"], num_steps=plan["config"]["steps"],
        metric_contract=plan["contract"], feedback=feedback, round_index=round_index,
        policy_controls=plan["config"].get("policy_controls", "rho"),
        gamma_max=plan["config"].get("gamma_max", DEFAULT_GAMMA_MAX)) + "\n"
    folder = out / f"round{round_index}"
    folder.mkdir(parents=True, exist_ok=True)
    prompt = folder / "prompt.txt"
    with prompt.open("x") as handle:
        handle.write(text)
    policy_controls = plan["config"].get("policy_controls", "rho")
    candidate_schema = {"name": "unique_name", "expr": "rho expression", "rationale": "hypothesis"}
    if policy_controls == "rho_gamma":
        candidate_schema["gamma_expr"] = "actual guidance strength expression"
    write(folder / "request.json", {"round": round_index, "prompt_sha256": sha(prompt),
        "policy_controls": policy_controls, "gamma_max": plan["config"].get("gamma_max", DEFAULT_GAMMA_MAX),
        "num_candidates": plan["config"]["budget"] // 2, "include_excerpts": plan["include_excerpts"],
        "response_schema": {"model": "actual model identifier", "round": round_index,
            "prompt_sha256": sha(prompt), "include_excerpts": plan["include_excerpts"],
            "policy_controls": policy_controls, "candidates": [candidate_schema]}})
    print(f"Round {round_index} prompt: {prompt}\nRequest metadata: {folder / 'request.json'}", flush=True)


def prepare(args) -> None:
    baseline_path = (args.baseline_results or args.out_dir / "baseline_results.json").resolve()
    baseline = read(baseline_path)
    config = baseline["config"]
    verify_inputs(config)
    if config.get("split") != "val":
        raise ValueError("only validation baselines can be supplied to the LLM")
    contract = validate_contract(read(args.contract) if args.contract else baseline["contract"])
    if contract != baseline["contract"]:
        raise ValueError("contract must be frozen before baseline evaluation")
    # Validate availability/finiteness of every contracted metric before writing prompts.
    select_noninferior_policy([], {n: r["summary"] for n, r in baseline["results"].items()}, contract)
    plan = {"created_at": datetime.now(timezone.utc).isoformat(), "config": config,
            "baseline_results": str(baseline_path), "baseline_sha256": sha(baseline_path),
            "contract": contract, "include_excerpts": args.include_excerpts,
            "family": "llm_with_excerpts" if args.include_excerpts else "llm_no_excerpts",
            "protocol": "two equal proposal rounds; invalid/duplicate submissions count; no LLM API calls"}
    write(args.out_dir / "plan.json", plan)
    prompt_round(args.out_dir, plan, baseline, 1, [])


def load_plan(out: Path) -> tuple[dict, dict]:
    plan = read(out / "plan.json")
    if sha(plan["baseline_results"]) != plan["baseline_sha256"]:
        raise ValueError("baseline artifact changed after protocol freeze")
    baseline = read(plan["baseline_results"])
    if plan["config"] != baseline["config"] or plan["contract"] != baseline["contract"]:
        raise ValueError("search configuration/contract changed after baseline evaluation")
    verify_inputs(plan["config"])
    return plan, baseline


def evaluate(args) -> None:
    if not args.response or not args.round:
        raise ValueError("evaluate requires --round and --response")
    plan, baseline = load_plan(args.out_dir)
    index = args.round
    folder = args.out_dir / f"round{index}"
    if (folder / "evaluation.json").exists():
        raise FileExistsError("this round is already evaluated")
    previous = read(args.out_dir / "round1/evaluation.json") if index == 2 else {"records": [], "submitted_expressions": []}
    request = read(folder / "request.json")
    if sha(folder / "prompt.txt") != request["prompt_sha256"]:
        raise ValueError("recorded prompt changed")
    if request["include_excerpts"] != plan["include_excerpts"] or request["num_candidates"] != plan["config"]["budget"] // 2:
        raise ValueError("request does not match the frozen proposal protocol")
    if request.get("policy_controls", "rho") != plan["config"].get("policy_controls", "rho"):
        raise ValueError("request controls do not match frozen protocol")
    if request.get("gamma_max", DEFAULT_GAMMA_MAX) != plan["config"].get("gamma_max", DEFAULT_GAMMA_MAX):
        raise ValueError("request guidance cap does not match frozen protocol")
    response = read(args.response)
    if response.get("round") != index or response.get("include_excerpts") != plan["include_excerpts"]:
        raise ValueError("response round/excerpt condition does not match request")
    if not isinstance(response.get("model"), str) or not response["model"].strip():
        raise ValueError("response must identify the actual source model")
    valid, rejected, metadata = load_llm_candidates(args.response,
        budget=plan["config"]["budget"] // 2, expected_count=request["num_candidates"],
        expected_prompt_sha256=request["prompt_sha256"], family=plan["family"],
        previous_expressions=tuple(previous["submitted_expressions"]),
        policy_controls=plan["config"].get("policy_controls", "rho"),
        gamma_max=plan["config"].get("gamma_max", DEFAULT_GAMMA_MAX))
    all_names = [r.get("name") for r in response["candidates"] if isinstance(r, dict)]
    old_names = set(previous.get("submitted_names", [r["name"] for r in previous["records"]]))
    if any(not isinstance(n, str) or not n for n in all_names) or len(set(all_names)) != len(all_names) or set(all_names) & old_names:
        raise ValueError("candidate names must be unique across both rounds")
    # Preserve exact response bytes, including rejected candidates and provenance.
    with (folder / "response.json").open("xb") as handle:
        handle.write(args.response.read_bytes())
    comparator_summaries = {n: r["summary"] for n, r in baseline["results"].items()}
    records = []
    for i, pol in enumerate(valid):
        print(f"Evaluating round {index}: {pol.name}", flush=True)
        item = rule(pol.name, expr=pol.expr, family=plan["family"], gamma_expr=getattr(pol, "gamma_expr", None))
        record = evaluate_rule(item, plan["config"], folder / "samples" / f"candidate_{i}")
        record["assessment"] = assess_policy(record["summary"], comparator_summaries, plan["contract"])
        records.append(record)
    expressions = list(previous["submitted_expressions"])
    for item in response["candidates"]:
        if isinstance(item, dict) and isinstance(item.get("expr"), str):
            try:
                expressions.append(policy_fingerprint(item["expr"], item.get("gamma_expr")))
            except (SyntaxError, TypeError):
                pass
    write(folder / "evaluation.json", {"metadata": metadata, "records": records,
        "rejected": rejected, "submitted_expressions": expressions,
        "submitted_names": sorted(old_names | set(all_names))})
    feedback = [{"name": r["name"], "expr": r["expr"], "gamma_expr": r.get("gamma_expr"),
                 "summary": r["summary"], "control_diagnostics": r.get("control_diagnostics", {}),
                 "assessment": r["assessment"]} for r in previous["records"] + records]
    feedback.extend({"name": r["name"], "expr": r["expr"], "gamma_expr": r.get("gamma_expr"),
                     "rejected": r["error"]} for r in rejected)
    if index == 1:
        prompt_round(args.out_dir, plan, baseline, 2, feedback)
    else:
        candidates = previous["records"] + records
        selection = select_noninferior_policy(candidates, comparator_summaries, plan["contract"])
        write(args.out_dir / "selection.json", selection)
        winner = selection["winner"]
        write(args.out_dir / "selected_policies.json", {
            "gamma": plan["config"]["gamma"], "steps": plan["config"]["steps"],
            "budget_per_family": plan["config"]["budget"], "max_ast_nodes": 40,
            "policy_controls": plan["config"].get("policy_controls", "rho"),
            "gamma_max": plan["config"].get("gamma_max", DEFAULT_GAMMA_MAX),
            "contract": plan["contract"], "evidence": "validation_point_estimates_only",
            "winners": {plan["family"]: {**{k: winner[k] for k in ("name", "expr", "feasible")},
                **({"gamma_expr": winner["gamma_expr"]} if winner.get("gamma_expr") is not None else {})}} if winner else {}})
        print(selection["reason"], flush=True)


def metric_blocks(record: dict) -> dict:
    blocks = {}
    for run in record["per_run"]:
        blocks.setdefault(run["checkpoint_id"], {})[str(run["seed"])] = aggregate_run_metrics([run])
    return blocks


def fresh_reference(path: Path, config: dict) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        sequences = archive["sequences"]
    if sequences.ndim != 2 or sequences.shape[1] != 200 or len(sequences) < 2:
        raise ValueError("fresh reference must have shape (N>=2, 200)")
    if not np.issubdtype(sequences.dtype, np.integer) or not ((sequences >= 0) & (sequences < 4)).all():
        raise ValueError("fresh reference must contain integer nucleotide IDs 0..3")
    _, _, splits, _, _ = load_experiment_assets(config["checkpoints"][0], config["raw_dir"],
                                               config["fbd_checkpoint"], "cpu")
    known = {canonical(s) for split in splits.values() for s in decode_many(split)}
    incoming = [canonical(s) for s in decode_many(sequences)]
    if known.intersection(incoming) or len(set(incoming)) != len(incoming):
        raise ValueError("fresh reference overlaps an existing K562 split or contains canonical duplicates")
    return sequences.astype(np.int8)


def confirm(args) -> None:
    plan, baseline = load_plan(args.out_dir)
    selected = read(args.out_dir / "selection.json")
    if not selected["winner"]:
        raise ValueError("no qualifying validation policy to confirm")
    seeds = args.confirmation_seeds
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or set(seeds) & set(plan["config"]["seeds"]):
        raise ValueError("confirmation requires at least two unique seeds disjoint from search seeds")
    folder = args.out_dir / "confirmation"
    if folder.exists():
        raise FileExistsError("confirmation already started; its protocol/results may not be overwritten")
    steps = args.confirmation_steps or list(dict.fromkeys([plan["config"]["steps"], 16]))
    if len(set(steps)) != len(steps) or any(k < 1 for k in steps):
        raise ValueError("confirmation step budgets must be positive and unique")
    if args.confirmation_samples < 2:
        raise ValueError("confirmation requires at least two samples per seed")
    external = fresh_reference(args.fresh_reference, plan["config"]) if args.fresh_reference else None
    role = "external_reference_disjoint_from_known_K562_splits" if external is not None else "exploratory_existing_chr1"
    definitions = {name: {**{k: baseline["results"][name][k] for k in
        ("name", "method", "expr", "timing", "value", "family")},
        "gamma_expr": baseline["results"][name].get("gamma_expr")}
        for name in plan["contract"]["comparators"]}
    definitions["llm_candidate"] = {**{k: selected["winner"][k] for k in
        ("name", "method", "expr", "timing", "value", "family")},
        "gamma_expr": selected["winner"].get("gamma_expr")}
    protocol = {"config": plan["config"], "contract": plan["contract"], "definitions": definitions,
                "seeds": seeds, "steps": steps, "samples": args.confirmation_samples,
                "bootstrap_resamples": args.bootstrap_resamples, "evaluation_role": role,
                "fresh_reference_sha256": sha(args.fresh_reference) if args.fresh_reference else None,
                "selection_sha256": sha(args.out_dir / "selection.json")}
    write(folder / "protocol.json", protocol)
    cases = {}
    for k in steps:
        config = {**plan["config"], "steps": k, "seeds": seeds, "num_samples": args.confirmation_samples}
        names = list(definitions)
        random.Random(1000 + k).shuffle(names)
        records = {}
        for name in names:
            print(f"Confirmation K={k}: {name}", flush=True)
            record = evaluate_rule(definitions[name], config, folder / f"K{k}" / name,
                                   split="test", reference_override=external)
            write(folder / f"K{k}" / f"{name}.json", record)
            records[name] = record
        # Allocate the familywise error budget across step-budget cases as well.
        confirmation_contract = {**plan["contract"], "alpha": plan["contract"].get("alpha", 0.05) / len(steps)}
        assessment = confirm_policy(metric_blocks(records["llm_candidate"]),
            {name: metric_blocks(records[name]) for name in plan["contract"]["comparators"]},
            confirmation_contract, num_resamples=args.bootstrap_resamples, seed=k)
        cases[str(k)] = assessment
    passes = all(case["qualifies"] for case in cases.values())
    all_metrics = all(case["all_metrics_covered"] for case in cases.values())
    write(folder / "report.json", {"cases": cases, "evaluation_role": role,
        "passes_statistical_contract": passes,
        "all_metrics_covered": all_metrics,
        "fresh_confirmation_claim_supported": passes and external is not None and all_metrics,
        "reference_caveat": "Disjointness from known K562 splits is checked. External data provenance "
                            "and prior inspection remain the experimenter's responsibility."})


def main() -> None:
    args = parser().parse_args()
    try:
        {"baselines": baselines, "prepare": prepare, "evaluate": evaluate, "confirm": confirm}[args.mode](args)
    except (ValueError, KeyError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
