"""Stage 4 (Idea 4): Closed-Loop Iterative Program Distillation CLI.

Runs capability-aware multi-round refinement of combinatorial sampler programs
``(blocks, abort, w_refs, time_windows)`` on held-out ``chr2`` validation, with an
equal-budget automated diagnostic search control and frozen ``chr1`` final evaluation.

Modes:
    1. ``--mode init``: evaluate Round 0 baselines on ``chr2``, anchor fidelity guards,
       save ``state.json``, and write ``round1_prompt.txt``.
    2. ``--mode step --round R --candidates roundR.json``: strictly validate and
       evaluate Round ``R`` LLM candidates on ``chr2``, update ``state.json`` and
       ``selected_program.json``, and emit ``round{R+1}_prompt.txt`` if rounds remain.
    3. ``--mode run_search_control``: run the equal-budget non-LLM diagnostic
       hill-climber across the same round schedule (e.g. 3 + 3 + 2 = 8) on ``chr2``.
    4. ``--mode evaluate_final``: evaluate the frozen closed-loop winner (plus optional
       open-loop and search-control winners) on held-out ``chr1`` across multi-seed
       base denoiser checkpoints and step budgets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dfm.block_experiment import run_structure_seeds
from dfm.blocks import (
    BlockStructure,
    independent_blocks,
    one_block,
    per_element_blocks,
)
from dfm.closed_loop import (
    FidelityGuards,
    build_closed_loop_prompt,
    compute_pareto_frontier,
    extract_mechanistic_diagnostics,
    load_closed_loop_candidates,
    propose_search_round,
    select_best_program,
)
from dfm.constraints import ConstraintSet, composite_plus_gata_grammar, default_tal1_grammar
from dfm.experiment import format_summary_markdown, load_experiment_assets

GRAMMARS = {
    "composite": default_tal1_grammar,
    "composite_plus_distal": composite_plus_gata_grammar,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("init", "step", "run_search_control", "evaluate_final"),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoints", type=Path, nargs="+", default=None)
    parser.add_argument(
        "--fbd-checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "fbd_classifier.pt",
    )
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--grammar", choices=tuple(GRAMMARS), default="composite_plus_distal")
    parser.add_argument("--w-ref", type=float, default=0.9)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--second-steps", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--round-budgets",
        type=int,
        nargs="+",
        default=[3, 3, 2],
        help="Per-round candidate budgets (default 3 3 2 -> total budget 8)",
    )
    parser.add_argument("--round", type=int, default=None, help="1-indexed round for --mode step")
    parser.add_argument("--candidates", type=Path, default=None, help="JSON file for --mode step")
    parser.add_argument("--max-outside-jsd-delta", type=float, default=0.005)
    parser.add_argument("--no-excerpt", action="store_true")
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--program", type=Path, default=None, help="Frozen closed-loop program JSON")
    parser.add_argument(
        "--search-program",
        type=Path,
        default=None,
        help="Optional frozen search-control program JSON for final comparison",
    )
    parser.add_argument(
        "--open-loop-program",
        type=Path,
        default=None,
        help="Optional frozen Stage 3 open-loop program JSON for final comparison",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _load_excerpt() -> str | None:
    path = REPO_ROOT / "results" / "val_ablation_K32" / "llm_prompt_with_excerpts.txt"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if "Source excerpt" not in text:
        return None
    paragraph = text.split("Source excerpt", 1)[1].split("\n\n", 1)[0].strip()
    return paragraph.lstrip(":").strip() or None


def _run_val_arm(
    name: str,
    *,
    model,
    constraints: ConstraintSet,
    reference: np.ndarray,
    train: np.ndarray | None,
    fbd_model,
    device: str,
    num_samples: int,
    num_steps: int,
    batch_size: int,
    seeds: list[int],
    w_ref: float,
    arm: str = "blocks",
    structure: BlockStructure | None = None,
) -> dict[str, Any]:
    print(f"  [{name}] ...", flush=True)
    res = run_structure_seeds(
        arm,
        model,
        constraints,
        reference,
        structure=structure,
        train=train,
        fbd_model=fbd_model,
        num_samples=num_samples,
        num_steps=num_steps,
        batch_size=batch_size,
        seeds=tuple(seeds),
        w_ref=w_ref,
        device=device,
        return_sequences=True,
    )
    s = res["summary"]
    print(
        f"      hit={100 * s['hit_rate_mean']:5.1f}%  "
        f"span4={s['spanning_kmer_jsd_mean']['4']:.4f}  "
        f"fbd={s.get('fbd_mean', float('nan')):.3f}",
        flush=True,
    )
    return res


def _run_init(args: argparse.Namespace) -> None:
    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required for --mode init")
    constraints = GRAMMARS[args.grammar]()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, fbd_model, splits, manifest, device = load_experiment_assets(
        args.checkpoint, args.raw_dir, args.fbd_checkpoint, args.device
    )
    reference, train = splits["val"], splits["train"]
    print(
        f"[init] grammar={constraints.name} device={device} val={len(reference)} "
        f"round_budgets={args.round_budgets} (total={sum(args.round_budgets)})",
        flush=True,
    )

    per_elem = per_element_blocks(constraints)
    per_elem_global = BlockStructure(
        blocks=per_elem.blocks,
        name="per_element_global",
        abort="global",
        rationale="Stage 3 winning reference: per-element blocks with global abort.",
    ).validate(constraints)

    raw_results: dict[str, dict[str, Any]] = {}
    for name, arm, struct in (
        ("unguided", "unguided", None),
        ("overwrite", "overwrite", None),
        ("independent", "blocks", independent_blocks(constraints)),
        ("one_block", "blocks", one_block(constraints)),
        ("per_element", "blocks", per_elem),
        ("per_element_global", "blocks", per_elem_global),
    ):
        raw_results[name] = _run_val_arm(
            name,
            model=model,
            constraints=constraints,
            reference=reference,
            train=train,
            fbd_model=fbd_model,
            device=device,
            num_samples=args.num_samples,
            num_steps=args.steps,
            batch_size=args.batch_size,
            seeds=args.seeds,
            w_ref=args.w_ref,
            arm=arm,
            structure=struct,
        )

    guards = FidelityGuards(
        unguided_outside_4mer_jsd=raw_results["unguided"]["summary"]["outside_kmer_jsd_mean"]["4"],
        overwrite_fbd=raw_results["overwrite"]["summary"].get("fbd_mean"),
        max_outside_jsd_delta=args.max_outside_jsd_delta,
    )

    baselines: dict[str, dict[str, Any]] = {}
    for name, res in raw_results.items():
        baselines[name] = extract_mechanistic_diagnostics(
            res,
            constraints,
            guards,
            reference=reference,
            sequences_by_seed=res.get("sequences_by_seed"),
        )

    excerpt = None if args.no_excerpt else _load_excerpt()
    state = {
        "config": {
            "checkpoint": str(args.checkpoint),
            "grammar_key": args.grammar,
            "grammar": constraints.to_dict(),
            "split": "val",
            "steps": args.steps,
            "num_samples": args.num_samples,
            "batch_size": args.batch_size,
            "seeds": list(args.seeds),
            "w_ref": float(args.w_ref),
            "round_budgets": list(args.round_budgets),
            "total_budget": int(sum(args.round_budgets)),
            "max_outside_jsd_delta": float(args.max_outside_jsd_delta),
            "use_excerpt": not args.no_excerpt,
        },
        "manifest": manifest,
        "guards": guards.to_dict(),
        "baselines": baselines,
        "baseline_summaries": {k: v["summary"] for k, v in raw_results.items()},
        "rounds": [],
    }
    (out_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    rows = [(k, v["summary"]) for k, v in raw_results.items()]
    (out_dir / "baselines.md").write_text(format_summary_markdown(rows), encoding="utf-8")

    prompt_r1 = build_closed_loop_prompt(
        constraints,
        guards,
        baselines,
        round_idx=1,
        num_candidates=int(args.round_budgets[0]),
        total_rounds=len(args.round_budgets),
        round_history=[],
        default_w_ref=args.w_ref,
        excerpt=excerpt,
    )
    (out_dir / "round1_prompt.txt").write_text(prompt_r1, encoding="utf-8")
    print(f"\nInitialized state -> {out_dir / 'state.json'}", flush=True)
    print(f"Wrote Round 1 prompt -> {out_dir / 'round1_prompt.txt'}", flush=True)


def _run_step(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    state_path = out_dir / "state.json"
    if not state_path.exists():
        raise SystemExit(f"missing {state_path}; run --mode init first")
    if args.round is None or args.candidates is None:
        raise SystemExit("--round and --candidates are required for --mode step")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    cfg = state["config"]
    round_budgets: list[int] = [int(b) for b in cfg["round_budgets"]]
    total_rounds = len(round_budgets)
    r_idx = int(args.round)
    if not (1 <= r_idx <= total_rounds):
        raise SystemExit(f"--round must be in 1..{total_rounds}, got {r_idx}")

    constraints = ConstraintSet.from_dict(cfg["grammar"])
    guards = FidelityGuards.from_dict(state["guards"])
    budget_r = round_budgets[r_idx - 1]

    programs, meta = load_closed_loop_candidates(
        args.candidates, constraints, budget=budget_r
    )
    print(
        f"[round {r_idx}/{total_rounds}] loaded {meta['num_valid']}/{meta['num_submitted']} "
        f"valid candidates ({meta['num_rejected']} rejected)",
        flush=True,
    )
    for rej in meta["rejected"]:
        print(f"    REJECTED {rej['name']}: {rej['reason']}", flush=True)

    ckpt = args.checkpoint or Path(cfg["checkpoint"])
    model, fbd_model, splits, _, device = load_experiment_assets(
        ckpt, args.raw_dir, args.fbd_checkpoint, args.device
    )
    reference, train = splits["val"], splits["train"]

    round_results: dict[str, dict[str, Any]] = {}
    round_summaries: dict[str, dict[str, Any]] = {}
    for prog in programs:
        key = f"r{r_idx}_{prog.name}"
        res = _run_val_arm(
            key,
            model=model,
            constraints=constraints,
            reference=reference,
            train=train,
            fbd_model=fbd_model,
            device=device,
            num_samples=int(cfg["num_samples"]),
            num_steps=int(cfg["steps"]),
            batch_size=int(cfg["batch_size"]),
            seeds=[int(s) for s in cfg["seeds"]],
            w_ref=float(cfg["w_ref"]),
            arm="blocks",
            structure=prog,
        )
        diag = extract_mechanistic_diagnostics(
            res,
            constraints,
            guards,
            reference=reference,
            sequences_by_seed=res.get("sequences_by_seed"),
        )
        round_results[key] = diag
        round_summaries[key] = res["summary"]
        status = "PASS" if diag["eligible"] else "FAIL_GUARD"
        print(
            f"      -> {status}  fbd_margin={diag['fbd_margin_vs_overwrite']}  "
            f"elements={diag['element_hits']}",
            flush=True,
        )

    # Replace existing entry if re-running the same round; otherwise append.
    existing_rounds = [r for r in state["rounds"] if int(r["round"]) < r_idx]
    existing_rounds.append(
        {
            "round": r_idx,
            "budget": budget_r,
            "meta": meta,
            "rejected": meta["rejected"],
            "results": round_results,
            "summaries": round_summaries,
        }
    )
    state["rounds"] = existing_rounds

    # Compute cumulative LLM-only and overall selections.
    llm_records: dict[str, dict[str, Any]] = {}
    all_records: dict[str, dict[str, Any]] = dict(state["baselines"])
    all_summaries: list[tuple[str, dict[str, Any]]] = [
        (k, v) for k, v in state["baseline_summaries"].items()
    ]
    for entry in state["rounds"]:
        llm_records.update(entry["results"])
        all_records.update(entry["results"])
        for k, s in entry["summaries"].items():
            all_summaries.append((k, s))

    if llm_records:
        llm_winner, llm_met = select_best_program(llm_records)
        state["selected_llm"] = {
            **llm_records[llm_winner]["program"],
            "name": llm_winner,
            "met_guards": llm_met,
        }
        (out_dir / "selected_program.json").write_text(
            json.dumps(state["selected_llm"], indent=2), encoding="utf-8"
        )

    overall_winner, overall_met = select_best_program(
        all_records, exclude={"unguided", "overwrite"}
    )
    state["selected_overall"] = {
        **all_records[overall_winner]["program"],
        "name": overall_winner,
        "met_guards": overall_met,
    }
    state["pareto_eligible"] = compute_pareto_frontier(all_records, only_eligible=True)
    state["pareto_all"] = compute_pareto_frontier(all_records, only_eligible=False)

    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    (out_dir / "closed_loop_summary.md").write_text(
        format_summary_markdown(all_summaries), encoding="utf-8"
    )

    if r_idx < total_rounds:
        excerpt = _load_excerpt() if cfg.get("use_excerpt", True) else None
        next_prompt = build_closed_loop_prompt(
            constraints,
            guards,
            state["baselines"],
            round_idx=r_idx + 1,
            num_candidates=round_budgets[r_idx],
            total_rounds=total_rounds,
            round_history=state["rounds"],
            default_w_ref=float(cfg["w_ref"]),
            excerpt=excerpt,
        )
        next_path = out_dir / f"round{r_idx + 1}_prompt.txt"
        next_path.write_text(next_prompt, encoding="utf-8")
        print(f"\nWrote Round {r_idx + 1} prompt -> {next_path}", flush=True)

    if "selected_llm" in state:
        w = state["selected_llm"]["name"]
        rec = llm_records[w]
        print(
            f"Best closed-loop LLM program so far: {w} "
            f"(eligible={rec['eligible']}, hit={100*rec['hit_rate_mean']:.1f}%, "
            f"fbd={rec['fbd_mean']}, span4={rec['spanning_4mer_jsd']})",
            flush=True,
        )


def _run_search_control(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    state_path = out_dir / "state.json"
    if not state_path.exists():
        raise SystemExit(f"missing {state_path}; run --mode init first")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    cfg = state["config"]
    round_budgets: list[int] = [int(b) for b in cfg["round_budgets"]]
    constraints = ConstraintSet.from_dict(cfg["grammar"])
    guards = FidelityGuards.from_dict(state["guards"])

    ckpt = args.checkpoint or Path(cfg["checkpoint"])
    model, fbd_model, splits, _, device = load_experiment_assets(
        ckpt, args.raw_dir, args.fbd_checkpoint, args.device
    )
    reference, train = splits["val"], splits["train"]

    evaluated: dict[str, dict[str, Any]] = dict(state["baselines"])
    search_only: dict[str, dict[str, Any]] = {}
    rounds_log: list[dict[str, Any]] = []
    rows: list[tuple[str, dict[str, Any]]] = [
        (k, v) for k, v in state["baseline_summaries"].items()
    ]

    for idx, budget_r in enumerate(round_budgets, start=1):
        print(f"\n[search control round {idx}/{len(round_budgets)}] budget={budget_r}", flush=True)
        proposals = propose_search_round(
            constraints,
            evaluated,
            round_idx=idx,
            num_candidates=budget_r,
            default_w_ref=float(cfg["w_ref"]),
            seed=args.search_seed,
        )
        r_results: dict[str, dict[str, Any]] = {}
        r_summaries: dict[str, dict[str, Any]] = {}
        for prog in proposals:
            res = _run_val_arm(
                prog.name,
                model=model,
                constraints=constraints,
                reference=reference,
                train=train,
                fbd_model=fbd_model,
                device=device,
                num_samples=int(cfg["num_samples"]),
                num_steps=int(cfg["steps"]),
                batch_size=int(cfg["batch_size"]),
                seeds=[int(s) for s in cfg["seeds"]],
                w_ref=float(cfg["w_ref"]),
                arm="blocks",
                structure=prog,
            )
            diag = extract_mechanistic_diagnostics(
                res,
                constraints,
                guards,
                reference=reference,
                sequences_by_seed=res.get("sequences_by_seed"),
            )
            r_results[prog.name] = diag
            r_summaries[prog.name] = res["summary"]
            evaluated[prog.name] = diag
            search_only[prog.name] = diag
            rows.append((prog.name, res["summary"]))
            print(
                f"      -> {'PASS' if diag['eligible'] else 'FAIL_GUARD'}  "
                f"fbd_margin={diag['fbd_margin_vs_overwrite']}",
                flush=True,
            )
        rounds_log.append({"round": idx, "budget": budget_r, "results": r_results})

    winner, met = select_best_program(search_only)
    selected = {**search_only[winner]["program"], "name": winner, "met_guards": met}
    payload = {
        "config": {**cfg, "search_seed": int(args.search_seed)},
        "guards": guards.to_dict(),
        "rounds": rounds_log,
        "selected": selected,
    }
    (out_dir / "search_control_history.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (out_dir / "selected_search_program.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )
    (out_dir / "search_control_summary.md").write_text(
        format_summary_markdown(rows), encoding="utf-8"
    )
    rec = search_only[winner]
    print(
        f"\nSelected search-control program: {winner} "
        f"(eligible={rec['eligible']}, hit={100*rec['hit_rate_mean']:.1f}%, "
        f"fbd={rec['fbd_mean']}, span4={rec['spanning_4mer_jsd']})",
        flush=True,
    )


def _run_final(args: argparse.Namespace) -> None:
    checkpoints = args.checkpoints or ([args.checkpoint] if args.checkpoint else None)
    if not checkpoints:
        raise SystemExit("--checkpoints is required for --mode evaluate_final")
    if args.program is None:
        raise SystemExit("--program (frozen selected_program.json) is required")

    constraints = GRAMMARS[args.grammar]()
    closed_prog = BlockStructure.from_dict(
        json.loads(Path(args.program).read_text(encoding="utf-8"))
    ).validate(constraints)

    extra_arms: list[tuple[str, BlockStructure]] = []
    if args.open_loop_program is not None:
        ol_prog = BlockStructure.from_dict(
            json.loads(Path(args.open_loop_program).read_text(encoding="utf-8"))
        ).validate(constraints)
        extra_arms.append((f"open_loop[{ol_prog.name}]", ol_prog))
    if args.search_program is not None:
        sc_prog = BlockStructure.from_dict(
            json.loads(Path(args.search_program).read_text(encoding="utf-8"))
        ).validate(constraints)
        extra_arms.append((f"search_ctrl[{sc_prog.name}]", sc_prog))
    extra_arms.append((f"closed_loop[{closed_prog.name}]", closed_prog))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    step_budgets = [args.steps] + ([args.second_steps] if args.second_steps else [])
    all_results: dict[str, Any] = {}
    rows: list[tuple[str, dict[str, Any]]] = []

    for ckpt_idx, ckpt in enumerate(checkpoints):
        model, fbd_model, splits, _, device = load_experiment_assets(
            ckpt, args.raw_dir, args.fbd_checkpoint, args.device
        )
        reference, train = splits["test"], splits["train"]
        key = f"ckpt_{ckpt_idx}"
        all_results[key] = {"checkpoint": str(ckpt), "budgets": {}}
        print(f"[{key}] {ckpt} device={device}", flush=True)

        for steps in step_budgets:
            per_budget: dict[str, Any] = {}
            arms: list[tuple[str, str, BlockStructure | None]] = [
                ("unguided", "unguided", None),
                ("overwrite", "overwrite", None),
                ("independent", "blocks", independent_blocks(constraints)),
                ("one_block", "blocks", one_block(constraints)),
                ("per_element", "blocks", per_element_blocks(constraints)),
            ] + [(label, "blocks", struct) for label, struct in extra_arms]

            for name, arm, struct in arms:
                res = run_structure_seeds(
                    arm,
                    model,
                    constraints,
                    reference,
                    structure=struct,
                    train=train,
                    fbd_model=fbd_model,
                    num_samples=args.num_samples,
                    num_steps=steps,
                    batch_size=args.batch_size,
                    seeds=tuple(args.seeds),
                    w_ref=args.w_ref,
                    device=device,
                )
                s = res["summary"]
                print(
                    f"  [K={steps} {name}] hit={100 * s['hit_rate_mean']:5.1f}%  "
                    f"span4={s['spanning_kmer_jsd_mean']['4']:.4f}  "
                    f"fbd={s.get('fbd_mean', float('nan')):.3f}",
                    flush=True,
                )
                per_budget[name] = {
                    "summary": s,
                    "structure": res.get("structure"),
                }
                rows.append((f"{key} | K={steps} | {name}", s))

            all_results[key]["budgets"][str(steps)] = per_budget

    payload = {
        "config": {
            "mode": "evaluate_final",
            "checkpoints": [str(c) for c in checkpoints],
            "grammar": constraints.to_dict(),
            "split": "test",
            "steps": args.steps,
            "second_steps": args.second_steps,
            "num_samples": args.num_samples,
            "seeds": list(args.seeds),
            "w_ref": float(args.w_ref),
            "closed_loop_program": closed_prog.to_dict(),
        },
        "results": all_results,
    }
    (out_dir / "final_closed_loop_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (out_dir / "final_closed_loop_summary.md").write_text(
        format_summary_markdown(rows), encoding="utf-8"
    )
    print(f"\nWrote {out_dir / 'final_closed_loop_results.json'}", flush=True)


def main() -> None:
    args = parse_args()
    if args.mode == "init":
        _run_init(args)
    elif args.mode == "step":
        _run_step(args)
    elif args.mode == "run_search_control":
        _run_search_control(args)
    else:
        _run_final(args)


if __name__ == "__main__":
    main()
