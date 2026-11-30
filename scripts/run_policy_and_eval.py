"""Stage 2 Step 2: Equal-budget policy selection (val) and frozen final evaluation (test).

Two strictly separated modes (Section 5.4 & Pranam's feedback):
1. ``--mode select_policies``: runs strictly on ``val`` (chr2) to evaluate
   constant, hand-written, simple searched, and optional offline LLM policy
   batches under equal validation budgets (default 8 candidates each), freezing
   winners into ``selected_policies.json``.
2. ``--mode evaluate_final``: loads frozen ``selected_policies.json`` and runs
   on ``test`` (chr1) for the primary motif, optional second step budget K,
   optional held-out placements/spacings, and optional multi-seed denoiser
   checkpoints.

Examples:
    # 1) Equal-budget policy selection on chr2 (val)
    python scripts/run_policy_and_eval.py --mode select_policies \
        --checkpoint runs/base_seed0/best.ckpt --gamma 5000 \
        --llm-with-excerpts llm_rules_excerpts.json \
        --llm-no-excerpts llm_rules_no_excerpts.json \
        --out-dir runs/val_policy_selection

    # 2) Frozen final evaluation on chr1 (test) across 3 checkpoints + held-out motifs
    python scripts/run_policy_and_eval.py --mode evaluate_final \
        --checkpoints runs/base_seed0/best.ckpt runs/base_seed1/best.ckpt runs/base_seed2/best.ckpt \
        --selected-policies runs/val_policy_selection/selected_policies.json \
        --gamma 5000 --steps 128 --second-steps 32 --held-out-motifs \
        --out-dir runs/final_test_eval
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

from dfm.experiment import (
    format_summary_markdown,
    load_experiment_assets,
    run_method_seeds,
)
from dfm.motif import MotifSpec, default_tal1_motif, held_out_motif_specs
from dfm.policies import (
    DEFAULT_MAX_AST_NODES,
    DEFAULT_POLICY_BUDGET,
    AdaptiveExpressionPolicy,
    ExpressionPolicy,
    constant_candidates,
    hand_written_candidates,
    load_llm_candidates,
    select_best_policy,
    simple_searched_candidates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("select_policies", "evaluate_final"),
        required=True,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "base_dfm_20261127_020259.ckpt",
        help="Primary checkpoint for select_policies (or fallback if --checkpoints omitted).",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        default=None,
        help="One or more separately trained denoiser checkpoints for evaluate_final.",
    )
    parser.add_argument(
        "--fbd-checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "fbd_classifier.pt",
    )
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gamma", type=float, default=5000.0)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--second-steps", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--budget", type=int, default=DEFAULT_POLICY_BUDGET)
    parser.add_argument("--max-ast-nodes", type=int, default=DEFAULT_MAX_AST_NODES)
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--max-outside-jsd-delta", type=float, default=0.005)
    parser.add_argument("--max-diversity-drop", type=float, default=0.02)
    parser.add_argument(
        "--objective",
        choices=("hit_rate", "context_aware"),
        default="hit_rate",
    )
    parser.add_argument("--llm-with-excerpts", type=Path, default=None)
    parser.add_argument("--llm-no-excerpts", type=Path, default=None)
    parser.add_argument("--selected-policies", type=Path, default=None)
    parser.add_argument("--held-out-motifs", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _run_policy_selection(args: argparse.Namespace) -> None:
    model, fbd_model, splits, manifest, device = load_experiment_assets(
        checkpoint_path=args.checkpoint,
        raw_dir=args.raw_dir,
        fbd_checkpoint_path=args.fbd_checkpoint,
        device=args.device,
    )
    spec = default_tal1_motif()
    reference = splits["val"]
    train_seqs = splits["train"]

    print(
        f"Policy selection strictly on val (chr2, N={len(reference)}) | "
        f"gamma={args.gamma:g} | K={args.steps} | budget={args.budget}/family"
    )

    unguided = run_method_seeds(
        "unguided",
        model,
        spec,
        reference,
        train=train_seqs,
        fbd_model=fbd_model,
        num_samples=args.num_samples,
        num_steps=args.steps,
        batch_size=args.batch_size,
        seeds=args.seeds,
        device=device,
    )

    families: dict[str, list[ExpressionPolicy]] = {
        "constant": [c.compile(args.max_ast_nodes) for c in constant_candidates(args.budget)],
        "hand_written": [c.compile(args.max_ast_nodes) for c in hand_written_candidates(args.budget)],
        "searched": [
            c.compile(args.max_ast_nodes)
            for c in simple_searched_candidates(args.budget, seed=args.search_seed)
        ],
    }
    llm_meta: dict[str, Any] = {}
    if args.llm_with_excerpts is not None:
        valid, rejected, meta = load_llm_candidates(
            args.llm_with_excerpts,
            budget=args.budget,
            max_ast_nodes=args.max_ast_nodes,
            family="llm_with_excerpts",
        )
        families["llm_with_excerpts"] = valid
        llm_meta["llm_with_excerpts"] = {"meta": meta, "rejected": rejected}
    if args.llm_no_excerpts is not None:
        valid, rejected, meta = load_llm_candidates(
            args.llm_no_excerpts,
            budget=args.budget,
            max_ast_nodes=args.max_ast_nodes,
            family="llm_no_excerpts",
        )
        families["llm_no_excerpts"] = valid
        llm_meta["llm_no_excerpts"] = {"meta": meta, "rejected": rejected}

    all_family_records: dict[str, list[dict]] = {}
    selected: dict[str, dict] = {}
    summary_rows: list[tuple[str, dict]] = [("Unguided DFM (val)", unguided["summary"])]

    for fam_name, policies in families.items():
        print(f"\nEvaluating family={fam_name} ({len(policies)} valid candidates)...")
        fam_records: list[dict] = []
        for pol in policies:
            res = run_method_seeds(
                "motif_dfm",
                model,
                spec,
                reference,
                train=train_seqs,
                fbd_model=fbd_model,
                num_samples=args.num_samples,
                num_steps=args.steps,
                batch_size=args.batch_size,
                seeds=args.seeds,
                gamma=args.gamma,
                timing="shared",
                value="joint",
                policy=pol,
                device=device,
            )
            rec = {
                "name": pol.name,
                "family": fam_name,
                "expr": pol.expr,
                "ast_nodes": pol.ast_nodes,
                "summary": res["summary"],
            }
            fam_records.append(rec)
            print(
                f"  {pol.name:<22} hit={100*res['summary']['hit_rate_mean']:5.1f}% "
                f"out_js4={res['summary']['outside_kmer_jsd_mean']['4']:.4f} "
                f"span_js4={res['summary']['spanning_kmer_jsd_mean']['4']:.4f} "
                f"fbd={res['summary'].get('fbd_mean', float('nan')):.3f}"
            )

        all_family_records[fam_name] = fam_records
        sel = select_best_policy(
            fam_records,
            unguided["summary"],
            max_outside_jsd_delta=args.max_outside_jsd_delta,
            max_diversity_drop=args.max_diversity_drop,
            objective=args.objective,
        )
        selected[fam_name] = sel
        if sel["winner"] is not None:
            w = sel["winner"]
            summary_rows.append(
                (f"Winner [{fam_name}]: {w['name']}", w["summary"])
            )

    table_md = format_summary_markdown(summary_rows)
    print("\n=== Validation Policy Winners ===\n" + table_md)
    (args.out_dir / "policy_selection.md").write_text(table_md + "\n", encoding="utf-8")

    frozen_winners = {
        fam: {
            "name": sel["winner"]["name"],
            "expr": sel["winner"]["expr"],
            "feasible": sel["winner"]["feasible"],
        }
        for fam, sel in selected.items()
        if sel["winner"] is not None
    }
    (args.out_dir / "selected_policies.json").write_text(
        json.dumps(
            {
                "gamma": args.gamma,
                "steps": args.steps,
                "budget_per_family": args.budget,
                "max_ast_nodes": args.max_ast_nodes,
                "winners": frozen_winners,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "policy_selection_full.json").write_text(
        json.dumps(
            {
                "config": {
                    "checkpoint": str(args.checkpoint),
                    "split": "val",
                    "gamma": args.gamma,
                    "steps": args.steps,
                    "num_samples": args.num_samples,
                    "seeds": args.seeds,
                    "budget": args.budget,
                },
                "manifest": manifest,
                "unguided": unguided["summary"],
                "llm_metadata": llm_meta,
                "candidates": all_family_records,
                "selections": selected,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _eval_suite_for_spec(
    model,
    fbd_model,
    spec: MotifSpec,
    reference: np.ndarray,
    train_seqs: np.ndarray,
    *,
    num_samples: int,
    num_steps: int,
    batch_size: int,
    seeds: list[int],
    gamma: float,
    policies: dict[str, ExpressionPolicy | AdaptiveExpressionPolicy],
    device: str,
) -> dict[str, dict]:
    out: dict[str, dict] = {}

    unguided_full = run_method_seeds(
        "unguided",
        model,
        spec,
        reference,
        train=train_seqs,
        fbd_model=fbd_model,
        num_samples=num_samples,
        num_steps=num_steps,
        batch_size=batch_size,
        seeds=seeds,
        device=device,
        return_sequences=True,
    )
    precomputed = {
        int(r["seed"]): (
            unguided_full["sequences_by_seed"][int(r["seed"])],
            r["ms_per_seq"] * num_samples / 1000.0,
        )
        for r in unguided_full["per_run"]
    }
    out["unguided"] = {k: v for k, v in unguided_full.items() if k != "sequences_by_seed"}

    out["overwrite"] = run_method_seeds(
        "overwrite",
        model,
        spec,
        reference,
        train=train_seqs,
        fbd_model=fbd_model,
        num_samples=num_samples,
        num_steps=num_steps,
        batch_size=batch_size,
        seeds=seeds,
        device=device,
        precomputed_unguided=precomputed,
    )

    out["clamp"] = run_method_seeds(
        "clamp",
        model,
        spec,
        reference,
        train=train_seqs,
        fbd_model=fbd_model,
        num_samples=num_samples,
        num_steps=num_steps,
        batch_size=batch_size,
        seeds=seeds,
        device=device,
    )

    out["independent_guidance"] = run_method_seeds(
        "motif_dfm",
        model,
        spec,
        reference,
        train=train_seqs,
        fbd_model=fbd_model,
        num_samples=num_samples,
        num_steps=num_steps,
        batch_size=batch_size,
        seeds=seeds,
        gamma=gamma,
        timing="independent",
        value="independent",
        device=device,
    )

    for fam, pol in policies.items():
        out[f"joint_{fam}"] = run_method_seeds(
            "motif_dfm",
            model,
            spec,
            reference,
            train=train_seqs,
            fbd_model=fbd_model,
            num_samples=num_samples,
            num_steps=num_steps,
            batch_size=batch_size,
            seeds=seeds,
            gamma=gamma,
            timing="shared",
            value="joint",
            policy=None if isinstance(pol, AdaptiveExpressionPolicy) else pol,
            control_policy=pol if isinstance(pol, AdaptiveExpressionPolicy) else None,
            gamma_max=pol.gamma_max if isinstance(pol, AdaptiveExpressionPolicy) else 250000.0,
            device=device,
        )
    return out


def _run_final_evaluation(args: argparse.Namespace) -> None:
    ckpts = args.checkpoints or [args.checkpoint]
    policies: dict[str, ExpressionPolicy | AdaptiveExpressionPolicy] = {}
    if args.selected_policies is not None:
        blob = json.loads(args.selected_policies.read_text(encoding="utf-8"))
        controls = blob.get("policy_controls", "rho")
        if controls not in ("rho", "rho_gamma"):
            raise ValueError("unknown frozen policy_controls")
        if controls == "rho_gamma" and args.gamma != blob["gamma"]:
            raise ValueError(f"adaptive policies require their frozen nominal --gamma {blob['gamma']}")
        for fam, item in blob.get("winners", {}).items():
            if controls == "rho_gamma":
                policies[fam] = AdaptiveExpressionPolicy(item["expr"], item["gamma_expr"],
                    name=item["name"], family=fam, max_ast_nodes=args.max_ast_nodes,
                    gamma_max=blob["gamma_max"])
            else:
                if item.get("gamma_expr") is not None:
                    raise ValueError("gamma_expr cannot be ignored by a rho-only frozen policy file")
                policies[fam] = ExpressionPolicy(
                    item["expr"], name=item["name"], family=fam, max_ast_nodes=args.max_ast_nodes)
    else:
        # Fallback defaults if user runs evaluate_final before policy search
        policies["constant"] = ExpressionPolicy("1.0", name="const_1.00", family="constant")
        policies["hand_written"] = ExpressionPolicy(
            "1.0 if (m1 > 0 and m2 > 0) else 0.25",
            name="hw_both_halves",
            family="hand_written",
        )

    all_results: dict[str, Any] = {"checkpoints": {}}
    md_sections: list[str] = []

    for ckpt_idx, ckpt_path in enumerate(ckpts):
        model, fbd_model, splits, manifest, device = load_experiment_assets(
            checkpoint_path=ckpt_path,
            raw_dir=args.raw_dir,
            fbd_checkpoint_path=args.fbd_checkpoint,
            device=args.device,
        )
        reference = splits["test"]
        train_seqs = splits["train"]
        ckpt_key = f"ckpt_{ckpt_idx}_{ckpt_path.stem}"
        print(f"\n=== Final test (chr1) eval: {ckpt_path} on {device} ===")

        primary_spec = default_tal1_motif()
        primary_res = _eval_suite_for_spec(
            model,
            fbd_model,
            primary_spec,
            reference,
            train_seqs,
            num_samples=args.num_samples,
            num_steps=args.steps,
            batch_size=args.batch_size,
            seeds=args.seeds,
            gamma=args.gamma,
            policies=policies,
            device=device,
        )
        rows = [(k, v["summary"]) for k, v in primary_res.items()]
        md_sections.append(
            f"### {ckpt_key} | {primary_spec.name} | K={args.steps}\n\n"
            + format_summary_markdown(rows)
        )

        ckpt_record: dict[str, Any] = {
            "checkpoint_path": str(ckpt_path),
            "primary": primary_res,
        }

        # Second step-budget sensitivity (primary checkpoint or all)
        if args.second_steps is not None:
            print(f"  Running second budget K={args.second_steps}...")
            sec_res = _eval_suite_for_spec(
                model,
                fbd_model,
                primary_spec,
                reference,
                train_seqs,
                num_samples=args.num_samples,
                num_steps=args.second_steps,
                batch_size=args.batch_size,
                seeds=args.seeds,
                gamma=args.gamma,
                policies=policies,
                device=device,
            )
            ckpt_record[f"second_budget_K{args.second_steps}"] = sec_res
            sec_rows = [(k, v["summary"]) for k, v in sec_res.items()]
            md_sections.append(
                f"### {ckpt_key} | {primary_spec.name} | K={args.second_steps}\n\n"
                + format_summary_markdown(sec_rows)
            )

        # Held-out motif placements & spacer lengths (run on primary checkpoint)
        if args.held_out_motifs and ckpt_idx == 0:
            held_out_records: dict[str, Any] = {}
            for h_spec in held_out_motif_specs():
                print(f"  Running held-out motif {h_spec.name}...")
                h_res = _eval_suite_for_spec(
                    model,
                    fbd_model,
                    h_spec,
                    reference,
                    train_seqs,
                    num_samples=args.num_samples,
                    num_steps=args.steps,
                    batch_size=args.batch_size,
                    seeds=args.seeds,
                    gamma=args.gamma,
                    policies=policies,
                    device=device,
                )
                held_out_records[h_spec.name] = h_res
                h_rows = [(k, v["summary"]) for k, v in h_res.items()]
                md_sections.append(
                    f"### {ckpt_key} | Held-out {h_spec.name} | K={args.steps}\n\n"
                    + format_summary_markdown(h_rows)
                )
            ckpt_record["held_out_motifs"] = held_out_records

        all_results["checkpoints"][ckpt_key] = ckpt_record
        all_results["manifest"] = manifest

    # Aggregate across separately trained denoisers when >1 checkpoint provided
    if len(ckpts) > 1:
        ckpt_records = list(all_results["checkpoints"].values())
        method_names = list(ckpt_records[0]["primary"].keys())
        cross_ckpt: dict[str, dict] = {}
        for m in method_names:
            hit_vals = [c["primary"][m]["summary"]["hit_rate_mean"] for c in ckpt_records]
            span_vals = [c["primary"][m]["summary"]["spanning_kmer_jsd_mean"]["4"] for c in ckpt_records]
            fbd_vals = [
                c["primary"][m]["summary"]["fbd_mean"]
                for c in ckpt_records
                if "fbd_mean" in c["primary"][m]["summary"]
            ]
            cross_ckpt[m] = {
                "hit_rate_across_ckpts_mean": float(np.mean(hit_vals)),
                "hit_rate_across_ckpts_std": float(np.std(hit_vals, ddof=1)),
                "spanning_4mer_jsd_across_ckpts_mean": float(np.mean(span_vals)),
                "spanning_4mer_jsd_across_ckpts_std": float(np.std(span_vals, ddof=1)),
                "fbd_across_ckpts_mean": float(np.mean(fbd_vals)) if fbd_vals else None,
                "fbd_across_ckpts_std": float(np.std(fbd_vals, ddof=1)) if len(fbd_vals) > 1 else None,
            }
        all_results["across_checkpoints_summary"] = cross_ckpt

    full_md = "\n\n".join(md_sections)
    print("\n" + full_md)
    (args.out_dir / "final_summary.md").write_text(full_md + "\n", encoding="utf-8")
    (args.out_dir / "final_results.json").write_text(
        json.dumps(
            {
                "config": {
                    "checkpoints": [str(p) for p in ckpts],
                    "split": "test",
                    "gamma": args.gamma,
                    "steps": args.steps,
                    "second_steps": args.second_steps,
                    "num_samples": args.num_samples,
                    "seeds": args.seeds,
                    "held_out_motifs": args.held_out_motifs,
                    "policies": {k: v.to_dict() for k, v in policies.items()},
                },
                "results": all_results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "select_policies":
        _run_policy_selection(args)
    else:
        _run_final_evaluation(args)


if __name__ == "__main__":
    main()
