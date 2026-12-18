"""Stage 2 Step 1: Gamma pilot sweep, baselines, and 2x2 timing-by-value ablation.

Runs strictly on the validation split (chr2) by default so chr1 remains untouched
until hyperparameters and policies are frozen (Section 5.4).

Examples:
    # 1) Pilot gamma sweep on validation (chr2)
    python scripts/run_baselines_and_ablation.py --mode gamma_sweep \
        --checkpoint checkpoints/base_dfm_20261127_020259.ckpt \
        --out-dir runs/pilot_gamma

    # 2) Baselines + 2x2 timing-by-value ablation at chosen gamma
    python scripts/run_baselines_and_ablation.py --mode baselines_and_ablation \
        --checkpoint checkpoints/base_dfm_20261127_020259.ckpt \
        --gamma 5000 --num-samples 512 --seeds 0 1 2 \
        --out-dir runs/val_ablation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dfm.experiment import (
    format_summary_markdown,
    load_experiment_assets,
    run_method_seeds,
)
from dfm.motif import default_tal1_motif
from dfm.policies import ExpressionPolicy, build_llm_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("gamma_sweep", "baselines_and_ablation"),
        required=True,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "base_dfm_20261127_020259.ckpt",
    )
    parser.add_argument(
        "--fbd-checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "fbd_classifier.pt",
    )
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--gammas",
        type=float,
        nargs="+",
        default=[10.0, 50.0, 200.0, 1000.0, 5000.0, 20000.0],
    )
    parser.add_argument("--gamma", type=float, default=5000.0)
    parser.add_argument(
        "--include-common-coupling",
        action="store_true",
        help="Extend the baseline 2x2 ablation with common coupling under both timing modes.",
    )
    parser.add_argument(
        "--ablation-expr",
        type=str,
        default="1.0 if (m1 > 0 and m2 > 0) else 0.25",
        help="Fixed coupling policy used for all shared-timing ablation cells.",
    )
    parser.add_argument("--motif-start", type=int, default=92)
    parser.add_argument("--motif-spacer", type=int, default=9)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model, fbd_model, splits, manifest, device = load_experiment_assets(
        checkpoint_path=args.checkpoint,
        raw_dir=args.raw_dir,
        fbd_checkpoint_path=args.fbd_checkpoint,
        device=args.device,
    )
    spec = default_tal1_motif(start=args.motif_start, spacer=args.motif_spacer)
    reference = splits[args.split]
    train_seqs = splits["train"]

    print(
        f"Loaded {args.checkpoint} on {device} | split={args.split} (N_ref={len(reference)}) "
        f"| motif={spec.name} | K={args.steps} | samples={args.num_samples} | seeds={args.seeds}"
    )

    if args.mode == "gamma_sweep":
        sweep_results: dict[str, dict] = {}
        rows: list[tuple[str, dict]] = []

        # Include unguided reference at gamma=0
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
        sweep_results["unguided"] = unguided
        rows.append(("Unguided (gamma=0)", unguided["summary"]))

        for g in args.gammas:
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
                gamma=g,
                timing="independent",
                value="independent",
                device=device,
            )
            key = f"ind_gamma_{g:g}"
            sweep_results[key] = res
            rows.append((f"Ind. guidance (gamma={g:g})", res["summary"]))
            print(
                f"  gamma={g:g}: hit={100*res['summary']['hit_rate_mean']:.1f}% "
                f"span_js4={res['summary']['spanning_kmer_jsd_mean']['4']:.4f} "
                f"fbd={res['summary'].get('fbd_mean', float('nan')):.3f}"
            )

        table_md = format_summary_markdown(rows)
        print("\n" + table_md)
        (args.out_dir / "gamma_sweep.md").write_text(table_md + "\n", encoding="utf-8")
        (args.out_dir / "gamma_sweep.json").write_text(
            json.dumps(
                {
                    "config": {
                        "checkpoint": str(args.checkpoint),
                        "split": args.split,
                        "motif": spec.name,
                        "steps": args.steps,
                        "num_samples": args.num_samples,
                        "seeds": args.seeds,
                        "gammas": args.gammas,
                    },
                    "manifest": manifest,
                    "results": sweep_results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return

    # Mode: baselines_and_ablation
    ablation_policy = ExpressionPolicy(
        args.ablation_expr, name="ablation_shared_policy", family="hand_written"
    )
    results: dict[str, dict] = {}
    rows = []

    # 1. Unguided DFM (retain generated sequences to reuse for paired overwrite)
    unguided_full = run_method_seeds(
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
        return_sequences=True,
    )
    precomputed = {
        int(r["seed"]): (
            unguided_full["sequences_by_seed"][int(r["seed"])],
            r["ms_per_seq"] * args.num_samples / 1000.0,
        )
        for r in unguided_full["per_run"]
    }
    unguided_clean = {k: v for k, v in unguided_full.items() if k != "sequences_by_seed"}
    results["unguided"] = unguided_clean
    rows.append(("Unguided DFM", unguided_clean["summary"]))

    # 2. Post-generation overwrite (reuses exact unguided outputs)
    overwrite = run_method_seeds(
        "overwrite",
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
        precomputed_unguided=precomputed,
    )
    results["overwrite"] = overwrite
    rows.append(("Post-generation overwrite", overwrite["summary"]))

    # 3. Hard motif clamp
    clamp = run_method_seeds(
        "clamp",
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
    results["clamp"] = clamp
    rows.append(("Hard motif clamp", clamp["summary"]))

    # 4. Full 2x2 timing x value ablation at shared gamma
    ablation_configs = [
        ("ind_qi", "Independent reveals, Q_i (Ind. guidance)", "independent", "independent", None),
        ("ind_qb", "Independent reveals, joint Q_B", "independent", "joint", None),
        ("shared_qi", "Shared reveal, independent Q_i", "shared", "independent", ablation_policy),
        ("shared_qb", "Shared reveal, joint Q_B", "shared", "joint", ablation_policy),
    ]
    if args.include_common_coupling:
        ablation_configs.extend([
            ("ind_common", "Independent reveals, common coupling", "independent", "common", None),
            ("shared_common", "Shared reveal, common coupling", "shared", "common", ablation_policy),
        ])
    for key, label, timing, value, pol in ablation_configs:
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
            timing=timing,
            value=value,
            policy=pol,
            device=device,
        )
        results[key] = res
        rows.append((label, res["summary"]))
        print(
            f"  {label}: hit={100*res['summary']['hit_rate_mean']:.1f}% "
            f"span_js4={res['summary']['spanning_kmer_jsd_mean']['4']:.4f} "
            f"fbd={res['summary'].get('fbd_mean', float('nan')):.3f}"
        )

    table_md = format_summary_markdown(rows)
    print("\n" + table_md)
    (args.out_dir / "baselines_and_ablation.md").write_text(table_md + "\n", encoding="utf-8")

    # Build concise validation summary + ready-to-use offline LLM prompts (with/without excerpts)
    val_summary_for_llm = {
        k: {
            "hit_rate_mean": results[k]["summary"]["hit_rate_mean"],
            "half1_hit_rate_mean": results[k]["summary"]["half1_hit_rate_mean"],
            "half2_hit_rate_mean": results[k]["summary"]["half2_hit_rate_mean"],
            "outside_4mer_jsd": results[k]["summary"]["outside_kmer_jsd_mean"]["4"],
            "spanning_4mer_jsd": results[k]["summary"]["spanning_kmer_jsd_mean"]["4"],
            "fbd_mean": results[k]["summary"].get("fbd_mean"),
            "diversity_mean": results[k]["summary"]["diversity_mean"],
            "ever_mismatched_mean": results[k]["summary"].get("ever_mismatched_mean"),
            "ms_per_seq_mean": results[k]["summary"]["ms_per_seq_mean"],
        }
        for k in ("unguided", "overwrite", "clamp", "ind_qi")
    }
    (args.out_dir / "llm_prompt_with_excerpts.txt").write_text(
        build_llm_prompt(spec, val_summary_for_llm, include_excerpts=True) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "llm_prompt_no_excerpts.txt").write_text(
        build_llm_prompt(spec, val_summary_for_llm, include_excerpts=False) + "\n",
        encoding="utf-8",
    )

    (args.out_dir / "baselines_and_ablation.json").write_text(
        json.dumps(
            {
                "config": {
                    "checkpoint": str(args.checkpoint),
                    "split": args.split,
                    "motif": spec.name,
                    "steps": args.steps,
                    "num_samples": args.num_samples,
                    "seeds": args.seeds,
                    "gamma": args.gamma,
                    "include_common_coupling": args.include_common_coupling,
                    "ablation_policy": ablation_policy.to_dict(),
                },
                "manifest": manifest,
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
