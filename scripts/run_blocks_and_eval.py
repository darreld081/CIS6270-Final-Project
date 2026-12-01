"""Stage 3: LLM-programmed jump structure -- validation selection and final evaluation.

Stage 2 let an LLM author a scalar coupling schedule ``rho`` and found no measurable
effect: every policy family landed within ~1.6 pp with overlapping seed noise, and the
selected constant rule was ``rho = 0``. The 2x2 ablation explains why -- the gain came
entirely from *coherent value adoption inside a block* (48.0% -> 52.7%), not from reveal
timing. Stage 3 therefore makes the **block structure itself** the programmed object.

Modes:

1. ``--mode select_blocks``: validation (``chr2``) only. Runs the structural baselines,
   the exhaustive element-granular oracle, any LLM-authored block programs, and the
   De Santi-style ``llm_reward`` control, then freezes the winner into
   ``selected_blocks.json``.
2. ``--mode evaluate_final``: loads the frozen structure and evaluates on ``chr1``
   across denoiser checkpoints, optionally at a second step budget.

Also emits ``block_prompt_*.txt`` for offline LLM programming, mirroring Stage 2.

Examples:
    python scripts/run_blocks_and_eval.py --mode select_blocks \
        --checkpoint runs/base_seed0/best.ckpt --w-ref 0.9 --steps 32 \
        --num-samples 512 --seeds 0 1 2 --out-dir runs/val_blocks

    python scripts/run_blocks_and_eval.py --mode evaluate_final \
        --checkpoints runs/base_seed0/best.ckpt runs/base_seed1/best.ckpt \
        --blocks runs/val_blocks/selected_blocks.json --num-samples 1024 \
        --out-dir runs/final_block_eval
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
    build_block_prompt,
    enumerate_element_partitions,
    independent_blocks,
    load_block_programs,
    one_block,
    per_element_blocks,
)
from dfm.constraints import ConstraintSet, composite_plus_gata_grammar, default_tal1_grammar
from dfm.experiment import format_summary_markdown, load_experiment_assets
from dfm.reward_programs import (
    DEFAULT_GOAL,
    build_reward_prompt,
    describe_objective_error,
    load_reward_programs,
)

GRAMMARS = {
    "composite": default_tal1_grammar,
    "composite_plus_distal": composite_plus_gata_grammar,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("select_blocks", "evaluate_final"), required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoints", type=Path, nargs="+", default=None)
    parser.add_argument(
        "--fbd-checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "fbd_classifier.pt"
    )
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--grammar", choices=tuple(GRAMMARS), default="composite_plus_distal")
    parser.add_argument("--w-ref", type=float, default=0.9)
    parser.add_argument("--gamma", type=float, default=None, help="Stage 2 raw gamma instead")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--second-steps", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--llm-blocks", type=Path, default=None)
    parser.add_argument("--llm-blocks-no-excerpts", type=Path, default=None)
    parser.add_argument(
        "--llm-reward",
        type=Path,
        default=None,
        help="LLM-authored objectives (De Santi-style control arm)",
    )
    parser.add_argument("--goal", type=str, default=DEFAULT_GOAL)
    parser.add_argument(
        "--reward-excerpt",
        action="store_true",
        help="also give the control arm the source excerpt (it names the motif verbatim)",
    )
    parser.add_argument("--blocks", type=Path, default=None, help="frozen selected_blocks.json")
    parser.add_argument("--skip-oracle", action="store_true")
    parser.add_argument("--max-outside-jsd-delta", type=float, default=0.005)
    parser.add_argument(
        "--corrector-arms",
        type=str,
        nargs="*",
        default=[],
        help=(
            "reversible-generation arms as mode:eta:steps, e.g. uniform:0.5:2 "
            "repair:0.05:2. Each runs on independent/one_block/per_element. These are "
            "compute-matched controls, not selection candidates: they spend "
            "steps*(1+corrector_steps) denoiser calls, so they are reported against "
            "the call axis and excluded from the frozen choice."
        ),
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _load_excerpt() -> str | None:
    """Pull just the biology paragraph out of the frozen Stage 2 prompt.

    The Stage 2 prompt file continues past the excerpt into that stage's own validation
    dump and its ``rho``-expression output contract. Only the single paragraph following
    the "Source excerpt" heading is the excerpt; anything after the first blank line
    belongs to a different task and must not be spliced into a Stage 3 prompt.
    """
    path = REPO_ROOT / "results" / "val_ablation_K32" / "llm_prompt_with_excerpts.txt"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if "Source excerpt" not in text:
        return None
    paragraph = text.split("Source excerpt", 1)[1].split("\n\n", 1)[0].strip()
    return paragraph.lstrip(":").strip() or None


def _parse_corrector_arms(specs: list[str]) -> list[tuple[str, float, int]]:
    """Parse ``mode:eta:steps`` strings into corrector configurations."""
    out: list[tuple[str, float, int]] = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) != 3:
            raise SystemExit(f"corrector arm must be mode:eta:steps, got {spec!r}")
        mode, eta, steps = parts[0], float(parts[1]), int(parts[2])
        if mode not in ("uniform", "repair"):
            raise SystemExit(f"corrector mode must be uniform or repair, got {mode!r}")
        out.append((mode, eta, steps))
    return out


def _strength(args: argparse.Namespace) -> dict[str, float | None]:
    if args.gamma is not None:
        return {"gamma": float(args.gamma), "w_ref": None}
    return {"gamma": None, "w_ref": float(args.w_ref)}


def _summary_row(name: str, result: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return (name, result["summary"])


def _baseline_digest(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compact validation digest handed to the LLM in the prompt."""
    out: dict[str, Any] = {}
    for name, res in results.items():
        s = res["summary"]
        out[name] = {
            "hit_rate_mean": s["hit_rate_mean"],
            "outside_4mer_jsd": s["outside_kmer_jsd_mean"]["4"],
            "spanning_4mer_jsd": s["spanning_kmer_jsd_mean"]["4"],
            "fbd_mean": s.get("fbd_mean"),
            "diversity_mean": s["diversity_mean"],
            "ever_mismatched_mean": s.get("ever_mismatched_mean"),
            "ms_per_seq_mean": s["ms_per_seq_mean"],
        }
    return out


def _run_arm(
    name: str,
    *,
    model,
    constraints: ConstraintSet,
    reference: np.ndarray,
    args: argparse.Namespace,
    device: str,
    fbd_model,
    train: np.ndarray | None,
    structure: BlockStructure | None = None,
    arm: str = "blocks",
    num_steps: int | None = None,
    precomputed_unguided: dict | None = None,
    eval_constraints: ConstraintSet | None = None,
    corrector: tuple[str, float, int] | None = None,
) -> dict[str, Any]:
    print(f"  [{name}] ...", flush=True)
    corr_kwargs: dict[str, Any] = {}
    if corrector is not None:
        mode, eta, csteps = corrector
        corr_kwargs = {
            "corrector_mode": mode,
            "corrector_eta": eta,
            "corrector_steps": csteps,
        }
    res = run_structure_seeds(
        arm,
        model,
        constraints,
        reference,
        structure=structure,
        eval_constraints=eval_constraints,
        train=train,
        fbd_model=fbd_model,
        num_samples=args.num_samples,
        num_steps=num_steps or args.steps,
        batch_size=args.batch_size,
        seeds=tuple(args.seeds),
        device=device,
        precomputed_unguided=precomputed_unguided,
        **corr_kwargs,
        **_strength(args),
    )
    s = res["summary"]
    diag = res["per_run"][0].get("diagnostics") or {}
    calls = diag.get("denoiser_calls_per_seq", num_steps or args.steps)
    print(
        f"      hit={100 * s['hit_rate_mean']:.1f}%  "
        f"span4={s['spanning_kmer_jsd_mean']['4']:.4f}  "
        f"fbd={s.get('fbd_mean', float('nan')):.3f}  "
        f"calls={calls}",
        flush=True,
    )
    res["denoiser_calls_per_seq"] = calls
    return res


def _structure_catalog(
    constraints: ConstraintSet, args: argparse.Namespace
) -> tuple[dict[str, BlockStructure], dict[str, Any]]:
    """Hand-written baselines, the exhaustive oracle, and LLM-authored programs."""
    catalog: dict[str, BlockStructure] = {
        "independent": independent_blocks(constraints),
        "one_block": one_block(constraints),
        "per_element": per_element_blocks(constraints),
    }
    meta: dict[str, Any] = {}

    if not args.skip_oracle:
        for part in enumerate_element_partitions(constraints):
            catalog.setdefault(f"oracle_{part.name}", part)

    for key, path in (
        ("llm", args.llm_blocks),
        ("llm_no_excerpts", args.llm_blocks_no_excerpts),
    ):
        if path is None:
            continue
        programs, prog_meta = load_block_programs(path, constraints, budget=args.budget)
        meta[key] = prog_meta
        for prog in programs:
            catalog[f"{key}_{prog.name}"] = prog
    return catalog, meta


def _run_selection(args: argparse.Namespace) -> None:
    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required for --mode select_blocks")
    constraints = GRAMMARS[args.grammar]()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, fbd_model, splits, manifest, device = load_experiment_assets(
        args.checkpoint, args.raw_dir, args.fbd_checkpoint, args.device
    )
    reference, train = splits["val"], splits["train"]
    print(f"grammar={constraints.name} device={device} val={len(reference)}", flush=True)

    results: dict[str, Any] = {}
    print("baselines:", flush=True)
    unguided = _run_arm(
        "unguided",
        model=model,
        constraints=constraints,
        reference=reference,
        args=args,
        device=device,
        fbd_model=fbd_model,
        train=train,
        arm="unguided",
    )
    results["unguided"] = unguided
    results["overwrite"] = _run_arm(
        "overwrite",
        model=model,
        constraints=constraints,
        reference=reference,
        args=args,
        device=device,
        fbd_model=fbd_model,
        train=train,
        arm="overwrite",
    )

    catalog, llm_meta = _structure_catalog(constraints, args)
    print(f"structures: {len(catalog)}", flush=True)
    for name, structure in catalog.items():
        results[name] = _run_arm(
            name,
            model=model,
            constraints=constraints,
            reference=reference,
            args=args,
            device=device,
            fbd_model=fbd_model,
            train=train,
            structure=structure,
        )

    # Reversible-generation arms. Excluded from the frozen choice because they spend
    # steps*(1+corrector_steps) denoiser calls: they belong on the compute axis, not in
    # a comparison held at equal steps.
    corrector_arms = _parse_corrector_arms(args.corrector_arms)
    if corrector_arms:
        print(f"corrector arms: {len(corrector_arms)} x 3 structures", flush=True)
    for mode, eta, csteps in corrector_arms:
        for base in ("independent", "one_block", "per_element"):
            name = f"corr_{mode}_e{eta:g}_s{csteps}_{base}"
            results[name] = _run_arm(
                name,
                model=model,
                constraints=constraints,
                reference=reference,
                args=args,
                device=device,
                fbd_model=fbd_model,
                train=train,
                structure=catalog[base],
                corrector=(mode, eta, csteps),
            )

    # De Santi-style control: the LLM authors the OBJECTIVE from the same
    # natural-language goal, sampled with the fixed one_block kernel but still scored
    # against the intended grammar. These are controls, not selection candidates.
    objective_error: dict[str, Any] = {}
    if args.llm_reward is not None:
        programs, reward_meta = load_reward_programs(
            args.llm_reward, seq_length=constraints.seq_length, budget=args.budget
        )
        llm_meta["llm_reward"] = reward_meta
        print(f"reward-control objectives: {len(programs)}", flush=True)
        for authored in programs:
            name = f"llm_reward_{authored.name}"
            results[name] = _run_arm(
                name,
                model=model,
                constraints=authored,
                reference=reference,
                args=args,
                device=device,
                fbd_model=fbd_model,
                train=train,
                structure=one_block(authored),
                eval_constraints=constraints,
            )
            objective_error[name] = describe_objective_error(authored, constraints)

    # Selection: highest grammar hit rate among structures that stay inside two
    # externally-anchored fidelity guards -- flanking context must not drift from the
    # unguided model, and distributional fidelity must not be worse than the
    # post-generation overwrite baseline. Both references are arms we did not author,
    # so the criterion cannot be satisfied by the candidate's own choices.
    unguided_out = results["unguided"]["summary"]["outside_kmer_jsd_mean"]["4"]
    overwrite_fbd = results["overwrite"]["summary"].get("fbd_mean")

    def _eligible(res: dict[str, Any]) -> bool:
        s = res["summary"]
        if s["outside_kmer_jsd_mean"]["4"] > unguided_out + args.max_outside_jsd_delta:
            return False
        if overwrite_fbd is not None and s.get("fbd_mean") is not None:
            return bool(s["fbd_mean"] <= overwrite_fbd)
        return True

    eligible = {n: r for n, r in results.items() if n in catalog and _eligible(r)}
    if not eligible:
        print("WARNING: no structure met the fidelity guards; falling back to all", flush=True)
        eligible = {n: r for n, r in results.items() if n in catalog}
    winner_name = max(eligible, key=lambda n: eligible[n]["summary"]["hit_rate_mean"])
    winner = catalog[winner_name]

    payload = {
        "config": {
            "mode": "select_blocks",
            "checkpoint": str(args.checkpoint),
            "grammar": constraints.to_dict(),
            "split": "val",
            "steps": args.steps,
            "num_samples": args.num_samples,
            "seeds": list(args.seeds),
            "budget": args.budget,
            "corrector_arms": args.corrector_arms,
            **_strength(args),
        },
        "manifest": manifest,
        "llm_meta": llm_meta,
        "goal": args.goal,
        "objective_error": objective_error,
        "selected": {"name": winner_name, **winner.to_dict()},
        "results": {k: {"summary": v["summary"], "structure": v.get("structure")} for k, v in results.items()},
    }
    (out_dir / "block_selection.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "selected_blocks.json").write_text(
        json.dumps({"name": winner_name, **winner.to_dict()}, indent=2), encoding="utf-8"
    )

    rows = [_summary_row(n, r) for n, r in results.items()]
    (out_dir / "block_selection.md").write_text(format_summary_markdown(rows), encoding="utf-8")

    digest = _baseline_digest(
        {k: results[k] for k in ("unguided", "overwrite", "independent", "one_block", "per_element")}
    )
    excerpt = _load_excerpt()
    if excerpt is None:
        print("WARNING: no source excerpt found; both block prompts will be identical", flush=True)
    (out_dir / "block_prompt_with_excerpts.txt").write_text(
        build_block_prompt(constraints, digest, budget=args.budget, excerpt=excerpt),
        encoding="utf-8",
    )
    (out_dir / "block_prompt_no_excerpts.txt").write_text(
        build_block_prompt(constraints, digest, budget=args.budget, excerpt=None),
        encoding="utf-8",
    )
    # The excerpt names the motif content verbatim ("CTG", "GATA core", the spacer
    # length), which is precisely what the control arm is asked to derive from the goal.
    # Including it would hand that arm the answer, so it is withheld unless asked for.
    (out_dir / "reward_prompt.txt").write_text(
        build_reward_prompt(
            args.goal,
            digest,
            seq_length=constraints.seq_length,
            budget=args.budget,
            excerpt=excerpt if args.reward_excerpt else None,
        ),
        encoding="utf-8",
    )
    print(f"\nselected: {winner_name} -> {out_dir / 'selected_blocks.json'}", flush=True)


def _run_final(args: argparse.Namespace) -> None:
    checkpoints = args.checkpoints or ([args.checkpoint] if args.checkpoint else None)
    if not checkpoints:
        raise SystemExit("--checkpoints is required for --mode evaluate_final")
    if args.blocks is None:
        raise SystemExit("--blocks (frozen selected_blocks.json) is required")

    constraints = GRAMMARS[args.grammar]()
    structure = BlockStructure.from_dict(
        json.loads(Path(args.blocks).read_text(encoding="utf-8"))
    ).validate(constraints)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, Any] = {}
    rows: list[tuple[str, dict[str, Any]]] = []
    step_budgets = [args.steps] + ([args.second_steps] if args.second_steps else [])

    for ckpt_idx, ckpt in enumerate(checkpoints):
        model, fbd_model, splits, manifest, device = load_experiment_assets(
            ckpt, args.raw_dir, args.fbd_checkpoint, args.device
        )
        reference, train = splits["test"], splits["train"]
        key = f"ckpt_{ckpt_idx}"
        all_results[key] = {"checkpoint": str(ckpt), "budgets": {}}
        print(f"[{key}] {ckpt} device={device}", flush=True)

        for steps in step_budgets:
            per_budget: dict[str, Any] = {}
            for name, arm, struct in (
                ("unguided", "unguided", None),
                ("overwrite", "overwrite", None),
                ("independent", "blocks", independent_blocks(constraints)),
                ("one_block", "blocks", one_block(constraints)),
                ("per_element", "blocks", per_element_blocks(constraints)),
                (f"selected[{structure.name}]", "blocks", structure),
            ):
                res = _run_arm(
                    f"K={steps} {name}",
                    model=model,
                    constraints=constraints,
                    reference=reference,
                    args=args,
                    device=device,
                    fbd_model=fbd_model,
                    train=train,
                    structure=struct,
                    arm=arm,
                    num_steps=steps,
                )
                per_budget[name] = {
                    "summary": res["summary"],
                    "structure": res.get("structure"),
                    "denoiser_calls_per_seq": res.get("denoiser_calls_per_seq"),
                }
                rows.append((f"{key} | K={steps} | {name}", res["summary"]))

            for mode, eta, csteps in _parse_corrector_arms(args.corrector_arms):
                for base, struct_b in (
                    ("one_block", one_block(constraints)),
                    ("per_element", per_element_blocks(constraints)),
                    (f"selected[{structure.name}]", structure),
                ):
                    cname = f"corr_{mode}_e{eta:g}_s{csteps}_{base}"
                    res = _run_arm(
                        f"K={steps} {cname}",
                        model=model,
                        constraints=constraints,
                        reference=reference,
                        args=args,
                        device=device,
                        fbd_model=fbd_model,
                        train=train,
                        structure=struct_b,
                        num_steps=steps,
                        corrector=(mode, eta, csteps),
                    )
                    per_budget[cname] = {
                        "summary": res["summary"],
                        "structure": res.get("structure"),
                        "denoiser_calls_per_seq": res.get("denoiser_calls_per_seq"),
                    }
                    rows.append((f"{key} | K={steps} | {cname}", res["summary"]))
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
            "selected_structure": structure.to_dict(),
            "corrector_arms": args.corrector_arms,
            **_strength(args),
        },
        "results": all_results,
    }
    (out_dir / "final_block_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (out_dir / "final_block_summary.md").write_text(
        format_summary_markdown(rows), encoding="utf-8"
    )
    print(f"\nwrote {out_dir / 'final_block_results.json'}", flush=True)


def main() -> None:
    args = parse_args()
    if args.mode == "select_blocks":
        _run_selection(args)
    else:
        _run_final(args)


if __name__ == "__main__":
    main()
