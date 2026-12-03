"""High-precision, multi-checkpoint constant-rho Pareto sweep (Test 1).

Matches the exact protocol of ``scripts/run_gamma_pareto_matched.py`` and
Tables 4 & 5:
  - 3 separately trained denoisers (``base_seed0/1/2``)
  - High-precision sampling: default 2,048 samples x 3 seeds (0, 1, 2) per denoiser
    (6,144 seqs/denoiser; 18,432 seqs total per rho)
  - Identical aggregation: mean across seeds per checkpoint, then mean +/- std
    across checkpoints

Evaluates:
  - Baselines: ``unguided``, ``overwrite``, ``ind_qi`` (independent guidance Q_i)
  - 13-point constant-rho sweep (denser near 0.7-1.0 where FBD drops fastest):
    ``rho in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0}``
  - Frozen dynamic policy winners from ``selected_policies.json``
    (``hand_written``, ``searched``, ``llm_with_excerpts``, ``llm_no_excerpts``)
    evaluated under the exact same high-precision protocol, along with their
    realized effective ``mean_rho`` over eligible steps.

Supports both ``--split val`` (chr2, matching Fig. 3 validation policy selection)
and ``--split test`` (chr1, for held-out Pareto transfer verification).

Usage (GPU):
    python scripts/run_rho_pareto_matched.py \
        --checkpoints runs/base_seed0/best.ckpt runs/base_seed1/best.ckpt runs/base_seed2/best.ckpt \
        --split val --steps-list 32 --gamma 20000 --num-samples 2048 --batch-size 256 \
        --device cuda --resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dfm.experiment import load_experiment_assets
from dfm.fbd import embed, frechet_distance, k562_probability
from dfm.guided_sampler import apply_overwrite, sample_motif_dfm
from dfm.metrics import (
    jensen_shannon_divergence,
    kmer_frequencies,
    mean_pairwise_hamming,
)
from dfm.motif import (
    default_tal1_motif,
    motif_hit_rates,
    outside_motif_kmer_frequencies,
    spanning_motif_kmer_frequencies,
)
from dfm.policies import ExpressionPolicy
from dfm.sampler import sample as sample_unguided

DEFAULT_RHOS = [
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
    0.7, 0.8, 0.85, 0.9, 0.95, 1.0,
]

METRIC_KEYS = [
    "hit_rate",
    "half1_hit_rate",
    "half2_hit_rate",
    "full_4mer_jsd",
    "outside_4mer_jsd",
    "spanning_4mer_jsd",
    "fbd",
    "k562_prob",
    "diversity",
    "mean_rho_effective",
    "joint_reveal_rate",
    "ms_per_seq",
]


def rho_key(rho: float) -> str:
    """Canonical string key for a rho value (e.g. 0.85 -> '0.85')."""
    return f"{rho:.2f}"


class FastReferenceEvaluator:
    """Exact match to ``evaluate_motif`` (k=4, FBD, K562 prob, diversity) with cached ref stats."""

    def __init__(
        self,
        reference: np.ndarray,
        spec: Any,
        fbd_model: torch.nn.Module,
        device: str = "cpu",
    ) -> None:
        self.spec = spec
        self.fbd_model = fbd_model
        self.device = device
        self.ref_emb = embed(fbd_model, reference, device=device)
        self.ref_full_4 = kmer_frequencies(reference, 4)
        self.ref_out_4 = outside_motif_kmer_frequencies(reference, spec, 4)

    def evaluate(
        self,
        generated: np.ndarray,
        seed: int,
        *,
        mean_rho_effective: float = 0.0,
        joint_reveal_rate: float = 0.0,
        ms_per_seq: float = 0.0,
    ) -> dict[str, Any]:
        hits = motif_hit_rates(generated, self.spec)
        full_js4 = float(jensen_shannon_divergence(kmer_frequencies(generated, 4), self.ref_full_4))
        out_js4 = float(
            jensen_shannon_divergence(
                outside_motif_kmer_frequencies(generated, self.spec, 4),
                self.ref_out_4,
            )
        )
        span_js4 = float(
            jensen_shannon_divergence(
                spanning_motif_kmer_frequencies(generated, self.spec, 4),
                self.ref_full_4,
            )
        )
        gen_emb = embed(self.fbd_model, generated, device=self.device)
        fbd_val = float(frechet_distance(gen_emb, self.ref_emb))
        k562_p = float(k562_probability(self.fbd_model, generated, device=self.device).mean())
        div = float(mean_pairwise_hamming(generated, num_pairs=50_000, rng=np.random.default_rng(seed)))
        return {
            "hit_rate": float(hits["hit_rate"]),
            "half1_hit_rate": float(hits["half1_hit_rate"]),
            "half2_hit_rate": float(hits["half2_hit_rate"]),
            "full_4mer_jsd": full_js4,
            "outside_4mer_jsd": out_js4,
            "spanning_4mer_jsd": span_js4,
            "fbd": fbd_val,
            "k562_prob": k562_p,
            "diversity": div,
            "mean_rho_effective": float(mean_rho_effective),
            "joint_reveal_rate": float(joint_reveal_rate),
            "ms_per_seq": float(ms_per_seq),
        }


def summarize_dicts(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"num_items": len(records)}
    for k in METRIC_KEYS:
        arr = np.array([r[k] for r in records], dtype=np.float64)
        out[f"{k}_mean"] = float(arr.mean())
        out[f"{k}_std"] = float(arr.std(ddof=1) if len(arr) > 1 else 0.0)
    return out


def aggregate_across_checkpoints(ckpt_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Match Table 4/5 aggregation: mean +/- std of per-checkpoint means."""
    out: dict[str, Any] = {"num_checkpoints": len(ckpt_summaries)}
    for k in METRIC_KEYS:
        means = np.array([s[f"{k}_mean"] for s in ckpt_summaries], dtype=np.float64)
        within_stds = np.array([s[f"{k}_std"] for s in ckpt_summaries], dtype=np.float64)
        out[f"{k}_mean"] = float(means.mean())
        out[f"{k}_std"] = float(means.std(ddof=1) if len(means) > 1 else 0.0)
        out[f"{k}_within_std_mean"] = float(within_stds.mean())
    return out


def extract_diag_scalars(diag: Any) -> tuple[float, float, float]:
    """Extract (effective mean rho over active steps, total joint reveal rate, ms/seq)."""
    # Weight each step's mean_rho_eligible by steps where motif positions were still masked
    motif_m = np.asarray(diag.motif_masked_fraction, dtype=np.float64)
    rho_step = np.asarray(diag.mean_rho_eligible, dtype=np.float64)
    # Exclude final step (k = K - 1) where d_k = 1 reveals everything regardless of rho
    if len(rho_step) > 1:
        w = motif_m[:-1]
        r_vals = rho_step[:-1]
    else:
        w = motif_m
        r_vals = rho_step
    denom = float(w.sum())
    eff_rho = float((w * r_vals).sum() / denom) if denom > 0 else 0.0
    joint_rev = float(np.sum(diag.joint_reveal_fraction))
    return eff_rho, joint_rev, float(diag.ms_per_seq)


def load_selected_dynamic_policies(path: Path | None) -> dict[str, ExpressionPolicy]:
    """Load non-constant frozen policy winners from selected_policies.json."""
    if path is None or not path.exists():
        return {}
    blob = json.loads(path.read_text(encoding="utf-8"))
    winners = blob.get("winners", {})
    policies: dict[str, ExpressionPolicy] = {}
    for fam, info in winners.items():
        if fam == "constant":
            continue
        policies[fam] = ExpressionPolicy(
            info["expr"],
            name=info.get("name", fam),
            family=fam,
        )
    return policies


def run_for_steps(
    args: argparse.Namespace,
    steps: int,
    checkpoints: list[Path],
    dynamic_policies: dict[str, ExpressionPolicy],
    device: str,
) -> Path:
    out_json = args.out_dir / f"rho_sweep_{args.split}_K{steps}_g{int(args.gamma)}.json"
    spec = default_tal1_motif()
    rhos = [float(r) for r in args.rhos]

    if args.resume and out_json.exists():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        print(f"Resuming existing file: {out_json}", flush=True)
    else:
        payload = {
            "config": {
                "checkpoints": [str(p) for p in checkpoints],
                "split": args.split,
                "motif": spec.name,
                "steps": steps,
                "gamma": float(args.gamma),
                "samples_per_seed": args.num_samples,
                "seeds": args.seeds,
                "total_samples_per_ckpt": args.num_samples * len(args.seeds),
                "total_samples_all_ckpts": args.num_samples * len(args.seeds) * len(checkpoints),
                "rhos": rhos,
                "dynamic_policies": {
                    fam: {"name": pol.name, "expr": pol.expr}
                    for fam, pol in dynamic_policies.items()
                },
            },
            "per_checkpoint": {},
            "aggregated": {"baselines": {}, "rho_sweep": {}, "dynamic_policies": {}},
        }

    def save() -> None:
        tmp = out_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_json)

    t_start = time.perf_counter()

    for ckpt_idx, ckpt_path in enumerate(checkpoints):
        ckpt_key = f"ckpt_{ckpt_idx}_{ckpt_path.parent.name}"
        print(
            f"\n=== [split={args.split} | K={steps} | gamma={args.gamma:g}] "
            f"Checkpoint {ckpt_idx+1}/{len(checkpoints)}: {ckpt_path} ===",
            flush=True,
        )

        model, fbd_model, splits, _manifest, resolved_dev = load_experiment_assets(
            checkpoint_path=ckpt_path,
            raw_dir=args.raw_dir,
            fbd_checkpoint_path=args.fbd_checkpoint,
            device=device,
        )
        evaluator = FastReferenceEvaluator(splits[args.split], spec, fbd_model, device=resolved_dev)

        ck_rec = payload["per_checkpoint"].setdefault(
            ckpt_key,
            {
                "checkpoint_path": str(ckpt_path),
                "baselines": {},
                "rho_sweep": {},
                "dynamic_policies": {},
            },
        )

        # 1. Baselines: unguided, overwrite, ind_qi
        if "unguided" not in ck_rec["baselines"] or "overwrite" not in ck_rec["baselines"]:
            t1 = time.perf_counter()
            ung_runs, ow_runs = [], []
            for s in args.seeds:
                t_s = time.perf_counter()
                seqs = sample_unguided(
                    model,
                    num_samples=args.num_samples,
                    seq_length=spec.seq_length,
                    num_steps=steps,
                    batch_size=args.batch_size,
                    device=resolved_dev,
                    seed=s,
                )
                ms = 1000.0 * (time.perf_counter() - t_s) / args.num_samples
                m_u = evaluator.evaluate(seqs, seed=s, ms_per_seq=ms)
                m_u["seed"] = s
                ung_runs.append(m_u)

                ow_seqs = apply_overwrite(seqs, spec)
                m_o = evaluator.evaluate(ow_seqs, seed=s, ms_per_seq=ms)
                m_o["seed"] = s
                ow_runs.append(m_o)
            ck_rec["baselines"]["unguided"] = {"per_seed": ung_runs, "summary": summarize_dicts(ung_runs)}
            ck_rec["baselines"]["overwrite"] = {"per_seed": ow_runs, "summary": summarize_dicts(ow_runs)}
            save()
            ow_s = ck_rec["baselines"]["overwrite"]["summary"]
            print(
                f"  [unguided/overwrite] {time.perf_counter()-t1:5.1f}s | "
                f"OW FBD={ow_s['fbd_mean']:.3f}+/-{ow_s['fbd_std']:.3f} | "
                f"SpanJS={ow_s['spanning_4mer_jsd_mean']:.4f}",
                flush=True,
            )

        if "ind_qi" not in ck_rec["baselines"]:
            t1 = time.perf_counter()
            per_seed = []
            for s in args.seeds:
                seqs, diag = sample_motif_dfm(
                    model,
                    args.num_samples,
                    spec,
                    num_steps=steps,
                    gamma=args.gamma,
                    timing="independent",
                    value="independent",
                    batch_size=args.batch_size,
                    device=resolved_dev,
                    seed=s,
                    return_diagnostics=True,
                )
                eff_rho, jrev, ms = extract_diag_scalars(diag)
                met = evaluator.evaluate(
                    seqs, seed=s, mean_rho_effective=eff_rho, joint_reveal_rate=jrev, ms_per_seq=ms
                )
                met["seed"] = s
                per_seed.append(met)
            summ = summarize_dicts(per_seed)
            ck_rec["baselines"]["ind_qi"] = {"per_seed": per_seed, "summary": summ}
            save()
            print(
                f"  [ind_qi]             {time.perf_counter()-t1:5.1f}s | "
                f"hit={100*summ['hit_rate_mean']:5.2f}+/-{100*summ['hit_rate_std']:4.2f}% | "
                f"FBD={summ['fbd_mean']:.3f}+/-{summ['fbd_std']:.3f}",
                flush=True,
            )

        # 2. Constant-rho sweep (joint Q_B)
        for r_val in rhos:
            rk = rho_key(r_val)
            if rk in ck_rec["rho_sweep"]:
                continue
            t1 = time.perf_counter()
            pol = ExpressionPolicy(f"{r_val}", name=f"const_{rk}", family="constant")
            timing_mode = "independent" if r_val == 0.0 else "shared"
            per_seed = []
            for s in args.seeds:
                seqs, diag = sample_motif_dfm(
                    model,
                    args.num_samples,
                    spec,
                    num_steps=steps,
                    gamma=args.gamma,
                    timing=timing_mode,
                    value="joint",
                    policy=None if timing_mode == "independent" else pol,
                    batch_size=args.batch_size,
                    device=resolved_dev,
                    seed=s,
                    return_diagnostics=True,
                )
                eff_rho, jrev, ms = extract_diag_scalars(diag)
                met = evaluator.evaluate(
                    seqs, seed=s, mean_rho_effective=eff_rho, joint_reveal_rate=jrev, ms_per_seq=ms
                )
                met["seed"] = s
                per_seed.append(met)
            summ = summarize_dicts(per_seed)
            ck_rec["rho_sweep"][rk] = {
                "rho": r_val,
                "per_seed": per_seed,
                "summary": summ,
            }
            save()
            print(
                f"  rho={r_val:4.2f}             {time.perf_counter()-t1:5.1f}s | "
                f"hit={100*summ['hit_rate_mean']:5.2f}+/-{100*summ['hit_rate_std']:4.2f}% | "
                f"FBD={summ['fbd_mean']:.3f}+/-{summ['fbd_std']:.3f} | "
                f"SpanJS={summ['spanning_4mer_jsd_mean']:.4f}",
                flush=True,
            )

        # 3. Dynamic policy winners under the exact same high-precision protocol
        for fam, pol in dynamic_policies.items():
            if fam in ck_rec["dynamic_policies"]:
                continue
            t1 = time.perf_counter()
            per_seed = []
            for s in args.seeds:
                seqs, diag = sample_motif_dfm(
                    model,
                    args.num_samples,
                    spec,
                    num_steps=steps,
                    gamma=args.gamma,
                    timing="shared",
                    value="joint",
                    policy=pol,
                    batch_size=args.batch_size,
                    device=resolved_dev,
                    seed=s,
                    return_diagnostics=True,
                )
                eff_rho, jrev, ms = extract_diag_scalars(diag)
                met = evaluator.evaluate(
                    seqs, seed=s, mean_rho_effective=eff_rho, joint_reveal_rate=jrev, ms_per_seq=ms
                )
                met["seed"] = s
                per_seed.append(met)
            summ = summarize_dicts(per_seed)
            ck_rec["dynamic_policies"][fam] = {
                "name": pol.name,
                "expr": pol.expr,
                "per_seed": per_seed,
                "summary": summ,
            }
            save()
            print(
                f"  policy={fam:17s} {time.perf_counter()-t1:4.1f}s | "
                f"hit={100*summ['hit_rate_mean']:5.2f}+/-{100*summ['hit_rate_std']:4.2f}% | "
                f"FBD={summ['fbd_mean']:.3f}+/-{summ['fbd_std']:.3f} | "
                f"eff_rho={summ['mean_rho_effective_mean']:.2f}",
                flush=True,
            )

        del model, fbd_model, evaluator
        if str(resolved_dev).startswith("cuda"):
            torch.cuda.empty_cache()

    # 4. Aggregate across checkpoints (exact Table 4 / Table 5 convention)
    ck_list = list(payload["per_checkpoint"].values())
    for bname in ("unguided", "overwrite", "ind_qi"):
        payload["aggregated"]["baselines"][bname] = aggregate_across_checkpoints(
            [ck["baselines"][bname]["summary"] for ck in ck_list]
        )
    for r_val in rhos:
        rk = rho_key(r_val)
        payload["aggregated"]["rho_sweep"][rk] = aggregate_across_checkpoints(
            [ck["rho_sweep"][rk]["summary"] for ck in ck_list]
        )
    for fam in dynamic_policies:
        payload["aggregated"]["dynamic_policies"][fam] = aggregate_across_checkpoints(
            [ck["dynamic_policies"][fam]["summary"] for ck in ck_list]
        )
    save()

    # Print summary table
    print(
        f"\n=== Aggregated Rho Pareto Summary (split={args.split}, K={steps}, "
        f"gamma={args.gamma:g}, {len(ck_list)} ckpts x {len(args.seeds)} seeds x {args.num_samples} seqs) ===",
        flush=True,
    )
    for bname in ("overwrite", "ind_qi"):
        s = payload["aggregated"]["baselines"][bname]
        print(
            f"  {bname:18s} | Hit={100*s['hit_rate_mean']:5.2f}+/-{100*s['hit_rate_std']:4.2f}% | "
            f"FBD={s['fbd_mean']:.3f}+/-{s['fbd_std']:.3f} | SpanJS={s['spanning_4mer_jsd_mean']:.4f}",
            flush=True,
        )
    print("  --- Constant rho sweep ---", flush=True)
    for r_val in rhos:
        rk = rho_key(r_val)
        s = payload["aggregated"]["rho_sweep"][rk]
        print(
            f"  rho={rk:14s} | Hit={100*s['hit_rate_mean']:5.2f}+/-{100*s['hit_rate_std']:4.2f}% | "
            f"FBD={s['fbd_mean']:.3f}+/-{s['fbd_std']:.3f} | SpanJS={s['spanning_4mer_jsd_mean']:.4f}",
            flush=True,
        )
    if dynamic_policies:
        print("  --- Dynamic policy winners ---", flush=True)
        for fam in dynamic_policies:
            s = payload["aggregated"]["dynamic_policies"][fam]
            print(
                f"  {fam:18s} | Hit={100*s['hit_rate_mean']:5.2f}+/-{100*s['hit_rate_std']:4.2f}% | "
                f"FBD={s['fbd_mean']:.3f}+/-{s['fbd_std']:.3f} | eff_rho={s['mean_rho_effective_mean']:.2f}",
                flush=True,
            )

    print(f"\nFinished K={steps} in {time.perf_counter()-t_start:.1f}s -> {out_json}", flush=True)
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        default=[
            REPO_ROOT / "runs" / "base_seed0" / "best.ckpt",
            REPO_ROOT / "runs" / "base_seed1" / "best.ckpt",
            REPO_ROOT / "runs" / "base_seed2" / "best.ckpt",
        ],
        help="Denoiser checkpoints (default: runs/base_seed{0,1,2}/best.ckpt).",
    )
    parser.add_argument("--fbd-checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "fbd_classifier.pt")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "rho_pareto_matched")
    parser.add_argument("--split", choices=("val", "test"), default="val", help="Reference split (val=chr2, test=chr1).")
    parser.add_argument("--steps-list", type=int, nargs="+", default=[32], help="Step budgets to run (e.g., 32 or 16 32).")
    parser.add_argument("--gamma", type=float, default=20000.0)
    parser.add_argument("--rhos", type=float, nargs="+", default=DEFAULT_RHOS)
    parser.add_argument("--num-samples", type=int, default=2048, help="Samples per seed per checkpoint (default: 2048).")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--selected-policies",
        type=Path,
        default=REPO_ROOT / "results" / "val_policy_selection" / "selected_policies.json",
        help="Optional selected_policies.json to evaluate dynamic winners under the same protocol.",
    )
    parser.add_argument("--skip-dynamic-policies", action="store_true", help="Only run baselines and constant-rho sweep.")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: auto-detect).")
    parser.add_argument("--resume", action="store_true", help="Resume from existing JSON if present.")
    args = parser.parse_args()

    missing = [str(p) for p in args.checkpoints if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Checkpoint(s) not found: {missing}\n"
            "Pass --checkpoints with the paths to your trained denoiser .ckpt files."
        )

    dynamic_policies = (
        {}
        if args.skip_dynamic_policies
        else load_selected_dynamic_policies(args.selected_policies)
    )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for steps in args.steps_list:
        run_for_steps(args, steps, args.checkpoints, dynamic_policies, device)


if __name__ == "__main__":
    main()
