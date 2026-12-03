"""Multi-checkpoint gamma Pareto sweep on held-out chr1 matched to Tables 4 & 5.

Runs the exact same protocol as ``scripts/run_policy_and_eval.py``:
  - Held-out ``chr1`` test split
  - 3 separately trained denoisers (``base_seed0/1/2``)
  - 1,024 samples x 3 sampling seeds (0, 1, 2) per denoiser
  - Identical aggregation: mean across seeds per checkpoint, then mean +/- std
    across checkpoints

Evaluates baselines (unguided, overwrite, clamp) and five guided methods across
``gamma in {5e3, 2e4, 5e4, 1e5, 2.5e5}``:
  - ``ind_qi``:        Independent reveals + independent marginals (Q_i)
  - ``ind_qb``:        Independent reveals + joint Q_B (constant winner, rho=0)
  - ``llm_excerpts``:  Shared reveals + joint Q_B (frozen Stage 3 LLM+excerpts winner)
  - ``shared_qb``:     Shared reveals + joint Q_B (Stage 2 placeholder rule)
  - ``coupled_qb``:    Independent reveals + common-uniform coupled Q_B

Usage (GPU):
    python scripts/run_gamma_pareto_matched.py \
        --checkpoints runs/base_seed0/best.ckpt runs/base_seed1/best.ckpt runs/base_seed2/best.ckpt \
        --steps-list 16 --num-samples 1024 --batch-size 256 --device cuda

    # Optional: run both K=16 and K=32
    python scripts/run_gamma_pareto_matched.py \
        --checkpoints runs/base_seed0/best.ckpt runs/base_seed1/best.ckpt runs/base_seed2/best.ckpt \
        --steps-list 16 32 --num-samples 1024 --batch-size 256 --device cuda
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

from dfm.alphabet import MASK_ID, NUM_BASES
from dfm.experiment import load_experiment_assets
from dfm.fbd import embed, frechet_distance, k562_probability
from dfm.guided_sampler import apply_overwrite, sample_clamp, sample_motif_dfm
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
from dfm.path import reveal_probability, time_grid
from dfm.policies import ExpressionPolicy
from dfm.sampler import sample as sample_unguided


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
]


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

    def evaluate(self, generated: np.ndarray, seed: int) -> dict[str, Any]:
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
        }


@torch.no_grad()
def sample_coupled_qb(
    model: torch.nn.Module,
    num_samples: int,
    spec: Any,
    *,
    num_steps: int,
    gamma: float,
    batch_size: int,
    device: str,
    seed: int,
) -> np.ndarray:
    """Independent reveal timing with common-uniform coupled joint value draw.

    Preserves the exact per-site marginals Q_i(b_i^*) = w + (1 - w) p_i(b_i^*)
    while maximally coupling motif sites via a single shared U(0, 1) draw.
    """
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    extra = torch.Generator(device=dev).manual_seed(seed + 10_000_000)

    motif_pos = torch.tensor(spec.positions, dtype=torch.long, device=dev)
    target_ids = torch.tensor(spec.target_ids, dtype=torch.long, device=dev)
    grid = time_grid(num_steps, device=dev)

    chunks = []
    remaining = num_samples
    while remaining > 0:
        bs = min(batch_size, remaining)
        x = torch.full((bs, spec.seq_length), MASK_ID, dtype=torch.long, device=dev)
        target = target_ids.unsqueeze(0).expand(bs, -1)

        for k in range(num_steps):
            probs = torch.softmax(model(x, grid[k]), dim=-1)
            base = torch.multinomial(
                probs.reshape(-1, NUM_BASES), num_samples=1, generator=gen
            ).reshape(bs, spec.seq_length)

            motif = x[:, motif_pos]
            masked = motif == MASK_ID
            visible_match = (masked | (motif == target)).all(dim=1)
            feasible = visible_match & masked.any(dim=1)

            p_motif = probs[:, motif_pos, :].to(torch.float64)
            p_target = p_motif.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            residual = (
                torch.where(masked, p_target, torch.ones_like(p_target)).prod(dim=1)
                * feasible.to(torch.float64)
            )
            w = (gamma * residual) / (1.0 + gamma * residual)
            u_val = torch.rand((bs,), dtype=torch.float64, generator=gen, device=dev).unsqueeze(1)

            base_motif = base[:, motif_pos]
            joint = torch.where(u_val < w.unsqueeze(1), target, base_motif)

            if feasible.any():
                res_p = probs[:, motif_pos, :].clone()
                res_p.scatter_(2, target.unsqueeze(2), 0.0)
                empty = res_p.sum(2, keepdim=True) == 0
                res_p = torch.where(empty, torch.ones_like(res_p), res_p)
                alts = torch.multinomial(
                    res_p.reshape(-1, NUM_BASES), num_samples=1, generator=extra
                ).reshape_as(target)
                target_p = w.unsqueeze(1) + (1.0 - w.unsqueeze(1)) * p_target
                coupled = torch.where(u_val < target_p, target, alts)
                joint = torch.where(feasible.unsqueeze(1), coupled, joint)

            base[:, motif_pos] = joint
            if k == num_steps - 1:
                x = torch.where(x == MASK_ID, base, x)
            else:
                d_k = float(reveal_probability(grid[k], grid[k + 1]).item())
                reveal = (torch.rand(x.shape, generator=gen, device=dev) < d_k) & (x == MASK_ID)
                x = torch.where(reveal, base, x)

        chunks.append(x.to(torch.int8).cpu().numpy())
        remaining -= bs
    return np.concatenate(chunks, axis=0)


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


def run_for_steps(
    args: argparse.Namespace,
    steps: int,
    checkpoints: list[Path],
    device: str,
) -> Path:
    out_json = args.out_dir / f"pareto_sweep_K{steps}.json"
    spec = default_tal1_motif()

    placeholder_policy = ExpressionPolicy(
        "1.0 if (m1 > 0 and m2 > 0) else 0.25",
        name="ablation_shared_policy",
        family="hand_written",
    )
    llm_excerpts_policy = ExpressionPolicy(
        "0.9 if m1 + m2 <= 3 else 0.25",
        name="llm_6",
        family="llm_with_excerpts",
    )

    if args.resume and out_json.exists():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        print(f"Resuming existing file: {out_json}", flush=True)
    else:
        payload = {
            "config": {
                "checkpoints": [str(p) for p in checkpoints],
                "split": "test",
                "motif": spec.name,
                "steps": steps,
                "samples_per_seed": args.num_samples,
                "seeds": args.seeds,
                "total_samples_per_ckpt": args.num_samples * len(args.seeds),
                "total_samples_all_ckpts": args.num_samples * len(args.seeds) * len(checkpoints),
                "gammas": args.gammas,
                "shared_placeholder_expr": placeholder_policy.expr,
                "llm_excerpts_expr": llm_excerpts_policy.expr,
            },
            "per_checkpoint": {},
            "aggregated": {"baselines": {}, "sweep": {}},
        }

    def save() -> None:
        tmp = out_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_json)

    methods = ["ind_qi", "ind_qb", "llm_excerpts", "shared_qb", "coupled_qb"]
    t_start = time.perf_counter()

    for ckpt_idx, ckpt_path in enumerate(checkpoints):
        ckpt_key = f"ckpt_{ckpt_idx}_{ckpt_path.parent.name}"
        print(f"\n=== [K={steps}] Checkpoint {ckpt_idx+1}/{len(checkpoints)}: {ckpt_path} ===", flush=True)

        model, fbd_model, splits, _manifest, resolved_dev = load_experiment_assets(
            checkpoint_path=ckpt_path,
            raw_dir=args.raw_dir,
            fbd_checkpoint_path=args.fbd_checkpoint,
            device=device,
        )
        evaluator = FastReferenceEvaluator(splits["test"], spec, fbd_model, device=resolved_dev)

        ck_rec = payload["per_checkpoint"].setdefault(
            ckpt_key,
            {"checkpoint_path": str(ckpt_path), "baselines": {}, "sweep": {}},
        )

        # 1. Baselines: unguided, overwrite, clamp
        if "unguided" not in ck_rec["baselines"] or "overwrite" not in ck_rec["baselines"]:
            t1 = time.perf_counter()
            ung_runs, ow_runs = [], []
            for s in args.seeds:
                seqs = sample_unguided(
                    model,
                    num_samples=args.num_samples,
                    seq_length=spec.seq_length,
                    num_steps=steps,
                    batch_size=args.batch_size,
                    device=resolved_dev,
                    seed=s,
                )
                m_u = evaluator.evaluate(seqs, seed=s)
                m_u["seed"] = s
                ung_runs.append(m_u)

                ow_seqs = apply_overwrite(seqs, spec)
                m_o = evaluator.evaluate(ow_seqs, seed=s)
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

        if "clamp" not in ck_rec["baselines"]:
            t1 = time.perf_counter()
            cl_runs = []
            for s in args.seeds:
                seqs = sample_clamp(
                    model,
                    num_samples=args.num_samples,
                    spec=spec,
                    num_steps=steps,
                    batch_size=args.batch_size,
                    device=resolved_dev,
                    seed=s,
                )
                m_c = evaluator.evaluate(seqs, seed=s)
                m_c["seed"] = s
                cl_runs.append(m_c)
            ck_rec["baselines"]["clamp"] = {"per_seed": cl_runs, "summary": summarize_dicts(cl_runs)}
            save()
            cl_s = ck_rec["baselines"]["clamp"]["summary"]
            print(
                f"  [clamp]              {time.perf_counter()-t1:5.1f}s | "
                f"FBD={cl_s['fbd_mean']:.3f}+/-{cl_s['fbd_std']:.3f} | "
                f"SpanJS={cl_s['spanning_4mer_jsd_mean']:.4f}",
                flush=True,
            )

        # 2. Guided gamma sweep
        for g in args.gammas:
            g_key = str(int(g))
            g_rec = ck_rec["sweep"].setdefault(g_key, {})
            for mname in methods:
                if mname in g_rec:
                    continue
                t1 = time.perf_counter()
                per_seed = []
                for s in args.seeds:
                    if mname == "ind_qi":
                        seqs = sample_motif_dfm(
                            model, args.num_samples, spec, num_steps=steps, gamma=g,
                            timing="independent", value="independent",
                            batch_size=args.batch_size, device=resolved_dev, seed=s,
                        )
                    elif mname == "ind_qb":
                        seqs = sample_motif_dfm(
                            model, args.num_samples, spec, num_steps=steps, gamma=g,
                            timing="independent", value="joint",
                            batch_size=args.batch_size, device=resolved_dev, seed=s,
                        )
                    elif mname == "llm_excerpts":
                        seqs = sample_motif_dfm(
                            model, args.num_samples, spec, num_steps=steps, gamma=g,
                            timing="shared", value="joint", policy=llm_excerpts_policy,
                            batch_size=args.batch_size, device=resolved_dev, seed=s,
                        )
                    elif mname == "shared_qb":
                        seqs = sample_motif_dfm(
                            model, args.num_samples, spec, num_steps=steps, gamma=g,
                            timing="shared", value="joint", policy=placeholder_policy,
                            batch_size=args.batch_size, device=resolved_dev, seed=s,
                        )
                    elif mname == "coupled_qb":
                        seqs = sample_coupled_qb(
                            model, args.num_samples, spec, num_steps=steps, gamma=g,
                            batch_size=args.batch_size, device=resolved_dev, seed=s,
                        )
                    met = evaluator.evaluate(seqs, seed=s)
                    met["seed"] = s
                    per_seed.append(met)
                summ = summarize_dicts(per_seed)
                g_rec[mname] = {"per_seed": per_seed, "summary": summ}
                save()
                print(
                    f"  gamma={int(g):6d} {mname:12s} ({time.perf_counter()-t1:4.1f}s) | "
                    f"hit={100*summ['hit_rate_mean']:5.2f}+/-{100*summ['hit_rate_std']:4.2f}% | "
                    f"FBD={summ['fbd_mean']:.3f}+/-{summ['fbd_std']:.3f} | "
                    f"SpanJS={summ['spanning_4mer_jsd_mean']:.4f}",
                    flush=True,
                )

        # Free GPU memory before next checkpoint
        del model, fbd_model, evaluator
        if str(resolved_dev).startswith("cuda"):
            torch.cuda.empty_cache()

    # 3. Aggregate across checkpoints (exact Table 4 / Table 5 convention)
    ck_list = list(payload["per_checkpoint"].values())
    for bname in ("unguided", "overwrite", "clamp"):
        payload["aggregated"]["baselines"][bname] = aggregate_across_checkpoints(
            [ck["baselines"][bname]["summary"] for ck in ck_list]
        )
    for g in args.gammas:
        g_key = str(int(g))
        payload["aggregated"]["sweep"][g_key] = {}
        for mname in methods:
            payload["aggregated"]["sweep"][g_key][mname] = aggregate_across_checkpoints(
                [ck["sweep"][g_key][mname]["summary"] for ck in ck_list]
            )
    save()

    # Print quick Table-parity check at gamma=20000
    print(f"\n=== Aggregated Summary (K={steps}, {len(ck_list)} ckpts x {len(args.seeds)} seeds x {args.num_samples} seqs) ===", flush=True)
    for bname in ("unguided", "overwrite", "clamp"):
        s = payload["aggregated"]["baselines"][bname]
        print(
            f"  {bname:14s} | Hit={100*s['hit_rate_mean']:5.1f}% | "
            f"SpanJS={s['spanning_4mer_jsd_mean']:.4f} | "
            f"FBD={s['fbd_mean']:.3f}+/-{s['fbd_std']:.3f} | Div={s['diversity_mean']:.4f}",
            flush=True,
        )
    if "20000" in payload["aggregated"]["sweep"]:
        print("  --- gamma = 20,000 (compare directly to Table 4/5) ---", flush=True)
        for mname in methods:
            s = payload["aggregated"]["sweep"]["20000"][mname]
            print(
                f"  {mname:14s} | Hit={100*s['hit_rate_mean']:5.1f}+/-{100*s['hit_rate_std']:3.1f}% | "
                f"SpanJS={s['spanning_4mer_jsd_mean']:.4f} | "
                f"FBD={s['fbd_mean']:.3f}+/-{s['fbd_std']:.3f} | Div={s['diversity_mean']:.4f}",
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
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "gamma_pareto_matched")
    parser.add_argument("--steps-list", type=int, nargs="+", default=[16], help="Step budgets to run (e.g., 16 or 16 32).")
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--gammas", type=float, nargs="+", default=[5000.0, 20000.0, 50000.0, 100000.0, 250000.0])
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: auto-detect).")
    parser.add_argument("--resume", action="store_true", help="Resume from existing JSON if present.")
    args = parser.parse_args()

    missing = [str(p) for p in args.checkpoints if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Checkpoint(s) not found: {missing}\n"
            "Pass --checkpoints with the paths to your 3 trained denoiser .ckpt files."
        )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for steps in args.steps_list:
        run_for_steps(args, steps, args.checkpoints, device)


if __name__ == "__main__":
    main()
