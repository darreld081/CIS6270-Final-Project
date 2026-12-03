"""Multi-method gamma Pareto sweep on held-out chr1 (K=16).

Evaluates independent single-base guidance (ind_qi), joint-value guidance
(ind_qb), shared-timing joint-value guidance (shared_qb), common-uniform
coupled joint value (coupled_qb), plus unguided / overwrite / clamp anchors
and frozen Qwen value-only transfer across:

    gamma in {5e3, 2e4, 5e4, 1e5, 2.5e5}

Precomputes chr1 reference embeddings and 4-mer distributions once for exact
parity with ``dfm.motif.evaluate_motif`` at much lower CPU overhead.

Usage:
    python experiments/learned_timing/gamma_pareto_sweep.py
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

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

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
    MotifSpec,
    default_tal1_motif,
    motif_hit_rates,
    outside_motif_kmer_frequencies,
    spanning_motif_kmer_frequencies,
)
from dfm.path import reveal_probability, time_grid
from dfm.policies import ExpressionPolicy
from dfm.sampler import sample as sample_unguided


class FastReferenceEvaluator:
    """Exact match to evaluate_motif (k=4, FBD, K562 prob, diversity) with cached reference stats."""

    def __init__(
        self,
        reference: np.ndarray,
        spec: MotifSpec,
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
            "hit_rate": hits["hit_rate"],
            "half1_hit_rate": hits["half1_hit_rate"],
            "half2_hit_rate": hits["half2_hit_rate"],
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
    spec: MotifSpec,
    *,
    num_steps: int,
    gamma: float,
    batch_size: int,
    device: str,
    seed: int,
    qwen_table: dict[tuple[int, int, int, int], tuple[int, float]] | None = None,
) -> np.ndarray:
    """Sample independent-timing joint value with common-uniform coupling or Qwen value lookup.

    If ``qwen_table`` is None, applies pure common-uniform coupling at scalar ``gamma``.
    If ``qwen_table`` is provided, applies Qwen's state-dependent (coupling, strength_multiplier)
    scaled by ``gamma`` (lookup confidence bin computed at the given ``gamma``).
    """
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    extra = torch.Generator(device=dev).manual_seed(seed + 10_000_000)

    motif_pos = torch.tensor(spec.positions, dtype=torch.long, device=dev)
    n_h1 = len(spec.half1_positions)
    h1_loc = torch.arange(0, n_h1, dtype=torch.long, device=dev)
    h2_loc = torch.arange(n_h1, len(spec.positions), dtype=torch.long, device=dev)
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
            residual = torch.where(masked, p_target, torch.ones_like(p_target)).prod(dim=1) * feasible.to(torch.float64)

            if qwen_table is None:
                strength = torch.ones((bs,), dtype=torch.float64, device=dev)
                use_coupling = feasible
            else:
                base_w = (gamma * residual) / (1.0 + gamma * residual)
                cbins = (10.0 * base_w).long().clamp(0, 9).cpu().tolist()
                m1s = masked[:, h1_loc].sum(dim=1).cpu().tolist()
                m2s = masked[:, h2_loc].sum(dim=1).cpu().tolist()
                c_list, s_list = [], []
                for m1, m2, cb in zip(m1s, m2s, cbins):
                    cp, st = qwen_table.get((k, m1, m2, cb), (0, 1.0))
                    c_list.append(cp)
                    s_list.append(st)
                use_coupling = torch.tensor(c_list, dtype=torch.bool, device=dev) & feasible
                strength = torch.tensor(s_list, dtype=torch.float64, device=dev)

            w = (gamma * residual * strength) / (1.0 + gamma * residual * strength)
            u_val = torch.rand((bs,), dtype=torch.float64, generator=gen, device=dev).unsqueeze(1)
            base_motif = base[:, motif_pos]
            joint = torch.where(u_val < w.unsqueeze(1), target, base_motif)

            if use_coupling.any():
                res_p = probs[:, motif_pos, :].clone()
                res_p.scatter_(2, target.unsqueeze(2), 0.0)
                empty = res_p.sum(2, keepdim=True) == 0
                res_p = torch.where(empty, torch.ones_like(res_p), res_p)
                alts = torch.multinomial(
                    res_p.reshape(-1, NUM_BASES), num_samples=1, generator=extra
                ).reshape_as(target)
                target_p = w.unsqueeze(1) + (1.0 - w.unsqueeze(1)) * p_target
                coupled = torch.where(u_val < target_p, target, alts)
                joint = torch.where(use_coupling.unsqueeze(1), coupled, joint)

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


def load_qwen_value_table(path: Path) -> dict[tuple[int, int, int, int], tuple[int, float]]:
    """Load frozen Qwen value-only action table -> (coupling_flag, strength_multiplier)."""
    blob = json.loads(path.read_text(encoding="utf-8"))
    action_map = {
        "control": (0, 1.0),
        "coupled": (1, 1.0),
        "slight": (0, 1.15),
        "slight_coupled": (1, 1.15),
        "mild": (0, 1.4),
        "mild_coupled": (1, 1.4),
        "stronger": (0, 2.0),
        "stronger_coupled": (1, 2.0),
    }
    table: dict[tuple[int, int, int, int], tuple[int, float]] = {}
    for row in blob["cells"]:
        if row.get("axis") != "value":
            continue
        act = row["action"]
        if act in action_map:
            table[(int(row["step"]), int(row["left"]), int(row["right"]), int(row["confidence"]))] = action_map[act]
    return table


def summarize(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["hit_rate", "half1_hit_rate", "half2_hit_rate", "full_4mer_jsd", "outside_4mer_jsd", "spanning_4mer_jsd", "fbd", "k562_prob", "diversity"]
    out: dict[str, Any] = {"num_seeds": len(per_seed)}
    for k in keys:
        arr = np.array([r[k] for r in per_seed], dtype=np.float64)
        out[f"{k}_mean"] = float(arr.mean())
        out[f"{k}_std"] = float(arr.std(ddof=1) if len(arr) > 1 else 0.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "base_dfm_20261127_020259.ckpt")
    parser.add_argument("--fbd-checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "fbd_classifier.pt")
    parser.add_argument("--qwen-policy", type=Path, default=HERE / "results" / "advanced" / "qwen" / "policy.json")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results" / "gamma_pareto_v1")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--gammas", type=float, nargs="+", default=[5000.0, 20000.0, 50000.0, 100000.0, 250000.0])
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "pareto_sweep.json"

    t0 = time.perf_counter()
    model, fbd_model, splits, manifest, device = load_experiment_assets(
        checkpoint_path=args.checkpoint,
        raw_dir=REPO_ROOT / "data" / "raw",
        fbd_checkpoint_path=args.fbd_checkpoint,
        device=args.device,
    )
    spec = default_tal1_motif()
    evaluator = FastReferenceEvaluator(splits["test"], spec, fbd_model, device=device)
    print(f"Loaded models + cached chr1 reference (N={len(splits['test'])}) in {time.perf_counter()-t0:.2f}s", flush=True)

    ablation_policy = ExpressionPolicy(
        "1.0 if (m1 > 0 and m2 > 0) else 0.25",
        name="ablation_shared_policy",
        family="hand_written",
    )
    qwen_table = load_qwen_value_table(args.qwen_policy) if args.qwen_policy.exists() else None

    payload: dict[str, Any] = {
        "config": {
            "checkpoint": str(args.checkpoint),
            "split": "test",
            "motif": spec.name,
            "steps": args.steps,
            "samples_per_seed": args.samples,
            "seeds": args.seeds,
            "total_samples_per_config": args.samples * len(args.seeds),
            "gammas": args.gammas,
            "shared_policy_expr": "1.0 if (m1 > 0 and m2 > 0) else 0.25",
        },
        "baselines": {},
        "sweep": {},
        "qwen_transfer": {},
    }

    def save() -> None:
        tmp = out_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_json)

    # 1. Baselines: unguided, overwrite, clamp
    t1 = time.perf_counter()
    ung_per_seed, ow_per_seed = [], []
    for s in args.seeds:
        seqs = sample_unguided(model, args.samples, num_steps=args.steps, batch_size=args.batch_size, device=device, seed=s)
        m_u = evaluator.evaluate(seqs, seed=s)
        m_u["seed"] = s
        ung_per_seed.append(m_u)
        ow_seqs = apply_overwrite(seqs, spec)
        m_o = evaluator.evaluate(ow_seqs, seed=s)
        m_o["seed"] = s
        ow_per_seed.append(m_o)
    payload["baselines"]["unguided"] = {"per_seed": ung_per_seed, "summary": summarize(ung_per_seed)}
    payload["baselines"]["overwrite"] = {"per_seed": ow_per_seed, "summary": summarize(ow_per_seed)}
    print(f"[unguided/overwrite] {time.perf_counter()-t1:.1f}s | ow FBD={payload['baselines']['overwrite']['summary']['fbd_mean']:.3f} span={payload['baselines']['overwrite']['summary']['spanning_4mer_jsd_mean']:.4f}", flush=True)

    t1 = time.perf_counter()
    cl_per_seed = []
    for s in args.seeds:
        seqs = sample_clamp(model, args.samples, spec, num_steps=args.steps, batch_size=args.batch_size, device=device, seed=s)
        m_c = evaluator.evaluate(seqs, seed=s)
        m_c["seed"] = s
        cl_per_seed.append(m_c)
    payload["baselines"]["clamp"] = {"per_seed": cl_per_seed, "summary": summarize(cl_per_seed)}
    print(f"[clamp] {time.perf_counter()-t1:.1f}s | FBD={payload['baselines']['clamp']['summary']['fbd_mean']:.3f} span={payload['baselines']['clamp']['summary']['spanning_4mer_jsd_mean']:.4f}", flush=True)
    save()

    # 2. Multi-method gamma sweep
    methods = ["ind_qi", "ind_qb", "shared_qb", "coupled_qb"]
    for g in args.gammas:
        g_key = str(int(g))
        payload["sweep"][g_key] = {}
        for mname in methods:
            t1 = time.perf_counter()
            per_seed = []
            for s in args.seeds:
                if mname == "ind_qi":
                    seqs = sample_motif_dfm(model, args.samples, spec, num_steps=args.steps, gamma=g, timing="independent", value="independent", batch_size=args.batch_size, device=device, seed=s)
                elif mname == "ind_qb":
                    seqs = sample_motif_dfm(model, args.samples, spec, num_steps=args.steps, gamma=g, timing="independent", value="joint", batch_size=args.batch_size, device=device, seed=s)
                elif mname == "shared_qb":
                    seqs = sample_motif_dfm(model, args.samples, spec, num_steps=args.steps, gamma=g, timing="shared", value="joint", policy=ablation_policy, batch_size=args.batch_size, device=device, seed=s)
                elif mname == "coupled_qb":
                    seqs = sample_coupled_qb(model, args.samples, spec, num_steps=args.steps, gamma=g, batch_size=args.batch_size, device=device, seed=s, qwen_table=None)
                met = evaluator.evaluate(seqs, seed=s)
                met["seed"] = s
                per_seed.append(met)
            summ = summarize(per_seed)
            payload["sweep"][g_key][mname] = {"per_seed": per_seed, "summary": summ}
            save()
            print(
                f"gamma={int(g):6d} {mname:10s} ({time.perf_counter()-t1:4.1f}s) | "
                f"hit={100*summ['hit_rate_mean']:5.2f}±{100*summ['hit_rate_std']:4.2f}% | "
                f"FBD={summ['fbd_mean']:.4f}±{summ['fbd_std']:.4f} | "
                f"span={summ['spanning_4mer_jsd_mean']:.5f} | "
                f"out={summ['outside_4mer_jsd_mean']:.5f} | "
                f"div={summ['diversity_mean']:.5f}",
                flush=True,
            )

    # 3. Frozen Qwen value-only transfer check at gamma=20000 and gamma=50000
    if qwen_table is not None:
        for g in (20000.0, 50000.0):
            t1 = time.perf_counter()
            per_seed = []
            for s in args.seeds:
                seqs = sample_coupled_qb(model, args.samples, spec, num_steps=args.steps, gamma=g, batch_size=args.batch_size, device=device, seed=s, qwen_table=qwen_table)
                met = evaluator.evaluate(seqs, seed=s)
                met["seed"] = s
                per_seed.append(met)
            summ = summarize(per_seed)
            payload["qwen_transfer"][str(int(g))] = {"per_seed": per_seed, "summary": summ}
            save()
            print(
                f"gamma={int(g):6d} {'qwen_value':10s} ({time.perf_counter()-t1:4.1f}s) | "
                f"hit={100*summ['hit_rate_mean']:5.2f}±{100*summ['hit_rate_std']:4.2f}% | "
                f"FBD={summ['fbd_mean']:.4f}±{summ['fbd_std']:.4f} | "
                f"span={summ['spanning_4mer_jsd_mean']:.5f} | "
                f"div={summ['diversity_mean']:.5f}",
                flush=True,
            )

    print(f"\nDone in {time.perf_counter()-t0:.1f}s. Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
