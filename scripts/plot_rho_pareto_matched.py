"""Plot the high-precision, multi-checkpoint rho Pareto frontier for fig3_policy_pareto.

Reads ``results/rho_pareto_matched/rho_sweep_{split}_K{steps}_g{gamma}.json``
produced by ``scripts/run_rho_pareto_matched.py`` and outputs:
  - ``results/figures/fig3_policy_pareto.pdf`` (or custom ``--stem``)
  - ``results/figures/fig3_policy_pareto.png``

Produces a two-panel publication-quality figure:
  (a) Hit-FBD Pareto plane: connected constant-rho curve (color-coded by rho)
      with +/-1 std error band, Overwrite FBD reference, Ind. (Q_i) baseline,
      and high-precision dynamic policy winners (plus optional faint background
      scatter of all 40 validation candidates).
  (b) Explicit rho in [0, 1] dual-axis profile: Hit Rate (%) and Global FBD
      directly as functions of rho, with vertical markers at each dynamic
      policy's realized effective rho.

Usage:
    python scripts/plot_rho_pareto_matched.py \
        --input results/rho_pareto_matched/rho_sweep_val_K32_g20000.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.8,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#555555",
    "black": "#111111",
}

DYNAMIC_STYLES = {
    "hand_written": ("Hand-written", COLORS["green"], "s"),
    "searched": ("Simple search", COLORS["orange"], "D"),
    "llm_with_excerpts": ("LLM (+exc.)", COLORS["vermilion"], "^"),
    "llm_no_excerpts": ("LLM (no exc.)", COLORS["purple"], "v"),
}


def _std_key(summary: dict[str, Any], metric: str) -> float:
    """Use cross-checkpoint std when >1 checkpoint, else mean within-checkpoint std."""
    if summary.get("num_checkpoints", 1) > 1:
        return float(summary.get(f"{metric}_std", 0.0))
    return float(summary.get(f"{metric}_within_std_mean", summary.get(f"{metric}_std", 0.0)))


def _rho_key(rho: float) -> str:
    return f"{rho:.2f}"


def plot_rho_pareto(
    input_json: Path,
    out_dir: Path,
    stem: str,
    policy_selection_json: Path | None = None,
) -> None:
    data = json.loads(input_json.read_text(encoding="utf-8"))
    cfg = data["config"]
    steps = int(cfg["steps"])
    gamma = float(cfg["gamma"])
    split = cfg.get("split", "val")
    rhos = [float(r) for r in cfg["rhos"]]
    n_ckpts = len(cfg["checkpoints"])

    agg = data["aggregated"]
    base = agg["baselines"]
    sw = agg["rho_sweep"]
    dyn = agg.get("dynamic_policies", {})

    r_arr = np.array(rhos, dtype=np.float64)
    hits = np.array([100.0 * sw[_rho_key(r)]["hit_rate_mean"] for r in rhos])
    hit_stds = np.array([100.0 * _std_key(sw[_rho_key(r)], "hit_rate") for r in rhos])
    fbds = np.array([sw[_rho_key(r)]["fbd_mean"] for r in rhos])
    fbd_stds = np.array([_std_key(sw[_rho_key(r)], "fbd") for r in rhos])

    ow_fbd = float(base["overwrite"]["fbd_mean"])
    ind_hit = 100.0 * float(base["ind_qi"]["hit_rate_mean"])
    ind_hit_std = 100.0 * _std_key(base["ind_qi"], "hit_rate")
    ind_fbd = float(base["ind_qi"]["fbd_mean"])
    ind_fbd_std = _std_key(base["ind_qi"], "fbd")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.15))

    # ------------------------------------------------------------------
    # Panel (a): Hit-FBD Pareto Plane
    # ------------------------------------------------------------------
    ax1.spines["right"].set_visible(False)

    # Optional faint background scatter of all 40 val candidates
    if policy_selection_json is not None and policy_selection_json.exists():
        pol_blob = json.loads(policy_selection_json.read_text(encoding="utf-8"))
        bg_hits, bg_fbds = [], []
        for fam, cands in pol_blob.get("candidates", {}).items():
            if fam == "constant":
                continue
            for c in cands:
                bg_hits.append(100.0 * c["summary"]["hit_rate_mean"])
                bg_fbds.append(c["summary"]["fbd_mean"])
        if bg_hits:
            ax1.scatter(
                bg_hits, bg_fbds,
                color="#BBBBBB", s=14, alpha=0.35, zorder=1,
                label="All val candidates (40)",
            )

    # Overwrite FBD horizontal line
    ax1.axhline(
        ow_fbd, color=COLORS["black"], linestyle="--", linewidth=1.15, zorder=2,
        label=f"Overwrite FBD ({ow_fbd:.3f})",
    )

    # Constant-rho connected Pareto curve + shaded FBD band (sorted by hit for fill_between)
    ax1.plot(
        hits, fbds,
        color=COLORS["blue"], linewidth=1.8, alpha=0.85, zorder=3,
        label=r"Constant $\rho \in [0, 1]$",
    )
    if np.any(fbd_stds > 0):
        order = np.argsort(hits)
        ax1.fill_between(
            hits[order],
            fbds[order] - fbd_stds[order],
            fbds[order] + fbd_stds[order],
            color=COLORS["blue"], alpha=0.12, zorder=2,
        )

    sc = ax1.scatter(
        hits, fbds,
        c=r_arr, cmap="viridis", vmin=0.0, vmax=1.0,
        s=34, edgecolor="black", linewidth=0.5, zorder=4,
    )

    # Annotate key rho landmarks along the curve
    landmark_targets = [0.0, 0.5, 0.85, 1.0]
    for target_r in landmark_targets:
        idx = int(np.argmin(np.abs(r_arr - target_r)))
        if abs(r_arr[idx] - target_r) <= 0.06:
            offset = (5, 5) if target_r in (0.0, 0.5) else (-24, -12)
            ax1.annotate(
                rf"$\rho={r_arr[idx]:g}$",
                (hits[idx], fbds[idx]),
                textcoords="offset points",
                xytext=offset,
                fontsize=6.7,
                color=COLORS["black"],
                fontweight="bold" if target_r in (0.0, 0.85) else "normal",
            )

    # Ind. (Q_i) baseline
    ax1.errorbar(
        [ind_hit], [ind_fbd], xerr=[ind_hit_std], yerr=[ind_fbd_std],
        fmt="o", color=COLORS["gray"], markersize=5.8, capsize=2.2,
        markeredgecolor="black", markeredgewidth=0.6, linewidth=1.0, zorder=5,
        label=r"Ind. ($Q_i$)",
    )

    # Dynamic policy winners
    for fam, (lbl, col, mk) in DYNAMIC_STYLES.items():
        if fam not in dyn:
            continue
        s = dyn[fam]
        ax1.scatter(
            [100.0 * s["hit_rate_mean"]],
            [s["fbd_mean"]],
            color=col, marker=mk, s=56, edgecolor="black", linewidth=0.75,
            zorder=6, label=lbl,
        )

    cbar = fig.colorbar(sc, ax=ax1, pad=0.02, fraction=0.046)
    cbar.set_label(r"$\rho$", fontsize=7.8)
    cbar.ax.tick_params(labelsize=6.8)

    ax1.set_xlabel(r"Motif hit rate (%) $\uparrow$")
    ax1.set_ylabel(r"Global FBD $\downarrow$")
    split_lbl = "chr2 val" if split == "val" else "chr1 test"
    gamma_k = int(round(gamma / 1000))
    ax1.set_title(rf"(a) Hit--FBD Pareto ({split_lbl}, $K={steps}, \gamma={gamma_k}\mathrm{{k}}$)")

    # ------------------------------------------------------------------
    # Panel (b): Explicit rho in [0, 1] Dual-Axis Profile
    # ------------------------------------------------------------------
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)

    l1 = ax2.plot(
        r_arr, hits,
        color=COLORS["blue"], marker="o", markersize=4.0, linewidth=1.7,
        label=r"Hit rate (%) $\uparrow$", zorder=4,
    )
    if np.any(hit_stds > 0):
        ax2.fill_between(
            r_arr, hits - hit_stds, hits + hit_stds,
            color=COLORS["blue"], alpha=0.14, zorder=2,
        )

    l2 = ax2_r.plot(
        r_arr, fbds,
        color=COLORS["vermilion"], marker="s", markersize=4.0, linewidth=1.7,
        linestyle="-", label=r"Global FBD $\downarrow$", zorder=4,
    )
    if np.any(fbd_stds > 0):
        ax2_r.fill_between(
            r_arr, fbds - fbd_stds, fbds + fbd_stds,
            color=COLORS["vermilion"], alpha=0.14, zorder=2,
        )

    l3 = ax2_r.axhline(
        ow_fbd, color=COLORS["black"], linestyle="--", linewidth=1.1,
        label=f"Overwrite FBD ({ow_fbd:.3f})", zorder=3,
    )

    # Mark each dynamic policy's realized effective rho along the x-axis
    for fam, (lbl, col, _mk) in DYNAMIC_STYLES.items():
        if fam not in dyn:
            continue
        eff_r = float(dyn[fam].get("mean_rho_effective_mean", -1.0))
        if 0.0 <= eff_r <= 1.0:
            ax2.axvline(eff_r, color=col, linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)

    ax2.set_xlabel(r"Shared-reveal coupling $\rho$")
    ax2.set_ylabel(r"Motif hit rate (%) $\uparrow$", color=COLORS["blue"])
    ax2.tick_params(axis="y", labelcolor=COLORS["blue"])
    ax2_r.set_ylabel(r"Global FBD $\downarrow$", color=COLORS["vermilion"])
    ax2_r.tick_params(axis="y", labelcolor=COLORS["vermilion"])
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_title(rf"(b) Trade-off vs. $\rho$ ({n_ckpts} denoisers)")

    # Combined legend for panel (b)
    lines_b = l1 + l2 + [l3]
    labels_b = [ln.get_label() for ln in lines_b]
    ax2.legend(lines_b, labels_b, loc="lower left", frameon=True, framealpha=0.94, fontsize=6.8)

    # Top shared legend for panel (a)
    h1, lb1 = ax1.get_legend_handles_labels()
    fig.legend(
        h1, lb1,
        loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4,
        frameon=True, framealpha=0.96, fontsize=6.8, columnspacing=0.9, handletextpad=0.4,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {out_dir / (stem + '.pdf')} and .png")

    # Print markdown table for paper insertion
    print(
        f"\n### Rho Pareto Summary (split={split}, K={steps}, gamma={int(gamma):,}, "
        f"{cfg['total_samples_all_ckpts']:,} seqs/config)\n"
    )
    print("| Method / rho | Hit (%) | FBD | Span 4-mer JS | Out 4-mer JS | Div | Eff. rho |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for bname, blbl in (("overwrite", "Overwrite"), ("ind_qi", "Ind. ($Q_i$)")):
        s = base[bname]
        print(
            f"| {blbl} | {100*s['hit_rate_mean']:.2f} +/- {100*_std_key(s, 'hit_rate'):.2f} | "
            f"{s['fbd_mean']:.3f} +/- {_std_key(s, 'fbd'):.3f} | "
            f"{s['spanning_4mer_jsd_mean']:.4f} | {s['outside_4mer_jsd_mean']:.4f} | "
            f"{s['diversity_mean']:.4f} | -- |"
        )
    for r in rhos:
        rk = _rho_key(r)
        s = sw[rk]
        print(
            f"| `rho={rk}` | {100*s['hit_rate_mean']:.2f} +/- {100*_std_key(s, 'hit_rate'):.2f} | "
            f"{s['fbd_mean']:.3f} +/- {_std_key(s, 'fbd'):.3f} | "
            f"{s['spanning_4mer_jsd_mean']:.4f} | {s['outside_4mer_jsd_mean']:.4f} | "
            f"{s['diversity_mean']:.4f} | {s['mean_rho_effective_mean']:.2f} |"
        )
    for fam, (lbl, _, _) in DYNAMIC_STYLES.items():
        if fam not in dyn:
            continue
        s = dyn[fam]
        print(
            f"| {lbl} | {100*s['hit_rate_mean']:.2f} +/- {100*_std_key(s, 'hit_rate'):.2f} | "
            f"{s['fbd_mean']:.3f} +/- {_std_key(s, 'fbd'):.3f} | "
            f"{s['spanning_4mer_jsd_mean']:.4f} | {s['outside_4mer_jsd_mean']:.4f} | "
            f"{s['diversity_mean']:.4f} | {s['mean_rho_effective_mean']:.2f} |"
        )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "results" / "rho_pareto_matched" / "rho_sweep_val_K32_g20000.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results" / "figures",
    )
    parser.add_argument(
        "--stem",
        type=str,
        default="fig3_policy_pareto",
        help="Output figure filename stem (default: fig3_policy_pareto).",
    )
    parser.add_argument(
        "--policy-selection-json",
        type=Path,
        default=None,
        help="Optional policy_selection_full.json to overlay all 40 val candidates in background.",
    )
    args = parser.parse_args()
    plot_rho_pareto(args.input, args.out_dir, args.stem, args.policy_selection_json)


if __name__ == "__main__":
    main()
