"""Plot the 3-checkpoint, N=1,024 gamma Pareto frontier matched to Tables 4 & 5.

Reads ``results/gamma_pareto_matched/pareto_sweep_K{steps}.json`` produced by
``scripts/run_gamma_pareto_matched.py`` and outputs:
  - ``results/figures/fig5_gamma_pareto_K{steps}.pdf``
  - ``results/figures/fig5_gamma_pareto_K{steps}.png``

Also prints a clean markdown table of all sweep points for direct paper insertion.

Usage:
    python scripts/plot_gamma_pareto_matched.py \
        --input results/gamma_pareto_matched/pareto_sweep_K16.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
        "legend.fontsize": 7.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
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
    "gray": "#555555",
    "black": "#111111",
}


def plot_pareto(input_json: Path, out_dir: Path, shared_key: str) -> None:
    data = json.loads(input_json.read_text(encoding="utf-8"))
    cfg = data["config"]
    steps = int(cfg["steps"])
    gammas = [str(int(g)) for g in cfg["gammas"]]
    agg = data["aggregated"]
    base = agg["baselines"]
    sw = agg["sweep"]

    shared_label = (
        r"Shared timing + $Q_B$ (LLM+ex.)"
        if shared_key == "llm_excerpts"
        else r"Shared timing + joint $Q_B$"
    )
    method_styles = [
        ("ind_qi", r"Ind. guidance ($Q_i$)", COLORS["gray"], "o", "--", 1.5, 5.0),
        (shared_key, shared_label, COLORS["vermilion"], "^", "-.", 1.6, 5.4),
        ("ind_qb", r"Ind. timing + joint $Q_B$ ($\rho=0$)", COLORS["green"], "s", ":", 1.6, 4.8),
        ("coupled_qb", r"Ind. timing + coupled $Q_B$", COLORS["blue"], "D", "-", 2.1, 5.5),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1))

    ow_h = 100.0 * base["overwrite"]["hit_rate_mean"]
    ow_s = base["overwrite"]["spanning_4mer_jsd_mean"]
    ow_f = base["overwrite"]["fbd_mean"]
    cl_f = base["clamp"]["fbd_mean"]

    for mkey, mlbl, mcol, mk, ls, lw, ms in method_styles:
        hits = np.array([100.0 * sw[g][mkey]["hit_rate_mean"] for g in gammas])
        spans = np.array([sw[g][mkey]["spanning_4mer_jsd_mean"] for g in gammas])
        fbds = np.array([sw[g][mkey]["fbd_mean"] for g in gammas])
        fbd_stds = np.array([sw[g][mkey]["fbd_std"] for g in gammas])

        ax1.plot(hits, spans, color=mcol, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, label=mlbl, zorder=3)
        ax2.plot(hits, fbds, color=mcol, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, label=mlbl, zorder=3)
        if np.any(fbd_stds > 0):
            ax2.fill_between(hits, fbds - fbd_stds, fbds + fbd_stds, color=mcol, alpha=0.10, zorder=2)

    # Panel (a): Overwrite reference + gamma landmarks along coupled_qb
    ax1.scatter([ow_h], [ow_s], color=COLORS["black"], marker="X", s=68, zorder=5, label="Overwrite (100% hit)")
    ax1.annotate(
        "Overwrite\n(100%)",
        (ow_h, ow_s),
        textcoords="offset points",
        xytext=(-46, -2),
        va="center",
        fontsize=6.9,
        color=COLORS["black"],
        fontweight="bold",
    )

    c_hits = [100.0 * sw[g]["coupled_qb"]["hit_rate_mean"] for g in gammas]
    c_spans = [sw[g]["coupled_qb"]["spanning_4mer_jsd_mean"] for g in gammas]
    c_fbds = [sw[g]["coupled_qb"]["fbd_mean"] for g in gammas]

    for idx, txt, off in [(0, r"$\gamma=5\mathrm{k}$", (6, -11)), (1, r"$\gamma=20\mathrm{k}$", (7, -11)), (len(gammas) - 1, r"$\gamma=250\mathrm{k}$", (-10, -16))]:
        if idx < len(gammas):
            ax1.annotate(txt, (c_hits[idx], c_spans[idx]), textcoords="offset points", xytext=off, fontsize=6.9, color=COLORS["blue"])

    ax1.text(
        18, 0.105,
        "All methods collapse onto\none local 4-mer curve",
        fontsize=7.0,
        color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.94),
    )
    ax1.set_xlabel(r"Exact motif hit rate (%) $\uparrow$")
    ax1.set_ylabel(r"Spanning 4-mer JSD (bits) $\downarrow$")
    ax1.set_title("(a) Local 4-mer shift is prevalence-driven")
    ax1.set_xlim(14, 106)
    ax1.set_ylim(0.005, 0.128)

    # Panel (b): Overwrite FBD line + adaptive y-limits
    all_fbds = [sw[g][m[0]]["fbd_mean"] + sw[g][m[0]]["fbd_std"] for g in gammas for m in method_styles]
    y_min = max(0.0, min(min(sw[g][m[0]]["fbd_mean"] for g in gammas for m in method_styles), ow_f) - 0.06)
    y_max = max(max(all_fbds), ow_f) + 0.08

    ax2.axhline(ow_f, color=COLORS["orange"], linestyle="--", linewidth=1.35, zorder=2)
    ax2.text(
        17, ow_f + 0.015,
        f"Overwrite FBD ({ow_f:.3f})",
        fontsize=6.9,
        color="#B87300",
        fontweight="bold",
    )

    for idx, txt, off in [(1, r"$\gamma=20\mathrm{k}$", (0, -14)), (2, r"$\gamma=50\mathrm{k}$", (8, -11)), (len(gammas) - 1, r"$\gamma=250\mathrm{k}$", (-6, -15))]:
        if idx < len(gammas):
            ax2.annotate(txt, (c_hits[idx], c_fbds[idx]), textcoords="offset points", xytext=off, fontsize=6.8, color=COLORS["blue"], ha="center" if idx == 1 else "left")

    ax2.set_xlabel(r"Exact motif hit rate (%) $\uparrow$")
    ax2.set_ylabel(r"Global FBD $\downarrow$ (3-denoiser mean $\pm$ std)")
    ax2.set_title(f"(b) Global fidelity at $K={steps}$ (clamp = {cl_f:.2f})")
    ax2.set_xlim(14, 106)
    ax2.set_ylim(y_min, y_max)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3,
        frameon=True, framealpha=0.96, fontsize=7.0, columnspacing=1.0, handletextpad=0.45,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=1.8)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"fig5_gamma_pareto_K{steps}"
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {out_dir / (stem + '.pdf')} and .png")

    # Print markdown table for easy verification against Table 4 / Table 5
    print(f"\n### Gamma Pareto Summary (K={steps}, {cfg['total_samples_all_ckpts']} seqs/config)\n")
    print(f"- **Overwrite**: Hit = 100.0%, Span JS = {ow_s:.4f}, FBD = {ow_f:.3f} +/- {base['overwrite']['fbd_std']:.3f}")
    print(f"- **Clamp**: Hit = 100.0%, Span JS = {base['clamp']['spanning_4mer_jsd_mean']:.4f}, FBD = {cl_f:.3f} +/- {base['clamp']['fbd_std']:.3f}\n")
    print("| Gamma | Method | Hit (%) | Span JS | FBD (mean +/- std) | Div |")
    print("|---:|---|---:|---:|---:|---:|")
    for g in gammas:
        for mkey, _, _, _, _, _, _ in method_styles:
            s = sw[g][mkey]
            print(
                f"| {int(g):,} | `{mkey}` | {100*s['hit_rate_mean']:.1f} +/- {100*s['hit_rate_std']:.1f} | "
                f"{s['spanning_4mer_jsd_mean']:.4f} | {s['fbd_mean']:.3f} +/- {s['fbd_std']:.3f} | {s['diversity_mean']:.4f} |"
            )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "results" / "gamma_pareto_matched" / "pareto_sweep_K16.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results" / "figures",
    )
    parser.add_argument(
        "--shared-key",
        choices=("llm_excerpts", "shared_qb"),
        default="llm_excerpts",
        help="Which shared-timing method to plot (default: llm_excerpts, matching Table 4/5).",
    )
    args = parser.parse_args()
    plot_pareto(args.input, args.out_dir, args.shared_key)


if __name__ == "__main__":
    main()
