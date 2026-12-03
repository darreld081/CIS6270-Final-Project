"""Generate publication-quality ICML figures (PDF + PNG) and LaTeX tables.

Reads saved JSON experiment outputs from ``results/`` (reproducible without GPU)
and writes:
- ``results/figures/fig1_gamma_tradeoff.{pdf,png}``
- ``results/figures/fig2_ablation_2x2.{pdf,png}``
- ``results/figures/fig3_policy_pareto.{pdf,png}``
- ``results/figures/fig4_test_generalization.{pdf,png}``
- ``results/tables.tex``

Usage:
    python scripts/make_figures_and_tables.py --results-dir results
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

# Publication-quality ICML typography & colorblind-safe palette (Okabe-Ito)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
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
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig1_gamma_tradeoff(results_dir: Path, fig_dir: Path) -> None:
    """Pilot gamma sweep (val chr2, K=128): Hit Rate and U-shaped FBD curve."""
    low = _load_json(results_dir / "val_gamma_sweep" / "gamma_sweep.json")["results"]
    high = _load_json(results_dir / "val_gamma_sweep_high" / "gamma_sweep.json")["results"]
    ab_k128 = _load_json(results_dir / "val_ablation" / "baselines_and_ablation.json")["results"]

    merged = {}
    for blob in (low, high):
        for k, v in blob.items():
            if k.startswith("ind_gamma_"):
                g = float(k.replace("ind_gamma_", ""))
                merged[g] = v["summary"]

    gammas = sorted(merged.keys())
    hits = [100.0 * merged[g]["hit_rate_mean"] for g in gammas]
    hit_stds = [100.0 * merged[g]["hit_rate_std"] for g in gammas]
    fbds = [merged[g]["fbd_mean"] for g in gammas]
    fbd_stds = [merged[g]["fbd_std"] for g in gammas]

    ung_fbd = low["unguided"]["summary"]["fbd_mean"]
    ow_fbd = ab_k128["overwrite"]["summary"]["fbd_mean"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.55))

    ax1.errorbar(
        gammas,
        hits,
        yerr=hit_stds,
        marker="o",
        color=COLORS["blue"],
        linewidth=1.6,
        markersize=4.5,
        capsize=2.5,
        label="Ind. guidance ($Q_i$)",
    )
    ax1.axvline(20000, color=COLORS["vermilion"], linestyle=":", linewidth=1.2, label=r"Chosen $\gamma=2\times10^4$")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"Guidance strength $\gamma$ (log scale)")
    ax1.set_ylabel("Motif hit rate (%) $\\uparrow$")
    ax1.set_title("(a) Motif completion vs. $\\gamma$")
    ax1.set_ylim(-3, 102)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    ax2.errorbar(
        gammas,
        fbds,
        yerr=fbd_stds,
        marker="s",
        color=COLORS["green"],
        linewidth=1.6,
        markersize=4.5,
        capsize=2.5,
        label="Ind. guidance ($Q_i$)",
    )
    ax2.axhline(ung_fbd, color=COLORS["gray"], linestyle="--", linewidth=1.1, label=f"Unguided ({ung_fbd:.2f})")
    ax2.axhline(ow_fbd, color=COLORS["orange"], linestyle="-.", linewidth=1.2, label=f"Overwrite ({ow_fbd:.2f})")
    ax2.axvline(20000, color=COLORS["vermilion"], linestyle=":", linewidth=1.2)
    ax2.scatter([20000], [merged[20000.0]["fbd_mean"]], color=COLORS["vermilion"], s=45, zorder=5)
    ax2.set_xscale("log")
    ax2.set_xlabel(r"Guidance strength $\gamma$ (log scale)")
    ax2.set_ylabel("FBD $\\downarrow$")
    ax2.set_title("(b) Distributional fidelity (FBD) vs. $\\gamma$")
    ax2.set_ylim(0.10, 0.98)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_gamma_tradeoff")


def make_fig2_ablation_2x2(results_dir: Path, fig_dir: Path) -> None:
    """Controlled 2x2 timing-by-value ablation at K=16 and K=32 (val chr2, gamma=20000)."""
    k16 = _load_json(results_dir / "val_ablation_K16" / "baselines_and_ablation.json")["results"]
    k32 = _load_json(results_dir / "val_ablation_K32" / "baselines_and_ablation.json")["results"]

    keys = ["ind_qi", "ind_qb", "shared_qi", "shared_qb"]
    labels = [
        "Ind.\n$Q_i$",
        "Ind.\njoint $Q_B$",
        "Shared\n$Q_i$",
        "Shared\njoint $Q_B$",
    ]

    x = np.arange(len(keys))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7))

    # (a) Hit rate
    h16 = [100.0 * k16[k]["summary"]["hit_rate_mean"] for k in keys]
    h16_s = [100.0 * k16[k]["summary"]["hit_rate_std"] for k in keys]
    h32 = [100.0 * k32[k]["summary"]["hit_rate_mean"] for k in keys]
    h32_s = [100.0 * k32[k]["summary"]["hit_rate_std"] for k in keys]

    ax1.bar(x - width / 2, h16, width, yerr=h16_s, capsize=2.5, color=COLORS["sky"], edgecolor="black", linewidth=0.5, label="$K=16$ (1.9 ms/seq)")
    ax1.bar(x + width / 2, h32, width, yerr=h32_s, capsize=2.5, color=COLORS["blue"], edgecolor="black", linewidth=0.5, label="$K=32$ (3.8 ms/seq)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Motif hit rate (%) $\\uparrow$")
    ax1.set_title("(a) Timing $\\times$ value ablation: Hit rate")
    ax1.set_ylim(0, 68)
    ax1.legend(loc="upper right", frameon=True)

    # (b) FBD
    f16 = [k16[k]["summary"]["fbd_mean"] for k in keys]
    f16_s = [k16[k]["summary"]["fbd_std"] for k in keys]
    f32 = [k32[k]["summary"]["fbd_mean"] for k in keys]
    f32_s = [k32[k]["summary"]["fbd_std"] for k in keys]

    ax2.bar(x - width / 2, f16, width, yerr=f16_s, capsize=2.5, color=COLORS["orange"], edgecolor="black", linewidth=0.5, label="$K=16$")
    ax2.bar(x + width / 2, f32, width, yerr=f32_s, capsize=2.5, color=COLORS["green"], edgecolor="black", linewidth=0.5, label="$K=32$")
    ax2.axhline(k32["overwrite"]["summary"]["fbd_mean"], color=COLORS["vermilion"], linestyle="--", linewidth=1.1, label="Overwrite ($K=32$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("FBD $\\downarrow$")
    ax2.set_title("(b) Timing $\\times$ value ablation: FBD")
    ax2.set_ylim(0, 0.85)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_ablation_2x2")


def make_fig3_policy_pareto(results_dir: Path, fig_dir: Path) -> None:
    """Equal-budget validation winners across policy families (bar chart: Hit Rate & FBD, chr2 val, K=32)."""
    pol_data = _load_json(results_dir / "val_policy_selection" / "policy_selection_full.json")
    ab_k32 = _load_json(results_dir / "val_ablation_K32" / "baselines_and_ablation.json")["results"]

    entries = [
        ("Ind.\n($Q_i$)", ab_k32["ind_qi"]["summary"], COLORS["gray"]),
        ("Const.\n($\\rho=0$)", pol_data["selections"]["constant"]["winner"]["summary"], COLORS["blue"]),
        ("Hand-\nwritten", pol_data["selections"]["hand_written"]["winner"]["summary"], COLORS["green"]),
        ("Simple\nsearch", pol_data["selections"]["searched"]["winner"]["summary"], COLORS["orange"]),
        ("LLM\n(+exc.)", pol_data["selections"]["llm_with_excerpts"]["winner"]["summary"], COLORS["vermilion"]),
        ("LLM\n(no exc.)", pol_data["selections"]["llm_no_excerpts"]["winner"]["summary"], COLORS["purple"]),
    ]

    labels = [e[0] for e in entries]
    colors = [e[2] for e in entries]
    hits = [100.0 * e[1]["hit_rate_mean"] for e in entries]
    hit_stds = [100.0 * e[1]["hit_rate_std"] for e in entries]
    fbds = [e[1]["fbd_mean"] for e in entries]
    fbd_stds = [e[1]["fbd_std"] for e in entries]

    x = np.arange(len(entries))
    width = 0.62

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85))

    # (a) Exact Motif Hit Rate
    ax1.axhline(hits[0], color=COLORS["gray"], linestyle="--", linewidth=1.0, alpha=0.8, zorder=1)
    ax1.bar(
        x, hits, width, yerr=hit_stds, capsize=2.6,
        color=colors, edgecolor="black", linewidth=0.55, zorder=3,
    )
    for xi, h, hs in zip(x, hits, hit_stds):
        ax1.text(
            xi, h + hs + 0.35, f"{h:.1f}%",
            ha="center", va="bottom", fontsize=7.2,
            fontweight="bold" if xi in (1, 4) else "normal",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Motif hit rate (%) $\\uparrow$")
    ax1.set_title("(a) Validation winner hit rate (8/family)")
    ax1.set_ylim(44, 57.8)

    # (b) Global Distributional Fidelity (FBD)
    ow_fbd = ab_k32["overwrite"]["summary"]["fbd_mean"]
    ax2.axhline(ow_fbd, color="black", linestyle="--", linewidth=1.15, zorder=4, label=f"Overwrite FBD ({ow_fbd:.2f})")
    ax2.bar(
        x, fbds, width, yerr=fbd_stds, capsize=2.6,
        color=colors, edgecolor="black", linewidth=0.55, zorder=3,
    )
    for xi, f, fs in zip(x, fbds, fbd_stds):
        ax2.text(
            xi, f + fs + 0.012, f"{f:.2f}",
            ha="center", va="bottom", fontsize=7.2,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.3)
    ax2.set_ylabel("FBD $\\downarrow$ (lower is better)")
    ax2.set_title("(b) Validation winner FBD ($K=32, \\gamma=2\\times 10^4$)")
    ax2.set_ylim(0.0, 0.50)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.2)

    fig.tight_layout(w_pad=1.6)
    _save_fig(fig, fig_dir, "fig3_policy_pareto")


def make_fig4_test_generalization(results_dir: Path, fig_dir: Path) -> None:
    """Held-out chr1 test confirmation: multi-seed denoisers & held-out motifs."""
    final = _load_json(results_dir / "final_test_eval" / "final_results.json")["results"]
    ckpts = list(final["checkpoints"].values())

    methods = [
        ("independent_guidance", "Ind. ($Q_i$)", COLORS["gray"]),
        ("joint_constant", "Joint\n(const)", COLORS["blue"]),
        ("joint_searched", "Joint\n(search)", COLORS["orange"]),
        ("joint_llm_with_excerpts", "Joint\n(LLM+ex)", COLORS["vermilion"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.75))

    # (a) Multi-seed denoiser consistency at K=32 and K=16
    x = np.arange(len(methods))
    width = 0.36
    m32, s32, m16, s16 = [], [], [], []
    pts32, pts16 = [], []
    for key, _, _ in methods:
        v32 = [100.0 * c["primary"][key]["summary"]["hit_rate_mean"] for c in ckpts]
        v16 = [100.0 * c["second_budget_K16"][key]["summary"]["hit_rate_mean"] for c in ckpts]
        m32.append(float(np.mean(v32)))
        s32.append(float(np.std(v32, ddof=1)))
        m16.append(float(np.mean(v16)))
        s16.append(float(np.std(v16, ddof=1)))
        pts32.append(v32)
        pts16.append(v16)

    ax1.bar(x - width / 2, m16, width, yerr=s16, capsize=2.5, color=COLORS["sky"], edgecolor="black", linewidth=0.5, label="$K=16$ (3 denoisers)")
    ax1.bar(x + width / 2, m32, width, yerr=s32, capsize=2.5, color=COLORS["blue"], edgecolor="black", linewidth=0.5, label="$K=32$ (3 denoisers)")
    for i in range(len(methods)):
        ax1.scatter([x[i] - width / 2] * len(pts16[i]), pts16[i], color="black", s=12, zorder=5)
        ax1.scatter([x[i] + width / 2] * len(pts32[i]), pts32[i], color="black", s=12, zorder=5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in methods])
    ax1.set_ylabel("Held-out chr1 hit rate (%) $\\uparrow$")
    ax1.set_title("(a) Multi-denoiser confirmation (3 seeds)")
    ax1.set_ylim(40, 58)
    ax1.legend(loc="lower right", frameon=True)

    # (b) Held-out motif placements & spacers on ckpt_0, K=32
    held_out = ckpts[0]["held_out_motifs"]
    motif_order = [
        ("CTG_9_GATA@40", "Start 40\n(sp=9)"),
        ("CTG_9_GATA@144", "Start 144\n(sp=9)"),
        ("CTG_6_GATA@93", "Spacer 6\n(s=93)"),
        ("CTG_12_GATA@90", "Spacer 12\n(s=90)"),
    ]
    xm = np.arange(len(motif_order))
    w2 = 0.25
    compare_keys = [
        ("independent_guidance", "Ind. ($Q_i$)", COLORS["gray"]),
        ("joint_constant", "Joint (const)", COLORS["blue"]),
        ("joint_llm_with_excerpts", "Joint (LLM+ex)", COLORS["vermilion"]),
    ]
    for offset_idx, (mkey, mlabel, mcol) in enumerate(compare_keys):
        vals = [100.0 * held_out[mk][mkey]["summary"]["hit_rate_mean"] for mk, _ in motif_order]
        errs = [100.0 * held_out[mk][mkey]["summary"]["hit_rate_std"] for mk, _ in motif_order]
        ax2.bar(
            xm + (offset_idx - 1) * w2,
            vals,
            w2,
            yerr=errs,
            capsize=2.0,
            color=mcol,
            edgecolor="black",
            linewidth=0.5,
            label=mlabel,
        )

    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, lbl in motif_order])
    ax2.set_ylabel("Held-out chr1 hit rate (%) $\\uparrow$")
    ax2.set_title("(b) Held-out placements & spacers ($K=32$)")
    ax2.set_ylim(42, 57)
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_test_generalization")


def _agg_across_ckpts(ckpts: list[dict], section: str, method: str) -> dict[str, tuple[float, float]]:
    """Aggregate mean and std across separately trained denoiser checkpoints."""
    summaries = [c[section][method]["summary"] for c in ckpts]

    def ms(vals: list[float]) -> tuple[float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)

    return {
        "hit": ms([100.0 * s["hit_rate_mean"] for s in summaries]),
        "full_js": ms([s["full_kmer_jsd_mean"]["4"] for s in summaries]),
        "out_js": ms([s["outside_kmer_jsd_mean"]["4"] for s in summaries]),
        "span_js": ms([s["spanning_kmer_jsd_mean"]["4"] for s in summaries]),
        "fbd": ms([s["fbd_mean"] for s in summaries]),
        "k562": ms([s["k562_prob_mean"] for s in summaries]),
        "div": ms([s["diversity_mean"] for s in summaries]),
        "ms": ms([s["ms_per_seq_mean"] for s in summaries]),
    }


def make_latex_tables(results_dir: Path, out_path: Path) -> None:
    """Write ready-to-paste booktabs LaTeX tables from saved JSON logs."""
    final = _load_json(results_dir / "final_test_eval" / "final_results.json")["results"]
    ckpts = list(final["checkpoints"].values())
    ab_k32 = _load_json(results_dir / "val_ablation_K32" / "baselines_and_ablation.json")["results"]
    ab_k16 = _load_json(results_dir / "val_ablation_K16" / "baselines_and_ablation.json")["results"]

    method_rows = [
        ("unguided", "Unguided DFM"),
        ("independent_guidance", "Independent motif guidance ($Q_i$)"),
        ("overwrite", "Post-generation overwrite"),
        ("clamp", "Hard motif clamp"),
        ("joint_constant", "Joint jumps, constant rule"),
        ("joint_hand_written", "Joint jumps, hand-written rule"),
        ("joint_searched", "Joint jumps, simple searched rule"),
        ("joint_llm_with_excerpts", "Joint jumps, LLM rule (with excerpts)"),
        ("joint_llm_no_excerpts", "Joint jumps, LLM rule (no excerpts)"),
    ]

    lines: list[str] = ["% Auto-generated by scripts/make_figures_and_tables.py\n"]

    for section, title_k, label_suffix in [
        ("primary", "K=32", "k32"),
        ("second_budget_K16", "K=16", "k16"),
    ]:
        lines.append(r"\begin{table*}[t]")
        lines.append(
            f"\\caption{{Main held-out \\code{{chr1}} test comparison at ${title_k}$ denoiser calls "
            f"($\\gamma=20{{,}}000$, $1{{,}}024$ samples $\\times$ 3 sampling seeds per denoiser). "
            f"Values report mean $\\pm$ std across 3 separately trained base denoisers. "
            f"JS columns report 4-mer Jensen--Shannon divergence (bits).}}"
        )
        lines.append(f"\\label{{tab:main_results_{label_suffix}}}")
        lines.append(r"\centering\small\setlength{\tabcolsep}{3.5pt}")
        lines.append(r"\begin{tabularx}{\textwidth}{@{}Yccccccc@{}}")
        lines.append(r"\toprule")
        lines.append(
            r"\textbf{Method} & \textbf{Hit (\%) $\uparrow$} & \textbf{Out JS $\downarrow$} & "
            r"\textbf{Span JS $\downarrow$} & \textbf{FBD $\downarrow$} & "
            r"\textbf{K562 $\uparrow$} & \textbf{Div. $\uparrow$} & \textbf{ms/seq $\downarrow$} \\"
        )
        lines.append(r"\midrule")
        for mkey, mlabel in method_rows:
            a = _agg_across_ckpts(ckpts, section, mkey)
            lines.append(
                f"{mlabel} & "
                f"{a['hit'][0]:.1f} $\\pm$ {a['hit'][1]:.1f} & "
                f"{a['out_js'][0]:.4f} & "
                f"{a['span_js'][0]:.4f} & "
                f"{a['fbd'][0]:.3f} $\\pm$ {a['fbd'][1]:.3f} & "
                f"{a['k562'][0]:.3f} & "
                f"{a['div'][0]:.4f} & "
                f"{a['ms'][0]:.2f} \\\\"
            )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabularx}")
        lines.append(r"\end{table*}")
        lines.append("")

    # Table 3: Controlled 2x2 Timing x Value Ablation (val chr2)
    lines.append(r"\begin{table}[t]")
    lines.append(
        r"\caption{Controlled $2\times 2$ timing-by-value ablation on validation (\code{chr2}, "
        r"$\gamma=20{,}000$, 512 samples $\times$ 3 seeds, \code{base\_seed0}).}"
    )
    lines.append(r"\label{tab:ablation_2x2}")
    lines.append(r"\centering\small\setlength{\tabcolsep}{3pt}")
    lines.append(r"\begin{tabularx}{\columnwidth}{@{}Ycccc@{}}")
    lines.append(r"\toprule")
    lines.append(
        r"\textbf{Configuration} & \textbf{Hit@32 $\uparrow$} & \textbf{FBD@32 $\downarrow$} & "
        r"\textbf{Hit@16 $\uparrow$} & \textbf{FBD@16 $\downarrow$} \\"
    )
    lines.append(r"\midrule")
    for k, lbl in [
        ("ind_qi", r"Ind.\ reveals, $Q_i$"),
        ("ind_qb", r"Ind.\ reveals, joint $Q_B$"),
        ("shared_qi", r"Shared reveal, $Q_i$"),
        ("shared_qb", r"Shared reveal, joint $Q_B$"),
    ]:
        s32 = ab_k32[k]["summary"]
        s16 = ab_k16[k]["summary"]
        lines.append(
            f"{lbl} & "
            f"{100*s32['hit_rate_mean']:.1f}\\% & {s32['fbd_mean']:.3f} & "
            f"{100*s16['hit_rate_mean']:.1f}\\% & {s16['fbd_mean']:.3f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabularx}")
    lines.append(r"\end{table}")
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    fig_dir = args.results_dir / "figures"
    make_fig1_gamma_tradeoff(args.results_dir, fig_dir)
    make_fig2_ablation_2x2(args.results_dir, fig_dir)
    make_fig3_policy_pareto(args.results_dir, fig_dir)
    make_fig4_test_generalization(args.results_dir, fig_dir)
    make_latex_tables(args.results_dir, args.results_dir / "tables.tex")
    print(f"Generated 4 figures in {fig_dir} and LaTeX tables in {args.results_dir / 'tables.tex'}")


if __name__ == "__main__":
    main()
