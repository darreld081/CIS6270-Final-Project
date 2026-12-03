"""Generate publication-quality ICML/NeurIPS figures (PDF + PNG) for the
learned-timing and inference-time steering experiments in
``experiments/learned_timing/results/``.

Outputs written to ``experiments/learned_timing/figures/``:
  1. fig_exp1_timing_vs_value.{pdf,png}
     Timing vs. value steering effects (3-denoiser locked evaluation + per-checkpoint consistency)
  2. fig_exp2_generalization_layouts.{pdf,png}
     Prospective held-out checkpoint-2 generalization across 3 motif layouts
  3. fig_exp3_schedule_interventions.{pdf,png}
     Per-step reveal trajectories and null/negative effects across all schedule interventions
  4. fig_exp4_repair_spectrum.{pdf,png}
     Within-budget repair & reopening spectrum + Qwen vs. numerical ranker parity
  5. fig_exp5_universal_tradeoff.{pdf,png}
     Unifying hit-rate vs. local (spanning 4-mer JSD) and global (FBD) trade-off across all 7 studies

Usage:
    python experiments/learned_timing/make_paper_figures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

# Match scripts/make_figures_and_tables.py typography & Okabe-Ito colorblind-safe palette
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
    "sky": "#56B4E9",
    "gray": "#555555",
    "black": "#111111",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


# =============================================================================
# Figure 1: Decoupling Timing vs. Value Steering (3-denoiser locked evaluation)
# =============================================================================
def make_fig1_timing_vs_value(res_dir: Path, fig_dir: Path) -> None:
    adv = _load(res_dir / "advanced" / "heldout_summary.json")["values"]
    r2_files = [
        ("Seed 0", _load(res_dir / "final_evaluation.json")),
        ("Seed 1", _load(res_dir / "robustness_seed1.json")),
        ("Seed 2", _load(res_dir / "robustness_seed2.json")),
    ]
    # Average round-2 binary timing across 3 checkpoints for panel (a) reference
    r2_diffs = [100.0 * d["learned_minus_independent_hit"] for _, d in r2_files]
    r2_mean = float(np.mean(r2_diffs))
    r2_lo = min(100.0 * d["paired_bootstrap_95_ci"][0] for _, d in r2_files)
    r2_hi = max(100.0 * d["paired_bootstrap_95_ci"][1] for _, d in r2_files)

    # Order from top to bottom (we will invert y-axis)
    rows = [
        # (label, delta_pp, ci_lo, ci_hi, qpass, color, category_gap)
        ("Qwen timing (Round 2, 3-ckpt avg)", r2_mean, r2_lo, r2_hi, True, COLORS["sky"], False),
        ("Expanded Qwen timing only", 100 * adv["qwen_timing"]["delta"]["hit"],
         100 * adv["qwen_timing"]["hit_delta_ci"][0], 100 * adv["qwen_timing"]["hit_delta_ci"][1],
         adv["qwen_timing"]["quality_pass"], COLORS["sky"], False),
        ("Common-uniform coupling only", 100 * adv["coupled"]["delta"]["hit"],
         100 * adv["coupled"]["hit_delta_ci"][0], 100 * adv["coupled"]["hit_delta_ci"][1],
         adv["coupled"]["quality_pass"], COLORS["purple"], True),
        ("Fixed 1.15$\\times$ guidance", 100 * adv["slight"]["delta"]["hit"],
         100 * adv["slight"]["hit_delta_ci"][0], 100 * adv["slight"]["hit_delta_ci"][1],
         adv["slight"]["quality_pass"], COLORS["green"], False),
        ("Expanded Qwen value only", 100 * adv["qwen_value"]["delta"]["hit"],
         100 * adv["qwen_value"]["hit_delta_ci"][0], 100 * adv["qwen_value"]["hit_delta_ci"][1],
         adv["qwen_value"]["quality_pass"], COLORS["blue"], False),
        ("Capped numeric value only", 100 * adv["learned_value_mild"]["delta"]["hit"],
         100 * adv["learned_value_mild"]["hit_delta_ci"][0], 100 * adv["learned_value_mild"]["hit_delta_ci"][1],
         adv["learned_value_mild"]["quality_pass"], COLORS["vermilion"], False),
        ("Expanded Qwen value + timing", 100 * adv["qwen_both"]["delta"]["hit"],
         100 * adv["qwen_both"]["hit_delta_ci"][0], 100 * adv["qwen_both"]["hit_delta_ci"][1],
         adv["qwen_both"]["quality_pass"], COLORS["blue"], True),
        ("Capped numeric value + timing", 100 * adv["learned_both_mild"]["delta"]["hit"],
         100 * adv["learned_both_mild"]["hit_delta_ci"][0], 100 * adv["learned_both_mild"]["hit_delta_ci"][1],
         adv["learned_both_mild"]["quality_pass"], COLORS["vermilion"], False),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.25), gridspec_kw={"width_ratios": [1.34, 1.0]})

    # Panel (a): Forest plot of paired hit-rate deltas
    ys = []
    cur_y = 0.0
    sep_ys = []
    for i, r in enumerate(rows):
        if r[6]:
            sep_ys.append(cur_y - 0.35)
            cur_y += 0.45
        ys.append(cur_y)
        cur_y += 1.0

    ax1.axvline(0.0, color=COLORS["black"], linewidth=0.9, linestyle="-", zorder=1)
    for sy in sep_ys:
        ax1.axhline(sy, color="#CCCCCC", linewidth=0.7, linestyle=":", zorder=0)

    for y, (lbl, d_pp, lo, hi, qpass, col, _) in zip(ys, rows):
        ax1.errorbar(
            d_pp,
            y,
            xerr=[[d_pp - lo], [hi - d_pp]],
            fmt="o" if qpass else "s",
            color=col,
            mfc=col if qpass else "white",
            mec=col,
            mew=1.4,
            markersize=5.2,
            elinewidth=1.4,
            capsize=2.6,
            zorder=4,
        )
        # Value label to the right of CI bar
        ax1.text(
            hi + 0.18,
            y,
            f"{d_pp:+.2f} pp" + ("" if qpass else "*"),
            va="center",
            ha="left",
            fontsize=7.2,
            color=COLORS["black"] if qpass else COLORS["vermilion"],
            fontweight="bold" if lbl == "Expanded Qwen value only" else "normal",
        )

    ax1.set_yticks(ys)
    ax1.set_yticklabels([r[0] for r in rows])
    ax1.invert_yaxis()
    ax1.set_xlim(-2.0, 9.2)
    ax1.set_xlabel(r"Paired $\Delta$ Exact Motif Hit Rate vs. Control (pp, 95% CI)")
    ax1.set_title("(a) Timing vs. value steering ($K=16$, 3 denoisers)", pad=22)

    legend_handles = [
        Line2D([0], [0], marker="o", color=COLORS["gray"], mfc=COLORS["gray"], linestyle="None", markersize=4.8, label="Passes quality limits"),
        Line2D([0], [0], marker="s", color=COLORS["vermilion"], mfc="white", mew=1.3, linestyle="None", markersize=4.8, label="*Exceeds span 4-mer JSD"),
    ]
    ax1.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.6,
        columnspacing=0.9,
        handletextpad=0.35,
    )

    # Panel (b): Per-checkpoint hit-rate consistency across 3 denoisers
    ckpt_data = [_load(res_dir / "advanced" / f"heldout_seed{i}.json")["results"] for i in range(3)]
    comp_methods = [
        ("control", "Control", COLORS["gray"]),
        ("qwen_timing", "Qwen timing", COLORS["sky"]),
        ("slight", "Fixed 1.15$\\times$", COLORS["green"]),
        ("qwen_value", "Qwen value", COLORS["blue"]),
        ("qwen_both", "Qwen val+tim", COLORS["orange"]),
    ]

    x = np.arange(3)
    w = 0.155
    offsets = (np.arange(len(comp_methods)) - (len(comp_methods) - 1) / 2.0) * w

    for idx, (mkey, mlabel, mcol) in enumerate(comp_methods):
        means = []
        for cd in ckpt_data:
            vals = [100.0 * s["hit"] for s in cd[mkey].values()]
            means.append(float(np.mean(vals)))
        ax2.bar(
            x + offsets[idx],
            means,
            w,
            color=mcol,
            edgecolor="black",
            linewidth=0.45,
            label=mlabel,
            zorder=3,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Denoiser 0", "Denoiser 1", "Denoiser 2"])
    ax2.set_ylim(47, 65.5)
    ax2.set_ylabel("Exact motif hit rate (%) $\\uparrow$")
    ax2.set_title("(b) Consistency across 3 frozen denoisers", pad=7)
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.7, columnspacing=0.8)

    fig.tight_layout(w_pad=2.1)
    _save(fig, fig_dir, "fig_exp1_timing_vs_value")


# =============================================================================
# Figure 2: Prospective Held-Out Generalization Across 3 Motif Layouts
# =============================================================================
def make_fig2_generalization_layouts(res_dir: Path, fig_dir: Path) -> None:
    rep = _load(res_dir / "generalization_v1" / "report.json")
    groups = {g["context"]: g["methods"] for g in rep["references"]["test"]["groups"]}

    ctx_order = [
        ("canonical", "Canonical\n(sp=9, pos=92)"),
        ("shifted", "Shifted\nplacement"),
        ("short_spacer", "Shorter\nspacer (sp=6)"),
    ]
    methods = [
        ("control", "Original control", COLORS["gray"]),
        ("slight", "Fixed 1.15$\\times$", COLORS["green"]),
        ("qwen", "Qwen value", COLORS["blue"]),
        ("early_fixed", "Early 1.35$\\times$", COLORS["orange"]),
        ("regularized", "Fitted 3-phase", COLORS["vermilion"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.05))
    x = np.arange(len(ctx_order))
    w = 0.155
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * w

    # Panel (a): Exact Motif Hit Rate across 3 layouts
    for i, (mkey, mlabel, mcol) in enumerate(methods):
        hits = [100.0 * groups[ck][mkey]["hit"] for ck, _ in ctx_order]
        qpass = [groups[ck][mkey]["quality_pass"] for ck, _ in ctx_order]
        bars = ax1.bar(
            x + offsets[i],
            hits,
            w,
            color=mcol,
            edgecolor="black",
            linewidth=0.5,
            label=mlabel,
            zorder=3,
        )
        for bar, qp, h in zip(bars, qpass, hits):
            if not qp:
                bar.set_hatch("///")
                bar.set_alpha(0.75)
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.35,
                    "x",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=COLORS["vermilion"],
                    fontweight="bold",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in ctx_order])
    ax1.set_ylim(47, 65.5)
    ax1.set_ylabel("Exact motif hit rate (%) $\\uparrow$")
    ax1.set_title("(a) Held-out denoiser 2 hit rate (5,120 seqs/policy)")

    # Panel (b): Spanning 4-mer JSD increase vs. control (+0.006 guardrail)
    non_ctrl = methods[1:]
    w2 = 0.185
    off2 = (np.arange(len(non_ctrl)) - (len(non_ctrl) - 1) / 2.0) * w2
    for i, (mkey, mlabel, mcol) in enumerate(non_ctrl):
        dspans = [1000.0 * groups[ck][mkey]["quality_deltas_from_control"]["span"] for ck, _ in ctx_order]
        qpass = [groups[ck][mkey]["quality_pass"] for ck, _ in ctx_order]
        bars = ax2.bar(
            x + off2[i],
            dspans,
            w2,
            color=mcol,
            edgecolor="black",
            linewidth=0.5,
            label=mlabel,
            zorder=3,
        )
        for bar, qp, ds in zip(bars, qpass, dspans):
            if not qp:
                bar.set_hatch("///")
                bar.set_alpha(0.75)

    ax2.axhspan(0, 6.0, color=COLORS["green"], alpha=0.07, zorder=0)
    ax2.axhline(6.0, color=COLORS["vermilion"], linestyle="--", linewidth=1.25, zorder=4)
    ax2.text(
        -0.44, 6.3, "Guardrail (+6.0)",
        ha="left", va="bottom", fontsize=7.0, color=COLORS["vermilion"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
        zorder=5,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in ctx_order])
    ax2.set_ylim(0, 14.0)
    ax2.set_ylabel(r"$\Delta$ Spanning 4-mer JSD ($\times 10^{-3}$ bits) $\downarrow$")
    ax2.set_title("(b) Local 4-mer shift vs. quality guardrail")

    # Shared clean top legend with clean unhatched method swatches
    handles = [
        mpatches.Patch(facecolor=mcol, edgecolor="black", linewidth=0.5, label=mlabel)
        for _, mlabel, mcol in methods
    ]
    handles.append(mpatches.Patch(facecolor="white", edgecolor="black", hatch="///", label="Fails quality limit (x)"))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=6,
        frameon=True,
        framealpha=0.95,
        columnspacing=0.9,
        handletextpad=0.45,
        fontsize=7.2,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96], w_pad=1.6)
    _save(fig, fig_dir, "fig_exp2_generalization_layouts")


# =============================================================================
# Figure 3: Why Modifying Reveal Schedules Fails (Counts, Bursts, Ranked Timing)
# =============================================================================
def make_fig3_schedule_interventions(res_dir: Path, fig_dir: Path) -> None:
    pc = _load(res_dir / "path_count_v1" / "report.json")
    jb = _load(res_dir / "joint_burst_v1" / "report.json")
    pr = _load(res_dir / "advanced" / "priority_heldout_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.15), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel (a): Per-step mean motif letters revealed (path_count_v1 canonical)
    steps = np.arange(16)
    tr = pc["trajectories"]["canonical"]
    ax1.plot(steps, tr["qwen"]["mean_revealed"], color=COLORS["gray"], linestyle="--", marker="o", markersize=3.2, linewidth=1.35, label="Usual Qwen (ind. timing)")
    ax1.plot(steps, tr["qwen_feedback"]["mean_revealed"], color=COLORS["blue"], marker="s", markersize=3.6, linewidth=1.5, label="Qwen per-step count")
    ax1.plot(steps, tr["pooled_feedback"]["mean_revealed"], color=COLORS["vermilion"], marker="^", markersize=3.8, linewidth=1.35, label="Pooled per-step count")

    # Annotate key structural events
    ax1.annotate(
        "Step-0 surge\n(2.00; $-$4.56 pp)",
        xy=(0.1, tr["pooled_feedback"]["mean_revealed"][0]),
        xytext=(2.4, 1.44),
        fontsize=6.9,
        color=COLORS["vermilion"],
        arrowprops=dict(arrowstyle="->", color=COLORS["vermilion"], lw=0.9),
    )
    ax1.annotate(
        "Late shift (steps 7–15)\nfinal mask 0.45$\\to$0.26",
        xy=(9, tr["qwen_feedback"]["mean_revealed"][9]),
        xytext=(6.2, 1.02),
        fontsize=6.9,
        color=COLORS["blue"],
        arrowprops=dict(arrowstyle="->", color=COLORS["blue"], lw=0.9),
    )

    ax1.set_xticks([0, 3, 6, 9, 12, 15])
    ax1.set_xlabel("Denoising step $k$ (0-indexed, $K=16$)")
    ax1.set_ylabel("Mean motif letters revealed / step")
    ax1.set_title("(a) Reveal-count trajectories (canonical)")
    ax1.set_ylim(0.0, 2.25)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.8)

    # Panel (b): Paired hit-rate delta vs matched baseline across schedule families
    mc = pr["matched_comparison"]["differences"]
    pc_c = pc["groups"]["canonical"]
    pc_s = pc["groups"]["short_spacer"]
    jb_c = jb["groups"]["canonical"]
    jb_s = jb["groups"]["short_spacer"]

    # Each entry: (label, can_delta, can_ci, can_pass, ss_delta, ss_ci, ss_pass)
    items = [
        ("Ranked timing: learned*", 100*mc["priority_learned"]["hit_delta"],
         [100*x for x in mc["priority_learned"]["hit_delta_ci"]], pr["values"]["priority_learned"]["quality_pass"],
         None, None, None),
        ("Ranked timing: strong fixed*", 100*mc["priority_strong"]["hit_delta"],
         [100*x for x in mc["priority_strong"]["hit_delta_ci"]], pr["values"]["priority_strong"]["quality_pass"],
         None, None, None),
        ("Per-step count: Qwen", 100*pc_c["qwen_feedback"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in pc_c["qwen_feedback"]["paired"]["qwen"]["ci95"]], pc_c["qwen_feedback"]["quality_pass"],
         100*pc_s["qwen_feedback"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in pc_s["qwen_feedback"]["paired"]["qwen"]["ci95"]], pc_s["qwen_feedback"]["quality_pass"]),
        ("Per-step count: pooled", 100*pc_c["pooled_feedback"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in pc_c["pooled_feedback"]["paired"]["qwen"]["ci95"]], pc_c["pooled_feedback"]["quality_pass"],
         100*pc_s["pooled_feedback"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in pc_s["pooled_feedback"]["paired"]["qwen"]["ci95"]], pc_s["pooled_feedback"]["quality_pass"]),
        ("Joint burst: 3 @ $p=0.10$", 100*jb_c["g3_p10"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in jb_c["g3_p10"]["paired"]["qwen"]["ci95"]], jb_c["g3_p10"]["quality_pass"],
         100*jb_s["g3_p10"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in jb_s["g3_p10"]["paired"]["qwen"]["ci95"]], jb_s["g3_p10"]["quality_pass"]),
        ("Joint burst: 4 @ $p=0.10$", 100*jb_c["g4_p10"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in jb_c["g4_p10"]["paired"]["qwen"]["ci95"]], jb_c["g4_p10"]["quality_pass"],
         100*jb_s["g4_p10"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in jb_s["g4_p10"]["paired"]["qwen"]["ci95"]], jb_s["g4_p10"]["quality_pass"]),
        ("Joint burst: 3 @ $p=0.10$ (step $\\geq 3$)", 100*jb_c["g3_p10_after2"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in jb_c["g3_p10_after2"]["paired"]["qwen"]["ci95"]], jb_c["g3_p10_after2"]["quality_pass"],
         100*jb_s["g3_p10_after2"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in jb_s["g3_p10_after2"]["paired"]["qwen"]["ci95"]], jb_s["g3_p10_after2"]["quality_pass"]),
        ("Joint burst: 3 mean-preserving", 100*jb_c["g3_p10_matched"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in jb_c["g3_p10_matched"]["paired"]["qwen"]["ci95"]], jb_c["g3_p10_matched"]["quality_pass"],
         100*jb_s["g3_p10_matched"]["paired"]["qwen"]["hit_delta"],
         [100*x for x in jb_s["g3_p10_matched"]["paired"]["qwen"]["ci95"]], jb_s["g3_p10_matched"]["quality_pass"]),
    ]

    ax2.axvline(0.0, color=COLORS["black"], linewidth=0.9, zorder=1)
    ax2.axvspan(-1.0, 1.0, color="#EEEEEE", alpha=0.6, zorder=0)

    ys = np.arange(len(items))
    for y, (lbl, cd, cci, cpass, sd, sci, spass) in zip(ys, items):
        dy = -0.15 if sd is not None else 0.0
        ax2.errorbar(
            cd, y + dy, xerr=[[cd - cci[0]], [cci[1] - cd]],
            fmt="o", color=COLORS["blue"],
            mfc=COLORS["blue"] if cpass else "white", mec=COLORS["blue"], mew=1.3,
            markersize=4.6, elinewidth=1.3, capsize=2.2, zorder=4,
        )
        if sd is not None:
            ax2.errorbar(
                sd, y + 0.16, xerr=[[sd - sci[0]], [sci[1] - sd]],
                fmt="D", color=COLORS["orange"],
                mfc=COLORS["orange"] if spass else "white", mec=COLORS["orange"], mew=1.3,
                markersize=4.2, elinewidth=1.2, capsize=2.0, zorder=4,
            )

    ax2.axhline(1.5, color="#CCCCCC", linewidth=0.7, linestyle=":")
    ax2.axhline(3.5, color="#CCCCCC", linewidth=0.7, linestyle=":")
    ax2.set_yticks(ys)
    ax2.set_yticklabels([it[0] for it in items])
    ax2.set_ylim(len(items) - 0.35, -0.6)
    ax2.set_xlim(-7.4, 4.6)
    ax2.set_xlabel(r"Paired $\Delta$ Hit Rate vs. Matched Baseline (pp, 95% CI)")
    ax2.set_title("(b) Schedule interventions fail to beat ind. timing", pad=22)

    h2 = [
        Line2D([0], [0], marker="o", color=COLORS["blue"], mfc=COLORS["blue"], linestyle="None", markersize=4.5, label="Canonical (filled=pass)"),
        Line2D([0], [0], marker="D", color=COLORS["orange"], mfc=COLORS["orange"], linestyle="None", markersize=4.2, label="Shorter spacer (open=fail)"),
    ]
    ax2.legend(
        handles=h2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.6,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    ax2.text(-7.2, 0.72, "*vs. numeric value;\nothers vs. Qwen value", fontsize=6.3, color=COLORS["gray"], style="italic", va="center")

    fig.tight_layout(w_pad=1.6)
    _save(fig, fig_dir, "fig_exp3_schedule_interventions")


# =============================================================================
# Figure 4: Within-Budget Repair & Reopening Spectrum + Ranker Parity
# =============================================================================
def make_fig4_repair_spectrum(res_dir: Path, fig_dir: Path) -> None:
    rq = _load(res_dir / "repair_quality_v1" / "report.json")["groups"]["canonical"]
    mq = _load(res_dir / "repair_quality_v1" / "mid_report.json")["groups"]["canonical"]
    ar = _load(res_dir / "adaptive_repair_v1" / "report.json")
    mr = _load(res_dir / "mild_repair_v1" / "report.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Canonical Pareto trajectory in adaptive_repair_v1 + repair_quality_v1
    # Plot deltas relative to each study's matched original control so both studies align on same axes!
    def rel_pt(grp, key):
        c_hit = grp["original"]["hit"]
        v = grp[key]
        return (
            1000.0 * v["quality_delta_vs_original"]["span"],
            100.0 * (v["hit"] - c_hit),
            v["quality_pass"],
        )

    ar_c = ar["groups"]["canonical"]
    # Main zoomed region points (0 to 14 x1e-3 bits)
    pts_spec = [
        ("Control", 0.0, 0.0, True, COLORS["gray"], "o", (8, -9)),
        ("Quality-aware\n(w=12)", *rel_pt(rq, "quality_12"), COLORS["green"], "P", (8, 1)),
        ("Usual Qwen\n(& late retry)", *rel_pt(ar_c, "qwen"), COLORS["blue"], "o", (-64, 5)),
        ("Qwen 3-repair\n(passes)", *rel_pt(ar_c, "qwen_three"), COLORS["sky"], "D", (8, -14)),
        ("Qwen 6-repair", *rel_pt(ar_c, "qwen_limited"), COLORS["purple"], "D", (8, 2)),
        ("Midpoint retry\n(0.25 bonus)", *rel_pt(ar_c, "midpoint"), COLORS["orange"], "^", (-72, -14)),
    ]

    # Shade safe zone (<= 6.0 x1e-3 bits)
    ax1.axvspan(-0.5, 6.0, color=COLORS["green"], alpha=0.07, zorder=0)
    ax1.axvline(6.0, color=COLORS["vermilion"], linestyle="--", linewidth=1.2, zorder=2)
    ax1.text(6.18, 0.25, "Span JSD\nlimit (+6.0)", fontsize=6.7, color=COLORS["vermilion"], fontweight="bold", va="bottom")

    # Connect progression line for adaptive_repair_v1 methods
    prog_keys = ["original", "qwen", "qwen_three", "qwen_limited", "midpoint"]
    px = [1000.0 * ar_c[k]["quality_delta_vs_original"]["span"] for k in prog_keys]
    py = [100.0 * (ar_c[k]["hit"] - ar_c["original"]["hit"]) for k in prog_keys]
    ax1.plot(px, py, color="#BBBBBB", linewidth=1.1, linestyle="-", zorder=1)

    for lbl, xval, yval, qp, col, mk, offset in pts_spec:
        ax1.scatter(
            [xval], [yval],
            color=col if qp else "white",
            edgecolors=col,
            linewidths=1.5,
            marker=mk,
            s=46,
            zorder=4,
        )
        ax1.annotate(
            lbl,
            (xval, yval),
            textcoords="offset points",
            xytext=offset,
            fontsize=6.9,
            color=COLORS["black"],
        )

    # Callout box in completely empty top-left corner noting uncapped first-eligible reopening off-scale
    fr_x, fr_y, _ = rel_pt(ar_c, "first_reopen")
    ax1.annotate(
        f"Off-scale uncapped reopening:\n+{fr_y:.1f} pp (83.8% hit)\nat +{fr_x:.1f} $\\times 10^{{-3}}$ bits",
        xy=(13.6, 10.7),
        xytext=(0.15, 8.8),
        fontsize=6.7,
        color=COLORS["vermilion"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F0", ec=COLORS["vermilion"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COLORS["vermilion"], lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    ax1.set_xlim(-0.5, 14.0)
    ax1.set_ylim(-0.9, 11.4)
    ax1.set_xlabel(r"$\Delta$ Spanning 4-mer JSD vs. Control ($\times 10^{-3}$ bits) $\downarrow$")
    ax1.set_ylabel(r"$\Delta$ Exact Motif Hit Rate vs. Control (pp) $\uparrow$")
    ax1.set_title("(a) Repair & reopening spectrum (canonical, $K=16$)")

    # Panel (b): Qwen vs. Numerical ranker parity across budgeted reopening studies
    # Extract paired gains vs matched base (Qwen for adaptive_repair_v1; Fixed 1.15x for mild_repair_v1)
    ar_s = ar["groups"]["short_spacer"]
    mr_c = mr["contrasts"]["canonical"]
    mr_s = mr["contrasts"]["short_spacer"]

    groups_b = [
        ("Ckpt 2: 3 rep.\n(vs. Qwen, Can)",
         100*ar_c["qwen_three"]["paired"]["qwen"]["hit_delta"], [100*x for x in ar_c["qwen_three"]["paired"]["qwen"]["ci95"]],
         100*ar_c["numeric_three"]["paired"]["qwen"]["hit_delta"], [100*x for x in ar_c["numeric_three"]["paired"]["qwen"]["ci95"]]),
        ("Ckpt 2: 3 rep.\n(vs. Qwen, Short)",
         100*ar_s["qwen_three"]["paired"]["qwen"]["hit_delta"], [100*x for x in ar_s["qwen_three"]["paired"]["qwen"]["ci95"]],
         100*ar_s["numeric_three"]["paired"]["qwen"]["hit_delta"], [100*x for x in ar_s["numeric_three"]["paired"]["qwen"]["ci95"]]),
        ("Ckpt 2: 6 rep.\n(vs. Qwen, Can)",
         100*ar_c["qwen_limited"]["paired"]["qwen"]["hit_delta"], [100*x for x in ar_c["qwen_limited"]["paired"]["qwen"]["ci95"]],
         100*ar_c["numeric_limited"]["paired"]["qwen"]["hit_delta"], [100*x for x in ar_c["numeric_limited"]["paired"]["qwen"]["ci95"]]),
        ("Ckpt 4: 4 rep.\n(vs. 1.15$\\times$, Can)",
         100*mr_c["qwen_rank_vs_mild"]["hit_delta"], [100*x for x in mr_c["qwen_rank_vs_mild"]["ci95"]],
         100*mr_c["numeric_rank_vs_mild"]["hit_delta"], [100*x for x in mr_c["numeric_rank_vs_mild"]["ci95"]]),
        ("Ckpt 4: 4 rep.\n(vs. 1.15$\\times$, Short)",
         100*mr_s["qwen_rank_vs_mild"]["hit_delta"], [100*x for x in mr_s["qwen_rank_vs_mild"]["ci95"]],
         100*mr_s["numeric_rank_vs_mild"]["hit_delta"], [100*x for x in mr_s["numeric_rank_vs_mild"]["ci95"]]),
    ]

    yb = np.arange(len(groups_b))
    ax2.axvline(0.0, color=COLORS["black"], linewidth=0.8, zorder=1)
    for y, (lbl, qd, qci, nd, nci) in zip(yb, groups_b):
        ax2.errorbar(
            qd, y - 0.14, xerr=[[qd - qci[0]], [qci[1] - qd]],
            fmt="o", color=COLORS["blue"], markersize=4.6, elinewidth=1.35, capsize=2.2,
            label="Qwen ranker" if y == 0 else None, zorder=4,
        )
        ax2.errorbar(
            nd, y + 0.14, xerr=[[nd - nci[0]], [nci[1] - nd]],
            fmt="s", color=COLORS["vermilion"], markersize=4.4, elinewidth=1.35, capsize=2.2,
            label="Numeric ranker" if y == 0 else None, zorder=4,
        )

    ax2.axhline(2.5, color="#CCCCCC", linewidth=0.8, linestyle=":")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([g[0] for g in groups_b], fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.15, 2.15)
    ax2.set_xlabel(r"Paired $\Delta$ Hit Rate vs. Base Policy (pp, 95% CI)")
    ax2.set_title("(b) Budgeted reopening: Qwen vs. numeric ranker")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.9)

    fig.tight_layout(w_pad=1.6)
    _save(fig, fig_dir, "fig_exp4_repair_spectrum")


# =============================================================================
# Figure 5: Unifying Cross-Study Frontier (Local Spanning JSD vs. Global FBD)
# =============================================================================
def _collect_all_holdout_points(res_dir: Path) -> list[dict[str, Any]]:
    pts: list[dict[str, Any]] = []

    def add(study: str, ctx: str, method: str, family: str, d_hit_pp: float, d_span: float, d_fbd: float, qpass: bool):
        pts.append(
            {
                "study": study,
                "ctx": ctx,
                "method": method,
                "family": family,
                "d_hit": d_hit_pp,
                "d_span_m": 1000.0 * d_span,  # x1e-3 bits
                "d_fbd": d_fbd,
                "qpass": qpass,
            }
        )

    # 1. advanced/heldout_summary.json
    d = _load(res_dir / "advanced" / "heldout_summary.json")["values"]
    for k, fam in [
        ("coupled", "Coupling only"),
        ("slight", "Value / guidance"),
        ("learned_value_mild", "Value / guidance"),
        ("learned_both_mild", "Timing / schedule"),
        ("qwen_timing", "Timing / schedule"),
        ("qwen_value", "Value / guidance"),
        ("qwen_both", "Timing / schedule"),
    ]:
        v = d[k]
        add("advanced", "canonical", k, fam, 100 * v["delta"]["hit"], v["delta"]["span"], v["delta"]["fbd"], v["quality_pass"])

    # 2. advanced/priority_heldout_summary.json
    d = _load(res_dir / "advanced" / "priority_heldout_summary.json")["values"]
    for k, fam in [
        ("learned_value_mild", "Value / guidance"),
        ("qwen_value", "Value / guidance"),
        ("priority_strong", "Timing / schedule"),
        ("priority_learned", "Timing / schedule"),
    ]:
        v = d[k]
        add("priority", "canonical", k, fam, 100 * v["delta"]["hit"], v["delta"]["span"], v["delta"]["fbd"], v["quality_pass"])

    # 3. generalization_v1
    for grp in _load(res_dir / "generalization_v1" / "report.json")["references"]["test"]["groups"]:
        ctx = grp["context"]
        if ctx not in ("canonical", "short_spacer"):
            continue
        ch = grp["methods"]["control"]["hit"]
        for k in ("slight", "early_fixed", "qwen", "regularized"):
            v = grp["methods"][k]
            add("gen_v1", ctx, k, "Value / guidance", 100 * (v["hit"] - ch),
                v["quality_deltas_from_control"]["span"], v["quality_deltas_from_control"]["fbd"], v["quality_pass"])

    # 4. repair_quality_v1 + mid_report
    for fname, methods in [
        ("repair_quality_v1/report.json", [("qwen", "Value / guidance"), ("draft", "Repair / reopen"), ("repair_15", "Repair / reopen"), ("quality_12", "Value / guidance")]),
        ("repair_quality_v1/mid_report.json", [("mid_25", "Repair / reopen")]),
    ]:
        g = _load(res_dir / fname)["groups"]
        for ctx in ("canonical", "short_spacer"):
            ch = g[ctx]["original"]["hit"]
            for k, fam in methods:
                v = g[ctx][k]
                qd = v["quality_delta_vs_original"]
                add(fname, ctx, k, fam, 100 * (v["hit"] - ch), qd["span"], qd["fbd"], v["quality_pass"])

    # 5. path_count_v1
    g = _load(res_dir / "path_count_v1" / "report.json")["groups"]
    for ctx in ("canonical", "short_spacer"):
        ch = g[ctx]["original"]["hit"]
        for k, fam in [("slight", "Value / guidance"), ("qwen", "Value / guidance"), ("qwen_feedback", "Timing / schedule"), ("pooled_feedback", "Timing / schedule")]:
            v = g[ctx][k]
            qd = v["quality_delta_vs_original"]
            add("path_count", ctx, k, fam, 100 * (v["hit"] - ch), qd["span"], qd["fbd"], v["quality_pass"])

    # 6. joint_burst_v1
    g = _load(res_dir / "joint_burst_v1" / "report.json")["groups"]
    for ctx in ("canonical", "short_spacer"):
        ch = g[ctx]["original"]["hit"]
        for k, fam in [("qwen", "Value / guidance"), ("g3_p10", "Timing / schedule"), ("g4_p10", "Timing / schedule"), ("g3_p10_matched", "Timing / schedule"), ("g3_p10_after2", "Timing / schedule")]:
            v = g[ctx][k]
            qd = v["quality_delta_vs_original"]
            add("joint_burst", ctx, k, fam, 100 * (v["hit"] - ch), qd["span"], qd["fbd"], v["quality_pass"])

    # 7. adaptive_repair_v1 (excluding extreme uncapped first_reopen outlier at +26pp so main frontier is crystal clear)
    g = _load(res_dir / "adaptive_repair_v1" / "report.json")["groups"]
    for ctx in ("canonical", "short_spacer"):
        ch = g[ctx]["original"]["hit"]
        for k, fam in [("qwen", "Value / guidance"), ("midpoint", "Repair / reopen"), ("qwen_three", "Repair / reopen"), ("numeric_three", "Repair / reopen"), ("qwen_limited", "Repair / reopen"), ("numeric_limited", "Repair / reopen")]:
            v = g[ctx][k]
            qd = v["quality_delta_vs_original"]
            add("adaptive_rep", ctx, k, fam, 100 * (v["hit"] - ch), qd["span"], qd["fbd"], v["quality_pass"])

    # 8. mild_repair_v1
    g = _load(res_dir / "mild_repair_v1" / "report.json")["groups"]
    for ctx in ("canonical", "short_spacer"):
        ch = g[ctx]["original"]["hit"]
        for k, fam in [("qwen", "Value / guidance"), ("mild", "Value / guidance"), ("midpoint", "Repair / reopen"), ("qwen_4", "Repair / reopen"), ("numeric_4", "Repair / reopen")]:
            v = g[ctx][k]
            qd = v["quality_delta_vs_original"]
            add("mild_rep", ctx, k, fam, 100 * (v["hit"] - ch), qd["span"], qd["fbd"], v["quality_pass"])

    return pts


def make_fig5_universal_tradeoff(res_dir: Path, fig_dir: Path) -> None:
    pts = _collect_all_holdout_points(res_dir)
    can = [p for p in pts if p["ctx"] == "canonical"]
    ss = [p for p in pts if p["ctx"] == "short_spacer"]

    fam_markers = {
        "Value / guidance": "o",
        "Timing / schedule": "s",
        "Repair / reopen": "^",
        "Coupling only": "D",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.25))

    # --- Panel (a): dHit vs dSpan (local 4-mer JSD) ---
    ax1.axhspan(-4.5, 6.0, color=COLORS["green"], alpha=0.06, zorder=0)
    ax1.axhline(6.0, color=COLORS["vermilion"], linestyle="--", linewidth=1.15, zorder=2)
    ax1.axvline(0.0, color="#BBBBBB", linewidth=0.8, zorder=1)
    ax1.axhline(0.0, color="#BBBBBB", linewidth=0.8, zorder=1)

    for subset, col, label_prefix in [(can, COLORS["blue"], "Canonical"), (ss, COLORS["vermilion"], "Shorter spacer")]:
        xs = np.array([p["d_hit"] for p in subset])
        ys = np.array([p["d_span_m"] for p in subset])
        slope, intercept = np.polyfit(xs, ys, 1)
        r = float(np.corrcoef(xs, ys)[0, 1])
        xline = np.linspace(xs.min() - 0.3, xs.max() + 0.3, 100)
        ax1.plot(
            xline, slope * xline + intercept,
            color=col, linewidth=1.4, linestyle="-" if label_prefix == "Canonical" else "-.",
            alpha=0.85, zorder=3,
            label=f"{label_prefix} ($R^2={r**2:.2f}$, {slope:.2f}/pp)",
        )
        for p in subset:
            ax1.scatter(
                [p["d_hit"]], [p["d_span_m"]],
                color=col,
                marker=fam_markers[p["family"]],
                s=28,
                alpha=0.82,
                edgecolors="black",
                linewidths=0.35,
                zorder=4,
            )

    # Annotate pure common-uniform coupling outlier
    cp = [p for p in can if p["family"] == "Coupling only"][0]
    ax1.annotate(
        "Common-uniform\ncoupling only",
        xy=(cp["d_hit"], cp["d_span_m"]),
        xytext=(3.2, -1.6),
        fontsize=6.7,
        color=COLORS["blue"],
        arrowprops=dict(arrowstyle="->", color=COLORS["blue"], lw=0.8),
    )
    ax1.text(-1.55, 6.35, "Guardrail (+6.0)", fontsize=6.9, color=COLORS["vermilion"], fontweight="bold")

    ax1.set_xlim(-1.8, 10.6)
    ax1.set_ylim(-4.5, 17.5)
    ax1.set_xlabel(r"$\Delta$ Exact Motif Hit Rate vs. Control (pp) $\uparrow$")
    ax1.set_ylabel(r"$\Delta$ Spanning 4-mer JSD ($\times 10^{-3}$ bits) $\downarrow$")
    ax1.set_title(f"(a) Local 4-mer shift scales linearly ($N={len(pts)}$ runs)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.8)

    # --- Panel (b): dHit vs dFBD (global fidelity) ---
    ax2.axhspan(-0.155, 0.025, color=COLORS["green"], alpha=0.06, zorder=0)
    ax2.axhline(0.025, color=COLORS["vermilion"], linestyle="--", linewidth=1.15, zorder=2)
    ax2.axvline(0.0, color="#BBBBBB", linewidth=0.8, zorder=1)
    ax2.axhline(0.0, color="#BBBBBB", linewidth=0.8, zorder=1)

    for subset, col in [(can, COLORS["blue"]), (ss, COLORS["vermilion"])]:
        xs = np.array([p["d_hit"] for p in subset])
        ys = np.array([p["d_fbd"] for p in subset])
        for p in subset:
            ax2.scatter(
                [p["d_hit"]], [p["d_fbd"]],
                color=col,
                marker=fam_markers[p["family"]],
                s=28,
                alpha=0.82,
                edgecolors="black",
                linewidths=0.35,
                zorder=4,
            )

    r_can_f = float(np.corrcoef([p["d_hit"] for p in can], [p["d_fbd"] for p in can])[0, 1])
    r_ss_f = float(np.corrcoef([p["d_hit"] for p in ss], [p["d_fbd"] for p in ss])[0, 1])
    ax2.text(
        10.2, 0.069,
        f"Canonical $r={r_can_f:+.2f}$\nShorter spacer $r={r_ss_f:+.2f}$\n(higher hits do not hurt FBD)",
        ha="right", va="top", fontsize=6.7, color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", alpha=0.94),
        zorder=5,
    )
    ax2.text(-1.55, 0.0285, "FBD guardrail (+0.025)", fontsize=6.8, color=COLORS["vermilion"], fontweight="bold")

    ax2.set_xlim(-1.8, 10.6)
    ax2.set_ylim(-0.155, 0.076)
    ax2.set_xlabel(r"$\Delta$ Exact Motif Hit Rate vs. Control (pp) $\uparrow$")
    ax2.set_ylabel(r"$\Delta$ Global FBD vs. Control $\downarrow$")
    ax2.set_title("(b) Global distributional fidelity (FBD) is not binding")

    # Marker legend for intervention families on panel (b)
    fam_handles = [
        Line2D([0], [0], marker=mk, color=COLORS["gray"], mfc=COLORS["gray"], linestyle="None", markersize=4.6, label=fam)
        for fam, mk in fam_markers.items()
    ]
    ax2.legend(handles=fam_handles, loc="lower left", frameon=True, framealpha=0.94, fontsize=6.7, title="Intervention family", title_fontsize=6.8)

    fig.tight_layout(w_pad=1.6)
    _save(fig, fig_dir, "fig_exp5_universal_tradeoff")


def make_fig6_gamma_pareto(res_dir: Path, fig_dir: Path) -> None:
    """Clean, high-clarity multi-method gamma Pareto frontier on held-out chr1 (K=16):
    (a) Exact motif hit rate vs. local spanning 4-mer JSD (method-invariant curve)
    (b) Exact motif hit rate vs. global FBD (clear separation & overwrite sweet spot)
    """
    p = res_dir / "gamma_pareto_v1" / "pareto_sweep.json"
    if not p.exists():
        return
    data = _load(p)
    gammas = [str(int(g)) for g in data["config"]["gammas"]]
    base = data["baselines"]
    sw = data["sweep"]

    # Keep only the 3 clearest contrasting methods so the message is immediate:
    # (1) baseline independent guidance, (2) shared reveal timing (hurts), (3) gradual + coupled Q_B (best)
    method_styles = [
        ("ind_qi", "Ind. guidance ($Q_i$)", COLORS["gray"], "o", "--", 1.5, 5.0),
        ("shared_qb", "Shared timing + joint $Q_B$", COLORS["vermilion"], "^", "-.", 1.6, 5.4),
        ("coupled_qb", "Gradual timing + coupled $Q_B$", COLORS["blue"], "D", "-", 2.1, 5.6),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.05))

    ow_h = 100.0 * base["overwrite"]["summary"]["hit_rate_mean"]
    ow_s = base["overwrite"]["summary"]["spanning_4mer_jsd_mean"]
    ow_f = base["overwrite"]["summary"]["fbd_mean"]
    cl_f = base["clamp"]["summary"]["fbd_mean"]

    for mkey, mlbl, mcol, mk, ls, lw, ms in method_styles:
        hits = [100.0 * sw[g][mkey]["summary"]["hit_rate_mean"] for g in gammas]
        spans = [sw[g][mkey]["summary"]["spanning_4mer_jsd_mean"] for g in gammas]
        fbds = [sw[g][mkey]["summary"]["fbd_mean"] for g in gammas]

        ax1.plot(hits, spans, color=mcol, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, label=mlbl, zorder=3)
        ax2.plot(hits, fbds, color=mcol, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, label=mlbl, zorder=3)

    # Panel (a): Overwrite reference + 3 clean gamma callouts along the shared curve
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

    # Annotate just 3 key gamma landmarks (5k, 20k, 250k) along coupled_qb
    c_hits = [100.0 * sw[g]["coupled_qb"]["summary"]["hit_rate_mean"] for g in gammas]
    c_spans = [sw[g]["coupled_qb"]["summary"]["spanning_4mer_jsd_mean"] for g in gammas]
    for idx, txt, off in [(0, r"$\gamma=5\mathrm{k}$", (6, -11)), (1, r"$\gamma=20\mathrm{k}$", (7, -11)), (4, r"$\gamma=250\mathrm{k}$", (11, -16))]:
        ax1.annotate(txt, (c_hits[idx], c_spans[idx]), textcoords="offset points", xytext=off, fontsize=6.9, color=COLORS["blue"], ha="center" if idx == 4 else "left")

    ax1.text(
        19, 0.106,
        "All methods collapse onto\none local 4-mer curve",
        fontsize=7.1,
        color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.94),
    )

    ax1.set_xlabel("Exact motif hit rate (%) $\\uparrow$")
    ax1.set_ylabel("Spanning 4-mer JSD (bits) $\\downarrow$")
    ax1.set_title("(a) Local 4-mer shift is method-invariant")
    ax1.set_xlim(14, 106)
    ax1.set_ylim(0.005, 0.128)

    # Panel (b): Shade "better than Overwrite" region + direct callouts
    ax2.axhspan(0.18, ow_f, color=COLORS["green"], alpha=0.08, zorder=0)
    ax2.axhline(ow_f, color=COLORS["orange"], linestyle="--", linewidth=1.35, zorder=2)
    ax2.text(
        17, ow_f + 0.022,
        f"Overwrite FBD ({ow_f:.2f})",
        fontsize=7.0,
        color="#B87300",
        fontweight="bold",
    )
    ax2.text(
        99, 0.21,
        "Better global fidelity\nthan Overwrite",
        fontsize=6.9,
        color="#006B4E",
        style="italic",
        ha="right",
        va="bottom",
    )

    # Annotate gamma=20k, 50k, 250k cleanly below coupled_qb in panel (b)
    c_fbds = [sw[g]["coupled_qb"]["summary"]["fbd_mean"] for g in gammas]
    ax2.annotate(r"$\gamma=20\mathrm{k}$", (c_hits[1], c_fbds[1]), textcoords="offset points", xytext=(0, -15), fontsize=6.8, color=COLORS["blue"], ha="center")
    ax2.annotate(r"$\gamma=50\mathrm{k}$", (c_hits[2], c_fbds[2]), textcoords="offset points", xytext=(10, -12), fontsize=6.8, color=COLORS["blue"])
    ax2.annotate(r"$\gamma=250\mathrm{k}$", (c_hits[4], c_fbds[4]), textcoords="offset points", xytext=(9, -18), fontsize=6.8, color=COLORS["blue"], ha="center")

    ax2.set_xlabel("Exact motif hit rate (%) $\\uparrow$")
    ax2.set_ylabel("Global FBD $\\downarrow$ (lower is better)")
    ax2.set_title(f"(b) Global fidelity separates methods (clamp = {cl_f:.2f})")
    ax2.set_xlim(14, 106)
    ax2.set_ylim(0.18, 0.98)

    # Crisp 1-row shared legend across top (only 4 items!)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4,
        frameon=True, framealpha=0.96, fontsize=7.2, columnspacing=1.0, handletextpad=0.45,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95], w_pad=1.8)
    _save(fig, fig_dir, "fig_exp6_gamma_pareto")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_base = Path(__file__).resolve().parent
    parser.add_argument("--results-dir", type=Path, default=default_base / "results")
    parser.add_argument("--fig-dir", type=Path, default=default_base / "figures")
    args = parser.parse_args()

    make_fig1_timing_vs_value(args.results_dir, args.fig_dir)
    make_fig2_generalization_layouts(args.results_dir, args.fig_dir)
    make_fig3_schedule_interventions(args.results_dir, args.fig_dir)
    make_fig4_repair_spectrum(args.results_dir, args.fig_dir)
    make_fig5_universal_tradeoff(args.results_dir, args.fig_dir)
    make_fig6_gamma_pareto(args.results_dir, args.fig_dir)
    print(f"Generated paper figures (PDF + PNG) in {args.fig_dir}")


if __name__ == "__main__":
    main()
