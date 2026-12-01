"""Stage 3 figure: what the programmed jump structure buys, versus what rho bought.

Reads ``block_selection.json`` (validation) written by ``run_blocks_and_eval.py`` and
writes ``results/figures/fig5_block_structure.{pdf,png}``:

(a) Grammar hit rate per arm, with the Stage 2 coupling-schedule range drawn as a
    shaded band. That band is the entire reachable set of the scalar ``rho`` policy
    space -- every policy family, LLM included, landed inside it. The structural arms
    are plotted on the same axis to show the two decision spaces at the same scale.
(b) Hit rate against spanning 4-mer JSD, the motif-flank coherence axis on which guided
    sampling actually beats post-generation overwriting, with both baselines marked.

Usage:
    python scripts/make_block_figures.py --selection runs/val_blocks/block_selection.json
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

REPO_ROOT = Path(__file__).resolve().parents[1]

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

# Arm family -> (display colour, marker, legend label)
FAMILIES: dict[str, tuple[str, str, str]] = {
    "baseline": (COLORS["gray"], "s", "Baselines"),
    "hand": (COLORS["blue"], "o", "Hand-written structure"),
    "oracle": (COLORS["green"], "^", "Exhaustive oracle"),
    "llm": (COLORS["vermilion"], "D", "LLM-programmed structure"),
    "reward": (COLORS["purple"], "v", "LLM-authored objective (control)"),
}

_HAND = ("independent", "one_block", "per_element")


def _family(name: str) -> str:
    if name in ("unguided", "overwrite"):
        return "baseline"
    if name in _HAND:
        return "hand"
    if name.startswith("oracle_"):
        return "oracle"
    if name.startswith("llm_reward"):
        return "reward"
    if name.startswith("llm"):
        return "llm"
    return "hand"


def _pretty(name: str) -> str:
    return (
        name.replace("oracle_part_", "")
        .replace("llm_reward_", "obj:")
        .replace("llm_no_excerpts_", "llm-ne:")
        .replace("llm_", "llm:")
        .replace("_", " ")
    )


def _rho_band(results_dir: Path) -> tuple[float, float] | None:
    """Stage 2 hit-rate range across every coupling-schedule family, from saved logs."""
    path = results_dir / "val_policy_selection" / "policy_selection_full.json"
    if not path.exists():
        return None
    blob = json.loads(path.read_text(encoding="utf-8"))
    hits = [
        cand["summary"]["hit_rate_mean"]
        for family in blob.get("candidates", {}).values()
        for cand in family
        if "summary" in cand
    ]
    if not hits:
        return None
    return 100.0 * min(hits), 100.0 * max(hits)


def make_fig5(selection_path: Path, results_dir: Path, fig_dir: Path) -> None:
    blob = json.loads(selection_path.read_text(encoding="utf-8"))
    results: dict[str, Any] = blob["results"]
    selected = blob.get("selected", {}).get("name")

    rows = []
    for name, res in results.items():
        s = res["summary"]
        rows.append(
            {
                "name": name,
                "family": _family(name),
                "hit": 100.0 * s["hit_rate_mean"],
                "hit_std": 100.0 * s["hit_rate_std"],
                "span": s["spanning_kmer_jsd_mean"]["4"],
                "fbd": s.get("fbd_mean", float("nan")),
            }
        )
    rows.sort(key=lambda r: (list(FAMILIES).index(r["family"]), r["hit"]))

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))

    # --- (a) hit rate per arm, against the Stage 2 rho band ------------------------
    ax = axes[0]
    xs = np.arange(len(rows))
    for i, row in enumerate(rows):
        colour, _, _ = FAMILIES[row["family"]]
        ax.bar(
            i,
            row["hit"],
            yerr=row["hit_std"] or None,
            color=colour,
            edgecolor="black",
            linewidth=0.5,
            capsize=2.5,
            width=0.75,
            hatch="//" if row["name"] == selected else None,
        )
    band = _rho_band(results_dir)
    if band is not None:
        ax.axhspan(
            band[0],
            band[1],
            color=COLORS["orange"],
            alpha=0.22,
            zorder=0,
            label=f"Stage 2 $\\rho$-policy range ({band[0]:.0f}-{band[1]:.0f}%)",
        )
    if selected is not None:
        ax.bar(
            0,
            0,
            color="white",
            edgecolor="black",
            linewidth=0.5,
            hatch="//",
            label=f"selected: {_pretty(selected)}",
        )
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([_pretty(r["name"]) for r in rows], rotation=55, ha="right")
    ax.set_ylabel("Grammar hit rate (%)  " + r"$\uparrow$")
    ax.set_title("(a) Jump structure vs. coupling schedule")

    # --- (b) hit vs motif-flank coherence -----------------------------------------
    ax = axes[1]
    seen: set[str] = set()
    for row in rows:
        if row["name"] in ("unguided", "overwrite"):
            continue
        colour, marker, label = FAMILIES[row["family"]]
        ax.scatter(
            row["span"],
            row["hit"],
            c=colour,
            marker=marker,
            s=55,
            edgecolors="black",
            linewidths=0.5,
            label=label if label not in seen else None,
            zorder=3,
        )
        seen.add(label)
    for name, colour, style in (
        ("overwrite", COLORS["vermilion"], "--"),
        ("unguided", COLORS["gray"], ":"),
    ):
        if name in results:
            s = results[name]["summary"]
            ax.axvline(
                s["spanning_kmer_jsd_mean"]["4"],
                color=colour,
                linestyle=style,
                linewidth=1.2,
                zorder=1,
                label=f"{name} span JS ({s['spanning_kmer_jsd_mean']['4']:.3f})",
            )
    ax.set_xlabel("Spanning 4-mer JSD  " + r"$\downarrow$" + "  (motif-flank coherence)")
    ax.set_ylabel("Grammar hit rate (%)  " + r"$\uparrow$")
    ax.set_title("(b) Hit rate vs. flank coherence")
    ax.legend(loc="lower right", framealpha=0.9, fontsize=6.8)

    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig5_block_structure.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig5_block_structure.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {fig_dir / 'fig5_block_structure.pdf'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--fig-dir", type=Path, default=None)
    args = parser.parse_args()
    fig_dir = args.fig_dir or (args.results_dir / "figures")
    make_fig5(args.selection, args.results_dir, fig_dir)


if __name__ == "__main__":
    main()
