"""Closed-loop iterative program distillation for masked DFM (Stage 4 / Idea 4).

Adapts the capability-aware closed-loop feedback from *LLM-to-Flow Distillation*
(De Santi et al., 2026) to the inference-time joint-jump setting: instead of querying an
LLM to judge individual molecules and updating generator weights via DPO, the LLM
iteratively refines a **combinatorial sampler program**

    (blocks, abort, w_refs, time_windows)

across multiple validation rounds (e.g., 3 + 3 + 2 = 8 total candidates — matched to the
Stage 3 open-loop budget of 8). After each round, the sampler reports rich mechanistic
diagnostics on ``chr2`` validation:

* externally anchored fidelity guard margins (FBD vs ``overwrite``, outside 4-mer JSD vs
  ``unguided + delta``),
* per-element hit rates and per-block first-mismatch attribution,
* mismatch timing quartiles across ``t in [0, 1]`` and early/late effective tilt weights,
* top over- and under-represented spanning 4-mers at motif-flank junctions,
* and the live ``(hit_rate ↑, fbd ↓, spanning_4mer_jsd ↓)`` Pareto frontier.

Every accepted program preserves per-position mask survival ``Pr(X_{k,i} = M) = 1 - t_k``
by construction; invalid programs are rejected and counted rather than silently repaired.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .alphabet import BASES, NUM_BASES
from .blocks import (
    BlockStructure,
    BlockStructureError,
    enumerate_element_partitions,
    independent_blocks,
    one_block,
    per_element_blocks,
)
from .constraints import ConstraintSet
from .grammar_eval import _spanning_frequencies
from .metrics import kmer_frequencies

__all__ = [
    "FidelityGuards",
    "decode_kmer_index",
    "top_deviating_spanning_kmers",
    "extract_mechanistic_diagnostics",
    "evaluate_fidelity_guards",
    "compute_pareto_frontier",
    "select_best_program",
    "load_closed_loop_candidates",
    "build_closed_loop_prompt",
    "propose_search_round",
]


def decode_kmer_index(index: int, k: int) -> str:
    """Convert a base-4 k-mer index back to an ACGT string."""
    chars = []
    val = int(index)
    for _ in range(k):
        chars.append(BASES[val % NUM_BASES])
        val //= NUM_BASES
    return "".join(reversed(chars))


def top_deviating_spanning_kmers(
    generated: np.ndarray,
    reference: np.ndarray,
    constraints: ConstraintSet,
    *,
    k: int = 4,
    top_n: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Top over- and under-represented motif-spanning k-mers vs. held-out reference."""
    p_gen = _spanning_frequencies(generated, constraints, k)
    p_ref = kmer_frequencies(reference, k)
    diff = p_gen - p_ref

    over_idx = np.argsort(-diff)[:top_n]
    under_idx = np.argsort(diff)[:top_n]

    def _fmt(indices: np.ndarray) -> list[dict[str, Any]]:
        return [
            {
                "kmer": decode_kmer_index(int(idx), k),
                "gen_freq": round(float(p_gen[idx]), 5),
                "ref_freq": round(float(p_ref[idx]), 5),
                "delta": round(float(diff[idx]), 5),
            }
            for idx in indices
        ]

    return {"over_represented": _fmt(over_idx), "under_represented": _fmt(under_idx)}


class FidelityGuards:
    """Externally anchored validation guards (same criterion as Stage 3).

    * ``outside_4mer_jsd <= unguided_outside_4mer_jsd + max_outside_jsd_delta``
    * ``fbd_mean <= overwrite_fbd`` (when an FBD embedder is available)
    """

    def __init__(
        self,
        unguided_outside_4mer_jsd: float,
        overwrite_fbd: float | None,
        max_outside_jsd_delta: float = 0.005,
    ) -> None:
        self.unguided_outside_4mer_jsd = float(unguided_outside_4mer_jsd)
        self.overwrite_fbd = None if overwrite_fbd is None else float(overwrite_fbd)
        self.max_outside_jsd_delta = float(max_outside_jsd_delta)

    @property
    def max_outside_4mer_jsd(self) -> float:
        return self.unguided_outside_4mer_jsd + self.max_outside_jsd_delta

    def check(self, summary: dict[str, Any]) -> dict[str, Any]:
        out_jsd = float(summary["outside_kmer_jsd_mean"]["4"])
        out_margin = self.max_outside_4mer_jsd - out_jsd
        passes_out = out_jsd <= self.max_outside_4mer_jsd

        fbd_val = summary.get("fbd_mean")
        if self.overwrite_fbd is not None and fbd_val is not None:
            fbd_margin = self.overwrite_fbd - float(fbd_val)
            passes_fbd = float(fbd_val) <= self.overwrite_fbd
        else:
            fbd_margin = None
            passes_fbd = True

        return {
            "eligible": bool(passes_out and passes_fbd),
            "passes_outside_guard": bool(passes_out),
            "outside_4mer_jsd_margin": round(out_margin, 6),
            "passes_fbd_guard": bool(passes_fbd),
            "fbd_margin_vs_overwrite": None if fbd_margin is None else round(fbd_margin, 4),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "unguided_outside_4mer_jsd": self.unguided_outside_4mer_jsd,
            "max_outside_jsd_delta": self.max_outside_jsd_delta,
            "max_outside_4mer_jsd": self.max_outside_4mer_jsd,
            "overwrite_fbd": self.overwrite_fbd,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FidelityGuards:
        return cls(
            unguided_outside_4mer_jsd=float(payload["unguided_outside_4mer_jsd"]),
            overwrite_fbd=payload.get("overwrite_fbd"),
            max_outside_jsd_delta=float(payload.get("max_outside_jsd_delta", 0.005)),
        )


def evaluate_fidelity_guards(
    summary: dict[str, Any], guards: FidelityGuards
) -> dict[str, Any]:
    """Check one run summary against externally anchored fidelity guards."""
    return guards.check(summary)


def extract_mechanistic_diagnostics(
    run_result: dict[str, Any],
    constraints: ConstraintSet,
    guards: FidelityGuards,
    *,
    reference: np.ndarray | None = None,
    sequences_by_seed: dict[int, np.ndarray] | None = None,
    top_kmer_n: int = 4,
) -> dict[str, Any]:
    """Distill a multi-seed validation result into compact, actionable diagnostics."""
    s = run_result["summary"]
    per_run = run_result.get("per_run", [])
    guard_info = guards.check(s)

    element_hits = {
        e.name: round(float(s.get(f"element_{e.name}_hit_mean", 0.0)), 4)
        for e in constraints.elements
    }

    diag_out: dict[str, Any] = {
        "hit_rate_mean": round(float(s["hit_rate_mean"]), 4),
        "hit_rate_std": round(float(s["hit_rate_std"]), 4),
        "element_hits": element_hits,
        "spanning_4mer_jsd": round(float(s["spanning_kmer_jsd_mean"]["4"]), 5),
        "outside_4mer_jsd": round(float(s["outside_kmer_jsd_mean"]["4"]), 5),
        "fbd_mean": None if s.get("fbd_mean") is None else round(float(s["fbd_mean"]), 4),
        "fbd_std": None if s.get("fbd_std") is None else round(float(s["fbd_std"]), 4),
        "k562_prob_mean": (
            None if s.get("k562_prob_mean") is None else round(float(s["k562_prob_mean"]), 4)
        ),
        "diversity_mean": round(float(s["diversity_mean"]), 4),
        "ms_per_seq_mean": round(float(s["ms_per_seq_mean"]), 2),
        **guard_info,
    }

    # Aggregate trajectory diagnostics across seeds when present.
    run_diags = [r["diagnostics"] for r in per_run if r.get("diagnostics")]
    if run_diags:
        ever_mm = [
            d["ever_mismatched_fraction"]
            for d in run_diags
            if d.get("ever_mismatched_fraction") is not None
        ]
        if ever_mm:
            diag_out["ever_mismatched_mean"] = round(float(np.mean(ever_mm)), 4)

        mean_steps = [
            d["mean_first_mismatch_step"]
            for d in run_diags
            if d.get("mean_first_mismatch_step") is not None
        ]
        if mean_steps:
            num_steps = int(run_diags[0].get("num_steps", 1))
            avg_step = float(np.mean(mean_steps))
            diag_out["mean_first_mismatch_step"] = round(avg_step, 2)
            diag_out["mean_first_mismatch_t"] = round(avg_step / max(1, num_steps), 3)

        quartiles = [
            d["mismatch_quartile_fractions"]
            for d in run_diags
            if d.get("mismatch_quartile_fractions")
        ]
        if quartiles:
            q_mean = np.mean(np.asarray(quartiles, dtype=np.float64), axis=0)
            diag_out["mismatch_by_t_quartile"] = {
                "t_0.00_0.25": round(float(q_mean[0]), 4),
                "t_0.25_0.50": round(float(q_mean[1]), 4),
                "t_0.50_0.75": round(float(q_mean[2]), 4),
                "t_0.75_1.00": round(float(q_mean[3]), 4),
            }

        blk_mm = [
            d["first_mismatch_block_fraction"]
            for d in run_diags
            if d.get("first_mismatch_block_fraction")
        ]
        if blk_mm:
            b_mean = np.mean(np.asarray(blk_mm, dtype=np.float64), axis=0)
            diag_out["first_mismatch_per_block"] = [round(float(v), 4) for v in b_mean]

        w_series = [
            d["mean_w_per_block"] for d in run_diags if d.get("mean_w_per_block")
        ]
        if w_series:
            w_arr = np.mean(np.asarray(w_series, dtype=np.float64), axis=0)  # (K, B)
            k_steps = w_arr.shape[0]
            q1 = max(1, k_steps // 4)
            diag_out["mean_w_early_per_block"] = [
                round(float(v), 4) for v in w_arr[:q1].mean(axis=0)
            ]
            diag_out["mean_w_late_per_block"] = [
                round(float(v), 4) for v in w_arr[-q1:].mean(axis=0)
            ]

    if reference is not None and sequences_by_seed:
        pooled = np.concatenate(list(sequences_by_seed.values()), axis=0)
        diag_out["spanning_4mer_deviations"] = top_deviating_spanning_kmers(
            pooled, reference, constraints, k=4, top_n=top_kmer_n
        )

    if run_result.get("structure") is not None:
        diag_out["program"] = run_result["structure"]

    return diag_out


def compute_pareto_frontier(
    records: dict[str, dict[str, Any]],
    *,
    only_eligible: bool = False,
) -> list[str]:
    """Return candidate names on the ``(hit_rate ↑, fbd ↓, spanning_4mer_jsd ↓)`` frontier."""
    items: list[tuple[str, float, float, float]] = []
    for name, rec in records.items():
        if only_eligible and not rec.get("eligible", False):
            continue
        hit = float(rec["hit_rate_mean"])
        span = float(rec["spanning_4mer_jsd"])
        fbd = float(rec["fbd_mean"]) if rec.get("fbd_mean") is not None else 0.0
        items.append((name, hit, fbd, span))

    frontier: list[str] = []
    for name_i, hit_i, fbd_i, span_i in items:
        dominated = False
        for name_j, hit_j, fbd_j, span_j in items:
            if name_i == name_j:
                continue
            no_worse = (hit_j >= hit_i) and (fbd_j <= fbd_i) and (span_j <= span_i)
            strictly_better = (hit_j > hit_i) or (fbd_j < fbd_i) or (span_j < span_i)
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(name_i)
    frontier.sort(key=lambda n: -float(records[n]["hit_rate_mean"]))
    return frontier


def select_best_program(
    records: dict[str, dict[str, Any]],
    *,
    exclude: set[str] | None = None,
) -> tuple[str, bool]:
    """Select highest hit-rate program passing fidelity guards (tie-break: lower FBD, lower span4).

    Returns ``(winner_name, met_guards)``.
    """
    skip = exclude or set()
    candidates = {
        k: v for k, v in records.items() if k not in skip and v.get("program") is not None
    }
    if not candidates:
        raise ValueError("no selectable programs found in records")

    eligible = {k: v for k, v in candidates.items() if v.get("eligible", False)}
    met_guards = bool(eligible)
    pool = eligible if met_guards else candidates

    def _score(name: str) -> tuple[float, float, float]:
        r = pool[name]
        fbd = float(r["fbd_mean"]) if r.get("fbd_mean") is not None else 0.0
        return (
            float(r["hit_rate_mean"]),
            -fbd,
            -float(r["spanning_4mer_jsd"]),
        )

    winner = max(pool, key=_score)
    return winner, met_guards


def load_closed_loop_candidates(
    path: str | Path,
    constraints: ConstraintSet,
    *,
    budget: int | None = None,
) -> tuple[list[BlockStructure], dict[str, Any]]:
    """Load and strictly validate richer closed-loop sampler programs from JSON.

    Accepted candidate schema::

        {
          "model": "...",
          "round": 1,
          "candidates": [
            {
              "name": "r1_cand0",
              "blocks": [[40, 41, 42, 43], [92, 93, 94], [104, 105, 106, 107]],
              "abort": "global",
              "w_refs": [0.92, 0.90, 0.92],
              "time_windows": [[0.0, 1.0], [0.05, 1.0], [0.0, 1.0]],
              "rationale": "..."
            }
          ]
        }

    ``w_refs`` and ``time_windows`` are optional per candidate. Invalid candidates are
    rejected and recorded without silent repair.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    candidates = payload.get("candidates", [])
    if not isinstance(candidates, list):
        raise BlockStructureError("'candidates' must be a list")
    if budget is not None:
        candidates = candidates[:budget]

    accepted: list[BlockStructure] = []
    rejected: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            rejected.append({"name": f"cand_{idx}", "reason": "candidate must be a JSON object"})
            continue
        raw_name = str(cand.get("name", f"cand_{idx}")).strip() or f"cand_{idx}"
        name = raw_name if raw_name not in seen_names else f"{raw_name}_{idx}"
        seen_names.add(name)
        try:
            structure = BlockStructure.from_dict({**cand, "name": name})
            structure.validate(constraints)
        except BlockStructureError as exc:
            rejected.append({"name": name, "reason": str(exc)})
            continue
        accepted.append(structure)

    meta = {
        "source_file": str(path),
        "model": payload.get("model"),
        "round": payload.get("round"),
        "num_submitted": len(candidates),
        "num_valid": len(accepted),
        "num_rejected": len(rejected),
        "rejected": rejected,
    }
    return accepted, meta


def build_closed_loop_prompt(
    constraints: ConstraintSet,
    guards: FidelityGuards,
    baselines: dict[str, dict[str, Any]],
    *,
    round_idx: int,
    num_candidates: int,
    total_rounds: int,
    round_history: list[dict[str, Any]] | None = None,
    default_w_ref: float = 0.9,
    excerpt: str | None = None,
) -> str:
    """Build a capability-aware closed-loop refinement prompt for Round ``round_idx``."""
    history = round_history or []
    element_lines = "\n".join(
        f"  - {e.name}: motif {e.motif} at positions {list(e.positions)}"
        for e in constraints.elements
    )

    parts = [
        f"=== CLOSED-LOOP SAMPLER PROGRAM REFINEMENT — ROUND {round_idx} OF {total_rounds} ===",
        "",
        "You are iteratively refining the JUMP PROGRAM of a masked Discrete Flow Matching",
        f"(DFM) sampler for {constraints.seq_length}-bp K562 regulatory DNA.",
        "",
        f"Target grammar ({constraints.name}) -- every element must be satisfied:",
        element_lines,
        "",
        "Selection Objective & Hard Fidelity Guards (measured on held-out chr2 validation):",
        "  - Maximize grammar hit_rate_mean subject to BOTH externally anchored fidelity guards:",
        f"      1. outside_4mer_jsd <= {guards.max_outside_4mer_jsd:.6f} "
        f"(unguided {guards.unguided_outside_4mer_jsd:.6f} + {guards.max_outside_jsd_delta:.4f})",
    ]
    if guards.overwrite_fbd is not None:
        parts.append(
            f"      2. fbd_mean <= {guards.overwrite_fbd:.4f} (overwrite baseline FBD)"
        )
    parts += [
        "  - Tie-breakers / secondary quality axes: lower fbd_mean, lower spanning_4mer_jsd",
        "    (motif-flank coherence), higher diversity_mean.",
        "",
        "Programmable Sampler Contract (exact marginal mask-survival Pr(X_{k,i}=M)=1-t_k",
        "holds for EVERY valid program regardless of partition, w_refs, or time_windows):",
        "  1. blocks: exact PARTITION of all constrained positions into non-empty integer lists.",
        "     Within a block, a single Bernoulli(w_b) coin decides coherent target adoption.",
        '  2. abort: "block" (only mismatched block stops tilting), "global" (any mismatch',
        '     anywhere stops tilting all blocks -- reduces FBD/span4 on doomed trajectories),',
        '     or "none".',
        f"  3. w_refs (optional, list of floats in [0.0, 0.99], length == len(blocks); default {default_w_ref}):",
        "     per-block reference early tilt weight calibrated to block size. Higher w_ref",
        "     boosts hit rate on hard blocks; lower w_ref reduces FBD/flank disruption.",
        "  4. time_windows (optional, list of [t_start, t_end] pairs in [0.0, 1.0],",
        "     length == len(blocks); default [0.0, 1.0]): steps where t_k is outside",
        "     [t_start, t_end] set w_b=0 (unguided). Warning: t_start > 0 lets flanks form",
        "     first (improving FBD/span4), but constrained bases revealed before t_start are",
        "     unguided and can irreversibly mismatch! t_end < 1.0 stops late forcing.",
    ]

    if excerpt:
        parts += ["", "Biological context excerpt:", excerpt.strip()]

    parts += [
        "",
        "Baseline mechanistic diagnostics (Round 0):",
        json.dumps(baselines, indent=2),
    ]

    if history:
        all_records: dict[str, dict[str, Any]] = dict(baselines)
        parts += ["", "Prior Closed-Loop Rounds (inspect failures, guard margins, and mismatch timing!):"]
        for entry in history:
            r_num = entry["round"]
            r_records = entry["results"]
            all_records.update(r_records)
            parts.append(f"--- Round {r_num} Results ---")
            parts.append(json.dumps(r_records, indent=2))
            if entry.get("rejected"):
                parts.append(f"Rejected in Round {r_num}: {json.dumps(entry['rejected'])}")

        frontier_all = compute_pareto_frontier(all_records, only_eligible=False)
        frontier_elig = compute_pareto_frontier(all_records, only_eligible=True)
        winner_name, met = select_best_program(all_records, exclude={"unguided", "overwrite"})
        parts += [
            "",
            "Cumulative Progress Summary:",
            f"  - Best guard-passing program so far (met_guards={met}): {winner_name} "
            f"(hit={100*all_records[winner_name]['hit_rate_mean']:.1f}%, "
            f"fbd={all_records[winner_name]['fbd_mean']}, "
            f"span4={all_records[winner_name]['spanning_4mer_jsd']})",
            f"  - Eligible Pareto frontier: {frontier_elig}",
            f"  - Overall Pareto frontier: {frontier_all}",
            "",
            "Diagnostic Refinement Instructions for this round:",
            "  - Check fbd_margin_vs_overwrite: if negative, your best high-hit block is",
            "    violating the FBD guard -- test global abort, finer splitting of one element,",
            "    slightly lower w_refs (e.g., 0.80-0.93), or gentle time_windows.",
            "  - Check element_hits and first_mismatch_per_block: boost w_ref or merge blocks",
            "    specifically for the bottleneck block causing the most first mismatches.",
            "  - Check mismatch_by_t_quartile: if early mismatches (t_0.00_0.25) spiked,",
            "    t_start was too late or w_ref too low; if late mismatches dominate, raise",
            "    w_ref or extend t_end to 1.0.",
            "  - Do NOT repeat previously evaluated identical programs.",
        ]
    else:
        parts += [
            "",
            "Round 1 Exploration Strategy:",
            "  - Look at the baseline trade-off: one_block gets high hit rate but exceeds the",
            "    FBD guard, while independent stays safely inside FBD with low hit rate.",
            "  - Propose diverse hypotheses probing (a) partition granularity + global abort,",
            "    (b) asymmetric per-block w_refs tuned to element difficulty/size, and",
            "    (c) time_windows that balance early flank formation vs. irreversible mismatches.",
        ]

    parts += [
        "",
        f"Propose EXACTLY {num_candidates} new candidate programs for Round {round_idx} as valid JSON:",
        "{",
        '  "model": "<model-name>",',
        f'  "round": {round_idx},',
        '  "candidates": [',
        "    {",
        f'      "name": "r{round_idx}_cand0",',
        '      "blocks": [[40, 41, 42, 43], [92, 93, 94], [104, 105, 106, 107]],',
        '      "abort": "global",',
        '      "w_refs": [0.92, 0.90, 0.92],',
        '      "time_windows": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],',
        '      "rationale": "<cite specific diagnostic numbers from above>"',
        "    }",
        "  ]",
        "}",
        "Return ONLY valid JSON (no markdown fences or commentary outside the JSON object).",
    ]
    return "\n".join(parts)


# --- Equal-budget automated diagnostic search control (non-LLM) -------------------


def _program_signature(structure: BlockStructure) -> tuple[Any, ...]:
    blocks_sig = tuple(sorted(tuple(sorted(b)) for b in structure.blocks))
    w_sig = None if structure.w_refs is None else tuple(round(float(w), 3) for w in structure.w_refs)
    tw_sig = (
        None
        if structure.time_windows is None
        else tuple((round(float(a), 3), round(float(b), 3)) for a, b in structure.time_windows)
    )
    return (blocks_sig, structure.abort, w_sig, tw_sig)


def propose_search_round(
    constraints: ConstraintSet,
    evaluated_records: dict[str, dict[str, Any]],
    *,
    round_idx: int,
    num_candidates: int,
    default_w_ref: float = 0.9,
    seed: int = 0,
) -> list[BlockStructure]:
    """Deterministic, equal-budget diagnostic hill-climber over the same program space.

    Serves as a fair non-LLM control for closed-loop refinement: it uses the exact same
    validation diagnostics (guard eligibility, hit rate, FBD margin, first-mismatch block
    attribution) and mutates ``(blocks, abort, w_refs, time_windows)`` without an LLM.
    """
    rng = np.random.default_rng(seed + 1009 * round_idx)
    seen: set[tuple[Any, ...]] = set()
    for rec in evaluated_records.values():
        prog = rec.get("program")
        if prog is not None:
            try:
                seen.add(_program_signature(BlockStructure.from_dict(prog)))
            except BlockStructureError:
                pass

    proposals: list[BlockStructure] = []

    def _try_add(struct: BlockStructure) -> bool:
        struct.validate(constraints)
        sig = _program_signature(struct)
        if sig in seen:
            return False
        seen.add(sig)
        proposals.append(struct)
        return True

    if round_idx == 1:
        # Round 1: structured element partitions with global abort + mild w_ref variation.
        elem_parts = enumerate_element_partitions(constraints)
        seed_pool: list[BlockStructure] = []
        for idx, part in enumerate(elem_parts):
            seed_pool.append(
                BlockStructure(
                    blocks=part.blocks,
                    name=f"search_r1_c{idx}",
                    abort="global",
                    w_refs=tuple(default_w_ref for _ in part.blocks),
                    time_windows=tuple((0.0, 1.0) for _ in part.blocks),
                    rationale="Search control Round 1: element partition with global abort.",
                )
            )
        # Prioritize intermediate partitions (2-block, 3-block, then 1-block).
        seed_pool.sort(key=lambda s: abs(s.num_blocks - 2))
        for cand in seed_pool:
            if len(proposals) >= num_candidates:
                break
            _try_add(cand)

    # Subsequent rounds (or backfill): mutate around the best eligible & highest-hit parents.
    selectable = {
        k: v
        for k, v in evaluated_records.items()
        if k not in ("unguided", "overwrite") and v.get("program") is not None
    }
    if selectable:
        best_elig_name, _ = select_best_program(evaluated_records, exclude={"unguided", "overwrite"})
        best_hit_name = max(selectable, key=lambda k: float(selectable[k]["hit_rate_mean"]))
        parents = [best_elig_name]
        if best_hit_name != best_elig_name:
            parents.append(best_hit_name)
    else:
        parents = []

    attempts = 0
    while len(proposals) < num_candidates and attempts < 200:
        attempts += 1
        cand_idx = len(proposals)
        if parents:
            parent_name = parents[attempts % len(parents)]
            parent_rec = selectable[parent_name]
            parent = BlockStructure.from_dict(parent_rec["program"])
        else:
            parent_rec = {}
            parent = per_element_blocks(constraints)

        n_blk = parent.num_blocks
        w_refs = list(parent.w_refs) if parent.w_refs is not None else [default_w_ref] * n_blk
        tws = list(parent.time_windows) if parent.time_windows is not None else [(0.0, 1.0)] * n_blk
        blocks = list(parent.blocks)
        abort = parent.abort

        # Diagnostic-informed mutation operator.
        fbd_margin = parent_rec.get("fbd_margin_vs_overwrite")
        blk_mm = parent_rec.get("first_mismatch_per_block")
        op = attempts % 4

        if op == 0 and fbd_margin is not None and fbd_margin < 0.0:
            # Over FBD guard -> enforce global abort and trim w_ref or add gentle late stop.
            abort = "global"
            w_refs = [float(np.clip(round(w - 0.05, 2), 0.5, 0.97)) for w in w_refs]
            rationale = f"Search control R{round_idx}: reduce w_refs & use global abort to fix FBD violation of {parent.name}."
        elif op == 1 and blk_mm and len(blk_mm) == n_blk:
            # Boost w_ref on the block with highest first-mismatch share.
            worst_b = int(np.argmax(blk_mm))
            w_refs[worst_b] = float(np.clip(round(w_refs[worst_b] + 0.04, 2), 0.5, 0.98))
            abort = "global"
            rationale = f"Search control R{round_idx}: boost w_ref on bottleneck block {worst_b} of {parent.name}."
        elif op == 2:
            # Perturb time window slightly (either small t_start or early t_end taper).
            b_idx = int(rng.integers(0, n_blk))
            if rng.random() < 0.5:
                tws[b_idx] = (round(float(rng.choice([0.0, 0.03, 0.06, 0.1])), 2), 1.0)
            else:
                tws[b_idx] = (0.0, round(float(rng.choice([0.85, 0.9, 0.95, 1.0])), 2))
            abort = "global"
            rationale = f"Search control R{round_idx}: test time window {tws[b_idx]} on block {b_idx} of {parent.name}."
        else:
            # Perturb w_refs stochastically or swap partition from Bell enumeration.
            if rng.random() < 0.35:
                alt_parts = enumerate_element_partitions(constraints)
                chosen = alt_parts[int(rng.integers(0, len(alt_parts)))]
                blocks = list(chosen.blocks)
                n_blk = len(blocks)
                base_w = float(np.clip(round(default_w_ref + rng.choice([-0.08, -0.04, 0.0, 0.04]), 2), 0.5, 0.98))
                w_refs = [base_w] * n_blk
                tws = [(0.0, 1.0)] * n_blk
                abort = "global"
                rationale = f"Search control R{round_idx}: explore partition {chosen.name} at w_ref={base_w}."
            else:
                delta = rng.choice([-0.06, -0.03, 0.03, 0.06], size=n_blk)
                w_refs = [
                    float(np.clip(round(w + float(d), 2), 0.5, 0.98))
                    for w, d in zip(w_refs, delta)
                ]
                abort = "global" if rng.random() < 0.8 else "block"
                rationale = f"Search control R{round_idx}: jitter per-block w_refs around {parent.name}."

        cand = BlockStructure(
            blocks=tuple(blocks),
            name=f"search_r{round_idx}_c{cand_idx}",
            abort=abort,
            w_refs=tuple(w_refs),
            time_windows=tuple(tws),
            rationale=rationale,
        )
        _try_add(cand)

    # Ultimate fallback if deduplication exhausted small space.
    for fallback in (independent_blocks(constraints), per_element_blocks(constraints), one_block(constraints)):
        if len(proposals) >= num_candidates:
            break
        _try_add(
            BlockStructure(
                blocks=fallback.blocks,
                name=f"search_r{round_idx}_fb{len(proposals)}",
                abort="global",
                w_refs=tuple(round(max(0.5, default_w_ref - 0.05 * round_idx), 2) for _ in fallback.blocks),
                rationale="Search control fallback.",
            )
        )

    return proposals[:num_candidates]
