"""Programmable jump structure for irreversible discrete generation (Stage 3).

A :class:`BlockStructure` is a *partition* of a grammar's constrained positions into
blocks that jump together: within a block, the decision to adopt the target values is a
single shared Bernoulli draw (coherent value adoption), and reveal timing may be shared.
Across blocks, decisions are independent.

This is the object an LLM programs. Two properties make that safe:

1. **Structural validation** (:meth:`BlockStructure.validate`): a program is accepted
   only if its blocks form an exact partition of the grammar's constrained positions.
   A malformed program is rejected before sampling rather than corrupting it.
2. **Invariance by construction**: whatever partition is accepted, the sampler preserves
   each position's marginal reveal probability ``d_k`` (see
   :mod:`dfm.block_sampler`), so a bad program can only degrade sample quality -- it
   cannot violate the mask-path marginals. ``tests/test_blocks.py`` asserts this for
   adversarial partitions.

The project's own 2x2 ablation motivates the design: coherent value adoption inside a
block drives the entire gain (48.0% -> 52.7% hit), while mismatched structure (shared
reveal timing with independent values) collapses to 5.7%. Block membership, not the
scalar coupling schedule, is the high-leverage object.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .constraints import ConstraintSet

__all__ = [
    "AbortMode",
    "BlockStructure",
    "BlockStructureError",
    "independent_blocks",
    "one_block",
    "per_element_blocks",
    "enumerate_element_partitions",
    "load_block_programs",
    "build_block_prompt",
]

# How a visible mismatch inside the grammar suppresses target-tilting:
#   "block"  -- only the offending block stops tilting (default; matches Stage 2)
#   "global" -- any mismatch anywhere in the grammar stops tilting everywhere
#   "none"   -- never suppress (unsafe; kept for ablation completeness)
AbortMode = Literal["block", "global", "none"]
_ABORT_MODES: tuple[str, ...] = ("block", "global", "none")


class BlockStructureError(ValueError):
    """Raised when a programmed block structure is not a valid partition."""


@dataclass(frozen=True)
class BlockStructure:
    """A partition of constrained positions into jointly-jumped blocks.

    Optional per-block controls (Stage 4 closed-loop refinement):
        ``w_refs``: per-block reference early tilt weights in ``[0, 1)`` (one per block).
            When ``None``, the sampler's global ``w_ref`` or ``gamma`` applies uniformly.
        ``time_windows``: per-block active guidance windows ``(t_start, t_end)`` with
            ``0 <= t_start <= t_end <= 1`` (one per block). Outside a block's window its
            tilt weight is 0 while preserving every position's marginal reveal probability
            ``d_k`` exactly.
    """

    blocks: tuple[tuple[int, ...], ...]
    name: str = "blocks"
    abort: AbortMode = "block"
    rationale: str = ""
    w_refs: tuple[float, ...] | None = None
    time_windows: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        if self.abort not in _ABORT_MODES:
            raise BlockStructureError(
                f"abort must be one of {_ABORT_MODES}, got {self.abort!r}"
            )
        if not self.blocks:
            raise BlockStructureError("block structure must contain at least one block")
        for b in self.blocks:
            if not b:
                raise BlockStructureError("blocks must be non-empty")
            if len(set(b)) != len(b):
                raise BlockStructureError(f"block {b} contains duplicate positions")
        if self.w_refs is not None:
            if len(self.w_refs) != len(self.blocks):
                raise BlockStructureError(
                    f"w_refs length ({len(self.w_refs)}) must match num_blocks ({len(self.blocks)})"
                )
            for idx, w in enumerate(self.w_refs):
                if not isinstance(w, (int, float)) or isinstance(w, bool):
                    raise BlockStructureError(f"w_refs[{idx}] must be a float, got {w!r}")
                wf = float(w)
                if not math.isfinite(wf) or not (0.0 <= wf < 1.0):
                    raise BlockStructureError(
                        f"w_refs[{idx}] must be finite and in [0, 1), got {w!r}"
                    )
        if self.time_windows is not None:
            if len(self.time_windows) != len(self.blocks):
                raise BlockStructureError(
                    f"time_windows length ({len(self.time_windows)}) must match "
                    f"num_blocks ({len(self.blocks)})"
                )
            for idx, win in enumerate(self.time_windows):
                if not isinstance(win, (tuple, list)) or len(win) != 2:
                    raise BlockStructureError(
                        f"time_windows[{idx}] must be a [t_start, t_end] pair, got {win!r}"
                    )
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in win):
                    raise BlockStructureError(
                        f"time_windows[{idx}] bounds must be floats, got {win!r}"
                    )
                t0, t1 = float(win[0]), float(win[1])
                if not (math.isfinite(t0) and math.isfinite(t1) and 0.0 <= t0 <= t1 <= 1.0):
                    raise BlockStructureError(
                        f"time_windows[{idx}] must satisfy 0 <= t_start <= t_end <= 1, got {win!r}"
                    )

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(len(b) for b in self.blocks)

    @property
    def positions(self) -> tuple[int, ...]:
        return tuple(p for b in self.blocks for p in b)

    def validate(self, constraints: ConstraintSet) -> BlockStructure:
        """Check that ``self`` is an exact partition of ``constraints.positions``.

        Returns ``self`` so it can be used inline. Raises :class:`BlockStructureError`
        with a message naming the offending positions otherwise.
        """
        expected = set(constraints.positions)
        flat = self.positions
        got = set(flat)
        if len(flat) != len(got):
            dupes = sorted({p for p in flat if flat.count(p) > 1})
            raise BlockStructureError(f"positions appear in more than one block: {dupes}")
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        if missing or extra:
            raise BlockStructureError(
                f"blocks must partition the grammar's constrained positions; "
                f"missing={missing}, not-constrained={extra}"
            )
        return self

    def local_blocks(self, constraints: ConstraintSet) -> list[tuple[int, ...]]:
        """Blocks expressed as local indices into ``constraints.positions``."""
        index = constraints.position_index
        return [tuple(index[p] for p in b) for b in self.blocks]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "blocks": [list(b) for b in self.blocks],
            "abort": self.abort,
            "rationale": self.rationale,
        }
        if self.w_refs is not None:
            out["w_refs"] = [float(w) for w in self.w_refs]
        if self.time_windows is not None:
            out["time_windows"] = [[float(t0), float(t1)] for t0, t1 in self.time_windows]
        return out

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BlockStructure:
        if "blocks" not in payload:
            raise BlockStructureError("block program must contain a 'blocks' field")
        raw = payload["blocks"]
        if not isinstance(raw, list) or not all(isinstance(b, list) for b in raw):
            raise BlockStructureError("'blocks' must be a list of lists of positions")
        try:
            blocks = tuple(tuple(int(p) for p in b) for b in raw)
        except (TypeError, ValueError) as exc:
            raise BlockStructureError(f"block positions must be integers: {exc}") from exc

        w_refs: tuple[float, ...] | None = None
        if payload.get("w_refs") is not None:
            raw_w = payload["w_refs"]
            if not isinstance(raw_w, list):
                raise BlockStructureError("'w_refs' must be a list of floats")
            try:
                w_refs = tuple(
                    float(w)
                    if not isinstance(w, bool) and isinstance(w, (int, float))
                    else (_ for _ in ()).throw(TypeError(f"invalid w_ref {w!r}"))
                    for w in raw_w
                )
            except (TypeError, ValueError) as exc:
                raise BlockStructureError(f"invalid 'w_refs': {exc}") from exc

        time_windows: tuple[tuple[float, float], ...] | None = None
        if payload.get("time_windows") is not None:
            raw_tw = payload["time_windows"]
            if not isinstance(raw_tw, list):
                raise BlockStructureError("'time_windows' must be a list of [t_start, t_end] pairs")
            parsed_tw: list[tuple[float, float]] = []
            for idx, item in enumerate(raw_tw):
                if not isinstance(item, list) or len(item) != 2:
                    raise BlockStructureError(
                        f"time_windows[{idx}] must be a 2-element list, got {item!r}"
                    )
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in item):
                    raise BlockStructureError(
                        f"time_windows[{idx}] bounds must be numbers, got {item!r}"
                    )
                parsed_tw.append((float(item[0]), float(item[1])))
            time_windows = tuple(parsed_tw)

        return cls(
            blocks=blocks,
            name=str(payload.get("name", "blocks")),
            abort=payload.get("abort", "block"),
            rationale=str(payload.get("rationale", "")),
            w_refs=w_refs,
            time_windows=time_windows,
        )


# --- hand-written structural baselines -------------------------------------------


def independent_blocks(constraints: ConstraintSet) -> BlockStructure:
    """Every constrained position in its own block (no coherent adoption)."""
    return BlockStructure(
        blocks=tuple((p,) for p in constraints.positions),
        name="independent",
        rationale="Singleton blocks: each constrained position decides on its own.",
    ).validate(constraints)


def one_block(constraints: ConstraintSet) -> BlockStructure:
    """All constrained positions in a single block (the Stage 2 structure)."""
    return BlockStructure(
        blocks=(tuple(constraints.positions),),
        name="one_block",
        rationale="Whole grammar adopted or declined coherently, as in Stage 2.",
    ).validate(constraints)


def per_element_blocks(constraints: ConstraintSet) -> BlockStructure:
    """One block per grammar element."""
    return BlockStructure(
        blocks=tuple(e.positions for e in constraints.elements),
        name="per_element",
        rationale="Each element adopted coherently, elements decided independently.",
    ).validate(constraints)


def enumerate_element_partitions(constraints: ConstraintSet) -> list[BlockStructure]:
    """All set partitions of the grammar's *elements* into blocks.

    Element-granular enumeration keeps the oracle tractable (Bell(3) = 5 structures for
    a three-element grammar) while spanning the structural choices that matter: which
    elements must be adopted coherently together.
    """
    elements = list(constraints.elements)
    n = len(elements)
    out: list[BlockStructure] = []
    for assignment in _restricted_growth_strings(n):
        groups: dict[int, list[int]] = {}
        for elem_idx, group_id in enumerate(assignment):
            groups.setdefault(group_id, []).extend(elements[elem_idx].positions)
        blocks = tuple(tuple(v) for _, v in sorted(groups.items()))
        label = "|".join(
            "+".join(elements[i].name for i, g in enumerate(assignment) if g == gid)
            for gid in sorted(set(assignment))
        )
        out.append(
            BlockStructure(
                blocks=blocks,
                name=f"part_{label}",
                rationale="Exhaustive element-granular partition (oracle arm).",
            ).validate(constraints)
        )
    return out


def _restricted_growth_strings(n: int) -> list[tuple[int, ...]]:
    """All restricted growth strings of length ``n`` (one per set partition)."""
    if n <= 0:
        return []
    results: list[tuple[int, ...]] = []
    current: list[int] = [0]

    def _rec(i: int, max_used: int) -> None:
        if i == n:
            results.append(tuple(current))
            return
        for g in range(max_used + 2):
            current.append(g)
            _rec(i + 1, max(max_used, g))
            current.pop()

    if n == 1:
        return [(0,)]
    _rec(1, 0)
    return results


# --- programmed (e.g. LLM-authored) structures ------------------------------------


def load_block_programs(
    path: str | Path,
    constraints: ConstraintSet,
    *,
    budget: int | None = None,
) -> tuple[list[BlockStructure], dict[str, Any]]:
    """Load candidate block-structure programs from JSON, validating each.

    The file format mirrors the Stage 2 policy files::

        {"model": "...", "candidates": [
            {"name": "...", "blocks": [[92,93,94],[104,105,106,107]],
             "abort": "block", "rationale": "..."}]}

    Invalid candidates are *rejected and recorded*, never silently repaired: the
    rejection list is part of the reported result, since it measures how often the LLM
    emits a structurally invalid program.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    candidates = payload.get("candidates", [])
    if budget is not None:
        candidates = candidates[:budget]

    accepted: list[BlockStructure] = []
    rejected: list[dict[str, str]] = []
    for idx, cand in enumerate(candidates):
        name = str(cand.get("name", f"block_{idx}"))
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
        "include_excerpts": payload.get("include_excerpts"),
        "num_submitted": len(candidates),
        "num_valid": len(accepted),
        "num_rejected": len(rejected),
        "rejected": rejected,
    }
    return accepted, meta


def build_block_prompt(
    constraints: ConstraintSet,
    baselines: dict[str, Any],
    *,
    budget: int = 8,
    excerpt: str | None = None,
) -> str:
    """Offline prompt asking a model to program the sampler's jump structure.

    The model is given the grammar in natural language plus the sampler's contract, and
    must return a *partition* of the constrained positions -- not a reward and not a
    schedule. Structural validity is checked on load, so an invalid program is counted
    as a rejection rather than silently repaired.
    """
    element_lines = "\n".join(
        f"  - {e.name}: motif {e.motif} at positions {list(e.positions)}"
        for e in constraints.elements
    )
    parts = [
        "You are programming the JUMP STRUCTURE of a masked Discrete Flow Matching "
        "sampler for 200-bp K562 regulatory DNA.",
        "",
        f"Target grammar ({constraints.name}) -- every element must be satisfied:",
        element_lines,
        "",
        "Sampler contract:",
        "  - You must return a PARTITION of all constrained positions into blocks.",
        "  - Within a block, a single shared Bernoulli(w_b) draw decides whether the "
        "whole block adopts its target values this step (coherent adoption).",
        "  - Across blocks, those decisions are independent.",
        "  - w_b is derived from the block's own feasibility score; larger blocks are "
        "calibrated so a fully-masked block receives the same reference weight.",
        "  - Reveals are IRREVERSIBLE: one wrong base at a constrained position can "
        "never be corrected, and that sequence can no longer satisfy the grammar.",
        "  - Every position keeps its marginal reveal probability regardless of what "
        "you choose, so an unhelpful partition costs quality, not validity.",
        "",
        "Trade-off to reason about: putting mutually-constraining positions in one "
        "block makes them commit together (avoiding half-finished elements), but a "
        "larger block is adopted less often per step and is more disruptive to the "
        "surrounding flanking context.",
    ]
    if excerpt:
        parts += ["", "Source excerpt:", excerpt.strip()]
    parts += [
        "",
        "Validation summaries of structural baselines already measured:",
        json.dumps(baselines, indent=2),
        "",
        f"Propose exactly {budget} diverse candidate block structures as a JSON object:",
        '{"model": "<model-name>", "candidates": [{"name": "block_0", '
        '"blocks": [[92, 93, 94], [104, 105, 106, 107]], "abort": "block", '
        '"rationale": "<brief>"}]}',
        "",
        '"abort" is one of "block" (stop tilting only the block holding a visible '
        'mismatch), "global" (stop tilting everywhere once any element is broken), '
        'or "none".',
    ]
    return "\n".join(parts)
