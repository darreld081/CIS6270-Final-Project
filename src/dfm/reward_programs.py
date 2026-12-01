"""LLM-authored *objectives* -- the De Santi-style control arm (Stage 3).

`LLM-to-Flow Distillation` has an LLM translate a natural-language goal into the
objective a generator is steered toward. This module implements that as a control for
the structure-programming method: given the same natural-language goal, the model emits
a :class:`~dfm.constraints.ConstraintSet` -- *its own guess at what sequence content the
goal implies* -- which is then sampled with the fixed ``one_block`` kernel.

The comparison is only meaningful because the two arms are scored identically: samples
are always evaluated against the **intended** grammar, never against the objective the
model authored. A model that invents the wrong motif, the wrong spacing or the wrong
placement therefore scores poorly, which is exactly what the control is meant to expose.

Both arms also receive the same prompt budget and the same natural-language goal; the
only difference is what the model is asked to produce.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .constraints import ConstraintSet, Element

__all__ = [
    "RewardProgramError",
    "DEFAULT_GOAL",
    "load_reward_programs",
    "build_reward_prompt",
    "describe_objective_error",
]


class RewardProgramError(ValueError):
    """Raised when an LLM-authored objective is not a usable constraint set."""


# The natural-language goal handed to *both* arms. It describes the biology, never the
# positions or the motif strings, so translating it into an objective is real work.
DEFAULT_GOAL = (
    "Design 200-bp K562 erythroid regulatory DNA bound by the TAL1/GATA1 complex: a "
    "composite E-box/GATA element in the middle of the sequence, where a short E-box "
    "half-site is followed after a fixed short spacer by a GATA core, plus one "
    "additional independent GATA core further upstream in the first half of the "
    "sequence."
)


def load_reward_programs(
    path: str | Path,
    *,
    seq_length: int,
    budget: int | None = None,
) -> tuple[list[ConstraintSet], dict[str, Any]]:
    """Load LLM-authored objectives from JSON, validating each.

    File format::

        {"model": "...", "candidates": [
            {"name": "reward_0",
             "elements": [{"name": "ebox", "motif": "CAGCTG", "start": 90}, ...],
             "rationale": "..."}]}

    As with block programs, invalid candidates are recorded rather than repaired: the
    rejection count is itself a result.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    candidates = payload.get("candidates", [])
    if budget is not None:
        candidates = candidates[:budget]

    accepted: list[ConstraintSet] = []
    rejected: list[dict[str, str]] = []
    for idx, cand in enumerate(candidates):
        name = str(cand.get("name", f"reward_{idx}"))
        try:
            elements = cand["elements"]
            if not isinstance(elements, list) or not elements:
                raise RewardProgramError("'elements' must be a non-empty list")
            constraints = ConstraintSet(
                elements=tuple(
                    Element(
                        name=str(e.get("name", f"e{j}")),
                        motif=str(e["motif"]),
                        start=int(e["start"]),
                    )
                    for j, e in enumerate(elements)
                ),
                seq_length=seq_length,
                name=name,
            )
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append({"name": name, "reason": str(exc)})
            continue
        accepted.append(constraints)

    meta = {
        "source_file": str(path),
        "model": payload.get("model"),
        "num_submitted": len(candidates),
        "num_valid": len(accepted),
        "num_rejected": len(rejected),
        "rejected": rejected,
    }
    return accepted, meta


def describe_objective_error(
    authored: ConstraintSet, intended: ConstraintSet
) -> dict[str, Any]:
    """How far an authored objective is from the intended grammar.

    Reports exact position-and-base agreement, so a near-miss (right motif, wrong
    placement) is distinguishable from a wrong motif.
    """
    want = dict(zip(intended.positions, [int(v) for v in intended.target_ids], strict=True))
    got = dict(zip(authored.positions, [int(v) for v in authored.target_ids], strict=True))
    agree = sum(1 for p, v in want.items() if got.get(p) == v)
    return {
        "authored_name": authored.name,
        "authored_elements": [e.to_dict() for e in authored.elements],
        "num_intended_positions": len(want),
        "num_authored_positions": len(got),
        "positions_agreeing": agree,
        "fraction_intended_covered": agree / len(want) if want else 0.0,
        "exact_match": agree == len(want) and len(got) == len(want),
    }


def build_reward_prompt(
    goal: str,
    baselines: dict[str, Any],
    *,
    seq_length: int,
    budget: int = 8,
    excerpt: str | None = None,
) -> str:
    """Prompt for the control arm: translate the goal into the generator's objective.

    Deliberately mirrors the structure prompt in length, budget and supplied evidence,
    and withholds the same thing the structure prompt supplies -- here the model must
    produce the target content itself, and is told nothing about block structure.
    """
    parts = [
        "You are specifying the OBJECTIVE for a masked Discrete Flow Matching sampler "
        f"that generates {seq_length}-bp DNA.",
        "",
        "Natural-language goal:",
        f"  {goal}",
        "",
        "Sampler contract:",
        "  - The objective is a set of exact sequence elements, each a short ACGT "
        "string placed at an exact start index.",
        "  - At each step the sampler tilts toward completing those elements, in "
        "proportion to how probable the denoiser already finds them.",
        "  - Reveals are IRREVERSIBLE: a wrong base at a targeted position can never "
        "be corrected.",
        "  - Elements must not overlap and must fit inside the sequence.",
    ]
    if excerpt:
        parts += ["", "Source excerpt:", excerpt.strip()]
    parts += [
        "",
        "Validation summaries of baselines already measured:",
        json.dumps(baselines, indent=2),
        "",
        f"Propose exactly {budget} diverse candidate objectives as a JSON object:",
        # The placeholder deliberately uses filler content: this arm must derive the
        # motifs and placements from the goal, so the example must not contain them.
        '{"model": "<model-name>", "candidates": [{"name": "reward_0", "elements": '
        '[{"name": "<element-name>", "motif": "<ACGT>", "start": <int>}], '
        '"rationale": "<brief>"}]}',
    ]
    return "\n".join(parts)
