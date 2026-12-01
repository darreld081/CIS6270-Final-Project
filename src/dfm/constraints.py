"""Multi-element regulatory grammars for structured discrete generation (Stage 3).

Generalizes the single composite :class:`~dfm.motif.MotifSpec` (one two-half motif at
a fixed placement) to a :class:`ConstraintSet`: several independently-placed sequence
elements that must all be satisfied simultaneously. This is the object a programmed
:class:`~dfm.blocks.BlockStructure` partitions into jointly-jumped blocks.

The single-motif case is preserved exactly: :meth:`ConstraintSet.from_motif_spec`
produces a two-element grammar (half1, half2) whose ``positions`` and ``target_ids``
agree position-for-position with ``MotifSpec.positions`` / ``MotifSpec.target_ids``,
so existing samplers, metrics and saved results remain comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .alphabet import SEQ_LENGTH, encode, is_valid
from .motif import MotifSpec

__all__ = ["Element", "ConstraintSet", "default_tal1_grammar", "composite_plus_gata_grammar"]


@dataclass(frozen=True)
class Element:
    """One contiguous constrained element: ``motif`` placed at ``start``."""

    name: str
    motif: str
    start: int

    def __post_init__(self) -> None:
        mot = self.motif.upper()
        object.__setattr__(self, "motif", mot)
        if not is_valid(mot, allow_mask=False):
            raise ValueError(f"element {self.name!r} motif must be ACGT, got {self.motif!r}")
        if self.start < 0:
            raise ValueError(f"element {self.name!r} start must be >= 0, got {self.start}")
        if not self.name:
            raise ValueError("element name must be non-empty")

    @property
    def length(self) -> int:
        return len(self.motif)

    @property
    def positions(self) -> tuple[int, ...]:
        return tuple(range(self.start, self.start + self.length))

    @property
    def target_ids(self) -> np.ndarray:
        return encode(self.motif)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "motif": self.motif, "start": self.start}


@dataclass(frozen=True)
class ConstraintSet:
    """A grammar of several elements that must all be satisfied in one sequence.

    Positions are kept in *element order* (not sorted) so that a grammar built from a
    :class:`MotifSpec` reproduces that spec's own position ordering.
    """

    elements: tuple[Element, ...]
    seq_length: int = SEQ_LENGTH
    name: str = "grammar"

    def __post_init__(self) -> None:
        if not self.elements:
            raise ValueError("ConstraintSet requires at least one element")
        names = [e.name for e in self.elements]
        if len(set(names)) != len(names):
            raise ValueError(f"element names must be unique, got {names}")
        seen: set[int] = set()
        for e in self.elements:
            if e.start + e.length > self.seq_length:
                raise ValueError(
                    f"element {e.name!r} spans [{e.start}, {e.start + e.length}) "
                    f"which exceeds seq_length={self.seq_length}"
                )
            overlap = seen & set(e.positions)
            if overlap:
                raise ValueError(
                    f"element {e.name!r} overlaps earlier elements at positions {sorted(overlap)}"
                )
            seen.update(e.positions)

    # --- position / target views -------------------------------------------------

    @property
    def positions(self) -> tuple[int, ...]:
        out: list[int] = []
        for e in self.elements:
            out.extend(e.positions)
        return tuple(out)

    @property
    def target_ids(self) -> np.ndarray:
        return np.concatenate([e.target_ids for e in self.elements])

    @property
    def num_positions(self) -> int:
        return sum(e.length for e in self.elements)

    @property
    def position_index(self) -> dict[int, int]:
        """Absolute sequence position -> local index into :attr:`positions`."""
        return {p: i for i, p in enumerate(self.positions)}

    def element_local_indices(self) -> list[tuple[int, ...]]:
        """Local indices into :attr:`positions` for each element, in element order."""
        out: list[tuple[int, ...]] = []
        offset = 0
        for e in self.elements:
            out.append(tuple(range(offset, offset + e.length)))
            offset += e.length
        return out

    @property
    def span(self) -> tuple[int, int]:
        pos = self.positions
        return (min(pos), max(pos) + 1)

    # --- evaluation ---------------------------------------------------------------

    def matches(self, sequences: np.ndarray) -> dict[str, np.ndarray]:
        """Per-sequence boolean match arrays per element plus the conjunction ``all``."""
        arr = np.asarray(sequences)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"expected non-empty (N, L) array, got shape {arr.shape}")
        if arr.shape[1] != self.seq_length:
            raise ValueError(
                f"sequence length {arr.shape[1]} does not match seq_length={self.seq_length}"
            )
        out: dict[str, np.ndarray] = {}
        all_ok = np.ones(arr.shape[0], dtype=bool)
        for e in self.elements:
            ok = (arr[:, list(e.positions)] == e.target_ids[None, :]).all(axis=1)
            out[e.name] = ok
            all_ok &= ok
        out["all"] = all_ok
        return out

    def hit_rates(self, sequences: np.ndarray) -> dict[str, float]:
        """Grammar hit rate (all elements) plus per-element hit rates."""
        matches = self.matches(sequences)
        rates = {f"{k}_hit_rate": float(v.mean()) for k, v in matches.items() if k != "all"}
        rates["hit_rate"] = float(matches["all"].mean())
        return rates

    # --- construction / serialization ---------------------------------------------

    @classmethod
    def from_motif_spec(cls, spec: MotifSpec, name: str | None = None) -> ConstraintSet:
        """Two-element grammar (half1, half2) equivalent to ``spec``."""
        h2_start = spec.start + len(spec.half1) + spec.spacer
        return cls(
            elements=(
                Element(name="half1", motif=spec.half1, start=spec.start),
                Element(name="half2", motif=spec.half2, start=h2_start),
            ),
            seq_length=spec.seq_length,
            name=name or spec.name,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seq_length": self.seq_length,
            "elements": [e.to_dict() for e in self.elements],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ConstraintSet:
        return cls(
            elements=tuple(
                Element(name=e["name"], motif=e["motif"], start=int(e["start"]))
                for e in payload["elements"]
            ),
            seq_length=int(payload.get("seq_length", SEQ_LENGTH)),
            name=str(payload.get("name", "grammar")),
        )


def default_tal1_grammar(
    start: int = 92, spacer: int = 9, seq_length: int = SEQ_LENGTH
) -> ConstraintSet:
    """The existing CTG-N{spacer}-GATA composite, expressed as a two-element grammar."""
    from .motif import default_tal1_motif

    return ConstraintSet.from_motif_spec(
        default_tal1_motif(start=start, spacer=spacer, seq_length=seq_length)
    )


def composite_plus_gata_grammar(seq_length: int = SEQ_LENGTH) -> ConstraintSet:
    """Multi-element grammar: the TAL1 composite plus a distal GATA core.

    Three elements with non-trivial block structure: the two composite halves are
    mutually constraining at fixed spacing, while the distal element is independent.
    """
    return ConstraintSet(
        elements=(
            Element(name="ebox", motif="CTG", start=92),
            Element(name="gata_core", motif="GATA", start=104),
            Element(name="gata_distal", motif="GATA", start=40),
        ),
        seq_length=seq_length,
        name="ebox_gata_plus_distal_gata",
    )
