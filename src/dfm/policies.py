"""Coupling policies rho_psi(t, m1, m2, r) in [0, 1] under equal validation budgets.

Implements a sandboxed AST evaluator so constant, hand-written, simple searched,
and offline LLM-proposed policies all share the exact same permitted inputs,
expression-size limit, and [0, 1] clamping (Sections 4.2 and 5.4).

Permitted runtime variables:
    t  : current flow time in [0, 1]
    m1 : remaining masked positions in motif half 1 (e.g., CTG)
    m2 : remaining masked positions in motif half 2 (e.g., GATA)
    r  : current denoiser product probability for motif completion (0 on mismatch)

The sampler independently enforces ``rho = 0`` whenever ``|B| < 2`` or ``r == 0``.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .motif import MotifSpec

__all__ = [
    "PERMITTED_VARS",
    "DEFAULT_MAX_AST_NODES",
    "DEFAULT_POLICY_BUDGET",
    "MOTIF_SOURCE_EXCERPTS",
    "PolicyValidationError",
    "ExpressionPolicy",
    "PolicySpec",
    "constant_candidates",
    "hand_written_candidates",
    "simple_searched_candidates",
    "build_llm_prompt",
    "load_llm_candidates",
    "select_best_policy",
]

PERMITTED_VARS = frozenset({"t", "m1", "m2", "r"})
DEFAULT_MAX_AST_NODES = 40
DEFAULT_POLICY_BUDGET = 8

_SAFE_EPS = 1e-12

# Concise source excerpts from Kassouf et al. (2010) and task setup for offline LLM prompting.
MOTIF_SOURCE_EXCERPTS = (
    "Source excerpt (Kassouf et al., Genome Research 2010, erythroid TAL1 targets): "
    "A composite E-box/GATA motif consisting of a short half-site (CTG, 3 bp) separated "
    "by a 9-bp unconstrained spacer from a GATA core (GATA, 4 bp) defines a coordinated "
    "two-half binding pattern. Because both halves must be satisfied at exact spacing "
    "while sitting inside accessible regulatory chromatin (200-bp K562 DHS DNA), "
    "revealing motif positions asynchronously risks early irreversible base mismatches, "
    "whereas revealing all motif sites too early at t~0 denies the denoiser flanking "
    "context needed for natural motif-flank integration."
)


class PolicyValidationError(ValueError):
    """Raised when a candidate policy expression violates grammar or size limits."""


def _count_ast_nodes(tree: ast.AST) -> int:
    return sum(1 for _ in ast.walk(tree))


def _as_tensor(val: Tensor | float | int | bool, ref: Tensor) -> Tensor:
    if isinstance(val, Tensor):
        return val.to(device=ref.device, dtype=torch.float64)
    return torch.full_like(ref, float(val), dtype=torch.float64)


def _as_bool_tensor(val: Tensor | bool | float | int, ref: Tensor) -> Tensor:
    if isinstance(val, Tensor):
        return val.to(device=ref.device, dtype=torch.bool)
    return torch.full(ref.shape, bool(val), device=ref.device, dtype=torch.bool)


class ExpressionPolicy:
    """Validated, sandboxed AST policy callable ``(t_k, m1, m2, r) -> rho``."""

    _ALLOWED_FUNCS = frozenset(
        {"min", "max", "abs", "clip", "log", "exp", "sqrt", "where"}
    )

    def __init__(
        self,
        expr: str,
        *,
        name: str = "expr_policy",
        family: str = "custom",
        max_ast_nodes: int = DEFAULT_MAX_AST_NODES,
    ) -> None:
        if not isinstance(expr, str) or not expr.strip():
            raise PolicyValidationError("expression must be a non-empty string")
        self.expr = expr.strip()
        self.name = name
        self.family = family
        self.max_ast_nodes = max_ast_nodes

        try:
            tree = ast.parse(self.expr, mode="eval")
        except SyntaxError as exc:
            raise PolicyValidationError(f"syntax error in policy expression: {exc}") from exc

        self.ast_nodes = _count_ast_nodes(tree)
        if self.ast_nodes > max_ast_nodes:
            raise PolicyValidationError(
                f"expression has {self.ast_nodes} AST nodes, exceeding limit {max_ast_nodes}"
            )

        self._validate_node(tree.body)
        self._body = tree.body

    def _validate_node(self, node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise PolicyValidationError(
                    f"only numeric constants are allowed, got {type(node.value).__name__}"
                )
            return

        if isinstance(node, ast.Name):
            if node.id not in PERMITTED_VARS:
                raise PolicyValidationError(
                    f"variable {node.id!r} not in permitted inputs {sorted(PERMITTED_VARS)}"
                )
            return

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
                raise PolicyValidationError(f"disallowed unary operator: {type(node.op).__name__}")
            self._validate_node(node.operand)
            return

        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                raise PolicyValidationError(
                    f"disallowed binary operator: {type(node.op).__name__}"
                )
            self._validate_node(node.left)
            self._validate_node(node.right)
            return

        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, (ast.And, ast.Or)):
                raise PolicyValidationError(f"disallowed bool operator: {type(node.op).__name__}")
            for val in node.values:
                self._validate_node(val)
            return

        if isinstance(node, ast.Compare):
            for op in node.ops:
                if not isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
                    raise PolicyValidationError(
                        f"disallowed comparison operator: {type(op).__name__}"
                    )
            self._validate_node(node.left)
            for comp in node.comparators:
                self._validate_node(comp)
            return

        if isinstance(node, ast.IfExp):
            self._validate_node(node.test)
            self._validate_node(node.body)
            self._validate_node(node.orelse)
            return

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in self._ALLOWED_FUNCS:
                raise PolicyValidationError(
                    f"disallowed function call; permitted: {sorted(self._ALLOWED_FUNCS)}"
                )
            if node.keywords:
                raise PolicyValidationError("keyword arguments are not permitted in policy calls")
            expected_arity = {
                "abs": (1,),
                "log": (1,),
                "exp": (1,),
                "sqrt": (1,),
                "min": (2,),
                "max": (2,),
                "clip": (3,),
                "where": (3,),
            }[node.func.id]
            if len(node.args) not in expected_arity:
                raise PolicyValidationError(
                    f"{node.func.id}() expects {expected_arity} args, got {len(node.args)}"
                )
            for arg in node.args:
                self._validate_node(arg)
            return

        raise PolicyValidationError(f"disallowed AST syntax: {type(node).__name__}")

    def _eval_node(self, node: ast.AST, env: dict[str, Tensor], ref: Tensor) -> Tensor:
        if isinstance(node, ast.Constant):
            return _as_tensor(float(node.value), ref)

        if isinstance(node, ast.Name):
            return env[node.id]

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, env, ref)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.Not):
                return (~_as_bool_tensor(operand, ref)).to(torch.float64)

        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, env, ref)
            right = self._eval_node(node.right, env, ref)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                safe_denom = torch.where(
                    right.abs() < _SAFE_EPS,
                    torch.where(right < 0, -torch.full_like(right, _SAFE_EPS), torch.full_like(right, _SAFE_EPS)),
                    right,
                )
                return left / safe_denom
            if isinstance(node.op, ast.Pow):
                return torch.pow(left.clamp(min=_SAFE_EPS), right.clamp(-10.0, 10.0))

        if isinstance(node, ast.BoolOp):
            acc = _as_bool_tensor(self._eval_node(node.values[0], env, ref), ref)
            for val in node.values[1:]:
                rhs = _as_bool_tensor(self._eval_node(val, env, ref), ref)
                acc = acc & rhs if isinstance(node.op, ast.And) else acc | rhs
            return acc.to(torch.float64)

        if isinstance(node, ast.Compare):
            left = self._eval_node(node.left, env, ref)
            acc = torch.ones(ref.shape, device=ref.device, dtype=torch.bool)
            for op, comp in zip(node.ops, node.comparators):
                right = self._eval_node(comp, env, ref)
                if isinstance(op, ast.Lt):
                    c = left < right
                elif isinstance(op, ast.LtE):
                    c = left <= right
                elif isinstance(op, ast.Gt):
                    c = left > right
                elif isinstance(op, ast.GtE):
                    c = left >= right
                elif isinstance(op, ast.Eq):
                    c = left == right
                elif isinstance(op, ast.NotEq):
                    c = left != right
                else:
                    raise PolicyValidationError(f"unsupported comparison: {type(op).__name__}")
                acc = acc & c
                left = right
            return acc.to(torch.float64)

        if isinstance(node, ast.IfExp):
            cond = _as_bool_tensor(self._eval_node(node.test, env, ref), ref)
            body = self._eval_node(node.body, env, ref)
            orelse = self._eval_node(node.orelse, env, ref)
            return torch.where(cond, body, orelse)

        if isinstance(node, ast.Call):
            fname = node.func.id  # type: ignore[attr-defined]
            args = [self._eval_node(arg, env, ref) for arg in node.args]
            if fname == "abs":
                return args[0].abs()
            if fname == "log":
                return torch.log(args[0].clamp(min=_SAFE_EPS))
            if fname == "exp":
                return torch.exp(args[0].clamp(-20.0, 20.0))
            if fname == "sqrt":
                return torch.sqrt(args[0].clamp(min=0.0))
            if fname == "min":
                return torch.minimum(args[0], args[1])
            if fname == "max":
                return torch.maximum(args[0], args[1])
            if fname == "clip":
                return torch.minimum(torch.maximum(args[0], args[1]), args[2])
            if fname == "where":
                return torch.where(_as_bool_tensor(args[0], ref), args[1], args[2])

        raise PolicyValidationError(f"cannot evaluate AST node {type(node).__name__}")

    def __call__(self, t_k: float, m1: Tensor, m2: Tensor, r: Tensor) -> Tensor:
        ref = r.to(torch.float64)
        env = {
            "t": torch.full_like(ref, float(t_k), dtype=torch.float64),
            "m1": m1.to(device=ref.device, dtype=torch.float64),
            "m2": m2.to(device=ref.device, dtype=torch.float64),
            "r": ref,
        }
        out = self._eval_node(self._body, env, ref)
        out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
        return out.clamp(0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "expr": self.expr,
            "ast_nodes": self.ast_nodes,
        }


@dataclass(frozen=True)
class PolicySpec:
    """Serializable candidate policy definition."""

    name: str
    family: str
    expr: str

    def compile(self, max_ast_nodes: int = DEFAULT_MAX_AST_NODES) -> ExpressionPolicy:
        return ExpressionPolicy(
            self.expr, name=self.name, family=self.family, max_ast_nodes=max_ast_nodes
        )


def constant_candidates(budget: int = DEFAULT_POLICY_BUDGET) -> list[PolicySpec]:
    """Grid of constant-rho policies in [0, 1] matching the candidate budget."""
    if budget < 1:
        raise ValueError(f"budget must be positive, got {budget}")
    if budget == 1:
        grid = [1.0]
    else:
        grid = [round(float(x), 4) for x in np.linspace(0.0, 1.0, budget)]
    return [
        PolicySpec(name=f"const_{val:.2f}", family="constant", expr=f"{val}")
        for val in grid
    ]


def hand_written_candidates(budget: int = DEFAULT_POLICY_BUDGET) -> list[PolicySpec]:
    """Mechanistically motivated hand-written policies using the same grammar."""
    pool = [
        PolicySpec(
            name="hw_both_halves",
            family="hand_written",
            expr="1.0 if (m1 > 0 and m2 > 0) else 0.25",
        ),
        PolicySpec(
            name="hw_context_delay",
            family="hand_written",
            expr="0.0 if t < 0.2 else (0.9 if (m1 > 0 and m2 > 0) else 0.3)",
        ),
        PolicySpec(
            name="hw_mid_window",
            family="hand_written",
            expr="0.95 if (t >= 0.15 and t <= 0.75) else 0.2",
        ),
        PolicySpec(
            name="hw_ramp_up",
            family="hand_written",
            expr="clip(1.5 * t, 0.0, 1.0)",
        ),
        PolicySpec(
            name="hw_ramp_down",
            family="hand_written",
            expr="clip(1.0 - 0.8 * t, 0.0, 1.0)",
        ),
        PolicySpec(
            name="hw_mass_gated",
            family="hand_written",
            expr="0.9 if r >= 0.0001 else 0.2",
        ),
        PolicySpec(
            name="hw_remaining_scaled",
            family="hand_written",
            expr="clip((m1 + m2) / 7.0, 0.1, 1.0)",
        ),
        PolicySpec(
            name="hw_late_rescue",
            family="hand_written",
            expr="0.25 if t < 0.35 else (1.0 if (m1 + m2) >= 2 else 0.0)",
        ),
    ]
    if budget > len(pool):
        raise ValueError(f"hand_written_candidates has {len(pool)} rules, requested {budget}")
    return pool[:budget]


def simple_searched_candidates(
    budget: int = DEFAULT_POLICY_BUDGET,
    seed: int = 0,
) -> list[PolicySpec]:
    """Simple random-search policy baseline over linear and threshold templates.

    Uses the exact same inputs, AST size limit, and validation budget as
    constant, hand-written, and LLM families.
    """
    if budget < 1:
        raise ValueError(f"budget must be positive, got {budget}")
    rng = np.random.default_rng(seed)
    candidates: list[PolicySpec] = []
    for idx in range(budget):
        mode = idx % 3
        if mode == 0:
            # Time-window threshold rule
            t_lo = round(float(rng.uniform(0.05, 0.40)), 2)
            t_hi = round(float(rng.uniform(max(t_lo + 0.15, 0.50), 0.95)), 2)
            hi_val = round(float(rng.uniform(0.55, 1.0)), 2)
            lo_val = round(float(rng.uniform(0.0, 0.45)), 2)
            expr = f"{hi_val} if (t >= {t_lo} and t <= {t_hi}) else {lo_val}"
        elif mode == 1:
            # Linear schedule in time and remaining motif fraction
            a = round(float(rng.uniform(-0.3, 0.7)), 2)
            b = round(float(rng.uniform(-0.8, 1.2)), 2)
            c = round(float(rng.uniform(-0.5, 1.0)), 2)
            expr = f"clip({a} + {b} * t + {c} * ((m1 + m2) / 7.0), 0.0, 1.0)"
        else:
            # Mass- and half-completion-gated rule
            log_r_thresh = round(float(rng.uniform(-5.0, -2.0)), 2)
            r_thresh = float(f"{10.0 ** log_r_thresh:.2e}")
            hi_val = round(float(rng.uniform(0.6, 1.0)), 2)
            lo_val = round(float(rng.uniform(0.0, 0.4)), 2)
            expr = f"{hi_val} if (r >= {r_thresh} and m1 > 0 and m2 > 0) else {lo_val}"
        candidates.append(PolicySpec(name=f"search_{idx}", family="searched", expr=expr))
    return candidates


def build_llm_prompt(
    spec: MotifSpec,
    validation_summary: dict[str, Any],
    *,
    include_excerpts: bool = True,
    num_candidates: int = DEFAULT_POLICY_BUDGET,
    max_ast_nodes: int = DEFAULT_MAX_AST_NODES,
) -> str:
    """Build a reproducible offline prompt for one budgeted batch of LLM rules."""
    parts = [
        "You are designing coupling policies rho(t, m1, m2, r) in [0, 1] for a masked "
        "Discrete Flow Matching (DFM) DNA sampler.",
        f"Target motif: half1={spec.half1} (len {len(spec.half1)}), spacer={spec.spacer} bp, "
        f"half2={spec.half2} (len {len(spec.half2)}), start={spec.start} on length-{spec.seq_length} K562 DNA.",
        "Role of rho: at each step with >=2 masked motif positions and no visible mismatch (r > 0), "
        "with probability rho all remaining masked motif positions share one Bernoulli(d_k) reveal coin; "
        "with probability 1 - rho they reveal independently. Per-site mask survival 1 - t_k is preserved.",
    ]
    if include_excerpts:
        parts.append(MOTIF_SOURCE_EXCERPTS)
    parts.extend(
        [
            "Validation summaries from unguided, independent guidance, clamp, and overwrite baselines:",
            json.dumps(validation_summary, indent=2),
            f"Propose exactly {num_candidates} diverse candidate rules as a JSON object:",
            '{"model": "<model-name>", "include_excerpts": '
            + ("true" if include_excerpts else "false")
            + ', "candidates": [{"name": "llm_0", "expr": "<expression>", "rationale": "<brief>"}]}',
            f"STRICT RULES for each expr: single Python expression using ONLY variables "
            f"{sorted(PERMITTED_VARS)}, numeric constants, +, -, *, /, **, comparisons, "
            f"and/or/not, inline `a if cond else b`, and functions "
            f"{sorted(ExpressionPolicy._ALLOWED_FUNCS)}. Maximum {max_ast_nodes} AST nodes. "
            f"Return values in [0, 1]. Invalid expressions are rejected and still count against the budget.",
        ]
    )
    return "\n\n".join(parts)


def load_llm_candidates(
    path: Path | str,
    *,
    budget: int = DEFAULT_POLICY_BUDGET,
    max_ast_nodes: int = DEFAULT_MAX_AST_NODES,
    family: str = "llm",
) -> tuple[list[ExpressionPolicy], list[dict[str, str]], dict[str, Any]]:
    """Load and validate a budgeted batch of offline LLM-proposed rules from JSON.

    Rejects invalid expressions and counts them against ``budget`` (Section 4.2).
    Returns ``(valid_policies, rejected_records, metadata)``.
    """
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_items = blob.get("candidates", [])[:budget]

    valid: list[ExpressionPolicy] = []
    rejected: list[dict[str, str]] = []
    for idx, item in enumerate(raw_items):
        name = str(item.get("name", f"{family}_{idx}"))
        expr = str(item.get("expr", ""))
        try:
            pol = ExpressionPolicy(
                expr, name=name, family=family, max_ast_nodes=max_ast_nodes
            )
            valid.append(pol)
        except PolicyValidationError as exc:
            rejected.append({"name": name, "expr": expr, "error": str(exc)})

    metadata = {
        "source_file": str(path),
        "model": blob.get("model", "unknown"),
        "include_excerpts": blob.get("include_excerpts"),
        "proposal_budget": budget,
        "num_submitted": len(raw_items),
        "num_valid": len(valid),
        "num_rejected": len(rejected),
    }
    return valid, rejected, metadata


def select_best_policy(
    candidate_results: list[dict[str, Any]],
    unguided_metrics: dict[str, Any],
    *,
    kmer_k: str = "4",
    max_outside_jsd_delta: float = 0.005,
    max_diversity_drop: float = 0.02,
    objective: str = "hit_rate",
) -> dict[str, Any]:
    """Select the winning policy on validation subject to Section 5.4 tolerances.

    Each item in ``candidate_results`` must contain ``name``, ``expr``, and
    ``summary`` (with ``hit_rate_mean``, ``outside_kmer_jsd_mean``,
    ``diversity_mean``, and optionally ``fbd_mean`` and ``spanning_kmer_jsd_mean``).
    """
    if not candidate_results:
        return {
            "winner": None,
            "any_feasible": False,
            "tolerances": {
                "kmer_k": kmer_k,
                "max_outside_jsd_delta": max_outside_jsd_delta,
                "max_diversity_drop": max_diversity_drop,
                "objective": objective,
            },
            "reason": "no valid candidates provided",
        }

    base_out_jsd = float(unguided_metrics["outside_kmer_jsd_mean"][kmer_k])
    base_div = float(unguided_metrics["diversity_mean"])

    feasible: list[dict[str, Any]] = []
    for cand in candidate_results:
        s = cand["summary"]
        out_delta = float(s["outside_kmer_jsd_mean"][kmer_k]) - base_out_jsd
        div_drop = base_div - float(s["diversity_mean"])
        ok = (out_delta <= max_outside_jsd_delta) and (div_drop <= max_diversity_drop)
        cand["feasible"] = bool(ok)
        cand["outside_jsd_delta"] = out_delta
        cand["diversity_drop"] = div_drop
        if ok:
            feasible.append(cand)

    def _score(cand: dict[str, Any]) -> tuple[float, ...]:
        s = cand["summary"]
        hit = float(s["hit_rate_mean"])
        span_jsd = float(s["spanning_kmer_jsd_mean"][kmer_k])
        fbd_val = float(s["fbd_mean"]) if s.get("fbd_mean") is not None else 0.0
        if objective == "hit_rate":
            # Primary: maximize hit rate; tie-break by lower FBD, then lower spanning JSD
            return (hit, -fbd_val, -span_jsd)
        if objective == "context_aware":
            # Penalize FBD and spanning JSD alongside hit rate
            return (hit - 0.1 * fbd_val - 2.0 * span_jsd, hit)
        raise ValueError(f"unknown selection objective: {objective!r}")

    pool = feasible if feasible else candidate_results
    winner = max(pool, key=_score)
    return {
        "winner": {
            "name": winner["name"],
            "family": winner.get("family", "unknown"),
            "expr": winner["expr"],
            "feasible": winner["feasible"],
            "summary": winner["summary"],
        },
        "any_feasible": bool(feasible),
        "num_feasible": len(feasible),
        "num_candidates": len(candidate_results),
        "tolerances": {
            "kmer_k": kmer_k,
            "max_outside_jsd_delta": max_outside_jsd_delta,
            "max_diversity_drop": max_diversity_drop,
            "objective": objective,
        },
    }
