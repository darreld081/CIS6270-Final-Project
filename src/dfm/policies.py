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
The opt-in two-output variant also controls bounded gamma and exposes geometric
target confidence q, nominal guidance weight w, normalized entropy, and p_min.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .motif import MotifSpec

__all__ = [
    "PERMITTED_VARS",
    "CONTROL_VARS",
    "DEFAULT_GAMMA_MAX",
    "DEFAULT_MAX_AST_NODES",
    "DEFAULT_POLICY_BUDGET",
    "MOTIF_SOURCE_EXCERPTS",
    "PolicyValidationError",
    "ExpressionPolicy",
    "AdaptiveExpressionPolicy",
    "PolicySpec",
    "constant_candidates",
    "hand_written_candidates",
    "simple_searched_candidates",
    "build_llm_prompt",
    "load_llm_candidates",
    "select_best_policy",
    "adaptive_constant_candidates",
    "adaptive_hand_written_candidates",
    "adaptive_searched_candidates",
    "policy_fingerprint",
]

PERMITTED_VARS = frozenset({"t", "m1", "m2", "r"})
CONTROL_VARS = PERMITTED_VARS | frozenset({"q", "w", "entropy", "p_min"})
DEFAULT_GAMMA_MAX = 250000.0
DEFAULT_MAX_AST_NODES = 40
DEFAULT_POLICY_BUDGET = 8

_SAFE_EPS = 1e-12

# Task-context paraphrase, not a verbatim quotation from the cited literature.
MOTIF_SOURCE_EXCERPTS = (
    "Biological context summary (motivated by Kassouf et al., Genome Research 2010; "
    "not a verbatim source quotation): "
    "A composite E-box/GATA motif consisting of a short half-site (CTG, 3 bp) separated "
    "by a 9-bp unconstrained spacer from a GATA core (GATA, 4 bp) defines a coordinated "
    "two-half binding pattern. Because both halves must be satisfied at exact spacing "
    "inside accessible regulatory chromatin (200-bp K562 DHS DNA), both motif completion "
    "and surrounding sequence statistics matter. Early reveals can introduce irreversible "
    "mismatches; later reveals have more flanking context. Whether synchronized reveals "
    "improve this tradeoff is an empirical question; prefer the measured validation evidence."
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
        permitted_vars: frozenset[str] = PERMITTED_VARS,
        output_bounds: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        if not isinstance(expr, str) or not expr.strip():
            raise PolicyValidationError("expression must be a non-empty string")
        self.expr = expr.strip()
        self.name = name
        self.family = family
        self.max_ast_nodes = max_ast_nodes
        if not permitted_vars <= CONTROL_VARS:
            raise PolicyValidationError("unknown policy inputs")
        self.permitted_vars = frozenset(permitted_vars)
        lo, hi = output_bounds
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise PolicyValidationError("invalid output bounds")
        self.output_bounds = (float(lo), float(hi))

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
        self.used_vars = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in self.permitted_vars}

    def _validate_node(self, node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise PolicyValidationError(
                    f"only numeric constants are allowed, got {type(node.value).__name__}"
                )
            return

        if isinstance(node, ast.Name):
            if node.id not in self.permitted_vars:
                raise PolicyValidationError(
                    f"variable {node.id!r} not in permitted inputs {sorted(self.permitted_vars)}"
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
        return self.evaluate_state({"t": t_k, "m1": m1, "m2": m2, "r": r})

    def evaluate_state(self, state: dict[str, Tensor | float]) -> Tensor:
        ref = torch.as_tensor(state["r"], dtype=torch.float64)
        missing = self.used_vars - set(state)
        if missing:
            raise ValueError(f"missing policy inputs: {sorted(missing)}")
        env = {name: _as_tensor(state[name], ref) for name in self.used_vars}
        out = self._eval_node(self._body, env, ref)
        lo, hi = self.output_bounds
        out = torch.nan_to_num(out, nan=lo, posinf=hi, neginf=lo)
        return out.clamp(lo, hi)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "expr": self.expr,
            "ast_nodes": self.ast_nodes,
        }


class AdaptiveExpressionPolicy:
    """Two safe expressions, each <= max_ast_nodes, sharing one observed state.

    ``expr`` returns rho in [0,1]; ``gamma_expr`` returns actual guidance strength
    in [0,gamma_max], not a multiplier. There is no mutable state or model access.
    """

    def __init__(self, expr: str, gamma_expr: str, *, name: str = "adaptive_policy",
                 family: str = "custom", gamma_max: float = DEFAULT_GAMMA_MAX,
                 max_ast_nodes: int = DEFAULT_MAX_AST_NODES):
        if not math.isfinite(gamma_max) or gamma_max <= 0:
            raise PolicyValidationError("gamma_max must be finite and positive")
        self.expr, self.gamma_expr, self.name, self.family = expr, gamma_expr, name, family
        self.gamma_max = float(gamma_max)
        self.rho_policy = ExpressionPolicy(expr, name=name, family=family,
            max_ast_nodes=max_ast_nodes, permitted_vars=CONTROL_VARS)
        self.gamma_policy = ExpressionPolicy(gamma_expr, name=name, family=family,
            max_ast_nodes=max_ast_nodes, permitted_vars=CONTROL_VARS,
            output_bounds=(0.0, gamma_max))
        self.expr = self.rho_policy.expr
        self.gamma_expr = self.gamma_policy.expr
        self.ast_nodes = self.rho_policy.ast_nodes + self.gamma_policy.ast_nodes

    def __call__(self, state: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        return self.rho_policy.evaluate_state(state), self.gamma_policy.evaluate_state(state)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "family": self.family, "expr": self.expr,
                "gamma_expr": self.gamma_expr, "gamma_max": self.gamma_max,
                "ast_nodes": self.ast_nodes}


def policy_fingerprint(expr: str, gamma_expr: str | None = None) -> str:
    if not isinstance(expr, str) or (gamma_expr is not None and not isinstance(gamma_expr, str)):
        raise TypeError("policy expressions must be strings")
    rho = ast.dump(ast.parse(expr.strip(), mode="eval"), include_attributes=False)
    if gamma_expr is None:
        return rho
    return rho + "|gamma=" + ast.dump(ast.parse(gamma_expr.strip(), mode="eval"), include_attributes=False)


@dataclass(frozen=True)
class PolicySpec:
    """Serializable candidate policy definition."""

    name: str
    family: str
    expr: str
    gamma_expr: str | None = None

    def compile(self, max_ast_nodes: int = DEFAULT_MAX_AST_NODES,
                gamma_max: float = DEFAULT_GAMMA_MAX) -> ExpressionPolicy | AdaptiveExpressionPolicy:
        if self.gamma_expr is not None:
            return AdaptiveExpressionPolicy(self.expr, self.gamma_expr, name=self.name,
                family=self.family, max_ast_nodes=max_ast_nodes, gamma_max=gamma_max)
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


def _guidance_bounds(gamma: float, gamma_max: float) -> None:
    if not (math.isfinite(gamma) and math.isfinite(gamma_max) and 0 < gamma <= gamma_max):
        raise ValueError("adaptive candidate generation requires 0 < nominal gamma <= gamma_max")


def adaptive_constant_candidates(budget: int = DEFAULT_POLICY_BUDGET, *, gamma: float,
                                 gamma_max: float = DEFAULT_GAMMA_MAX) -> list[PolicySpec]:
    """Explicit eight-pair baseline covering both controls, including rho=0."""
    _guidance_bounds(gamma, gamma_max)
    pool = [(0, gamma), (0, gamma / 2), (0, min(2 * gamma, gamma_max)),
             (0.15, gamma), (0.15, min(2 * gamma, gamma_max)), (0.5, gamma),
             (1.0, gamma), (0, gamma_max)]
    if not 1 <= budget <= 8:
        raise ValueError("adaptive constant baseline supports 1..8 candidates")
    # Do not waste slots when the nominal gamma already equals the cap.
    pool += [(rho, fraction * gamma_max) for rho in (0, 0.15, 0.5, 1.0)
             for fraction in (0, 0.25, 0.5, 0.75, 1.0)]
    pairs = list(dict.fromkeys(pool))
    return [PolicySpec(f"adaptive_const_{i}", "constant", str(rho), str(g))
            for i, (rho, g) in enumerate(pairs[:budget])]


def adaptive_hand_written_candidates(budget: int = DEFAULT_POLICY_BUDGET, *, gamma: float,
                                     gamma_max: float = DEFAULT_GAMMA_MAX) -> list[PolicySpec]:
    _guidance_bounds(gamma, gamma_max)
    rules = [
        ("0.0", f"{gamma} * (0.5 + 1.5 * t)"),
        ("0.1 if (t > 0.6 and m1 + m2 <= 3) else 0.0", f"{gamma} * (0.5 + 1.5 * t)"),
        ("0.1 if q > 0.3 else 0.0", f"{gamma} * (0.5 if entropy > 0.9 else 2.0)"),
        ("0.15 if (m1 > 0 and m2 > 0) else 0.0", f"{gamma} * (0.5 if t < 0.4 else 2.0)"),
        ("0.0", f"{gamma} * (2.0 if p_min < 0.1 else 0.5)"),
        ("0.1 * (1.0 - entropy)", f"{gamma} * (0.5 + 2.0 * (1.0 - w))"),
        ("0.2 if (t > 0.7 and m1 + m2 == 2) else 0.0", f"{gamma} * (1.0 if t < 0.7 else 4.0)"),
        ("0.0", f"{gamma_max} if (t > 0.8 and m1 + m2 > 0) else {gamma}"),
    ]
    if not 1 <= budget <= len(rules):
        raise ValueError("adaptive hand-written baseline supports 1..8 candidates")
    return [PolicySpec(f"adaptive_hw_{i}", "hand_written", rho, g)
            for i, (rho, g) in enumerate(rules[:budget])]


def adaptive_searched_candidates(budget: int = DEFAULT_POLICY_BUDGET, *, gamma: float,
                                 gamma_max: float = DEFAULT_GAMMA_MAX, seed: int = 0) -> list[PolicySpec]:
    """Seeded threshold/schedule search with the same features and output bounds."""
    _guidance_bounds(gamma, gamma_max)
    if budget < 1:
        raise ValueError("budget must be positive")
    rng = np.random.default_rng(seed)
    candidates = []
    for i in range(budget):
        cut = round(float(rng.uniform(0.1, 0.9)), 3)
        rho = round(float(rng.uniform(0.0, 1.0)), 3)
        low, high = [round(float(np.exp(rng.uniform(np.log(gamma * 0.1), np.log(gamma_max)))), 3)
                     for _ in range(2)]
        feature = ("t", "q", "w", "entropy", "p_min")[i % 5]
        rho_expr = f"{rho} if {feature} > {cut} else 0.0"
        gamma_expr = f"{low} if {feature} < {cut} else {high}"
        candidates.append(PolicySpec(f"adaptive_search_{i}", "searched", rho_expr, gamma_expr))
    return candidates


def build_llm_prompt(
    spec: MotifSpec,
    validation_summary: dict[str, Any],
    *,
    include_excerpts: bool = True,
    num_candidates: int = DEFAULT_POLICY_BUDGET,
    max_ast_nodes: int = DEFAULT_MAX_AST_NODES,
    gamma: float | None = None,
    num_steps: int | None = None,
    metric_contract: dict[str, Any] | None = None,
    feedback: list[dict[str, Any]] | None = None,
    round_index: int = 1,
    policy_controls: str = "rho",
    gamma_max: float = DEFAULT_GAMMA_MAX,
) -> str:
    """Build a reproducible offline prompt for one budgeted batch of LLM rules."""
    if policy_controls not in ("rho", "rho_gamma"):
        raise ValueError("policy_controls must be rho or rho_gamma")
    adaptive = policy_controls == "rho_gamma"
    if adaptive and (not math.isfinite(gamma_max) or gamma_max <= 0):
        raise ValueError("gamma_max must be positive and finite")
    parts = [
        "You are designing coupling policies rho(t, m1, m2, r) in [0, 1] for a masked "
        "Discrete Flow Matching (DFM) DNA sampler.",
        f"Target motif: half1={spec.half1} (len {len(spec.half1)}), spacer={spec.spacer} bp, "
        f"half2={spec.half2} (len {len(spec.half2)}), start={spec.start} on length-{spec.seq_length} K562 DNA.",
        "Role of rho: at each step with >=2 masked motif positions and no visible mismatch (r > 0), "
        "with probability rho all remaining masked motif positions share one Bernoulli(d_k) reveal coin; "
        "with probability 1 - rho they reveal independently. Per-site mask survival 1 - t_k is preserved.",
        "Inputs: t is flow time in [0,1]; m1 and m2 count still-masked positions in the first "
        "and second motif halves. r in [0,1] is the PRODUCT of target-base denoiser probabilities "
        "over remaining masked motif sites, and is zero on a visible mismatch. The sampler forces "
        "rho=0 if fewer than two sites remain or r=0. r is not a residual or an unnormalized score. "
        "For seven probabilities of 0.25, r=0.25**7, approximately 0.000061. log(r) may be useful "
        "for thresholds; the evaluator safely floors its argument at 1e-12.",
        f"Experiment settings: gamma={gamma if gamma is not None else 'not supplied'}, "
        f"denoiser calls K={num_steps if num_steps is not None else 'not supplied'}. "
        "Guidance target-mixture weight is gamma*r/(1+gamma*r). A rho=0 policy still uses joint "
        "base-value sampling Q_B when value=joint; it does not disable guidance.",
        "Search around the strongest measured baseline. Consider mostly-zero rules with small "
        "conditional departures in specific time/mask/probability states. Include low-coupling "
        "candidates and avoid assuming stronger coupling is better. Do not claim an improvement "
        "without measured evidence. Biological motivation is a hypothesis, not an empirical result.",
    ]
    if adaptive:
        parts.append(
            f"ADAPTIVE CONTROLS: propose expr for rho in [0,1] and gamma_expr for actual gamma "
            f"in [0,{gamma_max}], not a multiplier. Both use the same state and at most "
            f"{max_ast_nodes} AST nodes each ({2 * max_ast_nodes} total). The allowed inputs are "
            f"{sorted(CONTROL_VARS)}. q is the geometric mean target-base probability over masked "
            "motif sites; p_min is their minimum target probability; entropy is their mean "
            "categorical entropy divided by log(4), in [0,1]. w=nominal_gamma*r/(1+nominal_gamma*r) "
            "uses the FROZEN nominal gamma above, not your gamma_expr, so there is no circularity. "
            "q, p_min and entropy are zero when r=0. All features come from the current denoiser "
            "pass; no additional model calls are allowed. gamma_expr also applies when one masked "
            "site remains, while rho is forced to zero there. Effective guidance uses "
            "gamma_expr*r/(1+gamma_expr*r). All competing policy families have these same controls, "
            "features, expression limits, guidance cap and evaluation budget. Constant policies "
            "may supply constant expressions for both outputs. Search for selective guidance "
            "changes that preserve hit rates while improving context metrics; this is a hypothesis."
        )
    if include_excerpts:
        parts.append(MOTIF_SOURCE_EXCERPTS)
    parts.extend(
        [
            "Validation-only comparator summaries (including joint-value rho=0 and all available ablation cells):",
            json.dumps(validation_summary, indent=2),
            "Selection contract: " + (json.dumps(metric_contract, indent=2) if metric_contract else
                "No multi-metric contract supplied. Legacy selection maximizes motif hit rate subject "
                "to outside-JSD and diversity tolerances, with FBD and spanning JSD as tie-breaks."),
            "For a metric contract, preserve every metric within its declared noninferiority margin "
            "against EVERY named comparator and improve the predeclared improvement metric against "
            "each comparator. One fixed rule must satisfy the entire contract. Validation scores only "
            "screen candidates; they do not establish statistical equivalence.",
            f"Proposal round {round_index}. Prior validation feedback:\n" + json.dumps(feedback or [], indent=2),
            "Revise hypotheses using measured failures. Do not repeat prior expressions or disguise "
            "constants as adaptive rules. Numerical constants must be explicit; no hidden state, "
            "extra model calls, sequence identifiers, test data, or classifier access is allowed.",
            f"Propose exactly {num_candidates} diverse candidate rules as a JSON object:",
            '{"model": "<model-name>", "include_excerpts": '
            + ("true" if include_excerpts else "false")
            + f', "round": {round_index}, "prompt_sha256": "<SHA-256 supplied alongside this prompt>"'
            + ', "policy_controls": "' + policy_controls + '"'
            + ', "candidates": [{"name": "llm_0", "expr": "<rho expression>"'
            + (', "gamma_expr": "<actual gamma expression>"' if adaptive else '')
            + ', "rationale": "<brief>"}]}',
            f"STRICT RULES for each expr: single Python expression using ONLY variables "
            f"{sorted(CONTROL_VARS if adaptive else PERMITTED_VARS)}, numeric constants, +, -, *, /, **, comparisons, "
            f"and/or/not, inline `a if cond else b`, and functions "
            f"{sorted(ExpressionPolicy._ALLOWED_FUNCS)}. Maximum {max_ast_nodes} AST nodes. "
            f"rho returns [0,1]. " + (f"gamma_expr returns [0,{gamma_max}]. " if adaptive else "")
            + "Invalid expressions are rejected and still count against the budget.",
        ]
    )
    return "\n\n".join(parts)


def load_llm_candidates(
    path: Path | str,
    *,
    budget: int = DEFAULT_POLICY_BUDGET,
    max_ast_nodes: int = DEFAULT_MAX_AST_NODES,
    family: str = "llm",
    expected_prompt_sha256: str | None = None,
    expected_count: int | None = None,
    previous_expressions: tuple[str, ...] = (),
    policy_controls: str = "rho",
    gamma_max: float = DEFAULT_GAMMA_MAX,
) -> tuple[list[ExpressionPolicy | AdaptiveExpressionPolicy], list[dict[str, str]], dict[str, Any]]:
    """Load and validate a budgeted batch of offline LLM-proposed rules from JSON.

    Rejects invalid expressions and counts them against ``budget`` (Section 4.2).
    Returns ``(valid_policies, rejected_records, metadata)``.
    """
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    if policy_controls not in ("rho", "rho_gamma"):
        raise ValueError("unknown policy_controls")
    if blob.get("policy_controls", "rho") != policy_controls:
        raise ValueError(f"response policy_controls must match {policy_controls}")
    if expected_prompt_sha256 is not None and blob.get("prompt_sha256") != expected_prompt_sha256:
        raise ValueError("LLM response does not match the recorded prompt SHA-256")
    if not isinstance(blob.get("candidates"), list):
        raise ValueError("candidates must be a JSON list")
    if expected_count is not None and len(blob["candidates"]) != expected_count:
        raise ValueError(f"expected exactly {expected_count} submitted candidates")
    raw_items = blob.get("candidates", [])[:budget]

    valid: list[ExpressionPolicy | AdaptiveExpressionPolicy] = []
    rejected: list[dict[str, str]] = []
    seen = set(previous_expressions)
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            rejected.append({"name": f"{family}_{idx}", "expr": "", "error": "candidate must be an object"})
            continue
        name = str(item.get("name", f"{family}_{idx}"))
        expr = str(item.get("expr", ""))
        try:
            gamma_expr = item.get("gamma_expr")
            if policy_controls == "rho_gamma":
                pol = AdaptiveExpressionPolicy(expr, gamma_expr, name=name, family=family,
                    gamma_max=gamma_max, max_ast_nodes=max_ast_nodes)
            else:
                if gamma_expr is not None:
                    raise PolicyValidationError("gamma_expr requires rho_gamma mode; it may not be silently ignored")
                pol = ExpressionPolicy(expr, name=name, family=family, max_ast_nodes=max_ast_nodes)
            canonical_expr = policy_fingerprint(pol.expr, gamma_expr)
            if expected_prompt_sha256 is not None and canonical_expr in seen:
                raise PolicyValidationError("duplicate expression; submission still counts against budget")
            seen.add(canonical_expr)
            valid.append(pol)
        except PolicyValidationError as exc:
            rejected.append({"name": name, "expr": expr, "gamma_expr": item.get("gamma_expr"), "error": str(exc)})

    metadata = {
        "source_file": str(path),
        "model": blob.get("model", "unknown"),
        "include_excerpts": blob.get("include_excerpts"),
        "proposal_budget": budget,
        "num_submitted": len(raw_items),
        "num_valid": len(valid),
        "num_rejected": len(rejected),
        "response_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "prompt_sha256": blob.get("prompt_sha256"),
        "round": blob.get("round"),
        "policy_controls": policy_controls,
        "gamma_max": gamma_max if policy_controls == "rho_gamma" else None,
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
    metric_contract: dict[str, Any] | None = None,
    comparators: dict[str, dict] | None = None,
) -> dict[str, Any]:
    """Select the winning policy on validation subject to Section 5.4 tolerances.

    Each item in ``candidate_results`` must contain ``name``, ``expr``, and
    ``summary`` (with ``hit_rate_mean``, ``outside_kmer_jsd_mean``,
    ``diversity_mean``, and optionally ``fbd_mean`` and ``spanning_kmer_jsd_mean``).
    """
    if metric_contract is not None:
        from .policy_comparison import select_noninferior_policy

        return select_noninferior_policy(candidate_results, comparators or {}, metric_contract)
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
