"""Problem and result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from typing import Any

import sympy as sp

MAX_BRANCHES = 4096


@dataclass(frozen=True)
class Constraint:
    """``expr <= 0``, or ``expr < 0`` when ``strict``."""

    expr: sp.Expr
    strict: bool = False

    def negated(self) -> Constraint:
        return Constraint(-self.expr, not self.strict)

    def __str__(self):
        return f"{self.expr} {'<' if self.strict else '<='} 0"


@dataclass(frozen=True)
class Formula:
    """A Boolean combination of constraints in negation normal form."""

    op: str  # "atom", "and", "or"
    args: tuple = ()

    @staticmethod
    def atom(expr, strict=False) -> Formula:
        return Formula("atom", (Constraint(exact(expr), strict),))

    def negate(self) -> Formula:
        if self.op == "atom":
            return Formula("atom", (self.args[0].negated(),))
        flipped = "or" if self.op == "and" else "and"
        return Formula(flipped, tuple(a.negate() for a in self.args))

    def branches(self) -> list[list[Constraint]]:
        """Disjunctive normal form."""
        if self.op == "atom":
            return [[self.args[0]]]
        parts = [a.branches() for a in self.args]
        if self.op == "or":
            out = [b for part in parts for b in part]
        else:
            size = 1
            for part in parts:
                size *= len(part)
            if size > MAX_BRANCHES:
                raise ValueError(f"more than {MAX_BRANCHES} disjunctive branches")
            out = [sum(choice, []) for choice in product(*parts)]
        if len(out) > MAX_BRANCHES:
            raise ValueError(f"more than {MAX_BRANCHES} disjunctive branches")
        return out


def compare(op: str, a, b) -> Formula:
    d = sp.sympify(a) - sp.sympify(b)
    if op in ("<=", "<"):
        return Formula.atom(d, op == "<")
    if op in (">=", ">"):
        return Formula.atom(-d, op == ">")
    if op in ("=", "=="):
        return Formula("and", (Formula.atom(d), Formula.atom(-d)))
    if op == "!=":
        return Formula("or", (Formula.atom(d, True), Formula.atom(-d, True)))
    raise ValueError(f"unknown comparison {op}")


def exact(expr) -> sp.Expr:
    """Replace every SymPy Float by the rational number it stores."""
    expr = sp.sympify(expr)
    floats = expr.atoms(sp.Float)
    if expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or any(not f.is_finite for f in floats):
        raise ValueError("constraints must not contain inf or nan")
    return expr.xreplace({f: sp.Rational(f) for f in floats}) if floats else expr


def to_formula(item) -> Formula:
    """Accept a Formula, a Constraint, a SymPy relational/Boolean or an expression."""
    if isinstance(item, Formula):
        return item
    if isinstance(item, Constraint):
        return Formula.atom(item.expr, item.strict)
    item = sp.sympify(item)
    if item is sp.true:
        return Formula("and", ())
    if item is sp.false:
        return Formula("or", ())
    if isinstance(item, sp.And):
        return Formula("and", tuple(to_formula(a) for a in item.args))
    if isinstance(item, sp.Or):
        return Formula("or", tuple(to_formula(a) for a in item.args))
    if isinstance(item, sp.Not):
        return to_formula(item.args[0]).negate()
    if isinstance(item, sp.core.relational.Relational):
        return compare(item.rel_op, item.lhs, item.rhs)
    if isinstance(item, sp.Expr):
        return Formula.atom(item)
    raise TypeError(f"cannot interpret {item!r} as a constraint")


def to_fraction(q) -> Fraction:
    q = sp.Rational(q)
    return Fraction(int(q.p), int(q.q))


@dataclass
class Result:
    """Outcome of :func:`nlrefute.refute`.

    ``certified`` is True when the conclusion was re-checked by exact rational
    or outward-rounded interval arithmetic.  A decided result with
    ``certified == False`` is only a floating-point (numeric) conclusion.
    """

    status: str  # "unsat", "sat", "unknown"
    method: str
    certified: bool = False
    certificate: Any = None
    witness: dict | None = None
    reason: str = ""
    stats: dict = field(default_factory=dict)
    branches: list[Result] = field(default_factory=list)

    @property
    def confidence(self) -> str:
        if self.status == "unknown":
            return "none"
        return "certified" if self.certified else "numeric"

    def __str__(self):
        text = self.status
        if self.status != "unknown":
            text += f" ({self.confidence})"
        return f"{text} by {self.method}" if self.method else text
