"""Cross-check on random polynomial systems: the port must never contradict z3."""

import random

import pytest
import sympy as sp

from nlrefute import refute

z3 = pytest.importorskip("z3")
NAMES = ("x", "y")
SYMS = sp.symbols("x y", real=True)


def random_system(rng):
    """A few polynomial constraints with small coefficients on [-2, 2]^2."""
    box = [e for v in SYMS for e in (v <= 2, v >= -2)]
    if rng.random() < 0.3:
        box = box[: rng.randrange(4)]
    out = []
    for _ in range(rng.randint(1, 3)):
        e = sp.Integer(rng.randint(-3, 6))
        for _ in range(rng.randint(1, 4)):
            e += rng.randint(-3, 3) * SYMS[0] ** rng.randint(0, 3) * SYMS[1] ** rng.randint(0, 2)
        out.append(e < 0 if rng.random() < 0.4 else e <= 0)
    return [c for c in out + box if c not in (sp.true,)]


def ask_z3(system):
    env = {n: z3.Real(n) for n in NAMES}
    s = z3.SolverFor("QF_NRA")
    s.set("timeout", 5000)
    for c in system:
        s.add(z3.BoolVal(False) if c is sp.false else eval(str(c), {}, env))  # integer polynomials only
    return str(s.check())


@pytest.mark.parametrize("method", ["auto", "handelman", "alphabb", "convex"])
@pytest.mark.parametrize("block", range(3))
def test_never_contradicts_z3(method, block):
    rng = random.Random(1000 + block)
    decided = 0
    for _ in range(40):
        system = random_system(rng)
        r = refute(system, method=method, timeout=2)
        truth = ask_z3(system)
        if r.status != "unknown" and truth != "unknown":
            assert r.status == truth, (system, r)
            assert r.certified, (system, r)
            decided += 1
    if method == "auto":
        assert decided >= 34


@pytest.mark.parametrize("strict", [False, True])
def test_boundary_cases_match_z3(strict):
    x, y = SYMS
    op = sp.StrictLessThan if strict else sp.LessThan
    for system in (
        [op(x**4, 0), x >= 0, x <= 1],
        [op(x**2 + y**2, 0)],
        [op((x - y) ** 2, 0), x + y >= 2, x <= 1],
        [op(x**2 - 2 * x + 1, 0), x <= 5],
        [op(x, 0), x >= 0],
        [op(x * y, -1), x >= 0, x <= 1, y >= -1, y <= 1],
        [op(x**2, 0), x >= sp.Rational(1, 10**6)],
    ):
        r = refute(system, timeout=2)
        assert r.status in (ask_z3(system), "unknown")


def test_original_nonstrict_bug():
    # KVH.m accepts x^4 >= 0 as a refutation of x^4 <= 0 on [0, 1]; x = 0 solves it.
    r = refute("-x1, x1 - 1, x1^4")
    assert r.status == "sat" and list(r.witness.values()) == [0]
    r = refute("-x1 <= 0, x1 - 1 <= 0, x1^4 < 0", method="handelman")
    assert r.status == "unsat" and r.certified


def test_original_convexity_bug():
    # isConvex.m replaces every variable by the first one, so x1*x2 passes for x1^2.
    from nlrefute.classify import Kind, classify

    x, y = SYMS
    assert classify(x * y) is Kind.POLYNOMIAL
    assert classify(x**2 - y**2) is Kind.POLYNOMIAL
    assert classify(x**2 + x * y + y**2) is Kind.CONVEX
    assert classify(x**2 + 2 * x * y + y**2 - y) is Kind.CONVEX
