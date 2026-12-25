import json
from fractions import Fraction

import numpy as np
import pytest
import sympy as sp

from nlrefute import Constraint, ParseError, parse, parse_smt2, refute
from nlrefute.alphabb import LEAF
from nlrefute.cli import main

x, y = sp.symbols("x y")  # deliberately without real=True
CUBIC = [x**3 - 3 * x + 1 <= 0, x >= -2, x <= 2]


def test_input_forms_agree():
    for system, bounds in (
        (CUBIC, None),
        ([x**3 - 3 * x + 1], {x: (-2, 2)}),
        ([Constraint(x**3 - 3 * x + 1)], {"x": (-2, 2)}),
        ("x^3 - 3*x + 1 <= 0; -2 <= x <= 2", None),
        ("(declare-fun x () Real)(assert (<= (+ (* x x x) (* (- 3) x) 1.0) 0))", {"x": (-2, 2)}),
    ):
        r = refute(system, bounds)
        assert (r.status, r.confidence) == ("sat", "certified")
        (value,) = r.witness.values()
        assert -2 <= value <= 2 and value**3 - 3 * value + 1 <= 0


def test_certificate_tampering_is_detected():
    r = refute("-x1, x1 - 1, 1.5 - (1 + 0.5*x1 - 0.125*x1^2)", method="handelman")
    cert = r.certificate
    assert cert.verify()
    exponents, multiplier = cert.terms[0]
    cert.terms[0] = (exponents, multiplier + Fraction(1, 10**12))
    assert not cert.verify()
    cert.terms[0] = (exponents, -multiplier)
    assert not cert.verify()


def test_tree_tampering_is_detected():
    r = refute("x*sin(x) + 0.2*x^2 - 20*y + 40 <= 0, -3 <= x <= 3, 1 <= y <= 1.99", method="alphabb")
    assert r.status == "unsat" and r.certified
    cert = r.certificate
    assert cert.verify()
    cert.upper = cert.upper - np.array([0.5, 0.0])  # no longer covers the feasible box
    assert not cert.verify()


def test_tree_with_a_false_leaf_is_rejected():
    r = refute("sin(3*x)*x + 1.7 <= 0, -2 <= x <= 2", method="alphabb")
    assert r.status == "unsat" and r.certified and r.certificate.leaves > 1
    cert = r.certificate
    cert.constraints = [Constraint(c.expr - 1) if "sin" in str(c.expr) else c for c in cert.constraints]
    assert not cert.verify()
    cert.decisions[0] = np.array([LEAF, LEAF])
    assert not cert.verify()


def test_disjunction_needs_every_branch():
    assert refute("x >= 1 and x <= 0 or x > 3 and x < 3").status == "unsat"
    r = refute("x^2 <= -1 or x^2 <= 1")
    assert r.status == "sat"


def test_unbounded_is_unknown_not_unsat():
    # The MATLAB code invents a box of half width 2 here; the solutions have y near 1e6.
    r = refute("y*sin(x) + 1000000 <= 0", timeout=3)
    assert r.status == "unknown" and "finite bounds" in r.reason


def test_implied_bounds():
    r = refute("x^2 + y^2 <= 4, x*y*sin(x) >= 5", timeout=10)
    assert r.status == "unsat" and r.certified


def test_convex_without_bounds():
    assert refute("x^2 + y^2 <= 1, x + y >= 3").method == "convex"


def test_bound_contradicting_nonlinear_constraint():
    assert refute([x**2 <= -1]).certified


def test_undefined_points_are_not_solutions():
    assert refute("sqrt(x) <= 5, -3 <= x <= -1").status == "unsat"
    assert refute("log(x) <= 0, 0 <= x <= 1").status == "sat"


def test_poles_do_not_prune():
    r = refute("1/x + 1 <= 0, -1/2 <= x <= 1/2", timeout=3)
    assert r.status == "sat"
    assert refute("1/x^2 + 1 <= 0, -1 <= x <= 1", timeout=1, max_boxes=500).status in ("unknown", "unsat")


def test_exact_decimals():
    assert refute("x <= 0.1, x >= 0.1").status == "sat"
    assert refute("10*x <= 1, x > 0.1").status == "unsat"
    assert refute("x^2 <= 0, x >= 1e-30").status == "unsat"


def test_constants():
    assert refute("1 <= 0").status == "unsat"
    assert refute("0 < 0, x <= 1").status == "unsat"
    assert refute("-1").status == "sat"
    assert refute([]).status == "sat"


def test_timeout_is_respected():
    r = refute("sin(x*y)*cos(y*z)*z + x*y*z <= -500.001, -8<=x<=8, -8<=y<=8, -8<=z<=8", timeout=1)
    assert r.stats["seconds"] < 5


@pytest.mark.parametrize(
    "text", ["x +", "(x", "x $ 1", "foo(x)", "x^2^3", "1/0", "__import__('os')", "(x <= 1) + 2", "x 1"]
)
def test_parse_errors(text):
    with pytest.raises((ParseError, ValueError)):
        refute(text)


def test_parser_precedence():
    (f,) = parse("-x^2 + 2*3 - 4/2/2")
    assert f.args[0].expr == -(sp.Symbol("x", real=True) ** 2) + 5
    (f,) = parse("not (x < 1 or x > 2)")
    assert f.op == "and" and [c.args[0].strict for c in f.args] == [False, False]


def test_atan2_order():
    a = parse("arctan2(x, y)")[0].args[0].expr
    b = parse("arctan2(y, x)", atan2_order="xy")[0].args[0].expr
    assert a == b == sp.atan2(*sp.symbols("x y", real=True))


def test_smt2_features():
    text = """(set-logic QF_NRA) ; comment
    (declare-const |a b| Real)
    (assert (let ((t (^ |a b| 2.0))) (=> (>= t 0.0) (< (+ t 1) 1))))
    (check-sat)"""
    assert refute(text).status == "unsat"
    with pytest.raises(ParseError):
        parse_smt2("(declare-fun f (Real) Real)")
    with pytest.raises(ParseError):
        parse_smt2("(assert (forall ((x Real)) (> x 0)))")


def test_cli(capsys, tmp_path):
    assert main(["-e", "x^2 + 1 <= 0", "--certificate"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("unsat\nconfidence: certified\n") and "certificate:" in out
    path = tmp_path / "q.txt"
    path.write_text("x*y <= -1\n")
    assert main([str(path), "-b", "x=0:2", "-b", "y=-1:1", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "sat" and set(data["witness"]) == {"x", "y"}
    assert main(["-e", "x +"]) == 2


def test_certified_unsat_has_no_sampled_solution():
    """z3 cannot judge transcendental constraints, so compare with dense sampling."""
    rng = np.random.default_rng(3)
    grid = np.stack(np.meshgrid(*[np.linspace(-2, 2, 161)] * 2), -1).reshape(-1, 2).T
    forms = ["sin({a}*x*y)", "x*cos({a}*y)", "exp({a}*x/3)", "arctan2(y+3, {a}*x)", "sqrt(x+{b})", "y^2/(x+{b})"]
    decided = {"sat": 0, "unsat": 0}
    for _ in range(40):
        parts = []
        for _ in range(rng.integers(1, 3)):
            terms = [
                f"({rng.integers(-3, 4)})*" + forms[k].format(a=rng.integers(1, 4), b=rng.integers(3, 6))
                for k in rng.choice(len(forms), 2, replace=False)
            ]
            parts.append(" + ".join(terms) + f" + {rng.uniform(-1, 5):.3f} <= 0")
        r = refute(", ".join(parts), {"x": (-2, 2), "y": (-2, 2)}, timeout=3)
        fs = [f.args[0].expr for p in parts for f in parse(p)]
        names = sp.symbols("x y", real=True)
        values = [np.broadcast_to(sp.lambdify(names, e, "numpy")(*grid), grid[0].shape) for e in fs]
        if np.any(np.max(values, axis=0) < -1e-9):
            assert r.status == "sat", (parts, r)
        if r.status != "unknown":
            assert r.certified
            decided[r.status] += 1
    assert min(decided.values()) >= 5
