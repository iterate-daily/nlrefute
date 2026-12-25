"""Every example recoverable from the MATLAB scripts and the 2018 result log."""

from pathlib import Path

import pytest
import sympy as sp

from nlrefute import refute

ROOT = Path(__file__).parent.parent
A = "FLOAT_a"
SINE_C = (
    f"((({A}-((({A}*{A})*{A})/6.000000))+(((((({A}*{A})*{A})*{A})*{A}))/120.000000))"
    f"+((((((({A}*{A})*{A})*{A})*{A})*{A})*{A})/5040.000000))"
)
SQRT = "(1 + 0.5*x1 - 0.125*x1^2 + 0.0625*x1^3 - 0.0390625*x1^4)"
LOOKUP = (
    "-10000000000.000000 - FLOAT_a, FLOAT_a - 10000000000.000000, FLOAT_a - 0.000000,"
    "180.000000 - (-0.000000-FLOAT_a), FLOAT_a - 540, 0.000000 - ((-0.000000-FLOAT_a)-(360.000000*1)),"
    "(2.000000*((-0.000000-FLOAT_a)-(360.000000*1))),"
)
TEST1 = """[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]
6.3504 - x1
x1 - 7.02674064
4.0 - x2
x2 - 6.06887582536
6.3504 - x3
x3 - 8.0
6.3504 - x4
x4 - 8.0
4.0 - x5
x5 - 6.06887582536
6.06887582536 - x6
x6 - 6.3504
(x1^2 - x2 - 1.91063323625)
"""

UNSAT = {
    "mainForTest type 1": "x1^3 - x2, x1 - 1, -1 - x1, x2 - 1, -1 - x2, x1^3 + x2*sin(x1) + 2",
    "mainForTest type 2": "0.5 - sin(x1), x1^2 + x2^2 - 1, -x1 - 1, x2 - 1, -1 - x2, x1^3 + x2*sin(x1) + 2",
    "mainForTest str": "0.000000 - FLOAT_a ,FLOAT_a + 1",
    "mainForTest sine": f"-1.570796 - {A}, {A} - 1.570796, 1.010000 - {SINE_C} or {SINE_C} - -1.010000",
    "scriptForKVH sine": "-x1 - 1.57079632679, x1 - 1.57079632679, 2 - (x1 - x1^3/6 + x1^5/120 + x1^7/5040)",
    "scriptForKVH sine 1.01": "-x1-1.57079632679, x1-1.57079632679, x1 - x1^3/6 + x1^5/120 + x1^7/5040 + 1.01",
    "scriptForKVH square": f"-x1, x1 - 1, 1.5 - {SQRT}",
    "scriptForKVH square lower": f"-x1, x1 - 1, {SQRT}",
    "mainKVH": "x1^3 - x2, -1 - x1, x1 - 1, -1 - x2, x2 - 1, x1^3 + x2*sin(x1) + 2",
    "proveUnsat test1": TEST1,
}


@pytest.mark.parametrize("name", UNSAT)
def test_unsat(name):
    r = refute(UNSAT[name], timeout=30)
    assert (r.status, r.confidence) == ("unsat", "certified"), r.reason


@pytest.mark.parametrize("name", [k for k in UNSAT if k not in ("mainForTest str",)])
def test_unsat_by_alphabb(name):
    r = refute(UNSAT[name], method="alphabb", timeout=30)
    assert (r.status, r.confidence) == ("unsat", "certified"), r.reason


@pytest.mark.parametrize("name", [k for k in UNSAT if "sin(" not in UNSAT[k]])
def test_unsat_by_handelman(name):
    r = refute(UNSAT[name], method="handelman", timeout=30)
    assert (r.status, r.confidence) == ("unsat", "certified"), r.reason


def test_type_3_is_sat():
    r = refute("0.5 - sin(x1), x1^3 + x2, x1^3 + x2*sin(x1) + 2")
    assert (r.status, r.confidence) == ("sat", "certified")


def test_lookup_has_exactly_one_solution():
    r = refute(LOOKUP)
    assert (r.status, r.confidence) == ("sat", "certified")
    assert list(r.witness.values()) == [-360]


def test_lookup_lp_tolerance_is_not_trusted():
    # In floating point the degree-4 LP claims "unsat" here, which is wrong.
    assert refute(LOOKUP, method="handelman").status == "unknown"


def test_sos_demo_polynomial():
    p = "4*x1^4 + 4*x1^3*x2 - 7*x1^2*x2^2 - 2*x1*x2^3 + 10*x2^4"
    box = {"x1": (-1, 1), "x2": (-1, 1)}
    assert refute(f"{p} + 0.1 <= 0", box).certified
    r = refute(f"{p} <= 0", box)
    assert r.status == "sat" and set(r.witness.values()) == {sp.S(0)}


def test_flyspeck_file_59_parses():
    from nlrefute import parse

    formulas = parse((ROOT / "matlab" / "59").read_text())
    assert len(formulas) == 13
    (branch,) = formulas[-1].branches()
    assert len(branch) == 2
