"""NumPy, torch and the per-box loop must agree."""

import subprocess
import sys
import time
from fractions import Fraction

import mpmath
import numpy as np
import pytest
import sympy as sp
from per_box import examine_per_box
from test_enclosures import EXPRS
from test_matlab_examples import UNSAT

from nlrefute import BackendError, Constraint, refute
from nlrefute import interval as iv
from nlrefute.alphabb import _prove, branch_and_bound, examine
from nlrefute.backend import NUMPY, TorchBackend, check_arithmetic, get_backend
from nlrefute.cli import main
from nlrefute.jets import Tape

x, y = sp.symbols("x y", real=True)
SYSTEM = [
    Constraint(x**3 * y - 2 * x * y**2 + sp.sin(3 * x) + 1),
    Constraint(sp.exp(x) * sp.cos(y) - sp.sqrt(x + 3), strict=True),
    Constraint(sp.atan2(y, x + 1) - x * y),
]


@pytest.fixture
def other(xp):
    if xp is NUMPY:
        pytest.skip("the reference itself")
    return xp


def boxes(count, seed=0):
    rng = np.random.default_rng(seed)
    lo = rng.uniform(-2, 1.5, (count, 2))
    return lo, lo + rng.choice([0, 1e-3, 0.1, 0.5], (count, 1))


def jets(tape, lo, hi, xp, rigorous):
    for v, g, h, undefined in tape.eval(xp.asarray(lo), xp.asarray(hi), 2, rigorous):
        yield from (xp.to_numpy(a) for a in (*v, *g, *h, undefined))


def test_rigorous_bounds_are_bitwise_equal(other):
    # Square roots (also inside asin) may differ in the last bits; see the next tests.
    exprs = [
        e for e in EXPRS if not e.has(sp.asin) and not any(p.exp.is_Rational and p.exp.q == 2 for p in e.atoms(sp.Pow))
    ]
    assert len(exprs) >= 8
    tape, (lo, hi) = Tape(exprs, (x, y)), boxes(200)
    for a, b in zip(jets(tape, lo, hi, NUMPY, True), jets(tape, lo, hi, other, True)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("rigorous", [False, True])
def test_bounds_match(other, rigorous):
    tape, (lo, hi) = Tape(EXPRS, (x, y)), boxes(200)
    for a, b in zip(jets(tape, lo, hi, NUMPY, rigorous), jets(tape, lo, hi, other, rigorous)):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("name", UNSAT)
def test_verdicts_agree(name, other):
    options = dict(method="auto" if name == "mainForTest str" else "alphabb", timeout=30)
    a = refute(UNSAT[name], **options)
    b = refute(UNSAT[name], **options, backend=other.name, device=other.device)
    assert (a.status, a.confidence, a.method) == (b.status, b.confidence, b.method) == ("unsat", "certified", a.method)
    for r, s in zip(a.branches or [a], b.branches or [b]):
        if "alphabb" in r.stats:
            assert s.stats["alphabb"].pop("backend") == str(other)
            r.stats["alphabb"].pop("backend")
            assert r.stats["alphabb"] == s.stats["alphabb"]


@pytest.mark.parametrize(
    "text, status",
    [
        ("x^3 - 3*x*y + 1 <= 0, -2 <= x <= 2, -1 <= y <= 1", "sat"),
        ("sin(3*x)*x + 1.7 <= 0, -2 <= x <= 2", "unsat"),
        ("x*sin(x) + 0.2*x^2 - 20*y + 40 <= 0, -3 <= x <= 3, 1 <= y <= 1.99", "unsat"),
        ("1/x^2 + 1 <= 0, -1 <= x <= 1", "unknown"),
        ("y*sin(x) + 1000000 <= 0", "unknown"),
    ],
)
def test_other_verdicts_agree(text, status, other):
    options = dict(method="alphabb", max_boxes=300)
    a, b = refute(text, **options), refute(text, **options, backend=other.name, device=other.device)
    assert a.status == b.status == status
    assert a.confidence == b.confidence


def test_search_trees_are_equal(other):
    trees = []
    for backend in (NUMPY, other):
        cs = [Constraint(sp.sin(3 * x) * x + y**2 + sp.Rational(17, 10))]
        limits = np.array([-2.0, -1.0]), np.array([2.0, 1.0])
        cs += [Constraint(e) for e in (-2 - x, x - 2, -1 - y, y - 1)]
        cert, _, _ = branch_and_bound(cs, [x, y], *limits, time.monotonic() + 30, xp=backend)
        trees.append(cert)
    assert all(np.array_equal(a, b) for a, b in zip(trees[0].decisions, trees[1].decisions, strict=True))
    assert trees[0].leaves == trees[1].leaves > 1


def test_certificates_check_on_every_backend(xp):
    r = refute("sin(3*x)*x + 1.7 <= 0, -2 <= x <= 2", method="alphabb")
    assert r.certificate.verify(backend=xp.name, device=xp.device)
    r.certificate.constraints = [Constraint(c.expr - 1) for c in r.certificate.constraints]
    assert not r.certificate.verify(backend=xp.name, device=xp.device)


def test_batched_and_per_box_agree(xp):
    tape, strict = Tape([c.expr for c in SYSTEM], (x, y)), [c.strict for c in SYSTEM]
    lo, hi = boxes(150)
    root = np.array([4.0, 4.0])
    closed, points, weights, dims, _ = examine(tape, lo, hi, strict, root, None, xp)
    one = examine_per_box(tape, lo, hi, strict, root, xp)
    assert 0 < closed.sum() < len(lo)
    np.testing.assert_array_equal(closed, one[0])
    np.testing.assert_allclose(points, one[1], rtol=1e-9, atol=1e-9)
    # A box closed without weights may still get some when its batch needs them.
    used = one[2].any(axis=1)
    assert used.any()
    np.testing.assert_allclose(weights[used], one[2][used], rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(dims, one[3])
    # With the same tangent points the rigorous check does not depend on batching.
    args = [xp.asarray(a) for a in (lo, hi, points, weights)]
    together = xp.to_numpy(_prove(tape, *args, strict))
    alone = [bool(_prove(tape, *(a[k : k + 1] for a in args), strict)[0]) for k in range(len(lo))]
    assert together.tolist() == alone


def test_batch_size_does_not_change_the_verdict():
    text = "sin(3*x)*x + 1.7 <= 0, -2 <= x <= 2"
    counts = {refute(text, method="alphabb", batch_size=k).stats["alphabb"]["boxes"] for k in (1, 7, 512)}
    assert len(counts) == 1


def test_underflowing_products_are_enclosed(xp):
    def product(a, b):
        lo, hi = iv.mul(*[tuple(xp.asarray([float(v)]) for v in p) for p in (a, b)])
        return float(lo[0]), float(hi[0])

    e = 1e-200  # e * e is about 1e-400, below the smallest float
    lo, hi = product((e, e), (e, e))
    assert lo == 0 < hi < 1e-300
    lo, hi = product((-e, -e), (e, e))
    assert -1e-300 < lo < 0 == hi
    lo, hi = product((-e, e), (-e, e))
    assert -1e-300 < lo < 0 < hi < 1e-300
    assert product((0, e), (e, 2 * e))[0] == 0
    assert product((0, 0), (-np.inf, np.inf)) == (0, 0)
    assert product((0, 1), (0, np.inf)) == (0, np.inf)


@pytest.mark.parametrize("error", [0.0, 2.0**-52, -(2.0**-52), 1e-7, -1e-7])
def test_square_root_is_enclosed_even_if_the_library_is_inaccurate(xp, error, monkeypatch):
    exact = xp.sqrt
    monkeypatch.setattr(xp, "sqrt", lambda v: exact(v) * (1 + error))
    special = [0.0, 5e-324, 1e-310, 1.0, 4.0, 1.7976931348623157e308]
    v = np.concatenate([special, 2.0 ** np.random.default_rng(0).uniform(-900, 900, 500)])
    lo, hi = (xp.to_numpy(b) for b in iv.sqrt((xp.asarray(v), xp.asarray(v))))
    for a, t, b in zip(lo, v, hi):
        assert Fraction(a) ** 2 <= Fraction(t) <= Fraction(b) ** 2
    if abs(error) < 1e-15:
        assert np.all((hi - lo)[3:] <= 1e-14 * hi[3:])
    lo, hi = iv.sqrt((xp.asarray([-1.0]), xp.asarray([np.inf])))
    assert (float(lo[0]), float(hi[0])) == (0, np.inf)


def test_exp_near_overflow_is_enclosed(xp):
    for t in (709.5, 709.71, 709.78, 709.79, 800.0):
        lo, hi = iv.exp((xp.asarray([t]), xp.asarray([t])), True)
        with mpmath.workdps(40):
            assert float(lo[0]) <= mpmath.exp(mpmath.mpf(t)) <= float(hi[0])


def test_unusable_devices_are_refused():
    for name, device in (("numpy", "cuda"), ("jax", None)):
        with pytest.raises(BackendError):
            get_backend(name, device)
    with pytest.raises(ValueError):
        refute("x <= 0", batch_size=0)
    torch = pytest.importorskip("torch")
    with pytest.raises(BackendError, match="float64"):
        refute("x <= 0", backend="torch", device="mps")
    for device in ("meta", "nonsense") + (() if torch.cuda.is_available() else ("cuda",)):
        with pytest.raises(BackendError):
            get_backend("torch", device)


def test_missing_torch_is_explained(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert main(["-e", "x <= 0", "--backend", "torch"]) == 2
    assert "PyTorch" in capsys.readouterr().err


def test_torch_is_not_imported_by_default():
    code = "import sys, nlrefute; nlrefute.refute('x^2 <= -1'); sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_wrong_arithmetic_is_detected():
    torch = pytest.importorskip("torch")
    sloppy = TorchBackend(torch, torch.device("cpu"))
    check_arithmetic(sloppy)
    sloppy.up = lambda v: v
    with pytest.raises(BackendError, match="rounding up"):
        check_arithmetic(sloppy)
    torch.set_flush_denormal(True)
    try:
        if float(torch.tensor(5e-324, dtype=torch.float64) * 1.0) == 0:
            with pytest.raises(BackendError, match="subnormal"):
                get_backend("torch")
    finally:
        torch.set_flush_denormal(False)
