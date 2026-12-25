"""The interval kernel must enclose true values, gradients and Hessians."""

import mpmath
import numpy as np
import pytest
import sympy as sp

from nlrefute import interval as iv
from nlrefute.alphabb import gershgorin_alpha
from nlrefute.jets import Tape, UnsupportedExpression

x, y = sp.symbols("x y", real=True)
EXPRS = [
    x**3 * y - 2 * x * y**2 + sp.Rational(1, 3),
    x / (y + 3) + 1 / (x**2 + 1) ** 2,
    sp.sqrt(x + 3) * (y + 3) ** sp.Rational(-3, 2),
    sp.sin(x * y) + sp.cos(3 * x - y) ** 3,
    sp.exp(x) * sp.log(y + 4),
    sp.atan2(y + 3, x),
    sp.atan2(x, y - 4),
    sp.atan(x * y) - sp.asin(x / 3) + sp.acos(y / 4),
    sp.tan(x / 3) + sp.tanh(y),
    (x + 4) ** sp.Rational(1, 3) + 2**y,
    sp.Abs(x + 5) * y,
]


@pytest.mark.parametrize("rigorous", [False, True])
@pytest.mark.parametrize("expr", EXPRS, ids=str)
def test_jets_enclose(expr, rigorous, xp):
    rng = np.random.default_rng(1)
    v = (x, y)
    lo = rng.uniform(-2, 1.5, (6, 2))
    hi = lo + rng.choice([0, 1e-3, 0.5], (6, 1))
    value, grad, hess, undefined = Tape([expr], v).eval(xp.asarray(lo), xp.asarray(hi), 2, rigorous)[0]
    value, grad, hess = (tuple(map(xp.to_numpy, pair)) for pair in (value, grad, hess))
    assert not undefined.any()
    parts = [(expr, value, ())]
    parts += [(sp.diff(expr, a), grad, (i,)) for i, a in enumerate(v)]
    parts += [(sp.diff(expr, a, b), hess, (i, j)) for i, a in enumerate(v) for j, b in enumerate(v)]
    with mpmath.workdps(40):
        for e, box, idx in parts:
            f = sp.lambdify(v, e, [{"DiracDelta": lambda t: 0}, "mpmath"])
            for k in range(len(lo)):
                a, b = box[0][(k, *idx)], box[1][(k, *idx)]
                assert a <= b
                for t in (0.0, 0.3, 1.0):
                    p = [min(max(lo[k, i] + t * (hi[k, i] - lo[k, i]), lo[k, i]), hi[k, i]) for i in range(2)]
                    assert a <= f(*map(mpmath.mpf, p)) <= b
                if np.all(lo[k] == hi[k]):
                    assert b - a <= 1e-9 * (1 + abs(a))


def test_products_never_round_to_zero():
    tiny = (np.array([1e-200]), np.array([1e-200]))
    lo, hi = iv.mul(tiny, iv.neg(tiny))
    assert lo[0] < 0
    lo, hi = iv.mul((np.array([0.0]), np.array([0.0])), (np.array([-np.inf]), np.array([np.inf])))
    assert lo[0] == hi[0] == 0


def test_division_by_interval_with_zero_is_unbounded():
    lo, hi = iv.recip((np.array([-1.0]), np.array([1.0])))
    assert lo[0] == -np.inf and hi[0] == np.inf


def test_undefined_boxes_are_flagged():
    t = Tape([sp.sqrt(x), sp.log(x)], [x])
    out = t.eval(np.array([[-2.0], [-1.0]]), np.array([[-1.0], [1.0]]), 2)
    for _value, _, hess, undefined in out:
        assert undefined.tolist() == [True, False]
        assert hess[0][1, 0, 0] == -np.inf  # partly undefined: no curvature claim


def test_atan2_branch_cut():
    t = Tape([sp.atan2(y, x)], [x, y])
    value, grad, _, _ = t.eval(np.array([[-2.0, -1.0]]), np.array([[-1.0, 1.0]]), 1)[0]
    assert value[0][0] <= -np.pi and value[1][0] >= np.pi
    assert np.isinf(grad[0]).all()


def test_gershgorin_makes_the_shifted_hessian_psd():
    rng = np.random.default_rng(2)
    for _ in range(200):
        n = rng.integers(1, 5)
        mid = rng.normal(size=(n, n)) * 3
        mid = mid + mid.T
        rad = np.abs(rng.normal(size=(n, n)))
        rad = rad + rad.T
        lo = np.zeros((1, n))
        hi = rng.uniform(0.1, 5, (1, n))
        alpha = gershgorin_alpha(((mid - rad)[None], (mid + rad)[None]), lo, hi)[0]
        for _ in range(5):
            s = rng.uniform(-1, 1, (n, n))
            h = mid + rad * (np.tril(s) + np.tril(s, -1).T)
            assert np.linalg.eigvalsh(h + 2 * np.diag(alpha)).min() >= -1e-9


def test_unsupported_function():
    with pytest.raises(UnsupportedExpression):
        Tape([sp.floor(x)], [x])
