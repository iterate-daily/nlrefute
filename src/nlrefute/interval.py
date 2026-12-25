"""Vectorised interval arithmetic with outward rounding.

An interval is a pair ``(lo, hi)`` of float64 arrays of one backend (NumPy or
PyTorch, see backend.py).  The basic operations are rounded outward by at most
one ulp, which is rigorous because IEEE-754 requires ``+ - * /`` to be correctly
rounded.  Elementary functions come in two versions: a fast one (from
the backend, widened by a few ulps, used while searching) and a rigorous one
(mpmath at 80 bits on the CPU, then rounded outward, used when a certificate is
checked).
"""

from __future__ import annotations

from fractions import Fraction
from functools import reduce

import mpmath
import numpy as np

from .backend import namespace

INF = np.inf
_mp = mpmath.MPContext()
_mp.prec = 80


def down(x):
    return namespace(x).down(x)


def up(x):
    return namespace(x).up(x)


def fraction_down(q: Fraction) -> float:
    """Largest float that is <= q (up to one ulp)."""
    try:
        f = float(q)
    except OverflowError:
        return float(np.finfo(float).max) if q > 0 else -INF
    return f if Fraction(f) <= q else float(down(f))


def fraction_up(q: Fraction) -> float:
    return -fraction_down(-q)


def _sum(a, b, direction):
    s = a + b
    t = s - a
    err = (a - (s - t)) + (b - t)  # exact rounding error (Knuth TwoSum)
    exact = err == 0 if direction is None else (err * direction <= 0)
    return s, exact


def add(a, b):
    lo, lo_ok = _sum(a[0], b[0], -1.0)
    hi, hi_ok = _sum(a[1], b[1], 1.0)
    xp = namespace(lo)
    return xp.where(lo_ok, lo, xp.down(lo)), xp.where(hi_ok, hi, xp.up(hi))


def neg(a):
    return -a[1], -a[0]


def sub(a, b):
    return add(a, neg(b))


def mul(a, b):
    xp = namespace(b[0])
    (a0, a1), (b0, b1) = a, b
    p = xp.products(a, b)
    lo = xp.minimum(xp.minimum(p[0], p[1]), xp.minimum(p[2], p[3]))
    hi = xp.maximum(xp.maximum(p[0], p[1]), xp.maximum(p[2], p[3]))
    # Keep an exact zero.  If some product is negative and yet the minimum is
    # zero, that product underflowed, and the zero must be rounded outward too.
    negative = ((a0 < 0) & (b1 > 0)) | ((a1 > 0) & (b0 < 0))
    positive = ((a1 > 0) & (b1 > 0)) | ((a0 < 0) & (b0 < 0))
    lo = xp.where((lo == 0) & ~negative, 0.0, xp.down(lo))
    hi = xp.where((hi == 0) & ~positive, 0.0, xp.up(hi))
    return lo, hi


def scale(c, a):
    """Multiply by the exactly representable constant c."""
    if c == 1:
        return a
    if c == -1:
        return neg(a)
    c = namespace(a[0]).constant(c)
    return mul((c, c), a)


def sqr(a):
    xp = namespace(a[0])
    lo, hi = xp.abs(a[0]), xp.abs(a[1])
    small = xp.where((a[0] <= 0) & (a[1] >= 0), 0.0, xp.minimum(lo, hi))
    big = xp.maximum(lo, hi)
    return xp.maximum(xp.down(small * small), 0.0), xp.where(big == 0, 0.0, xp.up(big * big))


def ipow(a, k: int):
    """a**k for an integer k >= 1."""
    if k == 1:
        return a
    if k == 2:
        return sqr(a)
    if k % 2 == 0:
        return ipow(sqr(a), k // 2)

    # Odd powers are monotone, so work on the end points.
    def end(x):
        thin = (x, x)
        return mul(ipow(sqr(thin), k // 2), thin)

    return end(a[0])[0], end(a[1])[1]


def recip(a):
    """1/a; the whole line as soon as 0 is in a (division by zero never prunes)."""
    xp = namespace(a[0])
    bad = (a[0] <= 0) & (a[1] >= 0)
    # Array / array: torch may turn a division by a plain number into a product
    # with its rounded reciprocal, which is not correctly rounded.
    one = xp.ones_like(a[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, hi = xp.down(one / a[1]), xp.up(one / a[0])
    return xp.where(bad, -INF, lo), xp.where(bad, INF, hi)


def sqrt(a):
    """Square root on the part of ``a`` that lies in [0, inf).

    The library function only proposes the bounds; squaring them proves them.
    torch on x86 uses MKL, whose square root is not correctly rounded.
    """
    xp = namespace(a[0])
    x0, x1 = xp.maximum(a[0], 0.0), xp.maximum(a[1], 0.0)
    lo = xp.sqrt(x0) * (1 - 2.0**-50)
    hi = xp.sqrt(x1) * (1 + 2.0**-50)
    with np.errstate(over="ignore"):
        lo = xp.where((lo > 0) & (xp.up(lo * lo) <= x0), lo, 0.0)
        hi = xp.where((hi > 0) & (xp.down(hi * hi) >= x1), hi, xp.maximum(x1, 1.0))
    return lo, xp.where(x1 == 0, 0.0, hi)


def _apply(name, x, rigorous):
    """Enclosure (lo, hi) of an elementary function at every point of x."""
    xp = namespace(x)
    if not rigorous:
        return _pad(xp, xp.elementary(name, x))
    x = xp.to_numpy(x)
    flat, inverse = np.unique(x.ravel(), return_inverse=True)
    f = getattr(_mp, name)
    values = np.array([_mp_value(f, name, float(t)) for t in flat])
    v = xp.asarray(values[inverse].reshape(x.shape))
    return xp.down(v), xp.up(v)


def _pad(xp, v):
    """Widen v by 8 ulps on both sides."""
    with np.errstate(invalid="ignore"):
        size = xp.abs(v)
        pad = 8 * (xp.up(size) - size)
        pad = xp.where(xp.isfinite(pad), pad, 0.0)
        return v - pad, v + pad


def _mp_value(f, name, t):
    if name == "exp" and t > 709.79:  # above log(max float)
        return INF
    if name == "log" and t <= 0:
        return -INF
    return float(f(_mp.mpf(t)))


def exp(a, rigorous):
    lo = namespace(a[0]).maximum(_apply("exp", a[0], rigorous)[0], 0.0)
    return lo, _apply("exp", a[1], rigorous)[1]


def log(a, rigorous):
    xp = namespace(a[0])
    x0, x1 = xp.maximum(a[0], 0.0), xp.maximum(a[1], 0.0)
    return _apply("log", x0, rigorous)[0], _apply("log", x1, rigorous)[1]


def atan(a, rigorous):
    return _apply("atan", a[0], rigorous)[0], _apply("atan", a[1], rigorous)[1]


def asin(a, rigorous):
    xp = namespace(a[0])
    x0, x1 = xp.clip(a[0], -1, 1), xp.clip(a[1], -1, 1)
    return _apply("asin", x0, rigorous)[0], _apply("asin", x1, rigorous)[1]


def acos(a, rigorous):
    xp = namespace(a[0])
    x0, x1 = xp.clip(a[0], -1, 1), xp.clip(a[1], -1, 1)
    return _apply("acos", x1, rigorous)[0], _apply("acos", x0, rigorous)[1]


def _trig(name, a, rigorous, max_at):
    xp = namespace(a[0])
    wide = ~(xp.isfinite(a[0]) & xp.isfinite(a[1])) | (xp.maximum(-a[0], a[1]) > 1e6)
    x0, x1 = xp.where(wide, 0.0, a[0]), xp.where(wide, 0.0, a[1])
    l0, h0 = _apply(name, x0, rigorous)
    l1, h1 = _apply(name, x1, rigorous)

    def contains(offset):
        # Is offset + 2*pi*k inside?  Over-approximated: a false "yes" only widens.
        eps = 1e-9
        return xp.floor((x1 - offset) / (2 * np.pi) + eps) >= xp.ceil((x0 - offset) / (2 * np.pi) - eps)

    hi = xp.where(wide | contains(max_at), 1.0, xp.minimum(xp.maximum(h0, h1), 1.0))
    lo = xp.where(wide | contains(max_at + np.pi), -1.0, xp.maximum(xp.minimum(l0, l1), -1.0))
    return lo, hi


def sin(a, rigorous):
    return _trig("sin", a, rigorous, np.pi / 2)


def cos(a, rigorous):
    return _trig("cos", a, rigorous, 0.0)


def _atan2_point(y, x, rigorous):
    xp = namespace(y)
    y, x = xp.broadcast_arrays(y + 0.0, x + 0.0)
    if not rigorous:
        return _pad(xp, xp.elementary("atan2", y, x))
    y, x = xp.to_numpy(y), xp.to_numpy(x)
    v = np.array([float(_mp.atan2(p, q)) for p, q in zip(y.ravel().tolist(), x.ravel().tolist())])
    v = xp.asarray(v.reshape(y.shape))
    return xp.down(v), xp.up(v)


def atan2_cut(y, x):
    """Boxes on which atan2 is discontinuous (they meet the branch cut from below)."""
    return (y[0] < 0) & (y[1] >= 0) & (x[0] <= 0)


def atan2(y, x, rigorous):
    # Away from the cut the angle of a rectangle is extremal at a corner.
    xp = namespace(y[0])
    wide = atan2_cut(y, x) | ~xp.isfinite(y[0] + y[1] + x[0] + x[1])
    origin = (y[0] <= 0) & (y[1] >= 0) & (x[0] <= 0) & (x[1] >= 0)
    wide = wide | origin
    ends = [_atan2_point(xp.where(wide, 1.0, p), xp.where(wide, 1.0, q), rigorous) for p in y for q in x]
    lo = reduce(xp.minimum, [e[0] for e in ends])
    hi = reduce(xp.maximum, [e[1] for e in ends])
    return xp.where(wide, -3.1415926535897936, lo), xp.where(wide, 3.1415926535897936, hi)
