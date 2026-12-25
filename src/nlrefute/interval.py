"""Vectorised interval arithmetic with outward rounding.

An interval is a pair ``(lo, hi)`` of float64 arrays.  The basic operations are
rounded outward by at most one ulp, which is rigorous because IEEE-754 requires
``+ - * / sqrt`` to be correctly rounded.  Elementary functions come in two
versions: a fast one (NumPy, widened by a few ulps, used while searching) and a
rigorous one (mpmath at 80 bits, then rounded outward, used when a certificate
is checked).
"""

from __future__ import annotations

from fractions import Fraction

import mpmath
import numpy as np

INF = np.inf
_mp = mpmath.MPContext()
_mp.prec = 80


def down(x):
    return np.nextafter(x, -INF)


def up(x):
    return np.nextafter(x, INF)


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
    return np.where(lo_ok, lo, down(lo)), np.where(hi_ok, hi, up(hi))


def neg(a):
    return -a[1], -a[0]


def sub(a, b):
    return add(a, neg(b))


def mul(a, b):
    p = _products(a, b)
    lo = np.minimum(np.minimum(p[0], p[1]), np.minimum(p[2], p[3]))
    hi = np.maximum(np.maximum(p[0], p[1]), np.maximum(p[2], p[3]))
    # Zero is kept exact: _products never lets a non-zero product round to 0.
    return np.where(lo == 0, 0.0, down(lo)), np.where(hi == 0, 0.0, up(hi))


_TINY = np.finfo(float).tiny


def _products(a, b):
    """The four end point products, with 0 * inf = 0 and underflow moved away from 0."""
    out = []
    for x in a:
        for y in b:
            try:
                with np.errstate(under="raise", invalid="raise", over="ignore"):
                    p = x * y
            except FloatingPointError:
                with np.errstate(all="ignore"):
                    p = x * y
                zero = (x == 0) | (y == 0)
                p = np.where(zero, 0.0, np.where(p == 0, np.sign(x) * np.sign(y) * _TINY, p))
            out.append(p)
    return out


def scale(c, a):
    """Multiply by the exactly representable constant c."""
    if c == 1:
        return a
    if c == -1:
        return neg(a)
    return mul((np.float64(c), np.float64(c)), a)


def sqr(a):
    lo, hi = np.abs(a[0]), np.abs(a[1])
    small = np.where((a[0] <= 0) & (a[1] >= 0), 0.0, np.minimum(lo, hi))
    big = np.maximum(lo, hi)
    return np.maximum(down(small * small), 0.0), np.where(big == 0, 0.0, up(big * big))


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
    bad = (a[0] <= 0) & (a[1] >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, hi = down(1.0 / a[1]), up(1.0 / a[0])
    return np.where(bad, -INF, lo), np.where(bad, INF, hi)


def sqrt(a):
    """Square root on the part of ``a`` that lies in [0, inf)."""
    lo = np.sqrt(np.maximum(a[0], 0.0))
    hi = np.sqrt(np.maximum(a[1], 0.0))
    return np.maximum(down(lo), 0.0), np.where(hi == 0, 0.0, up(hi))


def _apply(name, x, rigorous):
    """Enclosure (lo, hi) of an elementary function at every point of x."""
    x = np.asarray(x, dtype=float)
    if not rigorous:
        with np.errstate(all="ignore"):
            v = _NUMPY[name](x)
        pad = 8 * np.spacing(np.abs(v))
        pad = np.where(np.isfinite(pad), pad, 0.0)
        return v - pad, v + pad
    flat, inverse = np.unique(x.ravel(), return_inverse=True)
    f = getattr(_mp, name)
    values = np.array([_mp_value(f, name, float(t)) for t in flat])
    v = values[inverse].reshape(x.shape)
    return down(v), up(v)


def _mp_value(f, name, t):
    if name == "exp" and t > 709.7:
        return INF
    if name == "log" and t <= 0:
        return -INF
    return float(f(_mp.mpf(t)))


_NUMPY = {
    "exp": np.exp,
    "log": np.log,
    "atan": np.arctan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "sin": np.sin,
    "cos": np.cos,
}


def exp(a, rigorous):
    lo = np.maximum(_apply("exp", a[0], rigorous)[0], 0.0)
    return lo, _apply("exp", a[1], rigorous)[1]


def log(a, rigorous):
    x0, x1 = np.maximum(a[0], 0.0), np.maximum(a[1], 0.0)
    return _apply("log", x0, rigorous)[0], _apply("log", x1, rigorous)[1]


def atan(a, rigorous):
    return _apply("atan", a[0], rigorous)[0], _apply("atan", a[1], rigorous)[1]


def asin(a, rigorous):
    x0, x1 = np.clip(a[0], -1, 1), np.clip(a[1], -1, 1)
    return _apply("asin", x0, rigorous)[0], _apply("asin", x1, rigorous)[1]


def acos(a, rigorous):
    x0, x1 = np.clip(a[0], -1, 1), np.clip(a[1], -1, 1)
    return _apply("acos", x1, rigorous)[0], _apply("acos", x0, rigorous)[1]


def _trig(name, a, rigorous, max_at):
    wide = ~(np.isfinite(a[0]) & np.isfinite(a[1])) | (np.maximum(-a[0], a[1]) > 1e6)
    x0, x1 = np.where(wide, 0.0, a[0]), np.where(wide, 0.0, a[1])
    l0, h0 = _apply(name, x0, rigorous)
    l1, h1 = _apply(name, x1, rigorous)

    def contains(offset):
        # Is offset + 2*pi*k inside?  Over-approximated: a false "yes" only widens.
        eps = 1e-9
        return np.floor((x1 - offset) / (2 * np.pi) + eps) >= np.ceil((x0 - offset) / (2 * np.pi) - eps)

    hi = np.where(wide | contains(max_at), 1.0, np.minimum(np.maximum(h0, h1), 1.0))
    lo = np.where(wide | contains(max_at + np.pi), -1.0, np.maximum(np.minimum(l0, l1), -1.0))
    return lo, hi


def sin(a, rigorous):
    return _trig("sin", a, rigorous, np.pi / 2)


def cos(a, rigorous):
    return _trig("cos", a, rigorous, 0.0)


def _atan2_point(y, x, rigorous):
    y, x = np.broadcast_arrays(np.asarray(y) + 0.0, np.asarray(x) + 0.0)
    if not rigorous:
        v = np.arctan2(y, x)
        pad = 8 * np.spacing(np.abs(v))
        return v - pad, v + pad
    v = np.array([float(_mp.atan2(p, q)) for p, q in zip(y.ravel().tolist(), x.ravel().tolist())])
    v = v.reshape(y.shape)
    return down(v), up(v)


def atan2_cut(y, x):
    """Boxes on which atan2 is discontinuous (they meet the branch cut from below)."""
    return (y[0] < 0) & (y[1] >= 0) & (x[0] <= 0)


def atan2(y, x, rigorous):
    # Away from the cut the angle of a rectangle is extremal at a corner.
    wide = atan2_cut(y, x) | ~np.isfinite(y[0] + y[1] + x[0] + x[1])
    origin = (y[0] <= 0) & (y[1] >= 0) & (x[0] <= 0) & (x[1] >= 0)
    wide = wide | origin
    ends = [_atan2_point(np.where(wide, 1.0, p), np.where(wide, 1.0, q), rigorous) for p in y for q in x]
    lo = np.minimum.reduce([e[0] for e in ends])
    hi = np.maximum.reduce([e[1] for e in ends])
    return np.where(wide, -3.1415926535897936, lo), np.where(wide, 3.1415926535897936, hi)
