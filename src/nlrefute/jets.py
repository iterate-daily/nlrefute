"""Interval enclosures of value, gradient and Hessian by forward differentiation.

The constraint expressions are compiled once to a flat tape in which equal
subexpressions are shared.  Evaluating the tape on a batch of boxes propagates
second-order jets, so no symbolic Hessian is ever built.  The arrays may belong
to any backend; the result belongs to the same one.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import sympy as sp

from . import interval as iv
from .backend import NUMPY, namespace

INF = np.inf


class UnsupportedExpression(ValueError):
    pass


_UNARY = {
    sp.sin: "sin",
    sp.cos: "cos",
    sp.exp: "exp",
    sp.log: "log",
    sp.atan: "atan",
    sp.asin: "asin",
    sp.acos: "acos",
    sp.Abs: "abs",
}
_REWRITE = (sp.tan, sp.cot, sp.sec, sp.csc, sp.sinh, sp.cosh, sp.tanh)


class Tape:
    def __init__(self, exprs, variables):
        self.variables = list(variables)
        self.n = len(self.variables)
        iu, ju = np.triu_indices(self.n)
        full = np.zeros((self.n, self.n), dtype=int)
        full[iu, ju] = full[ju, iu] = np.arange(len(iu))
        # Rows and columns of the packed upper triangle, the packed positions of
        # the diagonal and of each matrix entry.
        self._layout = {NUMPY: (iu, ju, np.diag(full).copy(), full)}
        self.ops: list[tuple] = []
        self._memo: dict = {}
        index = {v: i for i, v in enumerate(self.variables)}
        self.roots = [self._visit(sp.sympify(e), index) for e in exprs]
        self._memo.clear()
        last: dict[int, int] = {}
        for k, op in enumerate(self.ops):
            for arg in op[1]:
                last[arg] = k
        keep = set(self.roots)
        self._free: list[list[int]] = [[] for _ in self.ops]
        for arg, k in last.items():
            if arg not in keep:
                self._free[k].append(arg)

    def _emit(self, key, op, args=(), data=None):
        self.ops.append((op, tuple(args), data))
        self._memo[key] = len(self.ops) - 1
        return self._memo[key]

    def _visit(self, e, index):
        if e in self._memo:
            return self._memo[e]
        if e in index:
            return self._emit(e, "var", (), index[e])
        if e.is_Rational:
            q = Fraction(int(e.p), int(e.q))
            return self._emit(e, "const", (), (iv.fraction_down(q), iv.fraction_up(q)))
        if e.is_Float:
            return self._visit(sp.Rational(e), index)
        if e is sp.pi:
            return self._emit(e, "const", (), (3.141592653589793, 3.1415926535897936))
        if e is sp.E:
            return self._visit(sp.exp(1, evaluate=False), index)
        if e.is_Symbol:
            raise UnsupportedExpression(f"unknown variable {e}")
        if e.is_Add:
            return self._emit(e, "add", [self._visit(a, index) for a in e.args])
        if e.is_Mul:
            coeff, rest = e.as_coeff_Mul()
            if coeff == -1:
                return self._emit(e, "neg", [self._visit(rest, index)])
            return self._emit(e, "mul", [self._visit(a, index) for a in e.args])
        if isinstance(e, sp.atan2):
            return self._emit(e, "atan2", [self._visit(a, index) for a in e.args])
        if isinstance(e, _REWRITE):
            if isinstance(e, (sp.sinh, sp.cosh, sp.tanh)):
                new = e.rewrite(sp.exp)
            else:
                x = e.args[0]
                new = {
                    sp.tan: sp.sin(x) / sp.cos(x),
                    sp.cot: sp.cos(x) / sp.sin(x),
                    sp.sec: 1 / sp.cos(x),
                    sp.csc: 1 / sp.sin(x),
                }[type(e)]
            node = self._visit(new, index)
            self._memo[e] = node
            return node
        if isinstance(e, sp.exp):
            return self._emit(e, "exp", [self._visit(e.args[0], index)])
        if e.is_Pow:
            return self._visit_pow(e, index)
        for cls, name in _UNARY.items():
            if isinstance(e, cls):
                return self._emit(e, name, [self._visit(e.args[0], index)])
        raise UnsupportedExpression(f"unsupported expression: {type(e).__name__} in {e}")

    def _visit_pow(self, e, index):
        base, p = e.args
        if p.is_Float:
            p = sp.Rational(p)
        if p.is_Integer:
            k = int(p)
            if k < 0:
                inner = self._visit(base**-k, index)
                return self._emit(e, "recip", [inner])
            return self._emit(e, "ipow", [self._visit(base, index)], k)
        if p.is_Rational and p.q == 2:
            root = self._memo.get(("sqrt", base))
            if root is None:
                root = self._emit(("sqrt", base), "sqrt", [self._visit(base, index)])
            k = int(p.p)
            if k == 1:
                self._memo[e] = root
                return root
            node = root if abs(k) == 1 else self._emit(("p", e), "ipow", [root], abs(k))
            return node if k > 0 else self._emit(e, "recip", [node])
        return self._visit(sp.exp(p * sp.log(base), evaluate=False), index)

    def _indices(self, xp):
        if xp not in self._layout:
            self._layout[xp] = tuple(xp.index(k) for k in self._layout[NUMPY])
        return self._layout[xp]

    def eval(self, lo, hi, order=2, rigorous=False):
        """Evaluate on N boxes given by (N, n) arrays.

        Returns one ``(value, gradient, hessian, undefined)`` per root.  The
        Hessian has shape (N, n, n); entries beyond ``order`` are None.
        ``undefined`` marks boxes on which the expression has no real value
        anywhere (root or log of a negative number).
        """
        count = lo.shape[0]
        slots: list = [None] * len(self.ops)
        xp = namespace(lo)
        with np.errstate(all="ignore"):
            for k, (op, args, data) in enumerate(self.ops):
                slots[k] = self._step(op, [slots[a] for a in args], data, lo, hi, order, rigorous, xp)
                for a in self._free[k]:
                    slots[a] = None
        return [self._unpack(slots[r], count, order, xp) for r in self.roots]

    def _unpack(self, jet, count, order, xp):
        v, g, h, undefined = jet
        n = self.n
        if order >= 1 and g is None:
            g = xp.zeros((count, n)), xp.zeros((count, n))
        if order >= 2:
            if h is None:
                h = xp.zeros((count, n, n)), xp.zeros((count, n, n))
            else:
                full = self._indices(xp)[3]
                h = h[0][:, full], h[1][:, full]
        return v, g, h, undefined

    def _step(self, op, args, data, lo, hi, order, rigorous, xp):
        """One tape instruction.

        During propagation a gradient or Hessian of None means "identically
        zero", and Hessians hold only the upper triangle, as (N, n(n+1)/2).
        """
        count = lo.shape[0]
        if op == "const":
            return (xp.full(count, data[0]), xp.full(count, data[1])), None, None, xp.zeros(count, bool)
        if op == "var":
            g = None
            if order >= 1:
                unit = xp.zeros((count, self.n))
                unit[:, data] = 1.0
                g = unit, unit
            return (lo[:, data], hi[:, data]), g, None, xp.zeros(count, bool)
        if op == "neg":
            v, g, h, u = args[0]
            return iv.neg(v), g and iv.neg(g), h and iv.neg(h), u
        if op == "add":
            acc = args[0]
            for b in args[1:]:
                acc = iv.add(acc[0], b[0]), _plus(acc[1], b[1]), _plus(acc[2], b[2]), acc[3] | b[3]
            return acc
        if op == "mul":
            acc = args[0]
            for b in args[1:]:
                acc = self._mul(acc, b, order)
            return acc
        if op == "atan2":
            return self._atan2(args[0], args[1], order, rigorous)
        return self._unary(op, args[0], data, order, rigorous)

    def _cross(self, g, f):
        """Upper triangle of g f' + f g'."""
        if g is None or f is None:
            return None
        i, j, _, _ = self._indices(namespace(g[0]))
        one = iv.mul((g[0][:, i], g[1][:, i]), (f[0][:, j], f[1][:, j]))
        two = iv.mul((g[0][:, j], g[1][:, j]), (f[0][:, i], f[1][:, i]))
        return iv.add(one, two)

    def _outer(self, g):
        """Upper triangle of g g', with the diagonal evaluated as a square."""
        if g is None:
            return None
        i, j, diagonal, _ = self._indices(namespace(g[0]))
        lo, hi = iv.mul((g[0][:, i], g[1][:, i]), (g[0][:, j], g[1][:, j]))
        lo[:, diagonal], hi[:, diagonal] = iv.sqr(g)
        return lo, hi

    def _mul(self, a, b, order):
        g = h = None
        if order >= 1:
            g = _plus(_times(a[0], b[1]), _times(b[0], a[1]))
        if order >= 2:
            h = _plus(_times(a[0], b[2]), _times(b[0], a[2]))
            h = _plus(h, self._cross(a[1], b[1]))
        return iv.mul(a[0], b[0]), g, h, a[3] | b[3]

    def _unary(self, op, a, data, order, rigorous):
        x, g, h, undefined = a
        v, d1, d2, never = _scalar(op, x, data, order if g is not None else 0, rigorous)
        ng = nh = None
        if order >= 1 and g is not None:
            ng = _times(d1, g)
        if order >= 2 and g is not None:
            nh = _plus(_times(d1, h), _times(d2, self._outer(g)))
        return v, ng, nh, undefined | never

    def _atan2(self, y, x, order, rigorous):
        v = iv.atan2(y[0], x[0], rigorous)
        g = h = None
        if order >= 1:
            cut = iv.atan2_cut(y[0], x[0])
            r = iv.recip(iv.add(iv.sqr(y[0]), iv.sqr(x[0])))
            fy = _entire(cut, iv.mul(x[0], r))
            fx = _entire(cut, iv.mul(iv.neg(y[0]), r))
            g = _plus(_times(fy, y[1]), _times(fx, x[1]))
        if order >= 2:
            r2 = iv.sqr(r)
            fxx = _entire(cut, iv.mul(iv.scale(2.0, iv.mul(x[0], y[0])), r2))
            fxy = _entire(cut, iv.mul(iv.sub(iv.sqr(y[0]), iv.sqr(x[0])), r2))
            h = _plus(_times(fy, y[2]), _times(fx, x[2]))
            h = _plus(h, _times(fxx, self._outer(x[1])))
            h = _plus(h, _times(iv.neg(fxx), self._outer(y[1])))  # f_yy = -f_xx
            h = _plus(h, _times(fxy, self._cross(x[1], y[1])))
        return v, g, h, y[3] | x[3]


def _plus(a, b):
    """Sum in which None stands for zero."""
    if a is None:
        return b
    return a if b is None else iv.add(a, b)


def _times(s, a):
    """Scalar interval (N,) times a gradient or Hessian (N, k); None is zero."""
    return None if a is None else iv.mul((s[0][:, None], s[1][:, None]), a)


def _entire(mask, a):
    xp = namespace(a[0])
    return xp.where(mask, -INF, a[0]), xp.where(mask, INF, a[1])


def _const(c, like):
    xp = namespace(like)
    return xp.full_like(like, c), xp.full_like(like, c)


def _scalar(op, x, k, order, rigorous):
    """Value, first and second derivative of a scalar function on the interval x,
    and the mask of intervals that miss its domain entirely.

    A derivative is the whole line wherever the function is undefined or not
    differentiable somewhere in x, which disables the alpha-BB bound there.
    """
    xp = namespace(x[0])
    never = xp.zeros(x[0].shape, bool)
    d1 = d2 = None
    if op == "ipow":
        v = iv.ipow(x, k)
        if order >= 1:
            d1 = iv.scale(float(k), iv.ipow(x, k - 1)) if k > 1 else _const(1.0, x[0])
        if order >= 2:
            if k > 2:
                d2 = iv.scale(float(k * (k - 1)), iv.ipow(x, k - 2))
            else:
                d2 = _const(2.0 if k == 2 else 0.0, x[0])
    elif op == "recip":
        v = iv.recip(x)
        if order >= 1:
            v2 = iv.sqr(v)
            d1, d2 = iv.neg(v2), iv.scale(2.0, iv.mul(v2, v))
    elif op == "sqrt":
        never = x[1] < 0
        v = iv.sqrt(x)
        if order >= 1:
            bad = x[0] <= 0
            r = iv.recip(v)
            d1 = _entire(bad, iv.scale(0.5, r))
            d2 = _entire(bad, iv.scale(-0.25, iv.mul(r, iv.sqr(r))))
    elif op == "exp":
        v = d1 = d2 = iv.exp(x, rigorous)
    elif op == "log":
        never = x[1] < 0
        v = iv.log(x, rigorous)
        if order >= 1:
            bad = x[0] <= 0
            r = iv.recip(x)
            d1, d2 = _entire(bad, r), _entire(bad, iv.neg(iv.sqr(r)))
    elif op == "sin":
        v = iv.sin(x, rigorous)
        if order >= 1:
            d1, d2 = iv.cos(x, rigorous), iv.neg(v)
    elif op == "cos":
        v = iv.cos(x, rigorous)
        if order >= 1:
            d1, d2 = iv.neg(iv.sin(x, rigorous)), iv.neg(v)
    elif op == "atan":
        v = iv.atan(x, rigorous)
        if order >= 1:
            d1 = iv.recip(iv.add(_const(1.0, x[0]), iv.sqr(x)))
            d2 = iv.scale(-2.0, iv.mul(x, iv.sqr(d1)))
    elif op in ("asin", "acos"):
        never = (x[1] < -1) | (x[0] > 1)
        v = getattr(iv, op)(x, rigorous)
        if order >= 1:
            bad = (x[0] <= -1) | (x[1] >= 1)
            r = iv.recip(iv.sqrt(iv.sub(_const(1.0, x[0]), iv.sqr(x))))
            d1, d2 = r, iv.mul(x, iv.mul(r, iv.sqr(r)))
            if op == "acos":
                d1, d2 = iv.neg(d1), iv.neg(d2)
            d1, d2 = _entire(bad, d1), _entire(bad, d2)
    elif op == "abs":
        pos, minus = x[0] >= 0, x[1] <= 0
        lo = xp.where(pos, x[0], xp.where(minus, -x[1], 0.0))
        v = lo, xp.maximum(xp.abs(x[0]), xp.abs(x[1]))
        d1 = xp.where(pos & ~minus, 1.0, -1.0), xp.where(minus & ~pos, -1.0, 1.0)
        d2 = _entire(~(pos | minus), _const(0.0, x[0]))
    else:  # pragma: no cover
        raise AssertionError(op)
    return v, d1, d2, never
