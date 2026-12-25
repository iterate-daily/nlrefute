"""alpha-BB branch and bound with rigorous convex underestimators.

On a box X every constraint c_j is replaced by

    U_j(x) = c_j(x) + sum_i alpha_ji * (lb_i - x_i) * (ub_i - x_i)

with alpha_ji from the scaled Gershgorin bound on an interval enclosure of the
Hessian, so U_j is convex on X and U_j <= c_j there.  A tangent plane of a convex
function is a global underestimator, hence for any point x_j in X and mu >= 0

    sum_j mu_j * (U_j(x_j) + grad U_j(x_j) . (x - x_j)) > 0   for all x in X

proves that X holds no feasible point.  The left side is affine, so its minimum
over X is computed directly.  All of it is evaluated in interval arithmetic; the
choice of x_j and mu is heuristic and needs no trust.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import interval as iv
from .backend import NUMPY, get_backend, keeps_subnormals, namespace
from .bounds import derive_box
from .jets import Tape
from .model import Constraint

LEAF = -1


def _isum(a, axis):
    """Interval sum along an axis (sequential, so that rounding stays outward)."""
    xp = namespace(a[0])
    lo, hi = xp.moveaxis(a[0], axis, 0), xp.moveaxis(a[1], axis, 0)
    acc = lo[0], hi[0]
    for k in range(1, lo.shape[0]):
        acc = iv.add(acc, (lo[k], hi[k]))
    return acc


def gershgorin_alpha(h, lo, hi):
    """alpha >= max(0, -1/2 (h_ii - sum_{j != i} |h_ij| d_j / d_i)), rounded up."""
    xp = namespace(lo)
    n = lo.shape[1]
    i = xp.arange(n)
    width = xp.maximum(hi - lo, np.finfo(float).tiny)
    size = xp.maximum(xp.abs(h[0]), xp.abs(h[1]))
    size[:, i, i] = 0.0
    # d only has to be some positive vector, so its rounding does not matter, but
    # the ratio d_j / d_i does.
    ratio = iv.up(width[:, None, :] / width[:, :, None])
    row = xp.where(size == 0, 0.0, iv.up(size * ratio))
    total = -h[0][:, i, i]
    for j in range(n):
        total = iv.up(total + row[:, :, j])
    return xp.maximum(0.5 * total, 0.0)


def _tangents(tape, lo, hi, alpha, points, rigorous):
    """Interval value and slope of the tangent of U_j at points[:, j]."""
    xp = namespace(lo)
    m = len(tape.roots)
    values, slopes = [], []
    count = lo.shape[0]
    flat = points.reshape(count * m, lo.shape[1])
    jets = tape.eval(flat, flat, 1, rigorous)
    for j in range(m):
        pick = xp.arange(count) * m + j
        v, g, _, undefined = jets[j]
        x = points[:, j]
        a = alpha[:, j], alpha[:, j]
        left = iv.sub((lo, lo), (x, x))
        right = iv.sub((hi, hi), (x, x))
        shift = _isum(iv.mul(a, iv.mul(left, right)), 1)
        value = iv.add((v[0][pick], v[1][pick]), shift)
        slope = iv.sub((g[0][pick], g[1][pick]), iv.mul(a, iv.add(left, right)))
        bad = undefined[pick] | ~xp.isfinite(alpha[:, j]).all(axis=1)
        values.append((xp.where(bad, -np.inf, value[0]), xp.where(bad, np.inf, value[1])))
        slopes.append(slope)
    stack = lambda parts: tuple(xp.stack([p[k] for p in parts], axis=1) for k in (0, 1))  # noqa: E731
    return stack(values), stack(slopes)


def _affine_minimum(value, slope, x, lo, hi):
    """Lower bound over the box of value + slope . (y - x)."""
    left = iv.mul(slope, iv.sub((lo, lo), (x, x)))[0]
    right = iv.mul(slope, iv.sub((hi, hi), (x, x)))[0]
    worst = namespace(left).minimum(left, right)
    return iv.add(value, _isum((worst, worst), worst.ndim - 1))[0]


def _box_jets(tape, lo, hi, rigorous):
    xp = namespace(lo)
    jets = tape.eval(lo, hi, 2, rigorous)
    alpha = xp.stack([gershgorin_alpha(h, lo, hi) for _, _, h, _ in jets], axis=1)
    alpha = xp.where(xp.isnan(alpha), np.inf, alpha)
    return jets, alpha


def _closed_by_value(jets, strict):
    done = namespace(jets[0][0][0]).zeros(jets[0][0][0].shape[0], bool)
    for (v, _, _, undefined), s in zip(jets, strict):
        done |= undefined | ((v[0] >= 0) if s else (v[0] > 0))
    return done


def _closed_by_tangents(tape, lo, hi, alpha, points, mu, strict, rigorous):
    value, slope = _tangents(tape, lo, hi, alpha, points, rigorous)
    lb = _affine_minimum(value, slope, points, lo[:, None, :], hi[:, None, :])
    done = ((lb > 0) | (namespace(lo).index(strict)[None] & (lb >= 0))).any(axis=1)
    if mu is not None:
        done |= _combined(value, slope, points, lo, hi, mu) > 0
    return done, value, slope


def _combined(value, slope, points, lo, hi, mu):
    """Rigorous lower bound of the mu-weighted sum of the tangents over the box."""
    xp = namespace(lo)
    m2 = mu[:, :, None], mu[:, :, None]
    w = iv.mul(m2, slope)
    # A zero weight removes the constraint even if its slope is unbounded.
    w = tuple(xp.where(mu[:, :, None] == 0, 0.0, p) for p in w)
    centre = (lo + hi) / 2
    offset = iv.sub((centre[:, None], centre[:, None]), (points, points))
    at_centre = iv.add(value, _isum(iv.mul(slope, offset), 2))
    const = iv.mul((mu, mu), at_centre)
    const = tuple(xp.where(mu == 0, 0.0, p) for p in const)
    return _affine_minimum(_isum(const, 1), _isum(w, 1), centre, lo, hi)


def _model_minimiser(jets, alpha, lo, hi, g0):
    """Approximate minimisers of each U_j over the box from its quadratic model."""
    xp = namespace(lo)
    centre, half = (lo + hi) / 2, (hi - lo) / 2
    n = lo.shape[1]
    out = []
    for j, (_, _, h, _) in enumerate(jets):
        a = xp.where(xp.isfinite(alpha[:, j]), alpha[:, j], 0.0)
        q = xp.nan_to_num((h[0] + h[1]) / 2, nan=0.0, posinf=0.0, neginf=0.0)
        q[:, xp.arange(n), xp.arange(n)] += 2 * a
        g = xp.nan_to_num(g0[j], nan=0.0, posinf=0.0, neginf=0.0)
        d = xp.zeros_like(centre)
        for _ in range(8):
            for i in range(n):
                r = g[:, i] + xp.einsum("ki,ki->k", q[:, i], d) - q[:, i, i] * d[:, i]
                step = xp.where(q[:, i, i] > 0, -r / xp.where(q[:, i, i] > 0, q[:, i, i], 1.0), -xp.sign(r) * np.inf)
                step = xp.where(r == 0, 0.0, step)
                d[:, i] = xp.clip(step, -half[:, i], half[:, i])
        out.append(xp.clip(centre + d, lo, hi))
    return xp.stack(out, axis=1)


def _multipliers(value, slope, points, lo, hi, rounds=40):
    """Heuristic weights maximising the combined bound (exponentiated gradient)."""
    xp = namespace(lo)
    centre, half = (lo + hi) / 2, (hi - lo) / 2
    s = (slope[0] + slope[1]) / 2
    v = value[0] + xp.einsum("kji,kji->kj", s, centre[:, None] - points)
    ok = xp.isfinite(v) & xp.isfinite(s).all(axis=2)
    s = xp.where(ok[:, :, None], s, 0.0)
    size = xp.abs(s * half[:, None]).sum(axis=2) + xp.abs(xp.where(ok, v, 0.0)) + 1e-300
    s, v = s / size[:, :, None], xp.where(ok, v / size, -10.0)
    ok = xp.where(ok, 1.0, 0.0)
    mu = ok / xp.maximum(ok.sum(axis=1, keepdims=True), 1.0)
    best, best_mu = xp.full(len(lo), -np.inf), mu
    for t in range(rounds):
        total = xp.einsum("kj,kji->ki", mu, s)
        bound = (mu * v).sum(axis=1) - (xp.abs(total) * half).sum(axis=1)
        better = bound > best
        best = xp.where(better, bound, best)
        best_mu = xp.where(better[:, None], mu, best_mu)
        grad = v - xp.einsum("ki,kji->kj", xp.sign(total) * half, s)
        mu = mu * xp.exp(xp.clip(4.0 / math.sqrt(t + 1) * grad, -50, 50))
        mu = mu / xp.maximum(mu.sum(axis=1, keepdims=True), 1e-300)
    return best_mu / size


@dataclass
class BoxCertificate:
    """A branch-and-bound tree whose leaves are all proved empty.

    ``decisions[k]`` lists, for the boxes of level k in order, the variable that
    was bisected or -1 for a leaf.  Leaves carry the tangent points and weights.
    """

    constraints: list[Constraint]
    variables: list
    lower: np.ndarray
    upper: np.ndarray
    decisions: list[np.ndarray] = field(default_factory=list)
    points: list[np.ndarray] = field(default_factory=list)
    weights: list[np.ndarray] = field(default_factory=list)

    @property
    def leaves(self) -> int:
        return int(sum((d == LEAF).sum() for d in self.decisions))

    def verify(self, deadline=None, chunk=512, backend="numpy", device=None) -> bool:
        """Rebuild the tree and re-prove each leaf in rigorous interval arithmetic.

        Also re-derives the root box from the constraints.
        """
        xp = get_backend(backend, device)
        if not keeps_subnormals():
            return False  # some library switched the CPU to flush-to-zero
        with np.errstate(all="ignore"):
            return self._verify(deadline, chunk, xp)

    def _verify(self, deadline, chunk, xp):
        lo, hi = derive_box(self.constraints, self.variables)
        if not (np.all(self.lower <= lo) and np.all(self.upper >= hi)):
            return False
        tape = Tape([c.expr for c in self.constraints], self.variables)
        strict = [c.strict for c in self.constraints]
        lo, hi = self.lower[None], self.upper[None]
        for dims, points, weights in zip(self.decisions, self.points, self.weights):
            leaf = dims == LEAF
            if len(dims) != len(lo) or leaf.sum() != len(points) or np.any(weights < 0):
                return False
            l, h = lo[leaf], hi[leaf]
            for k in range(0, len(l), chunk):
                if deadline is not None and time.monotonic() > deadline:
                    return False
                part = slice(k, k + chunk)
                boxes = [xp.asarray(a[part]) for a in (l, h, points, weights)]
                if not _prove(tape, *boxes, strict).all():
                    return False
            lo, hi = split(lo[~leaf], hi[~leaf], dims[~leaf])
        return len(lo) == 0

    def __str__(self):
        return f"branch-and-bound tree with {self.leaves} leaves, depth {len(self.decisions) - 1}"


def _prove(tape, lo, hi, points, mu, strict):
    xp = namespace(lo)
    if not (xp.isfinite(lo) & xp.isfinite(hi)).all():
        values = tape.eval(lo, hi, 0, True)
        return _closed_by_value(values, strict)
    jets, alpha = _box_jets(tape, lo, hi, True)
    done = _closed_by_value(jets, strict)
    rest = xp.flatnonzero(~done)
    if len(rest):
        l, h, p = lo[rest], hi[rest], points[rest]
        if ((p < l[:, None]) | (p > h[:, None])).any():
            return done
        done[rest], _, _ = _closed_by_tangents(tape, l, h, alpha[rest], p, mu[rest], strict, True)
    return done


def split(lo, hi, dims):
    """Bisect box k along dims[k]; children are adjacent in the output."""
    k = np.arange(len(lo))
    mid = lo[k, dims] / 2 + hi[k, dims] / 2
    a, b = hi.copy(), lo.copy()
    a[k, dims] = mid
    b[k, dims] = mid
    n = lo.shape[1]
    return np.stack([lo, b], 1).reshape(-1, n), np.stack([a, hi], 1).reshape(-1, n)


def _choose(jets, lo, hi, root_width):
    """Bisect the variable with the largest |dc/dx_i| * width; else the widest."""
    xp = namespace(lo)
    width = hi - lo
    relative = width / root_width
    smear = xp.zeros_like(width)
    for _, g, _, _ in jets:
        s = xp.maximum(xp.abs(g[0]), xp.abs(g[1])) * width
        s = xp.where(xp.isfinite(s).all(axis=1)[:, None], s, 0.0)
        smear = xp.maximum(smear, s / xp.maximum(xp.amax(s, 1, keepdims=True), 1e-300))
    smear = xp.where(relative < xp.amax(relative, 1, keepdims=True) / 16, 0.0, smear)
    use = xp.amax(smear, 1) > 0
    return xp.where(use, xp.argmax(smear, 1), xp.argmax(relative, 1))


def branch_and_bound(constraints, variables, lo, hi, deadline, max_boxes=2_000_000, chunk=512, on_point=None, xp=NUMPY):
    """Try to prove the finite box empty.

    ``on_point(x)`` is called with promising points and may return a witness.
    Bounds are computed ``chunk`` boxes at a time on the backend ``xp``; the tree
    itself is kept in NumPy arrays.
    Returns ``(certificate, witness, stats)``.
    """
    tape = Tape([c.expr for c in constraints], variables)
    strict = [c.strict for c in constraints]
    m, n = len(constraints), len(variables)
    cert = BoxCertificate(list(constraints), list(variables), lo.copy(), hi.copy())
    stats = {"backend": str(xp), "boxes": 0, "depth": 0, "stopped": ""}
    root_width = np.where(hi > lo, hi - lo, 1.0)
    level_lo, level_hi = lo[None], hi[None]

    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        # No finite box: only the interval value over the whole region can decide.
        stats["boxes"] = 1
        if _closed_by_value(tape.eval(xp.asarray(level_lo), xp.asarray(level_hi), 0, False), strict)[0]:
            cert.decisions, cert.points = [np.array([LEAF])], [np.zeros((1, m, n))]
            cert.weights = [np.zeros((1, m))]
            return cert, None, stats
        stats["stopped"] = "unbounded"
        return None, None, stats

    while len(level_lo):
        dims, points, weights = [], [], []
        next_lo, next_hi = [], []
        for k in range(0, len(level_lo), chunk):
            if time.monotonic() > deadline:
                stats["stopped"] = "timeout"
                return None, None, stats
            if stats["boxes"] >= max_boxes:
                stats["stopped"] = "box limit"
                return None, None, stats
            l, h = level_lo[k : k + chunk], level_hi[k : k + chunk]
            stats["boxes"] += len(l)
            done, p, mu, dim, witness = examine(tape, l, h, strict, root_width, on_point, xp)
            if witness is not None:
                return None, witness, stats
            d = np.where(done, LEAF, dim)
            open_ = ~done
            if np.any((h - l)[open_, d[open_]] <= 1e-13 * (1 + np.abs(l[open_, d[open_]]))):
                stats["stopped"] = "resolution limit"
                return None, None, stats
            dims.append(d)
            points.append(p[done])
            weights.append(mu[done])
            a, b = split(l[open_], h[open_], d[open_])
            next_lo.append(a)
            next_hi.append(b)
        cert.decisions.append(np.concatenate(dims))
        cert.points.append(np.concatenate(points))
        cert.weights.append(np.concatenate(weights))
        level_lo, level_hi = np.concatenate(next_lo), np.concatenate(next_hi)
        stats["depth"] += bool(len(level_lo))
    return cert, None, stats


def examine(tape, lo, hi, strict, root_width, on_point=None, xp=NUMPY):
    """Bound a batch of boxes, given and returned as NumPy arrays.

    Returns ``(closed, points, weights, dims, witness)``: which boxes were found
    empty, the tangent points and weights used, and the variable to split.
    """
    lo, hi = xp.asarray(lo), xp.asarray(hi)
    with np.errstate(all="ignore"):
        done, points, mu, jets, witness = _process(tape, lo, hi, strict, on_point, xp)
        if witness is not None:
            return None, None, None, None, witness
        dims = _choose(jets, lo, hi, xp.asarray(root_width))
    return (*map(xp.to_numpy, (done, points, mu, dims)), None)


def _process(tape, lo, hi, strict, on_point, xp):
    m = len(strict)
    jets, alpha = _box_jets(tape, lo, hi, False)
    done = _closed_by_value(jets, strict)
    centre = (lo + hi) / 2
    points = xp.stack([centre] * m, axis=1)
    mu = xp.zeros((len(lo), m))
    rest = xp.flatnonzero(~done)
    if not len(rest):
        return done, points, mu, jets, None
    l, h, a, c = lo[rest], hi[rest], alpha[rest], centre[rest]
    sub = [
        ((v[0][rest], v[1][rest]), (g[0][rest], g[1][rest]), (q[0][rest], q[1][rest]), u[rest]) for v, g, q, u in jets
    ]
    mid = tape.eval(c, c, 1, False)
    if on_point is not None:
        worst = xp.to_numpy(xp.amax(xp.stack([v[1] for v, _, _, _ in mid]), 0))
        k = int(np.argmin(np.where(np.isnan(worst), np.inf, worst)))
        if worst[k] <= 0 and (w := on_point(xp.to_numpy(c[k]))) is not None:
            return done, points, mu, jets, w
    p = _model_minimiser(sub, a, l, h, [(g[0] + g[1]) / 2 for _, g, _, _ in mid])
    closed, value, slope = _closed_by_tangents(tape, l, h, a, p, None, strict, False)
    points[rest] = p
    if m > 1 and not closed.all():
        with np.errstate(all="ignore"):
            w = xp.nan_to_num(_multipliers(value, slope, p, l, h), nan=0.0, posinf=0.0)
            closed |= _combined(value, slope, p, l, h, w) > 0
        mu[rest] = w
    done[rest] = closed
    return done, points, mu, jets, None
