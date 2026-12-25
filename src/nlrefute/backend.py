"""Array backends for the batched bounding code.

``interval.py``, ``jets.py`` and ``alphabb.py`` are written against the small set
of NumPy-style functions defined here, so one implementation runs on NumPy arrays
and on PyTorch tensors on any device that has float64.

Two things must hold on every backend, since the enclosures depend on them:

* ``+ - * / sqrt`` on float64 are correctly rounded to nearest and keep
  subnormal numbers.  This is IEEE-754 behaviour; no rounding mode is changed.
* ``up`` and ``down`` step to the neighbouring float.

:func:`get_backend` tests both against NumPy before it returns a torch backend.
"""

from __future__ import annotations

import functools

import numpy as np


class BackendError(ValueError):
    """The requested backend or device cannot be used."""


_TINIEST = 5e-324  # smallest subnormal float64


class NumpyBackend:
    """NumPy itself, plus the few operations NumPy has no function for."""

    name = "numpy"
    device = "cpu"

    # The functions a backend has to provide with NumPy semantics.
    _SAME = (
        "abs amax arange argmax broadcast_arrays ceil clip concatenate einsum exp floor full full_like isfinite "
        "isnan maximum minimum moveaxis nan_to_num ones_like sign sqrt stack where zeros zeros_like"
    ).split()

    _FAST = {
        "exp": np.exp,
        "log": np.log,
        "atan": np.arctan,
        "asin": np.arcsin,
        "acos": np.arccos,
        "sin": np.sin,
        "cos": np.cos,
        "atan2": np.arctan2,
    }

    def __init__(self):
        for f in self._SAME:
            setattr(self, f, getattr(np, f))

    def __str__(self):
        return self.name

    asarray = staticmethod(functools.partial(np.asarray, dtype=float))
    index = staticmethod(np.asarray)
    to_numpy = staticmethod(np.asarray)
    flatnonzero = staticmethod(np.flatnonzero)
    constant = staticmethod(np.float64)

    @staticmethod
    def down(x):
        return np.nextafter(x, -np.inf)

    @staticmethod
    def up(x):
        return np.nextafter(x, np.inf)

    @staticmethod
    def products(a, b):
        """The four end point products of two intervals, with 0 * inf = 0."""
        try:
            with np.errstate(under="ignore", invalid="raise", over="ignore"):
                return [x * y for x in a for y in b]
        except FloatingPointError:
            with np.errstate(all="ignore"):
                return [np.where((x == 0) | (y == 0), 0.0, x * y) for x in a for y in b]

    def elementary(self, name, *args):
        """An elementary function, accurate to a few ulps."""
        with np.errstate(all="ignore"):
            return self._FAST[name](*args)


class TorchBackend:
    """float64 tensors on one device.

    Eager mode only: ``torch.compile`` could fuse a product and a sum into one
    rounding, which would break the error-free transformation in interval.add.
    """

    name = "torch"

    def __init__(self, torch, device):
        self.torch = torch
        self.device = device
        for f in "abs argmax ceil einsum exp floor full_like isfinite isnan nan_to_num ones_like sign sqrt".split():
            setattr(self, f, getattr(torch, f))
        self.zeros_like = torch.zeros_like
        self._FAST = {f: getattr(torch, f) for f in ("exp", "log", "atan", "asin", "acos", "sin", "cos", "atan2")}

    def __str__(self):
        return f"torch:{self.device}"

    # Transfer.  NumPy arrays are the format of boxes and certificates.
    def asarray(self, x):
        return self.torch.as_tensor(x, dtype=self.torch.float64, device=self.device)

    def index(self, x):
        return self.torch.as_tensor(x, device=self.device)

    def to_numpy(self, x):
        return x.detach().cpu().numpy() if self.torch.is_tensor(x) else np.asarray(x)

    constant = asarray

    # Construction.  dtype is always given: torch would default to float32.
    def _dtype(self, dtype):
        return {float: self.torch.float64, bool: self.torch.bool}[dtype]

    def zeros(self, shape, dtype=float):
        return self.torch.zeros(shape, dtype=self._dtype(dtype), device=self.device)

    def full(self, shape, value):
        shape = (shape,) if isinstance(shape, int) else shape
        return self.torch.full(shape, value, dtype=self.torch.float64, device=self.device)

    def arange(self, n):
        return self.torch.arange(n, device=self.device)

    # NumPy spelling of torch functions.
    def where(self, mask, a, b):
        if not self.torch.is_tensor(a) and not self.torch.is_tensor(b):
            a = self.asarray(a)
        return self.torch.where(mask, a, b)

    def minimum(self, a, b):
        return self.torch.minimum(a, b) if self.torch.is_tensor(b) else self.torch.clamp(a, max=b)

    def maximum(self, a, b):
        return self.torch.maximum(a, b) if self.torch.is_tensor(b) else self.torch.clamp(a, min=b)

    def clip(self, x, lo, hi):
        return self.torch.clamp(x, lo, hi)

    def amax(self, x, axis, keepdims=False):
        return self.torch.amax(x, dim=axis, keepdim=keepdims)

    def stack(self, parts, axis=0):
        return self.torch.stack(list(parts), dim=axis)

    def concatenate(self, parts, axis=0):
        return self.torch.cat(list(parts), dim=axis)

    def moveaxis(self, x, a, b):
        return self.torch.movedim(x, a, b)

    def broadcast_arrays(self, *args):
        return self.torch.broadcast_tensors(*args)

    def flatnonzero(self, x):
        return self.torch.nonzero(x.reshape(-1)).reshape(-1)

    def up(self, x):
        """Next float64 above x, by integer arithmetic on the bit pattern.

        This depends on no maths library of the device.
        """
        bits = (x + 0.0).view(self.torch.int64)  # + 0.0 turns -0.0 into 0.0
        step = (bits >> 63) | 1  # -1 for negative numbers, else 1
        return self.torch.where(x < np.inf, (bits + step).view(self.torch.float64), x)

    def down(self, x):
        return -self.up(-x)

    def products(self, a, b):
        a_zero, b_zero = [x == 0 for x in a], [y == 0 for y in b]
        return [self.torch.where(p | q, 0.0, x * y) for x, p in zip(a, a_zero) for y, q in zip(b, b_zero)]

    def elementary(self, name, *args):
        return self._FAST[name](*args)


NUMPY = NumpyBackend()


def namespace(x):
    """The backend that owns array x (NumPy for plain numbers)."""
    if isinstance(x, (np.ndarray, np.generic, float)):
        return NUMPY
    return _torch_backend(x.device)


@functools.cache
def _torch_backend(device):
    import torch

    return TorchBackend(torch, device)


def keeps_subnormals():
    """False if this process runs NumPy in a flush-to-zero mode."""
    return bool((np.full(8, _TINIEST) * 1.0 != 0).all())


def get_backend(name="numpy", device=None):
    """Return the backend, or raise :class:`BackendError` if it cannot be rigorous.

    ``name`` is ``"numpy"`` or ``"torch"``; ``device`` is a torch device such as
    ``"cpu"`` (default), ``"cuda"`` or ``"cuda:1"``.
    """
    if name == "numpy":
        if device not in (None, "cpu"):
            raise BackendError(f"the numpy backend has no device {str(device)!r}; use backend='torch'")
        return NUMPY
    if name != "torch":
        raise BackendError(f"unknown backend {name!r}; choose 'numpy' or 'torch'")
    try:
        import torch
    except ImportError as e:
        raise BackendError("the torch backend needs PyTorch: install the 'torch' extra of nlrefute") from e
    try:
        wanted = torch.device("cpu" if device is None else device)
    except RuntimeError as e:
        raise BackendError(f"bad torch device {str(device)!r}: {e}") from None
    if wanted.type == "mps":
        raise BackendError("device 'mps' has no float64, which nlrefute needs for rigorous bounds")
    try:
        # The tensor knows its full device name, for example cuda:0 for cuda.
        real = torch.zeros(1, dtype=torch.float64, device=wanted)
        if real.dtype != torch.float64:
            raise TypeError("float64 was replaced by another type")
        real.cpu().numpy()
    except (RuntimeError, TypeError, AssertionError, NotImplementedError) as e:
        reason = str(e).strip().split("\n")[0]
        raise BackendError(f"torch device {str(wanted)!r} is not usable with float64: {reason}") from None
    backend = _torch_backend(real.device)
    check_arithmetic(backend)
    return backend


def check_arithmetic(xp, count=4099):
    """Compare the basic operations bit by bit with NumPy on random numbers.

    A sample cannot prove IEEE-754 conformance, but it exposes the usual ways of
    losing it: flushed subnormals, float32, or division by a rounded reciprocal.
    """
    if not keeps_subnormals():
        raise BackendError("this process flushes subnormal numbers to zero")
    rng = np.random.default_rng(0)
    a, b = (rng.uniform(1, 2, count) * rng.choice([-1, 1], count) * 2.0 ** rng.integers(-60, 60, count) for _ in "ab")
    tiny = 2.0 ** -rng.integers(480, 540, count)  # products of two of these reach the subnormal range
    s, t = xp.asarray(a), xp.asarray(b)
    small = xp.asarray(tiny)
    edge = np.array([0.0, -0.0, 5e-324, -5e-324, 1.0, -1.0, 1.7976931348623157e308, -np.inf, np.inf])
    with np.errstate(all="ignore"):
        pairs = {
            "addition": (s + t, a + b),
            "subtraction": (s - t, a - b),
            "multiplication": (s * t, a * b),
            "division": (s / t, a / b),
            "square root": (xp.sqrt(xp.abs(s)), np.sqrt(np.abs(a))),
            "subnormal multiplication": (s * small * small, a * tiny * tiny),
            "subnormal addition": (small * small + small * small, tiny * tiny + tiny * tiny),
            "rounding up": (xp.up(s), np.nextafter(a, np.inf)),
            "rounding down": (xp.down(s), np.nextafter(a, -np.inf)),
            "rounding up at special values": (xp.up(xp.asarray(edge)), np.nextafter(edge, np.inf)),
            "rounding down at special values": (xp.down(xp.asarray(edge)), np.nextafter(edge, -np.inf)),
        }
    for what, (mine, reference) in pairs.items():
        if not np.array_equal(xp.to_numpy(mine), reference):
            raise BackendError(f"{xp}: {what} is not IEEE-754 float64 arithmetic, so bounds would not be rigorous")
