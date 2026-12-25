"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .parser import ParseError
from .solve import METHODS, refute


def _bound(text):
    try:
        name, rest = text.split("=", 1)
        lo, hi = rest.split(":")
    except ValueError:
        raise argparse.ArgumentTypeError("expected NAME=LO:HI") from None
    import sympy as sp

    try:
        return name.strip(), tuple(sp.Rational(v) if v.strip() else None for v in (lo, hi))
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"bad number in {text!r}") from None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="nlrefute",
        description="Try to prove that nonlinear constraints over the reals have no solution.",
    )
    ap.add_argument("file", nargs="?", help="constraint file (infix or .smt2); '-' for stdin")
    ap.add_argument("-e", "--expr", action="append", default=[], help="constraint text; may be repeated")
    ap.add_argument("-b", "--bound", action="append", default=[], type=_bound, metavar="NAME=LO:HI")
    ap.add_argument("-m", "--method", choices=METHODS, default="auto")
    ap.add_argument("-t", "--timeout", type=float, default=60.0, help="seconds (default 60)")
    ap.add_argument("--max-degree", type=int, help="highest Handelman degree")
    ap.add_argument("--max-boxes", type=int, default=2_000_000, help="alpha-BB box limit")
    ap.add_argument(
        "--atan2-order", choices=("yx", "xy"), default="yx", help="argument order of atan2/arctan2 in the input"
    )
    ap.add_argument("--backend", choices=("numpy", "torch"), default="numpy", help="arrays used by alpha-BB")
    ap.add_argument("--device", help="torch device, e.g. cpu (default) or cuda")
    ap.add_argument("--batch-size", type=int, default=512, help="boxes bounded at a time (default 512)")
    ap.add_argument("--certificate", action="store_true", help="print the certificate")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--version", action="version", version=__version__)
    args = ap.parse_args(argv)
    if not args.file and not args.expr:
        ap.error("give a file or at least one -e")
    try:
        items = list(args.expr)
        if args.file:
            items.append(sys.stdin.read() if args.file == "-" else Path(args.file).read_text())
        r = refute(
            items,
            dict(args.bound),
            method=args.method,
            timeout=args.timeout,
            max_degree=args.max_degree,
            max_boxes=args.max_boxes,
            atan2_order=args.atan2_order,
            backend=args.backend,
            device=args.device,
            batch_size=args.batch_size,
        )
    except (ParseError, ValueError, OSError) as e:
        print(f"nlrefute: {e}", file=sys.stderr)
        return 2
    witness = None if r.witness is None else {str(k): str(v) for k, v in r.witness.items()}
    certificates = r.certificate if isinstance(r.certificate, list) else [r.certificate]
    if args.json:
        data = {
            "status": r.status,
            "confidence": r.confidence,
            "method": r.method,
            "witness": witness,
            "certificate": [str(c) for c in certificates if c is not None],
            "reason": r.reason,
            "stats": r.stats,
        }
        print(json.dumps(data, indent=2, default=str))
        return 0
    print(r.status)
    if r.status != "unknown":
        print(f"confidence: {r.confidence}")
        print(f"method: {r.method}")
    if r.reason:
        print(f"reason: {r.reason}")
    if r.witness:
        print("witness: " + ", ".join(f"{k} = {float(v):.10g}" for k, v in r.witness.items()))
    if args.certificate:
        for c in certificates:
            if c is not None:
                print(f"certificate: {c}")
    print(f"time: {r.stats['seconds']:.3f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
