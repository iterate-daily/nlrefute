"""Numeric refutation of nonlinear real constraints with checkable certificates."""

__version__ = "0.1.0"

from .model import Constraint, Formula, Result
from .parser import ParseError, parse, parse_infix, parse_smt2
from .solve import refute

__all__ = ["Constraint", "Formula", "ParseError", "Result", "parse", "parse_infix", "parse_smt2", "refute"]
