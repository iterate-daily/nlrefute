"""Readers for the text formats: infix (MATLAB style) and a subset of SMT-LIB 2.

No input is ever passed to ``eval`` or ``sympify``.
"""

from __future__ import annotations

import re

import sympy as sp

from .model import Formula, compare


class ParseError(ValueError):
    pass


_FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "atan": sp.atan,
    "arctan": sp.atan,
    "asin": sp.asin,
    "arcsin": sp.asin,
    "acos": sp.acos,
    "arccos": sp.acos,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
}
_ATAN2 = {"atan2", "arctan2"}
_WORDS = {"and", "or", "not"}

_TOKEN = re.compile(
    r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_]\w*)"
    r"|(?P<op>\*\*|<=|>=|==|!=|[-+*/^(),<>=]))"
)
_MARKER = re.compile(r"\[\s*[01](\s*,\s*[01])*\s*\]$")
_LETTER = re.compile(r"(?:FLOAT|DOUBLE)_([a-g])$")


def _symbol(name: str) -> sp.Symbol:
    m = _LETTER.match(name)
    if m:
        name = f"x{ord(m.group(1)) - ord('a') + 1}"
    return sp.Symbol(name, real=True)


def _atan2(a, b, order):
    y, x = (a, b) if order == "yx" else (b, a)
    return sp.atan2(y, x)


def _power(a, b):
    return sp.Pow(a, b)


def _check_order(order):
    if order not in ("yx", "xy"):
        raise ValueError("atan2_order must be 'yx' or 'xy'")


class _Infix:
    def __init__(self, text: str, atan2_order: str):
        self.order = atan2_order
        self.tokens: list[tuple[str, str]] = []
        pos, text = 0, text.rstrip()
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if not m:
                raise ParseError(f"unexpected character {text[pos:].strip()[:1]!r} in {text[:60]!r}")
            self.tokens.append((m.lastgroup, m.group(m.lastgroup)))
            pos = m.end()
        self.i = 0

    def peek(self):
        return self.tokens[self.i][1] if self.i < len(self.tokens) else None

    def take(self, value=None):
        if self.i >= len(self.tokens):
            raise ParseError("unexpected end of input")
        token = self.tokens[self.i]
        if value is not None and token[1] != value:
            raise ParseError(f"expected {value!r}, found {token[1]!r}")
        self.i += 1
        return token

    @staticmethod
    def boolean(x) -> Formula:
        return x if isinstance(x, Formula) else Formula.atom(x)

    @staticmethod
    def number(x):
        if isinstance(x, Formula):
            raise ParseError("comparison used inside an arithmetic expression")
        return x

    def disjunction(self):
        parts = [self.conjunction()]
        while self.peek() == "or":
            self.take()
            parts.append(self.conjunction())
        return parts[0] if len(parts) == 1 else Formula("or", tuple(map(self.boolean, parts)))

    def conjunction(self):
        parts = [self.negation()]
        while self.peek() == "and":
            self.take()
            parts.append(self.negation())
        return parts[0] if len(parts) == 1 else Formula("and", tuple(map(self.boolean, parts)))

    def negation(self):
        if self.peek() == "not":
            self.take()
            return self.boolean(self.negation()).negate()
        return self.comparison()

    def comparison(self):
        left = self.sum()
        parts = []
        while self.peek() in ("<=", ">=", "<", ">", "=", "==", "!="):
            op = self.take()[1]
            right = self.sum()
            parts.append(compare(op, self.number(left), self.number(right)))
            left = right
        if not parts:
            return left
        return parts[0] if len(parts) == 1 else Formula("and", tuple(parts))

    def sum(self):
        value = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()[1]
            right = self.number(self.term())
            value = self.number(value) + right if op == "+" else self.number(value) - right
        return value

    def term(self):
        value = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()[1]
            right = self.number(self.unary())
            if op == "/":
                if right == 0:
                    raise ParseError("division by zero")
                right = 1 / right
            value = self.number(value) * right
        return value

    def unary(self):
        if self.peek() in ("+", "-"):
            op = self.take()[1]
            value = self.number(self.unary())
            return -value if op == "-" else value
        return self.power()

    def power(self):
        base = self.primary()
        if self.peek() in ("^", "**"):
            self.take()
            sign = 1
            while self.peek() in ("+", "-"):
                sign = -sign if self.take()[1] == "-" else sign
            exponent = sign * self.number(self.primary())
            if self.peek() in ("^", "**"):
                raise ParseError("chained powers are ambiguous; add parentheses")
            return _power(self.number(base), exponent)
        return base

    def primary(self):
        kind, value = self.take()
        if kind == "num":
            return sp.Rational(value)
        if value == "(":
            inner = self.disjunction()
            self.take(")")
            return inner
        if kind == "name" and value not in _WORDS:
            if self.peek() != "(":
                return sp.pi if value == "pi" else _symbol(value)
            self.take("(")
            args = [self.number(self.disjunction())]
            while self.peek() == ",":
                self.take()
                args.append(self.number(self.disjunction()))
            self.take(")")
            if value in _ATAN2 and len(args) == 2:
                return _atan2(*args, self.order)
            if value in _FUNCTIONS and len(args) == 1:
                return _FUNCTIONS[value](args[0])
            raise ParseError(f"unknown function {value}/{len(args)}")
        raise ParseError(f"unexpected token {value!r}")


def _split(text: str) -> list[str]:
    """Split on newlines, ';' and ',' outside parentheses."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth <= 0 and ch in ",;\n":
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def parse_infix(text: str, atan2_order: str = "yx") -> list[Formula]:
    """Parse constraints separated by commas, semicolons or newlines.

    A bare expression ``e`` means ``e <= 0``, as in the MATLAB code.  Comparisons
    and ``and`` / ``or`` / ``not`` are accepted too.  ``FLOAT_a`` .. ``FLOAT_g``
    (and ``DOUBLE_a`` ..) are read as ``x1`` .. ``x7``.
    """
    _check_order(atan2_order)
    lines = []
    for line in text.splitlines():
        line = re.split(r"[#%]", line, maxsplit=1)[0].strip()
        if line and not _MARKER.match(line):
            lines.append(line)
    out = []
    for part in _split("\n".join(lines)):
        p = _Infix(part, atan2_order)
        value = p.disjunction()
        if p.peek() is not None:
            raise ParseError(f"unexpected {p.peek()!r} in {part[:60]!r}")
        out.append(p.boolean(value))
    return out


def _sexprs(text: str):
    text = re.sub(r";[^\n]*", "", text)
    stack: list[list] = [[]]
    for tok in re.findall(r'\(|\)|\|[^|]*\||"(?:[^"]|"")*"|[^\s()]+', text):
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) == 1:
                raise ParseError("unbalanced ')'")
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(tok)
    if len(stack) != 1:
        raise ParseError("unbalanced '('")
    return stack[0]


def parse_smt2(text: str, atan2_order: str = "yx") -> list[Formula]:
    """Parse the assertions of a quantifier-free real arithmetic SMT-LIB script.

    Supports what the 2018 query set uses (including the non-standard ``^``,
    ``arctan2`` and ``arccos``) plus ``let``, ``and``, ``or``, ``not``, ``=>``.
    """
    _check_order(atan2_order)
    symbols: dict = {}
    out = []
    for cmd in _sexprs(text):
        if not isinstance(cmd, list) or not cmd:
            raise ParseError(f"unexpected token {cmd!r}")
        head = cmd[0]
        if head in ("declare-fun", "declare-const"):
            if cmd[-1] != "Real" or (head == "declare-fun" and cmd[2] != []):
                raise ParseError(f"only real constants are supported: {cmd}")
            symbols[cmd[1]] = sp.Symbol(cmd[1].strip("|"), real=True)
        elif head == "assert":
            value = _term(cmd[1], symbols, atan2_order)
            if not isinstance(value, Formula):
                raise ParseError("asserted term is not Boolean")
            out.append(value)
        elif head not in ("set-logic", "set-info", "set-option", "check-sat", "exit", "get-model"):
            raise ParseError(f"unsupported command {head}")
    return out


def _term(t, env, order):
    if isinstance(t, str):
        if t in env:
            return env[t]
        if t == "true":
            return Formula("and", ())
        if t == "false":
            return Formula("or", ())
        if re.fullmatch(r"\d+(\.\d+)?([eE][+-]?\d+)?", t):
            return sp.Rational(t)
        raise ParseError(f"unknown symbol {t}")
    if not t:
        raise ParseError("empty term")
    if t[0] == "let":
        new = dict(env)
        new.update({name: _term(v, env, order) for name, v in t[1]})
        return _term(t[2], new, order)
    head, args = t[0], [_term(a, env, order) for a in t[1:]]
    if not isinstance(head, str) or not args:
        raise ParseError(f"unsupported term {str(t)[:60]}")
    if head in ("and", "or", "not", "=>"):
        if not all(isinstance(a, Formula) for a in args):
            raise ParseError(f"{head} expects Boolean arguments")
        if head == "not":
            return args[0].negate()
        if head == "=>":
            return Formula("or", tuple(a.negate() for a in args[:-1]) + (args[-1],))
        return Formula(head, tuple(args))
    if any(isinstance(a, Formula) for a in args):
        raise ParseError(f"{head} expects real arguments")
    if head in ("<=", "<", ">=", ">", "="):
        parts = tuple(compare(head, a, b) for a, b in zip(args, args[1:]))
        return parts[0] if len(parts) == 1 else Formula("and", parts)
    if head == "+":
        return sp.Add(*args)
    if head == "*":
        return sp.Mul(*args)
    if head == "-":
        return -args[0] if len(args) == 1 else args[0] - sp.Add(*args[1:])
    if head == "/":
        value = args[0]
        for a in args[1:]:
            if a == 0:
                raise ParseError("division by zero")
            value = value / a
        return value
    if head in ("^", "pow") and len(args) == 2:
        return _power(*args)
    if head in _ATAN2 and len(args) == 2:
        return _atan2(*args, order)
    if head in _FUNCTIONS and len(args) == 1:
        return _FUNCTIONS[head](args[0])
    raise ParseError(f"unsupported function {head}/{len(args)}")


def parse(text: str, atan2_order: str = "yx") -> list[Formula]:
    """Parse text, recognising SMT-LIB by its leading command."""
    stripped = re.sub(r"^(\s|;[^\n]*\n)*", "", text)
    if re.match(r"\((set-|declare-|assert\b)", stripped):
        return parse_smt2(text, atan2_order)
    return parse_infix(text, atan2_order)
