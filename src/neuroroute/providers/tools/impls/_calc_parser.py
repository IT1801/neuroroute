"""A small recursive-descent arithmetic parser. No eval, no exec, no ast.

Grammar (lowest to highest precedence):

    expr    := term (("+" | "-") term)*
    term    := unary (("*" | "/" | "×" | "÷") unary)*
    unary   := ("+" | "-") unary | power
    power   := postfix (("^" | "**") unary)?          right-associative; -2^2 = -4
    postfix := primary ("%" ("of" unary)?)*           15% = 0.15; 15% of 240 = 36
    primary := number | "(" expr ")" | constant | function "(" expr ("," expr)* ")"

Percent follows phone-calculator semantics (user decision, Q-A2-10):
    x + y%   = x + x*y/100        240 + 10% = 264
    x - y%   = x - x*y/100        240 - 10% = 216
    y% of x  = x*y/100            15% of 240 = 36
    y%       = y/100 anywhere else (e.g. 50% * 8 = 4)
"x + y%" applies only when the whole right-hand term is a bare percentage; "x + 10% of 50"
is x + 5.

Numbers may carry thousands separators ("1,234.5": a comma followed by exactly three
digits) and a leading currency symbol, which is ignored. `log` is base 10, `ln` natural,
trig functions take radians.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

from neuroroute.core.errors import ToolFailure

Number = int | float

_TOKEN = re.compile(
    r"""\s*(?:
      (?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)
     |(?P<op>\*\*|[-+*/^%(),×÷−])
     |(?P<ident>[A-Za-z_][A-Za-z_0-9]*)
     |(?P<cur>[$€£₹¥])
    )""",
    re.VERBOSE,
)

_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _round(x: Number, nd: Number = 0) -> Number:
    return round(x, int(nd))


_FUNCTIONS: dict[str, tuple[Callable[..., Number], int, int | None]] = {
    # name: (fn, min_args, max_args or None for any number)
    "sqrt": (math.sqrt, 1, 1),
    "abs": (abs, 1, 1),
    "round": (_round, 1, 2),
    "floor": (math.floor, 1, 1),
    "ceil": (math.ceil, 1, 1),
    "log": (math.log10, 1, 1),
    "ln": (math.log, 1, 1),
    "exp": (math.exp, 1, 1),
    "sin": (math.sin, 1, 1),
    "cos": (math.cos, 1, 1),
    "tan": (math.tan, 1, 1),
    "min": (min, 1, None),
    "max": (max, 1, None),
}


class CalcError(ToolFailure):
    """The expression is malformed or its value is out of the allowed range."""


@dataclass(frozen=True)
class Limits:
    max_abs_exponent: float
    max_abs_result: float


@dataclass(frozen=True)
class _Tok:
    kind: str  # "num" | "op" | "ident"
    text: str
    value: Number = 0


def tokenize(src: str) -> list[_Tok]:
    toks: list[_Tok] = []
    pos = 0
    src = src.rstrip()
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if m is None or m.end() == pos:
            raise CalcError(f"unexpected character {src[pos:].lstrip()[:1]!r} at {pos}")
        pos = m.end()
        if m.group("num") is not None:
            raw = m.group("num").replace(",", "")
            is_float = "." in raw or "e" in raw.lower()
            toks.append(_Tok("num", raw, float(raw) if is_float else int(raw)))
        elif m.group("op") is not None:
            op = m.group("op").replace("−", "-").replace("×", "*").replace("÷", "/")
            toks.append(_Tok("op", "^" if op == "**" else op))
        elif m.group("ident") is not None:
            toks.append(_Tok("ident", m.group("ident").lower()))
        # currency symbols are skipped
    return toks


class Parser:
    def __init__(self, tokens: list[_Tok], limits: Limits) -> None:
        self._t = tokens
        self._i = 0
        self._lim = limits
        # True when the term just parsed is a bare percentage ("10%", not "10% of x",
        # "10% * 2" or "10%^2"); _expr then applies x ± x*y/100.
        self._bare_pct = False

    def parse(self) -> Number:
        if not self._t:
            raise CalcError("empty expression")
        value = self._expr()
        if self._i != len(self._t):
            raise CalcError(f"unexpected {self._t[self._i].text!r}")
        return self._check(value)

    # -- helpers ---------------------------------------------------------------
    def _peek(self) -> _Tok | None:
        return self._t[self._i] if self._i < len(self._t) else None

    def _accept(self, kind: str, *texts: str) -> _Tok | None:
        tok = self._peek()
        if tok is not None and tok.kind == kind and (not texts or tok.text in texts):
            self._i += 1
            return tok
        return None

    def _expect(self, kind: str, text: str) -> None:
        if self._accept(kind, text) is None:
            tok = self._peek()
            got = "end of input" if tok is None else repr(tok.text)
            raise CalcError(f"expected {text!r}, got {got}")

    def _check(self, v: Number) -> Number:
        if isinstance(v, complex):
            raise CalcError("result is not a real number")
        if isinstance(v, float) and not math.isfinite(v):
            raise CalcError("result is not finite")
        if abs(v) > self._lim.max_abs_result:
            raise CalcError("result exceeds the allowed magnitude")
        return v

    # -- grammar ---------------------------------------------------------------
    def _expr(self) -> Number:
        v = self._term()
        while (tok := self._accept("op", "+", "-")) is not None:
            rhs = self._term()
            if self._bare_pct:
                rhs = v * rhs  # x ± y%  ->  x ± x*y/100
            v = self._check(v + rhs if tok.text == "+" else v - rhs)
        return v

    def _term(self) -> Number:
        v = self._unary()
        while (tok := self._accept("op", "*", "/")) is not None:
            rhs = self._unary()
            self._bare_pct = False
            if tok.text == "*":
                v = self._check(v * rhs)
            elif rhs == 0:
                raise CalcError("division by zero")
            else:
                v = self._check(v / rhs)
        return v

    def _unary(self) -> Number:
        if (tok := self._accept("op", "+", "-")) is not None:
            v = self._unary()
            return -v if tok.text == "-" else v
        return self._power()

    def _power(self) -> Number:
        base = self._postfix()
        if self._accept("op", "^") is None:
            return base
        exp = self._unary()
        self._bare_pct = False
        if abs(exp) > self._lim.max_abs_exponent:
            raise CalcError("exponent exceeds the allowed magnitude")
        if base == 0 and exp < 0:
            raise CalcError("division by zero")
        try:
            return self._check(base**exp)
        except OverflowError as exc:
            raise CalcError("result exceeds the allowed magnitude") from exc

    def _postfix(self) -> Number:
        v = self._primary()
        bare = False
        while self._accept("op", "%") is not None:
            v = v / 100
            bare = True
            if self._accept("ident", "of") is not None:
                v = self._check(v * self._unary())
                bare = False
        self._bare_pct = bare
        return v

    def _primary(self) -> Number:
        tok = self._peek()
        if tok is None:
            raise CalcError("unexpected end of expression")
        if tok.kind == "num":
            self._i += 1
            return tok.value
        if self._accept("op", "(") is not None:
            v = self._expr()
            self._expect("op", ")")
            return v
        if tok.kind == "ident":
            self._i += 1
            if tok.text in _CONSTANTS:
                return _CONSTANTS[tok.text]
            if tok.text in _FUNCTIONS:
                return self._call(tok.text)
            raise CalcError(f"unknown name {tok.text!r}")
        raise CalcError(f"unexpected {tok.text!r}")

    def _call(self, name: str) -> Number:
        fn, lo, hi = _FUNCTIONS[name]
        self._expect("op", "(")
        args = [self._expr()]
        while self._accept("op", ",") is not None:
            args.append(self._expr())
        self._expect("op", ")")
        if len(args) < lo or (hi is not None and len(args) > hi):
            raise CalcError(f"{name}() got {len(args)} arguments")
        try:
            return self._check(fn(*args))
        except (ValueError, OverflowError) as exc:
            raise CalcError(f"{name}(): {exc}") from exc


def evaluate(expression: str, limits: Limits) -> Number:
    """Evaluate `expression`; raises CalcError (a ToolFailure) on any problem."""
    return Parser(tokenize(expression), limits).parse()
