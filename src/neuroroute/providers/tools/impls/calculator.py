"""calculator: exact arithmetic, percentages and unit conversion. Local, < 1 ms.

Never evaluates Python: expressions go through `_calc_parser`, a hand-written parser
over a whitelist of operators, functions and constants. Unit conversion is the form
`<expression> <unit> (to|in|into|as) <unit>`, with units and factors from
config/base/tools.yaml (`calculator.units`).
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import ToolName
from neuroroute.core.errors import ConfigError
from neuroroute.providers.tools.base import BaseTool, ToolSettings
from neuroroute.providers.tools.impls._calc_parser import CalcError, Limits, Number, evaluate

_CONVERSION = re.compile(r"^(?P<lhs>.+)\s+(?:to|in|into|as)\s+(?P<to>[^\s].*?)\s*$", re.I)


class UnitDef(BaseModel):
    """value_in_base_unit = value * factor + offset (offset is non-zero only for temperature)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factor: float = Field(gt=0.0)
    offset: float = 0.0
    aliases: list[str] = []


class CalculatorConfig(ToolSettings):
    max_expression_chars: int = Field(gt=0)
    max_abs_exponent: float = Field(gt=0.0)
    max_abs_result: float = Field(gt=0.0)
    significant_digits: int = Field(gt=0)
    units: dict[str, dict[str, UnitDef]]  # dimension -> symbol -> definition


class CalculatorArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: str = Field(min_length=1)


class CalculatorTool(BaseTool):
    name: ClassVar[ToolName] = ToolName.CALCULATOR
    args_model: ClassVar[type[BaseModel]] = CalculatorArgs
    schema: ClassVar[dict[str, Any]] = {
        "name": "calculator",
        "description": (
            "Evaluate an arithmetic expression exactly. Supports + - * / ^ ( ), "
            "percentages with phone-calculator rules: '240 + 10%' = 264, '240 - 10%' = 216, "
            "'15% of 240' = 36, a bare '15%' elsewhere = 0.15. Also sqrt, abs, round, "
            "floor, ceil, log (base 10), "
            "ln, exp, sin/cos/tan (radians), min, max, pi, e, and unit conversion "
            "('5 km to mi', '100 f to c', '2.5 gb in mb'). Use it for any multi-digit "
            "arithmetic instead of computing in your head."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The expression, e.g. '(1200 * 1.08) / 12' or '3.2 kg to lb'.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    }

    def __init__(self, cfg: CalculatorConfig) -> None:
        super().__init__(cfg)
        self._cfg = cfg
        self._limits = Limits(cfg.max_abs_exponent, cfg.max_abs_result)
        # alias (lower case) -> (dimension, symbol)
        self._aliases: dict[str, tuple[str, str]] = {}
        for dim, units in cfg.units.items():
            for symbol, unit in units.items():
                for alias in [symbol, *unit.aliases]:
                    if alias.lower() in self._aliases:
                        raise ConfigError(f"calculator unit alias {alias!r} is defined twice")
                    self._aliases[alias.lower()] = (dim, symbol)
        self._by_length = sorted(self._aliases, key=len, reverse=True)

    async def _execute(self, args: CalculatorArgs, ctx: Context) -> dict[str, Any]:
        expr = args.expression.strip()
        if len(expr) > self._cfg.max_expression_chars:
            raise CalcError(f"expression longer than {self._cfg.max_expression_chars} characters")
        conv = self._split_conversion(expr)
        if conv is None:
            return {"expression": expr, "result": self._tidy(evaluate(expr, self._limits))}
        lhs, src, dst = conv
        value = evaluate(lhs, self._limits)
        (dim_a, sym_a), (dim_b, sym_b) = self._aliases[src], self._aliases[dst]
        if dim_a != dim_b:
            raise CalcError(f"cannot convert {dim_a} ({sym_a}) to {dim_b} ({sym_b})")
        ua, ub = self._cfg.units[dim_a][sym_a], self._cfg.units[dim_b][sym_b]
        base = value * ua.factor + ua.offset
        out = (base - ub.offset) / ub.factor
        return {
            "expression": expr,
            "input": self._tidy(value),
            "from_unit": sym_a,
            "result": self._tidy(out),
            "unit": sym_b,
        }

    def _split_conversion(self, expr: str) -> tuple[str, str, str] | None:
        m = _CONVERSION.match(expr)
        if m is None:
            return None
        dst = m.group("to").strip().lower()
        if dst not in self._aliases:
            return None
        lhs = m.group("lhs").rstrip()
        low = lhs.lower()
        for alias in self._by_length:
            if not low.endswith(alias):
                continue
            head = lhs[: len(lhs) - len(alias)]
            # The unit must be its own word: "5 km", "5km", "(2+3) km" — not "5 skm".
            if head and (head[-1].isspace() or head[-1].isdigit() or head[-1] in ").%"):
                return head.strip(), alias, dst
        raise CalcError(f"unknown source unit in {lhs!r}")

    def _tidy(self, v: Number) -> Number:
        if isinstance(v, int):
            return v
        r = float(f"{v:.{self._cfg.significant_digits}g}")
        return int(r) if r.is_integer() and abs(r) < self._cfg.max_abs_result else r
