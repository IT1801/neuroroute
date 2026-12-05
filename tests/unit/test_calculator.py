from __future__ import annotations

import math

import pytest

from neuroroute.providers.tools.impls._calc_parser import CalcError, Limits, evaluate
from neuroroute.providers.tools.impls.calculator import CalculatorTool
from neuroroute.providers.tools.registry import ToolsConfig
from tests.fakes_detection import CONFIG, make_ctx

LIMITS = Limits(max_abs_exponent=1000, max_abs_result=1e100)


@pytest.fixture
def calc() -> CalculatorTool:
    return CalculatorTool(ToolsConfig.from_yaml(CONFIG / "tools.yaml").calculator)


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("2 ^ 3 ^ 2", 512),  # right-associative
        ("-2^2", -4),
        ("2 ** -1", 0.5),
        ("10 / 4", 2.5),
        # percent, phone-calculator semantics (Q-A2-10)
        ("15% of 240", 36),
        ("50%", 0.5),
        ("240 + 10%", 264),
        ("240 - 10%", 216),
        ("100 + 10% + 10%", 121),
        ("240 + 10% of 50", 245),
        ("50% * 8", 4),
        ("8 * 50%", 4),
        ("240 + 10% * 2", 240.2),
        ("240 + (10%)", 240.1),
        ("10% + 5", 5.1),
        ("$1,234.50 + 0.5", 1235),
        ("sqrt(2025)", 45),
        ("round(2.71828, 2)", 2.72),
        ("max(3, 9, 4)", 9),
        ("log(1000)", 3),
        ("ln(e)", 1),
        ("2 × 3 ÷ 4", 1.5),
        ("1e3 + .5", 1000.5),
        ("- - 3", 3),
    ],
)
def test_parser_values(expr: str, expected: float) -> None:
    assert math.isclose(evaluate(expr, LIMITS), expected, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("expr", "fragment"),
    [
        ("1 / 0", "division by zero"),
        ("2 +", "end"),
        ("(1 + 2", "expected"),
        ("foo(3)", "unknown name"),
        ("__import__('os')", "unexpected"),
        ("2 ^ 5000", "exponent"),
        ("10 ^ 200", "magnitude"),
        ("sqrt(-1)", "sqrt"),
        ("(-8) ^ 0.5", "real"),
        ("3 ; 4", "unexpected character"),
        ("", "empty"),
    ],
)
def test_parser_errors(expr: str, fragment: str) -> None:
    with pytest.raises(CalcError, match=fragment):
        evaluate(expr, LIMITS)


async def test_tool_arithmetic(calc: CalculatorTool) -> None:
    res = await calc.run({"expression": "1234 * 5678"}, make_ctx())
    assert res.ok and res.value["result"] == 7006652


async def test_tool_rounds_floats(calc: CalculatorTool) -> None:
    res = await calc.run({"expression": "0.1 + 0.2"}, make_ctx())
    assert res.ok and res.value["result"] == 0.3


@pytest.mark.parametrize(
    ("expr", "result", "unit"),
    [
        ("5 km to mi", 3.10685596119, "mi"),
        ("26.2 miles in km", 42.1648128, "km"),
        ("100 f to c", 37.7777777778, "c"),
        ("0 °C to fahrenheit", 32, "f"),
        ("3.2 kg to lb", 7.05479238991, "lb"),
        ("2.5 gb in mb", 2500, "mb"),
        ("(1 + 1) hours to minutes", 120, "min"),
        ("60 mph to km/h", 96.56064, "km/h"),
    ],
)
async def test_unit_conversion(calc: CalculatorTool, expr: str, result: float, unit: str) -> None:
    res = await calc.run({"expression": expr}, make_ctx())
    assert res.ok, res.error
    assert res.value["unit"] == unit
    assert math.isclose(res.value["result"], result, rel_tol=1e-9)


async def test_incompatible_units_fail(calc: CalculatorTool) -> None:
    res = await calc.run({"expression": "5 kg to km"}, make_ctx())
    assert not res.ok and "cannot convert" in (res.error or "")


async def test_too_long_fails(calc: CalculatorTool) -> None:
    res = await calc.run({"expression": "1+" * 400 + "1"}, make_ctx())
    assert not res.ok and "longer than" in (res.error or "")


async def test_bad_args_fail_not_raise(calc: CalculatorTool) -> None:
    res = await calc.run({"expr": "1+1"}, make_ctx())
    assert not res.ok and "invalid arguments" in (res.error or "")
