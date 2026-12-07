"""Exact-match grading of the public eval set (D-037): GSM8K numbers, ARC letters."""

from __future__ import annotations

import pytest
from bench.scoring.exact import NO_ANSWER, grade_exact


@pytest.mark.parametrize(
    ("text", "gold", "score"),
    [
        ("6 + 1 = 7, so 7 - 6 = 1.\nThe answer is 1.", "1", 1.0),
        ("The answer is $1,250.", "1250", 1.0),
        ("First 3 x 2 = 6 ... The answer is: **18**", "18", 1.0),
        ("We get \\boxed{42}", "42", 1.0),
        ("So she has 12 left over.", "12", 1.0),  # fallback: last number
        ("The answer is 3. Wait, recheck: 4 total, so the answer is 4.", "4", 1.0),
        ("The answer is 5.", "6", 0.0),
    ],
)
def test_numbers(text: str, gold: str, score: float) -> None:
    assert grade_exact("number", gold, text)[0] == score


@pytest.mark.parametrize(
    ("text", "gold", "score"),
    [
        ("C", "C", 1.0),
        ("C. 3000 N", "C", 1.0),
        ("F = ma = 3000 N. The answer is (C).", "C", 1.0),
        ("**B**", "B", 1.0),
        ("F = 3000 N.\n\nThe correct option is:\n\nC. 3000 N", "C", 1.0),  # pilot miss
        ("The correct procedure is:\n\nB. neutralize the solution", "B", 1.0),  # pilot miss
        ("Steps:\n\nB. neutralize the solution", "B", 0.0),  # no "is:" -> not an answer
        ("The correct answer is D.", "C", 0.0),
        ("3", "3", 1.0),  # ARC items labelled 1-4
        ("A car's net force is ma = 3000 N.", "A", 0.0),  # "A" the article, not option A
    ],
)
def test_letters(text: str, gold: str, score: float) -> None:
    assert grade_exact("letter", gold, text)[0] == score


def test_nothing_found_is_zero_and_flagged() -> None:
    assert grade_exact("number", "5", "I cannot tell.") == (0.0, NO_ANSWER)
    assert grade_exact("letter", "A", "It depends on friction.") == (0.0, NO_ANSWER)
