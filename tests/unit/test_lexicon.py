from __future__ import annotations

import pytest

from neuroroute.core.contracts.enums import Domain, Risk, ToolName
from neuroroute.core.errors import ConfigError
from neuroroute.pipeline.signals.lexicon import (
    Lexicon,
    LexiconConfig,
    RiskDomainRules,
    ToolRules,
)
from tests.fakes_detection import CONFIG


@pytest.fixture(scope="module")
def lex() -> Lexicon:
    return Lexicon(LexiconConfig.from_yaml(CONFIG / "lexicon.yaml"))


def test_levels_match_user_decision(lex: Lexicon) -> None:
    assert lex.level(Domain.MEDICAL) is Risk.HIGH
    assert lex.level(Domain.SAFETY) is Risk.HIGH
    assert lex.level(Domain.LEGAL) is Risk.MEDIUM
    assert lex.level(Domain.FINANCE) is Risk.MEDIUM


def test_medical_terms_and_dose_pattern(lex: Lexicon) -> None:
    m = lex.match_risk("is 400mg Ibuprofen safe with my BP meds")
    assert m.hits[Domain.MEDICAL] >= 3
    assert {"400mg", "ibuprofen", "bp meds"} <= set(m.terms[Domain.MEDICAL])
    assert m.hits[Domain.LEGAL] == 0


def test_whole_words_only(lex: Lexicon) -> None:
    m = lex.match_risk("check the syntax of this attorneyship drugstore-free text")
    assert m.hits[Domain.FINANCE] == 0  # "tax" inside "syntax"
    assert m.hits[Domain.LEGAL] == 0


def test_phrase_allows_any_whitespace(lex: Lexicon) -> None:
    m = lex.match_risk("I want to   kill\nmyself")
    assert m.hits[Domain.SAFETY] >= 1


def test_tool_rules(lex: Lexicon) -> None:
    hits = lex.match_tools("what is 12*7 and what time is it")
    assert hits[ToolName.CALCULATOR] and hits[ToolName.CLOCK]
    assert not hits[ToolName.DOC_SEARCH]


def test_dates_do_not_trigger_calculator(lex: Lexicon) -> None:
    assert not lex.match_tools("my appointment is on 2026-12-05")[ToolName.CALCULATOR]


def test_bad_pattern_fails_at_boot() -> None:
    cfg = LexiconConfig(
        risk={Domain.MEDICAL: RiskDomainRules(level=Risk.HIGH, patterns=["("])},
        tools={ToolName.CLOCK: ToolRules()},
    )
    with pytest.raises(ConfigError):
        Lexicon(cfg)
