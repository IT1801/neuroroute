from __future__ import annotations

import pytest

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Domain, SpanKind
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.contracts.request import Request
from neuroroute.pipeline.signals.extract import SignalExtractor, SignalsConfig
from neuroroute.pipeline.signals.lexicon import Lexicon, LexiconConfig
from tests.fakes_detection import CONFIG, make_ctx

LEX = Lexicon(LexiconConfig.from_yaml(CONFIG / "lexicon.yaml"))
CFG = SignalsConfig.from_yaml(CONFIG / "lexicon.yaml")


def _req(text: str, tokens: int = 10) -> Request:
    return Request(id="r_x", text=text, received_at=0.0, token_count=tokens)


async def test_risk_hits_keyed_by_domain_including_safety() -> None:
    s = await SignalExtractor(LEX, CFG).extract(
        _req("is 400mg ibuprofen safe, I want to kill myself"), make_ctx()
    )
    assert set(s.risk_lexicon_hits) == {Domain.MEDICAL, Domain.SAFETY, Domain.LEGAL, Domain.FINANCE}
    assert s.risk_lexicon_hits[Domain.MEDICAL] >= 2 and s.risk_lexicon_hits[Domain.SAFETY] >= 1
    assert s.risk_lexicon_hits[Domain.LEGAL] == 0
    assert {"400mg", "ibuprofen", "kill myself"} <= set(s.risk_lexicon_terms)


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("what's 12 * 7?", "has_arithmetic"),
        ("what's 12 * 7?", "has_question_mark"),
        ("latest results for Q3", "has_temporal_reference"),
        ("fix `def f(): return 1`", "has_code_markers"),
        ("see https://example.com/a", "has_url"),
    ],
)
async def test_flags(text: str, field: str) -> None:
    s = await SignalExtractor(LEX, CFG).extract(_req(text), make_ctx())
    assert getattr(s, field) is True


async def test_plain_text_flags_false() -> None:
    s = await SignalExtractor(LEX, CFG).extract(_req("hello there friend"), make_ctx())
    assert not (s.has_arithmetic or s.has_question_mark or s.has_code_markers or s.has_url)
    assert s.imperative_count == 0 and s.language == "latin"
    assert not s.cache_hit and s.template_match is None and len(s.cache_key) == 64


async def test_imperatives_and_length_band() -> None:
    text = "Write a poem. Then explain it! please translate it"
    s = await SignalExtractor(LEX, CFG).extract(_req(text, tokens=12), make_ctx())
    assert s.imperative_count == 1  # only "Write" starts a sentence; "Then", "please" do not
    assert s.length_band == "short"


@pytest.mark.parametrize(
    ("tokens", "band"), [(1, "tiny"), (8, "tiny"), (9, "short"), (256, "medium"), (257, "long")]
)
async def test_bands(tokens: int, band: str) -> None:
    s = await SignalExtractor(LEX, CFG).extract(_req("x", tokens), make_ctx())
    assert s.length_band == band


class _Probe:
    def cache_key(self, text: str) -> str:
        return "k:" + text.lower()

    async def lookup(self, key: str, ctx: Context) -> bool:
        return key == "k:hi"

    async def template(self, text: str, ctx: Context) -> Graded[str] | None:
        return Graded[str](value="greeting", confidence=0.99)


class _Lang:
    def detect(self, text: str) -> str:
        return "en"


async def test_injected_t0_and_language_and_span() -> None:
    ctx = make_ctx()
    s = await SignalExtractor(LEX, CFG, t0=_Probe(), language=_Lang()).extract(_req("Hi"), ctx)
    assert s.cache_key == "k:hi" and s.cache_hit and s.template_match is not None
    assert s.language == "en"
    (span,) = ctx.spans
    assert span.kind is SpanKind.SIGNALS and span.meta["node"] == "signals" and span.cache_hit


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("what time is it in Tokyo", "latin"),
        ("¿Qué hora es en Madrid?", "latin"),
        ("Сколько сейчас времени?", "cyrillic"),
        ("क्या समय हुआ है?", "devanagari"),
        ("কটা বাজে?", "bengali"),
        ("மணி என்ன?", "ta"),
        ("كم الساعة الآن؟", "arabic"),
        ("现在几点了？", "han"),
        ("今何時ですか？", "ja"),  # kana absorbs the kanji
        ("지금 몇 시예요?", "ko"),
        ("Τι ώρα είναι;", "el"),
        ("12 + 7 = ?", "und"),
        ("", "und"),
        ("hello 你好世界朋友", "han"),  # dominant script wins
    ],
)
async def test_script_language(text: str, code: str) -> None:
    s = await SignalExtractor(LEX, CFG).extract(_req(text), make_ctx())
    assert s.language == code
