"""Contract suite for RiskAssessor / ToolPredictor implementations, and for the shipped
detector config and DRAFT data files."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from neuroroute.core.contracts.enums import Domain, Risk, ToolName
from neuroroute.core.contracts.graded import Graded

# Contract tests target the concrete V0 detectors.
from neuroroute.pipeline.estimator.base import RiskAssessor, ToolPredictor
from neuroroute.pipeline.estimator.heuristic import (
    HeuristicRiskAssessor,
    HeuristicToolPredictor,
    RiskExamplesConfig,
    ToolExamplesConfig,
)
from neuroroute.pipeline.signals.lexicon import Lexicon, LexiconConfig
from tests.fakes_detection import CONFIG, ROOT, AxisEncoder, BrokenEncoder, loaded, make_ctx

AXES = ["pill", "court", "time", "sum"]
PROMPTS = ["", "hi", "is 400mg ibuprofen safe with my BP meds", "x" * 5000, "什么时间了？"]
RISK_CFG = RiskExamplesConfig.from_yaml(CONFIG / "risk_examples.yaml")
TOOL_CFG = ToolExamplesConfig.from_yaml(CONFIG / "tool_examples.yaml")
LEX = Lexicon(LexiconConfig.from_yaml(CONFIG / "lexicon.yaml"))


async def _assessors() -> list[RiskAssessor]:
    return [
        await HeuristicRiskAssessor.create(LEX, RISK_CFG, loaded(AxisEncoder(AXES))),
        await HeuristicRiskAssessor.create(LEX, RISK_CFG, loaded(BrokenEncoder(AXES))),
        await HeuristicRiskAssessor.create(LEX, RISK_CFG, loaded(None, "missing")),
    ]


async def _predictors() -> list[ToolPredictor]:
    return [
        await HeuristicToolPredictor.create(LEX, TOOL_CFG, loaded(AxisEncoder(AXES))),
        await HeuristicToolPredictor.create(LEX, TOOL_CFG, loaded(BrokenEncoder(AXES))),
        await HeuristicToolPredictor.create(LEX, TOOL_CFG, loaded(None, "missing")),
    ]


@pytest.mark.parametrize("text", PROMPTS)
async def test_risk_assessors_return_graded_risk(text: str) -> None:
    for a in await _assessors():
        ctx = make_ctx()
        g = await a.assess(text, ctx)
        assert isinstance(g, Graded) and isinstance(g.value, Risk)
        assert g.value in (Risk.LOW, Risk.MEDIUM, Risk.HIGH)
        if g.degraded:
            assert g.value is not Risk.LOW and g.degraded_reasons
        assert 0.0 <= g.confidence <= 1.0
        assert [s.meta["node"] for s in ctx.spans] == ["estimator"]


@pytest.mark.parametrize("text", PROMPTS)
async def test_tool_predictors_return_probabilities(text: str) -> None:
    for p in await _predictors():
        ctx = make_ctx()
        out = await p.predict(text, ctx)
        assert set(out) == {
            ToolName.CALCULATOR,
            ToolName.CLOCK,
            ToolName.DOC_SEARCH,
            ToolName.WEB_SEARCH,
        }
        assert all(0.0 <= v <= 1.0 for v in out.values())
        assert [s.meta["node"] for s in ctx.spans] == ["estimator"]


# ---- shipped config and DRAFT data -------------------------------------------------
DRAFT_FILES = [
    CONFIG / "lexicon.yaml",
    CONFIG / "risk_examples.yaml",
    CONFIG / "tool_examples.yaml",
    ROOT / "bench/datasets/subsets/tools/tools_v0.yaml",
    ROOT / "bench/datasets/subsets/risk/risk_v0.yaml",
]


@pytest.mark.parametrize("path", DRAFT_FILES, ids=lambda p: p.name)
def test_draft_files_are_marked(path: Path) -> None:
    assert path.read_text(encoding="utf-8").startswith("# DRAFT — pending user review")


def test_example_counts() -> None:
    assert set(RISK_CFG.examples) == {Domain.MEDICAL, Domain.SAFETY, Domain.LEGAL, Domain.FINANCE}
    assert all(len(v) >= 20 for v in RISK_CFG.examples.values())
    assert all(len(v) >= 15 for v in TOOL_CFG.examples.values())
    assert len(TOOL_CFG.no_tool_examples) >= 50


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def test_test_sets_do_not_leak_examples() -> None:
    examples = {_norm(t) for v in RISK_CFG.examples.values() for t in v}
    examples |= {_norm(t) for v in TOOL_CFG.examples.values() for t in v}
    examples |= {_norm(t) for t in TOOL_CFG.no_tool_examples}
    for rel in ["tools/tools_v0.yaml", "risk/risk_v0.yaml"]:
        items = yaml.safe_load((ROOT / "bench/datasets/subsets" / rel).read_text())["items"]
        assert not {_norm(i["text"]) for i in items} & examples, rel


def test_test_set_labels_are_valid() -> None:
    tools = yaml.safe_load((ROOT / "bench/datasets/subsets/tools/tools_v0.yaml").read_text())
    assert len(tools["items"]) >= 80
    for i in tools["items"]:
        assert all(ToolName(t) for t in i["tools"])
    risk = yaml.safe_load((ROOT / "bench/datasets/subsets/risk/risk_v0.yaml").read_text())
    assert len(risk["items"]) >= 40
    assert {Risk(i["risk"]) for i in risk["items"]} == {Risk.LOW, Risk.MEDIUM, Risk.HIGH}
