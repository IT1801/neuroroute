"""T0 probe (templates + JSONL answer cache) and config loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from neuroroute.core.config import Config
from neuroroute.core.errors import ConfigError
from neuroroute.pipeline.signals.cache import AnswerCache, CacheEntry, ReflexProbe, normalise
from neuroroute.settings import REPO_ROOT, resolve_knob
from tests.pipeline_fakes import cfg
from tests.router_fixture import RUN_ID, write_tiny_router

C = cfg()
BLOCKED = C.thresholds.planner.risk_to_t3


def test_normalise() -> None:
    n = C.tiers.t0.normalise
    assert normalise("  Hello,   WORLD!! \n", n) == "hello, world"
    assert normalise("ｈｉ", n) == "hi"  # NFKC folds full-width letters


async def test_template_hit_and_attachment_skip(tmp_path: Path) -> None:
    probe = ReflexProbe(C.tiers.t0, AnswerCache(tmp_path / "c.jsonl"), BLOCKED)
    g = await probe.probe("Hello!", has_attachments=False)
    assert g.hit == "template" and g.intent == "greeting" and g.text
    assert (await probe.probe("Hello!", has_attachments=True)).hit is None
    assert (await probe.probe("hello, how do lysosomes work?", False)).hit is None


async def test_answer_cache_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    probe = ReflexProbe(C.tiers.t0, AnswerCache(path), BLOCKED)
    key = probe.key("What is 2+2?")
    entry = CacheEntry(
        key=key,
        query="What is 2+2?",
        answer="4",
        tier_path=["T1"],
        verifier_model="v",
        verifier_reason="ok",
        mode="replay",
        risk="none",
        request_id="r",
        created_at=0,
    )
    assert probe.cache is not None
    await probe.cache.store(entry)
    fresh = ReflexProbe(C.tiers.t0, AnswerCache(path), BLOCKED)  # reload from disk
    g = await fresh.probe("  what is 2+2 ", False)
    assert g.hit == "cache" and g.text == "4" and g.source_tier_path == ["T1"]
    assert json.loads(path.read_text().splitlines()[0])["answer"] == "4"


def test_config_loads_and_families_differ() -> None:
    v = C.models.verification
    for gen, ver in v.by_generator_role.items():
        assert C.models.role(gen).family != C.models.role(ver).family
    assert C.models.role(v.vision_role).model == "meta-llama/llama-4-maverick"


def test_same_family_verifier_rejected() -> None:
    raw = yaml.safe_load((REPO_ROOT / "config/base/models.yaml").read_text())
    raw["verification"]["by_generator_role"]["small"] = "verifier"  # llama checks llama
    data = {
        "models": raw,
        **{
            n: yaml.safe_load((REPO_ROOT / f"config/base/{n}.yaml").read_text())
            for n in ("tiers", "thresholds", "runtime")
        },
    }
    with pytest.raises(ValueError, match="same family"):
        Config.model_validate(data)


def test_replay_threshold_matches_training_labels() -> None:
    train = yaml.safe_load((REPO_ROOT / "training/configs/sprout_tier.yaml").read_text())
    assert C.thresholds.replay_verifier.sufficient_score == train["labels"]["sufficient_score"]


def test_tier_models_unchanged() -> None:
    assert C.models.role(C.models.tiers["T1"]).model == "meta-llama/llama-3.1-8b-instruct"
    assert C.models.role(C.models.tiers["T2"]).model == "openai/gpt-4o-mini"
    assert C.models.role(C.models.tiers["T3"]).model == "openai/gpt-4o"


def test_resolve_knob_from_router_json(tmp_path: Path) -> None:
    d = write_tiny_router(tmp_path / "router")
    k = resolve_knob(d, RUN_ID, "98%")
    assert (k.a, k.b) == (0.99, 0.85)
    with pytest.raises(ConfigError, match="not reachable"):
        resolve_knob(d, RUN_ID, "100%")
    with pytest.raises(ConfigError, match="no two-step target"):
        resolve_knob(d, RUN_ID, "97%")
    with pytest.raises(ConfigError, match="from run"):
        resolve_knob(d, "another-run", "98%")
    with pytest.raises(ConfigError, match="not found"):
        resolve_knob(tmp_path / "missing", RUN_ID, "98%")


@pytest.mark.parametrize("risk", ["high", "critical", None])
async def test_high_or_unknown_risk_entries_are_never_served(
    tmp_path: Path, risk: str | None
) -> None:
    probe = ReflexProbe(C.tiers.t0, AnswerCache(tmp_path / "c.jsonl"), BLOCKED)
    assert probe.cache is not None
    await probe.cache.store(
        CacheEntry(
            key=probe.key("dose?"),
            query="dose?",
            answer="x",
            tier_path=["T3"],
            verifier_model="v",
            verifier_reason="ok",
            mode="live",
            risk=risk,
            request_id="r",
            created_at=0,
        )
    )
    assert (await probe.probe("dose?", False)).hit is None


def test_safety_domain_exists() -> None:
    from neuroroute.core.contracts import Domain

    assert Domain.SAFETY.value == "safety"
