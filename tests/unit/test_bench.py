"""Benchmark harness: sampling, stats, baselines, the pipeline seam (fake), report, live guard.

No SPROUT data and no network: items are synthetic, the pipeline is a fake that follows
the docs/09 Response contract, and HTTP goes through httpx.MockTransport.
"""

from __future__ import annotations

import asyncio
import json
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from bench.baselines.always import run_always
from bench.baselines.random_router import assign, tier_counts
from bench.core.contracts import BenchItem, ItemOutcome, ResponseView, StoredAnswer
from bench.core.dataset import allocate
from bench.core.env import RunEnv
from bench.core.settings import BenchConfig, Mode, ModelsConfig, load_config, load_models
from bench.core.stats import bootstrap, mean_stat
from bench.reporting.metrics import summarize
from bench.reporting.report import BenchReport, render
from bench.runners.judge import Judge, parse_score
from bench.runners.live import LiveClient
from bench.runners.run import estimate_live_usd, run_policies, write_run
from pydantic import BaseModel

# ---------------------------------------------------------------- fixtures


class Tier(IntEnum):  # docs/09 shape: an IntEnum
    T0 = 0
    T1 = 1
    T2 = 2
    T3 = 3


class Status(StrEnum):
    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"


class FakeResponse(BaseModel):  # docs/09 Response fields
    request_id: str
    text: str
    status: Status
    confidence: float
    tier_path: list[Tier]
    total_ms: float
    total_usd: float
    total_tokens: int
    escalations: int
    degraded: bool
    trace_id: str
    final_model: str | None = None
    final_tier: Tier | None = None


@pytest.fixture
def cfg(tmp_path: Path) -> BenchConfig:
    c = load_config()
    return c.model_copy(
        update={
            "stats": c.stats.model_copy(update={"bootstrap_resamples": 200}),
            "output": c.output.model_copy(update={"runs_dir": tmp_path / "runs"}),
            "live": c.live.model_copy(update={"cache_dir": tmp_path / "cache", "max_usd": 1.0}),
        }
    )


@pytest.fixture
def models(cfg: BenchConfig) -> ModelsConfig:
    return load_models(cfg)


def make_items(n: int = 12) -> list[BenchItem]:
    items = []
    for i in range(n):
        stored = {
            t: StoredAnswer(
                score=s, tokens_in=100, tokens_out=200 * (k + 1), text=f"answer {t} to q{i}"
            )
            for k, (t, s) in enumerate(
                [("T1", float(i % 2)), ("T2", 1.0 if i % 3 else 0.5), ("T3", 1.0)]
            )
        }
        items.append(
            BenchItem(
                id=f"q{i:02d}",
                source="a" if i < n // 2 else "b",
                prompt=f"question {i}",
                golden_answer=f"gold {i}",
                stored=stored,
            )
        )
    return items


class FakeBinding:
    """Routes q00..q03 to T1, q04..q07 to T2, the rest to T3; escalates T1 fails once.

    q11 abstains but still returns its T3 draft. Returns SPROUT's stored text verbatim,
    and names the answering model in final_model / final_tier (Q-A4-2).
    """

    def __init__(
        self, escalation: bool, items: list[BenchItem], tier_model: dict[str, str] | None = None
    ) -> None:
        self.escalation = escalation
        self.by_id = {it.id: it for it in items}
        self.tier_model = tier_model or {}

    def make_request(self, item: BenchItem) -> dict[str, str]:
        return {"id": item.id}

    def make_context(self, request: dict[str, str]) -> object:
        return object()

    async def run(self, request: dict[str, str], ctx: object) -> FakeResponse:
        it = self.by_id[request["id"]]
        i = int(it.id[1:])
        path = [Tier.T1] if i < 4 else [Tier.T2] if i < 8 else [Tier.T3]
        if self.escalation and i < 4 and it.stored["T1"].score == 0.0:
            path.append(Tier.T2)
        abstain = i == 11
        final = f"T{int(path[-1])}"
        return FakeResponse(
            request_id=it.id,
            text=it.stored[final].text or "",
            status=Status.LOW_CONFIDENCE if abstain else Status.OK,
            confidence=0.3 if abstain else 0.9,
            tier_path=path,
            total_ms=100.0 * len(path),
            total_usd=0.001 * len(path),
            total_tokens=0,
            escalations=len(path) - 1,
            degraded=False,
            trace_id="t",
            final_model=self.tier_model.get(final),
            final_tier=path[-1],
        )


def fake_factory(items: list[BenchItem], models: ModelsConfig) -> Any:
    tm = {t: models.tier_role(t).model for t in models.tiers}
    return lambda mode, escalation: FakeBinding(escalation, items, tm)


# ---------------------------------------------------------------- sampling + stats


def test_allocate_sums_to_n_and_respects_floor() -> None:
    sizes = pd.Series({"big": 2806, "mid": 1736, "small": 77, "tiny": 5})
    a = allocate(sizes, 300, 10)
    assert sum(a.values()) == 300
    assert a["small"] >= 10 and a["tiny"] == 5  # floor capped at availability
    assert a["big"] > a["mid"] > a["small"]


def test_allocate_rejects_impossible_floor() -> None:
    with pytest.raises(ValueError):
        allocate(pd.Series({"a": 100, "b": 100}), 10, 6)


def test_bootstrap_deterministic_and_brackets_value() -> None:
    v = np.random.default_rng(0).random(300)
    a = bootstrap(v, mean_stat, 500, 1, 0.95)
    b = bootstrap(v, mean_stat, 500, 1, 0.95)
    assert a == b
    assert a.lo is not None and a.hi is not None and a.value is not None
    assert a.lo <= a.value <= a.hi
    assert bootstrap(np.array([]), mean_stat, 10, 1, 0.95).value is None


# ---------------------------------------------------------------- baselines (replay)


async def test_always_t3_replay_uses_stored_scores_prices_and_estimated_latency(
    cfg: BenchConfig, models: ModelsConfig
) -> None:
    env = RunEnv(cfg, models, Mode.REPLAY)
    out = await run_always(make_items(), "T3", "B0_always_T3", env)
    o = out[0]
    lat = models.roles["large"].latency
    assert o.score == 1.0 and o.latency_estimated
    assert o.latency_ms == pytest.approx(lat.ttft_ms + 600 / lat.output_tokens_per_s * 1000)
    assert o.usd == pytest.approx(models.usd("large", 100, 600))


def test_response_view_accepts_docs09_enums() -> None:
    r = ResponseView.model_validate(
        FakeResponse(
            request_id="x",
            text="t",
            status=Status.OK,
            confidence=0.5,
            tier_path=[Tier.T1, Tier.T3],
            total_ms=1,
            total_usd=0,
            total_tokens=0,
            escalations=1,
            degraded=False,
            trace_id="t",
        )  # fmt: skip
    )
    assert r.tier_path == ["T1", "T3"] and r.status == "ok"


# ---------------------------------------------------------------- pipeline seam (fake)


async def test_all_policies_with_fake_pipeline(cfg: BenchConfig, models: ModelsConfig) -> None:
    items = make_items()
    env = RunEnv(cfg, models, Mode.REPLAY)
    out, skipped = await run_policies(
        items,
        ["B0_always_T3", "B1_always_T1", "neuroroute", "neuroroute_no_escalation", "B2_random"],
        env,
        fake_factory(items, models),
    )
    assert skipped == {}
    nr, noesc = out["neuroroute"], out["neuroroute_no_escalation"]
    assert sum(o.escalations > 0 for o in nr) == 2  # q00, q02 fail at T1
    assert all(o.escalations == 0 for o in noesc)
    assert all(o.score is not None and not o.text_mismatch for o in nr)
    assert [o.abstained for o in nr].count(True) == 1  # and it was still graded
    # B2 copies NeuroRoute's final-tier counts exactly; only the assignment differs.
    assert tier_counts(out["B2_random"], env) == tier_counts(nr, env)


async def test_no_factory_skips_pipeline_and_b2(cfg: BenchConfig, models: ModelsConfig) -> None:
    env = RunEnv(cfg, models, Mode.REPLAY)
    out, skipped = await run_policies(make_items(), ["neuroroute", "B2_random"], env, None)
    assert out == {} and set(skipped) == {"neuroroute", "B2_random"}


async def test_pipeline_timeout_is_an_unscored_outcome(
    cfg: BenchConfig, models: ModelsConfig
) -> None:
    class Slow(FakeBinding):
        async def run(self, request: dict[str, str], ctx: object) -> FakeResponse:
            await asyncio.sleep(1)
            raise AssertionError("unreachable")

    items = make_items(2)
    c = cfg.model_copy(update={"pipeline": cfg.pipeline.model_copy(update={"timeout_s": 0.01})})
    env = RunEnv(c, models, Mode.REPLAY)
    out, _ = await run_policies(items, ["neuroroute"], env, lambda m, e: Slow(e, items))
    assert all(o.score is None and o.error == "pipeline timeout" for o in out["neuroroute"])


def test_random_assignment_has_exact_counts(cfg: BenchConfig, models: ModelsConfig) -> None:
    env = RunEnv(cfg, models, Mode.REPLAY)
    plan = assign(10, {"T1": 5, "T3": 3}, env)
    assert plan.count("T1") == 5 and plan.count("T3") == 5  # shortfall of 2 goes up (D-004)


def test_t0_maps_to_configured_tier(cfg: BenchConfig, models: ModelsConfig) -> None:
    env = RunEnv(cfg, models, Mode.REPLAY)
    o = ItemOutcome(item_id="x", policy="neuroroute", source="a", tier_path=["T0"], score=1.0,
                    usd=0, latency_ms=1, latency_estimated=True)  # fmt: skip
    assert tier_counts([o], env) == {cfg.random_router.t0_maps_to: 1}


# ---------------------------------------------------------------- metrics + report


def _outcome(i: int, score: float | None, abstained: bool = False) -> ItemOutcome:
    return ItemOutcome(item_id=f"q{i}", policy="p", source="a", tier_path=["T1"], score=score,
                       usd=0.001, latency_ms=100.0, latency_estimated=True,
                       abstained=abstained)  # fmt: skip


def test_abstentions_zero_in_headline_and_judged_in_second_column(cfg: BenchConfig) -> None:
    # q1 abstained but its returned answer was graded 1.0; q2 is unscored (call error).
    rows = [_outcome(0, 1.0), _outcome(1, 1.0, abstained=True), _outcome(2, None)]
    s = summarize(rows, cfg)
    assert s.mean_score.value == pytest.approx(0.5) and s.n_unscored == 1
    assert s.mean_score_abstain_judged.value == pytest.approx(1.0)
    assert s.pass_rate.value == pytest.approx(0.5)
    assert s.pass_rate_abstain_judged.value == pytest.approx(1.0)
    assert s.abstain_rate == pytest.approx(1 / 3)


async def test_replay_scores_by_final_model_and_flags_text_mismatch(
    cfg: BenchConfig, models: ModelsConfig
) -> None:
    class WrongText(FakeBinding):
        async def run(self, request: dict[str, str], ctx: object) -> FakeResponse:
            r = await super().run(request, ctx)
            return r.model_copy(update={"text": "something else"})

    items = make_items(8)
    tm = {t: models.tier_role(t).model for t in models.tiers}
    env = RunEnv(cfg, models, Mode.REPLAY)
    out, _ = await run_policies(items, ["neuroroute"], env, lambda m, e: WrongText(e, items, tm))
    o = out["neuroroute"][4]  # q04 -> T2
    assert o.score == items[4].stored["T2"].score and o.text_mismatch
    assert o.answer_model == models.tier_role("T2").model
    assert summarize(out["neuroroute"], cfg).n_text_mismatch == len(items)


async def test_replay_unknown_final_model_is_unscored(
    cfg: BenchConfig, models: ModelsConfig
) -> None:
    items = make_items(2)
    env = RunEnv(cfg, models, Mode.REPLAY)
    unknown = dict.fromkeys(models.tiers, "vendor/unknown")
    out, _ = await run_policies(
        items, ["neuroroute"], env, lambda m, e: FakeBinding(e, items, unknown)
    )
    assert all(o.score is None and "vendor/unknown" in (o.error or "") for o in out["neuroroute"])


async def test_replay_caps_runaway_tokens_and_counts_them(
    cfg: BenchConfig, models: ModelsConfig
) -> None:
    cap = cfg.live.answer_max_tokens
    runaway = BenchItem(
        id="r",
        source="a",
        prompt="p",
        stored={"T1": StoredAnswer(score=0.0, tokens_in=10, tokens_out=8196)},
    )
    env = RunEnv(cfg, models, Mode.REPLAY)
    (o,) = await run_always([runaway], "T1", "B1_always_T1", env)
    lat = models.roles["small"].latency
    assert o.tokens_capped
    assert o.usd == pytest.approx(models.usd("small", 10, cap))
    assert o.latency_ms == pytest.approx(lat.ttft_ms + cap / lat.output_tokens_per_s * 1000)
    assert summarize([o], cfg).n_tokens_capped == 1


async def test_write_run_labels_replay_as_estimated(cfg: BenchConfig, models: ModelsConfig) -> None:
    items = make_items()
    env = RunEnv(cfg, models, Mode.REPLAY)
    out, skipped = await run_policies(
        items, ["B0_always_T3", "B1_always_T1", "neuroroute"], env, fake_factory(items, models)
    )
    from bench.reporting.report import SpendInfo

    run_dir = write_run(cfg, models, Mode.REPLAY, items, out, skipped, SpendInfo(), "test")
    for f in ("report.json", "report.md", "scores.jsonl", "sample.jsonl", "meta.json"):
        assert (run_dir / f).exists()
    r = BenchReport.model_validate_json((run_dir / "report.json").read_text())
    md = render(r)
    assert "Mode: REPLAY" in md and "ESTIMATED" in md and "p50 ms (est.)" in md
    assert r.policies["B1_always_T1"].delta_score_vs_ref is not None
    assert json.loads((run_dir / "meta.json").read_text())["seeds"]["sample"] == cfg.sample.seed


# ---------------------------------------------------------------- live guard (mocked HTTP)


def test_parse_score() -> None:
    assert parse_score('{"correctness_score": 0.8, "justification": "x"}') == 0.8
    assert parse_score('```json\n{"correctness_score": 1}\n```') == 1.0
    assert parse_score("no score here") is None
    assert parse_score('{"correctness_score": 7}') is None


async def test_live_client_caches_and_enforces_cap(cfg: BenchConfig) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = {
            "choices": [{"message": {"content": '{"correctness_score": 1.0}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.6},
        }
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LiveClient(cfg, http, "k")
        a = await client.chat("m", "hi", 10, (1.0, 1.0))
        b = await client.chat("m", "hi", 10, (1.0, 1.0))
        assert a.ok and b.cached and calls == 1
        c = await client.chat("m", "other", 10, (1.0, 1.0))  # spent 0.6 < 1.0: allowed
        assert c.ok and calls == 2
        d = await client.chat("m", "third", 10, (1.0, 1.0))  # spent 1.2 >= cap: refused
        assert not d.ok and "max_usd" in (d.error or "") and calls == 2
        judge = Judge(cfg, client)
        assert (await judge.score("hi", "gold", "x"))[0] is None  # refused -> unscored


def test_live_estimate_is_positive_and_counts_pipeline_upper_bound(
    cfg: BenchConfig, models: ModelsConfig
) -> None:
    items = make_items()
    base = estimate_live_usd(cfg, models, items, ["B0_always_T3"])
    both = estimate_live_usd(cfg, models, items, ["B0_always_T3", "neuroroute"])
    assert base["answers"] > 0 and base["pipeline"] == 0
    assert both["pipeline"] > base["answers"]  # every tier once > T3 alone
    assert both["judge"] > base["judge"]


# ---------------------------------------------------------------- judge spot-check


async def test_spotcheck_sheet_is_blind_and_agreement_is_computed(
    cfg: BenchConfig, models: ModelsConfig
) -> None:
    import csv

    from bench.reporting.report import SpendInfo
    from bench.reporting.spotcheck import KEY, agreement, make_sheet

    items = make_items()
    env = RunEnv(cfg, models, Mode.REPLAY)
    out, skipped = await run_policies(items, ["B0_always_T3", "B1_always_T1"], env, None)
    run_dir = write_run(cfg, models, Mode.REPLAY, items, out, skipped, SpendInfo(), "spot")
    sheet = make_sheet(run_dir, cfg)
    rows = list(csv.DictReader(sheet.open()))
    assert len(rows) == min(cfg.spotcheck.n, 2 * len(items))
    assert "policy" not in rows[0] and (run_dir / KEY).exists()  # blind to the system
    assert len({(r["item_id"], r["answer"]) for r in rows}) == len(rows)
    for i, r in enumerate(rows):
        r["human_agrees"] = "n" if i == 0 else "y"
    a = agreement(rows)
    assert a.n_marked == len(rows)
    assert a.agreement == pytest.approx((len(rows) - 1) / len(rows))
    assert a.cohen_kappa is not None and a.cohen_kappa < 1
    assert agreement([{**rows[0], "human_agrees": ""}]).agreement is None


def test_bench_and_pipeline_read_the_same_estimated_latency(models: ModelsConfig) -> None:
    """User decision 2026-12-05: ONE set of ESTIMATED replay speeds, in models.yaml."""
    from neuroroute.settings import load_settings

    rt = load_settings(resolve_router_knob=False).cfg.models
    for role, r in models.roles.items():
        lat = rt.role(role).latency
        assert (r.latency.ttft_ms, r.latency.output_tokens_per_s) == (
            lat.ttft_ms,
            lat.output_tokens_per_s,
        )
    expected = {"small": (110, 260), "medium": (240, 140), "large": (380, 90),
                "verifier": (260, 120), "vision_verifier": (300, 130)}  # fmt: skip
    for role, (ttft, tps) in expected.items():
        lat = rt.role(role).latency
        assert (lat.ttft_ms, lat.output_tokens_per_s) == (ttft, tps)


async def test_pipeline_gets_the_run_dir_for_its_spans(
    cfg: BenchConfig, models: ModelsConfig, tmp_path: Path
) -> None:
    """User decision 2026-12-05: bench spans go to <run_dir>/spans.jsonl, never live."""
    items = make_items()
    tm = {t: models.tier_role(t).model for t in models.tiers}
    seen: list[Any] = []

    def factory(mode: Any, escalation: bool, spans_dir: Path) -> Any:
        seen.append(spans_dir)
        return FakeBinding(escalation, items, tm)

    env = RunEnv(cfg, models, Mode.REPLAY)
    await run_policies(items, ["neuroroute", "neuroroute_no_escalation"], env, factory, tmp_path)
    assert seen == [tmp_path, tmp_path]


def test_rate_limited_request_is_detected_from_its_spans() -> None:
    # D-032: bench re-runs a pipeline request whose spans show a provider 429.
    from types import SimpleNamespace

    from bench.runners.pipeline import _hit_rate_limit

    hit = SimpleNamespace(
        spans=[
            SimpleNamespace(error=None),
            SimpleNamespace(error="RateLimitError: openrouter 429: rate limit exceeded"),
        ]
    )
    clean = SimpleNamespace(spans=[SimpleNamespace(error="ProviderError: openrouter 500")])
    assert _hit_rate_limit(hit) and not _hit_rate_limit(clean)
    assert not _hit_rate_limit(object())  # a context without spans
