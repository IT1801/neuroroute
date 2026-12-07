"""ModelClient contract: Fake, OpenRouter (mocked HTTP, no network) and SPROUT replay.

Every implementation: returns a Completion whose usd = tokens x the Prompt's prices; raises a
ProviderError subclass on failure; never retries or opens spans itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from neuroroute.core.contracts import Message, Prompt, ToolSpec, Usage
from neuroroute.core.errors import AuthError, ProviderError, RateLimitError, ReplayMiss
from neuroroute.core.pricing import usd_for
from neuroroute.providers.cassette.store import CassetteMode, CassetteStore
from neuroroute.providers.cassette.transport import CassetteTransport
from neuroroute.providers.models.fake import FakeModelClient
from neuroroute.providers.models.openrouter import OpenRouterClient
from neuroroute.providers.models.sprout_replay import SproutReplayClient, SproutStore
from tests.pipeline_fakes import ctx

QUERY = "What is the capital of France?\n"


def prompt(
    role: str = "small", column: str | None = "wxai-llama-3-1-8b-instruct", **kw: Any
) -> Prompt:
    base: dict[str, Any] = {
        "role": role,
        "model": "meta-llama/llama-3.1-8b-instruct",
        "messages": [Message(role="user", content=QUERY)],
        "max_tokens": 64,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 2,
        "query_text": QUERY,
        "sprout_column": column,
        "price_in_per_mtok": 0.05,
        "price_out_per_mtok": 0.08,
    }
    base.update(kw)
    return Prompt(**base)


OK_BODY = {
    "model": "meta-llama/llama-3.1-8b-instruct",
    "choices": [
        {
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Paris."},
            "logprobs": {
                "content": [
                    {
                        "token": "Paris",
                        "logprob": -0.1,
                        "top_logprobs": [
                            {"token": "Paris", "logprob": -0.1},
                            {"token": "Lyon", "logprob": -2.4},
                        ],
                    },
                    {"token": ".", "logprob": -0.01, "top_logprobs": []},
                ]
            },
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
}


def or_client(handler: Any) -> tuple[OpenRouterClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def h(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return handler(req)

    http = httpx.AsyncClient(
        base_url="https://openrouter.test/api/v1/", transport=httpx.MockTransport(h)
    )
    return OpenRouterClient(http, "sk-test", usage_chars_per_token=4.0), seen


async def test_fake_contract() -> None:
    c = await FakeModelClient(default="Paris").complete(prompt(), ctx())
    assert c.text == "Paris" and c.usd == usd_for(c.usage, 0.05, 0.08)


async def test_openrouter_parses_answer_usage_and_logprobs() -> None:
    client, seen = or_client(lambda r: httpx.Response(200, json=OK_BODY))
    c = await client.complete(prompt(), ctx())
    body = json.loads(seen[0].content)
    assert seen[0].url.path.endswith("/chat/completions")
    assert seen[0].headers["authorization"] == "Bearer sk-test"
    assert body["logprobs"] is True and body["top_logprobs"] == 2 and "tools" not in body
    assert c.text == "Paris." and c.usage == Usage(prompt_tokens=10, completion_tokens=2)
    assert c.usd == pytest.approx(10 / 1e6 * 0.05 + 2 / 1e6 * 0.08)
    assert c.logprob_stats is not None and c.logprob_stats.n_tokens == 2
    assert c.logprob_stats.min == -0.1 and c.logprob_stats.entropy_mean > 0
    assert not c.latency_estimated


async def test_openrouter_missing_usage_is_estimated_not_free() -> None:
    body = {k: v for k, v in OK_BODY.items() if k != "usage"}
    client, seen = or_client(lambda r: httpx.Response(200, json=body))
    c = await client.complete(prompt(), ctx())
    sent = json.loads(seen[0].content)
    chars_in = sum(len(m["content"]) for m in sent["messages"])
    assert c.usage_estimated
    assert c.usage.prompt_tokens == -(-chars_in // 4)  # ceil(chars / 4)
    assert c.usage.completion_tokens == -(-len("Paris.") // 4)
    assert c.usd > 0
    ok, _ = or_client(lambda r: httpx.Response(200, json=OK_BODY))
    assert not (await ok.complete(prompt(), ctx())).usage_estimated


async def test_openrouter_sends_tools_and_parses_tool_calls() -> None:
    body = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression": "2+2"}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {},
    }
    client, seen = or_client(lambda r: httpx.Response(200, json=body))
    spec = ToolSpec(name="calculator", description="math", parameters={"type": "object"})
    c = await client.complete(prompt(tools=[spec], logprobs=False), ctx())
    sent = json.loads(seen[0].content)
    assert sent["tools"][0]["function"]["name"] == "calculator" and sent["tool_choice"] == "auto"
    assert c.tool_calls[0].name == "calculator" and c.text == ""


async def test_openrouter_missing_logprobs_marked_unavailable() -> None:
    b = json.loads(json.dumps(OK_BODY))
    del b["choices"][0]["logprobs"]
    client, _ = or_client(lambda r: httpx.Response(200, json=b))
    c = await client.complete(prompt(), ctx())
    assert c.logprob_stats is not None and not c.logprob_stats.available


@pytest.mark.parametrize(
    ("status", "exc", "retryable"),
    [
        (429, RateLimitError, True),
        (401, AuthError, False),
        (503, ProviderError, True),
        (400, ProviderError, False),
    ],
)
async def test_openrouter_errors_are_typed(
    status: int, exc: type[Exception], retryable: bool
) -> None:
    client, _ = or_client(lambda r: httpx.Response(status, text="nope"))
    with pytest.raises(exc) as ei:
        await client.complete(prompt(), ctx())
    assert getattr(ei.value, "retryable", None) is retryable


async def test_cassette_records_then_replays_without_network(tmp_path: Path) -> None:
    calls = []

    def h(r: httpx.Request) -> httpx.Response:
        calls.append(r)
        return httpx.Response(200, json=OK_BODY)

    store = CassetteStore(tmp_path)
    rec = httpx.AsyncClient(
        base_url="https://openrouter.test/api/v1/",
        transport=CassetteTransport(httpx.MockTransport(h), store, CassetteMode.RECORD),
    )
    a = await OpenRouterClient(rec, "sk-1", usage_chars_per_token=4.0).complete(prompt(), ctx())
    files = list(tmp_path.glob("*.json"))  # noqa: ASYNC240 — test setup, not hot path
    assert len(files) == 1 and "sk-1" not in files[0].read_text()

    def no_net(r: httpx.Request) -> httpx.Response:
        raise AssertionError("network used in replay")

    rep = httpx.AsyncClient(
        base_url="https://openrouter.test/api/v1/",
        transport=CassetteTransport(httpx.MockTransport(no_net), store, CassetteMode.REPLAY),
    )
    b = await OpenRouterClient(rep, "sk-other", usage_chars_per_token=4.0).complete(prompt(), ctx())
    assert a.text == b.text and len(calls) == 1
    with pytest.raises(ProviderError):
        client = OpenRouterClient(rep, "k", usage_chars_per_token=4.0)
        await client.complete(prompt(max_tokens=65), ctx())


# ----------------------------------------------------------------------------- replay


def _sprout_file(path: Path) -> Path:
    struct = pa.struct(
        [
            ("judge_response", pa.string()),
            ("num_input_tokens", pa.int64()),
            ("num_output_tokens", pa.int64()),
            ("response", pa.string()),
            ("score", pa.float64()),
        ]
    )
    rows = [
        {
            "key": "k1",
            "prompt": QUERY,
            "wxai-llama-3-1-8b-instruct": {
                "judge_response": "fine",
                "num_input_tokens": 12,
                "num_output_tokens": 300,
                "response": "Paris",
                "score": 0.9,
            },
        },
        {
            "key": "k2",
            "prompt": "Other\n",
            "wxai-llama-3-1-8b-instruct": {
                "judge_response": "bad",
                "num_input_tokens": 5,
                "num_output_tokens": 7,
                "response": "??",
                "score": 0.1,
            },
        },
    ]
    schema = pa.schema(
        [("key", pa.string()), ("prompt", pa.string()), ("wxai-llama-3-1-8b-instruct", struct)]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, row_group_size=1)
    return path


async def test_replay_returns_stored_answer_with_estimated_latency(tmp_path: Path) -> None:
    store = SproutStore([_sprout_file(tmp_path / "test.parquet")], strip_outer_whitespace=True)
    client = SproutReplayClient(store)
    c = await client.complete(prompt(), ctx())
    lat = ctx().cfg.models.role("small").latency
    assert c.text == "Paris" and c.usage == Usage(prompt_tokens=12, completion_tokens=300)
    assert c.usd == pytest.approx(12 / 1e6 * 0.05 + 300 / 1e6 * 0.08)
    assert c.latency_estimated and c.latency_ms == pytest.approx(lat.estimate_ms(300))
    assert c.replay is not None and c.replay.score == 0.9 and c.replay.matched_exactly
    # second row lives in another row group
    c2 = await client.complete(prompt(query_text="Other"), ctx())
    assert c2.text == "??" and c2.replay is not None and not c2.replay.matched_exactly


async def test_replay_misses_are_typed(tmp_path: Path) -> None:
    f = _sprout_file(tmp_path / "test.parquet")
    client = SproutReplayClient(SproutStore([f], strip_outer_whitespace=False))
    with pytest.raises(ReplayMiss):
        await client.complete(prompt(query_text="Other"), ctx())  # needs the trailing \n
    with pytest.raises(ReplayMiss):
        await client.complete(prompt(column=None), ctx())  # model not in SPROUT
    with pytest.raises(ReplayMiss):
        await client.complete(prompt(column="openai-gpt-4o"), ctx())  # column absent
    assert await client.contains(QUERY)


async def test_replay_caps_stored_output_tokens_like_the_baselines(tmp_path: Path) -> None:
    """User decision 2026-12-05: cost and ESTIMATED latency count at most
    runtime.yaml replay.max_output_tokens (bench live.answer_max_tokens); text unchanged."""
    c0 = ctx()
    cap = 100
    rt = c0.cfg.runtime.model_copy(
        update={"replay": c0.cfg.runtime.replay.model_copy(update={"max_output_tokens": cap})}
    )
    capped_ctx = ctx(c0.cfg.model_copy(update={"runtime": rt}))
    store = SproutStore([_sprout_file(tmp_path / "test.parquet")], strip_outer_whitespace=True)
    c = await SproutReplayClient(store).complete(prompt(), capped_ctx)
    lat = c0.cfg.models.role("small").latency
    assert c.text == "Paris" and c.usage.completion_tokens == cap
    assert c.usd == pytest.approx(12 / 1e6 * 0.05 + cap / 1e6 * 0.08)
    assert c.latency_ms == pytest.approx(lat.estimate_ms(cap))
    assert c.replay is not None and c.replay.tokens_capped and c.replay.tokens_out_stored == 300
    small = await SproutReplayClient(store).complete(prompt(query_text="Other"), capped_ctx)
    assert small.replay is not None and not small.replay.tokens_capped


def test_replay_cap_mirrors_bench_baseline_cap() -> None:
    from bench.core.settings import load_config

    assert ctx().cfg.runtime.replay.max_output_tokens == load_config().live.answer_max_tokens
