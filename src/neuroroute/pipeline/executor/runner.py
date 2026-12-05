"""Stage 5: execute a plan's generation part and return a Draft.

1. Prefetch: the plan's tool nodes run in parallel (asyncio.TaskGroup) before the model,
   each with the arguments the PrefetchPlanner gave it (node args["tool_args"]); their
   results go into the first prompt (docs/03 "planner-declared prefetch").
2. Generate: one model turn. At T2/T3 every catalogued tool is also offered through native
   function calling, so the model can call one the estimator missed (user decision
   "prefetch + native calling"), up to the tier's `max_rounds` reactive rounds. The last
   round sets tool_choice="none" so the model must answer.
3. Replay mode: free local tools (runtime.yaml `replay.run_tools`) still run so the trace
   shows them, but the stored answer is returned as-is; other tools are skipped (span
   meta.skipped).

Never raises for a provider failure: after retries the Draft comes back with `error` set
and empty text, and the controller escalates. `ReplayMiss` and `NotWired` do propagate:
they mean the run cannot proceed in this mode at all.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from neuroroute.core.context import Context
from neuroroute.core.contracts.draft import Draft, ToolResult
from neuroroute.core.contracts.enums import SpanKind, ToolName
from neuroroute.core.contracts.ingest import IngestResult
from neuroroute.core.contracts.model import Completion, Message, Prompt, ToolSpec
from neuroroute.core.contracts.plan import ExecutionPlan
from neuroroute.core.errors import ProviderError, ReplayMiss
from neuroroute.pipeline.executor._prompt import tool_message, tool_spec_fields, user_content
from neuroroute.pipeline.executor.base import ToolCatalogue
from neuroroute.pipeline.executor.nodes.model import call_model
from neuroroute.pipeline.executor.nodes.tool import run_tool
from neuroroute.pipeline.planner.planner import GENERATE, TOOL_ARGS, TOOL_PREFIX
from neuroroute.providers.models.base import ModelClient


class Executor:
    def __init__(self, models: ModelClient, tools: ToolCatalogue) -> None:
        self.models = models
        self.tools = tools

    async def execute(
        self,
        plan: ExecutionPlan,
        query: str,
        ingest: IngestResult,
        carry: tuple[str, str] | None,
        ctx: Context,
    ) -> Draft:
        """Run prefetch + generation. `carry` = (previous answer, verifier reason) or None."""
        prefetched = await self._prefetch(plan, query, ctx)
        node = plan.node(GENERATE)
        role_name = str(node.args["role"])
        role = ctx.cfg.models.role(role_name)
        gen = ctx.cfg.tiers.tier(plan.tier).generation
        specs = self._specs() if plan.offer_tools else []
        prompt = Prompt(
            role=role_name,
            model=role.model,
            messages=[
                Message(
                    role="user",
                    content=user_content(
                        query, ingest, prefetched, carry, plan.vision, ctx.cfg.tiers.prompts
                    ),
                )
            ],
            tools=specs,
            tool_choice="auto" if plan.max_tool_rounds > 0 else "none",
            max_tokens=gen.max_tokens,
            temperature=gen.temperature,
            logprobs=role.logprobs,
            top_logprobs=gen.top_logprobs if role.logprobs else 0,
            query_text=query,
            sprout_column=role.sprout_column,
            price_in_per_mtok=role.price_in_per_mtok,
            price_out_per_mtok=role.price_out_per_mtok,
        )
        from_ = ["tools", "planner"] if plan.prefetch else ["planner"]
        reactive: list[ToolResult] = []
        completions: list[Completion] = []
        try:
            c = await self._generate(prompt, node.graph_node, from_, node.timeout_ms, ctx)
            completions.append(c)
            rounds = 0
            while c.tool_calls and plan.offer_tools and rounds < plan.max_tool_rounds:
                rounds += 1
                results = await self._reactive(c, node.graph_node, ctx)
                reactive += [r for _, r in results if isinstance(r, ToolResult)]
                msgs = [
                    *prompt.messages,
                    Message(role="assistant", content=c.text or None, tool_calls=c.tool_calls),
                    *[
                        Message(role="tool", tool_call_id=cid, content=m)
                        for cid, m in ((cid, _tool_msg(r)) for cid, r in results)
                    ],
                ]
                last = rounds >= plan.max_tool_rounds
                prompt = prompt.model_copy(
                    update={"messages": msgs, "tool_choice": "none" if last else "auto"}
                )
                c = await self._generate(prompt, node.graph_node, ["tools"], node.timeout_ms, ctx)
                completions.append(c)
        except ReplayMiss:
            raise
        except ProviderError as e:
            return self._draft(
                plan,
                role_name,
                role.model,
                completions,
                prefetched + reactive,
                ctx,
                error=f"{type(e).__name__}: {e}",
            )
        return self._draft(plan, role_name, role.model, completions, prefetched + reactive, ctx)

    # ------------------------------------------------------------------ steps

    async def _prefetch(self, plan: ExecutionPlan, query: str, ctx: Context) -> list[ToolResult]:
        if not plan.prefetch:
            return []
        tasks: list[asyncio.Task[ToolResult | None]] = []
        async with asyncio.TaskGroup() as tg:
            for name in plan.prefetch:
                tasks.append(
                    tg.create_task(
                        run_tool(
                            self.tools[name],
                            dict(plan.node(f"{TOOL_PREFIX}{name.value}").args[TOOL_ARGS]),
                            ctx,
                            from_=["planner"],
                            phase="prefetch",
                        )
                    )
                )
        return [r for t in tasks if (r := t.result()) is not None]

    async def _reactive(
        self, c: Completion, from_node: str, ctx: Context
    ) -> list[tuple[str, ToolResult | str | None]]:
        async def one(call_id: str, name: str, raw: str) -> tuple[str, ToolResult | str | None]:
            known = name in _TOOL_NAMES
            tool = self.tools.get(ToolName(name)) if known else None
            if tool is None:
                return call_id, f"unknown tool {name!r}"
            try:
                args: dict[str, Any] = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                return call_id, f"tool arguments were not valid JSON: {raw[:200]}"
            res = await run_tool(tool, args, ctx, from_=[from_node], phase="reactive")
            return call_id, res

        tasks = []
        async with asyncio.TaskGroup() as tg:
            for call in c.tool_calls:
                tasks.append(tg.create_task(one(call.id, call.name, call.arguments)))
        return [t.result() for t in tasks]

    async def _generate(
        self, prompt: Prompt, node: str, from_: list[str], timeout_ms: float, ctx: Context
    ) -> Completion:
        return await call_model(
            self.models,
            prompt,
            ctx,
            kind=SpanKind.MODEL,
            node=node,
            from_=from_,
            timeout_ms=timeout_ms,
        )

    def _specs(self) -> list[ToolSpec]:
        out = []
        for tool in self.tools.values():
            name, desc, params = tool_spec_fields(tool)
            out.append(ToolSpec(name=name, description=desc, parameters=params))
        return out

    @staticmethod
    def _draft(
        plan: ExecutionPlan,
        role: str,
        model: str,
        completions: list[Completion],
        tool_results: list[ToolResult],
        ctx: Context,
        error: str | None = None,
    ) -> Draft:
        last = completions[-1] if completions and error is None else None
        return Draft(
            text=last.text if last else "",
            tier=plan.tier,
            attempt=ctx.attempt,
            model=model,  # always the models.yaml id (Response.final_model)
            role=role,
            logprob_stats=last.logprob_stats if last else None,
            tool_results=tool_results,
            finish_reason=last.finish_reason if last else "error",
            usd=sum(c.usd for c in completions),
            tokens_in=sum(c.usage.prompt_tokens for c in completions),
            tokens_out=sum(c.usage.completion_tokens for c in completions),
            latency_estimated=any(c.latency_estimated for c in completions),
            replay=last.replay if last else None,
            error=error,
        )


_TOOL_NAMES = frozenset(t.value for t in ToolName)


def _tool_msg(r: ToolResult | str | None) -> str:
    if r is None:
        return json.dumps({"error": "tool skipped"})
    if isinstance(r, str):
        return json.dumps({"error": r})
    return tool_message(r)
