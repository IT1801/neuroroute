"""Generation prompt assembly. All wording comes from tiers.yaml `prompts` (DRAFT text, pending user review).

The user message is the query, then any extracted attachment text (OCR / ASR), then
prefetched tool results, then (on an escalated attempt, if enabled) the previous answer
and the verifier's reason. Images become image_url parts with the planner's detail.
There is no system prompt.
"""

from __future__ import annotations

import json
from typing import Any

from neuroroute.core.config import PromptTemplates
from neuroroute.core.contracts.draft import ToolResult
from neuroroute.core.contracts.ingest import IngestResult
from neuroroute.core.contracts.model import ContentPart, ImagePart, ImageUrl, TextPart
from neuroroute.core.contracts.plan import VisionChoice
from neuroroute.pipeline.executor.base import Tool


def _value(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, default=str)


def tool_results_block(results: list[ToolResult], t: PromptTemplates) -> str:
    lines = [t.tool_results_header]
    for r in results:
        if r.ok:
            lines.append(t.tool_result_line.format(tool=r.tool.value, value=_value(r.value)))
        else:
            lines.append(t.tool_failed_line.format(tool=r.tool.value, error=r.error or "unknown"))
    return "\n".join(lines)


def tool_message(r: ToolResult) -> str:
    if r.ok:
        return _value(r.value)
    return json.dumps({"error": r.error or "tool failed"})


def user_content(
    text: str,
    ingest: IngestResult,
    prefetched: list[ToolResult],
    carry: tuple[str, str] | None,
    vision: VisionChoice | None,
    t: PromptTemplates,
) -> str | list[ContentPart]:
    blocks = [text]
    for x in ingest.texts:
        blocks.append(t.extracted_text_block.format(source=x.source, label=x.label, text=x.text))
    if prefetched:
        blocks.append(tool_results_block(prefetched, t))
    if carry is not None:
        blocks.append(t.carry_forward_block.format(previous_answer=carry[0], reason=carry[1]))
    body = "\n\n".join(blocks)
    if not ingest.images:
        return body
    detail = vision.detail if vision is not None else "auto"
    parts: list[ContentPart] = [TextPart(text=body)]
    parts += [ImagePart(image_url=ImageUrl(url=i.data_url, detail=detail)) for i in ingest.images]
    return parts


def tool_spec_fields(tool: Tool) -> tuple[str, str, dict[str, object]]:
    """(name, description, JSON schema of the arguments) from Agent 2's function declaration
    {"name", "description", "parameters"} (providers/tools/registry.py)."""
    schema = tool.schema
    description = str(schema.get("description", tool.name.value))
    params = schema.get("parameters", {"type": "object", "properties": {}})
    return tool.name.value, description, dict(params)
