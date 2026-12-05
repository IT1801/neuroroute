"""doc_search: BM25 keyword search over a local Markdown corpus. This is where RAG lives (D-001).

Corpus: every file matching `corpus_glob` under `corpus_dir` (user decision: the repo's own
docs/). Each file is split into passages at Markdown headings up to `max_heading_level`;
headings inside fenced code blocks are ignored. The index is built once, at construction
(boot), so a search is pure in-memory CPU work (well under a millisecond for docs/).

Returns up to `top_k` passages with score > 0, each with its file, heading path and text
(truncated to `max_passage_chars`). No hits is a success with an empty list.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import ToolName
from neuroroute.core.errors import ConfigError
from neuroroute.providers.tools.base import BaseTool, ToolSettings

_WORD = re.compile(r"[a-z0-9]+")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING_SEP = " > "


class DocSearchConfig(ToolSettings):
    corpus_dir: str  # relative to the repo root passed to the registry, or absolute
    corpus_glob: str
    max_heading_level: int = Field(ge=1, le=6)
    top_k: int = Field(gt=0)
    bm25_k1: float = Field(gt=0.0)
    bm25_b: float = Field(ge=0.0, le=1.0)
    max_passage_chars: int = Field(gt=0)


class DocSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)


@dataclass(frozen=True)
class Passage:
    file: str
    heading: str
    text: str


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def split_markdown(file: str, text: str, max_level: int) -> list[Passage]:
    passages: list[Passage] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            heading = _HEADING_SEP.join(h for _, h in stack) or file
            passages.append(Passage(file, heading, content))
        body.clear()

    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m is not None and len(m.group(1)) <= max_level:
            flush()
            level = len(m.group(1))
            stack = [(lv, h) for lv, h in stack if lv < level]
            stack.append((level, m.group(2)))
        else:
            body.append(line)
    flush()
    return passages


class Bm25Index:
    """Okapi BM25 over passages; heading text is indexed together with the body."""

    def __init__(self, passages: list[Passage], k1: float, b: float) -> None:
        self.passages = passages
        self._k1, self._b = k1, b
        self._tf = [Counter(tokenize(f"{p.heading}\n{p.text}")) for p in passages]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(passages)
        self._idf = {t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, top_k: int) -> list[tuple[float, Passage]]:
        terms = [t for t in set(tokenize(query)) if t in self._idf]
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            norm = self._k1 * (1.0 - self._b + self._b * self._len[i] / self._avg)
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += self._idf[t] * f * (self._k1 + 1.0) / (f + norm)
            if s > 0.0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(s, self.passages[i]) for s, i in scored[:top_k]]


class DocSearchTool(BaseTool):
    name: ClassVar[ToolName] = ToolName.DOC_SEARCH
    args_model: ClassVar[type[BaseModel]] = DocSearchArgs
    schema: ClassVar[dict[str, Any]] = {
        "name": "doc_search",
        "description": (
            "Keyword (BM25) search over NeuroRoute's own project documentation. Returns the "
            "best-matching passages with their file and section heading. Use it for questions "
            "about NeuroRoute's design, decisions, tiers, tools, estimator or benchmark."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Keywords or a question."}},
            "required": ["query"],
            "additionalProperties": False,
        },
    }

    def __init__(self, cfg: DocSearchConfig, root: Path) -> None:
        super().__init__(cfg)
        self._cfg = cfg
        corpus = Path(cfg.corpus_dir)
        corpus = corpus if corpus.is_absolute() else root / corpus
        files = sorted(corpus.glob(cfg.corpus_glob))
        if not files:
            raise ConfigError(f"doc_search: no files match {cfg.corpus_glob!r} in {corpus}")
        passages: list[Passage] = []
        for f in files:
            rel = f.relative_to(root).as_posix() if f.is_relative_to(root) else f.as_posix()
            passages += split_markdown(rel, f.read_text(encoding="utf-8"), cfg.max_heading_level)
        self._index = Bm25Index(passages, cfg.bm25_k1, cfg.bm25_b)

    @property
    def passage_count(self) -> int:
        return len(self._index.passages)

    async def _execute(self, args: DocSearchArgs, ctx: Context) -> list[dict[str, Any]]:
        hits = self._index.search(args.query, self._cfg.top_k)
        return [
            {
                "file": p.file,
                "heading": p.heading,
                "score": s,
                "text": p.text[: self._cfg.max_passage_chars],
            }
            for s, p in hits
        ]
