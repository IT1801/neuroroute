from __future__ import annotations

from pathlib import Path

import pytest

from neuroroute.core.errors import ConfigError
from neuroroute.providers.tools.impls.doc_search import (
    Bm25Index,
    DocSearchTool,
    split_markdown,
)
from neuroroute.providers.tools.registry import ToolsConfig
from tests.fakes_detection import CONFIG, ROOT, make_ctx

MD = """# Title
intro text

## Alpha
alpha body about routing tiers

```python
# not a heading
x = 1
```

### Alpha detail
detail body

## Beta
beta body about calculators
"""


def test_split_markdown_heading_paths_and_fences() -> None:
    ps = split_markdown("f.md", MD, max_level=3)
    headings = [p.heading for p in ps]
    assert headings == ["Title", "Title > Alpha", "Title > Alpha > Alpha detail", "Title > Beta"]
    assert "# not a heading" in ps[1].text


def test_bm25_ranks_matching_passage_first() -> None:
    idx = Bm25Index(split_markdown("f.md", MD, 3), k1=1.5, b=0.75)
    hits = idx.search("calculators", top_k=3)
    assert hits and hits[0][1].heading == "Title > Beta"
    assert idx.search("zzzz", top_k=3) == []


@pytest.fixture
def tool() -> DocSearchTool:
    return DocSearchTool(ToolsConfig.from_yaml(CONFIG / "tools.yaml").doc_search, ROOT)


async def test_searches_repo_docs(tool: DocSearchTool) -> None:
    res = await tool.run({"query": "why tool calls instead of RAG"}, make_ctx())
    assert res.ok and res.value
    top = res.value[0]
    assert top["file"].startswith("docs/") and top["heading"] and top["text"]
    assert any(h["file"] == "docs/03-routing-tiers-and-tools.md" for h in res.value)
    assert len(res.value) <= 3


async def test_no_hits_is_success(tool: DocSearchTool) -> None:
    res = await tool.run({"query": "qwxzv"}, make_ctx())
    assert res.ok and res.value == []


def test_empty_corpus_fails_at_boot(tmp_path: Path) -> None:
    cfg = ToolsConfig.from_yaml(CONFIG / "tools.yaml").doc_search
    with pytest.raises(ConfigError):
        DocSearchTool(cfg.model_copy(update={"corpus_dir": str(tmp_path)}), ROOT)
