"""The neutral router artifact: loading, features, calibration, two-step rule, estimator."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from neuroroute.artifacts.features import RouterTextCleaner, hand_features
from neuroroute.artifacts.manifest import CleaningMeta, Knob, Pattern, load_meta
from neuroroute.artifacts.router import Isotonic, load_router, two_step_choice
from neuroroute.core.errors import ConfigError
from neuroroute.pipeline.estimator.trained import TrainedEstimator
from neuroroute.settings import REPO_ROOT
from tests.pipeline_fakes import ctx
from tests.router_fixture import DIM, RUN_ID, HashEncoder, write_tiny_router

SRC = REPO_ROOT / "src" / "neuroroute"


def test_cleaner_matches_training_rules() -> None:
    c = RouterTextCleaner.from_meta(
        CleaningMeta(
            strip_prefixes=[r"^Answer this:\s*"],
            replace_patterns=[Pattern(pattern=r"<img>", repl="[diagram]")],
            question_first_marker="Question:",
            question_first_min_chars=30,
            max_chars=60,
        )
    )
    assert c("Answer this:   what   is\n2+2?") == "what is 2+2?"
    assert c("see <img> here") == "see [diagram] here"
    long = "Some long passage of context text. Question: why?"
    assert c(long) == "Question: why? Context: Some long passage of context text."
    assert len(c("x " * 100)) == 60


def test_hand_features_shape_and_values() -> None:
    f = hand_features(["What is 2+2?", ""])
    assert f.shape == (2, 11) and f.dtype == np.float32
    assert f[0, 9] == 1.0  # starts_wh
    assert f[1, 0] == 0.0  # log_chars of ""


def test_isotonic_interpolates_and_clips() -> None:
    iso = Isotonic(np.array([0.2, 0.8]), np.array([0.0, 1.0]))
    assert np.allclose(iso(np.array([0.0, 0.5, 1.0])), [0.0, 0.5, 1.0])


def test_two_step_choice() -> None:
    knob = Knob(a=0.99, b=0.85)
    p1, p2 = np.array([0.995, 0.5, 0.5]), np.array([0.0, 0.9, 0.5])
    assert two_step_choice(p1, p2, knob).tolist() == [0, 1, 2]


def test_load_router_and_score(tmp_path: Path) -> None:
    d = write_tiny_router(tmp_path)
    enc = HashEncoder()
    r = load_router(d, encoder=enc)
    texts = ["Answer this: what is 2+2?", "explain lysosomes"]
    p1, p2 = r.probs(texts)
    assert p1.shape == (2,) and ((p1 >= 0) & (p1 <= 1)).all() and p2.shape == (2,)
    assert enc.calls[0][0] == "what is 2+2?"  # cleaned before encoding
    one = r.score(r.clean_text(texts[1]), enc.encode([r.clean_text(texts[1])])[0])
    assert one == pytest.approx((p1[1], p2[1]))
    assert r.knob("98%") == Knob(a=0.99, b=0.85)
    with pytest.raises(ConfigError):
        r.knob("100%")


def test_bad_artifact_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_meta(tmp_path)
    (tmp_path / "router.json").write_text('{"format": "other"}')
    with pytest.raises(ConfigError):
        load_meta(tmp_path)


async def test_trained_estimator_embeds_once(tmp_path: Path) -> None:
    enc = HashEncoder()
    est = TrainedEstimator(load_router(write_tiny_router(tmp_path), encoder=enc), RUN_ID, 5000)
    c = ctx()
    emb = await est.embed("Answer this: hi", c)
    assert emb.text == "hi" and emb.vector.shape == (DIM,) and emb.encoder == enc.name
    n = len(enc.calls)
    odds = await est.predict("Answer this: hi", c, embedding=emb)
    assert len(enc.calls) == n  # reused, not re-encoded
    alone = await est.predict("Answer this: hi", c)
    assert (alone.p_t1_good, alone.p_t2_good) == (odds.p_t1_good, odds.p_t2_good)
    foreign = type(emb)(text=emb.text, vector=emb.vector, encoder="other")
    with pytest.raises(ConfigError):
        await est.predict("hi", c, embedding=foreign)


# ------------------------------------------------------------------ import isolation


def _imports(path: Path) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_src_never_imports_training_or_torch() -> None:
    banned = ("training", "torch", "sentence_transformers", "transformers", "sklearn", "joblib")
    bad = {
        str(p.relative_to(SRC)): sorted(m for m in _imports(p) if m.split(".")[0] in banned)
        for p in SRC.rglob("*.py")
    }
    assert {k: v for k, v in bad.items() if v} == {}
    for p in SRC.rglob("*.py"):
        assert 'import_module("training' not in p.read_text(encoding="utf-8"), p


_BLOCKED_RUN = """
import sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"torch", "sentence_transformers", "transformers", "training"}:
            raise ImportError(f"blocked at runtime: {name}")
        return None
sys.meta_path.insert(0, _Block())
import asyncio, os
from pathlib import Path
from neuroroute.runtime import build_runtime
from neuroroute.settings import load_settings
from neuroroute.core.contracts import RunMode
from neuroroute.cli import app  # noqa: F401
import neuroroute.artifacts.router  # noqa: F401
async def main():
    if os.environ.get("CHECK_FULL") == "1":
        rt = await build_runtime(RunMode.REPLAY, load_settings())
        await rt.aclose()
asyncio.run(main())
heavy = {"torch", "sentence_transformers", "training"}
bad = sorted(m for m in sys.modules if m.split(".")[0] in heavy)
assert not bad, bad
print("ok")
"""


def test_runtime_imports_without_torch_or_training() -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    router_dir = os.environ.get("NEUROROUTE_ROUTER_DIR")
    data_root = os.environ.get("NEUROROUTE_DATA_ROOT")
    # With the real artifact + SPROUT data present, also build the full replay runtime.
    env["CHECK_FULL"] = "1" if router_dir and data_root else "0"
    out = subprocess.run(  # noqa: S603 — fixed argv
        [sys.executable, "-c", _BLOCKED_RUN],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path("/")),
        timeout=300,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok")
