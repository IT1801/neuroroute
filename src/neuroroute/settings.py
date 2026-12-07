"""Layered config -> validated pydantic (docs/11 rule 5). Fails loudly at boot.

Files: <config_dir>/{models,tiers,thresholds,runtime}.yaml, config_dir defaulting to the
repo's config/base. Environment overrides (never secrets in YAML):
  NEUROROUTE_CONFIG_DIR   another config directory
  NEUROROUTE_DATA_ROOT    paths.data_root   (read-only data; e.g. the main repo checkout)
  NEUROROUTE_OUTPUT_ROOT  paths.output_root (where spans / traces / cache are written)
  NEUROROUTE_ROUTER_DIR   runtime.estimator.router_dir (the neutral router artifact)

At boot the planner's knob pair (a, b) is resolved from the router artifact's router.json
(`two_step_targets`, copied from the run's report.json by training/export/export_router.py), so
the thresholds in force are exactly the ones that run selected.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from neuroroute.artifacts.manifest import load_meta
from neuroroute.core.config import Config, ResolvedPaths, RouterKnob
from neuroroute.core.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = ("models", "tiers", "thresholds", "runtime")


@dataclass(frozen=True)
class Settings:
    cfg: Config
    paths: ResolvedPaths
    config_sha: str
    git_sha: str


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"missing config file {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must be a mapping")
    return data


def _root(raw: str, env: str) -> Path:
    p = Path(os.environ.get(env, raw)).expanduser()
    return (p if p.is_absolute() else REPO_ROOT / p).resolve()


def resolve_knob(router_dir: Path, run_id: str, target: str) -> RouterKnob:
    meta = load_meta(router_dir)
    if meta.source_run_id != run_id:
        raise ConfigError(
            f"{router_dir}: router artifact is from run {meta.source_run_id!r}, "
            f"config expects {run_id!r}"
        )
    if target not in meta.two_step_targets:
        raise ConfigError(f"{router_dir}: no two-step target {target!r}")
    knob = meta.two_step_targets[target]
    if knob is None:
        raise ConfigError(f"{router_dir}: target {target!r} was not reachable")
    return RouterKnob(a=knob.a, b=knob.b)


def git_sha(root: Path) -> str:
    git = shutil.which("git")
    if git is None:
        return "unknown"
    try:
        out = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [git, "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (subprocess.SubprocessError, OSError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def load_settings(config_dir: Path | None = None, resolve_router_knob: bool = True) -> Settings:
    cdir = config_dir or Path(os.environ.get("NEUROROUTE_CONFIG_DIR", REPO_ROOT / "config/base"))
    raw = {name: _read_yaml(cdir / f"{name}.yaml") for name in CONFIG_FILES}
    try:
        cfg = Config.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"invalid config in {cdir}:\n{e}") from e
    rt = cfg.runtime
    paths = ResolvedPaths(
        repo_root=REPO_ROOT,
        data_root=_root(rt.paths.data_root, "NEUROROUTE_DATA_ROOT"),
        output_root=_root(rt.paths.output_root, "NEUROROUTE_OUTPUT_ROOT"),
        config_dir=Path(cdir).resolve(),
    )
    env_router = os.environ.get("NEUROROUTE_ROUTER_DIR")
    if env_router:
        est = rt.estimator.model_copy(
            update={"router_dir": str(Path(env_router).expanduser().resolve())}
        )
        rt = rt.model_copy(update={"estimator": est})
        cfg = cfg.model_copy(update={"runtime": rt})
    if resolve_router_knob:
        src = cfg.thresholds.planner.router_knob_source
        knob = cfg.thresholds.planner.router_knob_override or resolve_knob(
            paths.data(rt.estimator.router_dir), src.run_id, src.target
        )
        planner = cfg.thresholds.planner.model_copy(update={"router_knob": knob})
        cfg = cfg.model_copy(
            update={"thresholds": cfg.thresholds.model_copy(update={"planner": planner})}
        )
    return Settings(cfg=cfg, paths=paths, config_sha=config_sha(cfg), git_sha=git_sha(REPO_ROOT))


def config_sha(cfg: Config) -> str:
    """Short hash of the validated config, recorded on every trace."""
    return hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()[:16]
