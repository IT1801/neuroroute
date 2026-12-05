"""Name -> implementation resolution for the composition root.

Concrete implementations are named in config by dotted path ("package.module:Attr") and
resolved here, so no pipeline module imports a concrete class (docs/06 Rule 1). Only the
composition root (`neuroroute.runtime`) calls this.
"""

from __future__ import annotations

import importlib
from typing import Any

from neuroroute.core.errors import ConfigError


def resolve(path: str) -> Any:
    """Import "pkg.module:Attr" and return Attr. Raises ConfigError on a bad path."""
    module_name, sep, attr = path.partition(":")
    if not sep or not module_name or not attr:
        raise ConfigError(f"dotted path must look like 'pkg.module:Attr', got {path!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise ConfigError(f"cannot import {module_name!r} for {path!r}: {e}") from e
    try:
        return getattr(module, attr)
    except AttributeError as e:
        raise ConfigError(f"{module_name!r} has no attribute {attr!r}") from e
