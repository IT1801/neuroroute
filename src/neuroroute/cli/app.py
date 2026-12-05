"""`python -m neuroroute ask "<query>" [--image P] [--video P] [--audio P] [--mode live|replay]`.

Prints the answer and a readable trace. Exit codes: 0 ok (incl. abstain), 2 replay miss,
3 component not wired, 4 config/auth error.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import mimetypes
import sys
from pathlib import Path

from neuroroute.cli.render import render
from neuroroute.core.contracts.enums import Modality, RunMode
from neuroroute.core.contracts.request import Attachment
from neuroroute.core.errors import AuthError, ConfigError, NotWired, ReplayMiss
from neuroroute.runtime import build_runtime

EXIT_REPLAY_MISS = 2
EXIT_NOT_WIRED = 3
EXIT_CONFIG = 4


def _attachment(path: str, modality: Modality, default_mime: str) -> Attachment:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"attachment not found: {p}")
    mime = mimetypes.guess_type(p.name)[0] or default_mime
    return Attachment(
        modality=modality,
        uri=str(p.resolve()),
        data_b64=base64.b64encode(p.read_bytes()).decode(),
        mime=mime,
    )


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="neuroroute")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="route one query and print the answer and trace")
    ask.add_argument("query")
    ask.add_argument("--image", action="append", default=[])
    # No Modality.VIDEO yet (pending user decision): video travels as IMAGE with a video mime.
    ask.add_argument("--video", action="append", default=[])
    ask.add_argument("--audio", action="append", default=[])
    ask.add_argument("--mode", choices=[m.value for m in RunMode], default=None)
    return ap


async def _ask(args: argparse.Namespace) -> int:
    attachments = (
        [_attachment(p, Modality.IMAGE, "image/png") for p in args.image]
        + [_attachment(p, Modality.IMAGE, "video/mp4") for p in args.video]
        + [_attachment(p, Modality.AUDIO, "audio/wav") for p in args.audio]
    )
    rt = await build_runtime(RunMode(args.mode) if args.mode else None)
    try:
        req = rt.new_request(args.query, attachments)
        resp, trace = await rt.run_with_trace(req)
    finally:
        await rt.aclose()
    spans = rt.settings.paths.output(rt.cfg.runtime.telemetry.spans_path)
    sys.stdout.write(render(resp, trace, str(spans)))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return asyncio.run(_ask(args))
    except ReplayMiss as e:
        sys.stderr.write(
            f"{e}\nReplay mode only answers queries that exactly match a SPROUT prompt. "
            "Use --mode live for anything else.\n"
        )
        return EXIT_REPLAY_MISS
    except NotWired as e:
        sys.stderr.write(f"not available in this build: {e}\n")
        return EXIT_NOT_WIRED
    except (ConfigError, AuthError) as e:
        sys.stderr.write(f"error: {e}\n")
        return EXIT_CONFIG
