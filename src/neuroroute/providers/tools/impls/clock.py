"""clock: current date/time, timezone conversion, date arithmetic. Local, < 1 ms.

"Now" comes from `ctx.clock` (core/clock.py), never from the system directly, so tests and
replays control time. When a call names no timezone, the request's client_hints timezone
(key `timezone_hint_key`) is used, else `default_timezone` (UTC) (user decision Q-A2-7).
Timezones are IANA names ("Asia/Tokyo"); "UTC" is accepted. A naive ISO datetime argument
is interpreted in the operation's source timezone (`timezone` for add, `from_timezone` for
convert, UTC for diff).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, tzinfo
from typing import Any, ClassVar, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import ToolName
from neuroroute.core.errors import ToolFailure
from neuroroute.providers.tools.base import BaseTool, ToolSettings

_SECONDS_PER_DAY = 86400.0
_MS_PER_S = 1000.0


class ClockConfig(ToolSettings):
    default_timezone: str
    timezone_hint_key: str  # client_hints key that overrides default_timezone (Q-A2-7)


class ClockArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal["now", "convert", "add", "diff"]
    timezone: str | None = None
    datetime: str | None = None
    from_timezone: str | None = None
    to_timezone: str | None = None
    weeks: float = 0.0
    days: float = 0.0
    hours: float = 0.0
    minutes: float = 0.0
    start: str | None = None
    end: str | None = None


class ClockTool(BaseTool):
    name: ClassVar[ToolName] = ToolName.CLOCK
    args_model: ClassVar[type[BaseModel]] = ClockArgs
    schema: ClassVar[dict[str, Any]] = {
        "name": "clock",
        "description": (
            "Current date and time, timezone conversion and date arithmetic. "
            "operation=now: current time in `timezone` (IANA name, e.g. 'Asia/Tokyo'). "
            "operation=convert: convert ISO `datetime` from `from_timezone` to `to_timezone`. "
            "operation=add: add weeks/days/hours/minutes (may be negative) to ISO `datetime` "
            "(omit it for now) in `timezone`. operation=diff: time between ISO `start` and `end`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["now", "convert", "add", "diff"]},
                "timezone": {"type": "string", "description": "IANA timezone name."},
                "datetime": {"type": "string", "description": "ISO 8601 date or datetime."},
                "from_timezone": {"type": "string"},
                "to_timezone": {"type": "string"},
                "weeks": {"type": "number"},
                "days": {"type": "number"},
                "hours": {"type": "number"},
                "minutes": {"type": "number"},
                "start": {"type": "string", "description": "ISO 8601, for diff."},
                "end": {"type": "string", "description": "ISO 8601, for diff."},
            },
            "required": ["operation"],
            "additionalProperties": False,
        },
    }

    def __init__(self, cfg: ClockConfig) -> None:
        super().__init__(cfg)
        self._cfg = cfg
        self._default_tz = _zone(cfg.default_timezone)

    def _local_tz(self, ctx: Context) -> tzinfo:
        """The caller's timezone hint if given (an invalid hint fails the call), else default."""
        hints = ctx.request.client_hints if ctx.request is not None else {}
        hint = hints.get(self._cfg.timezone_hint_key)
        return _zone(hint) if hint else self._default_tz

    async def _execute(self, args: ClockArgs, ctx: Context) -> dict[str, Any]:
        now = datetime.fromtimestamp(ctx.clock.wall_ms() / _MS_PER_S, tz=UTC)
        if args.operation == "now":
            tz = _zone(args.timezone) if args.timezone else self._local_tz(ctx)
            return _describe(now.astimezone(tz))
        if args.operation == "convert":
            if not (args.datetime and args.from_timezone and args.to_timezone):
                raise ToolFailure("convert needs datetime, from_timezone and to_timezone")
            src = _parse(args.datetime, _zone(args.from_timezone))
            return {
                "from": _describe(src),
                "to": _describe(src.astimezone(_zone(args.to_timezone))),
            }
        if args.operation == "add":
            tz = _zone(args.timezone) if args.timezone else self._local_tz(ctx)
            base = _parse(args.datetime, tz) if args.datetime else now.astimezone(tz)
            delta = timedelta(
                weeks=args.weeks, days=args.days, hours=args.hours, minutes=args.minutes
            )
            try:
                return {"from": _describe(base), "result": _describe(base + delta)}
            except OverflowError as exc:
                raise ToolFailure("date out of range") from exc
        # diff
        if not (args.start and args.end):
            raise ToolFailure("diff needs start and end")
        utc = _zone("UTC")
        delta = _parse(args.end, utc) - _parse(args.start, utc)
        secs = delta.total_seconds()
        return {
            "seconds": secs,
            "days": secs / _SECONDS_PER_DAY,
            "human": str(delta),
        }


def _zone(name: str) -> tzinfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ToolFailure(f"unknown timezone {name!r}; use an IANA name") from exc


def _parse(text: str, tz: tzinfo) -> datetime:
    try:
        dt = datetime.fromisoformat(text.strip())
    except ValueError as exc:
        raise ToolFailure(f"not an ISO 8601 date/time: {text!r}") from exc
    return dt.replace(tzinfo=tz) if dt.tzinfo is None else dt


def _describe(dt: datetime) -> dict[str, Any]:
    return {
        "iso": dt.isoformat(),
        "date": dt.date().isoformat(),
        "time": dt.strftime("%H:%M:%S"),
        "weekday": dt.strftime("%A"),
        "timezone": str(dt.tzinfo),
        "utc_offset": dt.strftime("%z"),
    }
