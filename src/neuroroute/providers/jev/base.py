"""JevClient protocol (D-036). The pipeline imports only this module.

Contract, the same as ModelClient's: `ask()` makes exactly one upstream call, does not
retry, opens no span and enforces no timeout (the caller does all three). Failures raise
a `ProviderError` subclass; a reply missing a question it was asked is a ProviderError.
"""

from __future__ import annotations

from typing import ClassVar, Protocol

from neuroroute.core.contracts.jev import JevCall, JevReply


class JevClient(Protocol):
    name: ClassVar[str]

    async def ask(self, call: JevCall) -> JevReply: ...
