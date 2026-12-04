"""Share a plan call's deadline with token refresh and credential locking."""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, Iterator

import httpx
from anyio import fail_after
from anyio.from_thread import BlockingPortal


@dataclass(frozen=True)
class RefreshDeadline:
    expires_at: float
    portal: BlockingPortal

    def remaining(self) -> float:
        seconds = self.expires_at - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("ChatGPT token acquisition deadline elapsed")
        return seconds

    async def post(
        self,
        client_factory: Callable[[], httpx.AsyncClient],
        url: str,
        form: dict[str, str],
    ) -> httpx.Response:
        # A separate OAuth client keeps inference headers and cookies out
        # of the token exchange. Cancellation covers headers and body.
        with fail_after(self.remaining()):
            async with client_factory() as client:
                return await client.post(
                    url,
                    data=form,
                    headers={"Accept": "application/json"},
                    timeout=self.remaining(),
                    follow_redirects=False,
                )


# Each calling task has its own deadline. Commands such as interactive
# sign-in and logout run outside the inference request's scope.
current_refresh_deadline: ContextVar[RefreshDeadline | None] = ContextVar(
    "chatgpt_refresh_deadline", default=None
)


@contextmanager
def limit_refresh(
    seconds: float | None, portal: BlockingPortal
) -> Iterator[None]:
    deadline = (
        RefreshDeadline(time.monotonic() + seconds, portal)
        if seconds is not None
        else None
    )
    marker = current_refresh_deadline.set(deadline)
    try:
        yield
    finally:
        current_refresh_deadline.reset(marker)
