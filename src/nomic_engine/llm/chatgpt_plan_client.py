"""API client that spends a signed-in ChatGPT plan, not an API key.

Follows OpenAI's "Sign in with ChatGPT for open-source apps" inference
rules (https://developers.openai.com/siwc/token-sharing-open-source):

* ``POST https://api.openai.com/v1/responses`` with the OAuth access token
  as ``Authorization: Bearer``. No ChatGPT backend-api endpoint.
* Every request sets ``store: false`` and ``stream: true`` and is read as
  a server-sent event stream. Success is ``response.completed`` only.
  ``response.incomplete``, ``response.failed``, an ``error`` event, or a
  stream that ends without ``response.completed`` is a failed call.
* System messages go in ``instructions``; the rest go in ``input``.
* None of the documented unsupported fields are sent (no
  ``max_output_tokens``, ``temperature``, ``metadata``,
  ``previous_response_id`` and so on), so a game's ``max_output_tokens``
  cannot be enforced server-side here. The token budget still applies.
* Usage for the budget guard comes from ``response.completed``. A stream
  without it reports usage as unavailable, which stops a token-capped
  game.
* A recoverable HTTP 401 allows one refresh and retry within the deadline.
  With a usage guard attached, that retry is its own budgeted call.
  The rejected attempt is returned on the completion as zero tokens so
  the usage log can persist it. Logging that row does not count it again.
  If the cap refuses the retry, the row rides on ``UsageBudgetExceeded``
  instead.
* Errors keep the HTTP status, body shape, recognized code and param,
  and a validated request ID. Codes the provider documents as "do not repeat
  the same request" (and a coded-less 400/403 from admission) are
  ``terminal``: the retry loop stops instead of resending.
* With no per-call timeout the shared HTTP client waits indefinitely.
  A configured timeout is a wall-clock cap on the stream.

The client is opt-in: ``create_api_client`` builds it only for provider
``openai_chatgpt_plan`` and only after a token provider is registered.
"""

from __future__ import annotations

import atexit
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Protocol

import httpx
from anyio import fail_after
from anyio.from_thread import BlockingPortal, start_blocking_portal

from ..data_models import ChatMessage, CompletionResult, ModelDefinition
from ..usage_budget import (
    LlmCallOptions,
    UsageBudgetExceeded,
    UsageBudgetGuard,
)
from .refresh_deadline import limit_refresh

logger = logging.getLogger(__name__)

PROVIDER = "openai_chatgpt_plan"
RESPONSES_URL = "https://api.openai.com/v1/responses"

# One client for every player and the judge. ``httpx.Client()`` would
# use a 5s timeout and would never be closed. ``timeout=None`` matches
# the other providers, which send no timeout unless the game set one.
# Closed when the process exits.
_SHARED_HTTP: httpx.AsyncClient | None = None
_PORTAL: BlockingPortal | None = None
_NETWORK_LOCK = threading.RLock()


def _network_portal() -> BlockingPortal:
    """Run cancellable HTTP I/O for the synchronous game engine."""
    global _PORTAL
    with _NETWORK_LOCK:
        if _PORTAL is None:
            context = start_blocking_portal()
            _PORTAL = context.__enter__()
            atexit.register(context.__exit__, None, None, None)
        return _PORTAL


def _shared_http_client() -> httpx.AsyncClient:
    global _SHARED_HTTP
    with _NETWORK_LOCK:
        if _SHARED_HTTP is None:
            portal = _network_portal()
            _SHARED_HTTP = httpx.AsyncClient(timeout=None)
            atexit.register(portal.call, _SHARED_HTTP.aclose)
        return _SHARED_HTTP


# Documented as rejected on this route. Never sent.
UNSUPPORTED_FIELDS = frozenset(
    {
        "background",
        "conversation",
        "max_output_tokens",
        "max_tool_calls",
        "metadata",
        "moderation",
        "multi_agent",
        "prompt",
        "prompt_cache_retention",
        "safety_identifier",
        "temperature",
        "top_logprobs",
        "top_p",
        "truncation",
        "user",
        "previous_response_id",
    }
)


class AccessTokenProvider(Protocol):
    """What this client needs from the sign-in layer."""

    def access_token(self) -> str: ...

    def force_refresh(self, rejected_token: str) -> str: ...


# Documented as "do not repeat the same request". Resending the same
# body cannot succeed and only spends the call budget, so the retry loop
# stops on these instead of trying again
# (https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery).
TERMINAL_ERROR_CODES = frozenset(
    {
        "subscription_sharing_user_not_eligible",
        "subscription_sharing_unsupported_capability",
        "subscription_sharing_route_not_supported",
        "subscription_sharing_invalid_user",
        "chatpass_v2_scope_not_authorized",
        "chatpass_v2_invalid_authorization_context",
    }
)

# Direct admission can refuse with a bare ``{"detail": "..."}`` body. A
# 403 there is a policy or region check and a 400 is an invalid body;
# neither changes on an identical retry. 503 stays retryable.
TERMINAL_STATUSES_WITHOUT_CODE = frozenset({400, 403})

# Only documented identifiers belong in a persistent game log. Free-form
# provider text can echo prompts, headers, or credentials.
KNOWN_CODES = TERMINAL_ERROR_CODES | {
    "subscription_sharing_usage_limit_exceeded",
    "subscription_sharing_usage_unavailable",
    "rate_limit_exceeded",
    "insufficient_quota",
    "billing_hard_limit_reached",
    "server_error",
    "invalid_request_error",
    "invalid_api_key",
    "unauthorized",
    "invalid_token",
    "token_expired",
}


def _known_code(value: object) -> str | None:
    return value if isinstance(value, str) and value in KNOWN_CODES else None


class ChatGptPlanError(RuntimeError):
    """A Responses call failed. ``code`` is the documented error code.

    ``terminal`` means the documented recovery is "do not retry the same
    request"; ``classify_provider_error`` reports it as ``terminal`` and
    the retry loop stops. ``request_id``, ``body_shape`` and ``param``
    are kept for diagnosis.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None,
        code: str | None,
        terminal: bool = False,
        request_id: str | None = None,
        body_shape: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.terminal = terminal or code in TERMINAL_ERROR_CODES
        self.request_id = request_id
        self.body_shape = body_shape
        self.param = param
        self.response_result: ResponsesResult | None = None


@dataclass
class ResponsesUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None


@dataclass
class ResponsesResult:
    """The parts of ``response.completed`` the engine records."""

    id: str | None = None
    status: str | None = None
    incomplete_reason: str | None = None
    usage: ResponsesUsage | None = None
    text: str = ""
    events: list[str] = field(default_factory=list)


def build_request_body(
    model: str, messages: list[ChatMessage]
) -> dict[str, Any]:
    """Responses body: system prompt in ``instructions``, history in input."""
    system = [m.content for m in messages if m.role == "system"]
    rest = [
        {"role": m.role, "content": m.content}
        for m in messages
        if m.role != "system"
    ]
    body: dict[str, Any] = {
        "model": model,
        "input": rest,
        "store": False,
        "stream": True,
    }
    if system:
        body["instructions"] = "\n\n".join(system)
    bad = UNSUPPORTED_FIELDS.intersection(body)
    assert not bad, f"unsupported Responses fields: {sorted(bad)}"
    return body


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return int(value)


def _usage_from(payload: Any) -> ResponsesUsage | None:
    if not isinstance(payload, dict):
        return None
    out = ResponsesUsage(
        input_tokens=_int_or_none(payload.get("input_tokens")),
        output_tokens=_int_or_none(payload.get("output_tokens")),
    )
    details = payload.get("output_tokens_details")
    if isinstance(details, dict):
        out.reasoning_tokens = _int_or_none(details.get("reasoning_tokens"))
    cached = payload.get("input_tokens_details")
    if isinstance(cached, dict):
        out.cached_tokens = _int_or_none(cached.get("cached_tokens"))
    return out


async def _sse_events(
    lines: AsyncIterator[str],
) -> AsyncIterator[dict[str, Any]]:
    """Read one SSE data frame at a time. Corrupt text must fail the call."""
    data: list[str] = []
    async for line in lines:
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            joined = "\n".join(data)
            data.clear()
            if joined.strip() == "[DONE]":
                return
            event = json.loads(joined)
            if not isinstance(event, dict):
                raise ValueError("Invalid Responses stream event")
            yield event


def _terminal_result(event: dict[str, Any], status: str) -> ResponsesResult:
    response = event.get("response")
    if not isinstance(response, dict):
        response = {}
    rid = response.get("id")
    details = response.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, dict) else None
    return ResponsesResult(
        id=(
            rid
            if isinstance(rid, str)
            and re.fullmatch(r"resp_[a-zA-Z0-9_-]{1,128}", rid)
            else None
        ),
        status=status,
        incomplete_reason=(
            reason
            if isinstance(reason, str)
            and reason in {"max_output_tokens", "content_filter"}
            else None
        ),
        usage=_usage_from(response.get("usage")),
    )


def _failed_event_code(event: dict[str, Any]) -> str | None:
    """``response.failed`` carries the code on ``response.error``."""
    response = event.get("response")
    if not isinstance(response, dict):
        return None
    err = response.get("error")
    if not isinstance(err, dict):
        return None
    return _known_code(err.get("code"))


async def parse_stream(lines: AsyncIterator[str]) -> ResponsesResult:
    """Collect text deltas and the final ``response.completed`` event.

    ``response.incomplete`` is a failure: a partial proposal must not be
    applied. An ``error`` event (``ResponseErrorEvent``) carries ``code``
    and ``message`` on the event itself, not under an ``error`` key.
    """
    result = ResponsesResult()
    parts: list[str] = []
    async for event in _sse_events(lines):
        kind = str(event.get("type", ""))
        result.events.append(kind)
        if kind == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                parts.append(delta)
        elif kind == "response.completed":
            response = event.get("response")
            if (
                not isinstance(response, dict)
                or response.get("status") != "completed"
            ):
                raise ValueError("Malformed response.completed event")
            final = _terminal_result(event, "completed")
            final.text = "".join(parts)
            final.events = result.events
            return final
        elif kind in ("response.incomplete", "response.failed"):
            status = kind.removeprefix("response.")
            final = _terminal_result(event, status)
            code = (
                _failed_event_code(event)
                if status == "failed"
                else "response_incomplete"
            )
            detail = final.incomplete_reason or code or "unknown_error"
            error = ChatGptPlanError(
                f"Response {status}: {detail}",
                status_code=None,
                code=code,
            )
            error.response_result = final
            raise error
        elif kind == "error":
            code = _known_code(event.get("code"))
            raise ChatGptPlanError(
                f"Response stream error: {code or 'unknown_error'}",
                status_code=None,
                code=code,
            )
    raise ChatGptPlanError(
        "Stream ended without response.completed",
        status_code=None,
        code="stream_incomplete",
    )


def _error_from(response: httpx.Response) -> ChatGptPlanError:
    """Classify the error using safe identifiers. Never echo an error body."""
    status = response.status_code
    code: str | None = None
    param: str | None = None
    raw = response.read()
    request_id = response.headers.get("x-request-id") or None
    if not raw.strip():
        shape = "empty"
    else:
        try:
            payload: Any = json.loads(raw)
        except ValueError:
            payload = None
            shape = "non_json"
        else:
            shape = "other_json"
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                shape = "error_object"
                code = _known_code(err.get("code"))
                field = err.get("param")
                if isinstance(field, str) and field in (
                    UNSUPPORTED_FIELDS
                    | {
                        "tools",
                        "input",
                        "model",
                        "service_tier",
                        "instructions",
                    }
                ):
                    param = field
            elif isinstance(payload.get("detail"), str):
                shape = "detail"
            if request_id is None and isinstance(
                payload.get("request_id"), str
            ):
                request_id = payload["request_id"]
    if request_id and not re.fullmatch(r"req_[a-zA-Z0-9-]{1,64}", request_id):
        request_id = None
    terminal = code in TERMINAL_ERROR_CODES or (
        code is None and status in TERMINAL_STATUSES_WITHOUT_CODE
    )
    parts = [code or "no code", f"body={shape}"]
    if param:
        parts.append(f"param={param}")
    if request_id:
        parts.append(f"request_id={request_id}")
    message = f"Responses API returned HTTP {status} ({', '.join(parts)})"
    if terminal:
        message += " [not retried: the same request cannot succeed]"
    return ChatGptPlanError(
        message,
        status_code=status,
        code=code,
        terminal=terminal,
        request_id=request_id,
        body_shape=shape,
        param=param,
    )


def _refreshed_401_error(response: httpx.Response) -> ChatGptPlanError:
    """Terminal error for a 401 on the refreshed token, diagnostics kept.

    The provider's code (for example ``subscription_sharing_invalid_user``)
    and request ID come from the response; ``unauthorized`` is used only
    when the body has no code.
    """
    parsed = _error_from(response)
    return ChatGptPlanError(
        "Responses API rejected the refreshed token. Run the login command "
        f"again. {parsed}",
        status_code=401,
        code=parsed.code or "unauthorized",
        terminal=True,
        request_id=parsed.request_id,
        body_shape=parsed.body_shape,
        param=parsed.param,
    )


class OpenAIChatGptPlanApiClient:
    """``ApiClientProtocol`` implementation for ChatGPT plan usage.

    Production instances share one ``httpx.AsyncClient`` (``timeout=None``),
    closed at process exit. Tests may inject ``http_client`` and
    ``clock``.
    """

    def __init__(
        self,
        model_config: ModelDefinition,
        token_provider: AccessTokenProvider,
        call_options: LlmCallOptions | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        url: str = RESPONSES_URL,
        usage_guard: UsageBudgetGuard | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if model_config.provider != PROVIDER:
            raise ValueError(
                f"OpenAIChatGptPlanApiClient needs provider {PROVIDER!r}"
            )
        self.model_config = model_config
        self.model_id_for_api = model_config.api_model_id
        self._tokens = token_provider
        self._options = call_options or LlmCallOptions()
        self._http = http_client or _shared_http_client()
        self._url = url
        self._usage_guard = usage_guard
        self._clock = clock or time.monotonic
        if self._options.max_output_tokens is not None:
            logger.warning(
                "max_output_tokens=%s cannot be sent on the ChatGPT plan "
                "route; only the game's token and call budgets apply.",
                self._options.max_output_tokens,
            )

    def _admit_refresh_retry(self) -> None:
        """Count the 401, then admit or refuse the refreshed request.

        The 401 was rejected before inference, so it spent no tokens.
        Recording it as unavailable would trip a token cap and block
        every refresh retry. ``before_call`` then applies
        ``max_calls_per_game`` to the retry itself. The caller logs the
        matching zero-token row from ``CompletionResult.prior_attempts``;
        this method does not write that row, so the live guard is not
        counted twice.
        """
        guard = self._usage_guard
        if guard is None:
            return
        guard.after_call(
            usage_available=True,
            input_tokens=0,
            output_tokens=0,
        )
        guard.before_call()

    def _rejected_401(self, started: float) -> CompletionResult:
        """A 401 that spent no tokens. The usage logger persists this."""
        elapsed = int((self._clock() - started) * 1000)
        return CompletionResult(
            text=None,
            raw_response=ResponsesResult(
                status="unauthorized",
                usage=ResponsesUsage(input_tokens=0, output_tokens=0),
            ),
            client_latency_ms=max(0, elapsed),
        )

    async def _post(
        self,
        token: str,
        body: dict[str, Any],
        refresh_on_401: bool,
        timeout: float | None,
    ) -> ResponsesResult | int:
        """Cancel the entire HTTP exchange on timeout, including headers
        and a stream that never yields a complete line. Context exit releases
        the connection before control returns to the synchronous caller.
        """
        with fail_after(timeout):
            async with self._http.stream(
                "POST",
                self._url,
                json=body,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "text/event-stream",
                },
                timeout=(
                    httpx.USE_CLIENT_DEFAULT if timeout is None else timeout
                ),
            ) as response:
                if response.status_code != 200:
                    await response.aread()
                    if response.status_code == 401:
                        if refresh_on_401:
                            error = _error_from(response)
                            if error.terminal:
                                raise error
                            return 401
                        raise _refreshed_401_error(response)
                    raise _error_from(response)
                return await parse_stream(response.aiter_lines())

    def _remaining_timeout(self, started: float) -> float | None:
        limit = self._options.per_call_timeout_seconds
        if limit is None:
            return None
        remaining = limit - (self._clock() - started)
        if remaining <= 0:
            raise TimeoutError("Responses call deadline elapsed")
        return remaining

    def get_completion(
        self, messages: list[ChatMessage], *, use_cache_control: bool = True
    ) -> CompletionResult:
        from .api_clients import _failed_result

        start = self._clock()
        body = build_request_body(self.model_id_for_api, messages)
        rejected: tuple[CompletionResult, ...] = ()
        sent = False
        try:
            portal = _network_portal()
            with limit_refresh(self._remaining_timeout(start), portal):
                token = self._tokens.access_token()
            if self._usage_guard is not None:
                self._usage_guard.before_call()
            remaining = self._remaining_timeout(start)
            sent = True
            outcome = portal.call(self._post, token, body, True, remaining)
            if outcome == 401:
                rejected = (self._rejected_401(start),)
                sent = False
                self._admit_refresh_retry()
                with limit_refresh(self._remaining_timeout(start), portal):
                    token = self._tokens.force_refresh(token)
                if self._usage_guard is not None:
                    self._usage_guard.before_call()
                remaining = self._remaining_timeout(start)
                sent = True
                outcome = portal.call(
                    self._post, token, body, False, remaining
                )
            assert isinstance(outcome, ResponsesResult)
            return CompletionResult(
                text=outcome.text,
                raw_response=outcome,
                client_latency_ms=int((self._clock() - start) * 1000),
                prior_attempts=rejected,
            )
        except UsageBudgetExceeded as exc:
            # The cap refused the refresh retry after the 401 was already
            # counted in memory. Hand the 401 row to the caller's usage
            # logger so a resumed game restores the same call count.
            exc.prior_attempts = (*exc.prior_attempts, *rejected)
            raise
        except Exception as exc:
            failed = _failed_result(
                provider=PROVIDER,
                exc=exc,
                started=start,
                timeout_seconds=self._options.per_call_timeout_seconds,
            )
            if isinstance(exc, ChatGptPlanError):
                failed.raw_response = exc.response_result
            failed.provider_call_sent = sent
            failed.prior_attempts = rejected
            if failed.error_kind == "terminal":
                failed.stop_reason = (
                    f"Provider refused the request; a retry cannot fix it: "
                    f"{exc}"
                )
            elif (
                getattr(exc, "code", None)
                == "subscription_sharing_usage_limit_exceeded"
            ):
                failed.stop_reason = (
                    "ChatGPT plan usage limit reached. "
                    "Check ChatGPT Settings → Usage."
                )
            if sent and getattr(exc, "status_code", None) == 401:
                failed.raw_response = self._rejected_401(start).raw_response
            return failed


def extract_metadata(
    raw_response: Any, empty: dict[str, Any]
) -> dict[str, Any]:
    """Token metadata for ``build_token_usage_record`` and the guard."""
    result = dict(empty)
    if not isinstance(raw_response, ResponsesResult):
        return result
    usage = raw_response.usage
    if (
        usage is not None
        and usage.input_tokens is not None
        and usage.output_tokens is not None
    ):
        result["usage_available"] = True
        result["input_tokens"] = usage.input_tokens
        result["output_tokens"] = usage.output_tokens
        result["reasoning_tokens"] = usage.reasoning_tokens
        result["cache_read_tokens"] = usage.cached_tokens
    if raw_response.incomplete_reason:
        result["finish_reason"] = raw_response.incomplete_reason
    elif raw_response.status:
        result["finish_reason"] = raw_response.status
    result["request_id"] = raw_response.id
    return result
