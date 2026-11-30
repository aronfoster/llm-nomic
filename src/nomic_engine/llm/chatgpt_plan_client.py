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
* On HTTP 401 the token is refreshed once and the request retried once.
  With a usage guard attached, that retry is its own budgeted call.
  The rejected attempt is returned on the completion as zero tokens so
  the usage log can persist it. Logging that row does not count it again.
  If the cap refuses the retry, the row rides on ``UsageBudgetExceeded``
  instead.
* Errors keep the HTTP status, body shape, code, param, a short detail
  and the request ID. Codes the provider documents as "do not repeat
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
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Protocol

import httpx

from ..data_models import ChatMessage, CompletionResult, ModelDefinition
from ..usage_budget import (
    LlmCallOptions,
    UsageBudgetExceeded,
    UsageBudgetGuard,
)

logger = logging.getLogger(__name__)

PROVIDER = "openai_chatgpt_plan"
RESPONSES_URL = "https://api.openai.com/v1/responses"

# One client for every player and the judge. ``httpx.Client()`` would
# use a 5s timeout and would never be closed. ``timeout=None`` matches
# the other providers, which send no timeout unless the game set one.
# Closed when the process exits.
_SHARED_HTTP: httpx.Client | None = None


def _shared_http_client() -> httpx.Client:
    """Return the process-wide client, creating it on first use."""
    global _SHARED_HTTP
    existing = _SHARED_HTTP
    if existing is not None:
        return existing
    client = httpx.Client(timeout=None)
    atexit.register(client.close)
    _SHARED_HTTP = client
    return client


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
        # Our own code for a 401 on the refreshed token: sign in again.
        "unauthorized",
    }
)

# Direct admission can refuse with a bare ``{"detail": "..."}`` body. A
# 403 there is a policy or region check and a 400 is an invalid body;
# neither changes on an identical retry. 503 stays retryable.
TERMINAL_STATUSES_WITHOUT_CODE = frozenset({400, 403})

# Diagnostic text kept from an error body. Enough to tell permission,
# region and routing failures apart without logging a whole page.
_MAX_DETAIL_CHARS = 300


class ChatGptPlanError(RuntimeError):
    """A Responses call failed. ``code`` is the documented error code.

    ``terminal`` means the documented recovery is "do not retry the same
    request"; ``classify_provider_error`` reports it as ``terminal`` and
    the retry loop stops. ``request_id``, ``body_shape`` and ``detail``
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
        detail: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.terminal = terminal
        self.request_id = request_id
        self.body_shape = body_shape
        self.detail = detail
        self.param = param


class PerCallTimeout(ChatGptPlanError):
    """Raised when an SSE stream outlives ``per_call_timeout_seconds``.

    ``classify_provider_error`` treats a type name containing "timeout"
    as a timeout. httpx applies its timeout per read, so a steady stream
    needs this wall-clock check as well.
    """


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
    if isinstance(value, bool) or not isinstance(value, int):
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


def _sse_events(lines: Iterator[str]) -> Iterator[dict[str, Any]]:
    """Yield JSON ``data:`` payloads from a server-sent event stream."""
    data: list[str] = []
    for line in lines:
        if line == "":
            if data:
                joined = "\n".join(data)
                data = []
                if joined.strip() == "[DONE]":
                    return
                try:
                    event = json.loads(joined)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    yield event
            continue
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        try:
            event = json.loads("\n".join(data))
        except ValueError:
            return
        if isinstance(event, dict):
            yield event


def _incomplete_reason(event: dict[str, Any]) -> str | None:
    response = event.get("response")
    if not isinstance(response, dict):
        return None
    details = response.get("incomplete_details")
    if not isinstance(details, dict):
        return None
    reason = details.get("reason")
    if isinstance(reason, str):
        return reason
    return None


def _failed_event_code(event: dict[str, Any]) -> str | None:
    """``response.failed`` carries the code on ``response.error``."""
    response = event.get("response")
    if not isinstance(response, dict):
        return None
    err = response.get("error")
    if not isinstance(err, dict):
        return None
    code = err.get("code")
    if isinstance(code, str):
        return code
    return None


def parse_stream(lines: Iterator[str]) -> ResponsesResult:
    """Collect text deltas and the final ``response.completed`` event.

    ``response.incomplete`` is a failure: a partial proposal must not be
    applied. An ``error`` event (``ResponseErrorEvent``) carries ``code``
    and ``message`` on the event itself, not under an ``error`` key.
    """
    result = ResponsesResult()
    parts: list[str] = []
    completed = False
    for event in _sse_events(lines):
        kind = str(event.get("type", ""))
        result.events.append(kind)
        if kind == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                parts.append(delta)
        elif kind == "response.completed":
            response = event.get("response")
            if isinstance(response, dict):
                rid = response.get("id")
                result.id = rid if isinstance(rid, str) else None
                status = response.get("status")
                result.status = status if isinstance(status, str) else kind
                details = response.get("incomplete_details")
                if isinstance(details, dict):
                    reason = details.get("reason")
                    if isinstance(reason, str):
                        result.incomplete_reason = reason
                result.usage = _usage_from(response.get("usage"))
            completed = True
        elif kind == "response.incomplete":
            reason = _incomplete_reason(event)
            detail = f": {reason}" if reason else ""
            raise ChatGptPlanError(
                f"Response incomplete{detail}",
                status_code=None,
                code="response_incomplete",
            )
        elif kind == "error":
            code = event.get("code")
            message = event.get("message")
            code_str = code if isinstance(code, str) else None
            message_str = message if isinstance(message, str) else None
            detail = message_str or code_str or "unknown_error"
            raise ChatGptPlanError(
                f"Response stream error: {detail}",
                status_code=None,
                code=code_str,
            )
        elif kind == "response.failed":
            code_str = _failed_event_code(event)
            raise ChatGptPlanError(
                f"Response failed: {code_str or 'unknown_error'}",
                status_code=None,
                code=code_str,
            )
    if not completed:
        raise ChatGptPlanError(
            "Stream ended without response.completed",
            status_code=None,
            code="stream_incomplete",
        )
    result.text = "".join(parts)
    return result


def _short(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _MAX_DETAIL_CHARS:
        return text[: _MAX_DETAIL_CHARS - 3] + "..."
    return text


def _error_from(response: httpx.Response) -> ChatGptPlanError:
    """Build the error for a non-200, non-401 response.

    Keeps the status, the body shape (``error`` object, admission
    ``detail``, other JSON, non-JSON or empty), the code and param when
    present, a short diagnostic text, and the request ID, as the
    provider's recovery guidance asks. No token is in any of these.
    """
    status = response.status_code
    code: str | None = None
    param: str | None = None
    detail: str | None = None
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
            detail = _short(raw.decode("utf-8", "replace"))
        else:
            shape = "other_json"
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                shape = "error_object"
                if isinstance(err.get("code"), str):
                    code = err["code"]
                if isinstance(err.get("param"), str):
                    param = err["param"]
                if isinstance(err.get("message"), str):
                    detail = _short(err["message"])
            elif isinstance(payload.get("detail"), str):
                shape = "detail"
                detail = _short(payload["detail"])
            if request_id is None and isinstance(
                payload.get("request_id"), str
            ):
                request_id = payload["request_id"]
    terminal = code in TERMINAL_ERROR_CODES or (
        code is None and status in TERMINAL_STATUSES_WITHOUT_CODE
    )
    parts = [code or "no code", f"body={shape}"]
    if param:
        parts.append(f"param={param}")
    if request_id:
        parts.append(f"request_id={request_id}")
    message = f"Responses API returned HTTP {status} ({', '.join(parts)})"
    if detail:
        message += f": {detail}"
    if terminal:
        message += " [not retried: the same request cannot succeed]"
    return ChatGptPlanError(
        message,
        status_code=status,
        code=code,
        terminal=terminal,
        request_id=request_id,
        body_shape=shape,
        detail=detail,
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
        detail=parsed.detail,
        param=parsed.param,
    )


class OpenAIChatGptPlanApiClient:
    """``ApiClientProtocol`` implementation for ChatGPT plan usage.

    Production instances share one ``httpx.Client`` (``timeout=None``),
    closed at process exit. Tests may inject ``http_client`` and
    ``clock``.
    """

    def __init__(
        self,
        model_config: ModelDefinition,
        token_provider: AccessTokenProvider,
        call_options: LlmCallOptions | None = None,
        *,
        http_client: httpx.Client | None = None,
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

    def _iter_lines(
        self, response: httpx.Response, deadline: float | None
    ) -> Iterator[str]:
        for line in response.iter_lines():
            if deadline is not None and self._clock() >= deadline:
                raise PerCallTimeout(
                    "Stream exceeded per_call_timeout_seconds",
                    status_code=None,
                    code=None,
                )
            yield line

    def _post(
        self,
        token: str,
        body: dict[str, Any],
        *,
        refresh_on_401: bool = True,
    ) -> ResponsesResult | int:
        """Send one request. ``401`` asks the caller to refresh once.

        With ``refresh_on_401=False`` (the request after a refresh) a 401
        raises a terminal error that keeps the response's code, body
        shape, detail and request ID, such as
        ``subscription_sharing_invalid_user``.
        """
        timeout = self._options.per_call_timeout_seconds
        deadline = None if timeout is None else self._clock() + timeout
        with self._http.stream(
            "POST",
            self._url,
            json=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "text/event-stream",
            },
            timeout=(httpx.USE_CLIENT_DEFAULT if timeout is None else timeout),
        ) as response:
            if response.status_code == 401:
                if not refresh_on_401:
                    raise _refreshed_401_error(response)
                response.read()
                return 401
            if response.status_code != 200:
                raise _error_from(response)
            return parse_stream(self._iter_lines(response, deadline))

    def get_completion(
        self, messages: list[ChatMessage], *, use_cache_control: bool = True
    ) -> CompletionResult:
        from .api_clients import _failed_result

        start = self._clock()
        body = build_request_body(self.model_id_for_api, messages)
        rejected: tuple[CompletionResult, ...] = ()
        try:
            token = self._tokens.access_token()
            outcome = self._post(token, body)
            if outcome == 401:
                rejected = (self._rejected_401(start),)
                self._admit_refresh_retry()
                token = self._tokens.force_refresh(token)
                outcome = self._post(token, body, refresh_on_401=False)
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
            failed.prior_attempts = rejected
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
