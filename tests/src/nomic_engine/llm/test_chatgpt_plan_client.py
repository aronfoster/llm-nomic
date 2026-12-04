"""Offline tests for the ChatGPT-plan Responses client (MockTransport)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

import httpx
import pytest

from src.nomic_engine.data_models import (
    ChatMessage,
    ModelDefinition,
    ProviderStopped,
    UsageBudget,
)
from src.nomic_engine.llm import api_clients
from src.nomic_engine.llm.chatgpt_plan_client import (
    PROVIDER,
    RESPONSES_URL,
    TERMINAL_ERROR_CODES,
    UNSUPPORTED_FIELDS,
    OpenAIChatGptPlanApiClient,
    _error_from,
    build_request_body,
)
from src.nomic_engine.llm.retry_helper import llm_retry_loop
from src.nomic_engine.usage_budget import (
    LlmCallOptions,
    UsageBudgetExceeded,
    UsageBudgetGuard,
)

MODEL = ModelDefinition(
    id="chatgpt-plan",
    provider=PROVIDER,
    api_model_id="gpt-test",
    env_key_name=None,
)


def _sse(*events: dict[str, Any]) -> bytes:
    return b"".join(
        b"event: "
        + e["type"].encode()
        + b"\ndata: "
        + json.dumps(e).encode()
        + b"\n\n"
        for e in events
    )


def _completed(text: str = "hi", usage: Any = "default") -> bytes:
    if usage == "default":
        usage = {
            "input_tokens": 11,
            "output_tokens": 7,
            "output_tokens_details": {"reasoning_tokens": 3},
        }
    response: dict[str, Any] = {"id": "resp_1", "status": "completed"}
    if usage is not None:
        response["usage"] = usage
    return _sse(
        {"type": "response.created", "response": {"id": "resp_1"}},
        {"type": "response.output_text.delta", "delta": text[:1]},
        {"type": "response.output_text.delta", "delta": text[1:]},
        {"type": "response.completed", "response": response},
    )


class Tokens:
    def __init__(self) -> None:
        self.token = "tok-1"
        self.refreshes = 0

    def access_token(self) -> str:
        return self.token

    def force_refresh(self, rejected_token: str) -> str:
        assert rejected_token == self.token
        self.refreshes += 1
        self.token = f"tok-{self.refreshes + 1}"
        return self.token


class Server:
    def __init__(self, replies: list[httpx.Response]) -> None:
        self.replies: Iterator[httpx.Response] = iter(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return next(self.replies)


def _client(
    server: Server, tokens: Tokens | None = None, **kw: Any
) -> OpenAIChatGptPlanApiClient:
    return OpenAIChatGptPlanApiClient(
        MODEL,
        tokens or Tokens(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
        **kw,
    )


MESSAGES = [
    ChatMessage(role="system", content="You are a Nomic player."),
    ChatMessage(role="user", content="Propose a rule."),
    ChatMessage(role="assistant", content="Rule 1"),
    ChatMessage(role="user", content="Vote."),
]


def test_request_shape_is_the_documented_one() -> None:
    server = Server([httpx.Response(200, content=_completed())])
    result = _client(server).get_completion(MESSAGES)
    assert result.text == "hi" and result.error_kind is None
    request = server.requests[0]
    assert str(request.url) == RESPONSES_URL
    assert request.headers["authorization"] == "Bearer tok-1"
    body = json.loads(request.content)
    assert body["store"] is False and body["stream"] is True
    assert body["model"] == "gpt-test"
    assert body["instructions"] == "You are a Nomic player."
    assert [m["role"] for m in body["input"]] == [
        "user",
        "assistant",
        "user",
    ]
    assert not UNSUPPORTED_FIELDS.intersection(body)


def test_output_cap_is_not_sent() -> None:
    server = Server([httpx.Response(200, content=_completed())])
    _client(
        server, call_options=LlmCallOptions(max_output_tokens=50)
    ).get_completion(MESSAGES)
    assert "max_output_tokens" not in json.loads(server.requests[0].content)


def test_no_system_message_omits_instructions() -> None:
    body = build_request_body("m", [ChatMessage(role="user", content="x")])
    assert "instructions" not in body


def test_usage_from_response_completed_feeds_record_and_guard() -> None:
    server = Server([httpx.Response(200, content=_completed())])
    result = _client(server).get_completion(MESSAGES)
    available, i, o = api_clients.observe_token_usage(result, PROVIDER)
    assert (available, i, o) == (True, 11, 7)
    record = api_clients.build_token_usage_record(
        result, MODEL, "propose", 1, "P1"
    )
    assert record.reasoning_tokens == 3
    assert record.request_id == "resp_1"
    assert record.finish_reason == "completed"


def test_missing_usage_is_unavailable_not_zero() -> None:
    server = Server([httpx.Response(200, content=_completed(usage=None))])
    result = _client(server).get_completion(MESSAGES)
    assert api_clients.observe_token_usage(result, PROVIDER) == (
        False,
        None,
        None,
    )


def test_stream_without_completed_is_an_error() -> None:
    body = _sse({"type": "response.output_text.delta", "delta": "x"})
    server = Server([httpx.Response(200, content=body)])
    result = _client(server).get_completion(MESSAGES)
    assert result.text is None and result.error_kind == "api_error"


def test_401_refreshes_once_and_retries() -> None:
    tokens = Tokens()
    server = Server(
        [httpx.Response(401), httpx.Response(200, content=_completed())]
    )
    result = _client(server, tokens).get_completion(MESSAGES)
    assert result.text == "hi" and tokens.refreshes == 1
    assert server.requests[1].headers["authorization"] == "Bearer tok-2"


def test_second_401_gives_up() -> None:
    tokens = Tokens()
    server = Server([httpx.Response(401), httpx.Response(401)])
    result = _client(server, tokens).get_completion(MESSAGES)
    assert result.text is None and tokens.refreshes == 1
    assert len(server.requests) == 2


def test_plan_usage_limit_is_quota() -> None:
    err = {"error": {"code": "subscription_sharing_usage_limit_exceeded"}}
    server = Server([httpx.Response(429, json=err)])
    result = _client(server).get_completion(MESSAGES)
    assert result.error_kind == "quota"


def test_unsupported_capability_is_terminal() -> None:
    err = {"error": {"code": "subscription_sharing_unsupported_capability"}}
    server = Server([httpx.Response(400, json=err)])
    assert _client(server).get_completion(MESSAGES).error_kind == "terminal"


def test_response_failed_event_is_an_error() -> None:
    body = _sse(
        {
            "type": "response.failed",
            "response": {"error": {"code": "server_error"}},
        }
    )
    server = Server([httpx.Response(200, content=body)])
    assert _client(server).get_completion(MESSAGES).text is None


def test_factory_refuses_without_registered_sign_in() -> None:
    api_clients.clear_chatgpt_plan_token_provider()
    with pytest.raises(ValueError, match="ChatGPT sign-in"):
        api_clients.create_api_client(MODEL)


def test_factory_builds_budgeted_client_when_registered() -> None:
    api_clients.register_chatgpt_plan_token_provider(Tokens())
    try:
        guard = UsageBudgetGuard(UsageBudget(max_calls_per_game=1))
        client = api_clients.create_api_client(MODEL, usage_guard=guard)
        assert isinstance(client, api_clients.BudgetedApiClient)
        inner = client._inner
        assert isinstance(inner, OpenAIChatGptPlanApiClient)
        inner._http = httpx.AsyncClient(
            transport=httpx.MockTransport(
                Server([httpx.Response(200, content=_completed())])
            )
        )
        assert client.get_completion(MESSAGES).text == "hi"
        with pytest.raises(UsageBudgetExceeded):
            client.get_completion(MESSAGES)
    finally:
        api_clients.clear_chatgpt_plan_token_provider()


def test_wrong_provider_is_refused() -> None:
    other = MODEL.model_copy(update={"provider": "openai"})
    with pytest.raises(ValueError):
        OpenAIChatGptPlanApiClient(other, Tokens())


def test_response_incomplete_is_not_a_successful_completion() -> None:
    body = _sse(
        {"type": "response.output_text.delta", "delta": "partial proposal"},
        {
            "type": "response.incomplete",
            "response": {
                "id": "resp_1",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 9, "output_tokens": 3},
            },
        },
    )
    server = Server([httpx.Response(200, content=body)])
    result = _client(server).get_completion(MESSAGES)
    assert result.text is None
    assert result.error_kind == "api_error"
    assert api_clients.observe_token_usage(result, PROVIDER) == (True, 9, 3)


def test_stream_error_event_reads_top_level_code() -> None:
    body = _sse(
        {
            "type": "error",
            "code": "subscription_sharing_usage_limit_exceeded",
            "message": "plan limit",
            "param": None,
            "sequence_number": 1,
        }
    )
    server = Server([httpx.Response(200, content=body)])
    result = _client(server).get_completion(MESSAGES)
    assert result.text is None
    assert result.error_kind == "quota"


def test_response_failed_reads_nested_error_code() -> None:
    body = _sse(
        {
            "type": "response.failed",
            "response": {
                "error": {
                    "code": "subscription_sharing_usage_limit_exceeded",
                    "message": "limit",
                }
            },
        }
    )
    server = Server([httpx.Response(200, content=body)])
    assert _client(server).get_completion(MESSAGES).error_kind == "quota"


class _RecordingClient(httpx.AsyncClient):
    def __init__(self, server: Server) -> None:
        super().__init__(
            transport=httpx.MockTransport(server),
            timeout=httpx.Timeout(5.0),
        )
        self.seen: list[object] = []

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        self.seen.append(kwargs.get("timeout", httpx.USE_CLIENT_DEFAULT))
        return super().stream(*args, **kwargs)


def test_unset_per_call_timeout_uses_client_default() -> None:
    server = Server([httpx.Response(200, content=_completed())])
    http = _RecordingClient(server)
    OpenAIChatGptPlanApiClient(
        MODEL, Tokens(), http_client=http
    ).get_completion(MESSAGES)
    assert http.seen == [httpx.USE_CLIENT_DEFAULT]


def test_default_client_has_no_timeout_and_is_shared() -> None:
    first = OpenAIChatGptPlanApiClient(MODEL, Tokens())
    second = OpenAIChatGptPlanApiClient(MODEL, Tokens())
    assert first._http is second._http
    assert first._http.timeout == httpx.Timeout(None)


def test_per_call_timeout_cancels_even_before_a_complete_sse_line() -> None:
    import anyio

    class SlowStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data:"
            await anyio.sleep_forever()
            yield b"never"

        async def aclose(self) -> None:
            self.closed = True

    stream = SlowStream()
    server = Server([httpx.Response(200, stream=stream)])
    result = _client(
        server, call_options=LlmCallOptions(per_call_timeout_seconds=0.05)
    ).get_completion(MESSAGES)
    assert result.text is None and result.error_kind == "timeout"
    assert stream.closed


def test_stream_inside_the_per_call_timeout_succeeds() -> None:
    server = Server([httpx.Response(200, content=_completed())])
    result = _client(
        server,
        call_options=LlmCallOptions(per_call_timeout_seconds=30),
        clock=lambda: 0.0,
    ).get_completion(MESSAGES)
    assert result.text == "hi"
    assert result.error_kind is None


def _budgeted(
    server: Server, budget: UsageBudget
) -> tuple[api_clients.BudgetedApiClient, UsageBudgetGuard, Tokens]:
    tokens = Tokens()
    api_clients.register_chatgpt_plan_token_provider(tokens)
    guard = UsageBudgetGuard(budget)
    client = api_clients.create_api_client(MODEL, usage_guard=guard)
    assert isinstance(client, api_clients.BudgetedApiClient)
    inner = client._inner
    assert isinstance(inner, OpenAIChatGptPlanApiClient)
    inner._http = httpx.AsyncClient(transport=httpx.MockTransport(server))
    return client, guard, tokens


def test_401_retry_is_refused_when_one_call_remains() -> None:
    server = Server(
        [
            httpx.Response(401),
            httpx.Response(200, content=_completed()),
        ]
    )
    try:
        client, guard, tokens = _budgeted(
            server, UsageBudget(max_calls_per_game=1)
        )
        with pytest.raises(UsageBudgetExceeded):
            client.get_completion(MESSAGES)
        assert len(server.requests) == 1
        assert tokens.refreshes == 0
        assert guard.calls == 1
    finally:
        api_clients.clear_chatgpt_plan_token_provider()


def test_401_retry_counts_as_a_second_call_without_tripping_token_cap() -> (
    None
):
    server = Server(
        [
            httpx.Response(401),
            httpx.Response(200, content=_completed()),
            httpx.Response(200, content=_completed()),
        ]
    )
    try:
        client, guard, tokens = _budgeted(
            server,
            UsageBudget(
                max_calls_per_game=4,
                max_total_tokens_per_game=1000,
            ),
        )
        assert client.get_completion(MESSAGES).text == "hi"
        assert tokens.refreshes == 1
        assert len(server.requests) == 2
        assert guard.calls == 2
        assert guard.unavailable_calls == 0
        assert guard.zero_token_calls == 1
        assert guard.known_total_tokens == 18
        assert client.get_completion(MESSAGES).text == "hi"
        assert guard.calls == 3
    finally:
        api_clients.clear_chatgpt_plan_token_provider()


def test_401_retry_restores_as_two_calls_from_the_usage_log(
    tmp_path: Any,
) -> None:
    from src.nomic_engine.players.llm_player import LLMPlayer
    from src.nomic_engine.utils.token_usage_logger import TokenUsageLogger

    log_path = tmp_path / "token_usage.jsonl"
    server = Server(
        [
            httpx.Response(401),
            httpx.Response(200, content=_completed()),
        ]
    )
    try:
        client, guard, _tokens = _budgeted(
            server,
            UsageBudget(
                max_calls_per_game=4,
                max_total_tokens_per_game=1000,
            ),
        )
        result = client.get_completion(MESSAGES)
        assert result.text == "hi"
        assert len(result.prior_attempts) == 1
        assert guard.calls == 2

        player = LLMPlayer.__new__(LLMPlayer)
        player.token_usage_logger = TokenUsageLogger(log_path)
        player.model_config = MODEL
        player._current_move_number = 2
        player.player_name = "Ada"
        player._log_usage(result, "propose")

        assert guard.calls == 2
        restored = UsageBudgetGuard(
            UsageBudget(max_calls_per_game=2),
            log_path=log_path,
        )
        assert restored.calls == 2
        assert restored.zero_token_calls == 1
        assert restored.known_total_tokens == 18
        with pytest.raises(UsageBudgetExceeded):
            restored.before_call()
        rows = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
        ]
        assert [row["input_tokens"] for row in rows] == [0, 11]
        assert [row["output_tokens"] for row in rows] == [0, 7]
        assert rows[0]["usage_available"] is True
        assert rows[0]["player_name"] == "Ada"
        assert rows[0]["call_type"] == "propose"
        assert rows[0]["move_number"] == 2
    finally:
        api_clients.clear_chatgpt_plan_token_provider()


def _retry(
    client: Any,
    log_usage: Any = None,
    max_retries: int = 3,
) -> str:
    return llm_retry_loop(
        history=list(MESSAGES),
        api_client=client,
        parse_fn=lambda text: text,
        max_retries=max_retries,
        retry_template="{validation_error}",
        actor_label="Ada",
        action_description="proposing",
        log_usage=log_usage,
    )


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (403, "subscription_sharing_user_not_eligible"),
        (400, "subscription_sharing_unsupported_capability"),
        (403, "subscription_sharing_route_not_supported"),
        (401, "subscription_sharing_invalid_user"),
        (403, "chatpass_v2_scope_not_authorized"),
        (403, "chatpass_v2_invalid_authorization_context"),
    ],
)
def test_terminal_plan_errors_are_not_retried(status: int, code: str) -> None:
    assert code in TERMINAL_ERROR_CODES
    err = {"error": {"code": code}}
    server = Server([httpx.Response(status, json=err)])
    with pytest.raises(ProviderStopped, match="retry cannot fix"):
        _retry(_client(server))
    assert len(server.requests) == 1


def test_refreshed_token_rejected_again_is_not_retried() -> None:
    tokens = Tokens()
    server = Server([httpx.Response(401)] * 6)
    with pytest.raises(ProviderStopped, match="retry cannot fix"):
        _retry(_client(server, tokens))
    assert len(server.requests) == 2 and tokens.refreshes == 1


def test_temporary_503_is_still_retried_within_the_limit() -> None:
    err = {"error": {"code": "subscription_sharing_usage_unavailable"}}
    server = Server(
        [
            httpx.Response(503, json=err),
            httpx.Response(503, json={"detail": "direct routing off"}),
            httpx.Response(200, content=_completed()),
        ]
    )
    assert _retry(_client(server)) == "hi"
    assert len(server.requests) == 3


def test_admission_detail_body_keeps_diagnostics() -> None:
    response = httpx.Response(
        403,
        json={"detail": "region unavailable"},
        headers={"x-request-id": "req_abc"},
    )
    error = _error_from(response)
    assert error.status_code == 403 and error.code is None
    assert error.body_shape == "detail"
    assert error.request_id == "req_abc"
    assert error.terminal is True
    text = str(error)
    assert "HTTP 403" in text and "region unavailable" not in text
    assert "request_id=req_abc" in text and "body=detail" in text


def test_structured_error_keeps_code_param_and_message() -> None:
    response = httpx.Response(
        400,
        json={
            "error": {
                "code": "subscription_sharing_unsupported_capability",
                "param": "tools",
                "message": "tools are not supported",
            }
        },
        headers={"x-request-id": "req_def"},
    )
    error = _error_from(response)
    assert error.body_shape == "error_object"
    assert error.param == "tools"
    assert "param=tools" in str(error) and "request_id=req_def" in str(error)
    assert "tools are not supported" not in str(error)


def test_non_json_and_empty_bodies_are_described() -> None:
    html = _error_from(
        httpx.Response(502, content=b"<html>bad gateway</html>")
    )
    assert html.body_shape == "non_json" and html.terminal is False
    assert "bad gateway" not in str(html)
    empty = _error_from(httpx.Response(503))
    assert empty.body_shape == "empty" and empty.terminal is False
    long = _error_from(httpx.Response(503, json={"detail": "x" * 5000}))
    assert "xxxxx" not in str(long)


def test_cap_refusal_after_401_logs_the_rejected_attempt(
    tmp_path: Any,
) -> None:
    """The 401 row is written even when the cap refuses the retry."""
    from src.nomic_engine.players.llm_player import LLMPlayer
    from src.nomic_engine.utils.token_usage_logger import TokenUsageLogger

    log_path = tmp_path / "token_usage.jsonl"
    server = Server(
        [httpx.Response(401), httpx.Response(200, content=_completed())]
    )
    try:
        client, guard, tokens = _budgeted(
            server, UsageBudget(max_calls_per_game=1)
        )
        player = LLMPlayer.__new__(LLMPlayer)
        player.token_usage_logger = TokenUsageLogger(log_path)
        player.model_config = MODEL
        player._current_move_number = 3
        player.player_name = "Ada"
        with pytest.raises(UsageBudgetExceeded) as raised:
            _retry(
                client,
                log_usage=lambda r: player._log_usage(r, "propose"),
            )
        assert len(raised.value.prior_attempts) == 1
        assert len(server.requests) == 1 and tokens.refreshes == 0
        assert guard.calls == 1
        rows = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 1
        assert rows[0]["input_tokens"] == 0 and rows[0]["output_tokens"] == 0
        assert rows[0]["call_type"] == "propose"
        restored = UsageBudgetGuard(
            UsageBudget(max_calls_per_game=1), log_path=log_path
        )
        assert restored.calls == 1
        with pytest.raises(UsageBudgetExceeded):
            restored.before_call()
    finally:
        api_clients.clear_chatgpt_plan_token_provider()


def test_refreshed_401_keeps_code_and_request_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    err = {
        "error": {
            "code": "subscription_sharing_invalid_user",
            "message": "subscriber context invalid",
        }
    }
    tokens = Tokens()
    server = Server(
        [
            httpx.Response(401),
            httpx.Response(401, json=err, headers={"x-request-id": "req_9"}),
        ]
    )
    with caplog.at_level("ERROR"):
        result = _client(server, tokens).get_completion(MESSAGES)
    assert result.text is None and result.error_kind == "terminal"
    assert tokens.refreshes == 1 and len(server.requests) == 2
    logged = caplog.text
    assert "subscription_sharing_invalid_user" in logged
    assert "request_id=req_9" in logged
    assert "Run the login command again" in logged
    assert "tok-" not in logged


def test_refreshed_bare_401_is_unauthorized_and_terminal() -> None:
    from src.nomic_engine.llm.chatgpt_plan_client import _refreshed_401_error

    error = _refreshed_401_error(httpx.Response(401))
    assert error.code == "unauthorized" and error.terminal is True
    assert error.body_shape == "empty"


@pytest.mark.parametrize(
    "stage, expected", [("access_token", 0), ("force_refresh", 1)]
)
def test_auth_failure_counts_only_sent_responses(
    stage: str,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    from src.nomic_engine.utils.token_usage_logger import TokenUsageLogger

    server = Server([httpx.Response(401)])
    budget = UsageBudget(max_calls_per_game=2, max_total_tokens_per_game=100)
    client, guard, tokens = _budgeted(server, budget)

    def unavailable(*_args: object) -> str:
        raise ConnectionError("auth unavailable")

    monkeypatch.setattr(tokens, stage, unavailable)
    try:
        result = client.get_completion(MESSAGES)
        assert result.error_kind == "api_error"
        path = tmp_path / "usage.jsonl"
        api_clients.log_token_usage(
            TokenUsageLogger(path), result, MODEL, "vote", 1, "Ada"
        )
        restored = UsageBudgetGuard(budget, log_path=path)
        assert (
            len(server.requests) == guard.calls == restored.calls == expected
        )
        assert guard.zero_token_calls == restored.zero_token_calls == expected
        guard.before_call()
        restored.before_call()
    finally:
        api_clients.clear_chatgpt_plan_token_provider()


@pytest.mark.parametrize("kind", ["error", "response.failed"])
@pytest.mark.parametrize(
    "code",
    [
        "subscription_sharing_unsupported_capability",
        "subscription_sharing_usage_limit_exceeded",
    ],
)
def test_stream_refusal_stops_game(kind: str, code: str) -> None:
    error = {"code": code, "message": "refusal"}
    event = (
        dict(type=kind, **error)
        if kind == "error"
        else {"type": kind, "response": {"error": error}}
    )
    server = Server([httpx.Response(200, content=_sse(event))])
    with pytest.raises(ProviderStopped):
        _retry(_client(server))
    assert len(server.requests) == 1


def test_malformed_frame_cannot_turn_partial_text_into_a_move() -> None:
    body = b"data: not-json\n\n" + _completed(text="valid-looking suffix")
    result = _client(
        Server([httpx.Response(200, content=body)])
    ).get_completion(MESSAGES)
    assert result.text is None and result.error_kind == "api_error"


def test_failed_response_with_known_usage_can_retry_inside_budget() -> None:
    server = Server(
        [
            httpx.Response(
                200,
                content=_sse(
                    {
                        "type": "response.failed",
                        "response": {
                            "id": "resp_failed-1",
                            "error": {"code": "server_error"},
                            "usage": {"input_tokens": 2, "output_tokens": 1},
                        },
                    }
                ),
            ),
            httpx.Response(200, content=_completed()),
        ]
    )
    client, guard, _tokens = _budgeted(
        server, UsageBudget(max_total_tokens_per_game=50)
    )
    try:
        result = client.get_completion(MESSAGES)
        assert result.text is None and result.error_kind == "api_error"
        assert result.raw_response.id == "resp_failed-1"
        assert result.raw_response.status == "failed"
        assert guard.known_total_tokens == 3 and guard.unavailable_calls == 0
        assert client.get_completion(MESSAGES).text == "hi"
        assert guard.known_total_tokens == 21 and guard.calls == 2
    finally:
        api_clients.clear_chatgpt_plan_token_provider()


@pytest.mark.parametrize(
    "shape", ["raw", "detail", "structured", "error", "failed"]
)
def test_untrusted_diagnostics_never_reach_game_logs(
    shape: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "private-sentinel"
    fields = {"message": secret, "code": secret, "param": secret}
    if shape in ("error", "failed"):
        event = (
            {"type": "error", **fields}
            if shape == "error"
            else {"type": "response.failed", "response": {"error": fields}}
        )
        response = httpx.Response(200, content=_sse(event))
    elif shape == "raw":
        response = httpx.Response(503, content=secret.encode())
    else:
        data = {"detail": secret} if shape == "detail" else {"error": fields}
        response = httpx.Response(
            403, json=data, headers={"x-request-id": secret}
        )
    result = _client(Server([response])).get_completion(MESSAGES)
    assert result.text is None and secret not in caplog.text
    assert secret not in str(result.stop_reason)


@pytest.mark.parametrize("status", ["completed", "failed", "incomplete"])
@pytest.mark.parametrize(
    "rid, expected",
    [
        ("resp_ab123", "resp_ab123"),
        ("private-sentinel", None),
        ("resp_" + "x" * 129, None),
        ("resp_token with spaces", None),
    ],
)
def test_usage_journal_only_records_bounded_response_ids(
    tmp_path: Path, status: str, rid: str, expected: str | None
) -> None:
    from src.nomic_engine.utils.token_usage_logger import TokenUsageLogger

    event = {
        "type": f"response.{status}",
        "response": {"id": rid, "status": status},
    }
    server = Server([httpx.Response(200, content=_sse(event))])
    result = _client(server).get_completion(MESSAGES)
    path = tmp_path / "token_usage.jsonl"
    api_clients.log_token_usage(
        TokenUsageLogger(path), result, MODEL, "vote", 1, "Ada"
    )
    saved = path.read_text()
    assert json.loads(saved)["request_id"] == expected
    if expected is None:
        assert rid not in saved


def test_first_generic_unauthorized_allows_one_refresh() -> None:
    tokens = Tokens()
    generic = {"error": {"code": "unauthorized"}}
    server = Server(
        [
            httpx.Response(401, json=generic),
            httpx.Response(200, content=_completed()),
        ]
    )
    assert _client(server, tokens).get_completion(MESSAGES).text == "hi"
    assert tokens.refreshes == 1 and len(server.requests) == 2


def test_expired_deadline_prevents_resend_after_refresh() -> None:
    now = [0.0]

    class SlowRefresh(Tokens):
        def force_refresh(self, rejected_token: str) -> str:
            now[0] += 10
            return super().force_refresh(rejected_token)

    server = Server([httpx.Response(401)])
    client = _client(
        server,
        SlowRefresh(),
        clock=lambda: now[0],
        call_options=LlmCallOptions(per_call_timeout_seconds=5),
    )
    result = client.get_completion(MESSAGES)
    assert result.error_kind == "timeout"
    assert not result.provider_call_sent
    assert len(result.prior_attempts) == len(server.requests) == 1
