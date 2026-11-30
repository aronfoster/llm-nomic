"""Offline tests for the ChatGPT-plan Responses client (MockTransport)."""

from __future__ import annotations

import json
from typing import Any, Iterator

import httpx
import pytest

from src.nomic_engine.data_models import (
    ChatMessage,
    ModelDefinition,
    UsageBudget,
)
from src.nomic_engine.llm import api_clients
from src.nomic_engine.llm.chatgpt_plan_client import (
    PROVIDER,
    RESPONSES_URL,
    UNSUPPORTED_FIELDS,
    OpenAIChatGptPlanApiClient,
    build_request_body,
)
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
        http_client=httpx.Client(transport=httpx.MockTransport(server)),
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


def test_unsupported_capability_is_api_error() -> None:
    err = {"error": {"code": "subscription_sharing_unsupported_capability"}}
    server = Server([httpx.Response(400, json=err)])
    assert _client(server).get_completion(MESSAGES).error_kind == "api_error"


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
        inner._http = httpx.Client(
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
            },
        },
    )
    server = Server([httpx.Response(200, content=body)])
    result = _client(server).get_completion(MESSAGES)
    assert result.text is None
    assert result.error_kind == "api_error"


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


class _RecordingClient(httpx.Client):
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


class _Clock:
    """``early`` for the first ``keep`` reads, then ``late``."""

    def __init__(self, keep: int, early: float, late: float) -> None:
        self._keep = keep
        self._early = early
        self._late = late

    def __call__(self) -> float:
        if self._keep > 0:
            self._keep -= 1
            return self._early
        return self._late


def test_per_call_timeout_is_wall_clock_across_sse_lines() -> None:
    server = Server([httpx.Response(200, content=_completed())])
    http = _RecordingClient(server)
    # start, then the deadline sample, then the first SSE line is late.
    result = OpenAIChatGptPlanApiClient(
        MODEL,
        Tokens(),
        call_options=LlmCallOptions(per_call_timeout_seconds=30),
        http_client=http,
        clock=_Clock(keep=2, early=0.0, late=50.0),
    ).get_completion(MESSAGES)
    assert result.text is None
    assert result.error_kind == "timeout"
    assert http.seen == [30]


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
    inner._http = httpx.Client(transport=httpx.MockTransport(server))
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
