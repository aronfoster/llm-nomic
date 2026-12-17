"""Mock tests for the fail-closed usage budget and usage report.

No test in this module calls a live model or the network. Provider SDKs
are patched.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import anthropic.types
import pytest
import yaml
from google.genai import types as google_types
from openai import OpenAIError
from pydantic import ValidationError

from src.nomic_engine.core.game_manager import GameManager
from src.nomic_engine.data_models import (
    ChatMessage,
    CompletionResult,
    GameConfig,
    GameState,
    JudgeType,
    ModelDefinition,
    ModelLibrary,
    PlayerConfig,
    Rule,
    RuleStatus,
    UsageBudget,
    WithdrawalPolicy,
)
from src.nomic_engine.llm.api_clients import (
    AnthropicApiClient,
    BudgetedApiClient,
    GoogleApiClient,
    OpenAICompatibleApiClient,
    build_token_usage_record,
    observe_token_usage,
)
from src.nomic_engine.llm.retry_helper import llm_retry_loop
from src.nomic_engine.main import instantiate_judge, instantiate_players
from src.nomic_engine.usage_budget import (
    UsageBudgetExceeded,
    UsageBudgetGuard,
    format_usage_report,
    summarize_token_usage_log,
)
from src.nomic_engine.utils.token_usage_logger import TokenUsageLogger

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CHEAP_CONFIG = _REPO_ROOT / "docs" / "examples" / "cheap-test" / "config.yml"


def _message() -> list[ChatMessage]:
    return [ChatMessage(role="user", content="hello")]


def _openai_model(model_id: str = "gpt-5-mini") -> ModelDefinition:
    return ModelDefinition(
        id=model_id,
        provider="openai",
        api_model_id=model_id,
        env_key_name="OPENAI_API_KEY",
    )


class _QuotaError(OpenAIError):
    """429-shaped error that does not touch the network."""

    status_code = 429


class _TimeoutError(OpenAIError):
    """Timeout-shaped error that does not touch the network."""


def _write_game_dir(game_dir: Path, config: dict[str, object]) -> None:
    (game_dir / "config.yml").write_text(
        yaml.safe_dump(config), encoding="utf-8"
    )
    state = GameState(
        scores={"Ada": 0},
        current_player_name="Ada",
        move_number=1,
        turn_order=["Ada"],
        next_proposal_id=301,
    )
    (game_dir / "game_state.json").write_text(
        state.model_dump_json(), encoding="utf-8"
    )
    rule = Rule(
        rule_id="101",
        text="Follow the rules.",
        status=RuleStatus.IMMUTABLE,
    )
    (game_dir / "rules.jsonl").write_text(
        rule.model_dump_json() + "\n", encoding="utf-8"
    )


def test_default_budget_is_unlimited() -> None:
    """Unset budget fields keep the historical unlimited behavior."""
    config = GameConfig(players=[PlayerConfig(name="Ada", model_id="human")])
    assert config.budget.max_calls_per_game is None
    assert config.budget.max_total_tokens_per_game is None
    assert config.budget.max_wall_seconds is None
    assert config.budget.per_call_timeout_seconds is None
    assert config.budget.max_output_tokens is None

    guard = UsageBudgetGuard(config.budget)
    for _ in range(5):
        guard.before_call()
        guard.after_call(
            usage_available=True,
            input_tokens=999_999,
            output_tokens=999_999,
        )
    assert guard.calls == 5


def test_budget_typo_fails_to_load() -> None:
    """A misspelled budget key is an error, not an unlimited game."""
    with pytest.raises(ValidationError) as direct:
        UsageBudget.model_validate({"max_call_per_game": 5})
    assert "max_call_per_game" in str(direct.value)
    assert "Extra inputs are not permitted" in str(direct.value)

    with pytest.raises(ValidationError) as loaded:
        GameConfig.model_validate(
            {
                "players": [{"name": "Ada", "model_id": "human"}],
                "budget": {"max_tokens_per_game": 100},
            }
        )
    assert "max_tokens_per_game" in str(loaded.value)

    # GameConfig itself still ignores unknown keys.
    config = GameConfig.model_validate(
        {
            "players": [{"name": "Ada", "model_id": "human"}],
            "not_a_real_field": True,
        }
    )
    assert config.budget.max_calls_per_game is None


def test_budget_rejects_non_positive_limits() -> None:
    with pytest.raises(ValidationError):
        UsageBudget(max_calls_per_game=0)
    with pytest.raises(ValidationError):
        UsageBudget(per_call_timeout_seconds=0)
    with pytest.raises(ValidationError):
        UsageBudget(max_output_tokens=-1)


def test_guard_stops_before_call_when_call_cap_is_reached() -> None:
    inner = MagicMock()
    guard = UsageBudgetGuard(UsageBudget(max_calls_per_game=1))
    client = BudgetedApiClient(inner, guard, "openai")
    inner.get_completion.return_value = CompletionResult(
        text="ok", raw_response=None, client_latency_ms=1
    )

    client.get_completion(_message())
    with pytest.raises(UsageBudgetExceeded) as exc_info:
        client.get_completion(_message())

    assert inner.get_completion.call_count == 1
    assert exc_info.value.limit_name == "max_calls_per_game"
    assert "Refusing the next provider call" in str(exc_info.value)


def test_retries_count_toward_max_calls() -> None:
    """Each retry is a provider call. The next one is not sent."""
    inner = MagicMock()
    inner.get_completion.return_value = CompletionResult(
        text=None,
        raw_response=None,
        client_latency_ms=1,
        error_kind="api_error",
    )
    guard = UsageBudgetGuard(UsageBudget(max_calls_per_game=2))
    client = BudgetedApiClient(inner, guard, "openai")

    with pytest.raises(UsageBudgetExceeded) as exc_info:
        llm_retry_loop(
            history=_message(),
            api_client=client,
            parse_fn=lambda text: text,
            max_retries=5,
            retry_template="retry {validation_error}",
            actor_label="Ada",
            action_description="thinking",
        )

    assert inner.get_completion.call_count == 2
    assert guard.calls == 2
    assert exc_info.value.limit_name == "max_calls_per_game"


def test_missing_usage_stops_token_capped_retry() -> None:
    """Unavailable usage is not zero, so the retry is not sent."""
    inner = MagicMock()
    inner.get_completion.return_value = CompletionResult(
        text=None,
        raw_response=None,
        client_latency_ms=4,
        error_kind="timeout",
    )
    guard = UsageBudgetGuard(UsageBudget(max_total_tokens_per_game=1000))
    client = BudgetedApiClient(inner, guard, "openai")

    with pytest.raises(UsageBudgetExceeded) as exc_info:
        llm_retry_loop(
            history=_message(),
            api_client=client,
            parse_fn=lambda text: text,
            max_retries=4,
            retry_template="retry {validation_error}",
            actor_label="Ada",
            action_description="thinking",
        )

    assert inner.get_completion.call_count == 1
    message = str(exc_info.value)
    assert "unavailable" in message
    assert "not zero" in message
    assert guard.unavailable_calls == 1
    assert guard.known_total_tokens == 0


def test_missing_usage_is_reported_separately_from_zero(
    tmp_path: Path,
) -> None:
    raw_zero = MagicMock()
    raw_zero.usage.prompt_tokens = 0
    raw_zero.usage.completion_tokens = 0
    raw_zero.choices = [MagicMock(finish_reason="stop")]
    zero_result = CompletionResult(
        text="ok", raw_response=raw_zero, client_latency_ms=2
    )
    missing_result = CompletionResult(
        text=None, raw_response=None, client_latency_ms=3, error_kind="quota"
    )
    model = _openai_model()
    log_path = tmp_path / "token_usage.jsonl"
    usage_logger = TokenUsageLogger(log_path)
    usage_logger.log(
        build_token_usage_record(
            result=zero_result,
            model_config=model,
            call_type="propose",
            move_number=1,
            player_name="Ada",
        )
    )
    usage_logger.log(
        build_token_usage_record(
            result=missing_result,
            model_config=model,
            call_type="propose",
            move_number=1,
            player_name="Ada",
        )
    )

    _per_turn, game = summarize_token_usage_log(log_path)
    assert game.calls == 2
    assert game.calls_with_zero_tokens == 1
    assert game.calls_with_unavailable_usage == 1
    assert game.input_tokens == 0
    assert game.output_tokens == 0
    assert game.calls_quota == 1
    report = format_usage_report(log_path)
    assert "calls_with_unavailable_usage: 1" in report
    assert "calls_with_zero_tokens: 1" in report
    assert "Unavailable usage is not counted as zero." in report
    assert "not a precise token cap" in report

    inner = MagicMock()
    inner.get_completion.return_value = missing_result
    guard = UsageBudgetGuard(
        UsageBudget(max_total_tokens_per_game=500),
        log_path=log_path,
    )
    client = BudgetedApiClient(inner, guard, "openai")
    with pytest.raises(UsageBudgetExceeded):
        client.get_completion(_message())
    inner.get_completion.assert_not_called()


def test_explicit_zero_usage_does_not_stop_a_token_capped_game() -> None:
    raw = MagicMock()
    raw.usage.prompt_tokens = 0
    raw.usage.completion_tokens = 0
    raw.choices = []
    inner = MagicMock()
    inner.get_completion.return_value = CompletionResult(
        text="ok", raw_response=raw, client_latency_ms=1
    )
    guard = UsageBudgetGuard(UsageBudget(max_total_tokens_per_game=10))
    client = BudgetedApiClient(inner, guard, "openai")

    client.get_completion(_message())
    client.get_completion(_message())

    assert inner.get_completion.call_count == 2
    assert guard.zero_token_calls == 2
    assert guard.unavailable_calls == 0


def test_token_cap_allows_overshoot_then_stops() -> None:
    raw = MagicMock()
    raw.usage.prompt_tokens = 80
    raw.usage.completion_tokens = 50
    raw.choices = []
    inner = MagicMock()
    inner.get_completion.return_value = CompletionResult(
        text="ok", raw_response=raw, client_latency_ms=1
    )
    guard = UsageBudgetGuard(UsageBudget(max_total_tokens_per_game=100))
    client = BudgetedApiClient(inner, guard, "openai")

    client.get_completion(_message())
    with pytest.raises(UsageBudgetExceeded) as exc_info:
        client.get_completion(_message())

    assert inner.get_completion.call_count == 1
    assert guard.known_total_tokens == 130
    assert "overshoot" in str(exc_info.value)
    assert "not a precise" in str(exc_info.value)


def test_wall_clock_stops_before_the_call() -> None:
    now = {"t": 0.0}
    guard = UsageBudgetGuard(
        UsageBudget(max_wall_seconds=5),
        clock=lambda: now["t"],
    )
    inner = MagicMock()
    client = BudgetedApiClient(inner, guard, "openai")
    now["t"] = 5.0

    with pytest.raises(UsageBudgetExceeded) as exc_info:
        client.get_completion(_message())

    inner.get_completion.assert_not_called()
    assert exc_info.value.limit_name == "max_wall_seconds"


def test_restart_restores_call_cap_from_the_log(tmp_path: Path) -> None:
    log_path = tmp_path / "token_usage.jsonl"
    line = json.dumps(
        {
            "move_number": 2,
            "usage_available": True,
            "input_tokens": 3,
            "output_tokens": 4,
        }
    )
    log_path.write_text(line + "\n" + line + "\n", encoding="utf-8")
    guard = UsageBudgetGuard(
        UsageBudget(max_calls_per_game=2),
        log_path=log_path,
    )
    inner = MagicMock()
    client = BudgetedApiClient(inner, guard, "openai")

    with pytest.raises(UsageBudgetExceeded):
        client.get_completion(_message())

    inner.get_completion.assert_not_called()
    assert guard.known_total_tokens == 14


def test_loaded_game_attaches_guard_from_config_and_log(
    tmp_path: Path,
) -> None:
    _write_game_dir(
        tmp_path,
        {
            "players": [{"name": "Ada", "model_id": "human"}],
            "budget": {"max_total_tokens_per_game": 50},
        },
    )
    log_path = tmp_path / "token_usage.jsonl"
    log_path.write_text(
        json.dumps(
            {
                "move_number": 1,
                "usage_available": False,
                "input_tokens": None,
                "output_tokens": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    manager = GameManager(tmp_path)
    manager.load_game()

    assert manager.usage_guard is not None
    assert manager.usage_guard.calls == 1
    with pytest.raises(UsageBudgetExceeded) as exc_info:
        manager.usage_guard.before_call()
    assert "unavailable" in str(exc_info.value)


def test_report_lists_turns_and_truncated_calls(tmp_path: Path) -> None:
    log_path = tmp_path / "token_usage.jsonl"
    rows = [
        {
            "move_number": 2,
            "usage_available": True,
            "input_tokens": 10,
            "output_tokens": 5,
            "finish_reason": "length",
            "error_kind": None,
        },
        {
            "move_number": 1,
            "usage_available": True,
            "input_tokens": 1,
            "output_tokens": 1,
            "finish_reason": "stop",
        },
    ]
    log_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    per_turn, game = summarize_token_usage_log(log_path)
    assert game.total_tokens == 17
    assert game.calls_truncated == 1
    assert sorted(per_turn) == [1, 2]
    report = format_usage_report(log_path)
    assert "move 1:" in report
    assert "move 2:" in report
    assert report.index("move 1:") < report.index("move 2:")


def test_partial_output_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    raw = MagicMock()
    raw.usage.input_tokens = 4
    raw.usage.output_tokens = 1024
    raw.usage.cache_creation_input_tokens = None
    raw.usage.cache_read_input_tokens = None
    raw.stop_reason = "max_tokens"
    result = CompletionResult(
        text="partial", raw_response=raw, client_latency_ms=1
    )
    with caplog.at_level("WARNING"):
        record = build_token_usage_record(
            result=result,
            model_config=ModelDefinition(
                id="claude",
                provider="anthropic",
                api_model_id="claude",
                env_key_name=None,
            ),
            call_type="propose",
            move_number=1,
            player_name="Ada",
        )
    assert record.usage_available is True
    assert record.finish_reason == "max_tokens"
    assert "Partial output" in caplog.text


def test_openai_length_with_empty_content_retries_and_is_not_success(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Empty finish_reason=length is a counted retry, not a success.

    gpt-5-mini can spend max_completion_tokens on hidden reasoning and
    return no visible text. That attempt must be logged and retried
    inside the normal retry bound.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def _http(
        content: str, finish_reason: str, output_tokens: int
    ) -> MagicMock:
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = content
        response.choices[0].finish_reason = finish_reason
        response.usage.prompt_tokens = 30
        response.usage.completion_tokens = output_tokens
        response.id = "req-test"
        http = MagicMock()
        http.parse.return_value = response
        http.headers = {}
        return http

    mock_sdk = MagicMock()
    mock_sdk.chat.completions.with_raw_response.create.side_effect = [
        _http("", "length", 1024),
        _http('{"ok": true}', "stop", 12),
    ]
    parsed: list[str] = []

    def parse_fn(text: str) -> dict[str, bool]:
        parsed.append(text)
        if text == '{"ok": true}':
            return {"ok": True}
        raise ValueError(text)

    model = _openai_model("gpt-5-mini")
    with patch(
        "src.nomic_engine.llm.api_clients.OpenAI", return_value=mock_sdk
    ):
        inner = OpenAICompatibleApiClient(model)
        guard = UsageBudgetGuard(UsageBudget(max_calls_per_game=5))
        client = BudgetedApiClient(inner, guard, "openai")
        with caplog.at_level("WARNING"):
            result = llm_retry_loop(
                history=_message(),
                api_client=client,
                parse_fn=parse_fn,
                max_retries=2,
                retry_template="retry {validation_error}",
                actor_label="Ada",
                action_description="thinking",
                log_usage=lambda completion: build_token_usage_record(
                    result=completion,
                    model_config=model,
                    call_type="propose",
                    move_number=1,
                    player_name="Ada",
                ),
            )

    assert result == {"ok": True}
    assert parsed == ['{"ok": true}']
    create = mock_sdk.chat.completions.with_raw_response.create
    assert create.call_count == 2
    assert guard.calls == 2
    assert "Partial output" in caplog.text
    assert "empty content" in caplog.text
    assert "Not treating this as success" in caplog.text


def test_google_empty_max_tokens_is_partial_not_the_string_none(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Gemini MAX_TOKENS with no parts must not become the text 'None'."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    empty = MagicMock()
    empty.text = None
    empty.candidates = [MagicMock(finish_reason="MAX_TOKENS")]
    visible = MagicMock()
    visible.text = '{"ok": true}'
    visible.candidates = [MagicMock(finish_reason="STOP")]
    parsed: list[str] = []

    def parse_fn(text: str) -> dict[str, bool]:
        parsed.append(text)
        if text == '{"ok": true}':
            return {"ok": True}
        raise ValueError(text)

    model = ModelDefinition(
        id="gemini",
        provider="google",
        api_model_id="gemini-2.5-flash",
        env_key_name="GOOGLE_API_KEY",
    )
    with patch("src.nomic_engine.llm.api_clients.genai.Client") as mock_cls:
        sdk = MagicMock()
        sdk.models.generate_content.side_effect = [empty, visible]
        mock_cls.return_value = sdk
        inner = GoogleApiClient(model)
        direct = inner.get_completion(_message())
        assert direct.text is None
        sdk.models.generate_content.side_effect = [empty, visible]
        guard = UsageBudgetGuard(UsageBudget(max_calls_per_game=5))
        client = BudgetedApiClient(inner, guard, "google")
        with caplog.at_level("WARNING"):
            result = llm_retry_loop(
                history=_message(),
                api_client=client,
                parse_fn=parse_fn,
                max_retries=2,
                retry_template="retry {validation_error}",
                actor_label="Judge",
                action_description="judging",
                log_usage=lambda completion: build_token_usage_record(
                    result=completion,
                    model_config=model,
                    call_type="judge_veto",
                    move_number=1,
                    player_name="Judge",
                ),
            )

    assert result == {"ok": True}
    assert parsed == ['{"ok": true}']
    assert "None" not in parsed
    assert guard.calls == 2
    assert "partial output" in caplog.text.lower()
    assert "empty content" in caplog.text


def test_provider_none_text_is_not_stringified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """None completion text stays None for every provider client."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

    openai_response = MagicMock()
    openai_response.choices = [MagicMock()]
    openai_response.choices[0].message.content = None
    openai_http = MagicMock()
    openai_http.parse.return_value = openai_response
    for model in (
        _openai_model("gpt-5-mini"),
        ModelDefinition(
            id="grok",
            provider="xai",
            api_model_id="grok-4",
            env_key_name="XAI_API_KEY",
        ),
        ModelDefinition(
            id="llama",
            provider="local",
            api_model_id="http://localhost:11434/v1",
            env_key_name=None,
        ),
    ):
        with patch("src.nomic_engine.llm.api_clients.OpenAI") as mock_openai:
            sdk = MagicMock()
            sdk.chat.completions.with_raw_response.create.return_value = (
                openai_http
            )
            mock_openai.return_value = sdk
            result = OpenAICompatibleApiClient(model).get_completion(
                _message()
            )
        assert result.text is None

    block = MagicMock()
    block.text = None
    anthropic_response = MagicMock()
    anthropic_response.content = [block]
    anthropic_http = MagicMock()
    anthropic_http.parse.return_value = anthropic_response
    with patch(
        "src.nomic_engine.llm.api_clients.anthropic.Anthropic"
    ) as mock_anthropic:
        sdk = MagicMock()
        sdk.messages.with_raw_response.create.return_value = anthropic_http
        mock_anthropic.return_value = sdk
        result = AnthropicApiClient(
            ModelDefinition(
                id="claude",
                provider="anthropic",
                api_model_id="claude",
                env_key_name="ANTHROPIC_API_KEY",
            )
        ).get_completion(_message())
    assert result.text is None

    google_response = MagicMock()
    google_response.text = None
    with patch("src.nomic_engine.llm.api_clients.genai.Client") as mock_google:
        sdk = MagicMock()
        sdk.models.generate_content.return_value = google_response
        mock_google.return_value = sdk
        result = GoogleApiClient(
            ModelDefinition(
                id="gemini",
                provider="google",
                api_model_id="gemini-2.5-flash",
                env_key_name="GOOGLE_API_KEY",
            )
        ).get_completion(_message())
    assert result.text is None


def test_quota_error_is_named_and_counts_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    model = _openai_model()
    with (
        patch("src.nomic_engine.llm.api_clients.OpenAI") as mock_openai,
        patch(
            "src.nomic_engine.llm.api_clients.anthropic.Anthropic"
        ) as mock_anthropic,
        patch("src.nomic_engine.llm.api_clients.genai.Client") as mock_google,
    ):
        mock_client = MagicMock()
        mock_client.chat.completions.with_raw_response.create.side_effect = (
            _QuotaError("limited")
        )
        mock_openai.return_value = mock_client
        inner = OpenAICompatibleApiClient(model)
        guard = UsageBudgetGuard(UsageBudget(max_calls_per_game=2))
        wrapped = BudgetedApiClient(inner, guard, "openai")
        with caplog.at_level("ERROR"):
            result = wrapped.get_completion(_message())

    assert result.text is None
    assert result.error_kind == "quota"
    assert guard.calls == 1
    assert guard.unavailable_calls == 1
    assert "no fallback provider" in caplog.text
    assert "quota" in caplog.text.lower()
    mock_anthropic.assert_not_called()
    mock_google.assert_not_called()
    mock_client.chat.completions.with_raw_response.create.assert_called_once()


def test_timeout_error_is_named(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with patch("src.nomic_engine.llm.api_clients.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.with_raw_response.create.side_effect = (
            _TimeoutError("timed out")
        )
        mock_openai.return_value = mock_client
        client = OpenAICompatibleApiClient(_openai_model())
        with caplog.at_level("ERROR"):
            result = client.get_completion(_message())
    assert result.error_kind == "timeout"
    assert "timed out" in caplog.text
    assert "no fallback provider" in caplog.text


def _patch_openai_completion() -> MagicMock:
    """Return a mocked OpenAI SDK whose chat call yields a short completion."""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "ok"
    mock_http = MagicMock()
    mock_http.parse.return_value = mock_response
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.with_raw_response.create.return_value = mock_http
    return mock_sdk


def test_openai_gpt5_receives_timeout_and_max_completion_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from src.nomic_engine.usage_budget import LlmCallOptions

    model = _openai_model("gpt-5-mini")
    mock_sdk = _patch_openai_completion()
    with patch(
        "src.nomic_engine.llm.api_clients.OpenAI", return_value=mock_sdk
    ):
        client = OpenAICompatibleApiClient(
            model,
            call_options=LlmCallOptions(
                per_call_timeout_seconds=60,
                max_output_tokens=1024,
            ),
        )
        client.get_completion(_message())
    kwargs = (
        mock_sdk.chat.completions.with_raw_response.create.call_args.kwargs
    )
    assert kwargs["timeout"] == 60
    assert kwargs["max_completion_tokens"] == 1024
    assert "max_tokens" not in kwargs


def test_older_openai_and_xai_and_ollama_use_max_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    from src.nomic_engine.usage_budget import LlmCallOptions

    options = LlmCallOptions(
        per_call_timeout_seconds=15,
        max_output_tokens=256,
    )
    cases = [
        _openai_model("gpt-4o"),
        ModelDefinition(
            id="grok",
            provider="xai",
            api_model_id="grok-4-1-fast-reasoning",
            env_key_name="XAI_API_KEY",
        ),
        ModelDefinition(
            id="llama2",
            provider="local",
            api_model_id="http://localhost:11434/v1",
            env_key_name=None,
        ),
    ]
    for model in cases:
        mock_sdk = _patch_openai_completion()
        with patch(
            "src.nomic_engine.llm.api_clients.OpenAI", return_value=mock_sdk
        ):
            client = OpenAICompatibleApiClient(model, call_options=options)
            client.get_completion(_message())
        kwargs = (
            mock_sdk.chat.completions.with_raw_response.create.call_args.kwargs
        )
        assert kwargs["timeout"] == 15
        assert kwargs["max_tokens"] == 256
        assert "max_completion_tokens" not in kwargs


def test_anthropic_keeps_8192_until_output_cap_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from src.nomic_engine.usage_budget import LlmCallOptions

    model = ModelDefinition(
        id="claude",
        provider="anthropic",
        api_model_id="claude-sonnet-4-5",
        env_key_name="ANTHROPIC_API_KEY",
    )
    text_block = MagicMock()
    text_block.text = "ok"
    response = MagicMock()
    response.content = [text_block]
    http_response = MagicMock()
    http_response.parse.return_value = response

    with patch(
        "src.nomic_engine.llm.api_clients.anthropic.Anthropic"
    ) as mock_cls:
        sdk = MagicMock()
        sdk.messages.with_raw_response.create.return_value = http_response
        mock_cls.return_value = sdk
        default_client = AnthropicApiClient(model)
        default_client.get_completion(_message())
        default_kwargs = sdk.messages.with_raw_response.create.call_args.kwargs
        assert default_kwargs["max_tokens"] == 8192
        assert "timeout" not in default_kwargs

        capped = AnthropicApiClient(
            model,
            call_options=LlmCallOptions(
                per_call_timeout_seconds=60,
                max_output_tokens=1024,
            ),
        )
        capped.get_completion(_message())
        capped_kwargs = sdk.messages.with_raw_response.create.call_args.kwargs
        assert capped_kwargs["max_tokens"] == 1024
        assert capped_kwargs["timeout"] == 60


def test_google_receives_max_output_tokens_and_timeout_ms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    from src.nomic_engine.usage_budget import LlmCallOptions

    model = ModelDefinition(
        id="gemini",
        provider="google",
        api_model_id="gemini-2.5-flash",
        env_key_name="GOOGLE_API_KEY",
    )
    response = MagicMock()
    response.text = "ok"
    with patch("src.nomic_engine.llm.api_clients.genai.Client") as mock_cls:
        sdk = MagicMock()
        sdk.models.generate_content.return_value = response
        mock_cls.return_value = sdk
        client = GoogleApiClient(
            model,
            call_options=LlmCallOptions(
                per_call_timeout_seconds=60,
                max_output_tokens=1024,
            ),
        )
        client.get_completion(
            [
                ChatMessage(role="system", content="Be brief."),
                ChatMessage(role="user", content="hello"),
            ]
        )
    config = sdk.models.generate_content.call_args.kwargs["config"]
    parsed = google_types.GenerateContentConfig.model_validate(config)
    assert parsed.max_output_tokens == 1024
    assert parsed.http_options is not None
    assert parsed.http_options.timeout == 60_000
    assert parsed.http_options.retry_options is not None
    assert parsed.http_options.retry_options.attempts == 1
    assert parsed.system_instruction == "Be brief."


def test_cheap_example_config_loads() -> None:
    loaded = yaml.safe_load(_CHEAP_CONFIG.read_text(encoding="utf-8"))
    config = GameConfig(**loaded)
    assert [player.model_id for player in config.players] == [
        "gpt-5-mini",
        "gpt-5-mini",
    ]
    assert config.target_score == 100
    assert config.judge_type == JudgeType.LLM
    assert config.judge_model is not None
    assert config.judge_model.api_model_id == "gpt-5-mini"
    assert config.withdrawal_policy == WithdrawalPolicy.FORFEIT
    assert config.max_withdrawal_retries == 0
    assert config.tuning.max_propose_retries == 2
    assert config.tuning.max_vote_retries == 2
    assert config.tuning.max_judge_score_retries == 2
    assert config.budget.max_calls_per_game == 60
    assert config.budget.per_call_timeout_seconds == 60
    assert config.budget.max_output_tokens == 2048
    assert config.budget.max_total_tokens_per_game == 150000
    assert config.budget.max_wall_seconds == 1200


@patch("src.nomic_engine.judge.llm_judge.create_api_client")
@patch("src.nomic_engine.players.llm_player.create_api_client")
def test_players_and_judge_share_one_guard(
    mock_player_factory: MagicMock,
    mock_judge_factory: MagicMock,
    tmp_path: Path,
) -> None:
    budget = UsageBudget(
        max_calls_per_game=60,
        per_call_timeout_seconds=60,
        max_output_tokens=1024,
    )
    guard = UsageBudgetGuard(budget)
    model = _openai_model()
    config = GameConfig(
        players=[
            PlayerConfig(name="Ada", model_id="gpt-5-mini"),
            PlayerConfig(name="Grace", model_id="gpt-5-mini"),
        ],
        judge_type=JudgeType.LLM,
        judge_model=model,
        budget=budget,
    )
    manager = GameManager(tmp_path)
    manager.game_config = config
    manager.memory_manager = None
    manager.token_usage_logger = None
    manager.usage_guard = guard
    instantiate_players(manager, ModelLibrary(models=[model]))
    instantiate_judge(manager)

    assert mock_player_factory.call_count == 2
    for call in mock_player_factory.call_args_list:
        assert call.kwargs["usage_guard"] is guard
        options = call.kwargs["call_options"]
        assert options.per_call_timeout_seconds == 60
        assert options.max_output_tokens == 1024
    assert mock_judge_factory.call_args.kwargs["usage_guard"] is guard


def _anthropic_model() -> ModelDefinition:
    return ModelDefinition(
        id="claude",
        provider="anthropic",
        api_model_id="claude-sonnet-4-5",
        env_key_name="ANTHROPIC_API_KEY",
    )


def _anthropic_completion(
    input_tokens: int,
    output_tokens: int,
    cache_creation: object,
    cache_read: object,
) -> CompletionResult:
    """Anthropic-shaped response. Cache fields stay separate from input."""
    raw = MagicMock()
    raw.usage.input_tokens = input_tokens
    raw.usage.output_tokens = output_tokens
    raw.usage.cache_creation_input_tokens = cache_creation
    raw.usage.cache_read_input_tokens = cache_read
    raw.stop_reason = "end_turn"
    return CompletionResult(text="ok", raw_response=raw, client_latency_ms=1)


def _guarded_call(
    provider: str,
    result: CompletionResult,
    *,
    cap: int,
) -> tuple[MagicMock, UsageBudgetGuard]:
    inner = MagicMock()
    inner.get_completion.return_value = result
    guard = UsageBudgetGuard(UsageBudget(max_total_tokens_per_game=cap))
    client = BudgetedApiClient(inner, guard, provider)
    client.get_completion(_message())
    return inner, guard


def _log_anthropic(
    log_path: Path, result: CompletionResult, move_number: int
) -> None:
    TokenUsageLogger(log_path).log(
        build_token_usage_record(
            result=result,
            model_config=_anthropic_model(),
            call_type="propose",
            move_number=move_number,
            player_name="Ada",
        )
    )


def test_anthropic_cache_write_counts_in_guard_report_and_record(
    tmp_path: Path,
) -> None:
    """A cache write is part of the prompt total. The record stays raw."""
    result = _anthropic_completion(40, 20, 3600, 0)
    _inner, guard = _guarded_call("anthropic", result, cap=10_000)
    assert guard.known_input_tokens == 3640
    assert guard.known_output_tokens == 20
    assert guard.known_total_tokens == 3660
    assert guard.unavailable_calls == 0

    record = build_token_usage_record(
        result=result,
        model_config=_anthropic_model(),
        call_type="propose",
        move_number=1,
        player_name="Ada",
    )
    assert record.usage_available is True
    assert record.input_tokens == 40
    assert record.output_tokens == 20
    assert record.cache_creation_tokens == 3600
    assert record.cache_read_tokens == 0

    log_path = tmp_path / "token_usage.jsonl"
    _log_anthropic(log_path, result, 1)
    _per_turn, game = summarize_token_usage_log(log_path)
    assert game.input_tokens == 3640
    assert game.output_tokens == 20
    assert game.total_tokens == 3660
    assert game.calls_with_unavailable_usage == 0
    report = format_usage_report(log_path)
    assert "input_tokens: 3640" in report
    assert "total_tokens: 3660" in report
    assert "move 1:" in report
    assert "input_tokens=3640" in report


def test_anthropic_cache_read_stops_the_next_call(tmp_path: Path) -> None:
    """input=10, cache_read=100000, output=10 is past a 50000 cap.

    The call that crosses the cap is the documented overshoot. The next
    call is not sent. Counting only input+output (20) would allow it.
    """
    result = _anthropic_completion(10, 10, 0, 100_000)
    inner, guard = _guarded_call("anthropic", result, cap=50_000)
    assert inner.get_completion.call_count == 1
    assert guard.known_total_tokens == 100_020
    assert guard.unavailable_calls == 0

    with pytest.raises(UsageBudgetExceeded) as exc_info:
        BudgetedApiClient(inner, guard, "anthropic").get_completion(_message())
    assert inner.get_completion.call_count == 1
    assert exc_info.value.limit_name == "max_total_tokens_per_game"
    assert "overshoot" in str(exc_info.value)

    log_path = tmp_path / "token_usage.jsonl"
    _log_anthropic(log_path, result, 3)
    restored = UsageBudgetGuard(
        UsageBudget(max_total_tokens_per_game=50_000),
        log_path=log_path,
    )
    assert restored.known_total_tokens == guard.known_total_tokens
    assert restored.calls == 1
    fresh = MagicMock()
    with pytest.raises(UsageBudgetExceeded):
        BudgetedApiClient(fresh, restored, "anthropic").get_completion(
            _message()
        )
    fresh.get_completion.assert_not_called()

    report = format_usage_report(log_path)
    assert "input_tokens: 100010" in report
    assert "total_tokens: 100020" in report
    assert "move 3:" in report


def test_anthropic_mixed_and_uncached_usage(tmp_path: Path) -> None:
    """Mixed cache counts sum. Explicit zeros are an uncached prompt."""
    mixed = _anthropic_completion(15, 5, 100, 200)
    uncached = _anthropic_completion(10, 10, 0, 0)
    _mixed_inner, mixed_guard = _guarded_call("anthropic", mixed, cap=10_000)
    assert mixed_guard.known_total_tokens == 320
    _uncached_inner, uncached_guard = _guarded_call(
        "anthropic", uncached, cap=50
    )
    assert uncached_guard.known_total_tokens == 20
    assert uncached_guard.unavailable_calls == 0
    uncached_guard.before_call()

    log_path = tmp_path / "token_usage.jsonl"
    _log_anthropic(log_path, mixed, 1)
    _log_anthropic(log_path, uncached, 2)
    _per_turn, game = summarize_token_usage_log(log_path)
    assert game.input_tokens == (15 + 100 + 200) + 10
    assert game.output_tokens == 15
    assert game.total_tokens == 340
    assert game.calls_with_unavailable_usage == 0
    assert _per_turn[1].total_tokens == 320
    assert _per_turn[2].total_tokens == 20

    available, prompt, output = observe_token_usage(uncached, "anthropic")
    assert (available, prompt, output) == (True, 10, 10)


def test_absent_anthropic_cache_counts_as_zero_and_resume_continues(
    tmp_path: Path,
) -> None:
    """Omitted cache fields are zero cache. A capped game can resume.

    Known cache integers are still added. A one-sided cache read with
    no creation field counts the read and treats creation as zero.
    """
    log_path = tmp_path / "token_usage.jsonl"
    rows = [
        {
            "provider": "anthropic",
            "move_number": 1,
            "usage_available": True,
            "input_tokens": 10,
            "output_tokens": 10,
        },
        {
            "provider": "anthropic",
            "move_number": 1,
            "usage_available": True,
            "input_tokens": 8,
            "output_tokens": 2,
            "cache_creation_tokens": None,
            "cache_read_tokens": None,
        },
        {
            "provider": "anthropic",
            "move_number": 2,
            "usage_available": True,
            "input_tokens": 5,
            "output_tokens": 5,
            "cache_read_tokens": 1_000,
        },
    ]
    log_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    _per_turn, game = summarize_token_usage_log(log_path)
    assert game.calls == 3
    assert game.calls_with_unavailable_usage == 0
    assert game.input_tokens == 10 + 8 + (5 + 1_000)
    assert game.output_tokens == 10 + 2 + 5
    assert game.total_tokens == 1_040
    assert _per_turn[1].total_tokens == 30
    assert _per_turn[2].total_tokens == 1_010

    guard = UsageBudgetGuard(
        UsageBudget(max_total_tokens_per_game=5_000),
        log_path=log_path,
    )
    assert guard.known_total_tokens == 1_040
    assert guard.unavailable_calls == 0
    guard.before_call()

    live = _anthropic_completion(10, 10, None, None)
    _live_inner, live_guard = _guarded_call("anthropic", live, cap=50_000)
    assert live_guard.known_total_tokens == 20
    assert live_guard.unavailable_calls == 0
    live_guard.before_call()
    record = build_token_usage_record(
        result=live,
        model_config=_anthropic_model(),
        call_type="propose",
        move_number=1,
        player_name="Ada",
    )
    assert record.usage_available is True
    assert record.input_tokens == 10
    assert record.cache_creation_tokens is None
    assert record.cache_read_tokens is None
    assert observe_token_usage(live, "anthropic") == (True, 10, 10)


def test_anthropic_usage_model_defaults_are_zero_cache() -> None:
    """SDK cache fields default to null and do not stop a capped game."""
    usage = anthropic.types.Usage(input_tokens=10, output_tokens=4)
    assert usage.cache_creation_input_tokens is None
    assert usage.cache_read_input_tokens is None
    raw = MagicMock()
    raw.usage = usage
    raw.stop_reason = "end_turn"
    result = CompletionResult(text="ok", raw_response=raw, client_latency_ms=1)
    assert observe_token_usage(result, "anthropic") == (True, 10, 4)
    _inner, guard = _guarded_call("anthropic", result, cap=50)
    assert guard.known_total_tokens == 14
    assert guard.unavailable_calls == 0
    guard.before_call()
    record = build_token_usage_record(
        result=result,
        model_config=_anthropic_model(),
        call_type="propose",
        move_number=1,
        player_name="Ada",
    )
    assert record.input_tokens == 10
    assert record.output_tokens == 4
    assert record.usage_available is True
    assert record.cache_creation_tokens is None
    assert record.cache_read_tokens is None


def test_invalid_live_anthropic_cache_stays_unavailable_after_restore(
    tmp_path: Path,
) -> None:
    """A malformed live cache count is not logged as an omitted zero."""
    malformed = _anthropic_completion(10, 10, None, "100000")
    assert observe_token_usage(malformed, "anthropic") == (False, None, None)
    _inner, guard = _guarded_call("anthropic", malformed, cap=50)
    assert guard.known_total_tokens == 0
    assert guard.unavailable_calls == 1
    with pytest.raises(UsageBudgetExceeded):
        guard.before_call()

    record = build_token_usage_record(
        result=malformed,
        model_config=_anthropic_model(),
        call_type="propose",
        move_number=1,
        player_name="Ada",
    )
    assert record.usage_available is False
    assert record.input_tokens is None
    assert record.output_tokens is None
    assert record.cache_creation_tokens is None
    assert record.cache_read_tokens is None

    log_path = tmp_path / "token_usage.jsonl"
    TokenUsageLogger(log_path).log(record)
    restored = UsageBudgetGuard(
        UsageBudget(max_total_tokens_per_game=50),
        log_path=log_path,
    )
    assert restored.known_total_tokens == 0
    assert restored.unavailable_calls == 1
    with pytest.raises(UsageBudgetExceeded):
        restored.before_call()

    boolean = _anthropic_completion(10, 10, True, 0)
    assert observe_token_usage(boolean, "anthropic") == (False, None, None)
    boolean_record = build_token_usage_record(
        result=boolean,
        model_config=_anthropic_model(),
        call_type="propose",
        move_number=1,
        player_name="Ada",
    )
    assert boolean_record.usage_available is False
    assert boolean_record.input_tokens is None
    assert boolean_record.output_tokens is None
    assert boolean_record.cache_creation_tokens is None
    assert boolean_record.cache_read_tokens == 0

    negative = _anthropic_completion(10, 10, 0, -1)
    assert observe_token_usage(negative, "anthropic") == (False, None, None)
    negative_record = build_token_usage_record(
        result=negative,
        model_config=_anthropic_model(),
        call_type="propose",
        move_number=1,
        player_name="Ada",
    )
    assert negative_record.usage_available is False
    assert negative_record.input_tokens is None
    assert negative_record.output_tokens is None
    assert negative_record.cache_creation_tokens == 0
    assert negative_record.cache_read_tokens == -1


def test_unusable_anthropic_cache_counts_stay_unavailable(
    tmp_path: Path,
) -> None:
    """Negatives and non-integers are not coerced to zero."""
    log_path = tmp_path / "token_usage.jsonl"
    rows = [
        {
            "provider": "anthropic",
            "move_number": 1,
            "usage_available": True,
            "input_tokens": 10,
            "output_tokens": 10,
            "cache_creation_tokens": True,
            "cache_read_tokens": 0,
        },
        {
            "provider": "anthropic",
            "move_number": 1,
            "usage_available": True,
            "input_tokens": 10,
            "output_tokens": 10,
            "cache_creation_tokens": -1,
            "cache_read_tokens": 5,
        },
        {
            "provider": "anthropic",
            "move_number": 2,
            "usage_available": False,
            "input_tokens": None,
            "output_tokens": None,
            "cache_creation_tokens": 500,
            "cache_read_tokens": 500,
        },
        {
            "provider": "openai",
            "move_number": 3,
            "usage_available": True,
            "input_tokens": 3,
            "output_tokens": 4,
        },
    ]
    log_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    _per_turn, game = summarize_token_usage_log(log_path)
    assert game.calls == 4
    assert game.calls_with_unavailable_usage == 3
    assert game.input_tokens == 3
    assert game.output_tokens == 4
    assert game.total_tokens == 7
    assert _per_turn[3].total_tokens == 7

    guard = UsageBudgetGuard(
        UsageBudget(max_total_tokens_per_game=50_000),
        log_path=log_path,
    )
    assert guard.known_total_tokens == 7
    assert guard.unavailable_calls == 3
    inner = MagicMock()
    with pytest.raises(UsageBudgetExceeded) as exc_info:
        BudgetedApiClient(inner, guard, "openai").get_completion(_message())
    inner.get_completion.assert_not_called()
    assert "unavailable" in str(exc_info.value)
    assert "not zero" in str(exc_info.value)


def test_openai_xai_and_google_cache_hits_are_not_added_again(
    tmp_path: Path,
) -> None:
    """Those providers' input totals already include cache hits."""
    openai_raw = MagicMock()
    openai_raw.usage.prompt_tokens = 100
    openai_raw.usage.completion_tokens = 10
    openai_raw.usage.prompt_tokens_details.cached_tokens = 90_000
    openai_raw.choices = []
    openai_result = CompletionResult(
        text="ok", raw_response=openai_raw, client_latency_ms=1
    )
    _openai_inner, openai_guard = _guarded_call(
        "openai", openai_result, cap=10_000
    )
    assert openai_guard.known_total_tokens == 110
    assert observe_token_usage(openai_result, "openai") == (True, 100, 10)

    xai_raw = MagicMock()
    xai_raw.usage.prompt_tokens = 100
    xai_raw.usage.completion_tokens = 10
    xai_raw.usage.prompt_tokens_details.cached_tokens = 80_000
    xai_raw.usage.completion_tokens_details.reasoning_tokens = None
    xai_raw.choices = []
    xai_result = CompletionResult(
        text="ok", raw_response=xai_raw, client_latency_ms=1
    )
    _xai_inner, xai_guard = _guarded_call("xai", xai_result, cap=10_000)
    assert xai_guard.known_total_tokens == 110
    xai_record = build_token_usage_record(
        result=xai_result,
        model_config=ModelDefinition(
            id="grok",
            provider="xai",
            api_model_id="grok-4",
            env_key_name="XAI_API_KEY",
        ),
        call_type="propose",
        move_number=1,
        player_name="Ada",
    )
    assert xai_record.input_tokens == 100
    assert xai_record.cache_read_tokens == 80_000
    assert xai_record.cache_creation_tokens is None

    google_raw = MagicMock()
    google_raw.usage_metadata.prompt_token_count = 100
    google_raw.usage_metadata.candidates_token_count = 10
    google_raw.usage_metadata.cached_content_token_count = 70_000
    google_raw.candidates = []
    google_result = CompletionResult(
        text="ok", raw_response=google_raw, client_latency_ms=1
    )
    _google_inner, google_guard = _guarded_call(
        "google", google_result, cap=10_000
    )
    assert google_guard.known_total_tokens == 110
    google_record = build_token_usage_record(
        result=google_result,
        model_config=ModelDefinition(
            id="gemini",
            provider="google",
            api_model_id="gemini-2.5-flash",
            env_key_name="GOOGLE_API_KEY",
        ),
        call_type="propose",
        move_number=1,
        player_name="Ada",
    )
    assert google_record.input_tokens == 100
    assert google_record.output_tokens == 10
    assert google_record.cache_creation_tokens is None
    assert google_record.cache_read_tokens is None

    log_path = tmp_path / "token_usage.jsonl"
    rows = [
        {
            "provider": provider,
            "move_number": 1,
            "usage_available": True,
            "input_tokens": 100,
            "output_tokens": 10,
            "cache_creation_tokens": None,
            "cache_read_tokens": 90_000,
        }
        for provider in ("openai", "xai", "google")
    ]
    log_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    _per_turn, game = summarize_token_usage_log(log_path)
    assert game.input_tokens == 300
    assert game.output_tokens == 30
    assert game.total_tokens == 330
    assert game.calls_with_unavailable_usage == 0
    restored = UsageBudgetGuard(
        UsageBudget(max_total_tokens_per_game=400),
        log_path=log_path,
    )
    assert restored.known_total_tokens == 330
    restored.before_call()
