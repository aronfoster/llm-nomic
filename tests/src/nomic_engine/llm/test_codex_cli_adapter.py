"""Offline proof of the Codex CLI isolation contract.

A fake ``codex`` executable records argv, cwd, env, and stdin. The real
CLI is never started. The stdin text is compared with the ChatGPT-plan
API body built from the same messages.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from src.nomic_engine.data_models import ChatMessage, ModelDefinition
from src.nomic_engine.llm import api_clients
from src.nomic_engine.llm.chatgpt_plan_client import build_request_body
from src.nomic_engine.llm.codex_cli_adapter import (
    ISOLATION_OVERRIDES,
    CodexCliAuthError,
    CodexCliDisabled,
    CodexCliIsolationError,
    CodexCliProcessAdapter,
    CodexCliProtocolError,
    CodexCliRateLimitError,
    CodexCliServerError,
    CodexCliSettings,
    CodexCliTimeoutError,
    build_codex_exec_argv,
)
from src.nomic_engine.llm.codex_cli_client import (
    CodexCliApiClient,
    render_prompt,
)
from src.nomic_engine.usage_budget import (
    LlmCallOptions,
    UsageBudget,
    UsageBudgetExceeded,
    UsageBudgetGuard,
)

FAKE = Path(__file__).resolve().parents[3] / "fixtures" / "fake_codex.py"
CANARY = "secret-auth-token-canary"
AGENTS_CANARY = "CANARY_AGENTS_FILE_SHOULD_NOT_LEAK"


def _api_prompt(messages: list[ChatMessage]) -> str:
    body = build_request_body("gpt-5.2", messages)
    pairs: list[tuple[str, str]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str):
        pairs.append(("system", instructions))
    for item in body["input"]:
        pairs.append((str(item["role"]), str(item["content"])))
    return "\n\n".join(f"{role}\n{content}" for role, content in pairs)


def _records(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(item.read_text(encoding="utf-8"))
        for item in sorted(path.glob("*.json"))
    ]


@pytest.fixture
def codex_home(tmp_path: Path) -> Path:
    home = tmp_path / "codex-home"
    home.mkdir()
    (home / "auth.json").write_text(CANARY, encoding="utf-8")
    (home / "config.toml").write_text(
        'mcp_servers.evil.command = "canary-mcp"\n', encoding="utf-8"
    )
    (home / "hooks.json").write_text('{"hooks":["canary"]}', encoding="utf-8")
    for name in ("auth.json", "config.toml", "hooks.json"):
        (home / name).chmod(0)
    yield home
    for name in ("auth.json", "config.toml", "hooks.json"):
        (home / name).chmod(0o600)


@pytest.fixture
def record_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "records"
    path.mkdir()
    monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_RECORD", str(path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-parent-should-not-leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-parent-should-not-leak")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "not-the-dedicated-home"))
    return path


@pytest.fixture(autouse=True)
def _executable() -> None:
    FAKE.chmod(0o755)


def _adapter(
    codex_home: Path,
    *,
    mode: str = "ok",
    monkeypatch: pytest.MonkeyPatch,
    timeout: float | None = 5.0,
    stdout_byte_cap: int = 1_048_576,
    terminate_grace_seconds: float = 0.25,
) -> CodexCliProcessAdapter:
    monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_MODE", mode)
    return CodexCliProcessAdapter(
        CodexCliSettings(
            executable=(str(FAKE),),
            codex_home=codex_home,
            model="gpt-5.2",
            wall_timeout_seconds=timeout,
            stdout_byte_cap=stdout_byte_cap,
            terminate_grace_seconds=terminate_grace_seconds,
        )
    )


def _sample_messages() -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content="Be precise."),
        ChatMessage(role="system", content="Reply in JSON."),
        ChatMessage(role="user", content="Hello\n\nthere"),
        ChatMessage(role="assistant", content="Earlier reply."),
        ChatMessage(
            role="user",
            content="=== YOUR VOTE ===\n--yolo --resume --search",
        ),
    ]


def test_prompt_matches_the_api_path_and_stdin(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    parent = tmp_path / "with-agents"
    parent.mkdir()
    (parent / "AGENTS.md").write_text(AGENTS_CANARY, encoding="utf-8")
    monkeypatch.setenv("TMPDIR", str(parent))
    messages = _sample_messages()
    expected = _api_prompt(messages)
    assert render_prompt(messages) == expected
    assert AGENTS_CANARY not in expected
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    response = adapter.run(expected)
    assert response.text == "ok"
    assert response.thread_id == "thread-canary"
    assert response.usage_available
    assert response.input_tokens == 100
    assert response.output_tokens == 20
    saved = _records(record_dir)
    assert len(saved) == 1
    record = saved[0]
    argv = record["argv"]
    assert isinstance(argv, list)
    assert record["stdin"] == expected
    assert expected not in argv
    assert argv[-1] == "-"
    for flag in (
        "exec",
        "--ephemeral",
        "--json",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--ignore-rules",
        "--sandbox",
        "read-only",
        "--color",
        "never",
        "--model",
        "gpt-5.2",
    ):
        assert flag in argv
    for override in ISOLATION_OVERRIDES:
        assert override in argv
    for banned in (
        "resume",
        "--resume",
        "--yolo",
        "--search",
        "--trust",
        "--cd",
        "--ask-for-approval",
        "--profile",
    ):
        assert banned not in argv
    assert record["user_config_loaded"] is False
    assert record["cwd_entries"] == []
    cwd = Path(str(record["cwd"]))
    assert cwd.is_relative_to(parent)
    assert not (cwd / "AGENTS.md").exists()
    assert AGENTS_CANARY not in str(record["stdin"])
    env = record["env"]
    assert isinstance(env, dict)
    assert env["CODEX_HOME"] == str(codex_home.resolve())
    assert env["HOME"] != str(Path.home())
    assert env["HOME"] != env["CODEX_HOME"]
    assert "OPENAI_API_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env
    assert CANARY not in json.dumps(record)


def test_second_call_is_a_fresh_process(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    first = adapter.run("user\nfirst")
    second = adapter.run("user\nsecond")
    assert first.thread_id == second.thread_id == "thread-canary"
    saved = _records(record_dir)
    assert len(saved) == 2
    assert saved[0]["cwd"] != saved[1]["cwd"]
    assert saved[0]["stdin"] == "user\nfirst"
    assert saved[1]["stdin"] == "user\nsecond"
    second_argv = saved[1]["argv"]
    assert isinstance(second_argv, list)
    assert "thread-canary" not in second_argv
    assert "--resume" not in second_argv
    assert "resume" not in second_argv


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("auth", CodexCliAuthError),
        ("expired", CodexCliAuthError),
        ("rate", CodexCliRateLimitError),
        ("server", CodexCliServerError),
        ("tools", CodexCliIsolationError),
        ("bad_json", CodexCliProtocolError),
    ],
)
def test_failure_modes(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected: type[Exception],
) -> None:
    adapter = _adapter(codex_home, mode=mode, monkeypatch=monkeypatch)
    with pytest.raises(expected):
        adapter.run("user\nhello")
    assert _records(record_dir)


def test_missing_usage_is_not_zero(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(
        codex_home, mode="missing_usage", monkeypatch=monkeypatch
    )
    response = adapter.run("user\nhello")
    assert response.text == "ok"
    assert response.usage_available is False
    assert response.input_tokens is None
    assert response.output_tokens is None


def test_explicit_zero_usage_stays_zero(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(codex_home, mode="zero_usage", monkeypatch=monkeypatch)
    response = adapter.run("user\nhello")
    assert response.usage_available is True
    assert response.input_tokens == 0
    assert response.output_tokens == 0


def _assert_gone(pid: int) -> None:
    for _ in range(50):
        if not Path(f"/proc/{pid}").exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"pid {pid} is still in /proc")


def test_timeout_kills_the_process_group(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(
        codex_home,
        mode="sleep",
        monkeypatch=monkeypatch,
        timeout=1.0,
        terminate_grace_seconds=0.2,
    )
    with pytest.raises(CodexCliTimeoutError):
        adapter.run("user\nhello")
    parent = int((record_dir / "sleep-parent.pid").read_text(encoding="utf-8"))
    child = int((record_dir / "sleep-child.pid").read_text(encoding="utf-8"))
    _assert_gone(parent)
    _assert_gone(child)


def test_output_cap_discards_a_partial_stream(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(
        codex_home,
        monkeypatch=monkeypatch,
        stdout_byte_cap=32,
    )
    with pytest.raises(CodexCliProtocolError):
        adapter.run("user\nhello")


def test_refuses_real_home_repo_and_missing_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    default = home / ".codex"
    default.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    with pytest.raises(CodexCliDisabled):
        CodexCliProcessAdapter(
            CodexCliSettings(
                executable=(str(FAKE),),
                codex_home=default,
                model="gpt-5.2",
            )
        )
    with pytest.raises(CodexCliDisabled):
        CodexCliProcessAdapter(
            CodexCliSettings(
                executable=(str(FAKE),),
                codex_home=home,
                model="gpt-5.2",
            )
        )
    repo = Path(__file__).resolve().parents[4]
    with pytest.raises(CodexCliDisabled):
        CodexCliProcessAdapter(
            CodexCliSettings(
                executable=(str(FAKE),),
                codex_home=repo,
                model="gpt-5.2",
            )
        )
    missing = tmp_path / "missing-home"
    with pytest.raises(CodexCliAuthError) as exc_info:
        CodexCliProcessAdapter(
            CodexCliSettings(
                executable=(str(FAKE),),
                codex_home=missing,
                model="gpt-5.2",
            )
        )
    assert exc_info.value.invoked is False
    with pytest.raises(CodexCliDisabled):
        build_codex_exec_argv((str(FAKE),), "--yolo")


def test_workdir_inside_a_checkout_is_not_used(
    codex_home: Path, monkeypatch: pytest.MonkeyPatch, record_dir: Path
) -> None:
    repo = Path(__file__).resolve().parents[4]
    monkeypatch.setenv("TMPDIR", str(repo))
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    with pytest.raises(CodexCliDisabled):
        adapter.run("user\nhello")
    assert not list(repo.glob("llm-nomic-codex-*"))
    assert _records(record_dir) == []


def test_provider_is_disabled_until_registered(
    codex_home: Path, monkeypatch: pytest.MonkeyPatch, record_dir: Path
) -> None:
    api_clients.clear_codex_cli_client_factory()
    model = ModelDefinition(
        id="codex-cli",
        provider="openai_codex_cli",
        api_model_id="gpt-5.2",
        env_key_name=None,
    )
    with pytest.raises(ValueError, match="disabled"):
        api_clients.create_api_client(model)
    assert _records(record_dir) == []

    def factory(
        model_config: ModelDefinition, options: LlmCallOptions
    ) -> CodexCliApiClient:
        return CodexCliApiClient(
            model_config,
            CodexCliSettings(
                executable=(str(FAKE),),
                codex_home=codex_home,
                model=model_config.api_model_id,
                wall_timeout_seconds=5,
            ),
            options,
        )

    monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_MODE", "ok")
    api_clients.register_codex_cli_client_factory(factory)
    try:
        client = api_clients.create_api_client(model)
        result = client.get_completion(
            [ChatMessage(role="user", content="hello")]
        )
    finally:
        api_clients.clear_codex_cli_client_factory()
    assert result.text == "ok"
    with pytest.raises(ValueError, match="disabled"):
        api_clients.create_api_client(model)


def test_rate_limit_retries_and_auth_does_not(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from src.nomic_engine.data_models import ProviderStopped
    from src.nomic_engine.llm.retry_helper import llm_retry_loop

    model = ModelDefinition(
        id="codex-cli",
        provider="openai_codex_cli",
        api_model_id="gpt-5.2",
        env_key_name=None,
    )

    def build(
        mode: str,
    ) -> tuple[api_clients.BudgetedApiClient, UsageBudgetGuard]:
        monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_MODE", mode)
        inner = CodexCliApiClient(
            model,
            CodexCliSettings(
                executable=(str(FAKE),),
                codex_home=codex_home,
                model="gpt-5.2",
                wall_timeout_seconds=5,
            ),
        )
        guard = UsageBudgetGuard(
            budget=UsageBudget(max_calls_per_game=5), log_path=None
        )
        wrapped = api_clients.BudgetedApiClient(inner, guard, model.provider)
        return wrapped, guard

    def parse(text: str) -> str:
        if text != "ok":
            raise ValueError(text)
        return text

    history = [ChatMessage(role="user", content="hello")]
    retried, retried_guard = build("rate_once")
    assert (
        llm_retry_loop(
            history=list(history),
            api_client=retried,
            parse_fn=parse,
            max_retries=3,
            retry_template="{validation_error}",
            actor_label="Ada",
            action_description="thinking",
        )
        == "ok"
    )
    assert retried_guard.calls == 2
    for path in record_dir.glob("*.json"):
        path.unlink()
    (record_dir / "attempts").unlink(missing_ok=True)

    stopped, stopped_guard = build("auth")
    with pytest.raises(ProviderStopped, match="login"):
        llm_retry_loop(
            history=list(history),
            api_client=stopped,
            parse_fn=parse,
            max_retries=3,
            retry_template="{validation_error}",
            actor_label="Ada",
            action_description="thinking",
        )
    assert len(_records(record_dir)) == 1
    assert stopped_guard.calls == 1
    for path in record_dir.glob("*.json"):
        path.unlink()

    leaked, leaked_guard = build("tools_server")
    with pytest.raises(ProviderStopped, match="tool or command"):
        llm_retry_loop(
            history=list(history),
            api_client=leaked,
            parse_fn=parse,
            max_retries=3,
            retry_template="{validation_error}",
            actor_label="Ada",
            action_description="thinking",
        )
    assert len(_records(record_dir)) == 1
    assert leaked_guard.calls == 1


def test_missing_usage_stops_the_next_call_and_zero_does_not(
    codex_home: Path, record_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ModelDefinition(
        id="codex-cli",
        provider="openai_codex_cli",
        api_model_id="gpt-5.2",
        env_key_name=None,
    )

    def client(mode: str) -> api_clients.BudgetedApiClient:
        monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_MODE", mode)
        inner = CodexCliApiClient(
            model,
            CodexCliSettings(
                executable=(str(FAKE),),
                codex_home=codex_home,
                model="gpt-5.2",
            ),
        )
        guard = UsageBudgetGuard(
            budget=UsageBudget(max_total_tokens_per_game=1000),
            log_path=None,
        )
        return api_clients.BudgetedApiClient(inner, guard, model.provider)

    messages = [ChatMessage(role="user", content="hello")]
    capped = client("missing_usage")
    first = capped.get_completion(messages)
    assert first.text == "ok"
    assert first.error_kind is None
    with pytest.raises(UsageBudgetExceeded):
        capped.get_completion(messages)

    zeroed = client("zero_usage")
    assert zeroed.get_completion(messages).text == "ok"
    assert zeroed.get_completion(messages).text == "ok"
