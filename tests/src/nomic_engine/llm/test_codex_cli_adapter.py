"""Offline proof of the Codex CLI isolation contract.

A fake ``codex`` executable records argv, cwd, env, and stdin. The real
CLI is never started. The stdin text is compared with the ChatGPT-plan
API body built from the same messages.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path, PureWindowsPath

import pytest

from src.nomic_engine.data_models import ChatMessage, ModelDefinition
from src.nomic_engine.llm import api_clients, codex_cli_adapter
from src.nomic_engine.llm.api_clients import classify_provider_error
from src.nomic_engine.llm.chatgpt_plan_client import build_request_body
from src.nomic_engine.llm.codex_cli_adapter import (
    CODEX_HOME_POLICY_NAMES,
    EXECUTION_DISABLE_OVERRIDES,
    EXECUTION_FEATURE_KEYS,
    ISOLATION_OVERRIDES,
    PINNED_EXECUTION_FEATURE_KEYS,
    PINNED_FEATURE_KEYS,
    CodexCliAuthError,
    CodexCliDisabled,
    CodexCliIsolationError,
    CodexCliProcessAdapter,
    CodexCliProtocolError,
    CodexCliRateLimitError,
    CodexCliServerError,
    CodexCliSettings,
    CodexCliTimeoutError,
    _Captured,
    _interpret,
    _parse_success,
    _retained_prefix_proves_no_forbidden_item,
    build_codex_exec_argv,
    confirm_execution_disabled,
    pure_system_execution_policy_paths,
    reject_pinning_execution_policy,
    system_execution_policy_paths,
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
    with pytest.raises(CodexCliIsolationError) as caught:
        adapter.run("user\nhello")
    assert caught.value.terminal is True
    assert "not retried" in str(caught.value)
    assert classify_provider_error(caught.value) == "terminal"
    parent = int((record_dir / "sleep-parent.pid").read_text(encoding="utf-8"))
    child = int((record_dir / "sleep-child.pid").read_text(encoding="utf-8"))
    _assert_gone(parent)
    _assert_gone(child)


def test_timeout_after_a_finished_turn_stays_retryable(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(
        codex_home,
        mode="complete_then_sleep",
        monkeypatch=monkeypatch,
        timeout=1.0,
        terminate_grace_seconds=0.2,
    )
    with pytest.raises(CodexCliTimeoutError) as caught:
        adapter.run("user\nhello")
    assert caught.value.terminal is False
    assert caught.value.invoked is True
    assert classify_provider_error(caught.value) == "timeout"
    assert len(_records(record_dir)) == 1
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
    with pytest.raises(CodexCliIsolationError) as caught:
        adapter.run("user\nhello")
    assert caught.value.terminal is True
    assert classify_provider_error(caught.value) == "terminal"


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
    with pytest.raises(ProviderStopped, match="command_execution"):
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


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def _node_launcher() -> str:
    quoted = shlex.quote(str(FAKE))
    return f'#!/bin/sh\nexec /usr/bin/python3 {quoted} "$@"\n'


def _success_stdout(text: str) -> bytes:
    events: list[dict[str, object]] = [
        {"type": "thread.started", "thread_id": "thread-1"},
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {"id": "msg-1", "type": "agent_message", "text": text},
        },
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 3,
                "cached_input_tokens": 0,
                "output_tokens": 1,
                "reasoning_output_tokens": 0,
            },
        },
    ]
    return b"".join(json.dumps(event).encode() + b"\n" for event in events)


def _tool_line() -> bytes:
    event = {
        "type": "item.completed",
        "item": {
            "id": "tool-1",
            "type": "command_execution",
            "command": "ls",
            "status": "completed",
        },
    }
    return json.dumps(event).encode() + b"\n"


def _captured(
    *,
    exit_code: int | None,
    stdout: bytes,
    stderr: bytes = b"",
    timed_out: bool = False,
    truncated: bool = False,
    stdout_complete: bool = False,
) -> _Captured:
    return _Captured(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        truncated=truncated,
        stdout_complete=stdout_complete,
    )


def test_nvm_wrapper_in_the_node_directory_finds_node(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bin_dir = tmp_path / "nvm" / "bin"
    bin_dir.mkdir(parents=True)
    _write_executable(bin_dir / "node", _node_launcher())
    wrapper = bin_dir / "codex"
    _write_executable(wrapper, "#!/usr/bin/env node\n")
    canary = tmp_path / "canary-bin"
    canary.mkdir()
    monkeypatch.setenv("PATH", f"{canary}:/usr/bin:/bin")
    monkeypatch.setenv("NVM_DIR", str(tmp_path / "nvm"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-parent-should-not-leak")
    adapter = CodexCliProcessAdapter(
        CodexCliSettings(
            executable=(str(wrapper),),
            codex_home=codex_home,
            model="gpt-5.2",
            wall_timeout_seconds=5,
        )
    )
    assert adapter.run("user\nhello").text == "ok"
    saved = _records(record_dir)
    assert len(saved) == 1
    env = saved[0]["env"]
    assert isinstance(env, dict)
    entries = str(env["PATH"]).split(":")
    assert str(bin_dir) in entries
    assert str(canary) not in entries
    assert "/usr/bin" in entries
    assert "/bin" in entries
    assert "OPENAI_API_KEY" not in env
    assert "NVM_DIR" not in env
    assert "ANTHROPIC_API_KEY" not in env
    parent_path = os.environ["PATH"].split(":")
    assert str(canary) in parent_path
    for entry in entries:
        assert entry in {
            str(bin_dir),
            str(bin_dir.resolve()),
            "/usr/bin",
            "/bin",
        }


def test_symlinked_wrapper_adds_the_interpreter_directory(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    node_bin = tmp_path / "node-bin"
    node_bin.mkdir()
    _write_executable(node_bin / "node", _node_launcher())
    real = tmp_path / "real-target"
    real.mkdir()
    script = real / "codex.js"
    _write_executable(script, "#!/usr/bin/env node\n")
    wrap = tmp_path / "wrap"
    wrap.mkdir()
    wrapper = wrap / "codex"
    wrapper.symlink_to(script)
    canary = tmp_path / "canary-bin"
    canary.mkdir()
    monkeypatch.setenv("PATH", f"{node_bin}:{canary}:/usr/bin:/bin")
    monkeypatch.setenv("NVM_DIR", str(tmp_path / "nvm"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-parent-should-not-leak")
    adapter = CodexCliProcessAdapter(
        CodexCliSettings(
            executable=(str(wrapper),),
            codex_home=codex_home,
            model="gpt-5.2",
            wall_timeout_seconds=5,
        )
    )
    assert adapter.run("user\nhello").text == "ok"
    env = _records(record_dir)[0]["env"]
    assert isinstance(env, dict)
    entries = str(env["PATH"]).split(":")
    allowed = {
        str(wrap),
        str(wrap.resolve()),
        str(real),
        str(real.resolve()),
        str(node_bin),
        str(node_bin.resolve()),
        "/usr/bin",
        "/bin",
    }
    assert str(wrap) in entries or str(wrap.resolve()) in entries
    assert str(real) in entries or str(real.resolve()) in entries
    assert str(node_bin) in entries or str(node_bin.resolve()) in entries
    assert str(canary) not in entries
    assert "OPENAI_API_KEY" not in env
    assert "NVM_DIR" not in env
    for entry in entries:
        assert entry in allowed


@pytest.mark.parametrize(
    "stderr",
    [
        b"note: context window 5000 tokens",
        b"info: refreshed access using refresh token",
    ],
)
def test_completed_turn_ignores_benign_stderr(stderr: bytes) -> None:
    response = _interpret(
        _captured(
            exit_code=0,
            stdout=_success_stdout("ok"),
            stderr=stderr,
        )
    )
    assert response.text == "ok"


def test_exit_zero_without_a_completed_turn_still_classifies_stderr() -> None:
    with pytest.raises(CodexCliAuthError) as caught:
        _interpret(
            _captured(
                exit_code=0,
                stdout=b"warning: not a turn\n",
                stderr=b"info: refreshed access using refresh token",
            )
        )
    assert caught.value.terminal is True


def test_bare_number_inside_a_larger_number_is_not_a_server_error() -> None:
    with pytest.raises(CodexCliProtocolError):
        _interpret(
            _captured(
                exit_code=1,
                stdout=b"",
                stderr=b"note: context window 5000 tokens",
            )
        )


def test_whole_status_code_is_still_a_server_error() -> None:
    with pytest.raises(CodexCliServerError):
        _interpret(
            _captured(
                exit_code=1,
                stdout=b"",
                stderr=b"upstream returned 500 today",
            )
        )


@pytest.mark.parametrize("prefix", [b"warning: x\n", b"1\n"])
def test_noise_before_a_tool_item_is_terminal(prefix: bytes) -> None:
    with pytest.raises(CodexCliIsolationError) as caught:
        _interpret(
            _captured(
                exit_code=1,
                stdout=prefix + _tool_line(),
                stderr=b"http 503",
            )
        )
    assert caught.value.terminal is True
    assert "command_execution" in str(caught.value)


def test_timeout_clean_prefix_is_terminal_when_pipes_are_not_drained() -> None:
    stdout = _success_stdout("ok")
    with pytest.raises(CodexCliIsolationError) as caught:
        _interpret(
            _captured(
                exit_code=None,
                stdout=stdout,
                timed_out=True,
            )
        )
    assert caught.value.terminal is True
    assert not isinstance(caught.value, CodexCliTimeoutError)
    assert "pipes were not drained" in str(caught.value)
    assert "not retried" in str(caught.value)
    assert classify_provider_error(caught.value) == "terminal"


def test_timeout_after_complete_clean_output_stays_retryable() -> None:
    stdout = _success_stdout("ok")
    with pytest.raises(CodexCliTimeoutError) as caught:
        _interpret(
            _captured(
                exit_code=None,
                stdout=stdout,
                timed_out=True,
                stdout_complete=True,
            )
        )
    assert caught.value.terminal is False
    assert caught.value.invoked is True
    assert classify_provider_error(caught.value) == "timeout"


def test_agent_message_without_turn_completed_is_a_protocol_error() -> None:
    events: list[dict[str, object]] = [
        {"type": "thread.started", "thread_id": "thread-1"},
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {"id": "msg-1", "type": "agent_message", "text": "ok"},
        },
    ]
    stdout = b"".join(json.dumps(event).encode() + b"\n" for event in events)
    with pytest.raises(CodexCliProtocolError) as caught:
        _interpret(_captured(exit_code=0, stdout=stdout))
    assert caught.value.terminal is False
    assert "turn.completed" in str(caught.value)
    assert "stop" not in str(caught.value)
    with pytest.raises(CodexCliProtocolError) as parsed:
        _parse_success(stdout)
    assert "turn.completed" in str(parsed.value)


def test_tool_item_with_timeout_is_terminal() -> None:
    with pytest.raises(CodexCliIsolationError) as caught:
        _interpret(
            _captured(
                exit_code=None,
                stdout=_tool_line(),
                timed_out=True,
            )
        )
    assert caught.value.terminal is True
    assert "command_execution" in str(caught.value)


def test_tool_item_with_truncation_is_terminal() -> None:
    with pytest.raises(CodexCliIsolationError) as caught:
        _interpret(
            _captured(
                exit_code=None,
                stdout=_tool_line(),
                truncated=True,
            )
        )
    assert caught.value.terminal is True
    assert "command_execution" in str(caught.value)


def test_truncated_clean_prefix_is_terminal_when_the_tail_is_unseen() -> None:
    stdout = _success_stdout("ok")
    assert stdout.endswith(b"\n")
    with pytest.raises(CodexCliIsolationError) as caught:
        _interpret(
            _captured(
                exit_code=0,
                stdout=stdout,
                truncated=True,
            )
        )
    assert caught.value.terminal is True
    assert not isinstance(caught.value, CodexCliProtocolError)
    assert "byte cap" in str(caught.value)
    assert "not retried" in str(caught.value)
    assert classify_provider_error(caught.value) == "terminal"


def test_truncated_partial_line_without_a_tool_item_is_terminal() -> None:
    stdout = b'{"type":"turn.started"}\n{"type":"item.completed","item":'
    with pytest.raises(CodexCliIsolationError) as caught:
        _interpret(_captured(exit_code=None, stdout=stdout, truncated=True))
    assert caught.value.terminal is True
    assert classify_provider_error(caught.value) == "terminal"


def test_complete_prefix_proves_isolation_only_when_the_tail_was_kept() -> (
    None
):
    stdout = _success_stdout("ok")
    assert _retained_prefix_proves_no_forbidden_item(stdout, tail_unseen=False)
    assert not _retained_prefix_proves_no_forbidden_item(
        stdout, tail_unseen=True
    )
    assert not _retained_prefix_proves_no_forbidden_item(
        stdout.rstrip(b"\n"), tail_unseen=False
    )
    assert not _retained_prefix_proves_no_forbidden_item(
        _tool_line() + stdout, tail_unseen=False
    )


def _config_warning_line() -> bytes:
    event = {
        "type": "item.completed",
        "item": {
            "id": "item_0",
            "type": "error",
            "message": (
                "Codex is ignoring 1 unrecognized configuration "
                "setting. Check for typos or deprecated settings.\n"
                "  session-flags: `features.code_mode_mcp_result_dedup` "
                "is ignored."
            ),
        },
    }
    return json.dumps(event).encode() + b"\n"


def test_config_warning_item_does_not_reject_a_completed_turn() -> None:
    stdout = _config_warning_line() + _success_stdout("ok")
    response = _interpret(_captured(exit_code=0, stdout=stdout))
    assert response.text == "ok"


def test_config_warning_does_not_hide_a_command_item() -> None:
    stdout = _config_warning_line() + _tool_line() + _success_stdout("ok")
    with pytest.raises(CodexCliIsolationError) as caught:
        _interpret(_captured(exit_code=0, stdout=stdout))
    assert caught.value.terminal is True
    assert "command_execution" in str(caught.value)


def test_non_warning_error_item_is_still_isolation() -> None:
    event = {
        "type": "item.completed",
        "item": {
            "id": "item_2",
            "type": "error",
            "message": "Falling back from WebSockets to HTTPS transport.",
        },
    }
    stdout = json.dumps(event).encode() + b"\n" + _success_stdout("ok")
    with pytest.raises(CodexCliIsolationError) as caught:
        _interpret(_captured(exit_code=0, stdout=stdout))
    assert caught.value.terminal is True
    assert "error" in str(caught.value)


def test_warning_text_with_a_command_field_is_not_benign() -> None:
    event = {
        "type": "item.completed",
        "item": {
            "id": "item_0",
            "type": "error",
            "command": "ls",
            "message": (
                "Codex is ignoring 1 unrecognized configuration setting."
            ),
        },
    }
    stdout = json.dumps(event).encode() + b"\n" + _success_stdout("ok")
    with pytest.raises(CodexCliIsolationError) as caught:
        _interpret(_captured(exit_code=0, stdout=stdout))
    assert caught.value.terminal is True


def _agent_message_cut_at_byte_71() -> bytes:
    """JSONL prefix whose byte 71 falls inside a multi-byte character.

    The full line is valid UTF-8. The cut keeps the first byte of U+00E9
    and drops the second, which is what a byte cap does mid-character.
    """
    prefix = (
        b'{"type":"item.completed","item":{"type":"agent_message","text":"'
    )
    assert len(prefix) <= 70
    pad = b"x" * (70 - len(prefix))
    line = prefix + pad + "é".encode() + b'"}}'
    assert line.decode("utf-8")
    cut = line[:71]
    with pytest.raises(UnicodeDecodeError):
        cut.decode("utf-8")
    return cut


def test_truncated_multibyte_cut_still_rejects_the_tool_item() -> None:
    stdout = _tool_line() + _agent_message_cut_at_byte_71()
    with pytest.raises(CodexCliIsolationError) as caught:
        _interpret(
            _captured(
                exit_code=None,
                stdout=stdout,
                truncated=True,
            )
        )
    assert caught.value.terminal is True
    assert "command_execution" in str(caught.value)
    # ``_parse_success`` also decodes strictly before its tool scan.
    with pytest.raises(CodexCliIsolationError) as parsed:
        _parse_success(stdout)
    assert parsed.value.terminal is True


def test_code_mode_and_shell_features_are_disabled_on_argv() -> None:
    argv = build_codex_exec_argv((str(FAKE),), "gpt-5.2")
    for override in EXECUTION_DISABLE_OVERRIDES:
        assert override in argv
    for key in PINNED_EXECUTION_FEATURE_KEYS:
        assert f"features.{key}=false" in argv
        assert f"features.{key}=true" not in argv
    for key in EXECUTION_FEATURE_KEYS:
        if key not in PINNED_EXECUTION_FEATURE_KEYS:
            assert f"features.{key}=false" not in argv
    for key in (
        "shell_tool",
        "unified_exec",
        "unified_exec_tty",
        "code_mode",
        "code_mode_host",
        "code_mode_only",
    ):
        assert f"features.{key}=false" in argv
    assert "experimental_use_unified_exec_tool=false" in argv
    assert "features.code_mode_mcp_result_dedup=false" not in argv


def test_dropped_execution_override_refuses_before_spawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patched = tuple(
        item
        for item in ISOLATION_OVERRIDES
        if item != "features.code_mode=false"
    )
    monkeypatch.setattr(codex_cli_adapter, "ISOLATION_OVERRIDES", patched)
    with pytest.raises(CodexCliDisabled, match="features.code_mode=false"):
        build_codex_exec_argv((str(FAKE),), "gpt-5.2")


def test_execution_feature_set_true_refuses_argv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patched = tuple(
        (
            "features.code_mode_host=true"
            if item == "features.code_mode_host=false"
            else item
        )
        for item in ISOLATION_OVERRIDES
    )
    monkeypatch.setattr(codex_cli_adapter, "ISOLATION_OVERRIDES", patched)
    with pytest.raises(CodexCliDisabled, match="code_mode_host"):
        build_codex_exec_argv((str(FAKE),), "gpt-5.2")


def test_fake_feature_list_matches_pinned_keys() -> None:
    completed = subprocess.run(
        [sys.executable, str(FAKE), "features", "list"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    names = [line.split()[0] for line in completed.stdout.splitlines()]
    assert tuple(names) == PINNED_FEATURE_KEYS


def test_listed_feature_is_disabled_even_when_0_163_lacks_it() -> None:
    recognized = frozenset(
        [*PINNED_FEATURE_KEYS, "code_mode_mcp_result_dedup"]
    )
    argv = build_codex_exec_argv(
        (str(FAKE),), "gpt-5.2", recognized_features=recognized
    )
    assert "features.code_mode_mcp_result_dedup=false" in argv
    assert "features.shell_tool=false" in argv


def test_feature_list_missing_shell_tool_refuses() -> None:
    recognized = frozenset(
        key for key in PINNED_FEATURE_KEYS if key != "shell_tool"
    )
    with pytest.raises(CodexCliDisabled, match="shell_tool") as caught:
        build_codex_exec_argv(
            (str(FAKE),),
            "gpt-5.2",
            recognized_features=recognized,
        )
    assert caught.value.invoked is False


def test_features_list_probe_omits_unlisted_keys(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "LLM_NOMIC_FAKE_CODEX_FEATURES",
        ",".join([*PINNED_FEATURE_KEYS, "code_mode_mcp_result_dedup"]),
    )
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    assert adapter.run("user\nhello").text == "ok"
    saved = _records(record_dir)
    assert len(saved) == 1
    argv = saved[0]["argv"]
    assert isinstance(argv, list)
    assert "features" not in argv
    assert "features.code_mode_mcp_result_dedup=false" in argv
    assert "features.shell_tool=false" in argv


def test_features_list_failure_refuses_and_is_not_retried(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_FEATURES_LIST", "fail")
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    with pytest.raises(CodexCliIsolationError) as caught:
        adapter.run("user\nhello")
    assert caught.value.terminal is True
    assert caught.value.invoked is False
    assert classify_provider_error(caught.value) == "terminal"
    assert _records(record_dir) == []
    assert (record_dir / "features-list-attempts").read_text(
        encoding="utf-8"
    ) == "2"


@pytest.mark.parametrize("mode", ["garbage", "fail"])
def test_unreadable_feature_list_does_not_spawn_exec(
    mode: str,
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_FEATURES_LIST", mode)
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    with pytest.raises(CodexCliIsolationError) as caught:
        adapter.run("user\nhello")
    assert caught.value.terminal is True
    assert _records(record_dir) == []


def test_feature_list_retries_once_then_uses_the_list(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_FEATURES_LIST", "fail_once")
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    assert adapter.run("user\nhello").text == "ok"
    assert len(_records(record_dir)) == 1
    assert (record_dir / "features-list-attempts").read_text(
        encoding="utf-8"
    ) == "2"


def test_feature_probe_is_cached_until_the_executable_changes(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    assert adapter.run("user\none").text == "ok"
    assert adapter.run("user\ntwo").text == "ok"
    assert (record_dir / "features-list-attempts").read_text(
        encoding="utf-8"
    ) == "1"
    os.utime(FAKE, None)
    assert adapter.run("user\nthree").text == "ok"
    assert (record_dir / "features-list-attempts").read_text(
        encoding="utf-8"
    ) == "2"


def test_feature_probe_timeout_stays_inside_the_call_deadline(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_FEATURES_LIST", "sleep")
    adapter = _adapter(codex_home, monkeypatch=monkeypatch, timeout=0.6)
    started = time.monotonic()
    with pytest.raises(CodexCliIsolationError) as caught:
        adapter.run("user\nhello")
    elapsed = time.monotonic() - started
    assert elapsed < 3
    assert caught.value.terminal is True
    assert caught.value.invoked is False
    parent = int((record_dir / "sleep-parent.pid").read_text(encoding="utf-8"))
    child = int((record_dir / "sleep-child.pid").read_text(encoding="utf-8"))
    _assert_gone(parent)
    _assert_gone(child)
    assert _records(record_dir) == []


def test_deadline_spent_in_the_feature_probe_does_not_count_as_exec(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def consume_deadline(
        _executable: object, *, deadline: float | None
    ) -> frozenset[str]:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            time.sleep(0.02)
        return frozenset(PINNED_FEATURE_KEYS)

    monkeypatch.setattr(
        codex_cli_adapter, "recognized_feature_names", consume_deadline
    )
    adapter = _adapter(codex_home, monkeypatch=monkeypatch, timeout=0.3)
    with pytest.raises(CodexCliTimeoutError) as caught:
        adapter.run("user\nhello")
    assert caught.value.invoked is False
    assert "feature probe" in str(caught.value)
    assert caught.value.terminal is False
    model = ModelDefinition(
        id="codex-cli",
        provider="openai_codex_cli",
        api_model_id="gpt-5.2",
        env_key_name=None,
    )
    client = CodexCliApiClient(
        model,
        CodexCliSettings(
            executable=(str(FAKE),),
            codex_home=codex_home,
            model="gpt-5.2",
            wall_timeout_seconds=0.3,
        ),
    )
    result = client.get_completion([ChatMessage(role="user", content="hello")])
    assert result.provider_call_sent is False
    assert result.error_kind == "timeout"
    assert result.text is None
    assert _records(record_dir) == []


def test_listed_tool_features_are_disabled(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extra = (
        "sleep_tool",
        "plugins",
        "browser_use",
        "computer_use",
        "image_generation",
        "custom_tool",
    )
    monkeypatch.setenv(
        "LLM_NOMIC_FAKE_CODEX_FEATURES",
        ",".join([*PINNED_FEATURE_KEYS, *extra, "fast_mode"]),
    )
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    assert adapter.run("user\nhello").text == "ok"
    argv = _records(record_dir)[0]["argv"]
    assert isinstance(argv, list)
    for key in extra:
        assert f"features.{key}=false" in argv
    assert "features.fast_mode=false" not in argv
    assert "features.shell_tool=false" in argv


def test_probed_feature_list_that_drops_shell_tool_does_not_spawn(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = [key for key in PINNED_FEATURE_KEYS if key != "shell_tool"]
    monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_FEATURES", ",".join(names))
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    with pytest.raises(CodexCliDisabled, match="shell_tool") as caught:
        adapter.run("user\nhello")
    assert caught.value.invoked is False
    assert _records(record_dir) == []


def test_code_mode_table_enabled_true_refuses() -> None:
    overrides = (*ISOLATION_OVERRIDES, "features.code_mode.enabled=true")
    with pytest.raises(CodexCliDisabled, match="code_mode.enabled=true"):
        confirm_execution_disabled(overrides)


def test_user_config_toml_does_not_count_as_a_pinning_policy(
    codex_home: Path,
) -> None:
    assert (codex_home / "config.toml").is_file()
    reject_pinning_execution_policy(codex_home)


@pytest.mark.parametrize("name", CODEX_HOME_POLICY_NAMES)
def test_pinning_policy_file_refuses_before_spawn(
    name: str,
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = codex_home / name
    target.write_text(
        "features.shell_tool = true\ncanary-policy-body\n",
        encoding="utf-8",
    )
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    with pytest.raises(CodexCliDisabled, match="can pin") as caught:
        adapter.run("user\nhello")
    message = str(caught.value)
    assert caught.value.invoked is False
    assert str(target) in message
    assert name in message
    assert "docs/LIVE_RUN.md" in message
    assert "Cloud cache check before the live game" in message
    if name in {
        "cloud-requirements-cache.json",
        "cloud-config-bundle-cache.json",
    }:
        assert "Deleting this cache is not a recovery" in message
        assert "filesystem isolation" in message
    assert "canary-policy-body" not in message
    assert "shell_tool = true" not in message
    assert _records(record_dir) == []


def test_policy_file_contents_are_not_read(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = codex_home / "requirements.toml"
    target.write_text("canary-policy-body\n", encoding="utf-8")
    target.chmod(0)
    try:
        adapter = _adapter(codex_home, monkeypatch=monkeypatch)
        with pytest.raises(CodexCliDisabled, match="can pin") as caught:
            adapter.run("user\nhello")
    finally:
        target.chmod(0o600)
    assert "canary-policy-body" not in str(caught.value)
    assert caught.value.terminal is True
    assert _records(record_dir) == []


def test_policy_symlink_is_not_followed(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    link = codex_home / "managed_config.toml"
    link.symlink_to(codex_home / "auth.json")
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    with pytest.raises(CodexCliDisabled, match="can pin") as caught:
        adapter.run("user\nhello")
    assert CANARY not in str(caught.value)
    assert _records(record_dir) == []


def test_unreadable_policy_path_refuses_before_spawn(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    codex_home.chmod(0)
    try:
        with pytest.raises(
            CodexCliDisabled, match="could not be listed"
        ) as caught:
            adapter.run("user\nhello")
    finally:
        codex_home.chmod(0o700)
    assert CANARY not in str(caught.value)
    assert caught.value.invoked is False
    assert _records(record_dir) == []


def test_namespaced_managed_config_refuses_before_spawn(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = codex_home / "managed-config-acme.json"
    target.write_text("canary-policy-body\n" + CANARY + "\n", encoding="utf-8")
    target.chmod(0)
    try:
        adapter = _adapter(codex_home, monkeypatch=monkeypatch)
        with pytest.raises(CodexCliDisabled, match="can pin") as caught:
            adapter.run("user\nhello")
    finally:
        target.chmod(0o600)
    message = str(caught.value)
    assert caught.value.invoked is False
    assert target.name in message
    assert "docs/LIVE_RUN.md" in message
    assert "Deleting this cache is not a recovery" in message
    assert "canary-policy-body" not in message
    assert CANARY not in message
    assert _records(record_dir) == []


def test_namespaced_managed_config_symlink_is_not_opened(
    codex_home: Path,
    record_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    link = codex_home / "managed-config-acme.json"
    link.symlink_to(codex_home / "auth.json")
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    with pytest.raises(CodexCliDisabled, match="can pin") as caught:
        adapter.run("user\nhello")
    assert CANARY not in str(caught.value)
    assert link.name in str(caught.value)
    assert _records(record_dir) == []


def test_near_miss_names_are_not_managed_config_caches(
    codex_home: Path,
) -> None:
    (codex_home / "managed-config.json").write_text("nope\n", encoding="utf-8")
    (codex_home / "managed-config-notes.txt").write_text(
        "nope\n", encoding="utf-8"
    )
    # docs/LIVE_RUN.md lists CODEX_HOME with maxdepth 1. The cache
    # CloudConfigBundleCache writes is a top-level name, so a nested
    # file is not that cache.
    nested = codex_home / "nested"
    nested.mkdir()
    (nested / "managed-config-hidden.json").write_text(
        "nope\n", encoding="utf-8"
    )
    reject_pinning_execution_policy(codex_home)


def test_missing_codex_home_has_no_namespaced_cache(tmp_path: Path) -> None:
    reject_pinning_execution_policy(tmp_path / "gone")


def test_unreadable_codex_home_directory_refuses(tmp_path: Path) -> None:
    home = tmp_path / "codex-home"
    home.mkdir()
    home.chmod(0)
    try:
        with pytest.raises(CodexCliDisabled, match="could not be listed"):
            reject_pinning_execution_policy(home)
    finally:
        home.chmod(0o700)


def test_system_requirements_file_refuses_before_spawn(
    codex_home: Path,
    record_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = tmp_path / "requirements.toml"
    policy.write_text(
        "features.code_mode = true\ncanary-system-policy\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        codex_cli_adapter,
        "system_execution_policy_paths",
        lambda: (policy,),
    )
    adapter = _adapter(codex_home, monkeypatch=monkeypatch)
    with pytest.raises(CodexCliDisabled, match="can pin") as caught:
        adapter.run("user\nhello")
    assert "canary-system-policy" not in str(caught.value)
    assert _records(record_dir) == []


def test_unix_system_policy_paths_are_the_pinning_files() -> None:
    assert system_execution_policy_paths() == (
        Path("/etc/codex/requirements.toml"),
        Path("/etc/codex/managed_config.toml"),
    )


def test_windows_system_requirements_path() -> None:
    assert pure_system_execution_policy_paths("nt", r"D:\ProgramData") == (
        PureWindowsPath(r"D:\ProgramData\OpenAI\Codex\requirements.toml"),
    )
    assert pure_system_execution_policy_paths("nt", None) == (
        PureWindowsPath(r"C:\ProgramData\OpenAI\Codex\requirements.toml"),
    )
