"""Offline P0d.2 tests for the Antigravity CLI (`agy`) adapter.

The fake executable is ``tests/fixtures/fake_agy.py`` and records
what it received. Those records are compared with the Google
API-path input for the same engine messages. No real provider
binary is executed.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from google.genai import types as google_types

from src.nomic_engine.data_models import ChatMessage, ModelDefinition
from src.nomic_engine.llm.agy_cli_adapter import (
    AGY_DENY_RULES,
    AGY_REQUIRED_DISABLE_FLAGS,
    PROVIDER,
    AgyCliAdapter,
    documented_agy_login_commands,
    validate_agy_fresh_sequence,
    validate_agy_invocation,
)
from src.nomic_engine.llm.api_clients import GoogleApiClient, create_api_client
from src.nomic_engine.llm.cli_contract import (
    CliContractError,
    CliInvocationRecord,
    api_path_input_from_messages,
)
from src.nomic_engine.usage_budget import (
    UsageBudget,
    UsageBudgetExceeded,
    UsageBudgetGuard,
)
from src.nomic_engine.utils.loaders import load_model_library

_FAKE_AGY = Path(__file__).resolve().parents[3] / "fixtures" / "fake_agy.py"
_REPO_ROOT = Path(__file__).resolve().parents[4]


def _messages() -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content="You are a Nomic player."),
        ChatMessage(role="user", content="Propose a rule."),
        ChatMessage(role="assistant", content="I propose rule 301."),
        ChatMessage(role="user", content="Discuss the proposal."),
    ]


def _offline_fake_agy() -> Path:
    """Return the identified offline fixture. It is not named ``agy``."""
    return _FAKE_AGY.resolve()


def _adapter(
    tmp_path: Path,
    *,
    extra_env: dict[str, str] | None = None,
    timeout_seconds: float = 10.0,
    max_stdout_bytes: int = 1_048_576,
    max_stderr_bytes: int = 1_048_576,
    usage_guard: UsageBudgetGuard | None = None,
    enabled: bool = True,
) -> AgyCliAdapter:
    return AgyCliAdapter(
        _offline_fake_agy(),
        enabled=enabled,
        extra_env=extra_env,
        timeout_seconds=timeout_seconds,
        max_stdout_bytes=max_stdout_bytes,
        max_stderr_bytes=max_stderr_bytes,
        usage_guard=usage_guard,
    )


def _google_prompt_messages(
    contents: list[google_types.Content],
) -> list[dict[str, str]]:
    captured: list[dict[str, str]] = []
    for item in contents:
        role = "assistant" if item.role == "model" else str(item.role)
        parts = item.parts or []
        text = parts[0].text if parts else ""
        captured.append({"role": role, "content": text or ""})
    return captured


def _capture_google_input(
    monkeypatch: pytest.MonkeyPatch,
    messages: list[ChatMessage],
) -> tuple[str | None, list[dict[str, str]]]:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    model = ModelDefinition(
        id="gemini-2.5-pro",
        provider="google",
        api_model_id="gemini-2.5-pro",
        env_key_name="GOOGLE_API_KEY",
    )
    mock_response = MagicMock()
    mock_response.text = "ok"
    with patch(
        "src.nomic_engine.llm.api_clients.genai.Client"
    ) as mock_client_class:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_client_class.return_value = mock_client
        GoogleApiClient(model).get_completion(messages)
        kwargs = mock_client.models.generate_content.call_args.kwargs
    config = kwargs.get("config") or {}
    system = config.get("system_instruction")
    contents = kwargs["contents"]
    return system, _google_prompt_messages(contents)


def _record_from_adapter(record: CliInvocationRecord) -> dict[str, object]:
    prompt = record.argv[record.argv.index("-p") + 1]
    payload = json.loads(prompt)
    assert isinstance(payload, dict)
    return payload


def test_adapter_is_disabled_by_default() -> None:
    with pytest.raises(CliContractError, match="disabled by default"):
        AgyCliAdapter(_offline_fake_agy())


def test_adapter_refuses_path_lookup_of_agy() -> None:
    with pytest.raises(CliContractError, match="absolute path"):
        AgyCliAdapter("agy", enabled=True)


def test_default_game_path_does_not_select_agy_provider() -> None:
    library = load_model_library()
    providers = {model.provider for model in library.models}
    ids = {model.id for model in library.models}
    assert PROVIDER not in providers
    assert "agy" not in ids
    assert "google_agy_cli" not in ids
    model = ModelDefinition(
        id="agy-cli",
        provider=PROVIDER,
        api_model_id="gemini-2.5-flash",
        env_key_name=None,
    )
    with pytest.raises(ValueError, match="disabled by default"):
        create_api_client(model)


def test_documented_login_routes_are_the_only_auth_commands() -> None:
    assert documented_agy_login_commands() == (
        "agy login",
        "agy login --no-browser",
        "agy login --status",
    )


def test_paid_fallback_env_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CliContractError, match="paid fallback"):
        _adapter(tmp_path, extra_env={"GEMINI_API_KEY": "secret"})


def test_fresh_stateless_process_per_call(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    first = adapter.invoke(_messages())
    second = adapter.invoke(_messages())
    validate_agy_fresh_sequence([first, second])
    assert first.pid != second.pid
    assert first.invocation_id != second.invocation_id
    assert first.cwd != second.cwd
    assert first.env["HOME"] != second.env["HOME"]
    for record in (first, second):
        assert Path(record.argv[0]).name == "fake_agy.py"
        joined = " ".join(record.argv)
        assert "--continue" not in record.argv
        assert "-c" not in record.argv
        assert "--conversation" not in record.argv
        assert "--resume" not in record.argv
        assert "resume" not in joined
        assert record.stdin == ""
        assert "SESSION_ID" not in record.env
        assert "CLI_MEMORY_FILE" not in record.env


def test_isolated_cwd_home_and_gemini_canaries(tmp_path: Path) -> None:
    record = _adapter(tmp_path).invoke(_messages())
    assert record.cwd != str(_REPO_ROOT)
    assert not Path(record.cwd).resolve().is_relative_to(_REPO_ROOT)
    home = Path(record.env["HOME"]).resolve()
    assert home != Path.home().resolve()
    blob = "\n".join(
        [*record.argv, *record.env.keys(), *record.env.values(), record.stdin]
    )
    assert "GEMINI.md" not in blob
    assert "AGENTS.md" not in blob
    assert "CLAUDE.md" not in blob
    assert ".gemini" not in blob
    assert "GOOGLE_API_KEY" not in record.env
    assert "GEMINI_API_KEY" not in record.env


def test_tools_mcp_hooks_and_web_are_disabled(tmp_path: Path) -> None:
    record = _adapter(tmp_path).invoke(_messages())
    for flag in AGY_REQUIRED_DISABLE_FLAGS:
        assert flag in record.argv
    assert "--dangerously-skip-permissions" not in record.argv
    settings = json.loads(record.argv[record.argv.index("--settings") + 1])
    assert settings["permissions"]["deny"] == list(AGY_DENY_RULES)
    assert "allow" not in settings["permissions"]
    assert record.env["LLM_NOMIC_CLI_TOOLS"] == "disabled"
    assert record.env["LLM_NOMIC_CLI_MCP"] == "disabled"
    assert record.env["LLM_NOMIC_CLI_HOOKS"] == "disabled"
    assert record.env["LLM_NOMIC_CLI_WEB"] == "disabled"
    validate_agy_invocation(record)


def test_prompt_bytes_match_google_api_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    messages = _messages()
    record = _adapter(tmp_path).invoke(messages)
    google_system, google_messages = _capture_google_input(
        monkeypatch, messages
    )
    api_input = api_path_input_from_messages(messages)
    payload = _record_from_adapter(record)
    assert payload["system_instruction"] == (google_system or "")
    assert payload["system_instruction"] == (
        api_input.system_instructions or ""
    )
    assert payload["contents"] == google_messages
    assert payload["contents"] == [
        msg.model_dump() for msg in api_input.prompt_messages
    ]
    assert record.argv[record.argv.index("-p") + 1] == json.dumps(
        {
            "system_instruction": api_input.system_instructions or "",
            "contents": [
                msg.model_dump() for msg in api_input.prompt_messages
            ],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def test_oversized_prompt_fails_before_launch() -> None:
    adapter = AgyCliAdapter(_offline_fake_agy(), enabled=True)
    ok = adapter.invoke(
        [
            ChatMessage(role="system", content="You are a Nomic player."),
            ChatMessage(role="user", content="x" * 100_000),
        ]
    )
    assert ok.usage_available is True
    with pytest.raises(CliContractError, match="argv token limit"):
        adapter.invoke(
            [
                ChatMessage(role="system", content="You are a Nomic player."),
                ChatMessage(role="user", content="x" * 140_000),
            ]
        )


def test_missing_usage_is_unavailable_and_stops_next_call(
    tmp_path: Path,
) -> None:
    guard = UsageBudgetGuard(UsageBudget(max_total_tokens_per_game=1000))
    adapter = _adapter(
        tmp_path,
        extra_env={"LLM_NOMIC_FAKE_OMIT_USAGE": "1"},
        usage_guard=guard,
    )
    record = adapter.invoke(_messages())
    assert record.usage_available is False
    assert record.input_tokens is None
    assert record.output_tokens is None
    assert guard.unavailable_calls == 1
    assert guard.known_total_tokens == 0
    with pytest.raises(UsageBudgetExceeded, match="unavailable"):
        adapter.invoke(_messages())
    assert guard.calls == 1


def test_valueless_adapter_flag_cannot_hide_mcp_or_resume() -> None:
    argv = [
        "/tmp/agy",
        "-p",
        '{"system_instruction":"","contents":[]}',
        "--output-format",
        "json",
        "--input-format",
        "text",
        "--model",
        "gemini-2.5-flash",
        "--settings",
        json.dumps(
            {"permissions": {"deny": list(AGY_DENY_RULES)}},
            separators=(",", ":"),
        ),
        "--print-timeout",
        "0s",
        "--disable-slash-commands",
        "--mcp",
        "--no-server",
        "--sandbox",
    ]
    record = CliInvocationRecord(
        argv=argv,
        cwd="/tmp/llm-nomic-isolated-cwd",
        env={
            "HOME": "/tmp/llm-nomic-isolated-home",
            "LLM_NOMIC_CLI_TOOLS": "disabled",
            "LLM_NOMIC_CLI_MCP": "disabled",
            "LLM_NOMIC_CLI_HOOKS": "disabled",
            "LLM_NOMIC_CLI_WEB": "disabled",
        },
        stdin="",
        pid=11,
        invocation_id="call-1",
        started_at="2026-12-23T00:00:00.000Z",
    )
    with pytest.raises(CliContractError, match="enables a tool"):
        validate_agy_invocation(record)

    resume_argv = [token if token != "--mcp" else "--resume" for token in argv]
    resume_record = record.model_copy(update={"argv": resume_argv})
    with pytest.raises(CliContractError, match="forbidden flag"):
        validate_agy_invocation(resume_record)


def test_continue_and_stream_json_fail_contract(tmp_path: Path) -> None:
    record = _adapter(tmp_path).invoke(_messages())
    continued = record.model_copy(
        update={"argv": [*record.argv, "--continue"]}
    )
    with pytest.raises(CliContractError, match="forbidden flag"):
        validate_agy_invocation(continued)
    streamed = list(record.argv)
    streamed[streamed.index("--input-format") + 1] = "stream-json"
    streamed_record = record.model_copy(update={"argv": streamed})
    with pytest.raises(CliContractError, match="stream-json"):
        validate_agy_invocation(streamed_record)
    second = record.model_copy(
        update={
            "pid": record.pid + 1,
            "invocation_id": "call-2",
            "cwd": record.cwd + "-2",
            "env": {**record.env, "HOME": record.env["HOME"] + "-2"},
        }
    )
    with pytest.raises(CliContractError, match="stream-json"):
        validate_agy_fresh_sequence([streamed_record, second])


def test_nonempty_stdin_and_duplicate_prompt_fail_contract(
    tmp_path: Path,
) -> None:
    record = _adapter(tmp_path).invoke(_messages())
    with pytest.raises(CliContractError, match="stdin"):
        validate_agy_invocation(
            record.model_copy(update={"stdin": '[{"role":"user"}]'})
        )
    combined = [*record.argv, "--prompt", "other"]
    with pytest.raises(CliContractError, match="exactly one prompt"):
        validate_agy_invocation(record.model_copy(update={"argv": combined}))


def test_arbitrary_absolute_executable_is_refused_without_launch(
    tmp_path: Path,
) -> None:
    launched = tmp_path / "launched.txt"
    dummy = tmp_path / "harmless_dummy"
    dummy.write_text(
        "#!/bin/sh\n" f"printf launched > {launched}\n",
        encoding="utf-8",
    )
    dummy.chmod(dummy.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(CliContractError, match="offline fake fixture"):
        AgyCliAdapter(dummy, enabled=True)
    assert not launched.exists()

    marked = tmp_path / "marked_dummy"
    marked.write_text(
        "#!/bin/sh\n"
        "# LLM_NOMIC_OFFLINE_FAKE_AGY\n"
        f"printf launched > {launched}\n",
        encoding="utf-8",
    )
    marked.chmod(marked.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(CliContractError, match="offline fake fixture"):
        adapter = AgyCliAdapter(marked, enabled=True)
        adapter.invoke(_messages())
    assert not launched.exists()

    copied = tmp_path / "copied_fake_agy.py"
    shutil.copy(_FAKE_AGY, copied)
    copied.chmod(copied.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(CliContractError, match="offline fake fixture"):
        AgyCliAdapter(copied, enabled=True)

    linked = tmp_path / "linked_fake_agy.py"
    linked.symlink_to(_FAKE_AGY.resolve())
    AgyCliAdapter(linked, enabled=True)

    named = tmp_path / "agy"
    shutil.copy(_FAKE_AGY, named)
    named.chmod(named.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(CliContractError, match="offline fake fixture"):
        AgyCliAdapter(named, enabled=True)

    named_link = tmp_path / "agy-link" / "agy"
    named_link.parent.mkdir()
    named_link.symlink_to(_FAKE_AGY.resolve())
    with pytest.raises(CliContractError, match="provider binary"):
        AgyCliAdapter(named_link, enabled=True)


def test_agy_checked_in_fixture_modified_after_construction_is_refused() -> (
    None
):
    original = _FAKE_AGY.read_bytes()
    adapter = AgyCliAdapter(_offline_fake_agy(), enabled=True)
    try:
        _FAKE_AGY.write_bytes(original + b"\n# mutated checked-in fixture\n")
        with pytest.raises(CliContractError, match="offline fake fixture"):
            adapter.invoke(_messages())
    finally:
        _FAKE_AGY.write_bytes(original)


def test_agy_launch_uses_private_verified_copy(tmp_path: Path) -> None:
    record = _adapter(tmp_path).invoke(_messages())
    launched = Path(record.argv[0]).resolve()
    assert launched.name == "fake_agy.py"
    assert launched != _FAKE_AGY.resolve()
    assert not launched.exists()


def test_timeout_reaps_fake_agy_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    adapter = _adapter(
        tmp_path,
        extra_env={
            "LLM_NOMIC_FAKE_HANG": "1",
            "LLM_NOMIC_FAKE_GRANDCHILD_PID_FILE": str(pid_file),
        },
        timeout_seconds=1.5,
    )
    with pytest.raises(CliContractError, match="timed out"):
        adapter.invoke(_messages())
    grandchild = _wait_for_pid_file(pid_file)
    _wait_until_gone(grandchild)


def _pid_is_gone(pid: int) -> bool:
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False
    try:
        text = status_path.read_text(encoding="utf-8")
    except OSError:
        return True
    for line in text.splitlines():
        if line.startswith("State:"):
            state = line.split()[1]
            # A zombie is already dead. Reaping that orphan depends on
            # the host PID 1 reaper, so leftover Z is not treated as live.
            return False if state in {"R", "S", "D", "T"} else True
    return False


def _wait_for_pid_file(path: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return int(text)
        time.sleep(0.05)
    raise AssertionError(f"grandchild pid file was not written: {path}")


def _wait_until_gone(pid: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _pid_is_gone(pid):
            return
        time.sleep(0.05)
    raise AssertionError(f"process {pid} was still alive or a zombie")


def test_cancel_reaps_fake_agy_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    adapter = _adapter(
        tmp_path,
        extra_env={
            "LLM_NOMIC_FAKE_HANG": "1",
            "LLM_NOMIC_FAKE_GRANDCHILD_PID_FILE": str(pid_file),
        },
        timeout_seconds=15.0,
    )
    cancel_event = threading.Event()
    error: list[BaseException] = []

    def _run() -> None:
        try:
            adapter.invoke(_messages(), cancel_event=cancel_event)
        except Exception as exc:
            error.append(exc)

    thread = threading.Thread(target=_run)
    thread.start()
    grandchild = _wait_for_pid_file(pid_file)
    cancel_event.set()
    thread.join(timeout=8)
    assert not thread.is_alive()
    assert error
    assert isinstance(error[0], CliContractError)
    _wait_until_gone(grandchild)
