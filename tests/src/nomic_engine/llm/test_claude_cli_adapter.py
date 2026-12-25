"""Offline P0d.1 tests for the disabled-by-default Claude CLI adapter.

A fake executable named ``claude`` records what it received. Those
records are compared with the Anthropic API-path input for the same
engine messages. No real provider binary is executed and no live or
paid model call is made.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.nomic_engine.data_models import (
    ChatMessage,
    ModelDefinition,
    UsageBudget,
)
from src.nomic_engine.llm.api_clients import (
    AnthropicApiClient,
    create_api_client,
)
from src.nomic_engine.llm.claude_cli_adapter import (
    CLAUDE_DISABLE_ENV,
    CLAUDE_DOCUMENTED_FLAGS,
    CLAUDE_STATE_DIRNAME,
    CLAUDE_VALUED_FLAGS,
    CLAUDE_VALUELESS_FLAGS,
    DOCUMENTED_AUTH_ROUTES,
    PROVIDER_NAME,
    AuthRoute,
    ClaudeCliAdapter,
    assert_claude_prompt_fidelity,
    default_game_selects_claude_cli,
    installed_claude_binary,
    plan_claude_invocation,
    select_claude_cli_adapter,
    validate_claude_fresh_sequence,
    validate_claude_invocation,
)
from src.nomic_engine.llm.cli_contract import (
    CliContractError,
    CliInvocationRecord,
    api_path_input_from_messages,
    parse_cli_usage,
)
from src.nomic_engine.llm.cli_isolation import (
    CANARY_CONTENT_PREFIX,
    assert_isolated_directories_clean,
    caller_home_directory,
    repository_root,
)
from src.nomic_engine.llm.cli_runner import OfflineCliRunner
from src.nomic_engine.usage_budget import (
    UsageBudgetExceeded,
    UsageBudgetGuard,
)
from src.nomic_engine.utils.loaders import load_model_library

_FAKE_CLAUDE_SOURCE = (
    Path(__file__).resolve().parents[3] / "fixtures" / "fake_claude.py"
)
_REPO_ROOT = Path(__file__).resolve().parents[4]


def _messages() -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="Hello!"),
    ]


def _history_messages() -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="Propose a rule."),
        ChatMessage(role="assistant", content='{"type":"ADD"}'),
        ChatMessage(role="user", content="Revise if needed."),
    ]


def _install_fake_claude(tmp_path: Path) -> Path:
    """Copy the stub to an executable named ``claude``."""
    destination = tmp_path / "claude"
    shutil.copy(_FAKE_CLAUDE_SOURCE, destination)
    destination.chmod(destination.stat().st_mode | stat.S_IEXEC)
    return destination


def _adapter(
    tmp_path: Path,
    *,
    extra_env: dict[str, str] | None = None,
    timeout_seconds: float = 10.0,
    usage_guard: UsageBudgetGuard | None = None,
) -> Any:
    return select_claude_cli_adapter(
        enabled=True,
        executable=_install_fake_claude(tmp_path),
        extra_env=extra_env,
        timeout_seconds=timeout_seconds,
        usage_guard=usage_guard,
    )


def _capture_anthropic_input(
    monkeypatch: pytest.MonkeyPatch,
    messages: list[ChatMessage],
) -> tuple[str | None, list[dict[str, str]]]:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    model = ModelDefinition(
        id="claude-sonnet-4-5",
        provider="anthropic",
        api_model_id="claude-sonnet-4-5",
        env_key_name="ANTHROPIC_API_KEY",
    )
    mock_text = MagicMock()
    mock_text.text = "ok"
    mock_response = MagicMock()
    mock_response.content = [mock_text]
    with patch(
        "src.nomic_engine.llm.api_clients.anthropic.Anthropic"
    ) as mock_anthropic:
        mock_client = MagicMock()
        mock_http = MagicMock()
        mock_http.parse.return_value = mock_response
        mock_client.messages.with_raw_response.create.return_value = mock_http
        mock_anthropic.return_value = mock_client
        AnthropicApiClient(model).get_completion(messages)
        kwargs = mock_client.messages.with_raw_response.create.call_args.kwargs
    system = kwargs.get("system")
    captured_messages = kwargs["messages"]
    return system, captured_messages


def _planned_record(
    argv: list[str] | None = None,
    *,
    stdin: str | None = None,
    env: dict[str, str] | None = None,
) -> CliInvocationRecord:
    api_input = api_path_input_from_messages(_messages())
    planned_argv, planned_stdin = plan_claude_invocation(
        api_input, executable_argv=["/tmp/fake-claude/claude"]
    )
    isolated_home = "/tmp/llm-nomic-claude-home"
    recorded_env = {
        "HOME": isolated_home,
        "PATH": "/usr/bin",
        "LLM_NOMIC_CLI_TOOLS": "disabled",
        "LLM_NOMIC_CLI_MCP": "disabled",
        "LLM_NOMIC_CLI_HOOKS": "disabled",
        "LLM_NOMIC_CLI_WEB": "disabled",
        "CLAUDE_CONFIG_DIR": f"{isolated_home}/{CLAUDE_STATE_DIRNAME}",
        **CLAUDE_DISABLE_ENV,
    }
    if env:
        recorded_env.update(env)
    return CliInvocationRecord(
        argv=argv or planned_argv,
        cwd="/tmp/llm-nomic-claude-cwd",
        env=recorded_env,
        stdin=stdin if stdin is not None else planned_stdin,
        pid=11,
        invocation_id="inv-claude",
        started_at="2026-12-23T00:00:00.000Z",
    )


def test_adapter_is_disabled_by_default(tmp_path: Path) -> None:
    fake = _install_fake_claude(tmp_path)
    with pytest.raises(CliContractError, match="disabled by default"):
        select_claude_cli_adapter(
            enabled=False,
            executable=fake,
        )
    with pytest.raises(CliContractError, match="disabled by default"):
        select_claude_cli_adapter()
    with pytest.raises(CliContractError, match="disabled by default"):
        ClaudeCliAdapter(fake)


def test_default_game_path_does_not_select_claude_cli() -> None:
    library = load_model_library()
    assert all(model.provider != PROVIDER_NAME for model in library.models)
    assert all(
        not default_game_selects_claude_cli(model.provider)
        for model in library.models
    )
    assert default_game_selects_claude_cli(PROVIDER_NAME) is True
    assert default_game_selects_claude_cli("anthropic") is False
    model = ModelDefinition(
        id="claude-cli",
        provider=PROVIDER_NAME,
        api_model_id="claude-sonnet-4-5",
        env_key_name=None,
    )
    with pytest.raises(ValueError, match="disabled by default"):
        create_api_client(model)
    from src.nomic_engine.startup_validation import _validate_api_key

    error = _validate_api_key(model, "model")
    assert error is not None
    assert "disabled by default" in error


def test_shared_harness_still_refuses_claude_binary() -> None:
    with pytest.raises(CliContractError, match="provider binary"):
        OfflineCliRunner(["claude"])


def test_adapter_refuses_path_lookup_of_claude() -> None:
    with pytest.raises(CliContractError, match="explicit executable"):
        select_claude_cli_adapter(enabled=True, executable=None)
    with pytest.raises(CliContractError, match="existing file"):
        select_claude_cli_adapter(enabled=True, executable="claude")


def test_fake_claude_records_documented_disablement(tmp_path: Path) -> None:
    record = _adapter(tmp_path).invoke(_messages())
    assert Path(record.argv[0]).name == "claude"
    assert "--print" in record.argv
    assert "--bare" not in record.argv
    assert "--resume" not in record.argv
    assert "--continue" not in record.argv
    assert "--mcp-config" not in record.argv
    tools_at = record.argv.index("--tools")
    assert record.argv[tools_at + 1] == ""
    assert "--strict-mcp-config" in record.argv
    assert "--restricted" in record.argv
    assert "--no-chrome" in record.argv
    assert "--disable-slash-commands" in record.argv
    assert "--no-session-persistence" in record.argv
    for key, value in CLAUDE_DISABLE_ENV.items():
        assert record.env[key] == value
    assert "ANTHROPIC_API_KEY" not in record.env
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in record.env
    validate_claude_invocation(record)


def test_two_sequential_calls_are_fresh_processes(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    first = adapter.invoke(_messages())
    second = adapter.invoke(_history_messages())
    validate_claude_fresh_sequence([first, second])
    assert first.pid != second.pid
    assert first.invocation_id != second.invocation_id
    assert first.cwd != second.cwd
    assert first.env["HOME"] != second.env["HOME"]
    for record in (first, second):
        assert "--resume" not in record.argv
        assert "--session-id" not in record.argv
        assert "-r" not in record.argv
        assert "-c" not in record.argv


def test_isolated_cwd_and_home_do_not_load_project_files(
    tmp_path: Path,
) -> None:
    record = _adapter(tmp_path).invoke(_messages())
    cwd = Path(record.cwd)
    home = Path(record.env["HOME"])
    repo = repository_root()
    caller_home = caller_home_directory()
    assert cwd != repo
    assert not cwd.is_relative_to(repo)
    assert home != caller_home
    assert not home.is_relative_to(caller_home)
    blob = "\n".join([*record.argv, *record.env.values(), record.stdin])
    for name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md"):
        assert name not in blob
    assert ".claude/rules" not in blob
    assert CANARY_CONTENT_PREFIX not in blob
    assert not cwd.exists()
    assert not home.exists()


def test_prompt_bytes_match_anthropic_api_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _history_messages()
    record = _adapter(tmp_path).invoke(messages)
    assert_claude_prompt_fidelity(record, messages)
    system, api_messages = _capture_anthropic_input(monkeypatch, messages)
    system_at = record.argv.index("--system-prompt-file")
    assert Path(record.argv[system_at + 1]).name == "nomic-system-prompt.txt"
    assert "--system-prompt" not in record.argv
    assert record.system_prompt_file_text == (system or "")
    prompt = json.loads(record.stdin)
    assert prompt == api_messages
    reconstructed = [{"role": "system", "content": system or ""}]
    reconstructed.extend(prompt)
    expected = [{"role": "system", "content": system or ""}]
    expected.extend(api_messages)
    assert reconstructed == expected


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


def test_timeout_reaps_fake_claude_process_group(tmp_path: Path) -> None:
    adapter = _adapter(
        tmp_path,
        extra_env={"LLM_NOMIC_FAKE_HANG": "1"},
        timeout_seconds=0.4,
    )
    with pytest.raises(CliContractError, match="timed out"):
        adapter.invoke(_messages())


@pytest.mark.parametrize("print_flag", ["--print", "-p"])
@pytest.mark.parametrize("hidden_flag", ["--mcp-config", "--resume"])
def test_valueless_print_flag_cannot_hide_following_forbidden_flag(
    print_flag: str,
    hidden_flag: str,
) -> None:
    record = _planned_record()
    argv = list(record.argv)
    argv[argv.index("--print")] = print_flag
    argv.extend([hidden_flag, "hidden-value"])
    tampered = record.model_copy(update={"argv": argv})
    with pytest.raises(
        CliContractError,
        match="forbidden flag|enables a tool|undocumented invocation flag",
    ):
        validate_claude_invocation(tampered)


def test_print_flag_declared_valueless_does_not_consume_next_token() -> None:
    assert "--print" in CLAUDE_VALUELESS_FLAGS
    assert "-p" in CLAUDE_VALUELESS_FLAGS
    assert "--print" not in CLAUDE_VALUED_FLAGS
    assert "-p" not in CLAUDE_VALUED_FLAGS
    assert "--print" in CLAUDE_DOCUMENTED_FLAGS


def test_enabling_tools_or_mcp_fails_claude_contract() -> None:
    record = _planned_record()
    argv = list(record.argv)
    argv[argv.index("--tools") + 1] = "Bash"
    with pytest.raises(
        CliContractError, match="disable built-in tools|enables a tool"
    ):
        validate_claude_invocation(record.model_copy(update={"argv": argv}))
    mcp_argv = list(record.argv)
    mcp_argv.extend(["--mcp-config", "/tmp/mcp.json"])
    with pytest.raises(CliContractError, match="undocumented|enables a tool"):
        validate_claude_invocation(
            record.model_copy(update={"argv": mcp_argv})
        )


def test_offline_adapter_refuses_api_key_in_environment(
    tmp_path: Path,
) -> None:
    with pytest.raises(CliContractError, match="auth secrets"):
        select_claude_cli_adapter(
            enabled=True,
            executable=_install_fake_claude(tmp_path),
            extra_env={"ANTHROPIC_API_KEY": "sk-test"},
        )


@pytest.mark.parametrize(
    "auth_route,extra_env",
    [
        ("api_key", {"ANTHROPIC_API_KEY": "sk-test"}),
        ("oauth_token", {"CLAUDE_CODE_OAUTH_TOKEN": "oauth-test"}),
        ("subscription", {}),
    ],
)
def test_live_auth_routes_cannot_launch(
    tmp_path: Path,
    auth_route: AuthRoute,
    extra_env: dict[str, str],
) -> None:
    assert DOCUMENTED_AUTH_ROUTES == (
        "claude auth login",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "ANTHROPIC_API_KEY",
    )
    with pytest.raises(CliContractError, match="documentation only"):
        select_claude_cli_adapter(
            enabled=True,
            executable=_install_fake_claude(tmp_path),
            extra_env=extra_env,
            auth_route=auth_route,
        )


def test_subscription_route_refuses_silent_api_key_fallback() -> None:
    record = _planned_record(env={"ANTHROPIC_API_KEY": "sk-test"})
    with pytest.raises(
        CliContractError, match="auth secrets|credential|documentation"
    ):
        validate_claude_invocation(record, auth_route="subscription")


def test_isolated_directories_helper_still_rejects_project_files(
    tmp_path: Path,
) -> None:
    cwd = tmp_path / "cwd"
    home = tmp_path / "home"
    cwd.mkdir()
    home.mkdir()
    (cwd / "CLAUDE.md").write_text("nope\n", encoding="utf-8")
    with pytest.raises(CliContractError, match="project or canary"):
        assert_isolated_directories_clean(cwd, home)
    (cwd / "CLAUDE.md").unlink()
    declared = home / CLAUDE_STATE_DIRNAME
    declared.mkdir()
    (declared / "settings.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(CliContractError, match="project or canary"):
        assert_isolated_directories_clean(cwd, home)
    assert_isolated_directories_clean(
        cwd,
        home,
        allowed_provider_state_dirs=(CLAUDE_STATE_DIRNAME,),
    )
    (home / ".gemini").mkdir()
    with pytest.raises(CliContractError, match="project or canary"):
        assert_isolated_directories_clean(
            cwd,
            home,
            allowed_provider_state_dirs=(CLAUDE_STATE_DIRNAME,),
        )


def test_real_or_unmarked_claude_executable_is_refused(
    tmp_path: Path,
) -> None:
    unmarked = tmp_path / "claude"
    unmarked.write_text("#!/bin/sh\necho real-looking\n", encoding="utf-8")
    unmarked.chmod(unmarked.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(
        CliContractError, match="checked-in offline fake fixture"
    ):
        select_claude_cli_adapter(enabled=True, executable=unmarked)

    marked = tmp_path / "marked" / "claude"
    marked.parent.mkdir()
    marked.write_text(
        _FAKE_CLAUDE_SOURCE.read_text(encoding="utf-8") + "\n# altered\n",
        encoding="utf-8",
    )
    marked.chmod(marked.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(
        CliContractError, match="checked-in offline fake fixture"
    ):
        select_claude_cli_adapter(enabled=True, executable=marked)

    elf = tmp_path / "nested" / "claude"
    elf.parent.mkdir()
    elf.write_bytes(b"\x7fELF" + b"\x00" * 16)
    elf.chmod(elf.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(CliContractError, match="provider binary"):
        select_claude_cli_adapter(enabled=True, executable=elf)


def test_fake_claude_is_not_the_installed_provider_binary(
    tmp_path: Path,
) -> None:
    fake = _install_fake_claude(tmp_path)
    installed = installed_claude_binary()
    if installed is not None:
        assert Path(installed).resolve() != fake.resolve()
    record = _adapter(tmp_path).invoke(_messages())
    launched = Path(record.argv[0]).resolve()
    assert launched.name == "claude"
    assert launched != fake.resolve()
    assert os.access(fake, os.X_OK)
    for key in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
    ):
        assert key not in record.env


def test_swapped_fixture_after_construction_is_refused(
    tmp_path: Path,
) -> None:
    fake = _install_fake_claude(tmp_path)
    adapter = select_claude_cli_adapter(enabled=True, executable=fake)
    fake.write_text("#!/bin/sh\necho swapped\n", encoding="utf-8")
    with pytest.raises(
        CliContractError, match="checked-in offline fake fixture"
    ):
        adapter.invoke(_messages())


def test_claude_cache_tokens_count_toward_usage() -> None:
    assert parse_cli_usage(
        '{"usage":{"input_tokens":10,'
        '"cache_creation_input_tokens":100,'
        '"cache_read_input_tokens":1000,'
        '"output_tokens":3}}'
    ) == (True, 1110, 3)
    assert parse_cli_usage(
        '{"usage":{"input_tokens":10,'
        '"cache_creation_input_tokens":-1,'
        '"output_tokens":3}}'
    ) == (False, None, None)


def test_system_prompt_file_preserves_crlf_line_endings(
    tmp_path: Path,
) -> None:
    system = "line1\nline2\r\nline3\rline4"
    messages = [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content="Hello!"),
    ]
    record = _adapter(tmp_path).invoke(messages)
    assert_claude_prompt_fidelity(record, messages)
    assert record.system_prompt_file_text == system


def test_large_system_prompt_uses_isolated_file(tmp_path: Path) -> None:
    system = "R" * 140_000
    messages = [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content="Hello!"),
    ]
    record = _adapter(tmp_path).invoke(messages)
    assert_claude_prompt_fidelity(record, messages)
    assert "--system-prompt-file" in record.argv
    assert "--system-prompt" not in record.argv
    assert record.system_prompt_file_text == system
    assert all(len(token.encode("utf-8")) < 100_000 for token in record.argv)
    assert not Path(record.cwd).exists()


def test_claude_code_simple_env_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CliContractError, match="CLAUDE_CODE_SIMPLE"):
        select_claude_cli_adapter(
            enabled=True,
            executable=_install_fake_claude(tmp_path),
            extra_env={"CLAUDE_CODE_SIMPLE": "1"},
        )
