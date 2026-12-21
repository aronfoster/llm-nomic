"""Offline P0b.1 tests: fresh CLI invocations and API-path fidelity.

The stub executable records what it received. Those records are
compared with the input the OpenAI, Anthropic, and Google clients
send for the same engine messages. No provider binary is executed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from google.genai import types as google_types

from src.nomic_engine.data_models import (
    ChatMessage,
    GameState,
    ModelDefinition,
    Proposal,
    ProposalType,
    Rule,
    RuleStatus,
)
from src.nomic_engine.llm.api_clients import (
    AnthropicApiClient,
    GoogleApiClient,
    OpenAICompatibleApiClient,
)
from src.nomic_engine.llm.cli_contract import (
    SHARED_DOCUMENTED_FLAGS,
    ApiPathInput,
    CliContractError,
    CliInvocationRecord,
    api_path_input_from_messages,
    assert_prompt_fidelity,
    plan_shared_invocation,
    validate_fresh_sequence,
    validate_invocation,
)
from src.nomic_engine.llm.cli_runner import OfflineCliRunner, fake_cli_argv
from src.nomic_engine.llm.prompt_builder import PromptBuilder

_FAKE_CLI = (
    Path(__file__).resolve().parents[3] / "fixtures" / "fake_cli_contract.py"
)
_REPO_ROOT = Path(__file__).resolve().parents[4]


def _game_state() -> GameState:
    return GameState(
        scores={"Alice": 10, "Bob": 5},
        current_player_name="Alice",
        move_number=5,
        turn_order=["Alice", "Bob"],
        next_proposal_id=305,
    )


def _rules() -> list[Rule]:
    return [
        Rule(
            rule_id="101",
            text="All players must vote on proposals.",
            status=RuleStatus.IMMUTABLE,
        ),
        Rule(
            rule_id="201",
            text="Players gain 1 point for successful proposals.",
            status=RuleStatus.MUTABLE,
        ),
    ]


def _proposal() -> Proposal:
    return Proposal(
        proposer_name="Bob",
        move_number=5,
        type=ProposalType.AMEND,
        proposal_id="304",
        target_rule_id="201",
        new_text="Players gain 2 points for successful proposals.",
        rationale="This encourages more active participation.",
    )


def _propose_messages() -> list[ChatMessage]:
    system, user = PromptBuilder().build_proposer_system_message(
        rules=_rules(),
        game_state=_game_state(),
        player_name="Alice",
        personality="friendly",
        memory_content="Remember to propose clearly.",
    )
    return [system, user]


def _discuss_messages() -> list[ChatMessage]:
    system, user = PromptBuilder().build_discusser_system_message(
        proposal=_proposal(),
        rules=_rules(),
        game_state=_game_state(),
        player_name="Alice",
        personality="friendly",
        memory_content="Remember to discuss clearly.",
    )
    return [system, user]


def _history_messages() -> list[ChatMessage]:
    """A later-turn history: system, user, assistant, user."""
    first = _propose_messages()
    return [
        first[0],
        first[1],
        ChatMessage(role="assistant", content='{"type":"ADD"}'),
        ChatMessage(role="user", content="Revise if needed."),
    ]


def _runner(tmp_path: Path) -> OfflineCliRunner:
    cwd = tmp_path / "cli-cwd"
    cwd.mkdir()
    return OfflineCliRunner(
        fake_cli_argv(_FAKE_CLI),
        cwd=cwd,
    )


def _capture_openai_input(
    monkeypatch: pytest.MonkeyPatch,
    messages: list[ChatMessage],
) -> list[dict[str, str]]:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    model = ModelDefinition(
        id="gpt-5.1",
        provider="openai",
        api_model_id="gpt-5.1",
        env_key_name="OPENAI_API_KEY",
    )
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "ok"
    with patch("src.nomic_engine.llm.api_clients.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_http = MagicMock()
        mock_http.parse.return_value = mock_response
        mock_client.chat.completions.with_raw_response.create.return_value = (
            mock_http
        )
        mock_openai.return_value = mock_client
        OpenAICompatibleApiClient(model).get_completion(messages)
        call_args = (
            mock_client.chat.completions.with_raw_response.create.call_args
        )
        captured = call_args.kwargs["messages"]
    assert isinstance(captured, list)
    return captured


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


def _assert_record_matches_api_path(
    monkeypatch: pytest.MonkeyPatch,
    record: CliInvocationRecord,
    messages: list[ChatMessage],
) -> ApiPathInput:
    api_input = api_path_input_from_messages(messages)
    openai_messages = _capture_openai_input(monkeypatch, messages)
    anthropic_system, anthropic_messages = _capture_anthropic_input(
        monkeypatch, messages
    )
    google_system, google_messages = _capture_google_input(
        monkeypatch, messages
    )

    assert openai_messages == list(api_input.openai_messages)
    assert anthropic_system == api_input.system_instructions
    assert anthropic_messages == [
        msg.model_dump() for msg in api_input.prompt_messages
    ]
    assert google_system == api_input.system_instructions
    assert google_messages == [
        msg.model_dump() for msg in api_input.prompt_messages
    ]

    assert_prompt_fidelity(record, api_input)
    system, prompt_messages = (
        record.argv[record.argv.index("--system-instructions") + 1],
        json.loads(record.stdin),
    )
    assert system == (anthropic_system or "")
    assert system == (google_system or "")
    assert prompt_messages == anthropic_messages
    assert prompt_messages == google_messages
    openai_prompt = [
        item for item in openai_messages if item["role"] != "system"
    ]
    assert prompt_messages == openai_prompt
    openai_system = "\n\n".join(
        item["content"] for item in openai_messages if item["role"] == "system"
    )
    assert system == openai_system
    return api_input


def _record(**overrides: Any) -> CliInvocationRecord:
    payload: dict[str, Any] = {
        "argv": [
            "python",
            "fake_cli_contract.py",
            "--system-instructions",
            "sys",
        ],
        "cwd": "/tmp/cli-cwd",
        "env": {"PATH": "/usr/bin"},
        "stdin": '[{"role":"user","content":"hi"}]',
        "pid": 11,
        "invocation_id": "call-1",
        "started_at": "2026-12-21T00:00:00.000Z",
    }
    payload.update(overrides)
    return CliInvocationRecord.model_validate(payload)


def test_api_path_fixture_matches_provider_splits() -> None:
    messages = _history_messages()
    api_input = api_path_input_from_messages(messages)
    assert api_input.openai_messages == tuple(
        msg.model_dump() for msg in messages
    )
    assert api_input.system_instructions == messages[0].content
    assert api_input.prompt_messages == tuple(messages[1:])


def test_recorded_prompt_matches_api_path_for_engine_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _propose_messages()
    record = _runner(tmp_path).invoke(messages)
    _assert_record_matches_api_path(monkeypatch, record, messages)
    assert record.cwd != str(_REPO_ROOT)
    assert Path(record.argv[0]).name == "fake_cli_contract.py"
    assert "claude" not in Path(record.argv[0]).name
    assert "agy" not in Path(record.argv[0]).name


def test_history_call_sends_full_engine_prompt_not_cli_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _history_messages()
    record = _runner(tmp_path).invoke(messages)
    _assert_record_matches_api_path(monkeypatch, record, messages)
    prompt = json.loads(record.stdin)
    assert [item["role"] for item in prompt] == [
        "user",
        "assistant",
        "user",
    ]


def test_two_sequential_calls_are_fresh_and_match_api_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(tmp_path)
    first_messages = _propose_messages()
    second_messages = _discuss_messages()
    first = runner.invoke(first_messages)
    second = runner.invoke(second_messages)

    validate_fresh_sequence([first, second])
    assert first.pid != second.pid
    assert first.invocation_id != second.invocation_id
    assert "--resume" not in first.argv
    assert "--resume" not in second.argv
    assert "--session-id" not in first.argv
    assert "--session-id" not in second.argv
    for record in (first, second):
        flags = [token for token in record.argv if token.startswith("-")]
        assert flags == ["--system-instructions"]
        assert "SESSION_ID" not in record.env
        assert "CLI_MEMORY_FILE" not in record.env
        assert "CLI_SESSION_ID" not in record.env

    _assert_record_matches_api_path(monkeypatch, first, first_messages)
    _assert_record_matches_api_path(monkeypatch, second, second_messages)
    assert first.stdin != second.stdin
    assert first.argv != second.argv


def test_session_continuation_invocation_fails_contract() -> None:
    record = _record(
        argv=[
            "python",
            "fake_cli_contract.py",
            "--system-instructions",
            "sys",
            "--resume",
            "sess-1",
        ]
    )
    with pytest.raises(CliContractError, match="forbidden flag --resume"):
        validate_invocation(record)


@pytest.mark.parametrize(
    "flag",
    [
        "--continue",
        "--session-id",
        "--thread-id",
        "--memory-file",
        "-r",
    ],
)
def test_resume_session_or_memory_flag_fails_contract(flag: str) -> None:
    record = _record(
        argv=[
            "python",
            "fake_cli_contract.py",
            "--system-instructions",
            "sys",
            flag,
            "shared-state",
        ]
    )
    with pytest.raises(CliContractError, match="forbidden flag"):
        validate_invocation(record)


def test_resume_subcommand_fails_contract() -> None:
    record = _record(
        argv=[
            "python",
            "fake_cli_contract.py",
            "resume",
            "--system-instructions",
            "sys",
        ]
    )
    with pytest.raises(CliContractError, match="continues a session"):
        validate_invocation(record)


def test_undocumented_flag_fails_contract() -> None:
    record = _record(
        argv=[
            "python",
            "fake_cli_contract.py",
            "--system-instructions",
            "sys",
            "--tools",
            "all",
        ]
    )
    with pytest.raises(CliContractError, match="undocumented"):
        validate_invocation(record)


def test_shared_session_id_across_calls_fails_contract() -> None:
    first = _record(
        pid=21,
        invocation_id="call-a",
        env={"PATH": "/usr/bin", "SESSION_ID": "shared-session"},
    )
    second = _record(
        pid=22,
        invocation_id="call-b",
        env={"PATH": "/usr/bin", "SESSION_ID": "shared-session"},
    )
    with pytest.raises(CliContractError, match="SESSION_ID"):
        validate_fresh_sequence([first, second])


def test_shared_cli_memory_file_across_calls_fails_contract() -> None:
    first = _record(
        pid=31,
        invocation_id="call-a",
        argv=[
            "python",
            "fake_cli_contract.py",
            "--system-instructions",
            "sys",
            "--memory-file",
            "/tmp/cli-memory.json",
        ],
    )
    second = _record(
        pid=32,
        invocation_id="call-b",
        argv=[
            "python",
            "fake_cli_contract.py",
            "--system-instructions",
            "sys",
            "--memory-file",
            "/tmp/cli-memory.json",
        ],
    )
    with pytest.raises(CliContractError, match="forbidden flag"):
        validate_fresh_sequence([first, second])


def test_reused_pid_fails_fresh_sequence() -> None:
    first = _record(pid=41, invocation_id="call-a")
    second = _record(pid=41, invocation_id="call-b")
    with pytest.raises(CliContractError, match="process id"):
        validate_fresh_sequence([first, second])


def test_relative_cwd_records_in_the_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    cwd = Path("cli-cwd")
    cwd.mkdir()
    runner = OfflineCliRunner(fake_cli_argv(_FAKE_CLI), cwd=cwd)
    messages = [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="Hello!"),
    ]
    record = runner.invoke(messages)
    assert Path(record.cwd).is_absolute()
    assert Path(record.cwd) == cwd.resolve()
    records = list(cwd.resolve().glob("cli-record-*.json"))
    assert records == []
    nested = cwd.resolve() / "cli-cwd"
    assert not nested.exists()


def test_joined_and_empty_system_messages_pass_fidelity() -> None:
    joined = [
        ChatMessage(role="system", content="one"),
        ChatMessage(role="system", content="two"),
        ChatMessage(role="user", content="Hello!"),
    ]
    joined_input = api_path_input_from_messages(joined)
    argv, stdin = plan_shared_invocation(
        joined_input, executable_argv=["python", "fake_cli_contract.py"]
    )
    assert_prompt_fidelity(
        _record(argv=argv, stdin=stdin),
        joined_input,
    )
    assert joined_input.system_instructions == "one\n\ntwo"

    empty = [
        ChatMessage(role="system", content=""),
        ChatMessage(role="user", content="Hello!"),
    ]
    empty_input = api_path_input_from_messages(empty)
    argv, stdin = plan_shared_invocation(
        empty_input, executable_argv=["python", "fake_cli_contract.py"]
    )
    assert_prompt_fidelity(
        _record(argv=argv, stdin=stdin),
        empty_input,
    )
    assert empty_input.system_instructions == ""


def test_prompt_mismatch_fails_fidelity() -> None:
    messages = [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="Hello!"),
    ]
    api_input = api_path_input_from_messages(messages)
    argv, stdin = plan_shared_invocation(
        api_input, executable_argv=["python", "fake_cli_contract.py"]
    )
    record = _record(argv=argv, stdin=stdin)
    assert_prompt_fidelity(record, api_input)

    mismatched = _record(
        argv=argv,
        stdin='[{"role":"user","content":"different"}]',
    )
    with pytest.raises(CliContractError, match="prompt does not match"):
        assert_prompt_fidelity(mismatched, api_input)


def test_system_mismatch_fails_fidelity() -> None:
    messages = [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="Hello!"),
    ]
    api_input = api_path_input_from_messages(messages)
    argv, stdin = plan_shared_invocation(
        api_input, executable_argv=["python", "fake_cli_contract.py"]
    )
    mismatched = _record(
        argv=[
            "python",
            "fake_cli_contract.py",
            "--system-instructions",
            "injected agent context",
        ],
        stdin=stdin,
    )
    with pytest.raises(
        CliContractError, match="system instructions do not match"
    ):
        assert_prompt_fidelity(mismatched, api_input)


def test_runner_refuses_provider_binary(tmp_path: Path) -> None:
    with pytest.raises(CliContractError, match="provider binary"):
        OfflineCliRunner(["claude"], cwd=tmp_path)
    with pytest.raises(CliContractError, match="provider binary"):
        OfflineCliRunner(["/usr/bin/agy"], cwd=tmp_path)


@pytest.mark.parametrize(
    "argv",
    [
        ["env", "claude"],
        ["/usr/local/bin/python", "/usr/local/bin/claude"],
        ["npx", "@anthropic-ai/claude-code"],
    ],
)
def test_runner_refuses_wrapped_provider_argv(
    tmp_path: Path, argv: list[str]
) -> None:
    with pytest.raises(CliContractError, match="provider binary"):
        OfflineCliRunner(argv, cwd=tmp_path)


def test_runner_refuses_symlink_to_provider_binary(tmp_path: Path) -> None:
    target = tmp_path / "claude"
    target.write_text("#!/bin/sh\n", encoding="utf-8")
    link = tmp_path / "not-a-provider"
    link.symlink_to(target)
    with pytest.raises(CliContractError, match="provider binary"):
        OfflineCliRunner([str(link)], cwd=tmp_path)


def test_invoke_removes_the_record_file(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.invoke(
        [
            ChatMessage(role="system", content="You are helpful."),
            ChatMessage(role="user", content="Hello!"),
        ]
    )
    leftovers = list(tmp_path.rglob("cli-record-*.json"))
    assert leftovers == []


def test_documented_flags_are_only_the_shared_set() -> None:
    assert SHARED_DOCUMENTED_FLAGS == frozenset({"--system-instructions"})


def test_validate_invocation_accepts_shared_record() -> None:
    validate_invocation(_record())
