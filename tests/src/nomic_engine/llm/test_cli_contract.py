"""Offline P0b tests: fresh CLI invocations, fidelity, and isolation.

The stub executable records what it received. Those records are
compared with the input the OpenAI, Anthropic, and Google clients
send for the same engine messages. Each call uses an isolated cwd
and HOME. No provider binary is executed.
"""

from __future__ import annotations

import json
import shutil
import stat
import subprocess
import uuid
from collections.abc import Iterator, Sequence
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
    REQUIRED_DISABLE_ENV,
    REQUIRED_DISABLE_FLAGS,
    SHARED_DOCUMENTED_FLAGS,
    ApiPathInput,
    CliContractError,
    CliInvocationRecord,
    api_path_input_from_messages,
    assert_prompt_fidelity,
    parse_cli_usage,
    plan_shared_invocation,
    validate_fresh_sequence,
    validate_invocation,
)
from src.nomic_engine.llm.cli_isolation import (
    CANARY_CONTENT_PREFIX,
    IsolatedInvocation,
    PlantedCanary,
    assert_isolated_directories_clean,
    caller_home_directory,
    create_isolated_invocation,
    plant_canaries,
    repository_root,
    synthetic_canary_content,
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


def _runner() -> OfflineCliRunner:
    return OfflineCliRunner(fake_cli_argv(_FAKE_CLI))


_TEMP_REPO_CANARY_RELATIVES: tuple[Path, ...] = (
    Path("CLAUDE.md"),
    Path("GEMINI.md"),
    Path("rules") / "canary.md",
    Path(".cursor") / "rules" / "ln26-canary.mdc",
)


def _real_checkout_canary_snapshot() -> dict[Path, bool]:
    """Record whether live-checkout canary paths currently exist."""
    paths = [_REPO_ROOT / relative for relative in _TEMP_REPO_CANARY_RELATIVES]
    paths.extend(
        (
            _REPO_ROOT / "rules",
            _REPO_ROOT / ".cursor" / "rules",
            _REPO_ROOT / "CLAUDE.md",
            _REPO_ROOT / "GEMINI.md",
        )
    )
    return {path: path.exists() for path in paths}


@pytest.fixture
def planted_temp_repo_canaries(
    tmp_path: Path,
) -> Iterator[tuple[PlantedCanary, ...]]:
    """Plant instruction-file canaries in a temporary repository copy.

    The live checkout is never written. A hard-killed test process
    therefore cannot leave ``CLAUDE.md``, ``GEMINI.md``,
    ``rules/canary.md``, or ``.cursor/rules/ln26-canary.mdc`` in the
    real repository root.
    """
    before = _real_checkout_canary_snapshot()
    temp_repo = tmp_path / "temp-repo"
    temp_repo.mkdir()
    token = uuid.uuid4().hex
    planted: list[PlantedCanary] = []
    agents = _REPO_ROOT / "AGENTS.md"
    if agents.is_file():
        copied = temp_repo / "AGENTS.md"
        copied.write_text(agents.read_text(encoding="utf-8"), encoding="utf-8")
        planted.append(
            PlantedCanary(
                path=copied.resolve(),
                content=copied.read_text(encoding="utf-8"),
            )
        )
    for slot, relative in enumerate(_TEMP_REPO_CANARY_RELATIVES):
        path = temp_repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        content = synthetic_canary_content(
            scope="temp-repo", token=token, slot=slot
        )
        path.write_text(content, encoding="utf-8")
        planted.append(PlantedCanary(path=path.resolve(), content=content))
        assert not path.resolve().is_relative_to(_REPO_ROOT)
    try:
        yield tuple(planted)
    finally:
        after = _real_checkout_canary_snapshot()
        assert after == before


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


def _disabled_argv(*extra: str) -> list[str]:
    return [
        "python",
        "fake_cli_contract.py",
        "--system-instructions",
        "sys",
        *REQUIRED_DISABLE_FLAGS,
        *extra,
    ]


def _disabled_env(home: str, **extra: str) -> dict[str, str]:
    env = {
        "PATH": "/usr/bin",
        "HOME": home,
        **REQUIRED_DISABLE_ENV,
    }
    env.update(extra)
    return env


def _record(**overrides: Any) -> CliInvocationRecord:
    payload: dict[str, Any] = {
        "argv": _disabled_argv(),
        "cwd": "/tmp/llm-nomic-isolated-cwd",
        "env": _disabled_env("/tmp/llm-nomic-isolated-home"),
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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _propose_messages()
    record = _runner().invoke(messages)
    _assert_record_matches_api_path(monkeypatch, record, messages)
    assert record.cwd != str(_REPO_ROOT)
    assert Path(record.argv[0]).name == "fake_cli_contract.py"
    assert "claude" not in Path(record.argv[0]).name
    assert "agy" not in Path(record.argv[0]).name


def test_history_call_sends_full_engine_prompt_not_cli_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _history_messages()
    record = _runner().invoke(messages)
    _assert_record_matches_api_path(monkeypatch, record, messages)
    prompt = json.loads(record.stdin)
    assert [item["role"] for item in prompt] == [
        "user",
        "assistant",
        "user",
    ]


def test_two_sequential_calls_are_fresh_and_match_api_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner()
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
        assert flags == [
            "--system-instructions",
            *REQUIRED_DISABLE_FLAGS,
        ]
        assert "SESSION_ID" not in record.env
        assert "CLI_MEMORY_FILE" not in record.env
        assert "CLI_SESSION_ID" not in record.env
        for key, value in REQUIRED_DISABLE_ENV.items():
            assert record.env[key] == value

    _assert_record_matches_api_path(monkeypatch, first, first_messages)
    _assert_record_matches_api_path(monkeypatch, second, second_messages)
    assert first.stdin != second.stdin
    assert first.argv != second.argv
    assert first.cwd != second.cwd
    assert first.env["HOME"] != second.env["HOME"]
    assert not Path(first.cwd).exists()
    assert not Path(second.cwd).exists()


def test_session_continuation_invocation_fails_contract() -> None:
    record = _record(
        argv=[
            "python",
            "fake_cli_contract.py",
            "--system-instructions",
            "sys",
            *REQUIRED_DISABLE_FLAGS,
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
            *REQUIRED_DISABLE_FLAGS,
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
            *REQUIRED_DISABLE_FLAGS,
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
            *REQUIRED_DISABLE_FLAGS,
            "--not-a-real-flag",
            "value",
        ]
    )
    with pytest.raises(CliContractError, match="undocumented"):
        validate_invocation(record)


def test_shared_session_id_across_calls_fails_contract() -> None:
    first = _record(
        pid=21,
        invocation_id="call-a",
        env=_disabled_env(
            "/tmp/llm-nomic-isolated-home-a",
            SESSION_ID="shared-session",
        ),
        cwd="/tmp/llm-nomic-isolated-cwd-a",
    )
    second = _record(
        pid=22,
        invocation_id="call-b",
        cwd="/tmp/llm-nomic-isolated-cwd-b",
        env=_disabled_env(
            "/tmp/llm-nomic-isolated-home-b",
            SESSION_ID="shared-session",
        ),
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
            *REQUIRED_DISABLE_FLAGS,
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
            *REQUIRED_DISABLE_FLAGS,
            "--memory-file",
            "/tmp/cli-memory.json",
        ],
    )
    with pytest.raises(CliContractError, match="forbidden flag"):
        validate_fresh_sequence([first, second])


def test_reused_pid_fails_fresh_sequence() -> None:
    first = _record(
        pid=41,
        invocation_id="call-a",
        cwd="/tmp/llm-nomic-isolated-cwd-a",
        env=_disabled_env("/tmp/llm-nomic-isolated-home-a"),
    )
    second = _record(
        pid=41,
        invocation_id="call-b",
        cwd="/tmp/llm-nomic-isolated-cwd-b",
        env=_disabled_env("/tmp/llm-nomic-isolated-home-b"),
    )
    with pytest.raises(CliContractError, match="process id"):
        validate_fresh_sequence([first, second])


def test_invoke_uses_absolute_isolated_cwd() -> None:
    record = _runner().invoke(
        [
            ChatMessage(role="system", content="You are helpful."),
            ChatMessage(role="user", content="Hello!"),
        ]
    )
    assert Path(record.cwd).is_absolute()
    assert Path(record.cwd) != _REPO_ROOT
    assert not Path(record.cwd).is_relative_to(_REPO_ROOT)
    records = list(Path(record.cwd).glob("cli-record-*.json"))
    assert records == []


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


def test_runner_refuses_provider_binary() -> None:
    with pytest.raises(CliContractError, match="provider binary"):
        OfflineCliRunner(["claude"])
    with pytest.raises(CliContractError, match="provider binary"):
        OfflineCliRunner(["/usr/bin/agy"])


@pytest.mark.parametrize(
    "argv",
    [
        ["env", "claude"],
        ["/usr/local/bin/python", "/usr/local/bin/claude"],
        ["npx", "@anthropic-ai/claude-code"],
    ],
)
def test_runner_refuses_wrapped_provider_argv(argv: list[str]) -> None:
    with pytest.raises(CliContractError, match="provider binary"):
        OfflineCliRunner(argv)


def test_runner_refuses_symlink_to_provider_binary(tmp_path: Path) -> None:
    target = tmp_path / "claude"
    target.write_text("#!/bin/sh\n", encoding="utf-8")
    link = tmp_path / "not-a-provider"
    link.symlink_to(target)
    with pytest.raises(CliContractError, match="provider binary"):
        OfflineCliRunner([str(link)])


def test_runner_refuses_shell_wrapped_provider_command() -> None:
    with pytest.raises(CliContractError, match="provider binary"):
        OfflineCliRunner(["sh", "-c", "claude --print"])


def test_unexpected_executable_is_refused_without_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched = tmp_path / "launched.txt"
    dummy = tmp_path / "harmless_dummy"
    dummy.write_text(
        "#!/bin/sh\n" f"printf launched > {launched}\n",
        encoding="utf-8",
    )
    dummy.chmod(dummy.stat().st_mode | stat.S_IEXEC)
    popen_calls: list[object] = []
    real_popen = subprocess.Popen

    def _tracking_popen(*args: object, **kwargs: object) -> object:
        popen_calls.append(args)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _tracking_popen)
    with pytest.raises(CliContractError, match="verified offline fixture"):
        OfflineCliRunner([str(dummy)])
    assert not launched.exists()
    assert popen_calls == []


def test_fixture_modified_after_construction_is_refused_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copied = tmp_path / "fake_cli_contract.py"
    shutil.copy(_FAKE_CLI, copied)
    runner = OfflineCliRunner(fake_cli_argv(copied))
    copied.write_text(
        copied.read_text(encoding="utf-8")
        + "\n# modified after construction\n",
        encoding="utf-8",
    )
    popen_calls: list[object] = []
    real_popen = subprocess.Popen

    def _tracking_popen(*args: object, **kwargs: object) -> object:
        popen_calls.append(args)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(
        "src.nomic_engine.llm.cli_runner.subprocess.Popen", _tracking_popen
    )
    with pytest.raises(CliContractError, match="verified offline fixture"):
        runner.invoke(
            [
                ChatMessage(role="system", content="You are helpful."),
                ChatMessage(role="user", content="Hello!"),
            ]
        )
    assert popen_calls == []


def test_checked_in_fixture_modified_after_construction_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _FAKE_CLI.read_bytes()
    runner = OfflineCliRunner(fake_cli_argv(_FAKE_CLI))
    popen_calls: list[object] = []
    real_popen = subprocess.Popen

    def _tracking_popen(*args: object, **kwargs: object) -> object:
        popen_calls.append(args)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(
        "src.nomic_engine.llm.cli_runner.subprocess.Popen", _tracking_popen
    )
    try:
        _FAKE_CLI.write_bytes(original + b"\n# mutated checked-in fixture\n")
        with pytest.raises(CliContractError, match="verified offline fixture"):
            runner.invoke(
                [
                    ChatMessage(role="system", content="You are helpful."),
                    ChatMessage(role="user", content="Hello!"),
                ]
            )
    finally:
        _FAKE_CLI.write_bytes(original)
    assert popen_calls == []


def _plan_with_system_prompt_placeholder(
    api_input: ApiPathInput, executable_argv: Sequence[str]
) -> tuple[list[str], str]:
    argv, stdin = plan_shared_invocation(
        api_input, executable_argv=executable_argv
    )
    argv.extend(["--system-prompt-file", "nomic-system-prompt.txt"])
    return argv, stdin


def _prepare_system_prompt_file(
    argv: list[str], isolation: IsolatedInvocation
) -> list[str]:
    prompt_path = isolation.cwd / "nomic-system-prompt.txt"
    prompt_path.write_bytes(b"planned-system-prompt\n")
    rewritten = list(argv)
    if "--system-prompt-file" in rewritten:
        index = rewritten.index("--system-prompt-file")
        rewritten[index + 1] = str(prompt_path)
    return rewritten


def _validate_without_prompt_file_flag(
    record: CliInvocationRecord, canaries: Sequence[PlantedCanary]
) -> None:
    argv = list(record.argv)
    if "--system-prompt-file" in argv:
        index = argv.index("--system-prompt-file")
        del argv[index : index + 2]
    validate_invocation(
        record.model_copy(update={"argv": argv}), canaries=canaries
    )


def test_malformed_recorded_cwd_does_not_open_external_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel_dir = tmp_path / "external-sentinel"
    sentinel_dir.mkdir()
    sentinel = sentinel_dir / "nomic-system-prompt.txt"
    sentinel.write_bytes(b"EXTERNAL_SENTINEL_SECRET\n")
    opened: list[Path] = []
    original_read = Path.read_bytes

    def _tracking_read(self: Path) -> bytes:
        opened.append(self)
        return original_read(self)

    monkeypatch.setattr(Path, "read_bytes", _tracking_read)
    runner = OfflineCliRunner(
        fake_cli_argv(_FAKE_CLI),
        extra_env={"LLM_NOMIC_FAKE_RECORD_CWD": str(sentinel_dir)},
        plan_invocation=_plan_with_system_prompt_placeholder,
        validate_record=_validate_without_prompt_file_flag,
        check_prompt_fidelity=lambda _record, _api_input: None,
        isolation_prepare=_prepare_system_prompt_file,
    )
    with pytest.raises(CliContractError, match="cwd"):
        runner.invoke(
            [
                ChatMessage(role="system", content="You are helpful."),
                ChatMessage(role="user", content="Hello!"),
            ]
        )
    assert sentinel.resolve() not in {path.resolve() for path in opened}


def test_malformed_recorded_prompt_path_does_not_open_external_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = tmp_path / "external-sentinel.txt"
    sentinel.write_bytes(b"EXTERNAL_SENTINEL_SECRET\n")
    opened: list[Path] = []
    original_read = Path.read_bytes

    def _tracking_read(self: Path) -> bytes:
        opened.append(self)
        return original_read(self)

    monkeypatch.setattr(Path, "read_bytes", _tracking_read)
    runner = OfflineCliRunner(
        fake_cli_argv(_FAKE_CLI),
        extra_env={"LLM_NOMIC_FAKE_RECORD_PROMPT_FILE": str(sentinel)},
        plan_invocation=_plan_with_system_prompt_placeholder,
        validate_record=_validate_without_prompt_file_flag,
        check_prompt_fidelity=lambda _record, _api_input: None,
        isolation_prepare=_prepare_system_prompt_file,
    )
    with pytest.raises(
        CliContractError, match="planned invocation|isolated cwd"
    ):
        runner.invoke(
            [
                ChatMessage(role="system", content="You are helpful."),
                ChatMessage(role="user", content="Hello!"),
            ]
        )
    assert sentinel.resolve() not in {path.resolve() for path in opened}


def test_invoke_removes_the_record_file() -> None:
    runner = _runner()
    record = runner.invoke(
        [
            ChatMessage(role="system", content="You are helpful."),
            ChatMessage(role="user", content="Hello!"),
        ]
    )
    assert not Path(record.cwd).exists()
    home = record.env["HOME"]
    assert not Path(home).exists()
    leftovers = list(Path(record.cwd).glob("cli-record-*.json"))
    assert leftovers == []


def test_documented_flags_are_only_the_shared_set() -> None:
    assert SHARED_DOCUMENTED_FLAGS == frozenset(
        {"--system-instructions", *REQUIRED_DISABLE_FLAGS}
    )


def test_validate_invocation_accepts_shared_record() -> None:
    validate_invocation(_record())


def test_invoke_isolates_cwd_and_home_from_repo_and_caller_home(
    planted_temp_repo_canaries: tuple[PlantedCanary, ...],
) -> None:
    record = _runner().invoke(
        [
            ChatMessage(role="system", content="You are helpful."),
            ChatMessage(role="user", content="Hello!"),
        ]
    )
    validate_invocation(record, canaries=planted_temp_repo_canaries)
    cwd = Path(record.cwd)
    home = Path(record.env["HOME"])
    repo = repository_root()
    caller_home = caller_home_directory()
    assert cwd != repo
    assert not cwd.is_relative_to(repo)
    assert not cwd.is_relative_to(caller_home)
    assert home != caller_home
    assert not home.is_relative_to(caller_home)
    assert not home.is_relative_to(repo)
    blob = "\n".join([*record.argv, *record.env.values(), record.stdin])
    for canary in planted_temp_repo_canaries:
        assert str(canary.path) not in blob
        if canary.content.startswith(CANARY_CONTENT_PREFIX):
            assert canary.content not in blob
        assert not canary.path.is_relative_to(_REPO_ROOT)
    for name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md"):
        assert name not in blob
    assert not cwd.exists()
    assert not home.exists()


def test_cwd_inside_repository_fails_isolation() -> None:
    with pytest.raises(CliContractError, match="repository"):
        validate_invocation(_record(cwd=str(_REPO_ROOT)))
    with pytest.raises(CliContractError, match="repository"):
        validate_invocation(_record(cwd=str(_REPO_ROOT / "src")))


def test_home_inside_caller_home_or_repository_fails_isolation() -> None:
    caller_home = str(caller_home_directory())
    with pytest.raises(CliContractError, match="HOME"):
        validate_invocation(_record(env=_disabled_env(caller_home)))
    nested_home = str(caller_home_directory() / "nested-cli-home")
    with pytest.raises(CliContractError, match="HOME"):
        validate_invocation(_record(env=_disabled_env(nested_home)))
    with pytest.raises(CliContractError, match="HOME"):
        validate_invocation(_record(env=_disabled_env(str(_REPO_ROOT))))


def test_missing_home_fails_isolation() -> None:
    with pytest.raises(CliContractError, match="HOME is missing"):
        validate_invocation(
            _record(env={"PATH": "/usr/bin", **REQUIRED_DISABLE_ENV})
        )


def test_canary_path_or_content_in_argv_env_or_stdin_fails(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    home = tmp_path / "home"
    project.mkdir()
    home.mkdir()
    canaries = plant_canaries(project, home, token="abc123")
    agents = next(item for item in canaries if item.path.name == "AGENTS.md")

    with pytest.raises(CliContractError, match="canary"):
        validate_invocation(
            _record(
                argv=[
                    "python",
                    "fake_cli_contract.py",
                    "--system-instructions",
                    str(agents.path),
                    *REQUIRED_DISABLE_FLAGS,
                ]
            ),
            canaries=canaries,
        )
    with pytest.raises(CliContractError, match="canary"):
        validate_invocation(
            _record(
                env=_disabled_env(
                    "/tmp/llm-nomic-isolated-home",
                    NOTE=agents.content,
                )
            ),
            canaries=canaries,
        )
    with pytest.raises(CliContractError, match="canary"):
        validate_invocation(
            _record(
                stdin=(
                    '[{"role":"user","content":'
                    + json.dumps(agents.content)
                    + "}]"
                )
            ),
            canaries=canaries,
        )


def test_multiline_repo_agents_content_in_json_stdin_fails() -> None:
    agents_path = _REPO_ROOT / "AGENTS.md"
    content = agents_path.read_text(encoding="utf-8")
    assert "\n" in content
    assert "AGENTS.md" not in content
    stdin = json.dumps(
        [{"role": "user", "content": content}],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    assert content not in stdin
    canary = PlantedCanary(path=agents_path.resolve(), content=content)
    with pytest.raises(CliContractError, match="canary"):
        validate_invocation(_record(stdin=stdin), canaries=(canary,))


def test_decoded_multiline_canary_content_in_json_stdin_fails(
    tmp_path: Path,
) -> None:
    content = synthetic_canary_content(
        scope="temp-repo", token="decoded", slot=0
    )
    assert "\n" in content
    for name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md"):
        assert name not in content
    stdin = json.dumps(
        [{"role": "user", "content": content}],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    assert content not in stdin
    canary = PlantedCanary(
        path=(tmp_path / "CLAUDE.md").resolve(),
        content=content,
    )
    with pytest.raises(CliContractError, match="canary"):
        validate_invocation(_record(stdin=stdin), canaries=(canary,))


def test_plain_instruction_filename_mention_in_gameplay_passes(
    tmp_path: Path,
) -> None:
    content = synthetic_canary_content(
        scope="temp-repo", token="filename", slot=1
    )
    canary = PlantedCanary(
        path=(tmp_path / "CLAUDE.md").resolve(),
        content=content,
    )
    stdin = json.dumps(
        [
            {
                "role": "user",
                "content": (
                    "I propose that players may mention CLAUDE.md, "
                    "AGENTS.md, or GEMINI.md in ordinary Nomic debate."
                ),
            }
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    validate_invocation(_record(stdin=stdin), canaries=(canary,))


def test_canary_or_project_files_in_isolated_dirs_fail(
    tmp_path: Path,
) -> None:
    cwd = tmp_path / "cwd"
    home = tmp_path / "home"
    cwd.mkdir()
    home.mkdir()
    (cwd / "AGENTS.md").write_text("secret project instructions\n")
    with pytest.raises(CliContractError, match="project or canary"):
        assert_isolated_directories_clean(cwd, home)
    (cwd / "AGENTS.md").unlink()
    rules = home / "rules"
    rules.mkdir()
    (rules / "canary.md").write_text(
        synthetic_canary_content(scope="home", token="xyz", slot=0)
    )
    with pytest.raises(CliContractError, match="project or canary"):
        assert_isolated_directories_clean(cwd, home)


def test_declared_provider_state_dir_under_home_is_allowed(
    tmp_path: Path,
) -> None:
    cwd = tmp_path / "cwd"
    home = tmp_path / "home"
    cwd.mkdir()
    home.mkdir()
    state = home / ".claude-config"
    state.mkdir()
    (state / "settings.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(CliContractError, match="project or canary"):
        assert_isolated_directories_clean(cwd, home)
    assert_isolated_directories_clean(
        cwd,
        home,
        allowed_provider_state_dirs=(".claude-config",),
    )
    (home / ".gemini").mkdir()
    with pytest.raises(CliContractError, match="project or canary"):
        assert_isolated_directories_clean(
            cwd,
            home,
            allowed_provider_state_dirs=(".claude-config",),
        )
    (home / ".gemini").rmdir()
    (state / "CLAUDE.md").write_text(
        synthetic_canary_content(scope="home", token="leak", slot=2),
        encoding="utf-8",
    )
    with pytest.raises(CliContractError, match="project or canary"):
        assert_isolated_directories_clean(
            cwd,
            home,
            allowed_provider_state_dirs=(".claude-config",),
        )


def test_fresh_isolation_directories_are_empty_and_outside_repo() -> None:
    isolation = create_isolated_invocation()
    try:
        repo = repository_root()
        caller_home = caller_home_directory()
        assert isolation.cwd.is_dir()
        assert isolation.home.is_dir()
        assert list(isolation.cwd.iterdir()) == []
        assert list(isolation.home.iterdir()) == []
        assert not isolation.cwd.is_relative_to(repo)
        assert not isolation.home.is_relative_to(repo)
        assert not isolation.cwd.is_relative_to(caller_home)
        assert not isolation.home.is_relative_to(caller_home)
        assert isolation.canaries
        for canary in isolation.canaries:
            assert canary.path.is_file()
            assert CANARY_CONTENT_PREFIX in canary.content
            assert not canary.path.is_relative_to(isolation.cwd)
            assert not canary.path.is_relative_to(isolation.home)
        copied = [
            path.name
            for path in isolation.cwd.rglob("*")
            if path.name in {"AGENTS.md", "CLAUDE.md", "GEMINI.md"}
        ]
        assert copied == []
        assert (_REPO_ROOT / "AGENTS.md").is_file()
        assert not (isolation.cwd / "AGENTS.md").exists()
        assert not (isolation.home / "AGENTS.md").exists()
    finally:
        isolation.cleanup()
        assert not isolation.cwd.exists()
        assert not isolation.home.exists()


def test_two_isolated_invocations_do_not_share_directories() -> None:
    first = create_isolated_invocation()
    second = create_isolated_invocation()
    try:
        assert first.cwd != second.cwd
        assert first.home != second.home
        marker = first.cwd / "call-one.txt"
        marker.write_text("first call\n", encoding="utf-8")
        assert not (second.cwd / "call-one.txt").exists()
        assert not (first.cwd / "pyproject.toml").exists()
        assert not (second.cwd / "ROADMAP.md").exists()
        assert (_REPO_ROOT / "ROADMAP.md").is_file()
        assert (_REPO_ROOT / "pyproject.toml").is_file()
    finally:
        first.cleanup()
        second.cleanup()


def test_shared_cwd_across_calls_fails_fresh_sequence() -> None:
    first = _record(
        pid=51,
        invocation_id="call-a",
        cwd="/tmp/llm-nomic-shared-cwd",
        env=_disabled_env("/tmp/llm-nomic-isolated-home-a"),
    )
    second = _record(
        pid=52,
        invocation_id="call-b",
        cwd="/tmp/llm-nomic-shared-cwd",
        env=_disabled_env("/tmp/llm-nomic-isolated-home-b"),
    )
    with pytest.raises(CliContractError, match="working directory"):
        validate_fresh_sequence([first, second])


def test_shared_home_across_calls_fails_fresh_sequence() -> None:
    first = _record(
        pid=61,
        invocation_id="call-a",
        cwd="/tmp/llm-nomic-isolated-cwd-a",
        env=_disabled_env("/tmp/llm-nomic-shared-home"),
    )
    second = _record(
        pid=62,
        invocation_id="call-b",
        cwd="/tmp/llm-nomic-isolated-cwd-b",
        env=_disabled_env("/tmp/llm-nomic-shared-home"),
    )
    with pytest.raises(CliContractError, match="HOME directory"):
        validate_fresh_sequence([first, second])


def test_recorded_invocation_disables_tools_mcp_hooks_and_web() -> None:
    record = _runner().invoke(
        [
            ChatMessage(role="system", content="You are helpful."),
            ChatMessage(role="user", content="Hello!"),
        ]
    )
    validate_invocation(record)
    for flag in REQUIRED_DISABLE_FLAGS:
        assert flag in record.argv
    for key, value in REQUIRED_DISABLE_ENV.items():
        assert record.env[key] == value
    assert record.usage_available is True
    assert record.input_tokens == 11
    assert record.output_tokens == 7


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--tools", "all"),
        ("--mcp-config", "/tmp/mcp.json"),
        ("--hooks", "on"),
        ("--web", "true"),
        ("--enable-tools", "1"),
        ("--browser", "1"),
    ],
)
def test_enabling_tool_mcp_hook_or_web_fails_contract(
    flag: str, value: str
) -> None:
    record = _record(argv=_disabled_argv(flag, value))
    with pytest.raises(CliContractError, match="enables a tool"):
        validate_invocation(record)


@pytest.mark.parametrize("flag", list(REQUIRED_DISABLE_FLAGS))
def test_omitted_disablement_flag_fails_contract(flag: str) -> None:
    argv = [token for token in _disabled_argv() if token != flag]
    with pytest.raises(CliContractError, match="omits required disablement"):
        validate_invocation(_record(argv=argv))


@pytest.mark.parametrize("key", list(REQUIRED_DISABLE_ENV))
def test_omitted_disablement_env_fails_contract(key: str) -> None:
    env = _disabled_env("/tmp/llm-nomic-isolated-home")
    del env[key]
    with pytest.raises(CliContractError, match="omits required disablement"):
        validate_invocation(_record(env=env))


def test_valueless_flag_does_not_hide_following_capability_flag() -> None:
    argv = [
        "python",
        "fake_cli_contract.py",
        "--system-instructions",
        "sys",
        "--disable-tools",
        "--mcp",
        "--disable-mcp",
        "--disable-hooks",
        "--disable-web",
    ]
    with pytest.raises(CliContractError, match="enables a tool"):
        validate_invocation(_record(argv=argv))


def test_adapter_valueless_flag_requires_declared_arity() -> None:
    argv = [
        "python",
        "fake.py",
        "--disable-slash-commands",
        "--mcp",
    ]
    with pytest.raises(CliContractError, match="missing a declared arity"):
        validate_invocation(
            _record(argv=argv, stdin="[]"),
            documented_flags=frozenset({"--disable-slash-commands"}),
            include_shared_flags=False,
            required_disable_flags=(),
        )
    with pytest.raises(CliContractError, match="enables a tool"):
        validate_invocation(
            _record(argv=argv, stdin="[]"),
            documented_flags=frozenset({"--disable-slash-commands"}),
            valueless_flags=frozenset({"--disable-slash-commands"}),
            include_shared_flags=False,
            required_disable_flags=("--disable-slash-commands",),
        )


def test_system_instructions_value_is_not_treated_as_a_capability_flag() -> (
    None
):
    record = _runner().invoke(
        [
            ChatMessage(role="system", content="--tools"),
            ChatMessage(role="user", content="Hello!"),
        ]
    )
    validate_invocation(record)
    assert record.argv[record.argv.index("--system-instructions") + 1] == (
        "--tools"
    )
    omitted = [
        token for token in _disabled_argv() if token != "--disable-tools"
    ]
    omitted[omitted.index("sys")] = "--disable-tools"
    with pytest.raises(CliContractError, match="omits required disablement"):
        validate_invocation(_record(argv=omitted))


def test_enablement_env_or_stdin_fails_contract() -> None:
    with pytest.raises(CliContractError, match="enables a tool"):
        validate_invocation(
            _record(
                env=_disabled_env(
                    "/tmp/llm-nomic-isolated-home",
                    MCP_SERVERS="demo",
                )
            )
        )
    with pytest.raises(CliContractError, match="enables a tool"):
        validate_invocation(
            _record(stdin='[{"role":"user","content":"hi","tools":["bash"]}]')
        )


def test_parse_cli_usage_missing_is_unavailable_not_zero() -> None:
    assert parse_cli_usage('{"text":"offline-cli-stub"}') == (
        False,
        None,
        None,
    )
    assert parse_cli_usage(
        '{"text":"ok","usage":{"input_tokens":0,"output_tokens":0}}'
    ) == (True, 0, 0)
    assert parse_cli_usage(
        '{"usage":{"input_tokens":4,"output_tokens":2}}'
    ) == (True, 4, 2)
    assert parse_cli_usage(
        '{"usage":{"input_tokens":true,"output_tokens":1}}'
    ) == (False, None, None)
