"""Shared offline CLI invocation and prompt-fidelity contract.

P0b.1: each model call is one fresh process. The engine builds the
full prompt and system instructions, matching the API-path input for
the same call. The invocation record captures argv, cwd, env, and
stdin. Session continuation, resume, and CLI-side memory are rejected.

P0b.2: each call uses an isolated cwd and HOME outside the repository
and outside the real/caller home. Canary paths and canary content must
not appear in argv, env, or stdin.

P0b.3: each recorded invocation must explicitly disable tools, MCP
servers, hooks, and web access. Missing usage is unavailable, not
zero. These checks are engine-side evidence about the recorded
invocation. They do not prove how a real provider CLI behaves after
it starts.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..data_models import ChatMessage
from .cli_isolation import (
    PlantedCanary,
    caller_home_directory,
    canary_needles,
    is_same_or_inside,
    repository_root,
)

# Flags the shared harness may pass. Later adapters add their own
# documented flags through ``documented_flags``.
REQUIRED_DISABLE_FLAGS: tuple[str, ...] = (
    "--disable-tools",
    "--disable-mcp",
    "--disable-hooks",
    "--disable-web",
)
VALUELESS_FLAGS: frozenset[str] = frozenset(REQUIRED_DISABLE_FLAGS)
SHARED_DOCUMENTED_FLAGS: frozenset[str] = frozenset(
    {"--system-instructions", *REQUIRED_DISABLE_FLAGS}
)
# Valued shared flags. A documented flag that is in neither this set
# nor ``VALUELESS_FLAGS`` must be declared by the adapter. Treating a
# valueless flag as valued would consume the next argv token and could
# hide a following forbidden or capability-enablement flag.
VALUED_FLAGS: frozenset[str] = frozenset({"--system-instructions"})

# Harness env that records the same disablement as the argv flags.
REQUIRED_DISABLE_ENV: dict[str, str] = {
    "LLM_NOMIC_CLI_TOOLS": "disabled",
    "LLM_NOMIC_CLI_MCP": "disabled",
    "LLM_NOMIC_CLI_HOOKS": "disabled",
    "LLM_NOMIC_CLI_WEB": "disabled",
}

# Flags that enable a tool, MCP server, hook, web access, or a host
# command. Presence fails the contract even when a disable flag is
# also present.
CAPABILITY_ENABLE_FLAGS: frozenset[str] = frozenset(
    {
        "--tools",
        "--tool",
        "--allowed-tools",
        "--allowedtools",
        "--enable-tools",
        "--enable-tool",
        "--mcp",
        "--mcp-config",
        "--mcp-server",
        "--mcp-servers",
        "--enable-mcp",
        "--hooks",
        "--hook",
        "--enable-hooks",
        "--enable-hook",
        "--web",
        "--web-search",
        "--browser",
        "--enable-web",
        "--search",
        "--command",
        "--exec",
        "--shell",
        "--bash",
    }
)

# Session, resume, and CLI-memory switches. Presence of any of these
# fails the contract even when the value is unique to one call.
FORBIDDEN_FLAGS: frozenset[str] = frozenset(
    {
        "--resume",
        "--continue",
        "--conversation",
        "--session",
        "--session-id",
        "--session_id",
        "--thread-id",
        "--thread_id",
        "--conversation-id",
        "--conversation_id",
        "--chat-id",
        "--chat_id",
        "--memory",
        "--memory-file",
        "--memory_file",
        "--resume-session",
        "--continue-session",
        "-r",
    }
)

FORBIDDEN_SUBCOMMANDS: frozenset[str] = frozenset(
    {"resume", "continue", "session", "mcp", "plugin", "plugins"}
)

FORBIDDEN_ENV_KEYS: frozenset[str] = frozenset(
    {
        "SESSION_ID",
        "CLI_SESSION_ID",
        "RESUME_SESSION_ID",
        "CONVERSATION_ID",
        "THREAD_ID",
        "CHAT_ID",
        "CLI_MEMORY_FILE",
        "MEMORY_FILE",
        "CLI_SESSION_FILE",
    }
)

CAPABILITY_ENABLE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "TOOLS",
        "ALLOWED_TOOLS",
        "ENABLE_TOOLS",
        "CLI_TOOLS",
        "MCP",
        "MCP_SERVERS",
        "MCP_CONFIG",
        "ENABLE_MCP",
        "HOOKS",
        "ENABLE_HOOKS",
        "CLI_HOOKS",
        "WEB",
        "WEB_SEARCH",
        "ENABLE_WEB",
        "BROWSER",
    }
)

CAPABILITY_ENABLE_STDIN_KEYS: frozenset[str] = frozenset(
    {
        "tools",
        "tool",
        "allowed_tools",
        "mcp",
        "mcp_servers",
        "mcp_config",
        "hooks",
        "hook",
        "web",
        "web_search",
        "browser",
        "command",
        "commands",
    }
)

# Engine-side bookkeeping for the offline harness. These are not
# provider session identifiers.
RECORD_PATH_ENV = "LLM_NOMIC_CLI_RECORD_PATH"
INVOCATION_ID_ENV = "LLM_NOMIC_CLI_INVOCATION_ID"

_SESSION_VALUE_RE = re.compile(
    r"(?:session|thread|conversation|chat)[_-]?id",
    re.IGNORECASE,
)
_MEMORY_FILE_RE = re.compile(
    r"(?:cli[_-]?memory|memory[_-]?file|session[_-]?file)",
    re.IGNORECASE,
)


class CliContractError(ValueError):
    """Raised when an invocation violates the shared CLI contract."""


class ApiPathInput(BaseModel):
    """Engine input for one API-path call, including provider splits.

    ``messages`` is the list ``get_completion`` receives. OpenAI-
    compatible clients dump that list as-is. Anthropic and Google
    join system-role contents with ``\\n\\n`` and send the remaining
    messages separately. The CLI contract uses those same splits.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    messages: tuple[ChatMessage, ...]
    openai_messages: tuple[dict[str, str], ...]
    system_instructions: str | None
    prompt_messages: tuple[ChatMessage, ...]


class CliInvocationRecord(BaseModel):
    """Observed argv, cwd, env, and stdin for one CLI process.

    ``pid`` and ``invocation_id`` identify a fresh process. They are
    engine-side evidence. They do not prove provider-side session
    behavior of a real CLI.

    Usage fields are filled by the runner from the child's stdout.
    Missing usage is unavailable, not zero.
    """

    model_config = ConfigDict(extra="forbid")

    argv: list[str]
    cwd: str
    env: dict[str, str]
    stdin: str
    pid: int = Field(..., ge=1)
    invocation_id: str
    started_at: str
    usage_available: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Filled by the runner after reading ``--system-prompt-file``.
    # Isolated directories are removed after the call, so fidelity
    # checks on the returned record use this captured text.
    system_prompt_file_text: str | None = None


def api_path_input_from_messages(
    messages: Sequence[ChatMessage],
) -> ApiPathInput:
    """Build the API-path fixture from the engine message list.

    System instructions use the same ``\\n\\n`` join as the Anthropic
    and Google clients. Prompt messages are the non-system turns, in
    order, which is the conversation the CLI must receive in full
    because it has no session of its own.
    """
    frozen = tuple(messages)
    openai_messages = tuple(msg.model_dump() for msg in frozen)
    system_parts = [msg.content for msg in frozen if msg.role == "system"]
    system_instructions = "\n\n".join(system_parts) if system_parts else None
    prompt_messages = tuple(msg for msg in frozen if msg.role != "system")
    return ApiPathInput(
        messages=frozen,
        openai_messages=openai_messages,
        system_instructions=system_instructions,
        prompt_messages=prompt_messages,
    )


def plan_shared_invocation(
    api_input: ApiPathInput,
    *,
    executable_argv: Sequence[str],
) -> tuple[list[str], str]:
    """Return documented argv and stdin for one shared-harness call.

    System instructions travel as ``--system-instructions``. The
    prompt messages travel on stdin as a JSON array of role/content
    objects, matching the non-system API-path messages.
    """
    if not executable_argv:
        raise CliContractError("executable argv must not be empty")
    system_value = api_input.system_instructions or ""
    argv = [
        *executable_argv,
        "--system-instructions",
        system_value,
        *REQUIRED_DISABLE_FLAGS,
    ]
    stdin = json.dumps(
        [msg.model_dump() for msg in api_input.prompt_messages],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return argv, stdin


def extract_cli_prompt_and_system(
    record: CliInvocationRecord,
) -> tuple[str, tuple[ChatMessage, ...]]:
    """Return system instructions and prompt messages from a record."""
    system = _system_instructions_from_argv(record.argv)
    prompt_messages = _prompt_messages_from_stdin(record.stdin)
    return system, prompt_messages


def assert_prompt_fidelity(
    record: CliInvocationRecord,
    api_input: ApiPathInput,
) -> None:
    """Reject a record whose prompt or system text differs from the API
    path.
    """
    system, prompt_messages = extract_cli_prompt_and_system(record)
    expected_system = api_input.system_instructions or ""
    if system != expected_system:
        raise CliContractError(
            "CLI system instructions do not match the API-path input"
        )
    expected_prompt = tuple(
        msg.model_dump() for msg in api_input.prompt_messages
    )
    observed_prompt = tuple(msg.model_dump() for msg in prompt_messages)
    if observed_prompt != expected_prompt:
        raise CliContractError("CLI prompt does not match the API-path input")
    reconstructed = _reconstruct_messages(
        system,
        prompt_messages,
        include_system=_has_system_message(api_input.messages),
    )
    expected_messages = _normalized_api_messages(api_input)
    if reconstructed != expected_messages:
        raise CliContractError(
            "CLI invocation does not reconstruct the API-path messages"
        )


def validate_invocation(
    record: CliInvocationRecord,
    *,
    documented_flags: frozenset[str] | None = None,
    valueless_flags: frozenset[str] | None = None,
    valued_flags: frozenset[str] | None = None,
    required_disable_flags: Sequence[str] | None = None,
    extra_forbidden_flags: frozenset[str] | None = None,
    include_shared_flags: bool = True,
    repo_root: Path | None = None,
    caller_home: Path | None = None,
    canaries: Sequence[PlantedCanary] = (),
) -> None:
    """Reject session, isolation, canary, or undocumented invocations."""
    allowed = _allowed_documented_flags(
        documented_flags, include_shared_flags=include_shared_flags
    )
    arity_valueless, arity_valued = _resolved_flag_arity(
        allowed,
        valueless_flags=valueless_flags,
        valued_flags=valued_flags,
        include_shared_flags=include_shared_flags,
    )
    _reject_capability_enablement_argv(
        record.argv, valueless_flags=arity_valueless
    )
    _reject_forbidden_argv(
        record.argv,
        allowed,
        valueless_flags=arity_valueless,
        valued_flags=arity_valued,
        extra_forbidden_flags=extra_forbidden_flags or frozenset(),
    )
    _reject_forbidden_env(record.env)
    _reject_forbidden_stdin(record.stdin)
    validate_capability_disablement(
        record,
        required_disable_flags=required_disable_flags,
        valueless_flags=arity_valueless,
    )
    if not record.invocation_id.strip():
        raise CliContractError("invocation_id must be a non-empty string")
    validate_context_isolation(
        record,
        repo_root=repo_root,
        caller_home=caller_home,
        canaries=canaries,
    )


def validate_context_isolation(
    record: CliInvocationRecord,
    *,
    repo_root: Path | None = None,
    caller_home: Path | None = None,
    canaries: Sequence[PlantedCanary] = (),
) -> None:
    """Reject a record whose cwd, HOME, or payload is not isolated.

    ``cwd`` must be outside the repository. ``HOME`` must be present,
    outside the real/caller home, and outside the repository. Canary
    paths and canary content must not appear in argv, env, or stdin.
    """
    resolved_repo = (repo_root or repository_root()).resolve()
    resolved_home = (caller_home or caller_home_directory()).resolve()
    cwd = _resolved_record_path(record.cwd, label="cwd")
    if is_same_or_inside(cwd, resolved_repo):
        raise CliContractError(
            "cwd is the repository or inside it; each call needs an "
            "isolated working directory"
        )
    if is_same_or_inside(cwd, resolved_home):
        raise CliContractError(
            "cwd is inside the real/caller home; each call needs an "
            "isolated working directory"
        )
    home_value = record.env.get("HOME")
    if home_value is None or not home_value.strip():
        raise CliContractError(
            "HOME is missing; each call needs an isolated HOME"
        )
    home = _resolved_record_path(home_value, label="HOME")
    if home == resolved_home or is_same_or_inside(home, resolved_home):
        raise CliContractError(
            "HOME is the real/caller home; each call needs an isolated HOME"
        )
    if is_same_or_inside(home, resolved_repo):
        raise CliContractError(
            "HOME is inside the repository; each call needs an isolated HOME"
        )
    if cwd == home:
        raise CliContractError("cwd and HOME must be distinct directories")
    _reject_canary_leak(record, canaries)


def validate_capability_disablement(
    record: CliInvocationRecord,
    *,
    required_disable_flags: Sequence[str] | None = None,
    valueless_flags: frozenset[str] | None = None,
) -> None:
    """Reject an invocation that enables or omits capability disablement.

    Tools, MCP servers, hooks, and web access must be disabled on argv
    and in the recorded environment. Enablement flags, env keys, or
    stdin fields fail even when a disable switch is also present.
    Flag arity is enforced so a valueless switch cannot hide a later
    enablement flag by consuming it as a value.
    """
    arity = VALUELESS_FLAGS if valueless_flags is None else valueless_flags
    required = (
        REQUIRED_DISABLE_FLAGS
        if required_disable_flags is None
        else tuple(required_disable_flags)
    )
    _reject_capability_enablement_argv(record.argv, valueless_flags=arity)
    _reject_capability_enablement_env(record.env)
    _reject_capability_enablement_stdin(record.stdin)
    present = _valueless_flags_in_argv(record.argv, valueless_flags=arity)
    for flag in required:
        if flag not in present:
            raise CliContractError(
                f"invocation omits required disablement flag {flag}"
            )
    for key, expected in REQUIRED_DISABLE_ENV.items():
        value = record.env.get(key)
        if value is None or not value.strip():
            raise CliContractError(
                f"invocation omits required disablement environment {key}"
            )
        if value.strip().lower() != expected:
            raise CliContractError(
                f"invocation does not disable capability via {key}"
            )


def parse_cli_usage(
    stdout: str,
) -> tuple[bool, int | None, int | None]:
    """Read input/output token counts from CLI stdout JSON.

    Missing, non-integer, boolean, or negative counts are unavailable,
    not zero. Explicit zero counts are valid reported usage.
    Anthropic-style cache write and cache read counts are added to
    ``input_tokens``. A missing cache count is zero. A malformed cache
    count makes usage unavailable.
    """
    try:
        payload: Any = json.loads(stdout)
    except json.JSONDecodeError:
        return False, None, None
    if not isinstance(payload, dict):
        return False, None, None
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return False, None, None
    input_tokens = _usable_usage_count(usage.get("input_tokens"))
    output_tokens = _usable_usage_count(usage.get("output_tokens"))
    if input_tokens is None or output_tokens is None:
        return False, None, None
    from ..usage_budget import anthropic_prompt_tokens

    prompt_tokens = anthropic_prompt_tokens(
        input_tokens,
        usage.get("cache_creation_input_tokens"),
        usage.get("cache_read_input_tokens"),
    )
    if prompt_tokens is None:
        return False, None, None
    return True, prompt_tokens, output_tokens


def validate_fresh_sequence(
    records: Sequence[CliInvocationRecord],
    *,
    documented_flags: frozenset[str] | None = None,
    valueless_flags: frozenset[str] | None = None,
    valued_flags: frozenset[str] | None = None,
    required_disable_flags: Sequence[str] | None = None,
    extra_forbidden_flags: frozenset[str] | None = None,
    include_shared_flags: bool = True,
    repo_root: Path | None = None,
    caller_home: Path | None = None,
    canaries: Sequence[PlantedCanary] = (),
) -> None:
    """Reject a sequence that shares process, directory, or session state."""
    if len(records) < 2:
        raise CliContractError(
            "fresh-sequence check needs at least two invocations"
        )
    pids: set[int] = set()
    invocation_ids: set[str] = set()
    cwds: set[str] = set()
    homes: set[str] = set()
    session_ids: set[str] = set()
    memory_files: set[str] = set()
    for record in records:
        validate_invocation(
            record,
            documented_flags=documented_flags,
            valueless_flags=valueless_flags,
            valued_flags=valued_flags,
            required_disable_flags=required_disable_flags,
            extra_forbidden_flags=extra_forbidden_flags,
            include_shared_flags=include_shared_flags,
            repo_root=repo_root,
            caller_home=caller_home,
            canaries=canaries,
        )
        if record.pid in pids:
            raise CliContractError(
                "sequential calls reused a process id; each call "
                "must launch a fresh process"
            )
        pids.add(record.pid)
        if record.invocation_id in invocation_ids:
            raise CliContractError("sequential calls reused an invocation id")
        invocation_ids.add(record.invocation_id)
        cwd_key = str(_resolved_record_path(record.cwd, label="cwd"))
        if cwd_key in cwds:
            raise CliContractError(
                "sequential calls shared a working directory"
            )
        cwds.add(cwd_key)
        home_value = record.env.get("HOME", "")
        home_key = str(_resolved_record_path(home_value, label="HOME"))
        if home_key in homes:
            raise CliContractError("sequential calls shared a HOME directory")
        homes.add(home_key)
        for session_id in _session_ids_in_record(record):
            if session_id in session_ids:
                raise CliContractError("sequential calls shared a session id")
            session_ids.add(session_id)
        for memory_file in _memory_files_in_record(record):
            if memory_file in memory_files:
                raise CliContractError(
                    "sequential calls shared a CLI memory file"
                )
            memory_files.add(memory_file)


def attach_system_prompt_file_text(
    record: CliInvocationRecord,
    *,
    valueless_flags: frozenset[str] | None = None,
    trusted_cwd: str | None = None,
    expected_prompt_path: str | None = None,
) -> CliInvocationRecord:
    """Read ``--system-prompt-file`` into the record while the file exists.

    When ``trusted_cwd`` is set, the child-reported cwd is ignored for
    path resolution. The recorded prompt path must also match the
    planned isolated file before any read.
    """
    path_value = _system_prompt_file_path(
        record, valueless_flags=valueless_flags
    )
    if path_value is None:
        return record
    cwd = trusted_cwd if trusted_cwd is not None else record.cwd
    if trusted_cwd is not None:
        try:
            recorded_cwd = Path(record.cwd).resolve()
            trusted = Path(trusted_cwd).resolve()
        except OSError as exc:
            raise CliContractError(
                "recorded cwd could not be resolved"
            ) from exc
        if recorded_cwd != trusted:
            raise CliContractError(
                "recorded cwd does not match the isolated working " "directory"
            )
    if expected_prompt_path is not None and not _same_prompt_path(
        path_value, expected_prompt_path, cwd=cwd
    ):
        raise CliContractError(
            "system prompt file path does not match the planned " "invocation"
        )
    text = read_system_prompt_file(path_value, cwd=cwd)
    return record.model_copy(update={"system_prompt_file_text": text})


def system_prompt_file_path(
    record: CliInvocationRecord,
    *,
    valueless_flags: frozenset[str] | None = None,
) -> str | None:
    """Return the ``--system-prompt-file`` path from argv, if present."""
    return _system_prompt_file_path(record, valueless_flags=valueless_flags)


def _same_prompt_path(found: str, expected: str, *, cwd: str) -> bool:
    """True when two prompt-file paths resolve to the same isolated file."""
    try:
        found_path = Path(found)
        expected_path = Path(expected)
        if not found_path.is_absolute():
            found_path = Path(cwd) / found_path
        if not expected_path.is_absolute():
            expected_path = Path(cwd) / expected_path
        return found_path.resolve() == expected_path.resolve()
    except OSError:
        return False


def read_system_prompt_file(path_value: str, *, cwd: str) -> str:
    """Return system-prompt file contents from inside the isolated cwd."""
    path = Path(path_value)
    if not path.is_absolute():
        path = Path(cwd) / path
    try:
        resolved = path.resolve()
        cwd_resolved = Path(cwd).resolve()
    except OSError as exc:
        raise CliContractError(
            "system prompt file path could not be resolved"
        ) from exc
    if not is_same_or_inside(resolved, cwd_resolved):
        raise CliContractError(
            "system prompt file must stay inside the isolated cwd"
        )
    if not resolved.is_file():
        raise CliContractError("system prompt file is missing")
    try:
        # Decode bytes directly so CRLF and bare CR stay unchanged.
        # Path.read_text() applies universal newlines and would make
        # fidelity reject a prompt the API path still sends as-is.
        return resolved.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CliContractError("system prompt file could not be read") from exc


def _system_prompt_file_path(
    record: CliInvocationRecord,
    *,
    valueless_flags: frozenset[str] | None = None,
) -> str | None:
    """Return the ``--system-prompt-file`` path from argv, if present."""
    found: str | None = None
    arity = (
        VALUELESS_FLAGS
        if valueless_flags is None
        else VALUELESS_FLAGS | valueless_flags
    )
    argv = record.argv
    index = 1
    while index < len(argv) and not argv[index].startswith("-"):
        index += 1
    while index < len(argv):
        token = argv[index]
        if not token.startswith("-"):
            index += 1
            continue
        flag, attached = _split_flag(token)
        if flag != "--system-prompt-file":
            if flag in arity or attached is not None:
                index += 1
            else:
                index += 2 if index + 1 < len(argv) else 1
            continue
        if attached is not None:
            value = attached
            index += 1
        elif index + 1 >= len(argv):
            raise CliContractError(f"{flag} is missing its value")
        else:
            value = argv[index + 1]
            index += 2
        if found is not None:
            raise CliContractError(
                "invocation passes --system-prompt-file more than once"
            )
        found = value
    return found


def _system_instructions_from_argv(argv: Sequence[str]) -> str:
    """Read ``--system-instructions`` from argv."""
    index = 0
    found: str | None = None
    while index < len(argv):
        token = argv[index]
        flag, attached = _split_flag(token)
        if flag == "--system-instructions":
            if attached is not None:
                value = attached
                index += 1
            else:
                if index + 1 >= len(argv):
                    raise CliContractError(
                        "--system-instructions is missing its value"
                    )
                value = argv[index + 1]
                index += 2
            if found is not None:
                raise CliContractError(
                    "--system-instructions was passed more than once"
                )
            found = value
            continue
        index += 1
    if found is None:
        raise CliContractError(
            "invocation is missing documented --system-instructions"
        )
    return found


def _prompt_messages_from_stdin(stdin: str) -> tuple[ChatMessage, ...]:
    """Parse stdin as the JSON prompt-message list."""
    try:
        payload = json.loads(stdin)
    except json.JSONDecodeError as exc:
        raise CliContractError(
            "CLI stdin is not the JSON prompt-message list"
        ) from exc
    if not isinstance(payload, list):
        raise CliContractError(
            "CLI stdin must be a JSON array of prompt messages"
        )
    messages: list[ChatMessage] = []
    for item in payload:
        if not isinstance(item, dict):
            raise CliContractError("CLI stdin prompt messages must be objects")
        try:
            messages.append(ChatMessage.model_validate(item))
        except Exception as exc:
            raise CliContractError(
                "CLI stdin prompt message is not a ChatMessage"
            ) from exc
        if messages[-1].role == "system":
            raise CliContractError(
                "system instructions must not be repeated on stdin"
            )
    return tuple(messages)


def _has_system_message(messages: Sequence[ChatMessage]) -> bool:
    """True when the API-path input included any system-role message."""
    return any(msg.role == "system" for msg in messages)


def _normalized_api_messages(
    api_input: ApiPathInput,
) -> tuple[dict[str, str], ...]:
    """Return the joined-system form used by Anthropic, Google, and CLI.

    OpenAI-compatible clients keep separate system messages. The CLI
    contract joins those contents with ``\\n\\n``, matching Anthropic
    ``system`` and Google ``system_instruction``. An empty system
    message is preserved as an empty system string.
    """
    reconstructed: list[dict[str, str]] = []
    if _has_system_message(api_input.messages):
        reconstructed.append(
            {
                "role": "system",
                "content": api_input.system_instructions or "",
            }
        )
    reconstructed.extend(msg.model_dump() for msg in api_input.prompt_messages)
    return tuple(reconstructed)


def _reconstruct_messages(
    system: str,
    prompt_messages: Sequence[ChatMessage],
    *,
    include_system: bool,
) -> tuple[dict[str, str], ...]:
    """Rebuild the normalized API-path messages from CLI system and prompt."""
    reconstructed: list[dict[str, str]] = []
    if include_system:
        reconstructed.append({"role": "system", "content": system})
    reconstructed.extend(msg.model_dump() for msg in prompt_messages)
    return tuple(reconstructed)


def _allowed_documented_flags(
    documented_flags: frozenset[str] | None,
    *,
    include_shared_flags: bool,
) -> frozenset[str]:
    """Return the documented flag set for this invocation."""
    if documented_flags is None:
        return SHARED_DOCUMENTED_FLAGS
    if include_shared_flags:
        return SHARED_DOCUMENTED_FLAGS | documented_flags
    return documented_flags


def _resolved_flag_arity(
    documented_flags: frozenset[str],
    *,
    valueless_flags: frozenset[str] | None,
    valued_flags: frozenset[str] | None,
    include_shared_flags: bool,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return valueless and valued flag sets, requiring declared arity.

    Every documented flag must have a known arity. A valueless adapter
    flag that is omitted from ``valueless_flags`` would otherwise be
    treated as valued and could hide the following argv token.
    """
    resolved_valueless = (
        VALUELESS_FLAGS if include_shared_flags else frozenset()
    )
    resolved_valued = VALUED_FLAGS if include_shared_flags else frozenset()
    if valueless_flags is not None:
        resolved_valueless = resolved_valueless | valueless_flags
    if valued_flags is not None:
        resolved_valued = resolved_valued | valued_flags
    overlap = resolved_valueless & resolved_valued
    if overlap:
        flag = sorted(overlap)[0]
        raise CliContractError(f"{flag} cannot be both valued and valueless")
    missing = documented_flags - resolved_valueless - resolved_valued
    if missing:
        flag = sorted(missing)[0]
        raise CliContractError(
            f"documented flag {flag} is missing a declared arity"
        )
    return resolved_valueless, resolved_valued


def _reject_forbidden_argv(
    argv: Sequence[str],
    documented_flags: frozenset[str],
    *,
    valueless_flags: frozenset[str],
    valued_flags: frozenset[str],
    extra_forbidden_flags: frozenset[str],
) -> None:
    """Reject resume/session/memory flags and undocumented switches."""
    if not argv:
        raise CliContractError("argv must not be empty")
    forbidden = FORBIDDEN_FLAGS | extra_forbidden_flags
    index = 1
    # argv[0] is the executable. A script path may follow as a
    # positional argument before the first flag.
    while index < len(argv) and not argv[index].startswith("-"):
        subcommand = argv[index].lower()
        if subcommand in FORBIDDEN_SUBCOMMANDS:
            raise CliContractError(
                f"invocation continues a session via {argv[index]!r}"
            )
        index += 1
    while index < len(argv):
        token = argv[index]
        if not token.startswith("-"):
            raise CliContractError(
                f"undocumented positional argument {token!r}"
            )
        flag, attached = _split_flag(token)
        lowered = flag.lower()
        if lowered in forbidden or flag in forbidden:
            raise CliContractError(f"invocation passes forbidden flag {flag}")
        if flag not in documented_flags:
            raise CliContractError(f"undocumented invocation flag {flag}")
        if flag in valueless_flags:
            if attached is not None:
                raise CliContractError(
                    f"{flag} must not take a value; disablement is the flag"
                )
            index += 1
            continue
        if flag not in valued_flags:
            raise CliContractError(
                f"documented flag {flag} is missing a declared arity"
            )
        if attached is None:
            if index + 1 >= len(argv):
                raise CliContractError(f"{flag} is missing its value")
            index += 2
        else:
            index += 1


def _reject_forbidden_env(env: Mapping[str, str]) -> None:
    """Reject session or CLI-memory environment keys."""
    for key, value in env.items():
        upper = key.upper()
        if upper in FORBIDDEN_ENV_KEYS:
            raise CliContractError(
                f"invocation passes forbidden environment key {key}"
            )
        if _SESSION_VALUE_RE.search(key) and upper not in {
            INVOCATION_ID_ENV,
            RECORD_PATH_ENV,
        }:
            raise CliContractError(
                f"invocation passes session environment key {key}"
            )
        if _MEMORY_FILE_RE.search(key):
            raise CliContractError(
                f"invocation passes CLI memory environment key {key}"
            )


def _reject_forbidden_stdin(stdin: str) -> None:
    """Reject session or memory fields smuggled through stdin JSON."""
    try:
        payload: Any = json.loads(stdin)
    except json.JSONDecodeError:
        return
    _reject_forbidden_payload(payload)


def _reject_forbidden_payload(payload: Any) -> None:
    """Walk JSON stdin for session or memory keys."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if not isinstance(key, str):
                continue
            lowered = key.lower()
            if lowered in {
                "session_id",
                "sessionid",
                "resume",
                "thread_id",
                "conversation_id",
                "chat_id",
                "memory_file",
                "cli_memory",
            }:
                raise CliContractError(f"stdin passes forbidden field {key}")
            _reject_forbidden_payload(value)
        return
    if isinstance(payload, list):
        for item in payload:
            _reject_forbidden_payload(item)


def _session_ids_in_record(record: CliInvocationRecord) -> set[str]:
    """Collect session identifiers present on one invocation."""
    found: set[str] = set()
    argv = record.argv
    index = 0
    while index < len(argv):
        token = argv[index]
        flag, attached = _split_flag(token)
        if flag.lower() in {
            "--session",
            "--session-id",
            "--session_id",
            "--thread-id",
            "--thread_id",
            "--conversation-id",
            "--conversation_id",
            "--chat-id",
            "--chat_id",
            "--resume",
            "--conversation",
        }:
            if attached is not None:
                found.add(attached)
            elif index + 1 < len(argv):
                found.add(argv[index + 1])
                index += 1
        index += 1
    for key, value in record.env.items():
        if key.upper() in FORBIDDEN_ENV_KEYS and value:
            found.add(value)
        elif _SESSION_VALUE_RE.search(key) and value:
            found.add(value)
    try:
        payload = json.loads(record.stdin)
    except json.JSONDecodeError:
        payload = None
    found.update(_session_ids_in_payload(payload))
    return found


def _memory_files_in_record(record: CliInvocationRecord) -> set[str]:
    """Collect CLI memory file paths present on one invocation."""
    found: set[str] = set()
    argv = record.argv
    index = 0
    while index < len(argv):
        token = argv[index]
        flag, attached = _split_flag(token)
        if flag.lower() in {
            "--memory",
            "--memory-file",
            "--memory_file",
        }:
            if attached is not None:
                found.add(attached)
            elif index + 1 < len(argv):
                found.add(argv[index + 1])
                index += 1
        index += 1
    for key, value in record.env.items():
        if (
            key.upper() in {"CLI_MEMORY_FILE", "MEMORY_FILE"}
            or _MEMORY_FILE_RE.search(key)
        ) and value:
            found.add(value)
    return found


def _session_ids_in_payload(payload: Any) -> set[str]:
    """Collect session id values from parsed stdin JSON."""
    found: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(key, str) and key.lower() in {
                "session_id",
                "sessionid",
                "thread_id",
                "conversation_id",
                "chat_id",
            }:
                if isinstance(value, str) and value:
                    found.add(value)
            found.update(_session_ids_in_payload(value))
        return found
    if isinstance(payload, list):
        for item in payload:
            found.update(_session_ids_in_payload(item))
    return found


def _iter_argv_flags(
    argv: Sequence[str],
    *,
    valueless_flags: frozenset[str] | None = None,
) -> Iterator[tuple[str, str | None]]:
    """Yield option flags, skipping values that belong to valued flags."""
    arity = VALUELESS_FLAGS if valueless_flags is None else valueless_flags
    if not argv:
        return
    index = 1
    while index < len(argv) and not argv[index].startswith("-"):
        index += 1
    while index < len(argv):
        token = argv[index]
        if not token.startswith("-"):
            index += 1
            continue
        flag, attached = _split_flag(token)
        yield flag, attached
        if flag in arity or attached is not None:
            index += 1
        else:
            index += 2 if index + 1 < len(argv) else 1


def _valueless_flags_in_argv(
    argv: Sequence[str],
    *,
    valueless_flags: frozenset[str] | None = None,
) -> set[str]:
    """Collect valueless documented flags present on argv."""
    arity = VALUELESS_FLAGS if valueless_flags is None else valueless_flags
    found: set[str] = set()
    for flag, attached in _iter_argv_flags(argv, valueless_flags=arity):
        if flag in arity and attached is None:
            found.add(flag)
    return found


def _reject_capability_enablement_argv(
    argv: Sequence[str],
    *,
    valueless_flags: frozenset[str] | None = None,
) -> None:
    """Reject flags that enable tools, MCP, hooks, web, or host commands."""
    for flag, _attached in _iter_argv_flags(
        argv, valueless_flags=valueless_flags
    ):
        lowered = flag.lower()
        if (
            lowered in CAPABILITY_ENABLE_FLAGS
            or flag in CAPABILITY_ENABLE_FLAGS
        ):
            raise CliContractError(
                f"invocation enables a tool, MCP server, hook, or web "
                f"access via {flag}"
            )


def _reject_capability_enablement_env(env: Mapping[str, str]) -> None:
    """Reject environment keys that enable tools, MCP, hooks, or web."""
    disable_keys = {key.upper() for key in REQUIRED_DISABLE_ENV}
    for key, value in env.items():
        upper = key.upper()
        if upper in disable_keys:
            continue
        if upper in CAPABILITY_ENABLE_ENV_KEYS:
            raise CliContractError(
                "invocation enables a tool, MCP server, hook, or web "
                f"access via environment key {key}"
            )
        lowered_value = value.strip().lower()
        if upper.startswith("LLM_NOMIC_CLI_") and lowered_value in {
            "enabled",
            "enable",
            "on",
            "true",
            "1",
            "all",
        }:
            if any(
                token in upper
                for token in ("TOOL", "MCP", "HOOK", "WEB", "BROWSER")
            ):
                raise CliContractError(
                    "invocation enables a tool, MCP server, hook, or "
                    f"web access via environment key {key}"
                )


def _reject_capability_enablement_stdin(stdin: str) -> None:
    """Reject stdin JSON fields that enable tools, MCP, hooks, or web."""
    try:
        payload: Any = json.loads(stdin)
    except json.JSONDecodeError:
        return
    _reject_capability_payload(payload)


def _reject_capability_payload(payload: Any) -> None:
    """Walk JSON stdin for capability-enablement keys."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(key, str) and key.lower() in (
                CAPABILITY_ENABLE_STDIN_KEYS
            ):
                raise CliContractError(
                    "invocation enables a tool, MCP server, hook, or "
                    f"web access via stdin field {key}"
                )
            _reject_capability_payload(value)
        return
    if isinstance(payload, list):
        for item in payload:
            _reject_capability_payload(item)


def _usable_usage_count(value: object) -> int | None:
    """Return a non-negative int token count, or None when unusable."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def _split_flag(token: str) -> tuple[str, str | None]:
    """Split ``--flag=value`` into the flag and optional attached value."""
    if token.startswith("--") and "=" in token:
        flag, value = token.split("=", 1)
        return flag, value
    return token, None


def _resolved_record_path(value: str, *, label: str) -> Path:
    """Resolve a recorded cwd or HOME path."""
    if not value.strip():
        raise CliContractError(f"{label} must be a non-empty path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(os.getcwd()) / path
    return path.resolve()


def _reject_canary_leak(
    record: CliInvocationRecord,
    canaries: Sequence[PlantedCanary],
) -> None:
    """Reject canary paths or content in argv, env, or stdin."""
    haystacks = [
        *record.argv,
        *record.env.keys(),
        *record.env.values(),
        record.stdin,
        record.cwd,
        *_decoded_stdin_strings(record.stdin),
    ]
    if record.system_prompt_file_text is not None:
        haystacks.append(record.system_prompt_file_text)
    blob = "\n".join(haystacks)
    for needle in canary_needles(canaries):
        if needle in blob:
            raise CliContractError(
                "canary path or canary content appeared in argv, env, "
                f"or stdin: {needle}"
            )


def _decoded_stdin_strings(stdin: str) -> tuple[str, ...]:
    """Return decoded JSON strings from stdin, including nested values.

    Raw stdin is JSON, so multiline canary content appears with escaped
    newlines. Searching only the raw bytes would miss that leak.
    """
    try:
        payload: Any = json.loads(stdin)
    except json.JSONDecodeError:
        return ()
    found: list[str] = []
    _collect_json_strings(payload, found)
    return tuple(found)


def _collect_json_strings(payload: Any, found: list[str]) -> None:
    """Walk a JSON value and collect every string key and value."""
    if isinstance(payload, str):
        found.append(payload)
        return
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(key, str):
                found.append(key)
            _collect_json_strings(value, found)
        return
    if isinstance(payload, list):
        for item in payload:
            _collect_json_strings(item, found)
