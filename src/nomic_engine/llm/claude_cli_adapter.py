"""Offline Claude Code CLI adapter, disabled by default.

P0d.1: each call is one fresh ``claude --print`` process planned against
the P0b contract. The adapter is not selected by the default game path
and ``create_api_client`` refuses ``claude_cli`` unless a later live
entry point registers it. Tests launch a fake executable named
``claude``. This module does not run a live or paid model call.

Documented invocation uses Claude Code CLI flags only. Documented
authentication routes are ``claude auth login``,
``CLAUDE_CODE_OAUTH_TOKEN`` from ``claude setup-token``, and an
explicit ``ANTHROPIC_API_KEY``. The adapter never copies a parent API
key, never uses ``--bare`` (that mode ignores a subscription login and
requires an API key), and never falls back from one route to another.
"""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from ..data_models import ChatMessage
from ..usage_budget import UsageBudgetGuard
from .cli_contract import (
    FORBIDDEN_ENV_KEYS,
    FORBIDDEN_FLAGS,
    FORBIDDEN_SUBCOMMANDS,
    REQUIRED_DISABLE_ENV,
    ApiPathInput,
    CliContractError,
    CliInvocationRecord,
    api_path_input_from_messages,
    validate_context_isolation,
)
from .cli_isolation import IsolatedInvocation, PlantedCanary
from .cli_runner import (
    OfflineCliRunner,
    materialize_verified_fake_claude,
    require_offline_fake_claude,
)

PROVIDER_NAME = "claude_cli"
EXECUTABLE_NAME = "claude"

# Documented Claude Code flags used by this adapter. ``--print`` and
# ``-p`` are valueless: a following ``--mcp-config`` or ``--resume``
# must remain visible to the contract checks.
CLAUDE_VALUELESS_FLAGS: frozenset[str] = frozenset(
    {
        "--print",
        "-p",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--restricted",
        "--no-chrome",
        "--disable-slash-commands",
    }
)
CLAUDE_VALUED_FLAGS: frozenset[str] = frozenset(
    {
        "--system-prompt",
        "--system-prompt-file",
        "--output-format",
        "--tools",
        "--disallowed-tools",
        "--disallowedTools",
        "--max-turns",
        "--permission-prompts",
        "--model",
    }
)
SYSTEM_PROMPT_FILENAME = "nomic-system-prompt.txt"
# Isolated HOME state directory declared by this adapter. The shared
# runner's two-argument cleanliness check stays strict; tests that
# allow this directory pass it to ``assert_isolated_directories_clean``.
CLAUDE_STATE_DIRNAME = ".claude-config"
CLAUDE_DOCUMENTED_FLAGS: frozenset[str] = (
    CLAUDE_VALUELESS_FLAGS | CLAUDE_VALUED_FLAGS
)

REQUIRED_CLAUDE_VALUELESS_FLAGS: tuple[str, ...] = (
    "--print",
    "--no-session-persistence",
    "--strict-mcp-config",
    "--restricted",
    "--no-chrome",
    "--disable-slash-commands",
)

CLAUDE_DISABLE_ENV: dict[str, str] = {
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1",
}

PAID_OR_TOKEN_AUTH_ENV: frozenset[str] = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
    }
)

AuthRoute = Literal["offline_fake", "subscription", "oauth_token", "api_key"]

DOCUMENTED_AUTH_ROUTES: tuple[str, ...] = (
    "claude auth login",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "ANTHROPIC_API_KEY",
)

_CLAUDE_ENABLE_FLAGS: frozenset[str] = frozenset(
    {
        "--tools",
        "--allowed-tools",
        "--allowedtools",
        "--mcp-config",
        "--mcp-server",
        "--chrome",
        "--hooks",
        "--settings",
        "--plugin-dir",
        "--plugin-url",
        "--add-dir",
    }
)


def select_claude_cli_adapter(
    *,
    enabled: bool = False,
    executable: str | Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    timeout_seconds: float = 10.0,
    max_stdout_bytes: int = 1_048_576,
    max_stderr_bytes: int = 1_048_576,
    usage_guard: UsageBudgetGuard | None = None,
    auth_route: AuthRoute = "offline_fake",
    model_id: str | None = None,
) -> ClaudeCliAdapter:
    """Return the adapter only when the caller opts in.

    The default game path never calls this helper. ``enabled`` defaults
    to false so an accidental import cannot spawn the CLI.
    """
    if not enabled:
        raise CliContractError(
            "claude_cli adapter is disabled by default and is not "
            "selected by the default game path"
        )
    if executable is None:
        raise CliContractError(
            "claude_cli requires an explicit executable path; PATH "
            "lookup of claude is refused"
        )
    return ClaudeCliAdapter(
        executable,
        enabled=True,
        extra_env=extra_env,
        timeout_seconds=timeout_seconds,
        max_stdout_bytes=max_stdout_bytes,
        max_stderr_bytes=max_stderr_bytes,
        usage_guard=usage_guard,
        auth_route=auth_route,
        model_id=model_id,
    )


class ClaudeCliAdapter:
    """Launch one isolated fake or opted-in Claude CLI process per call."""

    def __init__(
        self,
        executable: str | Path,
        *,
        enabled: bool = False,
        extra_env: Mapping[str, str] | None = None,
        timeout_seconds: float = 10.0,
        max_stdout_bytes: int = 1_048_576,
        max_stderr_bytes: int = 1_048_576,
        usage_guard: UsageBudgetGuard | None = None,
        auth_route: AuthRoute = "offline_fake",
        model_id: str | None = None,
    ) -> None:
        if not enabled:
            raise CliContractError(
                "claude_cli adapter is disabled by default and is not "
                "selected by the default game path"
            )
        if auth_route != "offline_fake":
            raise CliContractError(
                "claude_cli live authentication routes are documentation "
                "only in this offline packet and cannot launch a process"
            )
        path = Path(executable)
        if not path.is_file():
            raise CliContractError(
                "claude_cli executable must be an existing file"
            )
        require_offline_fake_claude(path)
        _refuse_auth_fallback(extra_env or {}, auth_route=auth_route)
        _refuse_bare_equivalent_env(extra_env or {})
        self._source_executable = path.resolve()
        self._extra_env = dict(extra_env or {})
        self._timeout_seconds = timeout_seconds
        self._max_stdout_bytes = max_stdout_bytes
        self._max_stderr_bytes = max_stderr_bytes
        self._usage_guard = usage_guard
        self._model_id = model_id
        self._auth_route = auth_route

    def invoke(
        self,
        messages: Sequence[ChatMessage],
        *,
        cancel_event: threading.Event | None = None,
    ) -> CliInvocationRecord:
        """Run one fresh Claude CLI process for these engine messages."""
        root, verified = materialize_verified_fake_claude(
            self._source_executable
        )
        try:
            runner = OfflineCliRunner(
                [str(verified)],
                extra_env=self._extra_env,
                timeout_seconds=self._timeout_seconds,
                max_stdout_bytes=self._max_stdout_bytes,
                max_stderr_bytes=self._max_stderr_bytes,
                usage_guard=self._usage_guard,
                refuse_provider_binaries=False,
                plan_invocation=self._plan,
                validate_record=self._validate_claude_record,
                check_prompt_fidelity=self._check_claude_fidelity,
                isolation_env=_claude_isolation_env,
                isolation_prepare=_prepare_claude_system_prompt_file,
                system_prompt_valueless_flags=CLAUDE_VALUELESS_FLAGS,
            )
            record = runner.invoke(messages, cancel_event=cancel_event)
            return _redact_credential_env(record)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def _plan(
        self,
        api_input: ApiPathInput,
        executable_argv: Sequence[str],
    ) -> tuple[list[str], str]:
        return plan_claude_invocation(
            api_input,
            executable_argv=executable_argv,
            model_id=self._model_id,
        )

    def _validate_claude_record(
        self,
        record: CliInvocationRecord,
        canaries: Sequence[PlantedCanary],
    ) -> None:
        validate_claude_invocation(
            record,
            auth_route=self._auth_route,
            canaries=canaries,
        )

    def _check_claude_fidelity(
        self,
        record: CliInvocationRecord,
        api_input: ApiPathInput,
    ) -> None:
        _assert_claude_api_path(record, api_input)


def plan_claude_invocation(
    api_input: ApiPathInput,
    *,
    executable_argv: Sequence[str],
    model_id: str | None = None,
) -> tuple[list[str], str]:
    """Return documented Claude argv and P0b stdin for one call."""
    if not executable_argv:
        raise CliContractError("executable argv must not be empty")
    system_value = api_input.system_instructions or ""
    argv = [
        *executable_argv,
        "--print",
        "--output-format",
        "json",
        "--system-prompt",
        system_value,
        "--tools",
        "",
        "--disallowed-tools",
        "*",
        "--disallowed-tools",
        "mcp__*",
        "--strict-mcp-config",
        "--restricted",
        "--no-chrome",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--max-turns",
        "1",
        "--permission-prompts",
        "none",
    ]
    if model_id:
        argv.extend(["--model", model_id])
    stdin = json.dumps(
        [msg.model_dump() for msg in api_input.prompt_messages],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return argv, stdin


def validate_claude_invocation(
    record: CliInvocationRecord,
    *,
    auth_route: AuthRoute = "offline_fake",
    repo_root: Path | None = None,
    caller_home: Path | None = None,
    canaries: Sequence[PlantedCanary] = (),
) -> None:
    """Reject a Claude record that violates the P0b adapter contract."""
    if not record.invocation_id.strip():
        raise CliContractError("invocation_id must be a non-empty string")
    _reject_undocumented_claude_argv(record.argv)
    _reject_forbidden_claude_env(record.env)
    _reject_forbidden_claude_stdin(record.stdin)
    validate_context_isolation(
        record,
        repo_root=repo_root,
        caller_home=caller_home,
        canaries=canaries,
    )
    _reject_claude_capability_enablement(record)
    _require_claude_disablement(record)
    _refuse_auth_fallback(record.env, auth_route=auth_route)
    _refuse_bare_equivalent_env(record.env)
    for key in PAID_OR_TOKEN_AUTH_ENV:
        if key in record.env:
            raise CliContractError(
                "invocation record must not contain credential material"
            )
    for key, expected in REQUIRED_DISABLE_ENV.items():
        value = record.env.get(key)
        if value is None or value.strip().lower() != expected:
            raise CliContractError(
                f"invocation omits required disablement environment {key}"
            )
    for key, expected in CLAUDE_DISABLE_ENV.items():
        if record.env.get(key) != expected:
            raise CliContractError(
                f"invocation omits required Claude disablement {key}"
            )


def validate_claude_fresh_sequence(
    records: Sequence[CliInvocationRecord],
    *,
    canaries: Sequence[PlantedCanary] = (),
) -> None:
    """Reject sequential Claude calls that share process or session state."""
    if len(records) < 2:
        raise CliContractError(
            "fresh-sequence check needs at least two invocations"
        )
    pids: set[int] = set()
    invocation_ids: set[str] = set()
    cwds: set[str] = set()
    homes: set[str] = set()
    for record in records:
        validate_claude_invocation(record, canaries=canaries)
        if record.pid in pids:
            raise CliContractError(
                "sequential calls reused a process id; each call "
                "must launch a fresh process"
            )
        pids.add(record.pid)
        if record.invocation_id in invocation_ids:
            raise CliContractError("sequential calls reused an invocation id")
        invocation_ids.add(record.invocation_id)
        if record.cwd in cwds:
            raise CliContractError(
                "sequential calls shared a working directory"
            )
        cwds.add(record.cwd)
        home_value = record.env.get("HOME", "")
        if home_value in homes:
            raise CliContractError("sequential calls shared a HOME directory")
        homes.add(home_value)


def assert_claude_prompt_fidelity(
    record: CliInvocationRecord,
    messages: Sequence[ChatMessage],
) -> None:
    """Compare a Claude invocation with the API-path fixture."""
    _assert_claude_api_path(record, api_path_input_from_messages(messages))


def default_game_selects_claude_cli(provider: str) -> bool:
    """True only when a provider name is the disabled Claude CLI adapter."""
    return provider == PROVIDER_NAME


def installed_claude_binary() -> str | None:
    """Return the PATH ``claude`` binary, if one is installed."""
    return shutil.which(EXECUTABLE_NAME)


def _claude_isolation_env(isolation: IsolatedInvocation) -> dict[str, str]:
    """Point Claude config at the isolated tree and disable memory files."""
    env = dict(CLAUDE_DISABLE_ENV)
    env["CLAUDE_CONFIG_DIR"] = str(isolation.home / CLAUDE_STATE_DIRNAME)
    return env


def _prepare_claude_system_prompt_file(
    argv: list[str],
    isolation: IsolatedInvocation,
) -> list[str]:
    """Write the system prompt into the isolated cwd and pass the file.

    Linux limits one argv token to 128 KiB. The Nomic system prompt
    carries the ruleset and can grow past that, so the launch uses
    documented ``--system-prompt-file`` instead of ``--system-prompt``.
    """
    rewritten = list(argv)
    try:
        flag_at = rewritten.index("--system-prompt")
    except ValueError as exc:
        raise CliContractError(
            "planned Claude invocation is missing --system-prompt"
        ) from exc
    if flag_at + 1 >= len(rewritten):
        raise CliContractError("--system-prompt is missing its value")
    system_value = rewritten[flag_at + 1]
    prompt_path = isolation.cwd / SYSTEM_PROMPT_FILENAME
    # Write UTF-8 bytes so ``\n`` is not translated to ``os.linesep``.
    # The reader decodes those same bytes for the fidelity check.
    prompt_path.write_bytes(system_value.encode("utf-8"))
    rewritten[flag_at] = "--system-prompt-file"
    rewritten[flag_at + 1] = str(prompt_path)
    return rewritten


def _require_claude_disablement(record: CliInvocationRecord) -> None:
    """Require documented Claude switches that disable tools and sessions."""
    present_valueless = {
        flag
        for flag, attached in _claude_flags(record.argv)
        if attached is None
    }
    for flag in REQUIRED_CLAUDE_VALUELESS_FLAGS:
        if flag not in present_valueless:
            raise CliContractError(
                f"invocation omits required Claude disablement flag {flag}"
            )
    tools_values = [
        value
        for flag, value in _claude_flags(record.argv)
        if flag == "--tools"
    ]
    if tools_values != [""]:
        raise CliContractError(
            "invocation must disable built-in tools with --tools ''"
        )
    disallowed = [
        value
        for flag, value in _claude_flags(record.argv)
        if flag in {"--disallowed-tools", "--disallowedTools"}
    ]
    if "*" not in disallowed or "mcp__*" not in disallowed:
        raise CliContractError(
            "invocation must disable tools and MCP with --disallowed-tools"
        )
    output_formats = [
        value
        for flag, value in _claude_flags(record.argv)
        if flag == "--output-format"
    ]
    if output_formats != ["json"]:
        raise CliContractError("invocation must request --output-format json")
    max_turns = [
        value
        for flag, value in _claude_flags(record.argv)
        if flag == "--max-turns"
    ]
    if max_turns != ["1"]:
        raise CliContractError("invocation must pass --max-turns 1")
    permission_prompts = [
        value
        for flag, value in _claude_flags(record.argv)
        if flag == "--permission-prompts"
    ]
    if permission_prompts != ["none"]:
        raise CliContractError(
            "invocation must pass --permission-prompts none"
        )


def _reject_claude_capability_enablement(
    record: CliInvocationRecord,
) -> None:
    """Reject Claude flags that enable tools, MCP, hooks, or web access."""
    for flag, value in _claude_flags(record.argv):
        lowered = flag.lower()
        if flag == "--tools" or lowered == "--tools":
            if value != "":
                raise CliContractError(
                    "invocation enables a tool, MCP server, hook, or web "
                    f"access via {flag}"
                )
            continue
        if flag in _CLAUDE_ENABLE_FLAGS or lowered in _CLAUDE_ENABLE_FLAGS:
            raise CliContractError(
                "invocation enables a tool, MCP server, hook, or web "
                f"access via {flag}"
            )
    if "--bare" in record.argv:
        raise CliContractError(
            "invocation passes --bare, which ignores subscription login "
            "and requires an API key"
        )


def _assert_claude_api_path(
    record: CliInvocationRecord,
    api_input: ApiPathInput,
) -> None:
    """Compare Claude system-file text and stdin with the API-path input."""
    system = _claude_system_instructions(record)
    expected_system = api_input.system_instructions or ""
    if system != expected_system:
        raise CliContractError(
            "CLI system instructions do not match the API-path input"
        )
    try:
        payload = json.loads(record.stdin)
    except json.JSONDecodeError as exc:
        raise CliContractError(
            "CLI stdin is not the JSON prompt-message list"
        ) from exc
    expected_prompt = [msg.model_dump() for msg in api_input.prompt_messages]
    if payload != expected_prompt:
        raise CliContractError("CLI prompt does not match the API-path input")


def _claude_system_instructions(record: CliInvocationRecord) -> str:
    """Return Claude system text from ``--system-prompt-file`` or argv."""
    found: str | None = None
    found_flag: str | None = None
    for flag, value in _claude_flags(record.argv):
        if flag not in {"--system-prompt", "--system-prompt-file"}:
            continue
        if value is None:
            raise CliContractError(f"{flag} is missing its value")
        if found is not None:
            raise CliContractError(
                f"{found_flag} and {flag} cannot both set system instructions"
            )
        if flag == "--system-prompt-file":
            if record.system_prompt_file_text is None:
                raise CliContractError("system prompt file is missing")
            found = record.system_prompt_file_text
        else:
            found = value
        found_flag = flag
    if found is None:
        raise CliContractError(
            "invocation is missing documented --system-prompt-file"
        )
    return found


def _reject_undocumented_claude_argv(argv: Sequence[str]) -> None:
    """Reject undocumented, forbidden, or wrongly valued Claude flags."""
    if not argv:
        raise CliContractError("argv must not be empty")
    index = 1
    while index < len(argv) and not argv[index].startswith("-"):
        if argv[index].lower() in FORBIDDEN_SUBCOMMANDS:
            raise CliContractError(
                f"invocation continues a session via {argv[index]!r}"
            )
        index += 1
    seen_system = False
    while index < len(argv):
        token = argv[index]
        if not token.startswith("-"):
            raise CliContractError(
                f"undocumented positional argument {token!r}"
            )
        flag, attached = _split_claude_flag(token)
        if flag.lower() in FORBIDDEN_FLAGS or flag in FORBIDDEN_FLAGS:
            raise CliContractError(f"invocation passes forbidden flag {flag}")
        if flag not in CLAUDE_DOCUMENTED_FLAGS:
            raise CliContractError(f"undocumented invocation flag {flag}")
        if flag in CLAUDE_VALUELESS_FLAGS:
            if attached is not None:
                raise CliContractError(f"{flag} must not take a value")
            index += 1
            continue
        if flag not in CLAUDE_VALUED_FLAGS:
            raise CliContractError(
                f"documented flag {flag} is missing a declared arity"
            )
        if attached is None:
            if index + 1 >= len(argv):
                raise CliContractError(f"{flag} is missing its value")
            index += 2
        else:
            index += 1
        if flag in {"--system-prompt", "--system-prompt-file"}:
            if seen_system:
                raise CliContractError(
                    "invocation sets system instructions more than once"
                )
            seen_system = True
    if not seen_system:
        raise CliContractError(
            "invocation is missing documented --system-prompt-file"
        )


def _reject_forbidden_claude_env(env: Mapping[str, str]) -> None:
    """Reject session or memory keys in the Claude child environment."""
    for key, value in env.items():
        if key.upper() in FORBIDDEN_ENV_KEYS and value:
            raise CliContractError(
                f"invocation passes forbidden environment key {key}"
            )


def _reject_forbidden_claude_stdin(stdin: str) -> None:
    """Reject session fields smuggled through Claude stdin JSON."""
    try:
        payload = json.loads(stdin)
    except json.JSONDecodeError:
        return
    _reject_forbidden_claude_payload(payload)


def _reject_forbidden_claude_payload(payload: object) -> None:
    """Walk stdin JSON for session or memory keys."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(key, str) and key.lower() in {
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
            _reject_forbidden_claude_payload(value)
        return
    if isinstance(payload, list):
        for item in payload:
            _reject_forbidden_claude_payload(item)


def _split_claude_flag(token: str) -> tuple[str, str | None]:
    """Split ``--flag=value`` into the flag and optional attached value."""
    if token.startswith("--") and "=" in token:
        flag, value = token.split("=", 1)
        return flag, value
    return token, None


def _claude_flags(
    argv: Sequence[str],
) -> list[tuple[str, str | None]]:
    """Walk Claude argv using the adapter's declared flag arity."""
    found: list[tuple[str, str | None]] = []
    if not argv:
        return found
    index = 1
    while index < len(argv) and not argv[index].startswith("-"):
        index += 1
    while index < len(argv):
        token = argv[index]
        if not token.startswith("-"):
            index += 1
            continue
        flag, attached = _split_claude_flag(token)
        if attached is not None:
            found.append((flag, attached))
            index += 1
            continue
        if flag in CLAUDE_VALUELESS_FLAGS:
            found.append((flag, None))
            index += 1
            continue
        if flag in CLAUDE_VALUED_FLAGS and index + 1 < len(argv):
            found.append((flag, argv[index + 1]))
            index += 2
            continue
        found.append((flag, None))
        index += 1
    return found


def _refuse_auth_fallback(
    env: Mapping[str, str],
    *,
    auth_route: AuthRoute,
) -> None:
    """Refuse live credential routes and any credential material."""
    if auth_route != "offline_fake":
        raise CliContractError(
            "claude_cli live authentication routes are documentation "
            "only in this offline packet and cannot launch a process"
        )
    present = {key for key in PAID_OR_TOKEN_AUTH_ENV if env.get(key)}
    if present:
        names = ", ".join(sorted(present))
        raise CliContractError(
            "offline Claude adapter must not receive auth secrets: " f"{names}"
        )


def _refuse_bare_equivalent_env(env: Mapping[str, str]) -> None:
    """Refuse ``CLAUDE_CODE_SIMPLE``, the environment form of ``--bare``."""
    value = env.get("CLAUDE_CODE_SIMPLE")
    if value is None:
        return
    if value.strip().lower() in {"1", "true", "yes", "on"}:
        raise CliContractError(
            "invocation sets CLAUDE_CODE_SIMPLE, which is equivalent to "
            "--bare and ignores subscription login"
        )


def _redact_credential_env(
    record: CliInvocationRecord,
) -> CliInvocationRecord:
    """Drop credential keys from the returned invocation record."""
    env = {
        key: value
        for key, value in record.env.items()
        if key not in PAID_OR_TOKEN_AUTH_ENV
    }
    return record.model_copy(update={"env": env})
