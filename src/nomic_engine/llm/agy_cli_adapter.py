"""Offline Antigravity CLI (`agy`) adapter, disabled by default.

P0d.2: each call is one fresh headless `agy` process planned against
the P0b contract. The adapter uses only documented invocation flags.
It does not sign in, does not fall back to a paid Gemini API key, and
is not selected by ``create_api_client`` or the default game path.

The invocation record is engine-side evidence. These checks do not
prove how a real `agy` binary behaves after it starts. A live trial
is an owner decision and is outside this packet.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..data_models import ChatMessage
from ..usage_budget import UsageBudgetGuard
from .cli_contract import (
    ApiPathInput,
    CliContractError,
    CliInvocationRecord,
    validate_fresh_sequence,
    validate_invocation,
)
from .cli_isolation import PlantedCanary
from .cli_runner import OfflineCliRunner

PROVIDER = "google_agy_cli"

# Documented Antigravity CLI flags used by this adapter.
# https://antigravity.google/docs/cli/reference/
# https://antigravity.google/docs/cli/headless/
AGY_VALUED_FLAGS: frozenset[str] = frozenset(
    {
        "-p",
        "--print",
        "--prompt",
        "--output-format",
        "--input-format",
        "--model",
        "--settings",
        "--print-timeout",
    }
)
AGY_VALUELESS_FLAGS: frozenset[str] = frozenset(
    {
        "--disable-slash-commands",
        "--no-server",
        "--sandbox",
    }
)
AGY_DOCUMENTED_FLAGS: frozenset[str] = AGY_VALUED_FLAGS | AGY_VALUELESS_FLAGS
AGY_REQUIRED_DISABLE_FLAGS: tuple[str, ...] = (
    "--disable-slash-commands",
    "--no-server",
    "--sandbox",
)

# Documented switches that continue a session, attach to a shared
# server, auto-approve tools, or open an interactive prompt.
AGY_FORBIDDEN_FLAGS: frozenset[str] = frozenset(
    {
        "-c",
        "--continue",
        "--conversation",
        "-i",
        "--prompt-interactive",
        "--dangerously-skip-permissions",
        "--remote-control",
        "--server",
        "--remote-agent",
        "--add-dir",
        "--agent",
    }
)

# Permission deny rules that disable tools, MCP, and web access.
# Deny wins over ask/allow. See Antigravity CLI permissions docs.
AGY_DENY_RULES: tuple[str, ...] = (
    "command(*)",
    "read_file(*)",
    "write_file(*)",
    "read_url(*)",
    "execute_url(*)",
    "mcp(*)",
)

# Paid or alternate billed routes. The adapter never copies these
# into the child environment and never writes modelProvider=gemini.
_PAID_FALLBACK_ENV_KEYS: frozenset[str] = frozenset(
    {
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_GENAI_API_KEY",
        "AGY_ADC_AUTH",
        "GOOGLE_APPLICATION_CREDENTIALS",
    }
)

_DEFAULT_MODEL = "gemini-2.5-flash"

# Marker that identifies the offline agy fake. A real provider binary
# does not contain this string. Identity is the checked-in path, not
# the presence of this marker in an arbitrary script.
OFFLINE_FAKE_AGY_MARKER = "LLM_NOMIC_OFFLINE_FAKE_AGY"
_PROMPT_FLAGS: tuple[str, ...] = ("-p", "--print", "--prompt")
# Linux MAX_ARG_STRLEN is 32 pages, including the trailing NUL.
MAX_AGY_ARGV_TOKEN_BYTES = 32 * 4096 - 1


class AgyCliAdapter:
    """Plan and optionally launch one offline `agy` invocation per call.

    Construction refuses unless ``enabled`` is true. The default game
    path never sets that flag. Tests pass the checked-in offline
    fixture; this class does not search ``PATH`` for a provider binary.
    """

    def __init__(
        self,
        executable: str | Path,
        *,
        enabled: bool = False,
        model: str = _DEFAULT_MODEL,
        extra_env: Mapping[str, str] | None = None,
        timeout_seconds: float = 10.0,
        max_stdout_bytes: int = 1_048_576,
        max_stderr_bytes: int = 1_048_576,
        usage_guard: UsageBudgetGuard | None = None,
    ) -> None:
        if not enabled:
            raise CliContractError(
                "Antigravity CLI adapter is disabled by default"
            )
        path = Path(executable)
        if not path.is_absolute():
            raise CliContractError(
                "agy executable must be an absolute path; "
                "PATH lookup is refused"
            )
        if not path.is_file():
            raise CliContractError(f"agy executable does not exist: {path}")
        require_offline_fake_agy(path)
        if path.name.lower() == "agy" or path.stem.lower() == "agy":
            raise CliContractError("refusing to execute provider binary agy")
        _refuse_paid_fallback_env(extra_env or {})
        self._source_executable = path.resolve()
        self._pinned_fixture_bytes = offline_fake_agy_path().read_bytes()
        self._model = model
        self._extra_env = dict(extra_env or {})
        self._timeout_seconds = timeout_seconds
        self._max_stdout_bytes = max_stdout_bytes
        self._max_stderr_bytes = max_stderr_bytes
        self._usage_guard = usage_guard

    def invoke(
        self,
        messages: Sequence[ChatMessage],
        *,
        cancel_event: threading.Event | None = None,
    ) -> CliInvocationRecord:
        """Run one fresh fake or configured `agy` process."""
        if cancel_event is not None and cancel_event.is_set():
            raise CliContractError("offline CLI stub was cancelled")
        require_offline_fake_agy(self._source_executable)
        if self._source_executable.read_bytes() != self._pinned_fixture_bytes:
            raise CliContractError(
                "agy adapter requires the offline fake fixture; "
                "a real provider binary or host executable is refused"
            )
        if offline_fake_agy_path().read_bytes() != self._pinned_fixture_bytes:
            raise CliContractError(
                "agy adapter requires the offline fake fixture; "
                "a real provider binary or host executable is refused"
            )
        root, verified = materialize_verified_fake_agy(
            self._source_executable,
            pinned_bytes=self._pinned_fixture_bytes,
        )
        try:
            runner = OfflineCliRunner(
                (str(verified),),
                extra_env=self._extra_env,
                timeout_seconds=self._timeout_seconds,
                max_stdout_bytes=self._max_stdout_bytes,
                max_stderr_bytes=self._max_stderr_bytes,
                usage_guard=self._usage_guard,
                plan_invocation=self._plan,
                validate_record=self._validate_record,
                check_prompt_fidelity=assert_agy_prompt_fidelity,
            )
            return runner.invoke(messages, cancel_event=cancel_event)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def _plan(
        self, api_input: ApiPathInput, executable_argv: Sequence[str]
    ) -> tuple[list[str], str]:
        return plan_agy_invocation(
            api_input,
            executable_argv=executable_argv,
            model=self._model,
        )

    def _validate_record(
        self,
        record: CliInvocationRecord,
        canaries: Sequence[PlantedCanary],
    ) -> None:
        validate_agy_invocation(record, canaries=canaries)


def plan_agy_invocation(
    api_input: ApiPathInput,
    *,
    executable_argv: Sequence[str],
    model: str = _DEFAULT_MODEL,
) -> tuple[list[str], str]:
    """Return documented `agy` argv and empty stdin for one call.

    The engine prompt travels on ``-p`` as the Google API-path JSON
    fixture: joined system instructions plus the remaining messages.
    Stdin stays empty so the process cannot become a stream-json
    session.
    """
    if not executable_argv:
        raise CliContractError("executable argv must not be empty")
    argv = [
        *executable_argv,
        "-p",
        agy_prompt_payload(api_input),
        "--output-format",
        "json",
        "--input-format",
        "text",
        "--model",
        model,
        "--settings",
        agy_disablement_settings(),
        "--print-timeout",
        "0s",
        *AGY_REQUIRED_DISABLE_FLAGS,
    ]
    _refuse_oversized_argv(argv)
    return argv, ""


def agy_prompt_payload(api_input: ApiPathInput) -> str:
    """Serialize the Google API-path input as the headless prompt."""
    payload = {
        "system_instruction": api_input.system_instructions or "",
        "contents": [msg.model_dump() for msg in api_input.prompt_messages],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def agy_disablement_settings() -> str:
    """Return inline ``--settings`` JSON that denies tools, MCP, and web."""
    payload = {
        "toolPermission": "strict",
        "allowNonWorkspaceAccess": False,
        "enableTerminalSandbox": True,
        "disableSlashCommands": True,
        "permissions": {"deny": list(AGY_DENY_RULES)},
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def extract_agy_prompt_and_system(
    record: CliInvocationRecord,
) -> tuple[str, tuple[dict[str, str], ...]]:
    """Read the Google API-path fixture back from the `-p` prompt."""
    prompt = _flag_value(record.argv, "-p")
    if prompt is None:
        prompt = _flag_value(record.argv, "--print")
    if prompt is None:
        prompt = _flag_value(record.argv, "--prompt")
    if prompt is None:
        raise CliContractError("agy invocation is missing documented -p")
    try:
        payload = json.loads(prompt)
    except json.JSONDecodeError as exc:
        raise CliContractError(
            "agy -p prompt is not the API-path JSON fixture"
        ) from exc
    if not isinstance(payload, dict):
        raise CliContractError("agy -p prompt must be a JSON object")
    system = payload.get("system_instruction")
    contents = payload.get("contents")
    if not isinstance(system, str):
        raise CliContractError("agy prompt is missing system_instruction")
    if not isinstance(contents, list):
        raise CliContractError("agy prompt is missing contents")
    messages: list[dict[str, str]] = []
    for item in contents:
        if not isinstance(item, dict):
            raise CliContractError("agy prompt contents must be objects")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise CliContractError(
                "agy prompt contents must have role and content"
            )
        messages.append({"role": role, "content": content})
    return system, tuple(messages)


def assert_agy_prompt_fidelity(
    record: CliInvocationRecord,
    api_input: ApiPathInput,
) -> None:
    """Reject an `agy` prompt that differs from the Google API path."""
    system, contents = extract_agy_prompt_and_system(record)
    expected_system = api_input.system_instructions or ""
    if system != expected_system:
        raise CliContractError(
            "CLI system instructions do not match the API-path input"
        )
    expected = tuple(msg.model_dump() for msg in api_input.prompt_messages)
    if contents != expected:
        raise CliContractError("CLI prompt does not match the API-path input")
    if record.stdin:
        raise CliContractError(
            "agy invocation must not send a session prompt on stdin"
        )


def validate_agy_invocation(
    record: CliInvocationRecord,
    *,
    canaries: Sequence[PlantedCanary] = (),
) -> None:
    """Validate one recorded `agy` invocation against the P0b contract."""
    validate_invocation(
        record,
        documented_flags=AGY_DOCUMENTED_FLAGS,
        valueless_flags=AGY_VALUELESS_FLAGS,
        valued_flags=AGY_VALUED_FLAGS,
        required_disable_flags=AGY_REQUIRED_DISABLE_FLAGS,
        extra_forbidden_flags=AGY_FORBIDDEN_FLAGS,
        include_shared_flags=False,
        canaries=canaries,
    )
    _validate_agy_disablement_settings(record)
    _refuse_paid_fallback_env(record.env)
    if record.stdin:
        raise CliContractError(
            "agy invocation must not send a session prompt on stdin"
        )
    _require_single_prompt_operand(record.argv)
    _refuse_oversized_argv(record.argv)
    if _flag_value(record.argv, "--output-format") != "json":
        raise CliContractError("agy invocation must use --output-format json")
    if _flag_value(record.argv, "--input-format") != "text":
        raise CliContractError(
            "agy invocation must use --input-format text; "
            "stream-json continues a session"
        )


def validate_agy_fresh_sequence(
    records: Sequence[CliInvocationRecord],
    *,
    canaries: Sequence[PlantedCanary] = (),
) -> None:
    """Reject sequential `agy` calls that share process or session state."""
    validate_fresh_sequence(
        records,
        documented_flags=AGY_DOCUMENTED_FLAGS,
        valueless_flags=AGY_VALUELESS_FLAGS,
        valued_flags=AGY_VALUED_FLAGS,
        required_disable_flags=AGY_REQUIRED_DISABLE_FLAGS,
        extra_forbidden_flags=AGY_FORBIDDEN_FLAGS,
        include_shared_flags=False,
        canaries=canaries,
    )
    for record in records:
        validate_agy_invocation(record, canaries=canaries)


def documented_agy_login_commands() -> tuple[str, ...]:
    """Documented authentication routes. The adapter does not run them."""
    return (
        "agy login",
        "agy login --no-browser",
        "agy login --status",
    )


def _validate_agy_disablement_settings(record: CliInvocationRecord) -> None:
    """Require `--settings` deny rules for tools, MCP, and web."""
    raw = _flag_value(record.argv, "--settings")
    if raw is None:
        raise CliContractError(
            "agy invocation omits documented --settings disablement"
        )
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CliContractError("agy --settings is not JSON") from exc
    if not isinstance(payload, dict):
        raise CliContractError("agy --settings must be a JSON object")
    if payload.get("modelProvider") == "gemini":
        raise CliContractError(
            "agy --settings must not enable the paid Gemini API route"
        )
    permissions = payload.get("permissions")
    if not isinstance(permissions, dict):
        raise CliContractError("agy --settings omits permissions")
    deny = permissions.get("deny")
    if not isinstance(deny, list):
        raise CliContractError("agy --settings omits permissions.deny")
    deny_set = {item for item in deny if isinstance(item, str)}
    missing = [rule for rule in AGY_DENY_RULES if rule not in deny_set]
    if missing:
        raise CliContractError(
            "agy --settings does not deny tools, MCP, or web access"
        )
    allow = permissions.get("allow")
    if isinstance(allow, list) and allow:
        raise CliContractError(
            "agy --settings must not allow tools, MCP, or web access"
        )


def offline_fake_agy_path() -> Path:
    """Return the checked-in offline agy fixture path."""
    return (
        Path(__file__).resolve().parents[3]
        / "tests"
        / "fixtures"
        / "fake_agy.py"
    )


def require_offline_fake_agy(executable: str | Path) -> None:
    """Refuse an executable that is not the checked-in offline fixture.

    The candidate path is resolved, so a symlink to the fixture is
    accepted. A copy, a wrapper, or any other file is refused even
    when it contains the fixture marker string.
    """
    path = Path(executable)
    try:
        resolved = path.resolve()
        expected = offline_fake_agy_path().resolve()
    except OSError as exc:
        raise CliContractError("agy executable could not be read") from exc
    if resolved != expected:
        raise CliContractError(
            "agy adapter requires the offline fake fixture; "
            "a real provider binary or host executable is refused"
        )
    try:
        data = resolved.read_bytes()
        expected_data = expected.read_bytes()
    except OSError as exc:
        raise CliContractError("agy executable could not be read") from exc
    if data.startswith(b"\x7fELF") or data.startswith(b"MZ"):
        raise CliContractError("refusing to execute provider binary agy")
    if hashlib.sha256(data).digest() != hashlib.sha256(expected_data).digest():
        raise CliContractError(
            "agy adapter requires the offline fake fixture; "
            "a real provider binary or host executable is refused"
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CliContractError(
            "refusing to execute provider binary agy"
        ) from exc
    if OFFLINE_FAKE_AGY_MARKER not in text:
        raise CliContractError(
            "agy adapter requires the offline fake fixture; "
            "a real provider binary or host executable is refused"
        )


def materialize_verified_fake_agy(
    source: str | Path,
    *,
    pinned_bytes: bytes | None = None,
) -> tuple[Path, Path]:
    """Copy the verified agy fixture to a private path for one launch."""
    require_offline_fake_agy(source)
    expected = (
        pinned_bytes
        if pinned_bytes is not None
        else offline_fake_agy_path().read_bytes()
    )
    if Path(source).read_bytes() != expected:
        raise CliContractError(
            "agy adapter requires the offline fake fixture; "
            "a real provider binary or host executable is refused"
        )
    if offline_fake_agy_path().read_bytes() != expected:
        raise CliContractError(
            "agy adapter requires the offline fake fixture; "
            "a real provider binary or host executable is refused"
        )
    root = Path(tempfile.mkdtemp(prefix="llm-nomic-fake-agy-"))
    destination = root / "fake_agy.py"
    destination.write_bytes(expected)
    destination.chmod(0o755)
    try:
        copied = destination.read_bytes()
    except OSError as exc:
        shutil.rmtree(root, ignore_errors=True)
        raise CliContractError("agy executable could not be read") from exc
    if copied != expected:
        shutil.rmtree(root, ignore_errors=True)
        raise CliContractError(
            "agy adapter requires the offline fake fixture; "
            "a real provider binary or host executable is refused"
        )
    return root, destination


def _refuse_oversized_argv(argv: Sequence[str]) -> None:
    """Reject an argv token that Linux cannot pass to execve.

    Documented headless `agy` takes the prompt on ``-p``. Stdin
    ``stream-json`` continues a session, and a prompt file is not a
    documented flag, so an oversized prompt fails closed here.
    """
    for token in argv:
        if len(token.encode("utf-8")) > MAX_AGY_ARGV_TOKEN_BYTES:
            raise CliContractError(
                "agy invocation exceeds the Linux argv token limit"
            )


def _require_single_prompt_operand(argv: Sequence[str]) -> None:
    """Require exactly one documented prompt flag on the recorded call."""
    present = [
        flag for flag in _PROMPT_FLAGS if _flag_value(argv, flag) is not None
    ]
    if len(present) != 1:
        raise CliContractError(
            "agy invocation must pass exactly one prompt operand"
        )


def _flag_value(argv: Sequence[str], flag: str) -> str | None:
    """Return the value of a documented valued flag, if present."""
    index = 0
    found: str | None = None
    while index < len(argv):
        token = argv[index]
        name = token.split("=", 1)[0] if token.startswith("-") else token
        if name == flag:
            if "=" in token and token.startswith("--"):
                value = token.split("=", 1)[1]
                index += 1
            else:
                if index + 1 >= len(argv):
                    raise CliContractError(f"{flag} is missing its value")
                value = argv[index + 1]
                index += 2
            if found is not None:
                raise CliContractError(f"{flag} was passed more than once")
            found = value
            continue
        index += 1
    return found


def _refuse_paid_fallback_env(env: Mapping[str, str]) -> None:
    """Refuse environment keys that would bill a Gemini API or ADC route."""
    for key in env:
        if key.upper() in _PAID_FALLBACK_ENV_KEYS:
            raise CliContractError(
                "agy adapter refuses silent paid fallback via "
                f"environment key {key}"
            )
