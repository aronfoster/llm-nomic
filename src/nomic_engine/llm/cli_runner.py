"""Offline runner that launches one fresh CLI process per call.

The runner builds the shared P0b.1 invocation from the same engine
messages the API path would send, records what the child received,
and enforces the contract. Each call gets a fresh isolated cwd and
HOME (P0b.2). Tools, MCP servers, hooks, and web access are disabled
on the recorded invocation (P0b.3). Usage is reported to the existing
``UsageBudgetGuard``. Timeout, cancellation, and stdout/stderr caps
reap the child process group. Launch is bound to verified offline
fixture bytes copied to a private path. Known provider binary names
are refused, including names hidden inside a shell-wrapper token.
The runner never performs a live or paid model call.
"""

from __future__ import annotations

import json
import os
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, cast

from ..data_models import ChatMessage
from ..usage_budget import UsageBudgetGuard, real_usage_guard
from .cli_contract import (
    INVOCATION_ID_ENV,
    RECORD_PATH_ENV,
    REQUIRED_DISABLE_ENV,
    ApiPathInput,
    CliContractError,
    CliInvocationRecord,
    api_path_input_from_messages,
    assert_prompt_fidelity,
    attach_system_prompt_file_text,
    parse_cli_usage,
    plan_shared_invocation,
    system_prompt_file_path,
    validate_invocation,
)
from .cli_isolation import (
    IsolatedInvocation,
    PlantedCanary,
    assert_isolated_directories_clean,
    create_isolated_invocation,
)

# Basenames that would be a real provider CLI. The P0b.1 harness
# must not execute them.
_PROVIDER_BINARY_NAMES: frozenset[str] = frozenset(
    {
        "claude",
        "claude-code",
        "agy",
        "gemini",
        "grok",
        "codex",
        "anthropic",
    }
)

_HARNESS_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TMP",
    "TEMP",
    "SYSTEMROOT",
    "WINDIR",
)

# Stub-mode keys the offline fakes read. Caller extra_env may add
# only these synthetic inputs.
_SYNTHETIC_EXTRA_ENV_PREFIX = "LLM_NOMIC_FAKE_"

# Adapter isolation keys that may be added beside the synthetic
# stub modes. They still cannot override harness-owned fields.
_ISOLATION_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_DISABLE_CLAUDE_MDS",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY",
        "CLAUDE_CODE_SKIP_PROMPT_HISTORY",
    }
)

_VERIFIED_FIXTURE_ERROR = (
    "offline CLI runner requires a verified offline fixture; "
    "a caller-selected executable is refused"
)

_DEFAULT_OUTPUT_CAP_BYTES = 1_048_576
_READ_CHUNK_BYTES = 65_536
_REAP_GRACE_SECONDS = 1.0
_POLL_SECONDS = 0.05

InvocationPlanner = Callable[
    [ApiPathInput, Sequence[str]], tuple[list[str], str]
]
InvocationValidator = Callable[
    [CliInvocationRecord, Sequence[PlantedCanary]], None
]
PromptFidelityCheck = Callable[[CliInvocationRecord, ApiPathInput], None]
IsolationEnvBuilder = Callable[[IsolatedInvocation], Mapping[str, str]]
IsolationPrepare = Callable[[list[str], IsolatedInvocation], list[str]]


class OfflineCliRunner:
    """Launch a stub executable once per call and record the invocation."""

    def __init__(
        self,
        executable_argv: Sequence[str],
        *,
        extra_env: Mapping[str, str] | None = None,
        timeout_seconds: float = 10.0,
        max_stdout_bytes: int = _DEFAULT_OUTPUT_CAP_BYTES,
        max_stderr_bytes: int = _DEFAULT_OUTPUT_CAP_BYTES,
        usage_guard: UsageBudgetGuard | None = None,
        refuse_provider_binaries: bool = True,
        plan_invocation: InvocationPlanner | None = None,
        validate_record: InvocationValidator | None = None,
        check_prompt_fidelity: PromptFidelityCheck | None = None,
        isolation_env: IsolationEnvBuilder | None = None,
        isolation_prepare: IsolationPrepare | None = None,
        system_prompt_valueless_flags: frozenset[str] | None = None,
    ) -> None:
        if not executable_argv:
            raise CliContractError("executable argv must not be empty")
        if timeout_seconds <= 0:
            raise CliContractError("timeout_seconds must be positive")
        if max_stdout_bytes < 1 or max_stderr_bytes < 1:
            raise CliContractError("output caps must be positive")
        if refuse_provider_binaries:
            _refuse_provider_argv(executable_argv)
        self._source_argv = tuple(
            _absolute_if_exists(token) for token in executable_argv
        )
        if refuse_provider_binaries:
            _refuse_provider_argv(self._source_argv)
        kind, source, _index = _identify_verified_fixture(self._source_argv)
        self._pinned_fixture_kind = kind
        self._pinned_fixture_bytes = _checked_in_fixture_bytes(kind)
        if _read_fixture_bytes(source) != self._pinned_fixture_bytes:
            raise CliContractError(_VERIFIED_FIXTURE_ERROR)
        self._executable_argv = self._source_argv
        self._extra_env = dict(extra_env or {})
        self._timeout_seconds = timeout_seconds
        self._max_stdout_bytes = max_stdout_bytes
        self._max_stderr_bytes = max_stderr_bytes
        self._usage_guard = real_usage_guard(usage_guard)
        self._plan_invocation = plan_invocation or _plan_shared
        self._validate_record = validate_record or _validate_shared_record
        self._check_prompt_fidelity = (
            check_prompt_fidelity or assert_prompt_fidelity
        )
        self._isolation_env = isolation_env
        self._isolation_prepare = isolation_prepare
        self._system_prompt_valueless_flags = system_prompt_valueless_flags

    def invoke(
        self,
        messages: Sequence[ChatMessage],
        *,
        cancel_event: threading.Event | None = None,
    ) -> CliInvocationRecord:
        """Run one fresh process for these engine messages."""
        if cancel_event is not None and cancel_event.is_set():
            raise CliContractError("offline CLI stub was cancelled")
        guard = self._usage_guard
        if guard is not None:
            guard.before_call()
        launched = _LaunchFlag()
        try:
            record = self._invoke_once(
                messages,
                cancel_event=cancel_event,
                launched=launched,
            )
        except Exception:
            if guard is not None and launched.value:
                guard.after_call(
                    usage_available=False,
                    input_tokens=None,
                    output_tokens=None,
                )
            raise
        if guard is not None:
            guard.after_call(
                usage_available=record.usage_available,
                input_tokens=record.input_tokens,
                output_tokens=record.output_tokens,
            )
        return record

    def _invoke_once(
        self,
        messages: Sequence[ChatMessage],
        *,
        cancel_event: threading.Event | None,
        launched: _LaunchFlag,
    ) -> CliInvocationRecord:
        """Launch, record, and validate one isolated stub process."""
        api_input = api_path_input_from_messages(messages)
        isolation: IsolatedInvocation | None = None
        record_path: Path | None = None
        process: subprocess.Popen[bytes] | None = None
        pgid: int | None = None
        fixture_root: Path | None = None
        try:
            isolation = create_isolated_invocation()
            launch_argv, fixture_root = self._materialize_launch_argv()
            argv, stdin = self._plan_invocation(api_input, launch_argv)
            if self._isolation_prepare is not None:
                argv = self._isolation_prepare(argv, isolation)
            invocation_id = uuid.uuid4().hex
            record_path = isolation.cwd / f"cli-record-{invocation_id}.json"
            extra_env = _approved_synthetic_env(self._extra_env)
            if self._isolation_env is not None:
                extra_env.update(
                    _approved_isolation_env(self._isolation_env(isolation))
                )
            env = _harness_env(
                record_path=record_path,
                invocation_id=invocation_id,
                isolated_home=isolation.home,
                extra_env=extra_env,
            )
            started_at = _utc_timestamp()
            planned = attach_system_prompt_file_text(
                CliInvocationRecord(
                    argv=argv,
                    cwd=str(isolation.cwd),
                    env=env,
                    stdin=stdin,
                    pid=1,
                    invocation_id=invocation_id,
                    started_at=started_at,
                ),
                valueless_flags=self._system_prompt_valueless_flags,
                trusted_cwd=str(isolation.cwd),
            )
            self._validate_record(planned, isolation.canaries)
            assert_isolated_directories_clean(isolation.cwd, isolation.home)
            expected_prompt_path = _planned_system_prompt_path(
                planned, self._system_prompt_valueless_flags
            )

            if cancel_event is not None and cancel_event.is_set():
                raise CliContractError("offline CLI stub was cancelled")
            try:
                process = subprocess.Popen(
                    argv,
                    cwd=str(isolation.cwd),
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
            except OSError as exc:
                raise CliContractError("offline CLI launch failed") from exc
            launched.value = True
            pgid = process.pid
            try:
                stdout_bytes, stderr_bytes = _communicate_limited(
                    process,
                    stdin.encode("utf-8"),
                    timeout_seconds=self._timeout_seconds,
                    cancel_event=cancel_event,
                    max_stdout_bytes=self._max_stdout_bytes,
                    max_stderr_bytes=self._max_stderr_bytes,
                )
            except CliContractError:
                _reap_process_group(process, pgid)
                raise
            stdout = stdout_bytes.decode("utf-8", errors="replace")
            stderr = stderr_bytes.decode("utf-8", errors="replace")
            if process.returncode != 0:
                raise CliContractError(
                    "offline CLI stub exited "
                    f"{process.returncode}: {stderr.strip()}"
                )
            record = _load_child_record(
                record_path,
                fallback_pid=process.pid,
                invocation_id=invocation_id,
                started_at=started_at,
            )
            _assert_recorded_isolation(
                record,
                launched_pid=process.pid,
                isolation_cwd=isolation.cwd,
                isolation_home=isolation.home,
            )
            record = attach_system_prompt_file_text(
                record,
                valueless_flags=self._system_prompt_valueless_flags,
                trusted_cwd=str(isolation.cwd),
                expected_prompt_path=expected_prompt_path,
            )
            usage_available, input_tokens, output_tokens = parse_cli_usage(
                stdout
            )
            record = record.model_copy(
                update={
                    "usage_available": usage_available,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                }
            )
            self._validate_record(record, isolation.canaries)
            self._check_prompt_fidelity(record, api_input)
            record_path.unlink(missing_ok=True)
            assert_isolated_directories_clean(isolation.cwd, isolation.home)
            return record
        finally:
            if process is not None:
                _reap_process_group(process, pgid)
            if record_path is not None:
                record_path.unlink(missing_ok=True)
            if isolation is not None:
                isolation.cleanup()
            if fixture_root is not None:
                shutil.rmtree(fixture_root, ignore_errors=True)

    def _materialize_launch_argv(self) -> tuple[tuple[str, ...], Path]:
        """Re-check pinned fixture bytes and copy a private launch path."""
        return _materialize_launch_argv(
            self._source_argv,
            pinned_kind=self._pinned_fixture_kind,
            pinned_bytes=self._pinned_fixture_bytes,
        )


def _plan_shared(
    api_input: ApiPathInput, executable_argv: Sequence[str]
) -> tuple[list[str], str]:
    """Plan the shared-harness argv and stdin for one call."""
    return plan_shared_invocation(api_input, executable_argv=executable_argv)


def _validate_shared_record(
    record: CliInvocationRecord, canaries: Sequence[PlantedCanary]
) -> None:
    """Validate a shared-harness invocation record."""
    validate_invocation(record, canaries=canaries)


def _absolute_if_exists(token: str) -> str:
    """Return an absolute path when ``token`` names an existing file."""
    path = Path(token)
    if path.exists():
        return str(path.resolve())
    return token


def _refuse_provider_argv(executable_argv: Sequence[str]) -> None:
    """Refuse a provider CLI named by any argv token or resolved path."""
    for token in executable_argv:
        for piece in _provider_match_tokens(token):
            _refuse_provider_binary(piece)
            path = Path(piece)
            if path.exists() or path.is_symlink():
                _refuse_provider_binary(str(path.resolve()))
                if path.is_symlink():
                    _refuse_provider_binary(os.readlink(path))
                continue
            if os.sep not in piece and (
                os.altsep is None or os.altsep not in piece
            ):
                found = shutil.which(piece)
                if found is not None:
                    _refuse_provider_binary(found)
                    _refuse_provider_binary(str(Path(found).resolve()))


def _provider_match_tokens(token: str) -> tuple[str, ...]:
    """Return the raw token plus whitespace and shell-style splits."""
    pieces: list[str] = [token]
    pieces.extend(part for part in token.split() if part)
    try:
        pieces.extend(part for part in shlex.split(token) if part)
    except ValueError:
        pass
    seen: set[str] = set()
    unique: list[str] = []
    for piece in pieces:
        if piece not in seen:
            seen.add(piece)
            unique.append(piece)
    return tuple(unique)


def checked_in_fake_claude_path() -> Path:
    """Return the checked-in offline Claude fixture path."""
    from .cli_isolation import repository_root

    return repository_root() / "tests" / "fixtures" / "fake_claude.py"


def require_offline_fake_claude(executable: str | Path) -> None:
    """Refuse a Claude executable whose bytes are not the checked-in fixture.

    A self-declared marker is not enough. The file must match
    ``tests/fixtures/fake_claude.py`` exactly. ELF or other binaries
    are refused even when they sit outside PATH.
    """
    path = Path(executable)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CliContractError(
            "claude_cli executable could not be read"
        ) from exc
    if data.startswith(b"\x7fELF") or data.startswith(b"MZ"):
        raise CliContractError("refusing to execute provider binary claude")
    try:
        expected = checked_in_fake_claude_path().read_bytes()
    except OSError as exc:
        raise CliContractError(
            "checked-in offline Claude fixture could not be read"
        ) from exc
    if data != expected:
        raise CliContractError(
            "claude_cli requires the checked-in offline fake fixture; "
            "a real or altered provider binary is refused"
        )


def materialize_verified_fake_claude(
    source: str | Path,
) -> tuple[Path, Path]:
    """Copy the verified fixture to a private executable for one launch."""
    require_offline_fake_claude(source)
    expected = checked_in_fake_claude_path().read_bytes()
    root = Path(tempfile.mkdtemp(prefix="llm-nomic-fake-claude-"))
    destination = root / "claude"
    destination.write_bytes(expected)
    destination.chmod(0o755)
    require_offline_fake_claude(destination)
    return root, destination


def checked_in_fake_cli_contract_path() -> Path:
    """Return the checked-in shared-harness fixture path."""
    from .cli_isolation import repository_root

    return repository_root() / "tests" / "fixtures" / "fake_cli_contract.py"


def checked_in_fake_agy_path() -> Path:
    """Return the checked-in offline agy fixture path."""
    from .cli_isolation import repository_root

    return repository_root() / "tests" / "fixtures" / "fake_agy.py"


def _offline_fixture_catalog() -> tuple[tuple[str, Path], ...]:
    """Return the verified offline fixtures the runner may launch."""
    return (
        ("cli_contract", checked_in_fake_cli_contract_path()),
        ("claude", checked_in_fake_claude_path()),
        ("agy", checked_in_fake_agy_path()),
    )


def _read_fixture_bytes(path: Path) -> bytes:
    """Read candidate fixture bytes, refusing unreadable files."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CliContractError(_VERIFIED_FIXTURE_ERROR) from exc
    if data.startswith(b"\x7fELF") or data.startswith(b"MZ"):
        raise CliContractError(_VERIFIED_FIXTURE_ERROR)
    return data


def _checked_in_fixture_bytes(kind: str) -> bytes:
    """Return the current checked-in bytes for one offline fixture kind."""
    for catalog_kind, expected_path in _offline_fixture_catalog():
        if catalog_kind != kind:
            continue
        try:
            return expected_path.read_bytes()
        except OSError as exc:
            raise CliContractError(
                "checked-in offline fixture could not be read"
            ) from exc
    raise CliContractError(_VERIFIED_FIXTURE_ERROR)


def _match_verified_fixture(path: Path) -> tuple[str, bytes]:
    """Return the fixture kind whose checked-in bytes match ``path``."""
    data = _read_fixture_bytes(path)
    for kind, _expected_path in _offline_fixture_catalog():
        expected = _checked_in_fixture_bytes(kind)
        if data == expected:
            return kind, expected
    raise CliContractError(_VERIFIED_FIXTURE_ERROR)


def _is_current_interpreter(token: str) -> bool:
    """True when ``token`` is this process's Python interpreter."""
    path = Path(token)
    try:
        if path.exists():
            return path.resolve() == Path(sys.executable).resolve()
    except OSError:
        return False
    return False


def _identify_fixture_source(
    executable_argv: Sequence[str],
) -> tuple[str, Path, int]:
    """Return fixture kind, source path, and argv index without pinning."""
    if not executable_argv:
        raise CliContractError("executable argv must not be empty")
    if _is_current_interpreter(executable_argv[0]):
        if len(executable_argv) < 2:
            raise CliContractError(_VERIFIED_FIXTURE_ERROR)
        source = Path(executable_argv[1])
        kind, _expected = _match_verified_fixture(source)
        return kind, source, 1
    source = Path(executable_argv[0])
    kind, _expected = _match_verified_fixture(source)
    if len(executable_argv) != 1:
        raise CliContractError(_VERIFIED_FIXTURE_ERROR)
    return kind, source, 0


def _identify_verified_fixture(
    executable_argv: Sequence[str],
) -> tuple[str, Path, int]:
    """Return fixture kind, source path, and argv index of that source."""
    return _identify_fixture_source(executable_argv)


def _materialize_launch_argv(
    source_argv: Sequence[str],
    *,
    pinned_kind: str,
    pinned_bytes: bytes,
) -> tuple[tuple[str, ...], Path]:
    """Re-check the source against pinned bytes and copy a private path."""
    kind, source, index = _identify_fixture_source(source_argv)
    if kind != pinned_kind:
        raise CliContractError(_VERIFIED_FIXTURE_ERROR)
    if _read_fixture_bytes(source) != pinned_bytes:
        raise CliContractError(_VERIFIED_FIXTURE_ERROR)
    if _checked_in_fixture_bytes(pinned_kind) != pinned_bytes:
        raise CliContractError(_VERIFIED_FIXTURE_ERROR)
    root = Path(tempfile.mkdtemp(prefix="llm-nomic-offline-fixture-"))
    destination = root / source.name
    destination.write_bytes(pinned_bytes)
    destination.chmod(0o755)
    copied = destination.read_bytes()
    if copied != pinned_bytes:
        shutil.rmtree(root, ignore_errors=True)
        raise CliContractError(_VERIFIED_FIXTURE_ERROR)
    rewritten = list(source_argv)
    rewritten[index] = str(destination)
    if index == 1:
        rewritten[0] = sys.executable
    return tuple(rewritten), root


def _assert_recorded_isolation(
    record: CliInvocationRecord,
    *,
    launched_pid: int,
    isolation_cwd: Path,
    isolation_home: Path,
) -> None:
    """Reject a child record that does not match the trusted launch."""
    if record.pid != launched_pid:
        raise CliContractError(
            "recorded pid does not match the launched process"
        )
    try:
        recorded_cwd = Path(record.cwd).resolve()
        recorded_home = Path(record.env.get("HOME", "")).resolve()
    except OSError as exc:
        raise CliContractError(
            "recorded cwd or HOME could not be resolved"
        ) from exc
    if recorded_cwd != isolation_cwd.resolve():
        raise CliContractError(
            "recorded cwd does not match the isolated working directory"
        )
    if recorded_home != isolation_home.resolve():
        raise CliContractError(
            "recorded HOME does not match the isolated HOME"
        )


def _planned_system_prompt_path(
    record: CliInvocationRecord,
    valueless_flags: frozenset[str] | None,
) -> str | None:
    """Return the planned ``--system-prompt-file`` path, if any."""
    return system_prompt_file_path(record, valueless_flags=valueless_flags)


def _refuse_provider_binary(executable: str) -> None:
    """Refuse to spawn a known provider CLI name."""
    path = Path(executable)
    candidates = {
        executable.lower(),
        path.name.lower(),
        path.stem.lower(),
    }
    for part in path.parts:
        candidates.add(part.lower())
        candidates.add(Path(part).stem.lower())
    matched = candidates & _PROVIDER_BINARY_NAMES
    if matched:
        name = sorted(matched)[0]
        raise CliContractError(f"refusing to execute provider binary {name}")


def _approved_synthetic_env(extra_env: Mapping[str, str]) -> dict[str, str]:
    """Keep only approved synthetic stub-mode inputs from ``extra_env``."""
    approved: dict[str, str] = {}
    for key, value in extra_env.items():
        if key.startswith(_SYNTHETIC_EXTRA_ENV_PREFIX):
            approved[key] = value
    return approved


def _approved_isolation_env(
    isolation_env: Mapping[str, str],
) -> dict[str, str]:
    """Keep only adapter isolation keys that the harness owns."""
    approved: dict[str, str] = {}
    for key, value in isolation_env.items():
        if key in _ISOLATION_ENV_ALLOWLIST:
            approved[key] = value
    return approved


def _harness_owned_env_keys() -> frozenset[str]:
    """Return environment keys the harness sets and callers cannot override."""
    return frozenset(
        {
            *_HARNESS_ENV_ALLOWLIST,
            "HOME",
            "XDG_CONFIG_HOME",
            "XDG_CACHE_HOME",
            "XDG_DATA_HOME",
            RECORD_PATH_ENV,
            INVOCATION_ID_ENV,
            *REQUIRED_DISABLE_ENV,
        }
    )


def _harness_env(
    *,
    record_path: Path,
    invocation_id: str,
    isolated_home: Path,
    extra_env: Mapping[str, str],
) -> dict[str, str]:
    """Build a small child environment without provider credentials."""
    env: dict[str, str] = {}
    for key in _HARNESS_ENV_ALLOWLIST:
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    owned = _harness_owned_env_keys()
    for key, value in extra_env.items():
        if key in owned:
            continue
        env[key] = value
    home = str(isolated_home)
    env["HOME"] = home
    env["XDG_CONFIG_HOME"] = str(isolated_home / ".config")
    env["XDG_CACHE_HOME"] = str(isolated_home / ".cache")
    env["XDG_DATA_HOME"] = str(isolated_home / ".local" / "share")
    env[RECORD_PATH_ENV] = str(record_path)
    env[INVOCATION_ID_ENV] = invocation_id
    env.update(REQUIRED_DISABLE_ENV)
    return env


def _load_child_record(
    record_path: Path,
    *,
    fallback_pid: int,
    invocation_id: str,
    started_at: str,
) -> CliInvocationRecord:
    """Load the record the stub wrote for what it actually received."""
    if not record_path.is_file():
        raise CliContractError(
            "offline CLI stub did not write an invocation record"
        )
    try:
        payload = json.loads(record_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CliContractError(
            "offline CLI stub wrote a malformed invocation record"
        ) from exc
    if not isinstance(payload, dict):
        raise CliContractError("offline CLI stub record must be a JSON object")
    payload.setdefault("pid", fallback_pid)
    if not payload.get("invocation_id"):
        payload["invocation_id"] = invocation_id
    if not payload.get("started_at"):
        payload["started_at"] = started_at
    return CliInvocationRecord.model_validate(payload)


def _utc_timestamp() -> str:
    """Return the current UTC time as an ISO 8601 string ending with Z."""
    now = datetime.now(timezone.utc)
    ms = f"{now.microsecond // 1000:03d}"
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + ms + "Z"


def fake_cli_argv(fake_script: str | Path) -> tuple[str, ...]:
    """Return argv that runs the offline stub with this interpreter."""
    return (sys.executable, str(fake_script))


class _LaunchFlag:
    """Mutable flag set once ``Popen`` has started a child."""

    def __init__(self) -> None:
        self.value = False


def _communicate_limited(
    process: subprocess.Popen[bytes],
    stdin: bytes,
    *,
    timeout_seconds: float,
    cancel_event: threading.Event | None,
    max_stdout_bytes: int,
    max_stderr_bytes: int,
) -> tuple[bytes, bytes]:
    """Write stdin and read stdout/stderr under timeout, cancel, and caps."""
    if (
        process.stdin is None
        or process.stdout is None
        or process.stderr is None
    ):
        raise CliContractError("offline CLI stub pipes were not created")
    stdin_fd = process.stdin.fileno()
    stdout_fd = process.stdout.fileno()
    stderr_fd = process.stderr.fileno()
    os.set_blocking(stdin_fd, False)
    os.set_blocking(stdout_fd, False)
    os.set_blocking(stderr_fd, False)

    selector = selectors.DefaultSelector()
    selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
    selector.register(process.stderr, selectors.EVENT_READ, "stderr")
    stdout = bytearray()
    stderr = bytearray()
    stdin_view = memoryview(stdin)
    stdin_offset = 0
    deadline = time.monotonic() + timeout_seconds
    try:
        while selector.get_map():
            if cancel_event is not None and cancel_event.is_set():
                raise CliContractError("offline CLI stub was cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CliContractError("offline CLI stub timed out")
            events = selector.select(timeout=min(_POLL_SECONDS, remaining))
            if not events:
                if process.poll() is not None:
                    _drain_ready_pipes(
                        process,
                        selector,
                        stdout,
                        stderr,
                        max_stdout_bytes,
                        max_stderr_bytes,
                    )
                    if process.stdin and not process.stdin.closed:
                        _close_pipe(selector, process.stdin)
                continue
            for key, _mask in events:
                label = key.data
                if label == "stdin":
                    stdin_offset = _write_stdin(
                        process, selector, stdin_view, stdin_offset
                    )
                    continue
                pipe = _as_byte_pipe(key.fileobj)
                chunk = _read_pipe(pipe)
                if chunk is None:
                    continue
                if chunk == b"":
                    _close_pipe(selector, pipe)
                    continue
                if label == "stdout":
                    stdout.extend(chunk)
                    if len(stdout) > max_stdout_bytes:
                        raise CliContractError(
                            "offline CLI stdout exceeded output cap"
                        )
                else:
                    stderr.extend(chunk)
                    if len(stderr) > max_stderr_bytes:
                        raise CliContractError(
                            "offline CLI stderr exceeded output cap"
                        )
        _wait_for_exit(
            process,
            deadline=deadline,
            cancel_event=cancel_event,
        )
    except subprocess.TimeoutExpired as exc:
        raise CliContractError("offline CLI stub timed out") from exc
    finally:
        selector.close()
        _close_quietly(process.stdin)
        _close_quietly(process.stdout)
        _close_quietly(process.stderr)
    return bytes(stdout), bytes(stderr)


def _wait_for_exit(
    process: subprocess.Popen[bytes],
    *,
    deadline: float,
    cancel_event: threading.Event | None,
) -> None:
    """Wait for process exit while still honoring cancel and timeout."""
    while process.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            raise CliContractError("offline CLI stub was cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CliContractError("offline CLI stub timed out")
        try:
            process.wait(timeout=min(_POLL_SECONDS, remaining))
        except subprocess.TimeoutExpired:
            continue


def _write_stdin(
    process: subprocess.Popen[bytes],
    selector: selectors.DefaultSelector,
    stdin_view: memoryview,
    offset: int,
) -> int:
    """Write as much pending stdin as the pipe will take."""
    if process.stdin is None:
        return offset
    if offset >= len(stdin_view):
        _close_pipe(selector, process.stdin)
        return offset
    try:
        written = os.write(process.stdin.fileno(), stdin_view[offset:])
    except BrokenPipeError:
        _close_pipe(selector, process.stdin)
        return offset
    except BlockingIOError:
        return offset
    offset += written
    if offset >= len(stdin_view):
        _close_pipe(selector, process.stdin)
    return offset


def _as_byte_pipe(fileobj: object) -> IO[bytes]:
    """Return a registered stdout/stderr pipe."""
    if isinstance(fileobj, int) or not hasattr(fileobj, "fileno"):
        raise CliContractError("offline CLI stub pipe is not a file object")
    return cast(IO[bytes], fileobj)


def _read_pipe(fileobj: IO[bytes]) -> bytes | None:
    """Read one chunk from a non-blocking pipe, or None if it would block."""
    try:
        return os.read(fileobj.fileno(), _READ_CHUNK_BYTES)
    except BlockingIOError:
        return None


def _drain_ready_pipes(
    process: subprocess.Popen[bytes],
    selector: selectors.DefaultSelector,
    stdout: bytearray,
    stderr: bytearray,
    max_stdout_bytes: int,
    max_stderr_bytes: int,
) -> None:
    """Read remaining stdout/stderr after the child has exited."""
    for pipe, bucket, cap, label in (
        (process.stdout, stdout, max_stdout_bytes, "stdout"),
        (process.stderr, stderr, max_stderr_bytes, "stderr"),
    ):
        if pipe is None or pipe.closed:
            continue
        while True:
            chunk = _read_pipe(pipe)
            if chunk is None:
                break
            if chunk == b"":
                _close_pipe(selector, pipe)
                break
            bucket.extend(chunk)
            if len(bucket) > cap:
                raise CliContractError(
                    f"offline CLI {label} exceeded output cap"
                )


def _close_pipe(
    selector: selectors.DefaultSelector, fileobj: IO[bytes]
) -> None:
    """Unregister and close a pipe if it is still open."""
    try:
        selector.unregister(fileobj)
    except (KeyError, ValueError):
        pass
    _close_quietly(fileobj)


def _close_quietly(fileobj: IO[bytes] | None) -> None:
    """Close a pipe, ignoring errors from an already-closed handle."""
    if fileobj is None:
        return
    try:
        fileobj.close()
    except OSError:
        return


def _reap_process_group(
    process: subprocess.Popen[bytes], pgid: int | None
) -> None:
    """Terminate and wait for the child process group."""
    group = pgid
    if group is None:
        try:
            group = os.getpgid(process.pid)
        except ProcessLookupError:
            group = None
    if process.poll() is None:
        if group is not None:
            _kill_process_group(group, signal.SIGTERM)
        try:
            process.wait(timeout=_REAP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            if group is not None:
                _kill_process_group(group, signal.SIGKILL)
            else:
                process.kill()
            process.wait()
    elif group is not None:
        # Direct child already exited; still kill leftover group members
        # such as a grandchild the stub spawned.
        _kill_process_group(group, signal.SIGTERM)
        _kill_process_group(group, signal.SIGKILL)
    if process.poll() is None:
        process.wait()


def _kill_process_group(pgid: int, sig: signal.Signals) -> None:
    """Send ``sig`` to ``pgid``, ignoring a group that is already gone."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return
    except PermissionError:
        return
