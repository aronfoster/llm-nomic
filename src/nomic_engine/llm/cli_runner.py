"""Offline runner that launches one fresh CLI process per call.

The runner builds the shared P0b.1 invocation from the same engine
messages the API path would send, records what the child received,
and enforces the contract. Each call gets a fresh isolated cwd and
HOME (P0b.2). Tools, MCP servers, hooks, and web access are disabled
on the recorded invocation (P0b.3). Usage is reported to the existing
``UsageBudgetGuard``. Timeout, cancellation, and stdout/stderr caps
reap the child process group. The runner refuses known provider
binary names and never performs a live or paid model call.
"""

from __future__ import annotations

import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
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
    validate_invocation,
)
from .cli_isolation import (
    IsolatedInvocation,
    assert_isolated_directories_clean,
    create_isolated_invocation,
)

InvocationPlanner = Callable[
    [ApiPathInput, Sequence[str]], tuple[list[str], str]
]
IsolationEnvBuilder = Callable[[IsolatedInvocation], Mapping[str, str]]
IsolationPrepare = Callable[[list[str], IsolatedInvocation], list[str]]
RecordValidator = Callable[[CliInvocationRecord], None]

# Linux MAX_ARG_STRLEN is 32 pages (128 KiB). Keep a margin so a long
# argv token fails as a contract error instead of a raw OSError.
_MAX_ARGV_TOKEN_BYTES = 100_000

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

_DEFAULT_OUTPUT_CAP_BYTES = 1_048_576
_READ_CHUNK_BYTES = 65_536
_REAP_GRACE_SECONDS = 1.0
_POLL_SECONDS = 0.05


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
        invocation_planner: InvocationPlanner | None = None,
        documented_flags: frozenset[str] | None = None,
        valueless_flags: frozenset[str] | None = None,
        valued_flags: frozenset[str] | None = None,
        require_shared_disablement: bool = True,
        extra_validate: RecordValidator | None = None,
        isolation_env: IsolationEnvBuilder | None = None,
        isolation_prepare: IsolationPrepare | None = None,
        permit_explicit_provider_fake: bool = False,
    ) -> None:
        if not executable_argv:
            raise CliContractError("executable argv must not be empty")
        if timeout_seconds <= 0:
            raise CliContractError("timeout_seconds must be positive")
        if max_stdout_bytes < 1 or max_stderr_bytes < 1:
            raise CliContractError("output caps must be positive")
        if permit_explicit_provider_fake:
            _refuse_path_provider_lookup(executable_argv)
        else:
            _refuse_provider_argv(executable_argv)
        self._executable_argv = tuple(
            _absolute_if_exists(token) for token in executable_argv
        )
        if permit_explicit_provider_fake:
            _refuse_path_provider_lookup(self._executable_argv)
            _refuse_installed_provider_binary(self._executable_argv)
        else:
            _refuse_provider_argv(self._executable_argv)
        self._extra_env = dict(extra_env or {})
        self._timeout_seconds = timeout_seconds
        self._max_stdout_bytes = max_stdout_bytes
        self._max_stderr_bytes = max_stderr_bytes
        self._usage_guard = real_usage_guard(usage_guard)
        self._invocation_planner = invocation_planner
        self._documented_flags = documented_flags
        self._valueless_flags = valueless_flags
        self._valued_flags = valued_flags
        self._require_shared_disablement = require_shared_disablement
        self._extra_validate = extra_validate
        self._isolation_env = isolation_env
        self._isolation_prepare = isolation_prepare

    def invoke(
        self,
        messages: Sequence[ChatMessage],
        *,
        cancel_event: threading.Event | None = None,
    ) -> CliInvocationRecord:
        """Run one fresh process for these engine messages."""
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
        if self._invocation_planner is None:
            argv, stdin = plan_shared_invocation(
                api_input, executable_argv=self._executable_argv
            )
        else:
            argv, stdin = self._invocation_planner(
                api_input, self._executable_argv
            )
        isolation = create_isolated_invocation()
        record_path: Path | None = None
        process: subprocess.Popen[bytes] | None = None
        pgid: int | None = None
        try:
            if self._isolation_prepare is not None:
                argv = self._isolation_prepare(argv, isolation)
            _reject_oversized_argv(argv)
            invocation_id = uuid.uuid4().hex
            record_path = isolation.cwd / f"cli-record-{invocation_id}.json"
            extra_env = dict(self._extra_env)
            if self._isolation_env is not None:
                extra_env.update(self._isolation_env(isolation))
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
                valueless_flags=self._valueless_flags,
                valued_flags=self._valued_flags,
            )
            self._validate_record(planned, isolation)
            assert_isolated_directories_clean(isolation.cwd, isolation.home)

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
            record = attach_system_prompt_file_text(
                _load_child_record(
                    record_path,
                    fallback_pid=process.pid,
                    invocation_id=invocation_id,
                    started_at=started_at,
                ),
                valueless_flags=self._valueless_flags,
                valued_flags=self._valued_flags,
            )
            if record.pid != process.pid:
                raise CliContractError(
                    "recorded pid does not match the launched process"
                )
            if Path(record.cwd).resolve() != isolation.cwd.resolve():
                raise CliContractError(
                    "recorded cwd does not match the isolated working "
                    "directory"
                )
            recorded_home = record.env.get("HOME", "")
            if Path(recorded_home).resolve() != isolation.home.resolve():
                raise CliContractError(
                    "recorded HOME does not match the isolated HOME"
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
            self._validate_record(record, isolation)
            assert_prompt_fidelity(
                record,
                api_input,
                valueless_flags=self._valueless_flags,
                valued_flags=self._valued_flags,
            )
            record_path.unlink(missing_ok=True)
            assert_isolated_directories_clean(isolation.cwd, isolation.home)
            return record
        finally:
            if process is not None:
                _reap_process_group(process, pgid)
            if record_path is not None:
                record_path.unlink(missing_ok=True)
            isolation.cleanup()

    def _validate_record(
        self,
        record: CliInvocationRecord,
        isolation: IsolatedInvocation,
    ) -> None:
        """Apply shared contract checks and any adapter validator."""
        validate_invocation(
            record,
            documented_flags=self._documented_flags,
            valueless_flags=self._valueless_flags,
            valued_flags=self._valued_flags,
            require_shared_disablement=self._require_shared_disablement,
            canaries=isolation.canaries,
        )
        if self._extra_validate is not None:
            self._extra_validate(record)


def _reject_oversized_argv(argv: Sequence[str]) -> None:
    """Refuse an argv token that would exceed the Linux argument limit."""
    for token in argv:
        if len(token.encode("utf-8")) > _MAX_ARGV_TOKEN_BYTES:
            raise CliContractError(
                "CLI argument exceeds the platform argument-length limit"
            )


def _absolute_if_exists(token: str) -> str:
    """Return an absolute path when ``token`` names an existing file."""
    path = Path(token)
    if path.exists():
        return str(path.resolve())
    return token


def _refuse_provider_argv(executable_argv: Sequence[str]) -> None:
    """Refuse a provider CLI named by any argv token or resolved path."""
    for token in executable_argv:
        _refuse_provider_binary(token)
        path = Path(token)
        if path.exists() or path.is_symlink():
            _refuse_provider_binary(str(path.resolve()))
            if path.is_symlink():
                _refuse_provider_binary(os.readlink(path))
            continue
        if os.sep not in token and (
            os.altsep is None or os.altsep not in token
        ):
            found = shutil.which(token)
            if found is not None:
                _refuse_provider_binary(found)
                _refuse_provider_binary(str(Path(found).resolve()))


def _refuse_path_provider_lookup(executable_argv: Sequence[str]) -> None:
    """Refuse a bare provider name that would be resolved on PATH."""
    for token in executable_argv:
        path = Path(token)
        if path.exists() or path.is_symlink():
            continue
        if os.sep in token or (os.altsep is not None and os.altsep in token):
            continue
        _refuse_provider_binary(token)


def _refuse_installed_provider_binary(executable_argv: Sequence[str]) -> None:
    """Refuse an explicit path that is the installed provider binary."""
    for token in executable_argv:
        path = Path(token)
        if not path.exists() and not path.is_symlink():
            continue
        resolved = path.resolve()
        name = resolved.name.lower()
        stem = resolved.stem.lower()
        for candidate in _PROVIDER_BINARY_NAMES:
            found = shutil.which(candidate)
            if found is None:
                continue
            if Path(found).resolve() == resolved:
                raise CliContractError(
                    f"refusing to execute provider binary {candidate}"
                )
        if name in _PROVIDER_BINARY_NAMES or stem in _PROVIDER_BINARY_NAMES:
            require_offline_fake_claude(resolved)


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
    import tempfile

    require_offline_fake_claude(source)
    expected = checked_in_fake_claude_path().read_bytes()
    root = Path(tempfile.mkdtemp(prefix="llm-nomic-fake-claude-"))
    destination = root / "claude"
    destination.write_bytes(expected)
    destination.chmod(0o755)
    require_offline_fake_claude(destination)
    return root, destination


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
    env.update(extra_env)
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
