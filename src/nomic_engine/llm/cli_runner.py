"""Offline runner that launches one fresh CLI process per call.

The runner builds the shared P0b.1 invocation from the same engine
messages the API path would send, records what the child received,
and enforces the contract. Each call gets a fresh isolated cwd and
HOME (P0b.2). It refuses known provider binary names and never
performs a live or paid model call.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from ..data_models import ChatMessage
from .cli_contract import (
    INVOCATION_ID_ENV,
    RECORD_PATH_ENV,
    CliContractError,
    CliInvocationRecord,
    api_path_input_from_messages,
    assert_prompt_fidelity,
    plan_shared_invocation,
    validate_invocation,
)
from .cli_isolation import (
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


class OfflineCliRunner:
    """Launch a stub executable once per call and record the invocation."""

    def __init__(
        self,
        executable_argv: Sequence[str],
        *,
        extra_env: Mapping[str, str] | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        if not executable_argv:
            raise CliContractError("executable argv must not be empty")
        _refuse_provider_argv(executable_argv)
        self._executable_argv = tuple(
            _absolute_if_exists(token) for token in executable_argv
        )
        _refuse_provider_argv(self._executable_argv)
        self._extra_env = dict(extra_env or {})
        self._timeout_seconds = timeout_seconds

    def invoke(self, messages: Sequence[ChatMessage]) -> CliInvocationRecord:
        """Run one fresh process for these engine messages."""
        api_input = api_path_input_from_messages(messages)
        argv, stdin = plan_shared_invocation(
            api_input, executable_argv=self._executable_argv
        )
        isolation = create_isolated_invocation()
        record_path: Path | None = None
        try:
            invocation_id = uuid.uuid4().hex
            record_path = isolation.cwd / f"cli-record-{invocation_id}.json"
            env = _harness_env(
                record_path=record_path,
                invocation_id=invocation_id,
                isolated_home=isolation.home,
                extra_env=self._extra_env,
            )
            started_at = _utc_timestamp()
            planned = CliInvocationRecord(
                argv=argv,
                cwd=str(isolation.cwd),
                env=env,
                stdin=stdin,
                pid=1,
                invocation_id=invocation_id,
                started_at=started_at,
            )
            validate_invocation(planned, canaries=isolation.canaries)
            assert_isolated_directories_clean(isolation.cwd, isolation.home)

            process = subprocess.Popen(
                argv,
                cwd=str(isolation.cwd),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                _stdout, stderr = process.communicate(
                    input=stdin, timeout=self._timeout_seconds
                )
            except subprocess.TimeoutExpired as exc:
                process.kill()
                process.wait()
                raise CliContractError("offline CLI stub timed out") from exc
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
            validate_invocation(record, canaries=isolation.canaries)
            assert_prompt_fidelity(record, api_input)
            record_path.unlink(missing_ok=True)
            assert_isolated_directories_clean(isolation.cwd, isolation.home)
            return record
        finally:
            if record_path is not None:
                record_path.unlink(missing_ok=True)
            isolation.cleanup()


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
