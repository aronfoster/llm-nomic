"""Offline P0b.3 tests: budget, timeout, cancel, caps, and cleanup."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

from src.nomic_engine.data_models import ChatMessage, UsageBudget
from src.nomic_engine.llm.cli_contract import CliContractError
from src.nomic_engine.llm.cli_runner import OfflineCliRunner, fake_cli_argv
from src.nomic_engine.usage_budget import (
    UsageBudgetExceeded,
    UsageBudgetGuard,
)

_FAKE_CLI = (
    Path(__file__).resolve().parents[3] / "fixtures" / "fake_cli_contract.py"
)


def _messages() -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="Hello!"),
    ]


def _runner(
    *,
    extra_env: dict[str, str] | None = None,
    timeout_seconds: float = 10.0,
    max_stdout_bytes: int = 1_048_576,
    max_stderr_bytes: int = 1_048_576,
    usage_guard: UsageBudgetGuard | None = None,
) -> OfflineCliRunner:
    return OfflineCliRunner(
        fake_cli_argv(_FAKE_CLI),
        extra_env=extra_env,
        timeout_seconds=timeout_seconds,
        max_stdout_bytes=max_stdout_bytes,
        max_stderr_bytes=max_stderr_bytes,
        usage_guard=usage_guard,
    )


def _pid_is_gone(pid: int) -> bool:
    """True when ``pid`` is neither running nor a leftover zombie."""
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


def test_reported_usage_is_counted_and_exhaustion_stops_next_call() -> None:
    guard = UsageBudgetGuard(UsageBudget(max_total_tokens_per_game=20))
    runner = _runner(usage_guard=guard)
    first = runner.invoke(_messages())
    assert first.usage_available is True
    assert first.input_tokens == 11
    assert first.output_tokens == 7
    assert guard.known_total_tokens == 18
    runner.invoke(_messages())
    assert guard.known_total_tokens == 36
    with pytest.raises(UsageBudgetExceeded, match="max_total_tokens_per_game"):
        runner.invoke(_messages())
    assert guard.calls == 2


def test_missing_usage_is_unavailable_not_zero_and_stops_next_call() -> None:
    guard = UsageBudgetGuard(UsageBudget(max_total_tokens_per_game=1000))
    runner = _runner(
        extra_env={"LLM_NOMIC_FAKE_OMIT_USAGE": "1"},
        usage_guard=guard,
    )
    record = runner.invoke(_messages())
    assert record.usage_available is False
    assert record.input_tokens is None
    assert record.output_tokens is None
    assert guard.unavailable_calls == 1
    assert guard.known_total_tokens == 0
    assert guard.zero_token_calls == 0
    with pytest.raises(UsageBudgetExceeded, match="unavailable"):
        runner.invoke(_messages())
    assert guard.calls == 1


def test_explicit_zero_usage_does_not_stop_token_capped_cli_calls() -> None:
    guard = UsageBudgetGuard(UsageBudget(max_total_tokens_per_game=10))
    runner = _runner(
        extra_env={"LLM_NOMIC_FAKE_ZERO_USAGE": "1"},
        usage_guard=guard,
    )
    runner.invoke(_messages())
    runner.invoke(_messages())
    assert guard.zero_token_calls == 2
    assert guard.unavailable_calls == 0
    assert guard.calls == 2


def test_call_budget_exhaustion_stops_subsequent_cli_calls() -> None:
    guard = UsageBudgetGuard(UsageBudget(max_calls_per_game=1))
    runner = _runner(usage_guard=guard)
    runner.invoke(_messages())
    with pytest.raises(UsageBudgetExceeded, match="max_calls_per_game"):
        runner.invoke(_messages())
    assert guard.calls == 1


def test_timeout_reaps_child_and_grandchild(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    runner = _runner(
        extra_env={
            "LLM_NOMIC_FAKE_HANG": "1",
            "LLM_NOMIC_FAKE_GRANDCHILD_PID_FILE": str(pid_file),
        },
        timeout_seconds=1.5,
    )
    started = time.monotonic()
    with pytest.raises(CliContractError, match="timed out"):
        runner.invoke(_messages())
    elapsed = time.monotonic() - started
    assert elapsed < 8
    grandchild = _wait_for_pid_file(pid_file)
    _wait_until_gone(grandchild)


def test_cancel_reaps_child_and_grandchild(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    runner = _runner(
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
            runner.invoke(_messages(), cancel_event=cancel_event)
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
    assert "cancelled" in str(error[0])
    _wait_until_gone(grandchild)


def test_stdout_and_stderr_caps_are_enforced() -> None:
    stdout_runner = _runner(
        extra_env={"LLM_NOMIC_FAKE_STDOUT_BYTES": "4096"},
        max_stdout_bytes=1024,
        timeout_seconds=5.0,
    )
    with pytest.raises(CliContractError, match="stdout exceeded output cap"):
        stdout_runner.invoke(_messages())

    stderr_runner = _runner(
        extra_env={"LLM_NOMIC_FAKE_STDERR_BYTES": "4096"},
        max_stderr_bytes=1024,
        timeout_seconds=5.0,
    )
    with pytest.raises(CliContractError, match="stderr exceeded output cap"):
        stderr_runner.invoke(_messages())


def test_timeout_counts_as_unavailable_usage_for_the_budget() -> None:
    guard = UsageBudgetGuard(UsageBudget(max_total_tokens_per_game=1000))
    runner = _runner(
        extra_env={"LLM_NOMIC_FAKE_HANG": "1"},
        timeout_seconds=0.4,
        usage_guard=guard,
    )
    with pytest.raises(CliContractError, match="timed out"):
        runner.invoke(_messages())
    assert guard.calls == 1
    assert guard.unavailable_calls == 1
    with pytest.raises(UsageBudgetExceeded, match="unavailable"):
        runner.invoke(_messages())


def test_cancel_after_child_closes_pipes(tmp_path: Path) -> None:
    ready = tmp_path / "ready.txt"
    runner = _runner(
        extra_env={
            "LLM_NOMIC_FAKE_CLOSE_PIPES_THEN_HANG": "1",
            "LLM_NOMIC_FAKE_READY_FILE": str(ready),
        },
        timeout_seconds=15.0,
    )
    cancel_event = threading.Event()
    error: list[BaseException] = []

    def _run() -> None:
        try:
            runner.invoke(_messages(), cancel_event=cancel_event)
        except Exception as exc:
            error.append(exc)

    thread = threading.Thread(target=_run)
    thread.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not ready.is_file():
        time.sleep(0.05)
    assert ready.is_file()
    started = time.monotonic()
    cancel_event.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert time.monotonic() - started < 3
    assert error
    assert isinstance(error[0], CliContractError)
    assert "cancelled" in str(error[0])


def test_prelaunch_failure_does_not_charge_the_budget(tmp_path: Path) -> None:
    guard = UsageBudgetGuard(
        UsageBudget(max_calls_per_game=1, max_total_tokens_per_game=1000)
    )
    copied = tmp_path / "fake_cli_contract.py"
    shutil.copy(_FAKE_CLI, copied)
    runner = OfflineCliRunner(
        fake_cli_argv(copied),
        usage_guard=guard,
    )
    copied.write_text(
        copied.read_text(encoding="utf-8") + "\n# modified\n",
        encoding="utf-8",
    )
    with pytest.raises(CliContractError, match="verified offline fixture"):
        runner.invoke(_messages())
    assert guard.calls == 0
    assert guard.unavailable_calls == 0
    clean = _runner(usage_guard=guard)
    record = clean.invoke(_messages())
    assert record.usage_available is True
    assert guard.calls == 1


def test_child_env_is_synthetic_and_cannot_override_harness_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DUMMY_PARENT_SECRET", "parent-secret-value")
    runner = _runner(
        extra_env={
            "DUMMY_EXTRA_SECRET": "extra-secret-value",
            "HOME": "/tmp/attacker-home",
            "PATH": "/tmp/attacker-bin",
            "LLM_NOMIC_CLI_RECORD_PATH": "/tmp/attacker-record.json",
            "LLM_NOMIC_CLI_TOOLS": "enabled",
            "LLM_NOMIC_FAKE_ZERO_USAGE": "1",
        }
    )
    record = runner.invoke(_messages())
    assert "DUMMY_PARENT_SECRET" not in record.env
    assert "DUMMY_EXTRA_SECRET" not in record.env
    assert "parent-secret-value" not in record.env.values()
    assert "extra-secret-value" not in record.env.values()
    assert record.env["HOME"] != "/tmp/attacker-home"
    assert record.env.get("PATH") != "/tmp/attacker-bin"
    assert record.env["LLM_NOMIC_CLI_RECORD_PATH"] != (
        "/tmp/attacker-record.json"
    )
    assert record.env["LLM_NOMIC_CLI_TOOLS"] == "disabled"
    assert record.env["LLM_NOMIC_FAKE_ZERO_USAGE"] == "1"
    assert record.usage_available is True
    assert record.input_tokens == 0
    assert record.output_tokens == 0


def test_preset_cancellation_does_not_launch_or_charge_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launches: list[object] = []
    real_popen = subprocess.Popen

    def _tracking_popen(*args: object, **kwargs: object) -> object:
        launches.append(args)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(
        "src.nomic_engine.llm.cli_runner.subprocess.Popen", _tracking_popen
    )
    guard = UsageBudgetGuard(
        UsageBudget(max_calls_per_game=1, max_total_tokens_per_game=1000)
    )
    runner = _runner(usage_guard=guard)
    cancel_event = threading.Event()
    cancel_event.set()
    with pytest.raises(CliContractError, match="cancelled"):
        runner.invoke(_messages(), cancel_event=cancel_event)
    assert launches == []
    assert guard.calls == 0
    assert guard.unavailable_calls == 0
    record = runner.invoke(_messages())
    assert record.usage_available is True
    assert guard.calls == 1
