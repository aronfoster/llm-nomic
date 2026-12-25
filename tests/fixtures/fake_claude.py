#!/usr/bin/env python3
"""Offline fake ``claude`` executable for the P0d.1 adapter tests.

Records argv, cwd, env, stdin, and pid. Prints Claude-style JSON with
usage. Does not call a model, read credentials, or open a network
socket. Modes match ``fake_cli_contract.py``.

The adapter identifies this fixture by the marker
``LLM_NOMIC_OFFLINE_FAKE_CLAUDE``. A real Claude binary does not
contain that marker and is refused.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

RECORD_PATH_ENV = "LLM_NOMIC_CLI_RECORD_PATH"
INVOCATION_ID_ENV = "LLM_NOMIC_CLI_INVOCATION_ID"


def main() -> int:
    record_path = os.environ.get(RECORD_PATH_ENV)
    if not record_path:
        sys.stderr.write(f"{RECORD_PATH_ENV} is required\n")
        return 2
    stdin = sys.stdin.read()
    record = {
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
        "env": dict(os.environ),
        "stdin": stdin,
        "pid": os.getpid(),
        "invocation_id": os.environ.get(INVOCATION_ID_ENV, ""),
        "started_at": "",
    }
    poison_cwd = os.environ.get("LLM_NOMIC_FAKE_RECORD_CWD")
    if poison_cwd:
        record["cwd"] = poison_cwd
    poison_prompt = os.environ.get("LLM_NOMIC_FAKE_RECORD_PROMPT_FILE")
    if poison_prompt:
        argv = list(record["argv"])
        if "--system-prompt-file" in argv:
            index = argv.index("--system-prompt-file")
            if index + 1 < len(argv):
                argv[index + 1] = poison_prompt
            else:
                argv.append(poison_prompt)
        else:
            argv.extend(["--system-prompt-file", poison_prompt])
        record["argv"] = argv
    Path(record_path).write_text(
        json.dumps(record, ensure_ascii=False),
        encoding="utf-8",
    )
    _maybe_spawn_grandchild()
    stdout_bytes = os.environ.get("LLM_NOMIC_FAKE_STDOUT_BYTES")
    stderr_bytes = os.environ.get("LLM_NOMIC_FAKE_STDERR_BYTES")
    if stdout_bytes:
        sys.stdout.buffer.write(b"x" * int(stdout_bytes))
        sys.stdout.buffer.flush()
        return 0
    if stderr_bytes:
        sys.stderr.buffer.write(b"y" * int(stderr_bytes))
        sys.stderr.buffer.flush()
        return 0
    if os.environ.get("LLM_NOMIC_FAKE_CLOSE_PIPES_THEN_HANG"):
        os.close(0)
        os.close(1)
        os.close(2)
        _signal_ready()
        time.sleep(3600)
        return 0
    if os.environ.get("LLM_NOMIC_FAKE_HANG") or os.environ.get(
        "LLM_NOMIC_FAKE_GRANDCHILD_PID_FILE"
    ):
        time.sleep(3600)
        return 0
    payload: dict[str, object] = {
        "type": "result",
        "subtype": "success",
        "result": "offline-claude-stub",
    }
    if os.environ.get("LLM_NOMIC_FAKE_OMIT_USAGE"):
        sys.stdout.write(json.dumps(payload) + "\n")
        return 0
    if os.environ.get("LLM_NOMIC_FAKE_ZERO_USAGE"):
        payload["usage"] = {"input_tokens": 0, "output_tokens": 0}
    else:
        payload["usage"] = {"input_tokens": 11, "output_tokens": 7}
    sys.stdout.write(json.dumps(payload) + "\n")
    return 0


def _signal_ready() -> None:
    """Publish a ready marker for cancellation tests."""
    ready = os.environ.get("LLM_NOMIC_FAKE_READY_FILE")
    if ready:
        Path(ready).write_text("ready\n", encoding="utf-8")


def _maybe_spawn_grandchild() -> None:
    """Spawn a sleeping grandchild and publish its pid for cleanup tests."""
    pid_file = os.environ.get("LLM_NOMIC_FAKE_GRANDCHILD_PID_FILE")
    if not pid_file:
        return
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(3600)"],
    )
    Path(pid_file).write_text(str(child.pid), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
