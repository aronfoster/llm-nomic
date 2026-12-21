#!/usr/bin/env python3
"""Offline stub for the P0b.1 CLI invocation contract.

Records argv, cwd, env, stdin, and pid. Prints a dummy completion.
Does not call a model, read credentials, or open a network socket.
"""

from __future__ import annotations

import json
import os
import sys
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
    Path(record_path).write_text(
        json.dumps(record, ensure_ascii=False),
        encoding="utf-8",
    )
    sys.stdout.write('{"text":"offline-cli-stub"}\n')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
