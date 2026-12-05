#!/usr/bin/env python3
"""Stand-in for ``codex`` used by offline adapter tests.

Records argv, cwd, environ, and stdin. Does not read CODEX_HOME. Prints
JSONL shaped like ``codex exec --json`` or fails in a way the adapter
classifies. This file is not the real Codex CLI.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time

_PHASES = (
    ("=== YOUR PROPOSAL ===", "propose"),
    ("=== YOUR DISCUSSION ===", "discuss"),
    ("=== REVISION DECISION ===", "revise"),
    ("=== YOUR VOTE ===", "vote"),
    ("Review the proposal outcome.", "judge_veto"),
    ("Assign score changes for this move.", "judge_score"),
    ("Review the rule change and determine", "judge_maintain_state"),
    ("Update your private memory.", "memory"),
)


def main() -> int:
    stdin = sys.stdin.read()
    record_dir = os.environ.get("LLM_NOMIC_FAKE_CODEX_RECORD")
    mode = os.environ.get("LLM_NOMIC_FAKE_CODEX_MODE", "ok")
    _write_record(record_dir, stdin)
    if mode == "sleep":
        return _sleep(record_dir)
    if mode == "auth":
        print("Not logged in. Run `codex login`.", file=sys.stderr)
        return 1
    if mode == "expired":
        print(
            "Your access token has expired. Please run `codex login`.",
            file=sys.stderr,
        )
        return 1
    if mode == "rate":
        print("ERROR: rate limit exceeded (HTTP 429)", file=sys.stderr)
        return 1
    if mode == "server":
        print("ERROR: HTTP 503 service unavailable", file=sys.stderr)
        return 1
    if mode == "tools_server":
        _emit("ok", usage=True, zero=False, tools=True)
        print("ERROR: HTTP 503 service unavailable", file=sys.stderr)
        return 1
    if mode == "rate_once":
        if _attempt(record_dir) == 1:
            print("ERROR: rate limit exceeded (HTTP 429)", file=sys.stderr)
            return 1
    if mode == "server_once":
        if _attempt(record_dir) == 1:
            print("ERROR: HTTP 503 service unavailable", file=sys.stderr)
            return 1
    if mode == "bad_json":
        print("not-json", flush=True)
        return 0
    if mode == "game":
        text = _game_reply(stdin)
    else:
        text = os.environ.get("LLM_NOMIC_FAKE_CODEX_TEXT", "ok")
    _emit(
        text,
        usage=mode != "missing_usage",
        zero=mode == "zero_usage",
        tools=mode == "tools",
    )
    return 0


def _write_record(record_dir: str | None, stdin: str) -> None:
    if not record_dir:
        return
    os.makedirs(record_dir, exist_ok=True)
    config: list[str] = []
    argv = sys.argv
    for index, argument in enumerate(argv):
        if argument == "-c" and index + 1 < len(argv):
            config.append(argv[index + 1])
    payload = {
        "argv": argv,
        "cwd": os.getcwd(),
        "cwd_entries": sorted(os.listdir(".")),
        "env": dict(os.environ),
        "stdin": stdin,
        "user_config_loaded": "--ignore-user-config" not in argv,
        "config_overrides": config,
    }
    name = f"{os.getpid()}-{time.time_ns()}.json"
    path = os.path.join(record_dir, name)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def _attempt(record_dir: str | None) -> int:
    if not record_dir:
        return 1
    path = os.path.join(record_dir, "attempts")
    count = 0
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            count = int(handle.read() or "0")
    count += 1
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(str(count))
    return count


def _sleep(record_dir: str | None) -> int:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if record_dir:
        with open(
            os.path.join(record_dir, "sleep-parent.pid"), "w", encoding="utf-8"
        ) as handle:
            handle.write(str(os.getpid()))
        child = os.fork()
        if child == 0:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            with open(
                os.path.join(record_dir, "sleep-child.pid"),
                "w",
                encoding="utf-8",
            ) as handle:
                handle.write(str(os.getpid()))
            time.sleep(60)
            os._exit(0)
    time.sleep(60)
    return 0


def _emit(text: str, *, usage: bool, zero: bool, tools: bool) -> None:
    events: list[dict[str, object]] = [
        {"type": "thread.started", "thread_id": "thread-canary"},
        {"type": "turn.started"},
    ]
    if tools:
        events.append(
            {
                "type": "item.completed",
                "item": {
                    "id": "tool-1",
                    "type": "command_execution",
                    "command": "ls",
                    "status": "completed",
                },
            }
        )
    events.append(
        {
            "type": "item.completed",
            "item": {"id": "msg-1", "type": "agent_message", "text": text},
        }
    )
    completed: dict[str, object] = {"type": "turn.completed"}
    if usage:
        amount = 0 if zero else None
        completed["usage"] = {
            "input_tokens": 0 if zero else 100,
            "cached_input_tokens": 0,
            "output_tokens": 0 if zero else 20,
            "reasoning_output_tokens": amount if zero else 0,
        }
    events.append(completed)
    for event in events:
        print(json.dumps(event), flush=True)


def _game_reply(stdin: str) -> str:
    text = _last_user(stdin)
    phase = "propose"
    for marker, name in _PHASES:
        if marker in text:
            phase = name
            break
    if phase == "memory":
        return "scripted memory note."
    if phase == "propose":
        digest = hashlib.sha256(stdin.encode()).hexdigest()[:8]
        body: dict[str, object] = {
            "private_thoughts": "Scripted proposal.",
            "type": "ADD",
            "target_rule_id": None,
            "new_text": (f"Scripted rule {digest}: players should be polite."),
            "rationale": "Politeness is harmless.",
        }
    elif phase == "discuss":
        body = {
            "private_thoughts": "Scripted discussion.",
            "discussion_text": "No objection.",
        }
    elif phase == "revise":
        body = {
            "private_thoughts": "Scripted revision.",
            "action": "KEEP",
            "new_text": None,
            "rationale": None,
        }
    elif phase == "vote":
        body = {
            "private_thoughts": "Scripted vote.",
            "public_reason": "Fine by me.",
            "vote": "YES",
        }
    elif phase == "judge_veto":
        body = {
            "private_thoughts": "Nothing to veto.",
            "veto": False,
            "reason": "Legal.",
        }
    elif phase == "judge_score":
        proposer = _proposer(stdin)
        adjustments: list[dict[str, object]] = []
        if proposer and "**FAILED**" not in text:
            adjustments.append(
                {
                    "player": proposer,
                    "delta": 3,
                    "reason": "Passed proposal",
                }
            )
        body = {
            "private_thoughts": "Award the proposer.",
            "score_adjustments": adjustments,
        }
    else:
        body = {
            "private_thoughts": "No engine change.",
            "flags": {},
            "target_score": None,
        }
    return json.dumps(body)


def _last_user(prompt: str) -> str:
    marker = "\n\nuser\n"
    index = prompt.rfind(marker)
    if index == -1 and prompt.startswith("user\n"):
        return prompt[len("user\n") :]
    if index == -1:
        return prompt
    return prompt[index + len(marker) :]


def _proposer(context: str) -> str | None:
    for line in context.splitlines():
        stripped = line.strip()
        if stripped.startswith("**Proposer:**"):
            return stripped.split("**Proposer:**", 1)[1].strip().split()[0]
    return None


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        raise SystemExit(0)
