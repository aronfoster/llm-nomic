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


# Names ``codex features list`` would print on CLI 0.163.0 for the
# keys the adapter pins. ``test_fake_feature_list_matches_pinned_keys``
# compares this tuple to ``PINNED_FEATURE_KEYS``.
_DEFAULT_FEATURE_NAMES: tuple[str, ...] = (
    "shell_tool",
    "unified_exec",
    "unified_exec_tty",
    "shell_snapshot",
    "shell_snapshot_v2",
    "powershell_shell_version",
    "login_shell_package_path",
    "code_mode",
    "code_mode_host",
    "code_mode_only",
    "code_mode_tool_search",
    "code_mode_prewarm",
    "code_mode_interrupt",
    "code_mode_only_strict_3p_tools",
    "hooks",
    "memories",
    "multi_agent",
    "apps",
    "goals",
    "view_image",
    "remote_plugin",
    "skill_mcp_dependency_install",
)


def main() -> int:
    if _features_list_requested():
        return _print_feature_list()
    stdin = sys.stdin.read()
    record_dir = os.environ.get("LLM_NOMIC_FAKE_CODEX_RECORD")
    mode = os.environ.get("LLM_NOMIC_FAKE_CODEX_MODE", "ok")
    _write_record(record_dir, stdin)
    if mode == "sleep":
        return _sleep(record_dir)
    if mode == "complete_then_sleep":
        # A finished turn, then a hang. Closing the TextIO wrapper does
        # not close fd 1 (the standard stream keeps the fd), so the
        # pipe stays open and the adapter never sees EOF. Close the fd.
        _emit("ok", usage=True, zero=False, tools=False)
        sys.stdout.flush()
        stdout_fd = sys.stdout.fileno()
        sys.stdout.close()
        try:
            os.close(stdout_fd)
        except OSError:
            pass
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


def _features_list_requested() -> bool:
    """True when argv is ``features list``, including an nvm wrapper arg.

    A ``#!/usr/bin/env node`` wrapper inserts the script path before the
    subcommand, so ``features`` is not always argv[1].
    """
    args = sys.argv[1:]
    return any(
        arg == "features" and args[index + 1] == "list"
        for index, arg in enumerate(args[:-1])
    )


def _print_feature_list() -> int:
    """Answer ``features list`` without recording or reading a prompt."""
    record_dir = os.environ.get("LLM_NOMIC_FAKE_CODEX_RECORD")
    attempt = _features_attempt(record_dir)
    mode = os.environ.get("LLM_NOMIC_FAKE_CODEX_FEATURES_LIST", "ok")
    if mode == "fail":
        print("features list failed", file=sys.stderr)
        return 2
    if mode == "fail_once" and attempt == 1:
        print("features list failed once", file=sys.stderr)
        return 2
    if mode == "garbage":
        print("this is not a feature table", flush=True)
        return 0
    if mode == "sleep":
        return _sleep(record_dir)
    raw = os.environ.get("LLM_NOMIC_FAKE_CODEX_FEATURES")
    if raw is None:
        names = _DEFAULT_FEATURE_NAMES
    else:
        names = tuple(part.strip() for part in raw.split(",") if part.strip())
    for name in names:
        print(f"{name} stable true", flush=True)
    return 0


def _features_attempt(record_dir: str | None) -> int:
    if not record_dir:
        return 1
    os.makedirs(record_dir, exist_ok=True)
    path = os.path.join(record_dir, "features-list-attempts")
    count = 0
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            count = int(handle.read() or "0")
    count += 1
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(str(count))
    return count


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
