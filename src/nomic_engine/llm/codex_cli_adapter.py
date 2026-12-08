"""Offline process adapter for one stateless ``codex exec`` call.

The adapter invokes the official Codex CLI as a subprocess. It does not
read, copy, or log Codex auth files, and it does not borrow the CLI's
OAuth client id. Authentication stays inside the CLI, in the dedicated
``CODEX_HOME`` the operator logged into with ``codex login``.

Each call is a new process. Nothing in this module resumes a session or
keeps conversation state for the next call.

Flag and config citations (checked against the current CLI reference,
not against a live ``codex`` binary — this module never runs one):

* ``codex exec`` reads a prompt from stdin when the prompt is ``-``,
  prints JSONL on stdout with ``--json``, and does not persist a
  rollout with ``--ephemeral``.
  https://learn.chatgpt.com/docs/cli/reference
  https://learn.chatgpt.com/docs/non-interactive-mode
* ``--ignore-user-config`` does not load ``$CODEX_HOME/config.toml``.
  Authentication still uses ``CODEX_HOME``.
  https://learn.chatgpt.com/docs/cli/reference
* ``--ignore-rules`` skips user and project execpolicy ``.rules`` files.
  https://learn.chatgpt.com/docs/cli/reference
* ``--skip-git-repo-check`` allows an empty directory that is not a
  git checkout.
  https://learn.chatgpt.com/docs/non-interactive-mode
* ``--sandbox read-only`` is the read-only sandbox. ``-c`` overrides
  are TOML values.
  https://learn.chatgpt.com/docs/cli/reference
  https://github.com/openai/codex/blob/main/docs/sandbox.md
* ``approval_policy = "never"`` never prompts. It does not by itself
  mean "run no commands". ``features.shell_tool = false`` removes the
  direct command-execution tools (on by default).
  https://learn.chatgpt.com/docs/config-file/config-reference
* Code Mode registers ``exec`` and ``wait`` from the model's effective
  tool mode. The model catalog's ``tool_mode`` wins over feature flags.
  ``features.code_mode``, ``features.code_mode_only``, and
  ``features.code_mode_host`` (on by default) are set false, with the
  other live code-mode keys in ``EXECUTION_FEATURE_KEYS``, but only
  when ``codex features list`` names that key. CLI 0.163.0 does not
  list ``code_mode_mcp_result_dedup`` (or the other keys in
  ``_ABSENT_ON_CODEX_0_163``). Sending one makes the CLI emit
  ``item.completed`` with ``item.type`` ``error`` and the message
  "Codex is ignoring N unrecognized configuration setting". That item
  is a config diagnostic. A command, MCP, or web-search item is not.
  openai/codex ``codex-rs/core/src/tools/spec_plan.rs`` and
  ``codex-rs/core/src/tools/mod.rs``.
  ``codex exec`` JSONL: ``codex-rs/exec/src/exec_events.rs`` (``Error``)
  and ``event_processor_with_jsonl_output.rs`` (``collect_warning``).
* ``features.unified_exec = false`` is still sent, plus the legacy
  ``experimental_use_unified_exec_tool = false``. Managed feature
  normalization re-enables unified exec unless a requirements pin sets
  it false, so that user opt-out is not proof the tool is off.
  ``features.shell_tool = false`` skips ``exec_command`` unless a pin
  turns ``shell_tool`` back on.
  openai/codex ``codex-rs/core/src/config/managed_features.rs``.
* A managed or requirements file can pin features above ``-c``.
  ``--ignore-user-config`` skips ``$CODEX_HOME/config.toml`` only.
  The process is not started when ``/etc/codex/requirements.toml``,
  ``/etc/codex/managed_config.toml``, a pinning file in
  ``CODEX_HOME``, or a top-level ``managed-config-<namespace>.json``
  is present. That namespaced cache is found by listing the home
  directory. If the home exists but cannot be listed, the process
  is not started. A missing home has no cache file. Those paths are
  not opened. On Windows the system file is
  ``%ProgramData%\\OpenAI\\Codex\\requirements.toml``.
  openai/codex ``codex-rs/config/src/loader/README.md``.
* What this check does not close: a ChatGPT Business cloud
  requirements fetch inside ``codex exec`` after the check (when no
  cache file is already on disk), a model catalog ``tool_mode`` of
  Code Mode only, and macOS MDM preferences. The read-only sandbox
  still allows reads, so a tool subprocess could read ``CODEX_HOME``
  before a JSONL rejection. Hiding that directory from tool
  subprocesses needs a separate OS user, a container, or a bind
  mount the tool process cannot read. That is filesystem isolation
  on the VM and is not done here. It is Aron's decision before the
  first live game. This module does not copy auth into another home.
* ``features.hooks = false`` turns hooks off.
  https://learn.chatgpt.com/docs/hooks
* ``web_search = "disabled"`` removes the web search tool.
  ``features.memories``, ``features.apps``, ``features.multi_agent``,
  ``features.goals``, ``features.view_image``, ``features.shell_snapshot``,
  ``features.remote_plugin``, and
  ``features.skill_mcp_dependency_install`` are sent ``false`` so those
  default-on integrations are not left enabled.
  https://learn.chatgpt.com/docs/config-file/config-reference
* ``history.persistence = "none"`` skips ``history.jsonl``.
* ``project_doc_max_bytes = 0`` and an empty
  ``project_doc_fallback_filenames`` list cap AGENTS.md discovery at
  zero bytes. The working directory is also an empty temp dir.
* ``mcp_servers = {}`` and ``allow_login_shell = false`` are sent the
  same way. ``--trust`` is not passed, so a project config is not
  trusted.
  https://learn.chatgpt.com/docs/config-file/config-reference

``--ask-for-approval`` is a top-level TUI flag in the CLI reference and
is not listed on ``codex exec``. Approval is set with the config key
instead. ``--yolo``, ``resume``, and ``--search`` are refused.
"""

from __future__ import annotations

import json
import logging
import os
import re
import select
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath, PureWindowsPath
from typing import IO, Any

logger = logging.getLogger(__name__)

PROVIDER = "openai_codex_cli"

# Test doubles set these. They are the only parent variables copied.
FAKE_ENV_PREFIX = "LLM_NOMIC_FAKE_CODEX_"

# Live feature keys that register command execution or Code Mode.
# Removed keys (``js_repl``, ``code_mode_buffered_exec``,
# ``code_mode_host_grpc``) are omitted: the config reference rejects
# some retired switches, and a rejected ``-c`` is a separate failure.
# Stages are from codex-rs/features/src/lib.rs. ``code_mode_host`` is
# stable and on by default; ``code_mode`` and ``code_mode_only`` are
# off by default and still set false because a later layer can enable
# them.
EXECUTION_FEATURE_KEYS: tuple[str, ...] = (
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
    "code_mode_mcp_result_dedup",
    "code_mode_prewarm",
    "code_mode_interrupt",
    "code_mode_host_output_truncation",
    "code_mode_all_tools_schema",
    "code_mode_schema_composition",
    "code_mode_only_strict_3p_tools",
)

# ``codex features list`` on CLI 0.163.0 does not print these. They
# stay in ``EXECUTION_FEATURE_KEYS`` so a later CLI that lists them
# still receives ``=false``. They are not sent unless that list names
# them. Verified by running ``codex features list`` for 0.163.0.
_ABSENT_ON_CODEX_0_163: frozenset[str] = frozenset(
    {
        "code_mode_mcp_result_dedup",
        "code_mode_host_output_truncation",
        "code_mode_all_tools_schema",
        "code_mode_schema_composition",
    }
)

# A parsed feature list that omits one of these is not a CLI this
# adapter can isolate. The process is not started.
_CORE_EXECUTION_FEATURES: frozenset[str] = frozenset(
    {
        "shell_tool",
        "unified_exec",
        "code_mode",
        "code_mode_host",
    }
)

PINNED_EXECUTION_FEATURE_KEYS: tuple[str, ...] = tuple(
    key for key in EXECUTION_FEATURE_KEYS if key not in _ABSENT_ON_CODEX_0_163
)

# Default-on integrations. All of these are in the 0.163.0 feature list.
INTEGRATION_FEATURE_KEYS: tuple[str, ...] = (
    "hooks",
    "memories",
    "multi_agent",
    "apps",
    "goals",
    "view_image",
    "remote_plugin",
    "skill_mcp_dependency_install",
)

PINNED_FEATURE_KEYS: tuple[str, ...] = (
    PINNED_EXECUTION_FEATURE_KEYS + INTEGRATION_FEATURE_KEYS
)

# Legacy name for enabling unified exec. The features key is also set.
# The 0.163.0 binary still contains this key. It is not a feature-list
# row, so the feature probe does not drop it.
LEGACY_EXECUTION_OVERRIDE = "experimental_use_unified_exec_tool=false"

EXECUTION_DISABLE_OVERRIDES: tuple[str, ...] = tuple(
    f"features.{key}=false" for key in PINNED_EXECUTION_FEATURE_KEYS
) + (LEGACY_EXECUTION_OVERRIDE,)

_NON_FEATURE_OVERRIDE_HEAD: tuple[str, ...] = (
    'approval_policy="never"',
    'sandbox_mode="read-only"',
    'web_search="disabled"',
)
_NON_FEATURE_OVERRIDE_TAIL: tuple[str, ...] = (
    'history.persistence="none"',
    "project_doc_max_bytes=0",
    "project_doc_fallback_filenames=[]",
    "mcp_servers={}",
    "allow_login_shell=false",
)

# Files that can pin features above ``-c``, or a cached cloud policy
# that can. ``config.toml`` is not in this list: ``--ignore-user-config``
# skips it, and it does not pin. Contents are never read.
CODEX_HOME_POLICY_NAMES: tuple[str, ...] = (
    "requirements.toml",
    "managed_config.toml",
    "cloud-requirements-cache.json",
    "cloud-config-bundle-cache.json",
)

UNIX_SYSTEM_POLICY_PATHS: tuple[Path, ...] = (
    Path("/etc/codex/requirements.toml"),
    Path("/etc/codex/managed_config.toml"),
)

# Values after ``-c`` when the feature probe is unavailable. This is
# the CLI 0.163.0 floor: every pinned feature that ``features list``
# printed, and none of ``_ABSENT_ON_CODEX_0_163``. Quotes are TOML
# syntax, not shell quotes.
# https://learn.chatgpt.com/docs/cli/reference
ISOLATION_OVERRIDES: tuple[str, ...] = (
    *_NON_FEATURE_OVERRIDE_HEAD,
    *tuple(f"features.{key}=false" for key in PINNED_EXECUTION_FEATURE_KEYS),
    LEGACY_EXECUTION_OVERRIDE,
    *tuple(f"features.{key}=false" for key in INTEGRATION_FEATURE_KEYS),
    *_NON_FEATURE_OVERRIDE_TAIL,
)

_FEATURE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.]*$")
# First probe attempt, then one longer retry. A per-call deadline caps
# both, and a retry that cannot be longer than the first attempt is skipped.
_FEATURES_LIST_TIMEOUT_SECONDS = 5.0
_FEATURES_LIST_RETRY_TIMEOUT_SECONDS = 20.0
# Tool gates that Codex CLI 0.163.0 lists and that are not already in
# the execution or integration tuples. ``codex features list`` shows
# these default true: sleep_tool (SleepTool), plugins (Plugins),
# browser_use (BrowserUse), computer_use (ComputerUse), and
# image_generation (ImageGeneration), plus the other default-on tool
# surfaces in that list. A probe name that matches ``_is_tool_feature``
# is set false even when it is not in this set.
_EXTRA_TOOL_FEATURE_KEYS: frozenset[str] = frozenset(
    {
        "browser_annotation_api",
        "browser_use",
        "browser_use_external",
        "browser_use_full_cdp_access",
        "computer_use",
        "image_generation",
        "in_app_browser",
        "in_app_local_automation",
        "plugin_sharing",
        "plugins",
        "search_tool",
        "skill_search",
        "sleep_tool",
        "standalone_web_search",
        "tool_suggest",
    }
)
_TOOL_NAME_PREFIXES: tuple[str, ...] = (
    "browser_use",
    "code_mode",
    "computer_use",
    "image_generation",
    "js_repl",
    "plugin",
    "shell_",
    "unified_exec",
)
_CLOUD_CACHE_FILENAMES = frozenset(
    {
        "cloud-requirements-cache.json",
        "cloud-config-bundle-cache.json",
    }
)
# ``CloudConfigBundleCache::for_source`` writes this under CODEX_HOME.
# The namespace is not a fixed string, so the home is listed by name.
_MANAGED_CONFIG_PREFIX = "managed-config-"
_MANAGED_CONFIG_SUFFIX = ".json"
_CONFIG_WARNING_PREFIX = "Codex is ignoring "
_CONFIG_WARNING_MARK = "unrecognized configuration setting"
# An ``error`` item is the CLI's config diagnostic only when it has no
# command or tool payload. Those fields would mean something ran.
_BENIGN_ERROR_FORBIDDEN_FIELDS = frozenset(
    {"arguments", "command", "query", "server", "tool"}
)

# JSONL item types the non-interactive docs name, minus the ones that
# are model text or reasoning. Anything else is rejected too.
# https://learn.chatgpt.com/docs/non-interactive-mode
_ALLOWED_ITEM_TYPES = frozenset({"agent_message", "reasoning"})

_FORBIDDEN_ARGV = frozenset(
    {
        "resume",
        "--resume",
        "--last",
        "--all",
        "--yolo",
        "--dangerously-bypass-approvals-and-sandbox",
        "--dangerously-bypass-hook-trust",
        "--search",
        "--trust",
        "--full-auto",
        "--oss",
        "--cd",
        "-C",
        "--ask-for-approval",
        "-a",
        "--profile",
        "-p",
        "--image",
        "-i",
        "--worktree",
        "--output-schema",
    }
)

_CHILD_ENV_KEYS = frozenset(
    {"HOME", "CODEX_HOME", "TMPDIR", "PATH", "LANG", "LC_ALL"}
)

_AUTH_MARKERS = (
    "not logged in",
    "not authenticated",
    "codex login",
    "please log in",
    "please login",
    "token has expired",
    "token expired",
    "refresh token",
    "unauthorized",
    "sign in to",
    "reauth",
)
# Phrases only. A bare " 500" also matches "5000", so status codes go
# through ``_has_status``, which requires the whole number.
_RATE_MARKERS = (
    "rate limit",
    "ratelimit",
    "too many requests",
    "usage limit",
    "quota",
    "http 429",
    "status 429",
)
_SERVER_MARKERS = (
    "internal server error",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "status 500",
    "status 502",
    "status 503",
    "status 504",
)

_MAX_PROMPT_BYTES = 2_000_000
_SYSTEM_PATH: tuple[str, ...] = ("/usr/bin", "/bin")


class CodexCliError(RuntimeError):
    """A Codex CLI call failed. ``terminal`` stops the retry loop.

    ``invoked`` is false when no process was started. The usage log
    skips those refusals. A started process counts even when it fails.
    """

    def __init__(
        self,
        message: str,
        *,
        terminal: bool = False,
        status_code: int | None = None,
        invoked: bool = True,
    ) -> None:
        super().__init__(message)
        self.terminal = terminal
        self.status_code = status_code
        self.invoked = invoked


class CodexCliDisabled(CodexCliError):
    """The adapter refused to start. No process was spawned."""

    def __init__(self, message: str) -> None:
        super().__init__(message, terminal=True, invoked=False)


class CodexCliAuthError(CodexCliError):
    """Login is missing or expired. The same call must not be resent."""

    def __init__(self, message: str, *, invoked: bool = True) -> None:
        super().__init__(message, terminal=True, invoked=invoked)


class CodexCliRateLimitError(CodexCliError):
    """Rate limit. Retryable. HTTP 429 so the shared classifier agrees."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=429)


class CodexCliServerError(CodexCliError):
    """A 5xx-class failure. Retryable, and not a reauth."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503)


class CodexCliTimeoutError(CodexCliError):
    """The per-call wall clock expired.

    ``invoked`` is false when ``codex exec`` was not started, including
    a deadline that elapsed during the feature probe. A timeout whose
    stdout was not fully read is ``CodexCliIsolationError`` instead:
    an undrained pipe cannot prove that no tool ran.
    """

    def __init__(self, message: str, *, invoked: bool = True) -> None:
        super().__init__(message, invoked=invoked)


class CodexCliProtocolError(CodexCliError):
    """Stdout was not the expected JSONL final message. Retryable."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class CodexCliIsolationError(CodexCliError):
    """Command execution could not be ruled out, or a tool event was seen.

    ``invoked`` is false when ``codex exec`` was not started, including
    a feature probe that could not be read. The error is still terminal,
    so the engine does not retry it.
    """

    def __init__(self, message: str, *, invoked: bool = True) -> None:
        super().__init__(message, terminal=True, invoked=invoked)


@dataclass(frozen=True)
class CodexCliSettings:
    """One opted-in adapter. There is no default executable or home."""

    executable: tuple[str, ...]
    codex_home: Path
    model: str
    wall_timeout_seconds: float | None = 120.0
    stdout_byte_cap: int = 1_048_576
    stderr_byte_cap: int = 262_144
    terminate_grace_seconds: float = 0.25


@dataclass(frozen=True)
class CodexCliResponse:
    """Final agent message from one ``codex exec --json`` process.

    Token counts stay null when ``turn.completed`` omits them. Null is
    unavailable, not zero. ``thread_id`` is kept only so a test can show
    the next call does not send it back. It is not a resume handle.
    """

    text: str
    usage_available: bool
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    cached_input_tokens: int | None
    finish_reason: str | None
    thread_id: str | None


@dataclass
class _Captured:
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool
    truncated: bool
    # True only when stdout reached EOF before the deadline. A timeout
    # that closes the pipe without that EOF left bytes unread.
    stdout_complete: bool = False


def execution_disable_overrides(
    recognized: frozenset[str] | None,
) -> tuple[str, ...]:
    """``-c`` values that turn command execution off for one CLI.

    ``recognized is None`` is the dry-run floor (CLI 0.163.0). A live
    call never passes None: a probe that cannot be read refuses. A
    parsed list that omits a core execution feature refuses, because
    sending ``=false`` for a key the CLI does not know does not turn
    that path off.
    """
    if recognized is None:
        return EXECUTION_DISABLE_OVERRIDES
    missing = sorted(
        key for key in _CORE_EXECUTION_FEATURES if key not in recognized
    )
    if missing:
        listed = ", ".join(missing)
        raise CodexCliDisabled(
            "refusing to start codex exec: `codex features list` did not "
            f"name {listed}. Those command-execution features have to be "
            "set false, and the CLI was not started."
        )
    selected = tuple(
        f"features.{key}=false"
        for key in EXECUTION_FEATURE_KEYS
        if key in recognized
    )
    return selected + (LEGACY_EXECUTION_OVERRIDE,)


def isolation_overrides(
    recognized: frozenset[str] | None = None,
) -> tuple[str, ...]:
    """``-c`` overrides for one CLI.

    Feature keys the CLI does not list are omitted. Non-feature keys
    stay. ``None`` is the 0.163.0 pinned floor in ``ISOLATION_OVERRIDES``.
    """
    if recognized is None:
        return ISOLATION_OVERRIDES
    execution = execution_disable_overrides(recognized)
    integration = tuple(
        f"features.{key}=false"
        for key in INTEGRATION_FEATURE_KEYS
        if key in recognized
    )
    # ``execution`` already ends with the legacy unified-exec key.
    legacy = (LEGACY_EXECUTION_OVERRIDE,)
    feature_only = tuple(item for item in execution if item not in legacy)
    return (
        _NON_FEATURE_OVERRIDE_HEAD
        + feature_only
        + legacy
        + integration
        + _extra_tool_overrides(recognized)
        + _NON_FEATURE_OVERRIDE_TAIL
    )


def _is_tool_feature(name: str) -> bool:
    """True for a feature that can expose a tool or host action.

    The explicit set is the 0.163.0 tool gates. The prefixes cover a
    later CLI that lists ``sleep_tool_v2`` or another ``code_mode*``
    key: the probe named it, so ``features.<name>=false`` is a key
    that CLI accepts.
    """
    if (
        name in _EXTRA_TOOL_FEATURE_KEYS
        or name in EXECUTION_FEATURE_KEYS
        or name in INTEGRATION_FEATURE_KEYS
    ):
        return True
    if name.endswith("_tool") or name.endswith("_tools") or "_tool_" in name:
        return True
    return name.startswith(_TOOL_NAME_PREFIXES)


def _extra_tool_overrides(recognized: frozenset[str]) -> tuple[str, ...]:
    """``features.<name>=false`` for tool gates not already emitted."""
    already = set(EXECUTION_FEATURE_KEYS) | set(INTEGRATION_FEATURE_KEYS)
    names = [
        name
        for name in sorted(recognized)
        if name not in already and _is_tool_feature(name)
    ]
    return tuple(f"features.{name}=false" for name in names)


def confirm_execution_disabled(
    overrides: Sequence[str],
    recognized: frozenset[str] | None = None,
) -> None:
    """Refuse unless every applicable execution feature is set false.

    This checks the ``-c`` values this process will pass. It does not
    ask the CLI which value it will apply after managed requirements.
    """
    required = execution_disable_overrides(recognized)
    missing = [item for item in required if item not in overrides]
    enabled = [
        item for item in overrides if _execution_override_is_not_false(item)
    ]
    if not missing and not enabled:
        return
    parts: list[str] = []
    if missing:
        parts.append("missing " + ", ".join(missing))
    if enabled:
        parts.append("not false: " + ", ".join(enabled))
    detail = "; ".join(parts)
    raise CodexCliDisabled(
        "refusing to start codex exec: command execution is not fully "
        f"disabled ({detail}). The CLI was not started."
    )


def _execution_override_is_not_false(item: str) -> bool:
    head, sep, value = item.partition("=")
    if sep != "=":
        return False
    if _tracked_execution_key(head) is None:
        return False
    return value != "false"


def _tracked_execution_key(head: str) -> str | None:
    if head == "experimental_use_unified_exec_tool":
        return head
    prefix = "features."
    if not head.startswith(prefix):
        return None
    rest = head[len(prefix) :]
    for key in EXECUTION_FEATURE_KEYS:
        if rest == key or rest.startswith(key + "."):
            return key
    return None


def pure_system_execution_policy_paths(
    platform: str, program_data: str | None
) -> tuple[PurePath, ...]:
    """System policy paths for ``platform`` without touching the disk.

    Windows paths stay ``PureWindowsPath`` so a Linux test can describe
    them. ``Path`` on Linux cannot build a ``WindowsPath``.
    """
    if platform == "nt":
        root = program_data if program_data else r"C:\ProgramData"
        base = PureWindowsPath(root) / "OpenAI" / "Codex"
        return (base / "requirements.toml",)
    return UNIX_SYSTEM_POLICY_PATHS


def system_execution_policy_paths() -> tuple[Path, ...]:
    """System files that can pin features above ``-c``."""
    return tuple(
        Path(path)
        for path in pure_system_execution_policy_paths(
            os.name, os.environ.get("PROGRAMDATA")
        )
    )


def execution_policy_paths(codex_home: Path) -> tuple[Path, ...]:
    """Policy paths for one home. The files are not opened."""
    home_paths = tuple(codex_home / name for name in CODEX_HOME_POLICY_NAMES)
    return home_paths + system_execution_policy_paths()


def _is_namespaced_managed_config(name: str) -> bool:
    """True for a top-level ``managed-config-<namespace>.json`` name.

    The namespace is the non-empty middle of that name. ``config.toml``
    and ``managed-config.json`` do not match. The check uses the
    directory entry name only.
    """
    prefix = _MANAGED_CONFIG_PREFIX
    suffix = _MANAGED_CONFIG_SUFFIX
    if not name.startswith(prefix) or not name.endswith(suffix):
        return False
    return name[len(prefix) : -len(suffix)] != ""


def _is_cloud_cache(name: str) -> bool:
    """True for a cloud cache whose deletion is not a recovery."""
    return name in _CLOUD_CACHE_FILENAMES or _is_namespaced_managed_config(
        name
    )


def reject_pinning_execution_policy(codex_home: Path) -> None:
    """Refuse when a pinning policy exists or cannot be checked.

    ``lstat`` does not follow symlinks and does not read the file.
    A symlink is present. A permission error is not treated as absent.
    ``managed-config-<namespace>.json`` is not a fixed name. The home
    is listed, and a matching entry refuses the start. Listing does
    not open the entries. If the home exists but cannot be listed,
    the start is refused. A missing home has no cache file.
    """
    _reject_namespaced_managed_config(codex_home)
    for path in execution_policy_paths(codex_home):
        state = _policy_path_state(path)
        if state == "absent":
            continue
        if state == "present":
            raise CodexCliDisabled(_policy_present_message(path))
        raise CodexCliDisabled(
            "refusing to start codex exec: "
            f"{path} could not be checked, so a managed policy that "
            "re-enables command execution cannot be ruled out. The "
            "file was not opened and the CLI was not started."
        )


def _policy_present_message(path: Path) -> str:
    """Refusal for one pinning file. The path is named.

    The file is not read.
    """
    message = (
        "refusing to start codex exec: "
        f"{path} can pin Codex features, including command "
        "execution, above the -c overrides. "
        f"The file {path.name} was not opened and the CLI was not "
        "started. See docs/LIVE_RUN.md, "
        '"Cloud cache check before the live game".'
    )
    if _is_cloud_cache(path.name):
        return (
            message + " Deleting this cache is not a recovery. If it "
            "appears after codex login, stop before the live game. "
            "The follow-up is filesystem isolation of CODEX_HOME from "
            "tool subprocesses, which is Aron's decision. The adapter "
            "does not copy auth into a temporary CODEX_HOME."
        )
    return (
        message + " Deleting it does not make a later cloud "
        "requirements fetch safe."
    )


def _reject_namespaced_managed_config(codex_home: Path) -> None:
    """Refuse ``managed-config-<namespace>.json`` without opening it.

    ``os.listdir`` returns names. It does not open the entries and it
    does not follow a symlink to its target. A missing directory has
    no cache file (a dry run may name a home that is not created
    yet). Any other listing error refuses the start, because a cache
    that re-enables command execution cannot be ruled out.
    """
    try:
        names = os.listdir(codex_home)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise CodexCliDisabled(
            "refusing to start codex exec: "
            f"{codex_home} could not be listed, so a "
            "managed-config-<namespace>.json cache that re-enables "
            "command execution cannot be ruled out. No directory "
            "entry was opened and the CLI was not started."
        ) from exc
    matches = sorted(
        name for name in names if _is_namespaced_managed_config(name)
    )
    if not matches:
        return
    raise CodexCliDisabled(_policy_present_message(codex_home / matches[0]))


def _policy_path_state(path: Path) -> str:
    try:
        path.lstat()
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unreadable"
    return "present"


def build_codex_exec_argv(
    executable: Sequence[str],
    model: str,
    *,
    recognized_features: frozenset[str] | None = None,
) -> list[str]:
    """Argv for one fresh ``codex exec``. The prompt is not an argument.

    The last element is ``-``, which the CLI reference defines as
    "read the prompt from stdin". ``recognized_features`` is the name
    column of ``codex features list``. ``None`` uses the 0.163.0 floor
    and does not spawn the CLI. Dry-run uses that floor and does not
    call this with a probed set.
    """
    command = _command_tuple(executable)
    _reject_model(model)
    overrides = isolation_overrides(recognized_features)
    confirm_execution_disabled(overrides, recognized_features)
    argv = [
        *command,
        "exec",
        "--ephemeral",
        "--json",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--ignore-rules",
        "--sandbox",
        "read-only",
        "--color",
        "never",
        "--model",
        model,
    ]
    for override in overrides:
        argv.extend(["-c", override])
    argv.append("-")
    _reject_forbidden_argv(argv)
    return argv


def build_child_env(
    synthetic_home: Path, codex_home: Path, executable: Path
) -> dict[str, str]:
    """Environment for the child. The parent environment is not copied.

    ``HOME`` is an empty temp directory so ``~/.codex`` is not the
    operator's home. ``CODEX_HOME`` is the dedicated login directory.
    Its files are not opened here. API keys are not passed through.

    ``PATH`` is an allowlist: ``/usr/bin`` and ``/bin``, the directory
    of ``executable``, the directory of its resolved target when that
    file lives somewhere else, and the shebang interpreter's directory
    (an npm or nvm ``#!/usr/bin/env node`` wrapper). The caller's
    ``PATH`` is not copied.
    """
    tmp_dir = synthetic_home / "tmp"
    env = {
        "HOME": str(synthetic_home),
        "CODEX_HOME": str(codex_home),
        "TMPDIR": str(tmp_dir),
        "PATH": _child_path(executable),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    if set(env) != _CHILD_ENV_KEYS:
        raise CodexCliDisabled(
            "child environment keys drifted from the allowlist"
        )
    for key, value in os.environ.items():
        if key.startswith(FAKE_ENV_PREFIX) and key not in env:
            env[key] = value
    return env


def recognized_feature_names(
    executable: Sequence[str],
    *,
    deadline: float | None,
) -> frozenset[str]:
    """Feature names from ``codex features list``.

    This starts the CLI. It does not log in and it does not send a
    prompt. The login ``CODEX_HOME`` is not the child's home, so the
    probe does not write the cloud cache into the credential directory.
    A timeout, ``OSError``, nonzero exit, or unparsable table is
    retried once with a longer timeout when the deadline allows it,
    then refused. There is no pinned-list fallback.
    """
    command = _command_tuple(executable)
    exe = Path(command[0])
    argv = [*command, "features", "list"]
    try:
        with tempfile.TemporaryDirectory(
            prefix="llm-nomic-codex-features-"
        ) as tmp:
            root = Path(tmp)
            home = root / "home"
            codex_home = root / "codex-home"
            home.mkdir()
            codex_home.mkdir()
            (home / "tmp").mkdir()
            env = build_child_env(home, codex_home, exe)
            return _probe_feature_names(argv, env, deadline)
    except CodexCliIsolationError:
        raise
    except OSError as exc:
        raise _probe_failure() from exc


def _probe_failure() -> CodexCliIsolationError:
    return CodexCliIsolationError(
        "refusing to start codex exec: `codex features list` could not "
        "be read after one retry. The CLI was not started, and the "
        "call is not retried.",
        invoked=False,
    )


def _bounded_timeout(preferred: float, deadline: float | None) -> float | None:
    """Seconds to wait, capped by ``deadline``. None when none remain."""
    if deadline is None:
        return preferred
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    return min(preferred, remaining)


def _probe_feature_names(
    argv: Sequence[str],
    env: Mapping[str, str],
    deadline: float | None,
) -> frozenset[str]:
    first = _bounded_timeout(_FEATURES_LIST_TIMEOUT_SECONDS, deadline)
    if first is None:
        raise _probe_failure()
    names, timed_out = _one_feature_probe(argv, env, first)
    if names is not None:
        return names
    retry = _bounded_timeout(_FEATURES_LIST_RETRY_TIMEOUT_SECONDS, deadline)
    # A timeout already spent its wait. Retry only when the deadline
    # still allows a longer wait. A fast failure (nonzero, unparsable,
    # or OSError) is retried once while any time remains.
    if retry is None:
        raise _probe_failure()
    if timed_out and retry <= first:
        raise _probe_failure()
    if not timed_out and retry < 0.05:
        raise _probe_failure()
    names, _timed_out = _one_feature_probe(argv, env, retry)
    if names is None:
        raise _probe_failure()
    return names


def _one_feature_probe(
    argv: Sequence[str],
    env: Mapping[str, str],
    timeout: float,
) -> tuple[frozenset[str] | None, bool]:
    """Names, and whether the attempt used the whole timeout."""
    if timeout <= 0:
        return None, False
    try:
        completed = _run_process_group(argv, env, timeout)
    except subprocess.TimeoutExpired:
        return None, True
    except OSError:
        return None, False
    if completed.returncode != 0:
        return None, False
    text = completed.stdout.decode("utf-8", errors="replace")
    return _parse_feature_names(text), False


def _run_process_group(
    argv: Sequence[str],
    env: Mapping[str, str],
    timeout: float,
) -> subprocess.CompletedProcess[bytes]:
    """Run ``argv`` in its own process group and kill that group on timeout.

    ``subprocess.run(timeout=...)`` kills only the direct child. A
    ``node`` wrapper's grandchild would keep running.
    """
    try:
        proc = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=dict(env),
            start_new_session=True,
        )
    except OSError:
        raise
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_then_kill(proc, grace=0.2)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()
        raise
    code = proc.returncode if proc.returncode is not None else 1
    return subprocess.CompletedProcess(list(argv), code, stdout, stderr)


def _executable_stamp(executable: Sequence[str]) -> tuple[str, int, int]:
    """Path, mtime, and size. A replaced binary gets a new probe."""
    path = executable[0]
    try:
        st = os.stat(path)
    except OSError as exc:
        raise CodexCliIsolationError(
            "refusing to start codex exec: the executable could not be "
            "statted, so its feature list cannot be trusted. The CLI "
            "was not started, and the call is not retried.",
            invoked=False,
        ) from exc
    return (path, st.st_mtime_ns, st.st_size)


def _parse_feature_names(text: str) -> frozenset[str] | None:
    """First column of ``codex features list``.

    None when the text is not that table.

    Each data row ends with ``true`` or ``false``. The stage column can
    be two words (``under development``), so only the name and the
    boolean are required.
    """
    names: list[str] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[-1] not in {"true", "false"}:
            continue
        name = parts[0]
        if _FEATURE_NAME.fullmatch(name) is None:
            continue
        names.append(name)
    if len(names) < 8:
        return None
    return frozenset(names)


def _child_path(executable: Path) -> str:
    """Allowlisted PATH that can still launch an nvm ``node`` wrapper.

    The caller's PATH is not read into the result. ``shutil.which`` is
    used only to locate a shebang interpreter such as ``node``, and only
    that interpreter's directory is kept.
    """
    if not executable.is_absolute():
        raise CodexCliDisabled(
            "executable must be absolute before the child PATH is built"
        )
    ordered: list[str] = []
    _append_path_dir(ordered, executable.parent)
    try:
        resolved = executable.resolve(strict=False)
    except OSError as exc:
        raise CodexCliDisabled(
            "codex executable path could not be resolved"
        ) from exc
    if resolved.parent != executable.parent:
        _append_path_dir(ordered, resolved.parent)
    script = resolved if resolved.is_file() else executable
    interpreter = _interpreter_directory(
        script, beside=(executable.parent, resolved.parent)
    )
    if interpreter is not None:
        _append_path_dir(ordered, interpreter)
    for system in _SYSTEM_PATH:
        _append_path_dir(ordered, Path(system))
    return ":".join(ordered)


def _append_path_dir(ordered: list[str], directory: Path) -> None:
    text = str(directory)
    if text == "" or any(sep in text for sep in (":", "\n", "\r", "\x00")):
        raise CodexCliDisabled(
            "refusing a PATH entry that contains a separator"
        )
    if text not in ordered:
        ordered.append(text)


def _interpreter_directory(
    script: Path, beside: tuple[Path, ...]
) -> Path | None:
    """Directory of the program named by ``script``'s shebang.

    ``#!/usr/bin/env node`` looks beside the wrapper and its resolved
    target first, then asks the caller's PATH for ``node`` without
    copying that PATH.
    """
    program = _shebang_program(script)
    if program is None:
        return None
    if program.is_absolute():
        if program.is_file():
            return program.parent
        return None
    name = program.name
    if name != str(program) or name in {"", ".", ".."}:
        return None
    for directory in beside:
        candidate = directory / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.parent
    found = shutil.which(name)
    if found is None:
        return None
    return Path(found).parent


def _shebang_program(path: Path) -> Path | None:
    try:
        with path.open("rb") as handle:
            first = handle.readline(256)
    except OSError:
        return None
    if not first.startswith(b"#!"):
        return None
    parts = first[2:].decode("utf-8", errors="replace").strip().split()
    if not parts:
        return None
    if Path(parts[0]).name == "env":
        for arg in parts[1:]:
            if arg == "--" or arg.startswith("-"):
                continue
            return Path(arg)
        return None
    return Path(parts[0])


class CodexCliProcessAdapter:
    """Spawn one isolated ``codex exec`` per ``run`` call."""

    def __init__(self, settings: CodexCliSettings) -> None:
        self._settings = settings
        self._codex_home = require_codex_home(settings.codex_home)
        _reject_model(settings.model)
        _command_tuple(settings.executable)
        _validate_limits(settings)
        # (path, mtime_ns, size) of the executable the cache was probed for.
        self._feature_stamp: tuple[str, int, int] | None = None
        self._feature_names: frozenset[str] | None = None

    def _features_for_call(self, deadline: float | None) -> frozenset[str]:
        """Probe once per executable stamp. Later calls reuse the names.

        The stamp is path, mtime, and size, so a replaced binary is
        probed again and an unchanged one is not. The probe shares
        ``deadline`` with the exec that follows it.
        """
        stamp = _executable_stamp(self._settings.executable)
        if self._feature_stamp == stamp and self._feature_names is not None:
            return self._feature_names
        names = recognized_feature_names(
            self._settings.executable, deadline=deadline
        )
        self._feature_stamp = stamp
        self._feature_names = names
        return names

    def run(self, prompt: str) -> CodexCliResponse:
        """Run one stateless CLI process and return its final message."""
        if not isinstance(prompt, str) or prompt == "":
            raise CodexCliDisabled("prompt must be a non-empty string")
        payload = prompt.encode("utf-8")
        if len(payload) > _MAX_PROMPT_BYTES:
            raise CodexCliDisabled(
                f"prompt is {len(payload)} bytes; "
                f"the limit is {_MAX_PROMPT_BYTES}"
            )
        reject_pinning_execution_policy(self._codex_home)
        limit = self._settings.wall_timeout_seconds
        deadline = None if limit is None else time.monotonic() + limit
        recognized = self._features_for_call(deadline)
        exec_timeout = limit
        if deadline is not None:
            exec_timeout = deadline - time.monotonic()
            if exec_timeout <= 0:
                raise CodexCliTimeoutError(
                    "codex exec was not started because the per-call "
                    "deadline elapsed during the feature probe",
                    invoked=False,
                )
        argv = build_codex_exec_argv(
            self._settings.executable,
            self._settings.model,
            recognized_features=recognized,
        )
        synthetic: tempfile.TemporaryDirectory[str] | None = None
        work: tempfile.TemporaryDirectory[str] | None = None
        try:
            temp_parent = _temp_parent()
            synthetic = tempfile.TemporaryDirectory(
                prefix="llm-nomic-codex-home-", dir=temp_parent
            )
            work = tempfile.TemporaryDirectory(
                prefix="llm-nomic-codex-wd-", dir=temp_parent
            )
            synthetic_home = Path(synthetic.name)
            work_dir = Path(work.name)
            _reject_work_dir(synthetic_home)
            _reject_work_dir(work_dir)
            (synthetic_home / "tmp").mkdir()
            env = build_child_env(
                synthetic_home, self._codex_home, Path(argv[0])
            )
            captured = _run_process(
                argv,
                prompt=payload,
                cwd=work_dir,
                env=env,
                wall_timeout_seconds=exec_timeout,
                stdout_byte_cap=self._settings.stdout_byte_cap,
                stderr_byte_cap=self._settings.stderr_byte_cap,
                terminate_grace_seconds=self._settings.terminate_grace_seconds,
            )
            return _interpret(captured)
        finally:
            if work is not None:
                work.cleanup()
            if synthetic is not None:
                synthetic.cleanup()


def _command_tuple(executable: Sequence[str]) -> tuple[str, ...]:
    if isinstance(executable, (str, bytes)):
        raise CodexCliDisabled(
            "executable must be an argument vector, not a shell string"
        )
    command = tuple(executable)
    if not command or any(part == "" for part in command):
        raise CodexCliDisabled(
            "executable must be a non-empty argument vector"
        )
    if not Path(command[0]).is_absolute():
        raise CodexCliDisabled(
            "executable[0] must be an absolute path so the allowlisted "
            "child PATH cannot resolve a different binary"
        )
    return command


def _reject_model(model: str) -> None:
    if (
        not isinstance(model, str)
        or model == ""
        or model != model.strip()
        or any(char.isspace() for char in model)
        or model.startswith("-")
        or "=" in model
    ):
        raise CodexCliDisabled(
            "model must be a plain model id, not a flag or assignment"
        )


def _validate_limits(settings: CodexCliSettings) -> None:
    timeout = settings.wall_timeout_seconds
    if timeout is not None and timeout <= 0:
        raise CodexCliDisabled(
            "wall_timeout_seconds must be positive or unset"
        )
    if settings.stdout_byte_cap <= 0 or settings.stderr_byte_cap <= 0:
        raise CodexCliDisabled("stdout and stderr byte caps must be positive")
    if settings.terminate_grace_seconds <= 0:
        raise CodexCliDisabled("terminate_grace_seconds must be positive")


def require_codex_home(path: Path, *, must_exist: bool = True) -> Path:
    """Return the dedicated login directory without opening anything in it.

    ``must_exist`` is false for a dry run, which may print a home that
    has not been created yet. A dry run still refuses the real home
    directory, ``~/.codex``, and a directory inside this repository.
    """
    try:
        resolved = path.expanduser().resolve()
    except OSError as exc:
        raise CodexCliAuthError(
            "CODEX_HOME could not be resolved. Sign in with "
            "`codex login` in a dedicated directory on the VM.",
            invoked=False,
        ) from exc
    home = Path.home().resolve()
    default_codex = (home / ".codex").resolve()
    if (
        resolved == home
        or resolved == default_codex
        or _is_relative_to(resolved, default_codex)
    ):
        raise CodexCliDisabled(
            "refusing the real home directory and ~/.codex. Point the "
            "adapter at a dedicated CODEX_HOME created for llm-nomic."
        )
    if _inside_git_checkout(resolved) or _inside_source_repo(resolved):
        raise CodexCliDisabled(
            "refusing a CODEX_HOME inside a git checkout or this repository"
        )
    if resolved.exists() and not resolved.is_dir():
        raise CodexCliDisabled("CODEX_HOME must be a directory")
    if must_exist and not resolved.is_dir():
        raise CodexCliAuthError(
            "CODEX_HOME does not exist. On the VM, create it and run "
            "`codex login` there. The adapter did not create it and "
            "did not read an auth file.",
            invoked=False,
        )
    return resolved


def _temp_parent() -> str:
    """Directory for per-call temps, read at call time.

    ``tempfile.gettempdir`` caches the first value it sees, so a later
    ``TMPDIR`` would be ignored. An empty temp inside a checkout is
    still refused.
    """
    override = os.environ.get("TMPDIR")
    if override:
        return override
    return tempfile.gettempdir()


def _reject_work_dir(path: Path) -> None:
    resolved = path.resolve()
    if _inside_git_checkout(resolved) or _inside_source_repo(resolved):
        raise CodexCliDisabled(
            "refusing to run codex exec inside a git checkout or this "
            f"repository ({resolved})"
        )


def _inside_git_checkout(path: Path) -> bool:
    for candidate in (path, *path.parents):
        git_dir = candidate / ".git"
        try:
            found = git_dir.exists()
        except OSError:
            found = False
        if found:
            return True
        if candidate == candidate.parent:
            break
    return False


def _inside_source_repo(path: Path) -> bool:
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return path == parent or _is_relative_to(path, parent)
    return False


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _reject_forbidden_argv(argv: Sequence[str]) -> None:
    for argument in argv:
        head = argument.split("=", 1)[0]
        if argument in _FORBIDDEN_ARGV or head in _FORBIDDEN_ARGV:
            raise CodexCliDisabled(
                f"refusing Codex CLI argument {argument!r}. Resume, "
                "yolo, search, trust, and profile switches are not used."
            )


def _run_process(
    argv: Sequence[str],
    *,
    prompt: bytes,
    cwd: Path,
    env: Mapping[str, str],
    wall_timeout_seconds: float | None,
    stdout_byte_cap: int,
    stderr_byte_cap: int,
    terminate_grace_seconds: float,
) -> _Captured:
    try:
        proc = subprocess.Popen(
            list(argv),
            cwd=str(cwd),
            env=dict(env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            bufsize=0,
        )
    except OSError as exc:
        raise CodexCliDisabled(f"failed to spawn codex exec: {exc}") from exc
    writer = threading.Thread(
        target=_write_stdin, args=(proc, prompt), daemon=True
    )
    writer.start()
    stdout_pipe = proc.stdout
    stderr_pipe = proc.stderr
    if stdout_pipe is None or stderr_pipe is None:
        _terminate_then_kill(proc, grace=terminate_grace_seconds)
        writer.join(timeout=1)
        raise CodexCliDisabled("codex exec pipes were not created")
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        pgid = None
    stdout = bytearray()
    stderr = bytearray()
    stdout_fd = stdout_pipe.fileno()
    streams: dict[int, tuple[IO[bytes], bytearray, int]] = {
        stdout_fd: (stdout_pipe, stdout, stdout_byte_cap),
        stderr_pipe.fileno(): (stderr_pipe, stderr, stderr_byte_cap),
    }
    # EOF on stdout means this buffer is the whole stream. A timeout
    # while the pipe is still open is not that: the kernel buffer is
    # discarded when the pipe is closed below.
    stdout_complete = False
    for pipe, _buf, _cap in streams.values():
        os.set_blocking(pipe.fileno(), False)
    deadline = (
        None
        if wall_timeout_seconds is None
        else time.monotonic() + wall_timeout_seconds
    )
    timed_out = False
    truncated = False
    try:
        while streams and not truncated:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                wait = min(0.05, remaining)
            else:
                wait = 0.05
            try:
                readable, _, _ = select.select(list(streams), [], [], wait)
            except InterruptedError:
                continue
            for fd in readable:
                pipe, buf, cap = streams[fd]
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                if chunk == b"":
                    if fd == stdout_fd:
                        stdout_complete = True
                    del streams[fd]
                    continue
                room = cap - len(buf)
                if len(chunk) > room:
                    if room > 0:
                        buf.extend(chunk[:room])
                    truncated = True
                    break
                buf.extend(chunk)
        if not timed_out and not truncated and proc.poll() is None:
            wait_left = None
            if deadline is not None:
                wait_left = max(deadline - time.monotonic(), 0.0)
            try:
                proc.wait(timeout=wait_left)
            except subprocess.TimeoutExpired:
                timed_out = True
    finally:
        if timed_out or truncated or proc.poll() is None:
            _terminate_then_kill(
                proc, grace=terminate_grace_seconds, pgid=pgid
            )
        elif pgid is not None:
            _killpg(pgid, signal.SIGKILL)
        stdout_pipe.close()
        stderr_pipe.close()
        writer.join(timeout=1)
    return _Captured(
        exit_code=proc.returncode,
        stdout=bytes(stdout),
        stderr=bytes(stderr),
        timed_out=timed_out,
        truncated=truncated,
        stdout_complete=stdout_complete,
    )


def _write_stdin(proc: subprocess.Popen[bytes], payload: bytes) -> None:
    pipe = proc.stdin
    if pipe is None:
        return
    try:
        pipe.write(payload)
        pipe.close()
    except (BrokenPipeError, OSError):
        try:
            pipe.close()
        except OSError:
            return


def _terminate_then_kill(
    proc: subprocess.Popen[bytes],
    *,
    grace: float,
    pgid: int | None = None,
) -> None:
    if pgid is None:
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            pgid = None
    if pgid is not None:
        _killpg(pgid, signal.SIGTERM)
    if proc.poll() is None:
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
    if pgid is not None:
        _killpg(pgid, signal.SIGKILL)
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired as exc:
        raise CodexCliError(
            "failed to reap the codex exec process group after SIGKILL"
        ) from exc


def _killpg(pgid: int, sig: int) -> None:
    if pgid <= 1:
        return
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return


def _interpret(captured: _Captured) -> CodexCliResponse:
    # A tool item is terminal even when the same process times out,
    # overflows the byte cap, or exits with a rate limit or 5xx.
    # Classifying that outcome first would retry a call that already
    # broke the sandbox. Truncation keeps a prefix, and a tool item in
    # that prefix is still a violation.
    _reject_forbidden_items(captured.stdout)
    if captured.timed_out:
        # Same rule as truncation. A clean prefix is proof only when it
        # is the whole stream. ``_run_process`` sets ``stdout_complete``
        # only after stdout EOF. A deadline that closes the pipe first
        # leaves unread bytes, so the call is not retried.
        if _retained_prefix_proves_no_forbidden_item(
            captured.stdout, tail_unseen=not captured.stdout_complete
        ):
            raise CodexCliTimeoutError(
                "codex exec exceeded the per-call timeout and its "
                "process group was killed"
            )
        raise CodexCliIsolationError(
            "codex exec exceeded the per-call timeout and the retained "
            "stdout prefix does not prove that no command, MCP, or "
            "web-search item occurred. The pipes were not drained, so "
            "unread bytes were discarded. The call is not retried."
        )
    if captured.truncated:
        # The reader keeps a prefix and drops the rest. A command item
        # can sit in that unread tail, or in a line the cap cut in half.
        # ``tail_unseen`` is true for every truncated capture this
        # reader produces, so the proof below does not succeed. The
        # branch stays so a later reader that retains the tail can
        # return the retryable protocol error only when the prefix
        # really is the whole stream.
        if _retained_prefix_proves_no_forbidden_item(
            captured.stdout, tail_unseen=True
        ):
            raise CodexCliProtocolError(
                "codex exec output exceeded the byte cap and was discarded"
            )
        raise CodexCliIsolationError(
            "codex exec output exceeded the byte cap and the retained "
            "prefix does not prove that no command, MCP, or web-search "
            "item occurred. The unread tail was discarded. The call is "
            "not retried."
        )
    # Exit 0 with a finished turn is the answer. Stderr log lines are
    # not classified, so a context-window note or a refresh-token log
    # cannot discard a completed agent_message.
    if captured.exit_code == 0 and _has_completed_agent_turn(captured.stdout):
        return _parse_success(captured.stdout)
    detail = _failure_text(captured.stderr, captured.stdout)
    kind = _classify(detail)
    if captured.exit_code != 0:
        _raise_classified(kind, captured.exit_code)
        raise CodexCliProtocolError(
            f"codex exec exited {captured.exit_code} without a "
            "recognized auth, rate-limit, or server error"
        )
    if kind == "auth":
        raise CodexCliAuthError(
            "codex exec reported a missing or expired login. Run "
            "`codex login` in the dedicated CODEX_HOME on the VM."
        )
    if kind == "rate":
        raise CodexCliRateLimitError("codex exec reported a rate limit")
    if kind == "server":
        raise CodexCliServerError("codex exec reported a server error")
    # Exit 0 without turn.completed is not a finished turn. An
    # agent_message by itself used to reach ``_parse_success``, which
    # recorded finish_reason "stop" for a turn the CLI did not complete.
    raise CodexCliProtocolError(
        "codex exec exited 0 without turn.completed and a completed "
        "agent_message. The output was not accepted."
    )


def _has_completed_agent_turn(stdout: bytes) -> bool:
    """True when stdout has ``turn.completed`` and an agent message."""
    try:
        text = stdout.decode("utf-8")
    except UnicodeDecodeError:
        return False
    saw_message = False
    saw_completed = False
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "turn.completed":
            saw_completed = True
        if event.get("type") != "item.completed":
            continue
        item = event.get("item")
        if not isinstance(item, dict) or item.get("type") != "agent_message":
            continue
        if isinstance(item.get("text"), str):
            saw_message = True
    return saw_message and saw_completed


def _failure_text(stderr: bytes, stdout: bytes) -> str:
    stderr_text = stderr.decode("utf-8", errors="replace")
    messages = [stderr_text]
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") in {"error", "turn.failed"}:
            messages.append(_event_message(event))
    return "\n".join(messages).lower()


def _event_message(event: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in ("message", "error"):
        value = event.get(key)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, dict):
            inner = value.get("message")
            if isinstance(inner, str):
                parts.append(inner)
    return " ".join(parts)


def _classify(detail: str) -> str | None:
    if _contains_any(detail, _AUTH_MARKERS) or _has_status(detail, "401"):
        return "auth"
    if _contains_any(detail, _RATE_MARKERS) or _has_status(detail, "429"):
        return "rate"
    if _contains_any(detail, _SERVER_MARKERS) or any(
        _has_status(detail, code) for code in ("500", "502", "503", "504")
    ):
        return "server"
    return None


def _contains_any(detail: str, markers: tuple[str, ...]) -> bool:
    return any(marker in detail for marker in markers)


def _has_status(detail: str, code: str) -> bool:
    padded = f" {detail} "
    return f" {code} " in padded or f" {code}\n" in padded


def _raise_classified(kind: str | None, exit_code: int | None) -> None:
    shown = "unknown" if exit_code is None else str(exit_code)
    if kind == "auth":
        raise CodexCliAuthError(
            "codex exec is not signed in or the login expired "
            f"(exit {shown}). Run `codex login` in the dedicated "
            "CODEX_HOME on the VM. The adapter did not read an auth file."
        )
    if kind == "rate":
        raise CodexCliRateLimitError(
            f"codex exec hit a rate limit (exit {shown}). "
            "The call is retryable."
        )
    if kind == "server":
        raise CodexCliServerError(
            f"codex exec reported a server error (exit {shown}). "
            "The call is retryable."
        )


def _parse_success(stdout: bytes) -> CodexCliResponse:
    # Strict decoding below raises a retryable protocol error before
    # ``_reject_tool_events``. Scan first so a tool item in an earlier
    # line is still terminal when a later byte is not UTF-8.
    _reject_forbidden_items(stdout)
    try:
        text = stdout.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CodexCliProtocolError("codex exec stdout was not utf-8") from exc
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CodexCliProtocolError(
                "codex exec --json stdout was not JSONL"
            ) from exc
        if not isinstance(event, dict):
            raise CodexCliProtocolError(
                "codex exec JSONL event was not an object"
            )
        events.append(event)
    if not events:
        raise CodexCliProtocolError("codex exec --json produced no events")
    _reject_tool_events(events)
    if not any(event.get("type") == "turn.completed" for event in events):
        raise CodexCliProtocolError(
            "codex exec JSONL had no turn.completed event, so the "
            "output was not accepted"
        )
    message = _final_message(events)
    usage = _final_usage(events)
    thread_id = _thread_id(events)
    return CodexCliResponse(
        text=message,
        usage_available=usage[0] is not None and usage[1] is not None,
        input_tokens=usage[0],
        output_tokens=usage[1],
        reasoning_tokens=usage[2],
        cached_input_tokens=usage[3],
        finish_reason="stop",
        thread_id=thread_id,
    )


def _retained_prefix_proves_no_forbidden_item(
    stdout: bytes, *, tail_unseen: bool
) -> bool:
    """True when ``stdout`` is a finished turn and no forbidden item is in it.

    ``tail_unseen`` means bytes after this prefix were dropped. Those
    bytes can hold a command item, so the prefix is not proof. A cut
    last line (no trailing newline) is not proof either: the cap can
    split the forbidden item itself.
    """
    if tail_unseen or stdout == b"" or not stdout.endswith(b"\n"):
        return False
    try:
        text = stdout.decode("utf-8")
    except UnicodeDecodeError:
        return False
    saw_completed = False
    known_without_item = frozenset(
        {
            "thread.started",
            "turn.started",
            "turn.completed",
            "turn.failed",
            "error",
        }
    )
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return False
        if not isinstance(event, dict):
            return False
        if event.get("type") == "turn.completed":
            saw_completed = True
        item = event.get("item")
        if item is None:
            if event.get("type") not in known_without_item:
                return False
            continue
        if not isinstance(item, dict) or not _item_is_allowed(item):
            return False
    return saw_completed


def _item_is_allowed(item: Mapping[str, Any]) -> bool:
    """Model text, reasoning, or the known unrecognized-config diagnostic."""
    if item.get("type") in _ALLOWED_ITEM_TYPES:
        return True
    return _is_benign_config_warning(item)


def _is_benign_config_warning(item: Mapping[str, Any]) -> bool:
    """The CLI's ``item.type == "error"`` for an unknown ``-c`` key.

    Observed from Codex CLI 0.163.0 ``codex exec --json`` (no login, so
    the turn never completed): ``item.completed`` with ``type`` ``error``
    and message ``Codex is ignoring 1 unrecognized configuration
    setting``. ``collect_warning`` in
    ``codex-rs/exec/src/event_processor_with_jsonl_output.rs`` builds
    that item. A command payload on the same object is not this
    diagnostic.
    """
    if item.get("type") != "error":
        return False
    if _BENIGN_ERROR_FORBIDDEN_FIELDS.intersection(item):
        return False
    message = item.get("message")
    if not isinstance(message, str) or message == "":
        return False
    return (
        message.startswith(_CONFIG_WARNING_PREFIX)
        and _CONFIG_WARNING_MARK in message
    )


def _reject_forbidden_items(stdout: bytes) -> None:
    """Stop if any stdout line is a forbidden tool item.

    Lines that are not JSON, and JSON values that are not objects, are
    skipped so a later tool item is still seen. Invalid UTF-8 is
    replaced, not ignored. A byte cap can cut the last line inside a
    multi-byte character, and a strict decode would skip every earlier
    line, including a tool item, and the call would be retried.
    Replacement spoils only that partial line. A config-warning
    ``error`` item is not a command. When no tool item is present, the
    caller still classifies auth and 5xx text.
    """
    text = stdout.decode("utf-8", errors="replace")
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        item = event.get("item")
        if not isinstance(item, dict):
            continue
        if _item_is_allowed(item):
            continue
        item_type = item.get("type")
        shown = item_type if isinstance(item_type, str) else "unknown"
        raise CodexCliIsolationError(
            "codex exec emitted a non-message item "
            f"({shown}). Tools, commands, MCP, and web search "
            "are rejected."
        )


def _reject_tool_events(events: Sequence[Mapping[str, Any]]) -> None:
    known_without_item = frozenset(
        {
            "thread.started",
            "turn.started",
            "turn.completed",
            "turn.failed",
            "error",
        }
    )
    for event in events:
        if event.get("type") in {"error", "turn.failed"}:
            raise CodexCliProtocolError("codex exec reported a failed turn")
        item = event.get("item")
        if item is None:
            if event.get("type") not in known_without_item:
                raise CodexCliIsolationError(
                    "codex exec emitted an unexpected event"
                )
            continue
        if not isinstance(item, dict):
            raise CodexCliIsolationError("codex exec item was not an object")
        if _item_is_allowed(item):
            continue
        item_type = item.get("type")
        shown = item_type if isinstance(item_type, str) else "unknown"
        raise CodexCliIsolationError(
            "codex exec emitted a non-message item "
            f"({shown}). Tools, commands, MCP, and web search "
            "are rejected."
        )


def _final_message(events: Sequence[Mapping[str, Any]]) -> str:
    text: str | None = None
    for event in events:
        if event.get("type") != "item.completed":
            continue
        item = event.get("item")
        if not isinstance(item, dict) or item.get("type") != "agent_message":
            continue
        value = item.get("text")
        if isinstance(value, str):
            text = value
    if text is None:
        raise CodexCliProtocolError(
            "codex exec JSONL had no completed agent_message"
        )
    return text


def _final_usage(
    events: Sequence[Mapping[str, Any]],
) -> tuple[int | None, int | None, int | None, int | None]:
    usage: Mapping[str, Any] | None = None
    for event in events:
        if event.get("type") != "turn.completed":
            continue
        raw = event.get("usage")
        usage = raw if isinstance(raw, dict) else None
    if usage is None:
        return None, None, None, None
    return (
        _token(usage.get("input_tokens")),
        _token(usage.get("output_tokens")),
        _token(usage.get("reasoning_output_tokens")),
        _token(usage.get("cached_input_tokens")),
    )


def _token(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _thread_id(events: Sequence[Mapping[str, Any]]) -> str | None:
    for event in events:
        if event.get("type") != "thread.started":
            continue
        value = event.get("thread_id")
        if isinstance(value, str):
            return value
    return None
