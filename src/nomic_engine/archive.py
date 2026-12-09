"""Versioned, sanitized archive of one game directory.

The game directory stays the only authoritative store. This module
copies an allowlist of files into a zip with ``manifest.json``, checks
checksums, and restores that snapshot into a new directory. It does not
call a model, read ``.env``, or follow symlinks.

    python -m src.nomic_engine.archive export --game-dir games/<name>
    python -m src.nomic_engine.archive verify <archive>
    python -m src.nomic_engine.archive import <archive> --dest <parent>

See docs/ARCHIVE.md for the format.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Literal

import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .constants import (
    CONFIG_FILE,
    GAME_LOG_FILE,
    GAME_STATE_FILE,
    GAME_TRANSCRIPT_FILE,
    INITIAL_RULES_FILE,
    MODEL_LIBRARY_FILE,
    RULES_JSONL_FILE,
    RULES_MD_FILE,
    TOKEN_USAGE_FILE,
)
from .core.rules_manager import RulesManager
from .data_models import (
    GameConfig,
    GameState,
    JudgeType,
    ModelLibrary,
    Proposal,
    ProposalType,
    Rule,
)
from .utils.parsers import parse_rules_md

FORMAT_VERSION: Literal[1] = 1
ARCHIVE_TYPE: Literal["lnomic-game-archive"] = "lnomic-game-archive"
ARCHIVE_SUFFIX = ".lnomic.zip"
MANIFEST_NAME = "manifest.json"
GAME_PREFIX = "game/"
INITIAL_PROPOSAL_ID = 301
MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
MAX_ENTRIES = 500
PROMPTS_REFERENCE = "src/nomic_engine/llm/prompts.py"
PERSONALITIES_DIR = "personalities"

FIXED_FILES: tuple[str, ...] = (
    CONFIG_FILE,
    GAME_STATE_FILE,
    RULES_JSONL_FILE,
    RULES_MD_FILE,
    GAME_TRANSCRIPT_FILE,
    GAME_LOG_FILE,
    TOKEN_USAGE_FILE,
)

_GAME_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MEMORY_SUFFIX = "_MEMORY.md"
_PERSONALITY_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,64}$")
_ENV_VAR_NAME = re.compile(r"^[A-Z][A-Z0-9_]{0,64}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_MOVE_HEADING = re.compile(r"(?m)^## MOVE #(\d+)\b.*$")
_VOTE_RESULT = "**Vote Result:**"
_PASSED_LINE = "**Vote Result:** PASSED"
_JUDGE_YES_LINE = "**Judge Approval:** YES"
_RULE_208_POINTS = "100 (positive) points"

LogStatus = Literal["capped", "failed", "interrupted"]

# Phrases the engine actually writes into game_log.jsonl. The stop
# reason is this evidence phrase, not a rewritten summary.
_LOG_MARKERS: tuple[tuple[LogStatus, str], ...] = (
    ("capped", "Usage budget exceeded"),
    ("interrupted", "Game interrupted by user"),
    ("interrupted", "Game paused by soft interrupt."),
    ("failed", "Error during game execution"),
    ("failed", "Error during turn execution"),
)

_CANARIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private-key",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    ),
    (
        "authorization-bearer",
        re.compile(r"(?i)authorization:\s*bearer\s+\S+"),
    ),
    (
        "openai-key",
        re.compile(
            r"(?<![A-Za-z0-9])" r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{8,}"
        ),
    ),
    (
        "github-token",
        re.compile(r"(?:ghp_|github_pat_)[A-Za-z0-9_]{8,}"),
    ),
    (
        "slack-token",
        re.compile(r"xox[baprs]-[A-Za-z0-9\-]{8,}"),
    ),
    (
        "aws-access-key",
        re.compile(r"AKIA[0-9A-Z]{12,}"),
    ),
    (
        "env-assignment",
        re.compile(
            r"(?im)^[ \t]*(?:export[ \t]+)?"
            r"(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|GOOGLE_API_KEY|"
            r"XAI_API_KEY|AWS_SECRET_ACCESS_KEY|ANTHROPIC_AUTH_TOKEN|"
            r"CODEX_API_KEY|LLM_NOMIC_SECRET)\s*=\s*\S+"
        ),
    ),
)


class ArchiveError(Exception):
    """A game archive cannot be exported, verified, or imported."""


class FileRecord(BaseModel):
    """One allowlisted path, present with a checksum or explicitly missing."""

    model_config = ConfigDict(extra="forbid")

    path: str
    status: Literal["present", "missing"]
    sha256: str | None
    size: int | None
    mtime_utc: str | None

    @model_validator(mode="after")
    def _fields_match_status(self) -> FileRecord:
        if _path_problem(self.path) is not None:
            raise ValueError("unsafe path")
        if (
            self.mtime_utc is not None
            and _UTC.fullmatch(self.mtime_utc) is None
        ):
            raise ValueError("mtime")
        if self.status == "present":
            if self.sha256 is None or _SHA256.fullmatch(self.sha256) is None:
                raise ValueError("sha256")
            if self.size is None or self.size < 0:
                raise ValueError("size")
            return self
        if (
            self.sha256 is not None
            or self.size is not None
            or self.mtime_utc is not None
        ):
            raise ValueError("missing file must not invent metadata")
        return self


class CheckpointRecord(BaseModel):
    """Whether the snapshot is a verified safe boundary."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["resumable", "diagnostic_only"]
    verified: bool
    completed_turn: int | None
    current_move_number: int | None
    current_player: str | None
    reasons: list[str]
    notes: list[str]

    @model_validator(mode="after")
    def _kind_matches_verification(self) -> CheckpointRecord:
        if self.kind == "resumable":
            if (
                not self.verified
                or self.completed_turn is None
                or self.reasons
            ):
                raise ValueError("resumable checkpoint is not verified")
            return self
        if self.verified or self.completed_turn is not None:
            raise ValueError("diagnostic snapshot is not resumable")
        return self


class GameStatusRecord(BaseModel):
    """Outcome derived from game_state or a recognized game-log phrase."""

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "completed",
        "in_progress",
        "capped",
        "failed",
        "interrupted",
        "unknown",
    ]
    stop_reason: str | None
    stop_reason_source: Literal[
        "derived_from_game_state",
        "game_log",
        "missing",
    ]

    @model_validator(mode="after")
    def _source_matches_status(self) -> GameStatusRecord:
        if (self.stop_reason is None) != (
            self.stop_reason_source == "missing"
        ):
            raise ValueError("stop reason source")
        if self.status == "completed":
            if (
                self.stop_reason != "target_score_reached"
                or self.stop_reason_source != "derived_from_game_state"
            ):
                raise ValueError("completed status")
            return self
        if self.status == "in_progress" and self.stop_reason is not None:
            raise ValueError("in-progress game has no recorded stop reason")
        if self.status == "unknown" and self.stop_reason is not None:
            raise ValueError("unknown status")
        if self.status in {"capped", "failed", "interrupted"}:
            allowed = {
                phrase
                for status, phrase in _LOG_MARKERS
                if status == self.status
            }
            if (
                self.stop_reason_source != "game_log"
                or self.stop_reason not in allowed
            ):
                raise ValueError("log status")
        return self


class EngineRecord(BaseModel):
    """Export-time engine identity. Commit and prompt hash may be missing."""

    model_config = ConfigDict(extra="forbid")

    commit: str | None
    commit_source: Literal["git", "missing"]
    version: str | None
    version_source: Literal["missing"]
    prompts_reference: str
    prompts_sha256: str | None
    prompts_source: Literal["present", "missing"]

    @model_validator(mode="after")
    def _sources(self) -> EngineRecord:
        if self.version is not None or self.version_source != "missing":
            raise ValueError("engine version is not published")
        if self.commit_source == "git":
            if self.commit is None or _COMMIT.fullmatch(self.commit) is None:
                raise ValueError("commit")
        elif self.commit is not None:
            raise ValueError("missing commit")
        if self.prompts_reference != PROMPTS_REFERENCE:
            raise ValueError("prompts reference")
        return _check_hash(self.prompts_sha256, self.prompts_source, self)


class ContentReference(BaseModel):
    """A repo-relative file observed at export time."""

    model_config = ConfigDict(extra="forbid")

    reference: str
    sha256: str | None
    source: Literal["present", "missing"]

    @model_validator(mode="after")
    def _sources(self) -> ContentReference:
        if _path_problem(self.reference) is not None:
            raise ValueError("reference")
        return _check_hash(self.sha256, self.source, self)


class RulesetRecord(ContentReference):
    """Initial ruleset reference plus the rule ids actually stored."""

    rules_in_force: list[str] | None


class PersonalityRecord(ContentReference):
    """Personality file hash. The name is the safe lowercase identifier."""

    name: str

    @model_validator(mode="after")
    def _name(self) -> PersonalityRecord:
        if _PERSONALITY_NAME.fullmatch(self.name) is None:
            raise ValueError("personality name")
        expected = f"{PERSONALITIES_DIR}/{self.name}.md"
        if self.reference != expected:
            raise ValueError("personality reference")
        return self


class ParticipantRecord(BaseModel):
    """One player or the judge, taken from config.yml."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["player", "judge"]
    name: str
    model_id: str | None
    personality: str | None
    provider: str | None
    api_model_id: str | None
    identifier_source: Literal["config", "model_library", "missing", "human"]


class ArchiveManifest(BaseModel):
    """manifest.json. Extra keys are rejected."""

    model_config = ConfigDict(extra="forbid")

    format_version: Literal[1]
    archive_type: Literal["lnomic-game-archive"]
    game_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    revision: str = Field(pattern=r"^[0-9a-f]{16}$")
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    exported_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    engine: EngineRecord
    ruleset: RulesetRecord
    model_library: ContentReference
    participants: list[ParticipantRecord]
    personalities: list[PersonalityRecord]
    settings: GameConfig | None
    checkpoint: CheckpointRecord
    status: GameStatusRecord
    files: list[FileRecord]

    @model_validator(mode="after")
    def _identity(self) -> ArchiveManifest:
        if self.content_sha256[:16] != self.revision:
            raise ValueError("revision does not match content_sha256")
        paths = [record.path for record in self.files]
        if len(paths) != len(set(paths)):
            raise ValueError("duplicate inventory path")
        return self


def _check_hash[T](digest: str | None, source: str, value: T) -> T:
    if source == "present":
        if digest is None or _SHA256.fullmatch(digest) is None:
            raise ValueError("sha256")
        return value
    if digest is not None:
        raise ValueError("missing hash")
    return value


def _path_problem(name: str) -> str | None:
    """Return why *name* is unsafe inside an archive, or None."""
    if name == "":
        return "empty path"
    if "\x00" in name or "\\" in name or ":" in name:
        return "illegal character in path"
    if name.startswith("/"):
        return "absolute path"
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return "path traversal"
    return None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _format_utc(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _read_no_follow(path: Path, label: str) -> bytes:
    """Read a regular file. Refuse symlinks and oversized files."""
    if path.is_symlink():
        raise ArchiveError(f"refusing symlink: {label}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ArchiveError(f"refusing symlink: {label}") from exc
        raise ArchiveError(f"cannot read {label}") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ArchiveError(f"not a regular file: {label}")
        if info.st_size > MAX_FILE_BYTES:
            raise ArchiveError(f"file exceeds size limit: {label}")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            data = handle.read(MAX_FILE_BYTES + 1)
    finally:
        if descriptor != -1:
            os.close(descriptor)
    if len(data) > MAX_FILE_BYTES:
        raise ArchiveError(f"file exceeds size limit: {label}")
    return data


def _scan_text(label: str, data: bytes) -> None:
    text = data.decode("utf-8", errors="replace")
    for name, pattern in _CANARIES:
        if pattern.search(text):
            raise ArchiveError(f"secret canary matched in {label} ({name})")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _repo_file_sha256(relative: str) -> str | None:
    if _path_problem(relative) is not None:
        return None
    root = _repo_root()
    path = root.joinpath(*relative.split("/"))
    if path.is_symlink() or not path.is_file():
        return None
    resolved = path.resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        return None
    try:
        data = _read_no_follow(path, relative)
    except ArchiveError:
        return None
    return _sha256(data)


def _reference(relative: str) -> ContentReference:
    digest = _repo_file_sha256(relative)
    if digest is None:
        return ContentReference(
            reference=relative,
            sha256=None,
            source="missing",
        )
    return ContentReference(
        reference=relative,
        sha256=digest,
        source="present",
    )


def _engine_commit(root: Path) -> str | None:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    sha = completed.stdout.strip()
    if _COMMIT.fullmatch(sha) is None:
        return None
    return sha


def _engine_record() -> EngineRecord:
    commit = _engine_commit(_repo_root())
    prompts = _repo_file_sha256(PROMPTS_REFERENCE)
    return EngineRecord(
        commit=commit,
        commit_source="git" if commit is not None else "missing",
        version=None,
        version_source="missing",
        prompts_reference=PROMPTS_REFERENCE,
        prompts_sha256=prompts,
        prompts_source="present" if prompts is not None else "missing",
    )


def _is_memory_path(path: str) -> bool:
    """True for a memory file that can be stored under game/memories/.

    Player names may contain Unicode, apostrophes, and slashes. The
    engine writes those as ``memories/<name>_MEMORY.md``. The archive
    path must stay under that directory and must not be absolute or
    contain ``..``, a backslash, or a colon.
    """
    prefix = f"{GAME_PREFIX}memories/"
    if not path.startswith(prefix) or _path_problem(path) is not None:
        return False
    leaf = path[len(prefix) :].rsplit("/", 1)[-1]
    return leaf.endswith(_MEMORY_SUFFIX)


def _is_snapshot_path(path: str) -> bool:
    prefix = f"{GAME_PREFIX}snapshots/"
    if not path.startswith(prefix):
        return False
    parts = path[len(prefix) :].split("/")
    if not parts or len(parts) > 4:
        return False
    return all(_SAFE_COMPONENT.fullmatch(part) for part in parts)


def _is_allowlisted(path: str) -> bool:
    fixed = {f"{GAME_PREFIX}{name}" for name in FIXED_FILES}
    return path in fixed or _is_memory_path(path) or _is_snapshot_path(path)


def _keep_env_name(value: object) -> bool:
    if value is None:
        return True
    return (
        isinstance(value, str) and _ENV_VAR_NAME.fullmatch(value) is not None
    )


def _sanitize(value: object) -> object:
    """Drop env-var values that are not plain variable names."""
    if isinstance(value, dict):
        cleaned: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                return None
            if key == "env_key_name" and not _keep_env_name(item):
                cleaned[key] = None
            else:
                cleaned[key] = _sanitize(item)
        return cleaned
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return None


def _settings_from_bytes(data: bytes | None) -> GameConfig | None:
    if data is None:
        return None
    try:
        text = data.decode("utf-8")
        loaded: object = yaml.safe_load(text)
    except (UnicodeDecodeError, yaml.YAMLError):
        return None
    sanitized = _sanitize(loaded)
    if not isinstance(sanitized, dict):
        return None
    try:
        return GameConfig.model_validate(sanitized)
    except pydantic.ValidationError:
        return None


def _state_from_bytes(data: bytes | None) -> GameState | None:
    if data is None:
        return None
    try:
        text = data.decode("utf-8")
        loaded: object = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(loaded, dict):
        return None
    try:
        return GameState.model_validate(loaded)
    except pydantic.ValidationError:
        return None


def _rules_from_bytes(data: bytes | None) -> list[Rule] | None:
    if data is None:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    rules: list[Rule] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            loaded: object = json.loads(line)
            rules.append(Rule.model_validate(loaded))
        except (json.JSONDecodeError, pydantic.ValidationError):
            return None
    return rules


def _rendered_rules_md(rules: list[Rule]) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / RULES_MD_FILE
        RulesManager(rules=rules).render_to_markdown(path)
        return path.read_bytes()


def _victory(state: GameState) -> bool:
    target = state.target_score
    if target is None:
        return False
    return any(score >= target for score in state.scores.values())


def _transcript_text(data: bytes | None) -> tuple[str | None, bool]:
    """Return decoded text and whether the bytes were not valid UTF-8."""
    if data is None:
        return None, False
    try:
        return data.decode("utf-8"), False
    except UnicodeDecodeError:
        return None, True


def _resolved_moves(text: str) -> set[int]:
    """Move numbers whose transcript section includes a vote result.

    Withdrawn and illegal entries have headings but no vote result.
    Those are residue from a turn the engine did not save as a new
    boundary, so they are not treated as resolved.
    """
    found: set[int] = set()
    for match in _MOVE_HEADING.finditer(text):
        line = match.group(0)
        if "(Withdrawn Proposal)" in line:
            continue
        start = match.end()
        next_match = _MOVE_HEADING.search(text, start)
        end = next_match.start() if next_match is not None else len(text)
        section = text[start:end]
        if _VOTE_RESULT in section:
            found.add(int(match.group(1)))
    return found


def _usage_moves(data: bytes) -> list[int] | None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    moves: list[int] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            loaded: object = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(loaded, dict):
            return None
        move = loaded.get("move_number")
        if isinstance(move, bool) or not isinstance(move, int):
            return None
        moves.append(move)
    return moves


def _omitted_personality_count(config: GameConfig) -> int:
    omitted = 0
    for player in config.players:
        if _PERSONALITY_NAME.fullmatch(player.personality.lower()) is None:
            omitted += 1
    return omitted


def _labeled(stripped: str, label: str) -> str | None:
    prefix = f"**{label}:**"
    if not stripped.startswith(prefix):
        return None
    return stripped[len(prefix) :].strip()


def _new_text_line(line: str) -> str | None:
    marker = "**New Text:**"
    stripped = line.lstrip()
    if not stripped.startswith(marker):
        return None
    rest = stripped[len(marker) :]
    if rest.startswith(" "):
        rest = rest[1:]
    return rest


def _proposal_from_fields(
    move: int,
    proposal_id: str | None,
    type_name: str | None,
    target: str | None,
    new_text: str | None,
) -> Proposal | None:
    if proposal_id is None or proposal_id == "" or type_name is None:
        return None
    try:
        proposal_type = ProposalType(type_name)
    except ValueError:
        return None
    target_rule_id = target if target else None
    if proposal_type == ProposalType.ADD:
        if new_text is None:
            return None
        target_rule_id = None
    elif proposal_type == ProposalType.AMEND:
        if target_rule_id is None or new_text is None:
            return None
    elif proposal_type in (ProposalType.REPEAL, ProposalType.TRANSMUTE):
        if target_rule_id is None:
            return None
    return Proposal(
        proposer_name="archive-replay",
        move_number=move,
        type=proposal_type,
        proposal_id=proposal_id,
        target_rule_id=target_rule_id,
        new_text=new_text,
        rationale=None,
        private_thoughts=None,
    )


def _proposal_from_section(move: int, lines: list[str]) -> Proposal | None:
    """Parse the proposal that was applied, ignoring an original draft."""
    mode = "applied"
    proposal_id: str | None = None
    type_name: str | None = None
    target: str | None = None
    new_text: str | None = None
    collecting = False
    parts: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if collecting and mode == "applied":
            ended = line.strip() == "" or line.lstrip().startswith(("**", "#"))
            if not ended:
                parts.append(line)
                index += 1
                continue
            collecting = False
            new_text = "\n".join(parts)
            if line.strip() == "":
                index += 1
                continue
        stripped = line.strip()
        if stripped == "**Original Submission**":
            mode = "original"
            index += 1
            continue
        if stripped == "**Revised Submission**":
            mode = "applied"
            type_name = None
            target = None
            new_text = None
            collecting = False
            parts = []
            index += 1
            continue
        if mode == "applied":
            parsed_type = _labeled(stripped, "Type")
            parsed_target = _labeled(stripped, "Target Rule ID")
            parsed_text = _new_text_line(line)
            parsed_id = _labeled(stripped, "Proposal ID")
            if parsed_id is not None:
                proposal_id = parsed_id
            elif parsed_type is not None:
                type_name = parsed_type
            elif parsed_target is not None:
                target = parsed_target
            elif parsed_text is not None:
                parts = [parsed_text]
                collecting = True
        else:
            parsed_id = _labeled(stripped, "Proposal ID")
            if parsed_id is not None:
                proposal_id = parsed_id
        index += 1
    if collecting:
        new_text = "\n".join(parts)
    return _proposal_from_fields(
        move, proposal_id, type_name, target, new_text
    )


def _approved_rule_changes(transcript: str) -> list[Proposal] | None:
    """Rule changes the transcript shows as passed and judge-approved.

    Returns None when a passed, approved section cannot be parsed or the
    move order is not a single forward sequence. Failed votes, vetoes,
    withdrawals, and illegal proposals are not rule changes.
    """
    matches = list(_MOVE_HEADING.finditer(transcript))
    changes: list[Proposal] = []
    seen: set[int] = set()
    last_move = 0
    for index, match in enumerate(matches):
        heading = match.group(0)
        if "(Withdrawn Proposal)" in heading:
            continue
        start = match.end()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(transcript)
        )
        lines = transcript[start:end].splitlines()
        passed = any(line.strip() == _PASSED_LINE for line in lines)
        approved = any(line.strip() == _JUDGE_YES_LINE for line in lines)
        if not passed or not approved:
            continue
        move = int(match.group(1))
        if move in seen or move <= last_move:
            return None
        proposal = _proposal_from_section(move, lines)
        if proposal is None:
            return None
        seen.add(move)
        last_move = move
        changes.append(proposal)
    return changes


def _baseline_rules(config: GameConfig) -> list[Rule] | None:
    """Initial rules, with game creation's rule 208 substitution."""
    path = _repo_root() / INITIAL_RULES_FILE
    if path.is_symlink() or not path.is_file():
        return None
    try:
        parsed = parse_rules_md(path)
    except (OSError, ValueError):
        return None
    target = config.target_score
    if target is None or target == 100:
        return parsed
    adjusted: list[Rule] = []
    for rule in parsed:
        if rule.rule_id != "208":
            adjusted.append(rule)
            continue
        adjusted.append(
            Rule(
                rule_id=rule.rule_id,
                text=rule.text.replace(
                    _RULE_208_POINTS,
                    f"{target} (positive) points",
                ),
                status=rule.status,
            )
        )
    return adjusted


def _replayed_rules(
    baseline: list[Rule], transcript: str | None
) -> list[Rule] | None:
    """Apply transcript rule changes to a copy of the initial ruleset.

    A missing transcript can only be checked against the initial ruleset.
    That still catches a repeal saved before the transcript and state,
    which is the crash window this replay exists for.
    """
    if transcript:
        changes = _approved_rule_changes(transcript)
        if changes is None:
            return None
    else:
        changes = []
    manager = RulesManager(rules=list(baseline))
    try:
        for proposal in changes:
            manager.apply_proposal(proposal)
    except ValueError:
        return None
    return manager.rules


def _rules_boundary_problem(
    config: GameConfig,
    rules: list[Rule],
    transcript: str | None,
) -> str | None:
    """Return why rules.jsonl is not a saved boundary, or None.

    REPEAL removes a rule and does not add the proposal id, so the
    numeric-id check cannot see a rules file saved before game_state.
    Replaying the transcript onto the initial ruleset can.
    """
    baseline = _baseline_rules(config)
    if baseline is None:
        return (
            "initial ruleset is unavailable, so rules.jsonl was not "
            "verified against a saved boundary"
        )
    expected = _replayed_rules(baseline, transcript)
    if expected is None:
        return (
            "transcript rule changes could not be replayed, so a repeal "
            "saved ahead of game_state cannot be ruled out"
        )
    if expected != rules:
        return (
            "rules.jsonl does not match the initial ruleset replayed "
            "through the transcript; a repeal or other rule change was "
            "saved ahead of game_state"
        )
    return None


def _classify(contents: Mapping[str, bytes]) -> CheckpointRecord:
    """Decide resumable versus diagnostic-only from archived bytes.

    A resumable checkpoint is config, game_state, and rules.jsonl that
    validate and agree: proposal rule ids are below next_proposal_id,
    rules.jsonl matches the initial ruleset plus transcript replay,
    rules.md matches a fresh render when it is present, and the
    transcript does not show a resolved turn that game_state never
    saved. Anything else is diagnostic-only. Notes record residue that
    does not by itself make the saved boundary unsafe. Replay reads the
    repository initial ruleset; without that file the snapshot is not
    claimed resumable.
    """
    reasons: list[str] = []
    notes: list[str] = []
    config_bytes = contents.get(f"{GAME_PREFIX}{CONFIG_FILE}")
    state_bytes = contents.get(f"{GAME_PREFIX}{GAME_STATE_FILE}")
    rules_bytes = contents.get(f"{GAME_PREFIX}{RULES_JSONL_FILE}")
    config = _settings_from_bytes(config_bytes)
    state = _state_from_bytes(state_bytes)
    rules = _rules_from_bytes(rules_bytes)
    if config is None:
        reasons.append("config.yml is missing or invalid")
    if state is None:
        reasons.append("game_state.json is missing or invalid")
    if rules is None:
        reasons.append("rules.jsonl is missing or invalid")

    current_move = state.move_number if state is not None else None
    current_player = state.current_player_name if state is not None else None
    victory = state is not None and _victory(state)

    if state is not None and state.move_number < 1:
        reasons.append("game_state.move_number is below 1")
    if state is not None and state.next_proposal_id < INITIAL_PROPOSAL_ID:
        reasons.append("game_state.next_proposal_id is below 301")
    if state is not None and rules is not None:
        for rule in rules:
            if not rule.rule_id.isdigit():
                continue
            numeric = int(rule.rule_id)
            if (
                numeric >= INITIAL_PROPOSAL_ID
                and numeric >= state.next_proposal_id
            ):
                reasons.append(
                    f"rule {rule.rule_id} is not below next_proposal_id "
                    f"{state.next_proposal_id}; rules.jsonl is ahead of "
                    "game_state"
                )

    rules_md = contents.get(f"{GAME_PREFIX}{RULES_MD_FILE}")
    if rules is not None and rules_md is not None:
        if rules_md != _rendered_rules_md(rules):
            reasons.append("rules.md does not match a render of rules.jsonl")
    elif rules is not None:
        notes.append("rules.md is missing; resume uses rules.jsonl")

    transcript, transcript_bad = _transcript_text(
        contents.get(f"{GAME_PREFIX}{GAME_TRANSCRIPT_FILE}")
    )
    if transcript_bad:
        notes.append("game_transcript.md is not valid UTF-8")
    resolved: set[int] = set()
    if transcript is not None and state is not None and not victory:
        resolved = _resolved_moves(transcript)
        for move in sorted(resolved):
            if move == state.move_number:
                reasons.append(
                    f"transcript resolves MOVE #{move} but "
                    f"game_state.move_number is still {state.move_number} "
                    "and the game is not complete"
                )
            elif move > state.move_number:
                reasons.append(
                    f"transcript resolves MOVE #{move} which is ahead of "
                    f"game_state.move_number {state.move_number}"
                )
        if state.move_number not in resolved and any(
            int(match.group(1)) == state.move_number
            for match in _MOVE_HEADING.finditer(transcript)
        ):
            notes.append(
                "transcript records an entry for the current move "
                "without a saved resolution"
            )

    if config is not None and rules is not None:
        boundary = _rules_boundary_problem(config, rules, transcript)
        if boundary is not None:
            reasons.append(boundary)

    usage = contents.get(f"{GAME_PREFIX}{TOKEN_USAGE_FILE}")
    if usage is not None and state is not None:
        moves = _usage_moves(usage)
        if moves is None:
            notes.append("token_usage.jsonl is not valid JSONL")
        elif state.move_number in moves:
            notes.append(
                "token_usage.jsonl records calls for the current move; "
                "authoritative state is the last saved boundary"
            )

    if config is not None:
        omitted = _omitted_personality_count(config)
        if omitted == 1:
            notes.append(
                "omitted 1 personality name that is not a safe identifier"
            )
        elif omitted > 1:
            notes.append(
                f"omitted {omitted} personality names that are not "
                "safe identifiers"
            )

    if reasons or state is None:
        return CheckpointRecord(
            kind="diagnostic_only",
            verified=False,
            completed_turn=None,
            current_move_number=current_move,
            current_player=current_player,
            reasons=reasons,
            notes=notes,
        )
    completed = state.move_number if victory else state.move_number - 1
    return CheckpointRecord(
        kind="resumable",
        verified=True,
        completed_turn=completed,
        current_move_number=state.move_number,
        current_player=state.current_player_name,
        reasons=[],
        notes=notes,
    )


def _last_log_phrase(data: bytes) -> tuple[LogStatus, str] | None:
    text = data.decode("utf-8", errors="replace")
    found: tuple[int, LogStatus, str] | None = None
    for status, phrase in _LOG_MARKERS:
        start = 0
        while True:
            index = text.find(phrase, start)
            if index < 0:
                break
            if found is None or index >= found[0]:
                found = (index, status, phrase)
            start = index + len(phrase)
    if found is None:
        return None
    return found[1], found[2]


def _status_record(
    contents: Mapping[str, bytes],
) -> GameStatusRecord:
    state = _state_from_bytes(contents.get(f"{GAME_PREFIX}{GAME_STATE_FILE}"))
    if state is not None and _victory(state):
        return GameStatusRecord(
            status="completed",
            stop_reason="target_score_reached",
            stop_reason_source="derived_from_game_state",
        )
    log_bytes = contents.get(f"{GAME_PREFIX}{GAME_LOG_FILE}")
    phrase = None if log_bytes is None else _last_log_phrase(log_bytes)
    if phrase is not None:
        status, reason = phrase
        return GameStatusRecord(
            status=status,
            stop_reason=reason,
            stop_reason_source="game_log",
        )
    if state is None:
        return GameStatusRecord(
            status="unknown",
            stop_reason=None,
            stop_reason_source="missing",
        )
    return GameStatusRecord(
        status="in_progress",
        stop_reason=None,
        stop_reason_source="missing",
    )


def _library_by_id() -> dict[str, tuple[str, str]]:
    digest_path = _repo_root() / MODEL_LIBRARY_FILE
    if digest_path.is_symlink() or not digest_path.is_file():
        return {}
    try:
        text = _read_no_follow(digest_path, MODEL_LIBRARY_FILE).decode("utf-8")
        loaded: object = yaml.safe_load(text)
        library = ModelLibrary.model_validate(loaded)
    except (
        UnicodeDecodeError,
        yaml.YAMLError,
        pydantic.ValidationError,
        ArchiveError,
    ):
        return {}
    return {
        model.id: (model.provider, model.api_model_id)
        for model in library.models
    }


def _participants(config: GameConfig | None) -> list[ParticipantRecord]:
    if config is None:
        return []
    library = _library_by_id()
    records: list[ParticipantRecord] = []
    for player in config.players:
        if player.model_id == "human":
            records.append(
                ParticipantRecord(
                    role="player",
                    name=player.name,
                    model_id=player.model_id,
                    personality=player.personality,
                    provider=None,
                    api_model_id=None,
                    identifier_source="human",
                )
            )
            continue
        looked_up = library.get(player.model_id)
        if looked_up is None:
            records.append(
                ParticipantRecord(
                    role="player",
                    name=player.name,
                    model_id=player.model_id,
                    personality=player.personality,
                    provider=None,
                    api_model_id=None,
                    identifier_source="missing",
                )
            )
            continue
        provider, api_model_id = looked_up
        records.append(
            ParticipantRecord(
                role="player",
                name=player.name,
                model_id=player.model_id,
                personality=player.personality,
                provider=provider,
                api_model_id=api_model_id,
                identifier_source="model_library",
            )
        )
    judge = config.judge_model
    if config.judge_type.value == "human":
        records.append(
            ParticipantRecord(
                role="judge",
                name="Judge",
                model_id=None,
                personality=None,
                provider=None,
                api_model_id=None,
                identifier_source="human",
            )
        )
    elif judge is None:
        records.append(
            ParticipantRecord(
                role="judge",
                name="Judge",
                model_id=None,
                personality=None,
                provider=None,
                api_model_id=None,
                identifier_source="missing",
            )
        )
    else:
        records.append(
            ParticipantRecord(
                role="judge",
                name="Judge",
                model_id=judge.id,
                personality=None,
                provider=judge.provider,
                api_model_id=judge.api_model_id,
                identifier_source="config",
            )
        )
    return records


def _personalities(config: GameConfig | None) -> list[PersonalityRecord]:
    if config is None:
        return []
    names: list[str] = []
    for player in config.players:
        lowered = player.personality.lower()
        if (
            _PERSONALITY_NAME.fullmatch(lowered) is not None
            and lowered not in names
        ):
            names.append(lowered)
    records: list[PersonalityRecord] = []
    for name in sorted(names):
        relative = f"{PERSONALITIES_DIR}/{name}.md"
        digest = _repo_file_sha256(relative)
        records.append(
            PersonalityRecord(
                name=name,
                reference=relative,
                sha256=digest,
                source="present" if digest is not None else "missing",
            )
        )
    return records


def _ruleset(contents: Mapping[str, bytes]) -> RulesetRecord:
    ref = _reference(INITIAL_RULES_FILE)
    rules = _rules_from_bytes(contents.get(f"{GAME_PREFIX}{RULES_JSONL_FILE}"))
    rule_ids = None if rules is None else [rule.rule_id for rule in rules]
    return RulesetRecord(
        reference=ref.reference,
        sha256=ref.sha256,
        source=ref.source,
        rules_in_force=rule_ids,
    )


def _file_record(
    path: str,
    data: bytes | None,
    mtime_utc: str | None,
) -> FileRecord:
    if data is None:
        return FileRecord(
            path=path,
            status="missing",
            sha256=None,
            size=None,
            mtime_utc=None,
        )
    return FileRecord(
        path=path,
        status="present",
        sha256=_sha256(data),
        size=len(data),
        mtime_utc=mtime_utc,
    )


def _inventory(
    contents: Mapping[str, bytes],
    mtimes: Mapping[str, str],
) -> list[FileRecord]:
    for path in contents:
        if not _is_allowlisted(path):
            raise ArchiveError(f"path is not on the archive allowlist: {path}")
    records: list[FileRecord] = []
    for name in FIXED_FILES:
        path = f"{GAME_PREFIX}{name}"
        records.append(
            _file_record(path, contents.get(path), mtimes.get(path))
        )
    extras = sorted(
        path
        for path in contents
        if path.startswith(f"{GAME_PREFIX}memories/")
        or path.startswith(f"{GAME_PREFIX}snapshots/")
    )
    for path in extras:
        data = contents.get(path)
        if data is None:
            continue
        records.append(_file_record(path, data, mtimes.get(path)))
    return records


def _content_sha256(records: list[FileRecord]) -> str:
    lines: list[str] = []
    present = sorted(
        (record for record in records if record.status == "present"),
        key=lambda record: record.path,
    )
    for record in present:
        digest = record.sha256
        if digest is None:
            raise ArchiveError("present file is missing a checksum")
        lines.append(f"{record.path}\t{digest}\n")
    return _sha256("".join(lines).encode("utf-8"))


def _integrity(
    record: FileRecord,
) -> tuple[str, str, str | None, int | None]:
    return (record.path, record.status, record.sha256, record.size)


def _config_rows(
    config: GameConfig | None,
) -> list[tuple[object, ...]]:
    """Participant fields that are stored in config.yml itself."""
    if config is None:
        return []
    rows: list[tuple[object, ...]] = []
    for player in config.players:
        rows.append(
            ("player", player.name, player.model_id, player.personality)
        )
    judge = config.judge_model
    if config.judge_type.value == "human":
        rows.append(("judge", "Judge", None, None, None, None, "human"))
    elif judge is None:
        rows.append(("judge", "Judge", None, None, None, None, "missing"))
    else:
        rows.append(
            (
                "judge",
                "Judge",
                judge.id,
                None,
                judge.provider,
                judge.api_model_id,
                "config",
            )
        )
    return rows


def _manifest_rows(
    records: Sequence[ParticipantRecord],
) -> list[tuple[object, ...]]:
    rows: list[tuple[object, ...]] = []
    for record in records:
        if record.role == "player":
            if record.model_id == "human":
                coherent = (
                    record.identifier_source == "human"
                    and record.provider is None
                    and record.api_model_id is None
                )
            elif record.identifier_source == "missing":
                coherent = (
                    record.provider is None and record.api_model_id is None
                )
            elif record.identifier_source == "model_library":
                coherent = bool(record.provider) and bool(record.api_model_id)
            else:
                coherent = False
            if not coherent:
                raise ArchiveError(
                    "manifest participants do not match config.yml"
                )
            rows.append(
                (
                    record.role,
                    record.name,
                    record.model_id,
                    record.personality,
                )
            )
            continue
        rows.append(
            (
                record.role,
                record.name,
                record.model_id,
                record.personality,
                record.provider,
                record.api_model_id,
                record.identifier_source,
            )
        )
    return rows


def _check_manifest_against_entries(
    manifest: ArchiveManifest,
    entries: Mapping[str, bytes],
) -> None:
    contents = {
        path: data for path, data in entries.items() if path != MANIFEST_NAME
    }
    records = _inventory(contents, {})
    expected_files = [_integrity(record) for record in records]
    actual_files = [_integrity(record) for record in manifest.files]
    if actual_files != expected_files:
        raise ArchiveError("manifest file inventory does not match contents")
    digest = _content_sha256(records)
    if manifest.content_sha256 != digest or manifest.revision != digest[:16]:
        raise ArchiveError("manifest revision does not match file checksums")
    checkpoint = _classify(contents)
    if manifest.checkpoint != checkpoint:
        raise ArchiveError(
            "manifest checkpoint does not match archive contents"
        )
    status = _status_record(contents)
    if manifest.status != status:
        raise ArchiveError("manifest status does not match archive contents")
    settings = _settings_from_bytes(
        contents.get(f"{GAME_PREFIX}{CONFIG_FILE}")
    )
    if manifest.settings != settings:
        raise ArchiveError("manifest settings do not match config.yml")
    ruleset = _ruleset(contents)
    if manifest.ruleset.rules_in_force != ruleset.rules_in_force:
        raise ArchiveError(
            "manifest rules_in_force does not match rules.jsonl"
        )
    if manifest.ruleset.reference != INITIAL_RULES_FILE:
        raise ArchiveError(
            "manifest ruleset reference is not the initial ruleset"
        )
    if manifest.model_library.reference != MODEL_LIBRARY_FILE:
        raise ArchiveError(
            "manifest model library reference is not config/models.yml"
        )
    expected_names = [item.name for item in _personalities(settings)]
    actual_names = [item.name for item in manifest.personalities]
    if actual_names != expected_names:
        raise ArchiveError("manifest personalities do not match config.yml")
    local_library = _reference(MODEL_LIBRARY_FILE)
    if (
        local_library.sha256 is not None
        and local_library.sha256 == manifest.model_library.sha256
    ):
        if manifest.participants != _participants(settings):
            raise ArchiveError("manifest participants do not match config.yml")
        return
    if _manifest_rows(manifest.participants) != _config_rows(settings):
        raise ArchiveError("manifest participants do not match config.yml")


def _require_game_dir(game_dir: Path) -> str:
    if game_dir.is_symlink():
        raise ArchiveError("refusing symlink game directory")
    if not game_dir.is_dir():
        raise ArchiveError("game directory does not exist")
    game_id = game_dir.name
    if _GAME_ID.fullmatch(game_id) is None:
        raise ArchiveError(
            "game directory name is not a safe game id "
            "(letters, digits, dot, underscore, hyphen)"
        )
    return game_id


def _read_source(path: Path, label: str) -> tuple[bytes, str]:
    if path.is_symlink():
        raise ArchiveError(f"refusing symlink: {label}")
    data = _read_no_follow(path, label)
    mtime = _format_utc(path.lstat().st_mtime)
    return data, mtime


def _consider(
    path: Path,
    label: str,
    contents: dict[str, bytes],
    mtimes: dict[str, str],
) -> None:
    if path.is_symlink():
        raise ArchiveError(f"refusing symlink: {label}")
    if not path.exists():
        return
    data, mtime = _read_source(path, label)
    contents[label] = data
    mtimes[label] = mtime


def _memory_archive_relative(name: str) -> str | None:
    """Return ``memories/<name>_MEMORY.md`` when that path is safe."""
    filename = f"{name}{_MEMORY_SUFFIX}"
    if (
        "\x00" in filename
        or "\\" in filename
        or ":" in filename
        or filename.startswith("/")
    ):
        return None
    parts = PurePosixPath(filename).parts
    if not parts or PurePosixPath(filename).is_absolute():
        return None
    if any(part in ("", ".", "..") for part in parts):
        return None
    relative = PurePosixPath("memories", *parts).as_posix()
    archive_path = f"{GAME_PREFIX}{relative}"
    if not _is_memory_path(archive_path):
        return None
    return relative


def _memory_participants(config: GameConfig) -> list[str]:
    names = [
        player.name for player in config.players if player.model_id != "human"
    ]
    if config.judge_type == JudgeType.LLM:
        names.append("Judge")
    return names


def _unsafe_memory_exists(game_dir: Path, name: str) -> bool:
    """True when a participant memory exists but cannot be archived.

    Absolute names are refused without reading a path outside the game.
    A ``..`` name is checked only when the normalized file stays inside
    the game directory.
    """
    filename = f"{name}{_MEMORY_SUFFIX}"
    if "\x00" in filename or filename.startswith("/"):
        return True
    raw = game_dir / "memories" / filename
    game_root = game_dir.resolve()
    try:
        resolved = raw.resolve()
    except OSError:
        return True
    if resolved != game_root and game_root not in resolved.parents:
        return True
    return resolved.exists() or raw.is_symlink()


def _refuse_unsafe_memory(label: str) -> None:
    raise ArchiveError(
        "refusing memory file that cannot be archived safely: " + label
    )


def _dir_contains_memory_file(path: Path) -> bool:
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        current = Path(dirpath)
        for dirname in dirnames:
            child = current / dirname
            if child.is_symlink():
                raise ArchiveError(
                    "refusing symlink: " + child.relative_to(path).as_posix()
                )
        if any(filename.endswith(_MEMORY_SUFFIX) for filename in filenames):
            return True
    return False


def _collect_memories(
    game_dir: Path,
    contents: dict[str, bytes],
    mtimes: dict[str, str],
) -> None:
    memory_dir = game_dir / "memories"
    label = f"{GAME_PREFIX}memories"
    if memory_dir.is_symlink():
        raise ArchiveError(f"refusing symlink: {label}")
    if memory_dir.is_dir():
        for dirpath, dirnames, filenames in os.walk(
            memory_dir, followlinks=False
        ):
            current = Path(dirpath)
            kept: list[str] = []
            for dirname in dirnames:
                child = current / dirname
                relative = child.relative_to(memory_dir).as_posix()
                arc = f"{GAME_PREFIX}memories/{relative}"
                if child.is_symlink():
                    raise ArchiveError(f"refusing symlink: {arc}")
                if _path_problem(arc) is not None:
                    if _dir_contains_memory_file(child):
                        _refuse_unsafe_memory(relative)
                    continue
                kept.append(dirname)
            dirnames[:] = kept
            for filename in sorted(filenames):
                child = current / filename
                relative = child.relative_to(memory_dir).as_posix()
                arc = f"{GAME_PREFIX}memories/{relative}"
                if child.is_symlink():
                    raise ArchiveError(f"refusing symlink: {arc}")
                if not filename.endswith(_MEMORY_SUFFIX):
                    continue
                if not _is_memory_path(arc) or not child.is_file():
                    _refuse_unsafe_memory(relative)
                _consider(child, arc, contents, mtimes)
    config = _settings_from_bytes(contents.get(f"{GAME_PREFIX}{CONFIG_FILE}"))
    if config is None:
        return
    for name in _memory_participants(config):
        archived = _memory_archive_relative(name)
        memory_label = f"{name}{_MEMORY_SUFFIX}"
        if archived is None:
            if _unsafe_memory_exists(game_dir, name):
                _refuse_unsafe_memory(memory_label)
            continue
        archive_path = f"{GAME_PREFIX}{archived}"
        path = game_dir.joinpath(*archived.split("/"))
        if path.is_symlink():
            raise ArchiveError(f"refusing symlink: {archive_path}")
        if not path.exists():
            continue
        if archive_path not in contents:
            _refuse_unsafe_memory(memory_label)


def _safe_snapshot_relative(relative: str) -> bool:
    parts = relative.split("/")
    if not parts or len(parts) > 4:
        return False
    return all(_SAFE_COMPONENT.fullmatch(part) for part in parts)


def _collect_snapshots(
    game_dir: Path,
    contents: dict[str, bytes],
    mtimes: dict[str, str],
) -> None:
    snapshot_dir = game_dir / "snapshots"
    if snapshot_dir.is_symlink():
        raise ArchiveError(f"refusing symlink: {GAME_PREFIX}snapshots")
    if not snapshot_dir.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(
        snapshot_dir, followlinks=False
    ):
        current = Path(dirpath)
        kept: list[str] = []
        for dirname in dirnames:
            child = current / dirname
            relative = child.relative_to(snapshot_dir).as_posix()
            arc = f"{GAME_PREFIX}snapshots/{relative}"
            if child.is_symlink():
                raise ArchiveError(f"refusing symlink: {arc}")
            if _safe_snapshot_relative(relative):
                kept.append(dirname)
        dirnames[:] = kept
        for filename in filenames:
            child = current / filename
            relative = child.relative_to(snapshot_dir).as_posix()
            arc = f"{GAME_PREFIX}snapshots/{relative}"
            if child.is_symlink():
                raise ArchiveError(f"refusing symlink: {arc}")
            if not _safe_snapshot_relative(relative) or not child.is_file():
                continue
            _consider(child, arc, contents, mtimes)


def _collect_game(
    game_dir: Path,
) -> tuple[dict[str, bytes], dict[str, str]]:
    contents: dict[str, bytes] = {}
    mtimes: dict[str, str] = {}
    for name in FIXED_FILES:
        _consider(game_dir / name, f"{GAME_PREFIX}{name}", contents, mtimes)
    _collect_memories(game_dir, contents, mtimes)
    _collect_snapshots(game_dir, contents, mtimes)
    for label, data in contents.items():
        _scan_text(label, data)
    return contents, mtimes


def _build_manifest(
    game_id: str,
    contents: Mapping[str, bytes],
    mtimes: Mapping[str, str],
) -> ArchiveManifest:
    records = _inventory(contents, mtimes)
    digest = _content_sha256(records)
    settings = _settings_from_bytes(
        contents.get(f"{GAME_PREFIX}{CONFIG_FILE}")
    )
    return ArchiveManifest(
        format_version=FORMAT_VERSION,
        archive_type=ARCHIVE_TYPE,
        game_id=game_id,
        revision=digest[:16],
        content_sha256=digest,
        exported_at=_format_utc(datetime.now(timezone.utc).timestamp()),
        engine=_engine_record(),
        ruleset=_ruleset(contents),
        model_library=_reference(MODEL_LIBRARY_FILE),
        participants=_participants(settings),
        personalities=_personalities(settings),
        settings=settings,
        checkpoint=_classify(contents),
        status=_status_record(contents),
        files=records,
    )


def _dump_manifest(manifest: ArchiveManifest) -> bytes:
    payload = manifest.model_dump(mode="json")
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    return text.encode("utf-8")


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(filename=name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    try:
        name.encode("ascii")
    except UnicodeEncodeError:
        info.flag_bits |= 0x800
    return info


def _write_zip(
    path: Path,
    manifest_bytes: bytes,
    contents: Mapping[str, bytes],
) -> None:
    if path.exists() or path.is_symlink():
        raise ArchiveError(f"refusing to overwrite {path.name}")
    partial = path.with_name(path.name + ".partial")
    if partial.exists() or partial.is_symlink():
        raise ArchiveError(f"refusing to overwrite {partial.name}")
    parent = path.parent
    if parent.is_symlink() or not parent.is_dir():
        raise ArchiveError("archive output directory does not exist")
    try:
        with zipfile.ZipFile(partial, "w") as archive:
            archive.writestr(_zip_info(MANIFEST_NAME), manifest_bytes)
            for name in sorted(contents):
                archive.writestr(_zip_info(name), contents[name])
        os.replace(partial, path)
    except Exception:
        if partial.exists() and not partial.is_symlink():
            partial.unlink()
        raise


def _reject_over_reader_limits(
    contents: Mapping[str, bytes], manifest_bytes: bytes
) -> None:
    """Refuse an archive verify would reject, before any zip is created."""
    entry_count = len(contents) + 1
    if entry_count > MAX_ENTRIES:
        raise ArchiveError(
            "archive has too many entries "
            f"({entry_count}; limit {MAX_ENTRIES})"
        )
    if len(manifest_bytes) > MAX_FILE_BYTES:
        raise ArchiveError(f"file exceeds size limit: {MANIFEST_NAME}")
    total = len(manifest_bytes) + sum(len(data) for data in contents.values())
    if total > MAX_ARCHIVE_BYTES:
        raise ArchiveError("archive exceeds size limit")


def export_game(game_dir: Path, output: Path | None = None) -> Path:
    """Write one archive for *game_dir*. Refuse secrets and symlinks.

    The default path is ``<game-id>-<revision>.lnomic.zip`` in the
    current directory. An existing output path is left untouched.
    Entry count and total size are the same limits verify enforces,
    including the manifest, and are applied before the zip is created.
    """
    game_id = _require_game_dir(game_dir)
    contents, mtimes = _collect_game(game_dir)
    manifest = _build_manifest(game_id, contents, mtimes)
    manifest_bytes = _dump_manifest(manifest)
    _scan_text(MANIFEST_NAME, manifest_bytes)
    _reject_over_reader_limits(contents, manifest_bytes)
    destination = (
        output
        if output is not None
        else Path.cwd() / f"{game_id}-{manifest.revision}{ARCHIVE_SUFFIX}"
    )
    _write_zip(destination, manifest_bytes, contents)
    return destination


def _zip_entry_problem(info: zipfile.ZipInfo) -> str | None:
    name = info.filename
    if info.flag_bits & 0x1:
        return f"refusing encrypted entry: {name}"
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        return f"refusing symlink entry: {name}"
    if name.endswith("/"):
        return f"refusing directory entry: {name}"
    problem = _path_problem(name)
    if problem is not None:
        return f"refusing {problem}: {name}"
    if info.file_size < 0 or info.file_size > MAX_FILE_BYTES:
        return f"file exceeds size limit: {name}"
    if info.compress_size < 0 or info.compress_size > MAX_FILE_BYTES:
        return f"file exceeds size limit: {name}"
    return None


def _read_zip(path: Path) -> dict[str, bytes]:
    if path.is_symlink():
        raise ArchiveError("refusing symlink archive")
    if not path.is_file():
        raise ArchiveError("archive does not exist")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ArchiveError("archive is not a zip file") from exc
    entries: dict[str, bytes] = {}
    total = 0
    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_ENTRIES:
            raise ArchiveError("archive has too many entries")
        for info in infos:
            problem = _zip_entry_problem(info)
            if problem is not None:
                raise ArchiveError(problem)
            if info.filename in entries:
                raise ArchiveError(f"duplicate archive path: {info.filename}")
            data = archive.read(info)
            if len(data) != info.file_size or len(data) > MAX_FILE_BYTES:
                raise ArchiveError(f"file exceeds size limit: {info.filename}")
            total += len(data)
            if total > MAX_ARCHIVE_BYTES:
                raise ArchiveError("archive exceeds size limit")
            entries[info.filename] = data
    if MANIFEST_NAME not in entries:
        raise ArchiveError("manifest.json is missing")
    return entries


def _schema_message(exc: pydantic.ValidationError) -> str:
    locations: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        locations.append(location or error["type"])
    detail = ", ".join(locations[:8])
    return f"manifest schema rejected ({detail})"


def _load_manifest(data: bytes) -> ArchiveManifest:
    try:
        loaded: object = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArchiveError("manifest.json is not UTF-8 JSON") from exc
    if not isinstance(loaded, dict) or not all(
        isinstance(key, str) for key in loaded
    ):
        raise ArchiveError("manifest.json must be a JSON object")
    try:
        return ArchiveManifest.model_validate(loaded)
    except pydantic.ValidationError as exc:
        raise ArchiveError(_schema_message(exc)) from exc


def _load_archive(path: Path) -> tuple[ArchiveManifest, dict[str, bytes]]:
    entries = _read_zip(path)
    for name in sorted(entries):
        _scan_text(name, entries[name])
    manifest = _load_manifest(entries[MANIFEST_NAME])
    _check_manifest_against_entries(manifest, entries)
    return manifest, entries


def verify_archive(archive: Path) -> ArchiveManifest:
    """Validate paths, checksums, and the checkpoint. Write nothing."""
    manifest, _entries = _load_archive(archive)
    return manifest


def _contained(root: Path, relative: str) -> Path:
    if _path_problem(relative) is not None or not _is_allowlisted(
        f"{GAME_PREFIX}{relative}"
    ):
        raise ArchiveError(f"refusing archive path: {relative}")
    candidate = root.joinpath(*relative.split("/"))
    resolved_root = root.resolve()
    resolved = candidate.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ArchiveError(f"path escapes destination: {relative}")
    return candidate


def import_archive(
    archive: Path,
    dest_parent: Path,
    *,
    allow_diagnostic: bool = False,
) -> Path:
    """Restore a verified archive into ``dest_parent / game_id``.

    Validation finishes before any game file is written. An existing
    game directory is never overwritten. A diagnostic-only snapshot is
    refused unless *allow_diagnostic* is set, and even then it is not a
    verified resumable checkpoint.
    """
    manifest, entries = _load_archive(archive)
    if manifest.checkpoint.kind != "resumable" and not allow_diagnostic:
        detail = (
            manifest.checkpoint.reasons[0]
            if manifest.checkpoint.reasons
            else "not a verified boundary"
        )
        raise ArchiveError(
            "diagnostic-only snapshot is not a verified resumable "
            f"checkpoint ({detail}); pass --allow-diagnostic to unpack "
            "it for inspection"
        )
    if dest_parent.is_symlink() or not dest_parent.is_dir():
        raise ArchiveError("destination parent must be a real directory")
    target = dest_parent / manifest.game_id
    if target.exists() or target.is_symlink():
        raise ArchiveError(
            "refusing to overwrite existing game directory "
            f"{manifest.game_id}"
        )
    partial = dest_parent / f".{manifest.game_id}.{manifest.revision}.partial"
    if partial.exists() or partial.is_symlink():
        raise ArchiveError("refusing to overwrite an import in progress")
    partial.mkdir()
    try:
        for path in sorted(entries):
            if path == MANIFEST_NAME:
                continue
            if not path.startswith(GAME_PREFIX):
                raise ArchiveError(
                    f"path is not on the archive allowlist: {path}"
                )
            relative = path[len(GAME_PREFIX) :]
            destination = _contained(partial, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() or destination.is_symlink():
                raise ArchiveError(f"refusing to overwrite {relative}")
            _write_no_follow(destination, entries[path])
        if target.exists() or target.is_symlink():
            raise ArchiveError(
                "refusing to overwrite existing game directory "
                f"{manifest.game_id}"
            )
        os.rename(partial, target)
    except Exception:
        if partial.exists() and not partial.is_symlink():
            _remove_tree(partial)
        raise
    return target


def _write_no_follow(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o644)
    except OSError as exc:
        raise ArchiveError(f"cannot write {path.name}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(data)
    finally:
        if descriptor != -1:
            os.close(descriptor)


def _remove_tree(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        current = Path(dirpath)
        for filename in filenames:
            child = current / filename
            if not child.is_symlink():
                child.unlink()
            else:
                child.unlink()
        for dirname in dirnames:
            child = current / dirname
            if child.is_symlink():
                child.unlink()
            else:
                child.rmdir()
    root.rmdir()


def _print_summary(
    manifest: ArchiveManifest,
    *,
    archive: Path | None = None,
    game_dir: Path | None = None,
) -> None:
    if archive is not None:
        print(f"archive: {archive}")
    if game_dir is not None:
        print(f"game_dir: {game_dir}")
    print(f"game_id: {manifest.game_id}")
    print(f"revision: {manifest.revision}")
    print(f"checkpoint: {manifest.checkpoint.kind}")
    print(f"resumable: {'yes' if manifest.checkpoint.verified else 'no'}")
    print(f"status: {manifest.status.status}")
    if manifest.status.stop_reason is None:
        print("stop_reason: missing")
    else:
        print(f"stop_reason: {manifest.status.stop_reason}")
        print(f"stop_reason_source: {manifest.status.stop_reason_source}")
    if manifest.checkpoint.completed_turn is None:
        print("completed_turn: missing")
    else:
        print(f"completed_turn: {manifest.checkpoint.completed_turn}")


def build_parser() -> argparse.ArgumentParser:
    """Command line for export, verify, and import."""
    parser = argparse.ArgumentParser(
        prog="python -m src.nomic_engine.archive",
        description=(
            "Export, verify, and import a sanitized Nomic game archive."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    export_parser = commands.add_parser(
        "export",
        help="Write a versioned archive of a game directory",
    )
    export_parser.add_argument(
        "--game-dir",
        required=True,
        type=Path,
        help="Game instance directory to archive",
    )
    export_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Archive path to write "
            f"(default <game-id>-<revision>{ARCHIVE_SUFFIX})"
        ),
    )

    verify_parser = commands.add_parser(
        "verify",
        help="Check the manifest, paths, and checksums",
    )
    verify_parser.add_argument("archive", type=Path)

    import_parser = commands.add_parser(
        "import",
        help="Restore an archive into a fresh game directory",
    )
    import_parser.add_argument("archive", type=Path)
    import_parser.add_argument(
        "--dest",
        required=True,
        type=Path,
        help="Parent directory that will contain the restored game",
    )
    import_parser.add_argument(
        "--allow-diagnostic",
        action="store_true",
        help=(
            "Unpack a diagnostic-only snapshot for inspection. "
            "This does not make it a verified resumable checkpoint."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run export, verify, or import. Return a process status code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "export":
            archive = export_game(args.game_dir, args.output)
            _print_summary(verify_archive(archive), archive=archive)
            return 0
        if args.command == "verify":
            _print_summary(verify_archive(args.archive), archive=args.archive)
            return 0
        if args.command == "import":
            manifest = verify_archive(args.archive)
            game_dir = import_archive(
                args.archive,
                args.dest,
                allow_diagnostic=bool(args.allow_diagnostic),
            )
            _print_summary(manifest, game_dir=game_dir)
            return 0
    except ArchiveError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print("refused: unknown command", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
