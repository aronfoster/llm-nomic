"""Sanitized record of the messages sent on each LLM call.

The record is an INFO line in ``game_log.jsonl``. It is evidence of the
effective input. It is not a second copy of game state. Failures are
swallowed so a logging problem cannot change the turn.

Repeated redacted message text is stored once per game log in this
process. A later copy records ``content_sha256`` and omits ``content``.
The full text stays reconstructable from the earlier line in that file.
This keeps a long game's log under the archive's per-file size limit.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pydantic
from pydantic import BaseModel, ConfigDict, model_validator

from ..constants import GAME_LOG_FILE
from ..data_models import ChatMessage
from ..secret_canaries import redact_secret_canaries

logger = logging.getLogger(__name__)

PROMPT_INPUT_PREFIX = "PROMPT_INPUT "

# Hashes already written in full to each game log during this process.
# Keyed by resolved path so one game does not drop text another game
# still needs, and a resumed process writes the text again.
_logged_content_hashes: dict[str, set[str]] = {}


@dataclass(frozen=True)
class PromptCall:
    """Who is called, and which engine action is sending the messages."""

    participant: str
    call_type: str
    move_number: int


class PromptMessageRecord(BaseModel):
    """One chat message as sent, after secret redaction.

    ``content`` is omitted when this exact redacted text was already
    written to the same ``game_log.jsonl`` in this process.
    ``content_sha256`` is the SHA-256 of the redacted text either way.
    """

    model_config = ConfigDict(extra="forbid")

    role: str
    content: str | None = None
    content_sha256: str

    @model_validator(mode="after")
    def _hash_matches_stored_content(self) -> "PromptMessageRecord":
        if len(self.content_sha256) != 64:
            raise ValueError("prompt input content_sha256 is not a sha256")
        if self.content is None:
            return self
        if _content_sha256(self.content) != self.content_sha256:
            raise ValueError(
                "prompt input content_sha256 does not match content"
            )
        return self


class PromptInputRecord(BaseModel):
    """The messages passed to the API client for one attempt.

    ``attempt`` is 1-based. A retry records the history actually sent
    on that attempt. Assistant messages already in that history are
    included because they were sent. Provider reasoning tokens, raw
    HTTP responses, headers, and environment values are not.
    """

    model_config = ConfigDict(extra="forbid")

    kind: str = "prompt_input"
    participant: str
    call_type: str
    move_number: int
    attempt: int
    messages: list[PromptMessageRecord]


def log_prompt_input(
    *,
    participant: str,
    call_type: str,
    move_number: int,
    attempt: int,
    messages: Sequence[ChatMessage],
) -> None:
    """Append one sanitized prompt-input record. Never raises.

    The live ``messages`` objects are not modified. Redaction applies
    only to the logged copy. When INFO logging is disabled, nothing is
    written: the game file log is what makes the record durable.
    """
    if not logger.isEnabledFor(logging.INFO):
        return
    try:
        destinations = _game_log_destinations()
        logged: list[PromptMessageRecord] = []
        inlined: list[str] = []
        seen_in_this_record: set[str] = set()
        for message in messages:
            redacted = redact_secret_canaries(message.content)
            digest = _content_sha256(redacted)
            inline = digest not in seen_in_this_record and _needs_full_text(
                digest, destinations
            )
            if inline:
                seen_in_this_record.add(digest)
                inlined.append(digest)
                logged.append(
                    PromptMessageRecord(
                        role=message.role,
                        content=redacted,
                        content_sha256=digest,
                    )
                )
            else:
                logged.append(
                    PromptMessageRecord(
                        role=message.role,
                        content_sha256=digest,
                    )
                )
        record = PromptInputRecord(
            participant=participant,
            call_type=call_type,
            move_number=move_number,
            attempt=attempt,
            messages=logged,
        )
        logger.info(
            "%s",
            PROMPT_INPUT_PREFIX + record.model_dump_json(exclude_none=True),
        )
        _remember_inlined(destinations, inlined)
    except Exception:
        logger.warning("failed to record prompt input")


def iter_prompt_inputs(log_text: str) -> list[PromptInputRecord]:
    """Return prompt-input records from a ``game_log.jsonl`` body.

    Accepts a python-json-logger line whose ``message`` starts with
    ``PROMPT_INPUT``, or a raw line that is already that prefix plus
    JSON. Other lines are skipped. A message that omitted ``content``
    is filled from the earlier message in this text with the same
    ``content_sha256``. The returned records all have ``content`` set.

    Raises:
        ValueError: A prompt-input line is not a valid record, or a
            repeated message has no earlier full text in this log. The
            error text does not include the line.
    """
    found: list[PromptInputRecord] = []
    known: dict[str, str] = {}
    for line in log_text.splitlines():
        payload = _payload_from_log_line(line)
        if payload is None:
            continue
        try:
            record = PromptInputRecord.model_validate_json(payload)
        except (pydantic.ValidationError, json.JSONDecodeError) as exc:
            raise ValueError("prompt input record failed validation") from exc
        found.append(_expand_record(record, known))
    return found


def _content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _game_log_destinations() -> tuple[str, ...]:
    """Resolved ``game_log.jsonl`` paths that will store an INFO line."""
    found: list[str] = []
    for handler in logging.getLogger().handlers:
        if handler.level > logging.INFO:
            continue
        filename = getattr(handler, "baseFilename", None)
        if not isinstance(filename, str):
            continue
        path = Path(filename)
        if path.name != GAME_LOG_FILE:
            continue
        found.append(str(path.resolve()))
    return tuple(dict.fromkeys(found))


def _needs_full_text(digest: str, destinations: tuple[str, ...]) -> bool:
    """Store the text when any destination does not already have it.

    With no game-log file, the text is kept. A console handler is not
    a durable copy a later record can point at.
    """
    if not destinations:
        return True
    return any(
        digest not in _logged_content_hashes.get(path, set())
        for path in destinations
    )


def _remember_inlined(
    destinations: tuple[str, ...], digests: list[str]
) -> None:
    for path in destinations:
        _logged_content_hashes.setdefault(path, set()).update(digests)


def _expand_record(
    record: PromptInputRecord, known: dict[str, str]
) -> PromptInputRecord:
    messages: list[PromptMessageRecord] = []
    for message in record.messages:
        if message.content is not None:
            known.setdefault(message.content_sha256, message.content)
            text = message.content
        else:
            try:
                text = known[message.content_sha256]
            except KeyError as exc:
                raise ValueError(
                    "prompt input repeats a message that was not stored"
                ) from exc
        messages.append(
            PromptMessageRecord(
                role=message.role,
                content=text,
                content_sha256=message.content_sha256,
            )
        )
    return record.model_copy(update={"messages": messages})


def _payload_from_log_line(line: str) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith(PROMPT_INPUT_PREFIX):
        return stripped[len(PROMPT_INPUT_PREFIX) :]
    try:
        loaded = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(loaded, dict):
        return None
    message = loaded.get("message")
    if not isinstance(message, str):
        return None
    if not message.startswith(PROMPT_INPUT_PREFIX):
        return None
    return message[len(PROMPT_INPUT_PREFIX) :]
