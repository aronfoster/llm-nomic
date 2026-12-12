"""Sanitized record of the messages sent on each LLM call.

The record is an INFO line in ``game_log.jsonl``. It is evidence of the
effective input. It is not a second copy of game state. Failures are
swallowed so a logging problem cannot change the turn.

Repeated redacted message text is stored once per game log in this
process. A later copy records ``content_sha256`` and omits ``content``.
The full text stays reconstructable from the earlier line in that file.
This keeps a long game's log under the archive's per-file size limit.

A citation whose text is not in the file is an unresolved repeat on
that message. The other records are still returned. A hash is not
remembered when the game-log file is known not to have grown:
``logging`` swallows a failed handler write and ``logger.info``
still returns.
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

    ``unresolved_repeat`` is set by ``iter_prompt_inputs`` when this
    hash has no stored text earlier in the log being read. It is not
    written to ``game_log.jsonl``. ``content`` is then left unset.
    """

    model_config = ConfigDict(extra="forbid")

    role: str
    content: str | None = None
    content_sha256: str
    unresolved_repeat: bool = False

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
        before = _destination_sizes(destinations)
        logger.info(
            "%s",
            PROMPT_INPUT_PREFIX
            + record.model_dump_json(
                exclude_none=True,
                exclude={"messages": {"__all__": {"unresolved_repeat"}}},
            ),
        )
        # logger.info returns after Handler.handleError swallows a
        # failed write. Skip hashes when the file is known not to
        # have grown.
        _remember_inlined(
            _destinations_that_grew(destinations, before), inlined
        )
    except Exception:
        logger.warning("failed to record prompt input")


def iter_prompt_inputs(log_text: str) -> list[PromptInputRecord]:
    """Return prompt-input records from a ``game_log.jsonl`` body.

    Accepts a python-json-logger line whose ``message`` starts with
    ``PROMPT_INPUT``, or a raw line that is already that prefix plus
    JSON. Other lines are skipped. A message that omitted ``content``
    is filled from the earlier message in this text with the same
    ``content_sha256``. A message whose text was stored earlier in
    this file is returned with ``content`` set and
    ``unresolved_repeat`` false. A message that cites a hash with no
    earlier text is returned with ``content`` unset and
    ``unresolved_repeat`` true. Other messages and records are still
    returned.

    Raises:
        ValueError: A prompt-input line is not a valid record. The
            error text does not include the line. A missing referent
            is not this case.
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


def _destination_sizes(destinations: tuple[str, ...]) -> dict[str, int]:
    """Byte size of each game log, skipping paths that cannot be read."""
    sizes: dict[str, int] = {}
    for path in destinations:
        try:
            sizes[path] = Path(path).stat().st_size
        except OSError:
            continue
    return sizes


def _destinations_that_grew(
    destinations: tuple[str, ...], before: dict[str, int]
) -> tuple[str, ...]:
    """Paths that grew, plus paths whose size could not be read.

    An unchanged size means the write is known not to have landed.
    A path that could not be measured is kept, because that failure
    is not known to be a short write.
    """
    grown: list[str] = []
    for path in destinations:
        start = before.get(path)
        if start is None:
            grown.append(path)
            continue
        try:
            end = Path(path).stat().st_size
        except OSError:
            grown.append(path)
            continue
        if end > start:
            grown.append(path)
    return tuple(grown)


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
            messages.append(
                message.model_copy(update={"unresolved_repeat": False})
            )
            continue
        stored = known.get(message.content_sha256)
        if stored is None:
            messages.append(
                message.model_copy(update={"unresolved_repeat": True})
            )
            continue
        messages.append(
            PromptMessageRecord(
                role=message.role,
                content=stored,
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
