"""Sanitized record of the messages sent on each LLM call.

The record is an INFO line in ``game_log.jsonl``. It is evidence of the
effective input. It is not a second copy of game state. Failures are
swallowed so a logging problem cannot change the turn.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass

import pydantic
from pydantic import BaseModel, ConfigDict

from ..data_models import ChatMessage
from ..secret_canaries import redact_secret_canaries

logger = logging.getLogger(__name__)

PROMPT_INPUT_PREFIX = "PROMPT_INPUT "


@dataclass(frozen=True)
class PromptCall:
    """Who is called, and which engine action is sending the messages."""

    participant: str
    call_type: str
    move_number: int


class PromptMessageRecord(BaseModel):
    """One chat message as sent, after secret redaction."""

    model_config = ConfigDict(extra="forbid")

    role: str
    content: str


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
        record = PromptInputRecord(
            participant=participant,
            call_type=call_type,
            move_number=move_number,
            attempt=attempt,
            messages=[
                PromptMessageRecord(
                    role=message.role,
                    content=redact_secret_canaries(message.content),
                )
                for message in messages
            ],
        )
        logger.info("%s", PROMPT_INPUT_PREFIX + record.model_dump_json())
    except Exception:
        logger.warning("failed to record prompt input")


def iter_prompt_inputs(log_text: str) -> list[PromptInputRecord]:
    """Return prompt-input records from a ``game_log.jsonl`` body.

    Accepts a python-json-logger line whose ``message`` starts with
    ``PROMPT_INPUT``, or a raw line that is already that prefix plus
    JSON. Other lines are skipped.

    Raises:
        ValueError: A prompt-input line is not a valid record. The
            error text does not include the line.
    """
    found: list[PromptInputRecord] = []
    for line in log_text.splitlines():
        payload = _payload_from_log_line(line)
        if payload is None:
            continue
        try:
            found.append(PromptInputRecord.model_validate_json(payload))
        except (pydantic.ValidationError, json.JSONDecodeError) as exc:
            raise ValueError("prompt input record failed validation") from exc
    return found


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
