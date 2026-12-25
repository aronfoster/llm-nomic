"""Persisted per-game turn structure: schema, defaults, and I/O.

The ordered list of turn steps lives in ``turn_structure.yml`` beside
``config.yml`` and ``game_state.json``. Games created before this file
existed load the standard default sequence in memory and do not require
the file to be present.
"""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Any

import pydantic
import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .constants import TURN_STRUCTURE_FILE

logger = logging.getLogger(__name__)

MIN_TURN_STEPS = 3
MAX_TURN_STEPS = 16
MAX_STEP_LABEL_CHARS = 80
MAX_STEP_GUIDANCE_CHARS = 2000


class TurnStepKind(str, Enum):
    """Engine-supported turn step kinds."""

    PROPOSE = "propose"
    DISCUSS = "discuss"
    REVISE = "revise"
    VOTE = "vote"
    RESOLVE = "resolve"


class TurnStep(BaseModel):
    """One step in a game's turn sequence."""

    model_config = ConfigDict(extra="forbid")

    kind: TurnStepKind = Field(
        ..., description="Which engine phase this step runs."
    )
    label: str | None = Field(
        default=None,
        description="Optional short name shown in logs and transcripts.",
    )
    guidance: str | None = Field(
        default=None,
        validation_alias=AliasChoices("guidance", "instructions"),
        description=(
            "Optional player-facing instructions injected into prompts "
            "and human-player console text for this step."
        ),
    )

    @field_validator("label", "guidance", mode="before")
    @classmethod
    def _empty_text_is_absent(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("label")
    @classmethod
    def _label_bounds(cls, value: str | None) -> str | None:
        if value is not None and len(value) > MAX_STEP_LABEL_CHARS:
            raise ValueError(
                f"step label exceeds {MAX_STEP_LABEL_CHARS} characters"
            )
        return value

    @field_validator("guidance")
    @classmethod
    def _guidance_bounds(cls, value: str | None) -> str | None:
        if value is not None and len(value) > MAX_STEP_GUIDANCE_CHARS:
            raise ValueError(
                "step guidance exceeds "
                f"{MAX_STEP_GUIDANCE_CHARS} characters"
            )
        return value


class TurnStructure(BaseModel):
    """Ordered turn steps for one game instance."""

    model_config = ConfigDict(extra="forbid")

    steps: list[TurnStep] = Field(
        ..., description="Turn steps in execution order."
    )

    @model_validator(mode="after")
    def _validate_sequence(self) -> TurnStructure:
        count = len(self.steps)
        if count < MIN_TURN_STEPS:
            raise ValueError(
                f"turn structure must contain at least {MIN_TURN_STEPS} "
                f"steps, got {count}"
            )
        if count > MAX_TURN_STEPS:
            raise ValueError(
                f"turn structure must contain at most {MAX_TURN_STEPS} "
                f"steps, got {count}"
            )

        kinds = [step.kind for step in self.steps]
        propose_count = kinds.count(TurnStepKind.PROPOSE)
        vote_count = kinds.count(TurnStepKind.VOTE)
        resolve_count = kinds.count(TurnStepKind.RESOLVE)
        if propose_count != 1:
            raise ValueError(
                "turn structure must contain exactly one propose step, "
                f"got {propose_count}"
            )
        if vote_count != 1:
            raise ValueError(
                "turn structure must contain exactly one vote step, "
                f"got {vote_count}"
            )
        if resolve_count != 1:
            raise ValueError(
                "turn structure must contain exactly one resolve step, "
                f"got {resolve_count}"
            )

        propose_at = kinds.index(TurnStepKind.PROPOSE)
        vote_at = kinds.index(TurnStepKind.VOTE)
        resolve_at = kinds.index(TurnStepKind.RESOLVE)

        if vote_at < propose_at:
            raise ValueError("vote cannot run before a proposal exists")
        if resolve_at < vote_at:
            raise ValueError("resolve cannot run before the vote")
        if resolve_at != count - 1:
            raise ValueError("resolve must be the last turn step")

        for index, kind in enumerate(kinds):
            if (
                kind
                in {
                    TurnStepKind.DISCUSS,
                    TurnStepKind.REVISE,
                }
                and index < propose_at
            ):
                raise ValueError(
                    f"{kind.value} cannot run before a proposal exists"
                )
            if kind == TurnStepKind.REVISE and index > vote_at:
                raise ValueError("revise cannot run after the vote")

        return self

    def vote_index(self) -> int:
        """Return the index of the single vote step."""
        for index, step in enumerate(self.steps):
            if step.kind == TurnStepKind.VOTE:
                return index
        raise ValueError("turn structure is missing a vote step")

    def step_kinds(self) -> list[str]:
        """Return step kinds in order, for logs and transcripts."""
        return [step.kind.value for step in self.steps]


def default_turn_structure() -> TurnStructure:
    """Standard propose, discuss, revise, vote, resolve sequence."""
    return TurnStructure(
        steps=[
            TurnStep(kind=TurnStepKind.PROPOSE),
            TurnStep(kind=TurnStepKind.DISCUSS),
            TurnStep(kind=TurnStepKind.REVISE),
            TurnStep(kind=TurnStepKind.VOTE),
            TurnStep(kind=TurnStepKind.RESOLVE),
        ]
    )


def parse_turn_structure(data: object) -> TurnStructure:
    """Validate a mapping or TurnStructure. Raise ValueError if invalid."""
    if isinstance(data, TurnStructure):
        return data
    if not isinstance(data, dict):
        raise ValueError(
            "turn_structure must be an object with a steps list, "
            f"got {type(data).__name__}"
        )
    try:
        return TurnStructure.model_validate(data)
    except pydantic.ValidationError as exc:
        raise ValueError(_structure_error_message(exc)) from exc


def load_turn_structure(path: Path) -> TurnStructure:
    """Load and validate ``turn_structure.yml``.

    Raises:
        FileNotFoundError: If the file is missing.
        yaml.YAMLError: If the file is not valid YAML.
        ValueError: If the contents fail schema or invariant checks.
    """
    with path.open("r", encoding="utf-8") as handle:
        loaded: object = yaml.safe_load(handle)
    if loaded is None:
        raise ValueError("turn_structure.yml is empty")
    return parse_turn_structure(loaded)


def save_turn_structure(path: Path, structure: TurnStructure) -> None:
    """Write a validated turn structure as YAML."""
    payload = structure.model_dump(mode="json", exclude_none=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            payload,
            handle,
            default_flow_style=False,
            sort_keys=False,
        )


def load_turn_structure_or_default(game_dir: Path) -> TurnStructure:
    """Load the game's turn structure, or the default if the file is absent.

    A missing file is the legacy-game path. A present but invalid file
    is a load error.
    """
    path = game_dir / TURN_STRUCTURE_FILE
    if not path.exists():
        logger.info(
            "No %s in %s; using the default turn sequence",
            TURN_STRUCTURE_FILE,
            game_dir,
        )
        return default_turn_structure()
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{TURN_STRUCTURE_FILE} is not a regular file")
    return load_turn_structure(path)


def format_turn_structure(structure: TurnStructure) -> str:
    """Human-readable ordered step list for prompts and transcripts."""
    lines: list[str] = []
    for index, step in enumerate(structure.steps, start=1):
        label = f" ({step.label})" if step.label else ""
        guidance = f" — {step.guidance}" if step.guidance else ""
        lines.append(f"{index}. {step.kind.value}{label}{guidance}")
    return "\n".join(lines)


def append_step_guidance(content: str, guidance: str | None) -> str:
    """Append a step-guidance block when the current step provides one."""
    if guidance is None or not guidance.strip():
        return content
    return content + "\n\n=== STEP GUIDANCE ===\n" + guidance.strip()


def _structure_error_message(exc: pydantic.ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        message = error["msg"]
        if location:
            parts.append(f"{location}: {message}")
        else:
            parts.append(message)
    detail = "; ".join(parts[:8]) if parts else "invalid turn structure"
    return f"invalid turn structure ({detail})"


def turn_structure_payload(structure: TurnStructure) -> dict[str, Any]:
    """JSON-ready dump used in StateUpdates, logs, and transcripts."""
    dumped = structure.model_dump(mode="json", exclude_none=True)
    if not isinstance(dumped, dict):
        raise ValueError("turn structure dump must be an object")
    return dumped
