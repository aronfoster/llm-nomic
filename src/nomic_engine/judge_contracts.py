"""Shared TypedDict contracts for judge interactions."""

from __future__ import annotations

from typing import Any

from typing_extensions import NotRequired, TypedDict


class JudgeVetoResponse(TypedDict):
    """Standard structure for judge veto decisions."""

    veto: bool
    reason: str | None
    private_thoughts: str | None


class ScoreAdjustment(TypedDict):
    """Represents a single player score adjustment."""

    player: str
    delta: int
    reason: str


class RollRecord(TypedDict):
    """One engine-computed roll recorded for a scoring step."""

    expression: str
    values: list[int]
    total: int
    move_number: int
    proposer: str


class JudgeScoreResponse(TypedDict):
    """Standard structure for judge score assessments."""

    private_thoughts: str | None
    score_adjustments: list[ScoreAdjustment]
    rolls: NotRequired[list[RollRecord]]


class StateUpdates(TypedDict, total=False):
    """Container for updates the Judge wants to apply to GameState."""

    flags: dict[str, Any]
    target_score: int | None
    vote_counts: dict[str, int]
    turn_structure: dict[str, Any]
