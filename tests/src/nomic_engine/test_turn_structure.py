"""Unit tests for the persisted turn-structure schema and I/O."""

from pathlib import Path

import pytest
import yaml

from src.nomic_engine.constants import TURN_STRUCTURE_FILE
from src.nomic_engine.turn_structure import (
    MAX_TURN_STEPS,
    TurnStepKind,
    TurnStructure,
    default_turn_structure,
    load_turn_structure,
    load_turn_structure_or_default,
    parse_turn_structure,
    save_turn_structure,
)


def test_default_sequence_is_the_historical_five_steps() -> None:
    structure = default_turn_structure()
    assert structure.step_kinds() == [
        "propose",
        "discuss",
        "revise",
        "vote",
        "resolve",
    ]


def test_missing_file_loads_default(tmp_path: Path) -> None:
    loaded = load_turn_structure_or_default(tmp_path)
    assert loaded.step_kinds() == default_turn_structure().step_kinds()
    assert not (tmp_path / TURN_STRUCTURE_FILE).exists()


def test_round_trip_yaml(tmp_path: Path) -> None:
    path = tmp_path / TURN_STRUCTURE_FILE
    original = TurnStructure.model_validate(
        {
            "steps": [
                {"kind": "propose", "guidance": "Propose a small change."},
                {"kind": "discuss"},
                {"kind": "vote"},
                {
                    "kind": "discuss",
                    "label": "Post-vote discussion",
                    "instructions": "Discuss the vote outcome.",
                },
                {"kind": "resolve"},
            ]
        }
    )
    save_turn_structure(path, original)
    loaded = load_turn_structure(path)
    assert loaded.step_kinds() == original.step_kinds()
    assert loaded.steps[0].guidance == "Propose a small change."
    assert loaded.steps[3].label == "Post-vote discussion"
    assert loaded.steps[3].guidance == "Discuss the vote outcome."


def test_empty_steps_rejected() -> None:
    with pytest.raises(ValueError, match="at least"):
        parse_turn_structure({"steps": []})


def test_oversized_steps_rejected() -> None:
    steps = [{"kind": "propose"}]
    steps.extend({"kind": "discuss"} for _ in range(MAX_TURN_STEPS))
    steps.extend([{"kind": "vote"}, {"kind": "resolve"}])
    with pytest.raises(ValueError, match="at most"):
        parse_turn_structure({"steps": steps})


def test_invalid_kind_rejected() -> None:
    with pytest.raises(ValueError, match="invalid turn structure"):
        parse_turn_structure(
            {
                "steps": [
                    {"kind": "propose"},
                    {"kind": "filibuster"},
                    {"kind": "vote"},
                    {"kind": "resolve"},
                ]
            }
        )


def test_vote_before_propose_rejected() -> None:
    with pytest.raises(ValueError, match="vote cannot run before"):
        parse_turn_structure(
            {
                "steps": [
                    {"kind": "vote"},
                    {"kind": "propose"},
                    {"kind": "resolve"},
                ]
            }
        )


def test_discuss_before_propose_rejected() -> None:
    with pytest.raises(ValueError, match="discuss cannot run before"):
        parse_turn_structure(
            {
                "steps": [
                    {"kind": "discuss"},
                    {"kind": "propose"},
                    {"kind": "vote"},
                    {"kind": "resolve"},
                ]
            }
        )


def test_resolve_must_be_last() -> None:
    with pytest.raises(ValueError, match="resolve must be the last"):
        parse_turn_structure(
            {
                "steps": [
                    {"kind": "propose"},
                    {"kind": "vote"},
                    {"kind": "resolve"},
                    {"kind": "discuss"},
                ]
            }
        )


def test_skip_revise_is_valid() -> None:
    structure = parse_turn_structure(
        {
            "steps": [
                {"kind": "propose"},
                {"kind": "discuss"},
                {"kind": "vote"},
                {"kind": "resolve"},
            ]
        }
    )
    assert TurnStepKind.REVISE not in [step.kind for step in structure.steps]


def test_invalid_file_does_not_fall_back(tmp_path: Path) -> None:
    path = tmp_path / TURN_STRUCTURE_FILE
    path.write_text("steps: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid turn structure"):
        load_turn_structure_or_default(tmp_path)


def test_save_writes_yaml_mapping(tmp_path: Path) -> None:
    path = tmp_path / TURN_STRUCTURE_FILE
    save_turn_structure(path, default_turn_structure())
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    assert [step["kind"] for step in loaded["steps"]] == [
        "propose",
        "discuss",
        "revise",
        "vote",
        "resolve",
    ]
