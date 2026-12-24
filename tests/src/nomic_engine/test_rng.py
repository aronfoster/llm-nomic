"""Unit tests for the scoring-judge RNG and dice expression evaluator."""

from __future__ import annotations

import random

import pytest

from src.nomic_engine.data_models import GameConfig, GameState, PlayerConfig
from src.nomic_engine.rng import (
    MAX_DICE_COUNT,
    MAX_DICE_SIDES,
    DiceError,
    GameRng,
    evaluate_expression,
    parse_expression,
)


def test_seeded_d6_is_deterministic() -> None:
    first = GameRng(seed=202)
    second = GameRng(seed=202)
    assert first.roll("1d6").total == second.roll("1d6").total
    expected = random.Random(202).randint(1, 6)
    assert GameRng(seed=202).roll("1d6").total == expected


def test_unseeded_rng_uses_independent_random_instances() -> None:
    rng = GameRng()
    result = rng.roll("1d6")
    assert 1 <= result.total <= 6
    assert result.values == (result.total,)


@pytest.mark.parametrize(
    "expression",
    [
        "1d6",
        "d6",
        "2d10",
        "3d6+2",
        "6 + 1d6",
        "randint(1, 6)",
        "range(1, 10)",
        "(2d6 + 1) * 2",
        "-1d6 + 10",
        "  3d6 + 2  ",
    ],
)
def test_valid_expressions_parse(expression: str) -> None:
    parse_expression(expression)


def test_evaluate_records_individual_faces_and_total() -> None:
    rng = random.Random(7)
    result = evaluate_expression("3d6+2", rng)
    assert len(result.values) == 3
    assert all(1 <= face <= 6 for face in result.values)
    assert result.total == sum(result.values) + 2
    assert result.expression == "3d6+2"


def test_range_and_randint_are_inclusive() -> None:
    rng = random.Random(11)
    for _ in range(40):
        rolled = evaluate_expression("range(1, 10)", rng)
        assert rolled.values[0] == rolled.total
        assert 1 <= rolled.total <= 10
        drawn = evaluate_expression("randint(1, 6)", rng)
        assert 1 <= drawn.total <= 6


def test_same_seed_replays_a_sequence() -> None:
    expressions = ["1d6", "2d10", "6 + 1d6", "randint(1, 6)"]
    left = GameRng(seed=99)
    right = GameRng(seed=99)
    assert [left.roll(expr) for expr in expressions] == [
        right.roll(expr) for expr in expressions
    ]


def test_exported_state_resumes_the_same_stream() -> None:
    rng = GameRng(seed=5)
    rng.roll("1d6")
    snapshot = rng.export_state()
    expected = rng.roll("2d6")
    resumed = GameRng(seed=5, state=snapshot)
    assert resumed.roll("2d6") == expected


@pytest.mark.parametrize(
    "expression, fragment",
    [
        ("", "empty"),
        ("1d6; import os", "Unsupported character"),
        ("eval(1d6)", "Unsupported name"),
        ("__import__('os')", "Unsupported"),
        ("open('/etc/passwd')", "Unsupported name"),
        ("1d6 ** 2", "Unsupported operator"),
        ("1d6 / 2", "Unsupported character"),
        ("1.5d6", "Unsupported character"),
        ("0d6", "Dice count"),
        ("1d0", "Dice sides"),
        (f"{MAX_DICE_COUNT + 1}d6", "Dice count"),
        (f"1d{MAX_DICE_SIDES + 1}", "Dice sides"),
        ("randint(6, 1)", "low greater than high"),
        ("range(1)", "Expected COMMA"),
        ("randint(1, 6, 2)", "Expected RPAREN"),
        ("1d6 +", "Expected a number"),
        ("foo(1, 2)", "Unsupported name"),
        ("1d6 + bar", "Unsupported name"),
    ],
)
def test_malformed_or_unsafe_expressions_are_rejected(
    expression: str, fragment: str
) -> None:
    with pytest.raises(DiceError) as exc_info:
        parse_expression(expression)
    assert fragment.lower() in str(exc_info.value).lower()


def test_expression_length_is_bounded() -> None:
    with pytest.raises(DiceError, match="too long"):
        parse_expression("1+" * 120 + "1")


def test_arithmetic_result_bounds_are_checked_without_rolling() -> None:
    expression = "1d6 + 1000000 * 1000000"
    with pytest.raises(DiceError, match="too large"):
        parse_expression(expression)

    rng = GameRng(seed=202)
    before = rng.export_state()
    with pytest.raises(DiceError, match="too large"):
        rng.roll(expression)
    assert rng.export_state() == before
    assert rng.roll("1d6") == GameRng(seed=202).roll("1d6")


def test_boolean_seed_is_rejected() -> None:
    with pytest.raises(DiceError, match="boolean"):
        GameRng(seed=True)


def test_invalid_saved_state_is_rejected() -> None:
    with pytest.raises(DiceError, match="missing key"):
        GameRng(state={"version": 3})


def test_game_config_accepts_optional_rng_seed() -> None:
    config = GameConfig(
        players=[PlayerConfig(name="Ada", model_id="human")],
        rng_seed=202,
    )
    assert config.rng_seed == 202
    bare = GameConfig(players=[PlayerConfig(name="Ada", model_id="human")])
    assert bare.rng_seed is None


def test_game_config_rejects_boolean_rng_seed() -> None:
    with pytest.raises(ValueError, match="rng_seed"):
        GameConfig(
            players=[PlayerConfig(name="Ada", model_id="human")],
            rng_seed=True,
        )


def test_game_state_loads_without_rng_state() -> None:
    state = GameState(
        scores={"Ada": 0},
        current_player_name="Ada",
        move_number=1,
        turn_order=["Ada"],
        next_proposal_id=301,
    )
    assert state.rng_state is None
    restored = GameState.model_validate(
        {
            "scores": {"Ada": 3},
            "current_player_name": "Ada",
            "move_number": 2,
            "turn_order": ["Ada"],
            "next_proposal_id": 302,
        }
    )
    assert restored.rng_state is None
    assert restored.scores["Ada"] == 3
