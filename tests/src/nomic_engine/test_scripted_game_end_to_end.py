"""Offline end-to-end proof: a whole game runs through ``run_game``.

Every model call is answered by ``ScriptedApiClient``. No credentials,
network, or paid inference are involved. The test creates a real game
directory with ``create_game_files``, runs the real ``run_game`` entry
point (players, judge, turn loop, rule application, scoring, state
files, memory updates), and checks the saved results on disk: scores,
rules, and the memory files the production writers saved for each
player and the judge. A second test stops after one turn and resumes
from those files.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.nomic_engine.data_models import (
    GameState,
    JudgeType,
    ModelDefinition,
    ModelLibrary,
    PlayerConfig,
)
from src.nomic_engine.game_creator import (
    create_game_files,
    load_initial_rules,
)
from src.nomic_engine.main import run_game
from tests.scripted_client import MEMORY_MARKER, ScriptedApiClient

SCRIPTED_MODEL = ModelDefinition(
    id="scripted-model",
    provider="openai",
    api_model_id="scripted-model",
    env_key_name="OPENAI_API_KEY",
)
PLAYERS = ["Ada", "Grace"]
TARGET_SCORE = 4
SCORE_DELTA = 3


def _make_game(game_dir: Path) -> None:
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(
                name=name, model_id="scripted-model", personality="none"
            )
            for name in PLAYERS
        ],
        initial_rules=load_initial_rules(),
        judge_type=JudgeType.LLM,
        judge_model=SCRIPTED_MODEL,
        target_score=TARGET_SCORE,
    )


def _run(
    game_dir: Path, max_turns: int | None
) -> tuple[Counter[str], Counter[str]]:
    """Run the game with scripted clients; return call counts."""
    player_calls: Counter[str] = Counter()
    judge_calls: Counter[str] = Counter()

    def fake_create_api_client(model_config: Any, **_: Any) -> Any:
        # Players and the judge both use "scripted-model"; the judge
        # module gets its own factory below so calls stay separable.
        return ScriptedApiClient(
            "player", score_delta=SCORE_DELTA, calls=player_calls
        )

    def fake_judge_client(model_config: Any, **_: Any) -> Any:
        return ScriptedApiClient(
            "judge", score_delta=SCORE_DELTA, calls=judge_calls
        )

    library = ModelLibrary(models=[SCRIPTED_MODEL])
    with (
        patch(
            "src.nomic_engine.main.load_model_library", return_value=library
        ),
        patch("src.nomic_engine.main.validate_startup"),
        patch(
            "src.nomic_engine.players.llm_player.create_api_client",
            fake_create_api_client,
        ),
        patch(
            "src.nomic_engine.judge.llm_judge.create_api_client",
            fake_judge_client,
        ),
    ):
        run_game(str(game_dir), max_turns=max_turns)
    return player_calls, judge_calls


def _load_state(game_dir: Path) -> GameState:
    return GameState.model_validate_json(
        (game_dir / "game_state.json").read_text(encoding="utf-8")
    )


def _rule_texts(game_dir: Path) -> list[str]:
    lines = (game_dir / "rules.jsonl").read_text(encoding="utf-8")
    return [
        json.loads(line)["text"] for line in lines.splitlines() if line.strip()
    ]


def _memory(game_dir: Path, name: str) -> str:
    return (game_dir / "memories" / f"{name}_MEMORY.md").read_text(
        encoding="utf-8"
    )


def _note(owner: str, number: int) -> str:
    """The scripted memory reply ``number`` for ``owner``'s clients."""
    return (
        f"{owner}: {MEMORY_MARKER} #{number}. Keep proposals short and "
        "polite so they pass."
    )


def test_scripted_game_runs_to_victory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    game_dir = tmp_path / "scripted-game"
    _make_game(game_dir)
    rules_before = len(_rule_texts(game_dir))
    for name in (*PLAYERS, "Judge"):
        assert MEMORY_MARKER not in _memory(game_dir, name)

    player_calls, judge_calls = _run(game_dir, max_turns=10)

    out = capsys.readouterr().out
    state = _load_state(game_dir)

    # Ada and Grace alternate, each passed proposal scores 3, so Ada
    # reaches the target of 4 on the third turn (6 points) and wins.
    assert state.scores == {"Ada": 2 * SCORE_DELTA, "Grace": SCORE_DELTA}
    assert state.move_number >= 3
    assert "Ada" in out and "victory" in out.lower()

    # Three passed proposals each added one rule to rules.jsonl.
    new_rules = [t for t in _rule_texts(game_dir) if "Scripted rule" in t]
    assert len(new_rules) == 3
    assert len(_rule_texts(game_dir)) == rules_before + 3

    # Every player and judge phase ran, including revision and both
    # memory paths. Two players, three turns: the proposer revises once
    # per turn, every player votes and updates memory every turn, and
    # the judge updates memory once per turn.
    assert player_calls["propose"] == 3
    assert player_calls["discuss"] == 3
    assert player_calls["revise"] == 3
    assert player_calls["vote"] == 6
    assert player_calls["memory"] == 6
    assert judge_calls["judge_veto"] == 3
    assert judge_calls["judge_score"] == 3
    assert judge_calls["judge_maintain_state"] == 3
    assert judge_calls["memory"] == 3

    # The production writers accepted and saved the latest notes. The
    # players share one call counter, so on the last turn Ada wrote
    # note 5 and Grace note 6; the judge wrote its third note.
    assert _memory(game_dir, "Ada") == _note("player", 5)
    assert _memory(game_dir, "Grace") == _note("player", 6)
    assert _memory(game_dir, "Judge") == _note("judge", 3)


def test_scripted_game_is_resumable_from_saved_state(
    tmp_path: Path,
) -> None:
    """One turn, stop, restart: state on disk drives the next turn."""
    game_dir = tmp_path / "scripted-resume"
    _make_game(game_dir)

    _run(game_dir, max_turns=1)
    after_one = _load_state(game_dir)
    assert after_one.scores == {"Ada": SCORE_DELTA, "Grace": 0}
    assert after_one.current_player_name == "Grace"
    # Memory written in the first run is on disk before the restart.
    assert _memory(game_dir, "Ada") == _note("player", 1)
    assert _memory(game_dir, "Grace") == _note("player", 2)
    assert _memory(game_dir, "Judge") == _note("judge", 1)

    player_calls, judge_calls = _run(game_dir, max_turns=10)
    final = _load_state(game_dir)
    assert final.scores == {"Ada": 2 * SCORE_DELTA, "Grace": SCORE_DELTA}
    # The resumed run played the remaining two turns and replaced the
    # memory files with its own notes (its counters start again at 1).
    assert player_calls["propose"] == 2
    assert player_calls["memory"] == 4
    assert judge_calls["memory"] == 2
    assert _memory(game_dir, "Ada") == _note("player", 3)
    assert _memory(game_dir, "Grace") == _note("player", 4)
    assert _memory(game_dir, "Judge") == _note("judge", 2)
