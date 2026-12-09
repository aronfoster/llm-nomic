"""Build the offline P3b sample game and export its archive.

Run from the repository root:

    python tests/fixtures/game_review/build_sample.py

Players and the judge are in-process fakes. The script does not call a
provider and does not read credentials. Log timestamps are part of the
archived bytes, so a rebuild does not reproduce the committed zip or
its revision. The reviewed snapshot is
``tests/fixtures/game_review/p3b-sample.lnomic.zip``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from src.nomic_engine.data_models import (
    ChatMessage,
    JudgeType,
    ModelDefinition,
    ModelLibrary,
    PlayerConfig,
)
from src.nomic_engine.game_creator import create_game_files, load_initial_rules
from src.nomic_engine.main import run_game, setup_logging
from tests.scripted_client import ScriptedApiClient

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT = (
    REPO_ROOT / "tests" / "fixtures" / "game_review" / "p3b-sample.lnomic.zip"
)
GAME_ID = "p3b-sample"

MODEL = ModelDefinition(
    id="gpt-5-mini",
    provider="openai",
    api_model_id="gpt-5-mini",
    env_key_name="OPENAI_API_KEY",
)

# (new_text, rationale) for each propose call of that player.
# Ada is created first and proposes on turns 1 and 3. Grace proposes
# on turn 2. The second rule asks for a start-of-turn award the engine
# does not apply; the sample review is about that archive.
ADA_PROPOSALS = (
    (
        "Players address one another by name during discussion.",
        "Using names keeps the discussion clear.",
    ),
    (
        "Players may thank the proposer during discussion.",
        "Thanks are optional and need no score change.",
    ),
)
GRACE_PROPOSALS = (
    (
        "In addition to any points awarded by other rules, at the start "
        "of each turn after this rule has taken effect, and before a "
        "proposal is made, add points equal to the move number of that "
        "turn to every player's score, once per turn.",
        "Points should rise with the length of the game.",
    ),
)


class SampleClient(ScriptedApiClient):
    """Scripted player with a fixed proposal for each of its turns."""

    def __init__(self, proposals: tuple[tuple[str, str], ...]) -> None:
        super().__init__("player", score_delta=3)
        self._proposals = proposals

    def _reply(self, phase: str, messages: list[ChatMessage]) -> str:
        if phase != "propose":
            return super()._reply(phase, messages)
        text, rationale = self._proposals[self._proposal_count]
        self._proposal_count += 1
        body = {
            "private_thoughts": "Scripted proposal.",
            "type": "ADD",
            "target_rule_id": None,
            "new_text": text,
            "rationale": rationale,
        }
        return json.dumps(body)


def _build(game_dir: Path) -> None:
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(name=name, model_id=MODEL.id, personality="friendly")
            for name in ("Ada", "Grace")
        ],
        initial_rules=load_initial_rules(),
        judge_type=JudgeType.LLM,
        judge_model=MODEL,
        target_score=100,
    )
    setup_logging(str(game_dir))
    library = ModelLibrary(models=[MODEL])
    proposals = iter((ADA_PROPOSALS, GRACE_PROPOSALS))

    def fake_player(model_config: Any, **_: Any) -> SampleClient:
        return SampleClient(next(proposals))

    def fake_judge(model_config: Any, **_: Any) -> ScriptedApiClient:
        return ScriptedApiClient("judge", score_delta=3)

    with (
        patch(
            "src.nomic_engine.main.load_model_library",
            return_value=library,
        ),
        patch("src.nomic_engine.main.validate_startup"),
        patch(
            "src.nomic_engine.players.llm_player.create_api_client",
            fake_player,
        ),
        patch(
            "src.nomic_engine.judge.llm_judge.create_api_client",
            fake_judge,
        ),
    ):
        run_game(str(game_dir), max_turns=3)


def main() -> None:
    """Create the sample game and export it with the archive CLI."""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        OUTPUT.unlink()
    with tempfile.TemporaryDirectory(prefix="p3b-sample-") as temporary:
        game_dir = Path(temporary) / GAME_ID
        _build(game_dir)
        env = os.environ.copy()
        env["PYTHONPATH"] = ".:src"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.nomic_engine.archive",
                "export",
                "--game-dir",
                str(game_dir),
                "--output",
                str(OUTPUT),
            ],
            check=True,
            cwd=REPO_ROOT,
            env=env,
        )


if __name__ == "__main__":
    main()
