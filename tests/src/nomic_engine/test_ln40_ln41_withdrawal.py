"""LN-40 and LN-41: withdrawn turns stay in the transcript, IDs stay unique.

A forfeit withdrawal used to omit ``MOVE #N`` from ``game_transcript.md``
and reuse that turn's proposal ID on the next turn. These tests run two
scripted turns through ``GameLoop`` with an LLM judge. Nothing here
calls a provider.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.nomic_engine.constants import GAME_LOG_FILE, GAME_TRANSCRIPT_FILE
from src.nomic_engine.core.game_loop import GameLoop
from src.nomic_engine.core.game_manager import GameManager
from src.nomic_engine.data_models import (
    ChatMessage,
    CompletionResult,
    GameState,
    JudgeType,
    ModelDefinition,
    PlayerConfig,
    WithdrawalPolicy,
)
from src.nomic_engine.game_creator import create_game_files, load_initial_rules
from src.nomic_engine.judge.llm_judge import LLMJudge
from src.nomic_engine.players.llm_player import LLMPlayer
from tests.scripted_client import ScriptedApiClient

SCRIPTED_MODEL = ModelDefinition(
    id="scripted-model",
    provider="openai",
    api_model_id="scripted-model",
    env_key_name="OPENAI_API_KEY",
)
PLAYERS = ("Ada", "Grace")
WITHDRAWN_TEXT = "LN40-WITHDRAWN-PROPOSAL"
KEPT_TEXT = "LN41-NEXT-TURN-PROPOSAL"
DISCUSSION_TEXT = "LN40-DISCUSSION"
PRIOR_MEMORY = (
    "# Judge memory\n\n"
    "LN40-PRIOR-JUDGE-MEMORY\n\n"
    "Earlier rulings stay in force.\n"
)


class RecordingClient:
    """Scripted client that can withdraw on the first revision only."""

    def __init__(self, *, withdraw_first_revision: bool) -> None:
        self.withdraw_first_revision = withdraw_first_revision
        self.revise_calls = 0
        self.calls: list[tuple[str, list[ChatMessage]]] = []

    def get_completion(
        self,
        messages: list[ChatMessage],
        *,
        use_cache_control: bool = True,
    ) -> CompletionResult:
        del use_cache_control
        phase = ScriptedApiClient.phase_of(messages[-1].content)
        self.calls.append((phase, list(messages)))
        return CompletionResult(
            text=self._reply(phase),
            raw_response=None,
            client_latency_ms=0,
        )

    def _reply(self, phase: str) -> str:
        body: dict[str, Any]
        if phase == "memory":
            return "LN40 player memory note that is long enough to be stored."
        if phase == "propose":
            text = WITHDRAWN_TEXT if self.revise_calls == 0 else KEPT_TEXT
            body = {
                "private_thoughts": "Scripted proposal.",
                "type": "ADD",
                "target_rule_id": None,
                "new_text": text,
                "rationale": "Scripted rationale.",
            }
        elif phase == "discuss":
            body = {
                "private_thoughts": "Scripted discussion.",
                "discussion_text": DISCUSSION_TEXT,
            }
        elif phase == "revise":
            self.revise_calls += 1
            withdraw = self.withdraw_first_revision and self.revise_calls == 1
            body = {
                "private_thoughts": "Scripted revision.",
                "action": "WITHDRAW" if withdraw else "KEEP",
                "new_text": None,
                "rationale": None,
            }
        elif phase == "vote":
            body = {
                "private_thoughts": "Scripted vote.",
                "public_reason": "Aye.",
                "vote": "YES",
            }
        elif phase == "judge_veto":
            body = {
                "private_thoughts": "Nothing to veto.",
                "veto": False,
                "reason": "Legal.",
            }
        elif phase == "judge_score":
            body = {
                "private_thoughts": "Scripted score.",
                "score_adjustments": [],
            }
        else:
            body = {
                "private_thoughts": "No engine change.",
                "flags": {},
                "target_score": None,
            }
        return json.dumps(body)


def _phases(client: RecordingClient) -> list[str]:
    return [phase for phase, _ in client.calls]


def _make_game(tmp_path: Path) -> tuple[GameManager, Path]:
    game_dir = tmp_path / "ln40-game"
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
        target_score=100,
    )
    manager = GameManager(game_dir)
    manager.load_game()
    assert manager.game_state is not None
    assert manager.game_config is not None
    assert manager.memory_manager is not None
    manager.game_config.withdrawal_policy = WithdrawalPolicy.FORFEIT
    manager.game_config.max_withdrawal_retries = 0
    memory_path = manager.memory_manager.get_memory_path("Judge")
    memory_path.write_text(PRIOR_MEMORY, encoding="utf-8")
    return manager, game_dir


def _players_and_judge(
    manager: GameManager,
    player_client: RecordingClient,
    judge_client: RecordingClient,
) -> tuple[list[LLMPlayer], LLMJudge]:
    with patch(
        "src.nomic_engine.players.llm_player.create_api_client",
        return_value=player_client,
    ):
        players = [
            LLMPlayer(
                name,
                SCRIPTED_MODEL,
                "none",
                memory_manager=manager.memory_manager,
            )
            for name in PLAYERS
        ]
    judge = LLMJudge(
        SCRIPTED_MODEL,
        api_client=judge_client,
        memory_manager=manager.memory_manager,
    )
    return players, judge


def _saved_state(game_dir: Path) -> GameState:
    return GameState.model_validate_json(
        (game_dir / "game_state.json").read_text(encoding="utf-8")
    )


def test_forfeit_withdrawal_is_logged_and_next_id_is_not_reused(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Turn 1 withdraws proposal 301; turn 2 must receive 302.

    LN-40: ``game_transcript.md`` keeps ``MOVE #1`` with the proposer,
    proposal, discussion, withdrawal/forfeit outcome, and scores, and
    the judge does not warn that no turn responses were cached.
    LN-41: proposal 301 is consumed, so turn 2 is assigned 302 in the
    transcript and in ``game_state.json``.
    """
    manager, game_dir = _make_game(tmp_path)
    player_client = RecordingClient(withdraw_first_revision=True)
    judge_client = RecordingClient(withdraw_first_revision=True)
    players, judge = _players_and_judge(manager, player_client, judge_client)
    loop = GameLoop(manager, players, judge)

    with caplog.at_level(logging.DEBUG):
        loop.run_turn()

        transcript_after_withdraw = (
            game_dir / GAME_TRANSCRIPT_FILE
        ).read_text(encoding="utf-8")
        state_after_withdraw = _saved_state(game_dir)

        loop.run_turn()

    transcript = (game_dir / GAME_TRANSCRIPT_FILE).read_text(encoding="utf-8")
    state = _saved_state(game_dir)
    game_log_path = game_dir / GAME_LOG_FILE
    game_log = (
        game_log_path.read_text(encoding="utf-8")
        if game_log_path.exists()
        else ""
    )

    assert "## MOVE #1" in transcript_after_withdraw
    assert "## MOVE #1 (Withdrawn Proposal)" in transcript_after_withdraw
    assert "**Proposal ID:** 301" in transcript_after_withdraw
    assert "**Proposer:** Ada" in transcript_after_withdraw
    assert WITHDRAWN_TEXT in transcript_after_withdraw
    assert DISCUSSION_TEXT in transcript_after_withdraw
    assert "**Result:** WITHDRAWN" in transcript_after_withdraw
    assert "**Outcome:** Turn forfeited" in transcript_after_withdraw
    assert "### Scores" in transcript_after_withdraw
    assert "- **Ada:** 0" in transcript_after_withdraw
    assert "- **Grace:** 0" in transcript_after_withdraw
    assert "## MOVE #2" not in transcript_after_withdraw

    assert state_after_withdraw.move_number == 2
    assert state_after_withdraw.current_player_name == "Grace"
    assert state_after_withdraw.next_proposal_id == 302

    assert "no turn responses cached" not in caplog.text
    assert not any(
        record.levelno >= logging.WARNING
        and "skipping memory update" in record.getMessage()
        for record in caplog.records
    )
    assert judge_client.calls != []
    assert "vote" in _phases(player_client)

    assert "## MOVE #1" in transcript
    assert "## MOVE #2" in transcript
    move_one, move_two = transcript.split("## MOVE #2", maxsplit=1)
    assert "**Proposal ID:** 301" in move_one
    assert "**Proposal ID:** 302" in move_two
    assert KEPT_TEXT in move_two
    assert "**Proposal ID:** 301" not in move_two

    assert state.next_proposal_id == 303
    assert '"next_proposal_id": 303' in (
        game_dir / "game_state.json"
    ).read_text(encoding="utf-8")

    # When prompt-input evidence is present, it records both IDs.
    # GameLoop tests that do not install the JSON log handler still
    # prove uniqueness through the transcript and game_state.json.
    if game_log.strip():
        assert "301" in game_log
        assert "302" in game_log
