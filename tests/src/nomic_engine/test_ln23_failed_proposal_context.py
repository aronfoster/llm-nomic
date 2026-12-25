"""LN-23: a failed vote must still give the judge its turn context.

``GameLoop._get_judge_decisions`` skips ``get_veto`` when the vote
fails and calls ``assess_scores`` directly. ``turn_history`` used to
be seeded only inside ``get_veto``, so scoring and the following
memory update saw a bare score prompt and then overwrote judge memory.

These tests run one real turn through ``GameLoop`` and ``LLMJudge``.
Players and the judge are answered by an in-process scripted client.
Nothing here calls a provider.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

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
from src.nomic_engine.llm import prompts as llm_prompts
from src.nomic_engine.players.llm_player import LLMPlayer
from tests.scripted_client import ScriptedApiClient

SCRIPTED_MODEL = ModelDefinition(
    id="scripted-model",
    provider="openai",
    api_model_id="scripted-model",
    env_key_name="OPENAI_API_KEY",
)
PLAYERS = ("Ada", "Grace")
PRIOR_MEMORY = (
    "# Judge memory\n\n"
    "LN23-PRIOR-JUDGE-MEMORY-SENTINEL\n\n"
    "Earlier rulings stay in force.\n"
)
JUDGE_MEMORY_REPLY = (
    "LN23-PRIOR-JUDGE-MEMORY-SENTINEL remains recorded "
    "after this turn's scoring."
)
PROPOSAL_SENTINEL = "LN23-PROPOSAL-SENTINEL"
DISCUSSION_SENTINEL = "LN23-DISCUSSION-SENTINEL"
VOTE_SENTINEL = "LN23-VOTE-SENTINEL"
RULE_SENTINEL = "All players must always abide by all the rules then in effect"
START_SCORES = {"Ada": 11, "Grace": 2}
FAILED_DELTA = 5
PASSED_DELTA = 3


class RecordingClient:
    """Scripted client that keeps every prompt it was shown."""

    def __init__(
        self,
        *,
        vote: str,
        revise_action: str,
        score_delta: int,
        award_on_failure: bool,
        memory_reply: str,
    ) -> None:
        self.vote = vote
        self.revise_action = revise_action
        self.score_delta = score_delta
        self.award_on_failure = award_on_failure
        self.memory_reply = memory_reply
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
            text=self._reply(phase, messages),
            raw_response=None,
            client_latency_ms=0,
        )

    def _reply(self, phase: str, messages: list[ChatMessage]) -> str:
        if phase == "memory":
            return self.memory_reply
        body: dict[str, Any]
        if phase == "propose":
            body = {
                "private_thoughts": "Scripted proposal.",
                "type": "ADD",
                "target_rule_id": None,
                "new_text": PROPOSAL_SENTINEL,
                "rationale": "The judge should see this proposal.",
            }
        elif phase == "discuss":
            body = {
                "private_thoughts": "Scripted discussion.",
                "discussion_text": DISCUSSION_SENTINEL,
            }
        elif phase == "revise":
            body = {
                "private_thoughts": "Scripted revision.",
                "action": self.revise_action,
                "new_text": None,
                "rationale": None,
            }
        elif phase == "vote":
            body = {
                "private_thoughts": "Scripted vote.",
                "public_reason": VOTE_SENTINEL,
                "vote": self.vote,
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
                "score_adjustments": self._adjustments(messages),
            }
        else:
            body = {
                "private_thoughts": "No engine change.",
                "flags": {},
                "target_score": None,
            }
        return json.dumps(body)

    def _adjustments(
        self, messages: list[ChatMessage]
    ) -> list[dict[str, Any]]:
        prompt = messages[-1].content
        if "**FAILED**" in prompt and not self.award_on_failure:
            return []
        return [
            {
                "player": "Ada",
                "delta": self.score_delta,
                "reason": "LN23 scripted award",
            }
        ]


def _phases(client: RecordingClient) -> list[str]:
    return [phase for phase, _ in client.calls]


def _run_turn(
    tmp_path: Path,
    *,
    vote: str,
    revise_action: str,
    score_delta: int,
    award_on_failure: bool,
    withdrawal_policy: WithdrawalPolicy | None = None,
) -> tuple[LLMJudge, RecordingClient, RecordingClient, Path]:
    """Create a disposable game and run one scripted turn."""
    game_dir = tmp_path / "ln23-game"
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
    manager.game_state.scores = dict(START_SCORES)
    if withdrawal_policy is not None:
        manager.game_config.withdrawal_policy = withdrawal_policy
    memory_path = manager.memory_manager.get_memory_path("Judge")
    memory_path.write_text(PRIOR_MEMORY, encoding="utf-8")

    player_client = RecordingClient(
        vote=vote,
        revise_action=revise_action,
        score_delta=score_delta,
        award_on_failure=award_on_failure,
        memory_reply=("Player memory note that is long enough to be stored."),
    )
    judge_client = RecordingClient(
        vote=vote,
        revise_action=revise_action,
        score_delta=score_delta,
        award_on_failure=award_on_failure,
        memory_reply=JUDGE_MEMORY_REPLY,
    )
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
    GameLoop(manager, players, judge).run_turn()
    return judge, judge_client, player_client, game_dir


def _saved_scores(game_dir: Path) -> dict[str, int]:
    state = GameState.model_validate_json(
        (game_dir / "game_state.json").read_text(encoding="utf-8")
    )
    return dict(state.scores)


def _judge_memory(game_dir: Path) -> str:
    return (game_dir / "memories" / "Judge_MEMORY.md").read_text(
        encoding="utf-8"
    )


def _assert_turn_context(system: str) -> None:
    """The seeded system message carries this turn, not a bare prompt."""
    assert system.startswith(llm_prompts.JUDGE_SYSTEM_PROMPT)
    assert system.count(llm_prompts.JUDGE_SYSTEM_PROMPT) == 1
    assert system.count("=== ALL CURRENT RULES ===") == 1
    assert RULE_SENTINEL in system
    assert system.count(PROPOSAL_SENTINEL) == 1
    assert "**Proposer:** Ada" in system
    assert f"**Grace:** {DISCUSSION_SENTINEL}" in system
    assert f"- Ada: NO | Reason: {VOTE_SENTINEL}" in system
    assert f"- Grace: NO | Reason: {VOTE_SENTINEL}" in system
    assert "- Ada: 11" in system
    assert "- Grace: 2" in system
    assert "=== YOUR PRIVATE MEMORY ===" in system
    assert system.count("LN23-PRIOR-JUDGE-MEMORY-SENTINEL") == 1


def test_failed_vote_scores_with_full_context_and_persists_delta(
    tmp_path: Path,
) -> None:
    """No veto call; assess_scores sees the full turn and the award sticks."""
    _judge, judge_client, _players, game_dir = _run_turn(
        tmp_path,
        vote="NO",
        revise_action="KEEP",
        score_delta=FAILED_DELTA,
        award_on_failure=True,
    )

    assert _phases(judge_client) == ["judge_score", "memory"]
    score_messages = judge_client.calls[0][1]
    assert [message.role for message in score_messages] == ["system", "user"]
    _assert_turn_context(score_messages[0].content)
    assert "**FAILED**" in score_messages[1].content
    assert score_messages[0].content.count("=== ALL CURRENT RULES ===") == 1

    assert _saved_scores(game_dir) == {
        "Ada": START_SCORES["Ada"] + FAILED_DELTA,
        "Grace": START_SCORES["Grace"],
    }
    rules = (game_dir / "rules.jsonl").read_text(encoding="utf-8")
    assert PROPOSAL_SENTINEL not in rules


def test_memory_update_after_failed_vote_keeps_prior_memory(
    tmp_path: Path,
) -> None:
    """The memory call sees the seeded turn plus the scoring exchange."""
    judge, judge_client, _players, game_dir = _run_turn(
        tmp_path,
        vote="NO",
        revise_action="KEEP",
        score_delta=FAILED_DELTA,
        award_on_failure=True,
    )

    memory_messages = judge_client.calls[1][1]
    assert [message.role for message in memory_messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert memory_messages[0] is judge_client.calls[0][1][0]
    assert memory_messages[0] is judge.turn_history[0]
    _assert_turn_context(memory_messages[0].content)
    assert "**FAILED**" in memory_messages[1].content
    assert "LN23 scripted award" in memory_messages[2].content
    assert '"delta": 5' in memory_messages[2].content
    assert "Update your private memory." in memory_messages[3].content
    joined = "\n".join(message.content for message in memory_messages)
    assert joined.count("=== ALL CURRENT RULES ===") == 1
    assert joined.count(PROPOSAL_SENTINEL) == 1
    assert sum(message.role == "system" for message in memory_messages) == 1

    assert _judge_memory(game_dir) == JUDGE_MEMORY_REPLY
    assert "LN23-PRIOR-JUDGE-MEMORY-SENTINEL" in _judge_memory(game_dir)


def test_passed_proposal_does_not_duplicate_turn_history(
    tmp_path: Path,
) -> None:
    """get_veto still seeds once; later calls only append."""
    judge, judge_client, _players, game_dir = _run_turn(
        tmp_path,
        vote="YES",
        revise_action="KEEP",
        score_delta=PASSED_DELTA,
        award_on_failure=False,
    )

    assert _phases(judge_client) == [
        "judge_veto",
        "judge_score",
        "judge_maintain_state",
        "memory",
    ]
    systems = [messages[0] for _phase, messages in judge_client.calls]
    assert all(message.role == "system" for message in systems)
    assert all(message is systems[0] for message in systems)
    for _phase, messages in judge_client.calls:
        assert sum(message.role == "system" for message in messages) == 1
    system = judge.turn_history[0].content
    assert system.count("=== ALL CURRENT RULES ===") == 1
    assert system.count(llm_prompts.JUDGE_SYSTEM_PROMPT) == 1
    assert system.count(PROPOSAL_SENTINEL) == 1
    assert "LN23-PRIOR-JUDGE-MEMORY-SENTINEL" in system
    assert [message.role for message in judge.turn_history] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert "Review the proposal outcome." in judge.turn_history[1].content
    assert "Assign score changes" in judge.turn_history[3].content
    assert "**PASSED**" in judge.turn_history[3].content
    assert "Review the rule change" in judge.turn_history[5].content

    assert _saved_scores(game_dir) == {
        "Ada": START_SCORES["Ada"] + PASSED_DELTA,
        "Grace": START_SCORES["Grace"],
    }
    rules = (game_dir / "rules.jsonl").read_text(encoding="utf-8")
    assert PROPOSAL_SENTINEL in rules


def test_withdrawal_does_not_call_judge_or_rewrite_memory(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A withdrawal never reaches veto, scoring, or a judge memory write.

    ``run_turn`` returns before the vote when the proposer withdraws, so
    ``_get_judge_decisions`` (and therefore ``get_veto`` and
    ``assess_scores``) does not run. With the forfeit policy the turn
    then calls ``_update_all_memories``. ``LLMJudge.update_memory``
    returns before any provider call because the judge recorded no
    turn responses, and ``Judge_MEMORY.md`` is left unchanged. The
    empty cache is expected, so the skip is not a warning (LN-40).

    The default retry policy does the same on the attempt that exhausts
    retries. Earlier retry attempts return before ``_update_all_memories``
    as well as before the vote. Neither path needs a history seed.
    """
    with caplog.at_level(logging.DEBUG):
        judge, judge_client, player_client, game_dir = _run_turn(
            tmp_path,
            vote="NO",
            revise_action="WITHDRAW",
            score_delta=FAILED_DELTA,
            award_on_failure=True,
            withdrawal_policy=WithdrawalPolicy.FORFEIT,
        )

    assert judge_client.calls == []
    assert judge.turn_history == []
    assert judge._judge_turn_responses == []
    player_phases = _phases(player_client)
    assert "vote" not in player_phases
    assert "propose" in player_phases
    assert "revise" in player_phases
    assert "memory" in player_phases
    assert "no turn responses cached" not in caplog.text
    warning_records = [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING
        and "skipping memory update" in record.getMessage()
    ]
    assert warning_records == []
    assert _judge_memory(game_dir) == PRIOR_MEMORY
    assert _saved_scores(game_dir) == START_SCORES
