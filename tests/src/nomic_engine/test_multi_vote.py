"""Offline tests for LN-36: multiple votes per player."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from src.nomic_engine.archive import export_game, verify_archive
from src.nomic_engine.core.game_loop import GameLoop
from src.nomic_engine.core.game_manager import GameManager
from src.nomic_engine.data_models import (
    CompletionResult,
    Discussion,
    GameState,
    JudgeType,
    ModelDefinition,
    ModelLibrary,
    PlayerConfig,
    Proposal,
    ProposalType,
    Rule,
    RuleStatus,
    Vote,
)
from src.nomic_engine.game_creator import create_game_files, load_initial_rules
from src.nomic_engine.judge.llm_judge import LLMJudge
from src.nomic_engine.llm.parsers import (
    parse_judge_maintain_state_response,
    parse_vote_response,
)
from src.nomic_engine.llm.prompt_builder import PromptBuilder
from src.nomic_engine.main import run_game, setup_logging
from src.nomic_engine.players.llm_player import LLMPlayer
from src.nomic_engine.votes import (
    MAX_VOTES_PER_PLAYER,
    player_vote_count,
    validate_vote_count,
    validate_vote_counts,
)
from tests.scripted_client import ScriptedApiClient

SCRIPTED_MODEL = ModelDefinition(
    id="scripted-model",
    provider="openai",
    api_model_id="scripted-model",
    env_key_name="OPENAI_API_KEY",
)


def _state(**overrides: Any) -> GameState:
    payload: dict[str, Any] = {
        "scores": {"Ada": 0, "Grace": 0},
        "current_player_name": "Ada",
        "move_number": 1,
        "turn_order": ["Ada", "Grace"],
        "next_proposal_id": 301,
        "flags": {"vote_mode": "majority"},
    }
    payload.update(overrides)
    return GameState(**payload)


def _loop(state: GameState) -> tuple[GameLoop, Mock]:
    manager = Mock(spec=GameManager)
    manager.game_state = state
    rules_manager = Mock()
    rules_manager.rules = [
        Rule(
            rule_id="101",
            text="Follow the rules.",
            status=RuleStatus.IMMUTABLE,
        )
    ]
    rules_manager.apply_proposal = Mock()
    manager.rules_manager = rules_manager
    logger = Mock()
    manager.logger = logger
    manager.save_game_state = Mock()
    manager.save_rules = Mock()
    manager.game_config = None
    return GameLoop(manager, []), manager


def test_legacy_game_state_defaults_to_one_vote() -> None:
    restored = GameState.model_validate(
        {
            "scores": {"Ada": 3, "Grace": 1},
            "current_player_name": "Ada",
            "move_number": 2,
            "turn_order": ["Ada", "Grace"],
            "next_proposal_id": 302,
        }
    )
    assert restored.vote_counts == {}
    assert player_vote_count(restored, "Ada") == 1
    assert player_vote_count(restored, "Grace") == 1


def test_legacy_saved_game_file_loads(tmp_path: Path) -> None:
    game_dir = tmp_path / "legacy"
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(name="Ada", model_id="human"),
            PlayerConfig(name="Grace", model_id="human"),
        ],
        initial_rules=load_initial_rules(),
        judge_type=JudgeType.HUMAN,
        judge_model=None,
        target_score=100,
    )
    state_path = game_dir / "game_state.json"
    data = json.loads(state_path.read_text(encoding="utf-8"))
    data.pop("vote_counts", None)
    data.pop("rng_state", None)
    state_path.write_text(json.dumps(data), encoding="utf-8")

    manager = GameManager(game_dir)
    manager.load_game()
    assert manager.game_state is not None
    assert manager.game_state.vote_counts == {}
    assert player_vote_count(manager.game_state, "Ada") == 1


@pytest.mark.parametrize(
    "value",
    [True, False, -1, 1.5, "2", None, MAX_VOTES_PER_PLAYER + 1],
)
def test_invalid_vote_counts_are_rejected(value: object) -> None:
    with pytest.raises(ValueError):
        validate_vote_count(value)
    with pytest.raises(ValueError):
        GameState.model_validate(
            {
                "scores": {"Ada": 0},
                "current_player_name": "Ada",
                "move_number": 1,
                "turn_order": ["Ada"],
                "next_proposal_id": 301,
                "vote_counts": {"Ada": value},
            }
        )


def test_zero_vote_count_is_allowed() -> None:
    state = _state(vote_counts={"Ada": 0, "Grace": 2})
    assert player_vote_count(state, "Ada") == 0
    assert player_vote_count(state, "Grace") == 2


def test_unknown_player_in_vote_counts_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown player"):
        _state(vote_counts={"Mallory": 2})
    with pytest.raises(ValueError, match="unknown player"):
        validate_vote_counts({"Mallory": 2}, known_players=["Ada"])


def test_one_vote_parser_keeps_historical_format() -> None:
    result = parse_vote_response(
        json.dumps(
            {
                "private_thoughts": "Keep it simple.",
                "public_reason": "Agreed.",
                "vote": "YES",
            }
        )
    )
    assert result["vote"] == "YES"
    assert result["yes_votes"] == 1
    assert result["no_votes"] == 0
    with pytest.raises(ValueError, match="1 vote"):
        parse_vote_response(
            json.dumps(
                {
                    "private_thoughts": "Split.",
                    "public_reason": "No.",
                    "vote": "YES",
                    "ballot": {"YES": 1, "NO": 0, "ABSTAIN": 0},
                }
            )
        )


def test_multi_vote_parser_accepts_weighted_and_split_ballots() -> None:
    weighted = parse_vote_response(
        json.dumps(
            {
                "private_thoughts": "All in.",
                "public_reason": "Yes.",
                "vote": "YES",
            }
        ),
        vote_count=3,
    )
    assert weighted["yes_votes"] == 3
    assert weighted["vote"] == "YES"

    split = parse_vote_response(
        json.dumps(
            {
                "private_thoughts": "Hedge.",
                "public_reason": "Split.",
                "ballot": {"YES": 2, "NO": 1, "ABSTAIN": 0},
            }
        ),
        vote_count=3,
    )
    assert split["yes_votes"] == 2
    assert split["no_votes"] == 1
    assert split["abstain_votes"] == 0


def test_multi_vote_parser_rejects_wrong_total() -> None:
    with pytest.raises(ValueError, match="sum to"):
        parse_vote_response(
            json.dumps(
                {
                    "private_thoughts": "Too few.",
                    "public_reason": "No.",
                    "ballot": {"YES": 1, "NO": 0, "ABSTAIN": 0},
                }
            ),
            vote_count=2,
        )


def test_default_one_vote_tally_matches_historical_counts() -> None:
    loop, _manager = _loop(_state(flags={"vote_mode": "unanimous"}))
    votes = [
        Vote(player_name="Ada", vote="YES"),
        Vote(player_name="Grace", vote="YES"),
    ]
    result = loop._tally_vote_results(votes)
    assert result.yes_count == 2
    assert result.no_count == 0
    assert result.total_votes == 2
    assert result.passed is True


def test_weighted_votes_can_decide_a_majority() -> None:
    loop, _manager = _loop(
        _state(
            flags={"vote_mode": "majority"},
            vote_counts={"Ada": 2, "Grace": 1},
        )
    )
    votes = [
        Vote(player_name="Ada", vote="YES"),
        Vote(player_name="Grace", vote="NO"),
    ]
    result = loop._tally_vote_results(votes)
    assert result.yes_count == 2
    assert result.no_count == 1
    assert result.passed is True


def test_split_votes_are_summed() -> None:
    loop, _manager = _loop(
        _state(
            flags={"vote_mode": "majority"},
            vote_counts={"Ada": 3, "Grace": 1},
        )
    )
    votes = [
        Vote(
            player_name="Ada",
            vote="YES",
            yes_votes=1,
            no_votes=2,
            abstain_votes=0,
        ),
        Vote(player_name="Grace", vote="YES"),
    ]
    result = loop._tally_vote_results(votes)
    assert result.yes_count == 2
    assert result.no_count == 2
    assert result.passed is False


def test_zero_vote_player_does_not_change_the_tally() -> None:
    loop, _manager = _loop(
        _state(
            flags={"vote_mode": "unanimous"},
            vote_counts={"Ada": 1, "Grace": 0},
        )
    )
    votes = [
        Vote(player_name="Ada", vote="YES"),
        Vote(
            player_name="Grace",
            vote="ABSTAIN",
            yes_votes=0,
            no_votes=0,
            abstain_votes=0,
        ),
    ]
    result = loop._tally_vote_results(votes)
    assert result.yes_count == 1
    assert result.abstain_count == 0
    assert result.passed is True


def test_collect_votes_skips_zero_vote_players() -> None:
    state = _state(vote_counts={"Ada": 0, "Grace": 1})
    loop, manager = _loop(state)
    ada = Mock()
    ada.player_name = "Ada"
    grace = Mock()
    grace.player_name = "Grace"
    grace.vote.return_value = Vote(player_name="Grace", vote="NO")
    proposal = Proposal(
        proposer_name="Ada",
        move_number=1,
        type=ProposalType.ADD,
        proposal_id="301",
        new_text="A rule.",
        rationale="Because.",
    )
    votes = loop._collect_votes(proposal, [ada, grace])
    ada.vote.assert_not_called()
    grace.vote.assert_called_once()
    assert votes[0].yes_votes == 0
    assert votes[0].no_votes == 0
    assert votes[0].abstain_votes == 0
    assert votes[1].no_votes == 1
    assert manager.game_state is state


def test_apply_vote_count_updates_from_maintain_state() -> None:
    state = _state()
    loop, _manager = _loop(state)
    loop._apply_engine_state_changes({"vote_counts": {"Ada": 2, "Grace": 0}})
    assert state.vote_counts == {"Ada": 2, "Grace": 0}


def test_invalid_vote_count_update_is_rejected() -> None:
    loop, _manager = _loop(_state())
    with pytest.raises(ValueError):
        loop._apply_engine_state_changes({"vote_counts": {"Ada": -3}})
    with pytest.raises(ValueError):
        parse_judge_maintain_state_response(
            json.dumps(
                {
                    "private_thoughts": "Bad.",
                    "flags": {},
                    "target_score": None,
                    "vote_counts": {"Ada": True},
                }
            ),
            valid_players=["Ada", "Grace"],
        )


def test_judge_retries_invalid_vote_count_update() -> None:
    state = _state()
    manager = Mock()
    manager.game_state = state
    prompt_builder = Mock()
    prompt_builder.build_judge_maintain_state_prompt.return_value = Mock(
        role="user", content="maintain"
    )
    api_client = Mock()
    bad = json.dumps(
        {
            "private_thoughts": "bad",
            "flags": {},
            "target_score": None,
            "vote_counts": {"Ada": -1},
        }
    )
    good = json.dumps(
        {
            "private_thoughts": "ok",
            "flags": {},
            "target_score": None,
            "vote_counts": {"Ada": 2},
        }
    )
    api_client.get_completion.side_effect = [
        CompletionResult(text=bad, raw_response=None, client_latency_ms=0),
        CompletionResult(text=good, raw_response=None, client_latency_ms=0),
    ]
    judge = LLMJudge(
        SCRIPTED_MODEL, prompt_builder=prompt_builder, api_client=api_client
    )
    from src.nomic_engine.data_models import ChatMessage

    judge.turn_history = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="veto"),
    ]
    updates = judge.maintain_state(
        manager,
        Proposal(
            proposer_name="Ada",
            move_number=1,
            type=ProposalType.ADD,
            proposal_id="301",
            new_text="Rule",
        ),
        None,
        "Rule",
    )
    assert updates["vote_counts"] == {"Ada": 2}
    assert api_client.get_completion.call_count == 2


def test_llm_player_retries_invalid_multi_vote_ballot() -> None:
    state = _state(vote_counts={"Ada": 2, "Grace": 1})
    model = ModelDefinition(
        id="local",
        provider="local",
        api_model_id="http://localhost:11434",
        env_key_name=None,
    )
    with (
        patch("src.nomic_engine.players.llm_player.create_api_client"),
        patch("src.nomic_engine.players.llm_player.PromptBuilder"),
    ):
        player = LLMPlayer("Ada", model)
        player.prompt_builder.build_vote_instruction.return_value = Mock(
            role="user", content="vote"
        )
        player.prompt_builder.build_discusser_system_message.return_value = (
            Mock(role="system", content="sys"),
            Mock(role="user", content="discuss"),
        )
        player.turn_history = []
    bad = json.dumps(
        {
            "private_thoughts": "bad",
            "public_reason": "bad",
            "ballot": {"YES": 1, "NO": 0, "ABSTAIN": 0},
        }
    )
    good = json.dumps(
        {
            "private_thoughts": "split",
            "public_reason": "hedge",
            "ballot": {"YES": 1, "NO": 1, "ABSTAIN": 0},
        }
    )
    player.api_client.get_completion.side_effect = [
        CompletionResult(text=bad, raw_response=None, client_latency_ms=0),
        CompletionResult(text=good, raw_response=None, client_latency_ms=0),
    ]
    vote = player.vote(
        Proposal(
            proposer_name="Grace",
            move_number=1,
            type=ProposalType.ADD,
            proposal_id="301",
            new_text="Rule",
        ),
        state,
        [],
    )
    assert vote.yes_votes == 1
    assert vote.no_votes == 1
    assert player.api_client.get_completion.call_count == 2


def test_zero_vote_llm_player_skips_the_model() -> None:
    state = _state(vote_counts={"Ada": 0, "Grace": 1})
    model = ModelDefinition(
        id="local",
        provider="local",
        api_model_id="http://localhost:11434",
        env_key_name=None,
    )
    with patch("src.nomic_engine.players.llm_player.create_api_client"):
        player = LLMPlayer("Ada", model)
    vote = player.vote(
        Proposal(
            proposer_name="Grace",
            move_number=1,
            type=ProposalType.ADD,
            proposal_id="301",
            new_text="Rule",
        ),
        state,
        [],
    )
    assert vote.yes_votes == 0
    player.api_client.get_completion.assert_not_called()


def test_multi_vote_prompt_tells_player_the_allowance() -> None:
    builder = PromptBuilder()
    state = _state(vote_counts={"Ada": 2, "Grace": 1})
    message = builder.build_vote_instruction(
        proposal=Proposal(
            proposer_name="Grace",
            move_number=1,
            type=ProposalType.ADD,
            proposal_id="301",
            new_text="Rule",
            rationale="Because.",
        ),
        discussions=[Discussion(player_name="Ada", text="Hmm.")],
        rules=[],
        player_name="Ada",
        personality="none",
        game_state=state,
    )
    assert "You hold 2 votes" in message.content
    one_vote = builder.build_vote_instruction(
        proposal=Proposal(
            proposer_name="Grace",
            move_number=1,
            type=ProposalType.ADD,
            proposal_id="301",
            new_text="Rule",
            rationale="Because.",
        ),
        discussions=[],
        rules=[],
        player_name="Grace",
        personality="none",
        game_state=state,
    )
    assert "You hold 2 votes" not in one_vote.content
    assert '"vote": Exactly one of: "YES" or "NO"' in one_vote.content


def test_transcript_and_log_record_weighted_ballots() -> None:
    state = _state(vote_counts={"Ada": 2, "Grace": 1})
    loop, manager = _loop(state)
    proposal = Proposal(
        proposer_name="Ada",
        move_number=1,
        type=ProposalType.ADD,
        proposal_id="301",
        new_text="A rule.",
        rationale="Because.",
    )
    votes = [
        Vote(
            player_name="Ada",
            vote="YES",
            yes_votes=2,
            no_votes=0,
            abstain_votes=0,
            reason="All in.",
        ),
        Vote(
            player_name="Grace",
            vote="NO",
            yes_votes=0,
            no_votes=1,
            abstain_votes=0,
        ),
    ]
    result = loop._tally_vote_results(votes)
    transcript = loop._format_transcript(
        proposal,
        votes,
        result.passed,
        True,
        {"veto": False, "reason": None, "private_thoughts": None},
        {"private_thoughts": None, "score_adjustments": []},
        [],
        manager.rules_manager.rules,
        state_updates={"vote_counts": {"Ada": 3}},
    )
    assert "YES 2 (2 votes)" in transcript
    assert "**Vote Tally:** YES=2 NO=1 ABSTAIN=0 TOTAL=3" in transcript
    assert "**Vote count `Ada`:** 3" in transcript

    judge = Mock()
    judge.get_veto.return_value = {
        "veto": False,
        "reason": None,
        "private_thoughts": None,
    }
    judge.assess_scores.return_value = {
        "private_thoughts": None,
        "score_adjustments": [],
    }
    judge.maintain_state.return_value = {}
    loop.judge = judge
    loop._resolve_turn(proposal, votes, [])
    event_types = [
        call.args[0] for call in manager.logger.log_event.call_args_list
    ]
    assert "vote_tally" in event_types
    payload = next(
        call.args[1]
        for call in manager.logger.log_event.call_args_list
        if call.args[0] == "vote_tally"
    )
    assert payload["yes_count"] == 2
    assert payload["total_votes"] == 3
    assert payload["ballots"][0]["yes_votes"] == 2


@contextmanager
def _file_log(game_dir: Path) -> Iterator[None]:
    """Attach the production game-log handler, then remove it."""
    root = logging.getLogger()
    before = list(root.handlers)
    level = root.level
    setup_logging(str(game_dir))
    try:
        yield
    finally:
        for handler in list(root.handlers):
            if handler not in before:
                handler.close()
                root.removeHandler(handler)
        root.setLevel(level)


def _run_scripted(game_dir: Path, max_turns: int) -> None:
    library = ModelLibrary(models=[SCRIPTED_MODEL])

    def fake_player(model_config: Any, **_: Any) -> ScriptedApiClient:
        return ScriptedApiClient("player", score_delta=3)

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
        _file_log(game_dir),
    ):
        run_game(str(game_dir), max_turns=max_turns)


def test_scripted_multi_vote_game_records_archive_evidence(
    tmp_path: Path,
) -> None:
    game_dir = tmp_path / "multi-vote"
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(
                name=name, model_id="scripted-model", personality="none"
            )
            for name in ("Ada", "Grace")
        ],
        initial_rules=load_initial_rules(),
        judge_type=JudgeType.LLM,
        judge_model=SCRIPTED_MODEL,
        target_score=100,
    )
    state_path = game_dir / "game_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["vote_counts"] = {"Ada": 2, "Grace": 2}
    state["flags"]["vote_mode"] = "majority"
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    _run_scripted(game_dir, max_turns=1)

    transcript = (game_dir / "game_transcript.md").read_text(encoding="utf-8")
    assert "YES 2 (2 votes)" in transcript
    assert "**Vote Tally:** YES=4 NO=0 ABSTAIN=0 TOTAL=4" in transcript

    log_text = (game_dir / "game_log.jsonl").read_text(encoding="utf-8")
    assert "vote_tally" in log_text
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["vote_counts"] == {"Ada": 2, "Grace": 2}

    archive_path = tmp_path / "multi-vote.lnomic.zip"
    export_game(game_dir, archive_path)
    verified = verify_archive(archive_path)
    assert verified is not None
    import zipfile

    with zipfile.ZipFile(archive_path) as archive:
        archived_state = json.loads(
            archive.read("game/game_state.json").decode("utf-8")
        )
        archived_transcript = archive.read("game/game_transcript.md").decode(
            "utf-8"
        )
        archived_log = archive.read("game/game_log.jsonl").decode("utf-8")
    assert archived_state["vote_counts"] == {"Ada": 2, "Grace": 2}
    assert "YES 2 (2 votes)" in archived_transcript
    assert "vote_tally" in archived_log
