"""GameLoop, judge, and persistence tests for dynamic turn structure."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from src.nomic_engine.archive import (
    export_game,
    import_archive,
    verify_archive,
)
from src.nomic_engine.constants import (
    GAME_STATE_FILE,
    TURN_STRUCTURE_FILE,
)
from src.nomic_engine.core.game_loop import GameLoop
from src.nomic_engine.core.game_manager import GameManager
from src.nomic_engine.data_models import (
    CompletionResult,
    Discussion,
    GameState,
    JudgeType,
    ModelDefinition,
    PlayerConfig,
    Proposal,
    ProposalType,
    Rule,
    RuleStatus,
    Vote,
)
from src.nomic_engine.game_creator import create_game_files, load_initial_rules
from src.nomic_engine.judge.llm_judge import LLMJudge
from src.nomic_engine.llm.parsers import parse_judge_maintain_state_response
from src.nomic_engine.main import setup_logging
from src.nomic_engine.turn_structure import (
    default_turn_structure,
    parse_turn_structure,
    save_turn_structure,
    turn_structure_payload,
)


@contextmanager
def _file_log(game_dir: Path) -> Iterator[None]:
    """Attach the production game-log handler, then remove it."""
    root = logging.getLogger()
    before = list(root.handlers)
    setup_logging(str(game_dir))
    try:
        yield
    finally:
        for handler in list(root.handlers):
            if handler not in before:
                root.removeHandler(handler)
                handler.close()


_RULES = [
    Rule(
        rule_id="101",
        text="All players must follow the rules.",
        status=RuleStatus.IMMUTABLE,
    ),
    Rule(
        rule_id="201",
        text="Players may propose rule changes.",
        status=RuleStatus.MUTABLE,
    ),
]


def _players() -> list[Mock]:
    players: list[Mock] = []
    for name in ("Alice", "Bob"):
        player = Mock()
        player.player_name = name
        player.propose = Mock(
            return_value=Proposal(
                proposer_name=name,
                move_number=1,
                type=ProposalType.ADD,
                new_text="New rule text.",
                rationale="This is a good idea.",
            )
        )
        player.discuss = Mock(
            return_value=Discussion(
                player_name=name,
                text=f"{name} discusses",
                private_thoughts=None,
            )
        )
        player.revise = Mock(side_effect=lambda proposal, **kwargs: proposal)
        player.vote = Mock(
            return_value=Vote(player_name=name, vote="YES", reason="ok")
        )
        player.begin_discussion_turn = Mock()
        player.on_proposal_updated = Mock()
        player.note_withdrawal_for_retry = Mock()
        players.append(player)
    return players


def _judge(state_updates: dict | None = None) -> Mock:
    judge = Mock()
    judge.get_veto = Mock(
        return_value={"veto": False, "reason": None, "private_thoughts": None}
    )
    judge.assess_scores = Mock(
        return_value={"private_thoughts": None, "score_adjustments": []}
    )
    judge.maintain_state = Mock(return_value=state_updates or {})
    return judge


def _write_minimal_game(game_dir: Path, *, with_structure: bool) -> None:
    game_dir.mkdir(parents=True, exist_ok=True)
    (game_dir / "config.yml").write_text(
        yaml.safe_dump(
            {
                "players": [
                    {"name": "Alice", "model_id": "human"},
                    {"name": "Bob", "model_id": "human"},
                ],
                "judge_type": "human",
            }
        ),
        encoding="utf-8",
    )
    state = GameState(
        scores={"Alice": 0, "Bob": 0},
        current_player_name="Alice",
        move_number=1,
        turn_order=["Alice", "Bob"],
        next_proposal_id=301,
        flags={"vote_mode": "unanimous"},
    )
    (game_dir / GAME_STATE_FILE).write_text(
        state.model_dump_json(indent=2), encoding="utf-8"
    )
    rules_path = game_dir / "rules.jsonl"
    with rules_path.open("w", encoding="utf-8") as handle:
        for rule in _RULES:
            handle.write(rule.model_dump_json() + "\n")
    (game_dir / "game_transcript.md").touch()
    (game_dir / "game_log.jsonl").touch()
    if with_structure:
        save_turn_structure(
            game_dir / TURN_STRUCTURE_FILE, default_turn_structure()
        )


def test_create_game_writes_default_turn_structure(tmp_path: Path) -> None:
    game_dir = tmp_path / "created"
    create_game_files(
        game_dir,
        [
            PlayerConfig(name="Alice", model_id="human"),
            PlayerConfig(name="Bob", model_id="human"),
        ],
        _RULES,
        JudgeType.HUMAN,
        None,
        None,
    )
    path = game_dir / TURN_STRUCTURE_FILE
    assert path.is_file()
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert [step["kind"] for step in loaded["steps"]] == [
        "propose",
        "discuss",
        "revise",
        "vote",
        "resolve",
    ]


def test_legacy_game_without_file_loads_default(tmp_path: Path) -> None:
    game_dir = tmp_path / "legacy"
    _write_minimal_game(game_dir, with_structure=False)
    manager = GameManager(game_dir)
    manager.load_game()
    assert manager.turn_structure is not None
    assert manager.turn_structure.step_kinds() == (
        default_turn_structure().step_kinds()
    )
    assert not (game_dir / TURN_STRUCTURE_FILE).exists()


def test_default_sequence_runs_standard_phases(tmp_path: Path) -> None:
    game_dir = tmp_path / "default-run"
    _write_minimal_game(game_dir, with_structure=True)
    manager = GameManager(game_dir)
    manager.load_game()
    players = _players()
    loop = GameLoop(manager, players, _judge())
    assert loop.run_turn() is False
    players[0].propose.assert_called_once()
    players[0].revise.assert_called_once()
    players[1].discuss.assert_called_once()
    players[0].vote.assert_called_once()
    players[1].vote.assert_called_once()


def test_skip_revise_goes_from_discuss_to_vote(tmp_path: Path) -> None:
    game_dir = tmp_path / "skip-revise"
    _write_minimal_game(game_dir, with_structure=False)
    save_turn_structure(
        game_dir / TURN_STRUCTURE_FILE,
        parse_turn_structure(
            {
                "steps": [
                    {"kind": "propose"},
                    {"kind": "discuss"},
                    {"kind": "vote"},
                    {"kind": "resolve"},
                ]
            }
        ),
    )
    manager = GameManager(game_dir)
    manager.load_game()
    players = _players()
    loop = GameLoop(manager, players, _judge())
    loop.run_turn()
    players[0].revise.assert_not_called()
    players[0].vote.assert_called_once()


def test_post_vote_discussion_round_runs_after_vote(tmp_path: Path) -> None:
    game_dir = tmp_path / "post-vote"
    _write_minimal_game(game_dir, with_structure=False)
    save_turn_structure(
        game_dir / TURN_STRUCTURE_FILE,
        parse_turn_structure(
            {
                "steps": [
                    {"kind": "propose"},
                    {"kind": "discuss"},
                    {"kind": "revise"},
                    {"kind": "vote"},
                    {
                        "kind": "discuss",
                        "label": "Post-vote discussion",
                        "guidance": "Discuss the vote outcome.",
                    },
                    {"kind": "resolve"},
                ]
            }
        ),
    )
    manager = GameManager(game_dir)
    manager.load_game()
    players = _players()
    call_order: list[str] = []
    players[0].vote.side_effect = lambda **kwargs: (
        call_order.append("vote")
        or Vote(player_name="Alice", vote="YES", reason="ok")
    )
    players[1].vote.side_effect = lambda **kwargs: (
        call_order.append("vote")
        or Vote(player_name="Bob", vote="YES", reason="ok")
    )
    original_discuss = players[0].discuss

    def alice_discuss(**kwargs: object) -> Discussion:
        call_order.append("discuss")
        return Discussion(
            player_name="Alice",
            text="after vote",
            private_thoughts=None,
        )

    players[0].discuss = Mock(side_effect=alice_discuss)
    players[0].continue_discussion_turn = Mock()
    players[1].continue_discussion_turn = Mock()
    loop = GameLoop(manager, players, _judge())
    loop.run_turn()
    assert players[0].discuss.call_count == 1
    assert players[1].discuss.call_count == 2
    players[0].continue_discussion_turn.assert_called_once()
    players[1].continue_discussion_turn.assert_called_once()
    players[1].begin_discussion_turn.assert_called_once()
    assert call_order.index("vote") < call_order.index("discuss")
    guidance_calls = [
        call.kwargs.get("step_guidance")
        for call in players[1].discuss.call_args_list
    ]
    assert "Discuss the vote outcome." in guidance_calls
    _ = original_discuss


def test_step_guidance_is_passed_to_proposer(tmp_path: Path) -> None:
    game_dir = tmp_path / "guidance"
    _write_minimal_game(game_dir, with_structure=False)
    save_turn_structure(
        game_dir / TURN_STRUCTURE_FILE,
        parse_turn_structure(
            {
                "steps": [
                    {
                        "kind": "propose",
                        "guidance": "Keep the proposal short.",
                    },
                    {"kind": "vote"},
                    {"kind": "resolve"},
                ]
            }
        ),
    )
    manager = GameManager(game_dir)
    manager.load_game()
    players = _players()
    loop = GameLoop(manager, players, _judge())
    loop.run_turn()
    assert (
        players[0].propose.call_args.kwargs["step_guidance"]
        == "Keep the proposal short."
    )


def test_judge_update_persists_structure_and_logs(tmp_path: Path) -> None:
    game_dir = tmp_path / "judge-update"
    _write_minimal_game(game_dir, with_structure=True)
    with _file_log(game_dir):
        manager = GameManager(game_dir)
        manager.load_game()
        new_structure = parse_turn_structure(
            {
                "steps": [
                    {"kind": "propose"},
                    {"kind": "discuss"},
                    {"kind": "revise"},
                    {"kind": "vote"},
                    {"kind": "discuss", "label": "After vote"},
                    {"kind": "resolve"},
                ]
            }
        )
        updates = {"turn_structure": turn_structure_payload(new_structure)}
        players = _players()
        loop = GameLoop(manager, players, _judge(updates))
        loop.run_turn()
        saved = yaml.safe_load(
            (game_dir / TURN_STRUCTURE_FILE).read_text(encoding="utf-8")
        )
        assert [step["kind"] for step in saved["steps"]] == (
            new_structure.step_kinds()
        )
        transcript = (game_dir / "game_transcript.md").read_text(
            encoding="utf-8"
        )
        assert "Turn structure:" in transcript
        assert "discuss" in transcript
        log_text = (game_dir / "game_log.jsonl").read_text(encoding="utf-8")
        assert "turn_structure_updated" in log_text
        assert manager.turn_structure is not None
        assert (
            manager.turn_structure.step_kinds() == new_structure.step_kinds()
        )


def test_invalid_structure_update_does_not_corrupt_file(
    tmp_path: Path,
) -> None:
    game_dir = tmp_path / "invalid-update"
    _write_minimal_game(game_dir, with_structure=True)
    manager = GameManager(game_dir)
    manager.load_game()
    original = (game_dir / TURN_STRUCTURE_FILE).read_bytes()
    loop = GameLoop(manager, _players(), _judge())
    with pytest.raises(ValueError, match="vote cannot run before"):
        loop._apply_turn_structure_update(
            {
                "steps": [
                    {"kind": "vote"},
                    {"kind": "propose"},
                    {"kind": "resolve"},
                ]
            }
        )
    assert (game_dir / TURN_STRUCTURE_FILE).read_bytes() == original
    assert manager.turn_structure is not None
    assert manager.turn_structure.step_kinds() == (
        default_turn_structure().step_kinds()
    )


def test_parser_rejects_invalid_turn_structure_for_retry() -> None:
    response = json.dumps(
        {
            "private_thoughts": "Trying a broken order.",
            "flags": {},
            "target_score": None,
            "turn_structure": {
                "steps": [
                    {"kind": "vote"},
                    {"kind": "propose"},
                    {"kind": "resolve"},
                ]
            },
        }
    )
    with pytest.raises(ValueError, match="vote cannot run before"):
        parse_judge_maintain_state_response(response)


def test_parser_accepts_valid_turn_structure() -> None:
    response = json.dumps(
        {
            "private_thoughts": "Add a post-vote discussion.",
            "flags": {},
            "target_score": None,
            "turn_structure": {
                "steps": [
                    {"kind": "propose"},
                    {"kind": "discuss"},
                    {"kind": "revise"},
                    {"kind": "vote"},
                    {"kind": "discuss"},
                    {"kind": "resolve"},
                ]
            },
        }
    )
    parsed = parse_judge_maintain_state_response(response)
    assert parsed["turn_structure"] is not None
    assert parsed["turn_structure"]["steps"][4]["kind"] == "discuss"


def test_llm_judge_retries_invalid_structure_then_accepts(
    tmp_path: Path,
) -> None:
    game_dir = tmp_path / "retry"
    _write_minimal_game(game_dir, with_structure=True)
    manager = GameManager(game_dir)
    manager.load_game()
    original = (game_dir / TURN_STRUCTURE_FILE).read_bytes()

    invalid = json.dumps(
        {
            "private_thoughts": "bad",
            "flags": {},
            "target_score": None,
            "turn_structure": {
                "steps": [
                    {"kind": "vote"},
                    {"kind": "propose"},
                    {"kind": "resolve"},
                ]
            },
        }
    )
    valid = json.dumps(
        {
            "private_thoughts": "good",
            "flags": {},
            "target_score": None,
            "turn_structure": {
                "steps": [
                    {"kind": "propose"},
                    {"kind": "discuss"},
                    {"kind": "vote"},
                    {"kind": "resolve"},
                ]
            },
        }
    )
    api_client = Mock()
    api_client.get_completion.side_effect = [
        CompletionResult(text=invalid, raw_response=None, client_latency_ms=0),
        CompletionResult(text=valid, raw_response=None, client_latency_ms=0),
    ]
    model = ModelDefinition(
        id="local-judge",
        provider="local",
        api_model_id="http://localhost:11434",
        env_key_name=None,
    )
    judge = LLMJudge(model, api_client=api_client)
    proposal = Proposal(
        proposer_name="Alice",
        move_number=1,
        type=ProposalType.ADD,
        proposal_id="301",
        new_text="Add a discussion after voting.",
        rationale="More talk.",
    )
    updates = judge.maintain_state(manager, proposal, None, proposal.new_text)
    assert "turn_structure" in updates
    assert (game_dir / TURN_STRUCTURE_FILE).read_bytes() == original
    loop = GameLoop(manager, _players(), _judge(updates))
    loop._apply_turn_structure_update(updates["turn_structure"])
    saved = yaml.safe_load(
        (game_dir / TURN_STRUCTURE_FILE).read_text(encoding="utf-8")
    )
    assert [step["kind"] for step in saved["steps"]] == [
        "propose",
        "discuss",
        "vote",
        "resolve",
    ]


def test_archive_round_trip_includes_turn_structure(tmp_path: Path) -> None:
    game_dir = tmp_path / "archive-game"
    create_game_files(
        game_dir,
        [
            PlayerConfig(name="Ada", model_id="human"),
            PlayerConfig(name="Grace", model_id="human"),
        ],
        load_initial_rules(),
        JudgeType.HUMAN,
        None,
        100,
    )
    archive = export_game(game_dir, tmp_path / "game.lnomic.zip")
    manifest = verify_archive(archive)
    paths = {record.path: record.status for record in manifest.files}
    assert paths["game/turn_structure.yml"] == "present"
    restored_parent = tmp_path / "restored"
    restored_parent.mkdir()
    restored = import_archive(archive, restored_parent)
    assert (restored / TURN_STRUCTURE_FILE).is_file()
    assert (restored / TURN_STRUCTURE_FILE).read_bytes() == (
        game_dir / TURN_STRUCTURE_FILE
    ).read_bytes()


def test_archive_legacy_game_without_structure_still_verifies(
    tmp_path: Path,
) -> None:
    game_dir = tmp_path / "legacy-archive"
    create_game_files(
        game_dir,
        [
            PlayerConfig(name="Ada", model_id="human"),
            PlayerConfig(name="Grace", model_id="human"),
        ],
        load_initial_rules(),
        JudgeType.HUMAN,
        None,
        100,
    )
    (game_dir / TURN_STRUCTURE_FILE).unlink()
    archive = export_game(game_dir, tmp_path / "legacy.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "resumable"
    assert all(
        record.path != "game/turn_structure.yml" for record in manifest.files
    )
