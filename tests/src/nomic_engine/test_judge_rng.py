"""Offline judge RNG integration: Suber D6 Rule 202, resume, evidence."""

from __future__ import annotations

import json
import logging
import random
import zipfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import yaml

from src.nomic_engine.archive import export_game, verify_archive
from src.nomic_engine.core.game_manager import GameManager
from src.nomic_engine.data_models import (
    ChatMessage,
    CompletionResult,
    GameState,
    JudgeType,
    ModelDefinition,
    ModelLibrary,
    PlayerConfig,
    Rule,
    RuleStatus,
)
from src.nomic_engine.game_creator import create_game_files, load_initial_rules
from src.nomic_engine.judge.human_judge import HumanJudge
from src.nomic_engine.judge.llm_judge import LLMJudge
from src.nomic_engine.llm.prompt_builder import PromptBuilder
from src.nomic_engine.main import run_game, setup_logging
from src.nomic_engine.rng import GameRng
from tests.scripted_client import ScriptedApiClient

SCRIPTED_MODEL = ModelDefinition(
    id="scripted-model",
    provider="openai",
    api_model_id="scripted-model",
    env_key_name="OPENAI_API_KEY",
)
PLAYERS = ["Ada", "Grace"]
SEED = 202
SUBER_RULE_202 = (
    "One turn consists of two parts, in the order: (1) proposing one "
    "rule change and having it voted on, and (2) throwing one die once "
    "and adding the number of points on its face to one's score."
)


class SuberD6JudgeClient:
    """Judge that requests 1d6, then scores the proposer from the total."""

    def __init__(self, calls: Counter[str] | None = None) -> None:
        self.calls: Counter[str] = calls if calls is not None else Counter()

    def get_completion(
        self, messages: list[ChatMessage], *, use_cache_control: bool = True
    ) -> CompletionResult:
        text = messages[-1].content
        if "Review the proposal outcome." in text:
            self.calls["judge_veto"] += 1
            body: dict[str, Any] = {
                "private_thoughts": "Nothing to veto.",
                "veto": False,
                "reason": "Legal.",
            }
        elif "The engine rolled these results." in text:
            self.calls["judge_score_rolls"] += 1
            total = _total_from_roll_prompt(text)
            proposer = _proposer_name(messages)
            body = {
                "private_thoughts": "Award the Suber d6 result.",
                "score_adjustments": [
                    {
                        "player": proposer,
                        "delta": total,
                        "reason": f"Rule 202 d6 = {total}",
                    }
                ],
            }
        elif "Assign score changes for this move." in text:
            self.calls["judge_score"] += 1
            body = {
                "private_thoughts": "Rule 202 needs a d6.",
                "score_adjustments": [],
                "rolls": ["1d6"],
            }
        elif "Review the rule change and determine" in text:
            self.calls["judge_maintain_state"] += 1
            body = {
                "private_thoughts": "No engine change.",
                "flags": {},
                "target_score": None,
            }
        elif "Update your private memory." in text:
            self.calls["memory"] += 1
            return CompletionResult(
                text="Judge: scripted memory note.",
                raw_response=None,
                client_latency_ms=0,
            )
        else:
            raise AssertionError(f"Unexpected judge prompt: {text[:200]!r}")
        return CompletionResult(
            text=json.dumps(body),
            raw_response=None,
            client_latency_ms=0,
        )


def _total_from_roll_prompt(prompt: str) -> int:
    for line in prompt.splitlines():
        if "total " in line and "1d6" in line:
            return int(line.rsplit("total ", 1)[1].strip())
    raise AssertionError(f"No 1d6 total in prompt: {prompt!r}")


def _proposer_name(messages: list[ChatMessage]) -> str:
    context = "\n".join(message.content for message in messages)
    for line in context.splitlines():
        stripped = line.strip()
        if stripped.startswith("**Proposer:**"):
            return stripped.split("**Proposer:**", 1)[1].strip().split()[0]
    raise AssertionError("Judge prompt did not name the proposer.")


def _suber_rules() -> list[Rule]:
    rules = load_initial_rules()
    updated: list[Rule] = []
    for rule in rules:
        if rule.rule_id == "202":
            updated.append(
                Rule(
                    rule_id="202",
                    text=SUBER_RULE_202,
                    status=RuleStatus.MUTABLE,
                )
            )
        else:
            updated.append(rule)
    return updated


def _make_seeded_game(game_dir: Path, *, seed: int | None = SEED) -> None:
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(
                name=name, model_id="scripted-model", personality="none"
            )
            for name in PLAYERS
        ],
        initial_rules=_suber_rules(),
        judge_type=JudgeType.LLM,
        judge_model=SCRIPTED_MODEL,
        target_score=100,
        rng_seed=seed,
    )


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


def _run_suber(
    game_dir: Path, max_turns: int
) -> tuple[Counter[str], Counter[str]]:
    player_calls: Counter[str] = Counter()
    judge_calls: Counter[str] = Counter()

    def fake_player(model_config: Any, **_: Any) -> ScriptedApiClient:
        return ScriptedApiClient("player", calls=player_calls)

    def fake_judge(model_config: Any, **_: Any) -> SuberD6JudgeClient:
        return SuberD6JudgeClient(calls=judge_calls)

    library = ModelLibrary(models=[SCRIPTED_MODEL])
    with (
        patch(
            "src.nomic_engine.main.load_model_library", return_value=library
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
    return player_calls, judge_calls


def _expected_d6_sequence(seed: int, count: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1, 6) for _ in range(count)]


def test_suber_d6_rule_202_scores_from_seeded_rolls(tmp_path: Path) -> None:
    game_dir = tmp_path / "suber-d6"
    _make_seeded_game(game_dir)
    _run_suber(game_dir, max_turns=2)

    expected = _expected_d6_sequence(SEED, 2)
    state = GameState.model_validate_json(
        (game_dir / "game_state.json").read_text(encoding="utf-8")
    )
    assert state.scores["Ada"] == expected[0]
    assert state.scores["Grace"] == expected[1]
    assert state.rng_state is not None

    transcript = (game_dir / "game_transcript.md").read_text(encoding="utf-8")
    assert "### RNG Rolls" in transcript
    assert "**1d6:**" in transcript
    assert f"total {expected[0]}" in transcript
    assert f"total {expected[1]}" in transcript
    assert "proposer Ada" in transcript
    assert "proposer Grace" in transcript

    log_text = (game_dir / "game_log.jsonl").read_text(encoding="utf-8")
    assert "EVENT: rng_roll" in log_text
    assert (
        '"expression": "1d6"' in log_text or '"expression":"1d6"' in log_text
    )


def test_seeded_resume_continues_the_same_rng_stream(tmp_path: Path) -> None:
    game_dir = tmp_path / "suber-resume"
    _make_seeded_game(game_dir)
    expected = _expected_d6_sequence(SEED, 2)

    _run_suber(game_dir, max_turns=1)
    after_one = GameState.model_validate_json(
        (game_dir / "game_state.json").read_text(encoding="utf-8")
    )
    assert after_one.scores["Ada"] == expected[0]
    assert after_one.rng_state is not None

    _run_suber(game_dir, max_turns=1)
    after_two = GameState.model_validate_json(
        (game_dir / "game_state.json").read_text(encoding="utf-8")
    )
    assert after_two.scores["Grace"] == expected[1]


def test_existing_game_without_rng_fields_still_runs(tmp_path: Path) -> None:
    game_dir = tmp_path / "legacy-game"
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
    config_path = game_dir / "config.yml"
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    loaded.pop("rng_seed", None)
    config_path.write_text(
        yaml.safe_dump(loaded, sort_keys=False), encoding="utf-8"
    )
    state_path = game_dir / "game_state.json"
    state_data = json.loads(state_path.read_text(encoding="utf-8"))
    state_data.pop("rng_state", None)
    state_path.write_text(json.dumps(state_data, indent=2), encoding="utf-8")

    player_calls: Counter[str] = Counter()
    judge_calls: Counter[str] = Counter()

    def fake_player(model_config: Any, **_: Any) -> ScriptedApiClient:
        return ScriptedApiClient("player", score_delta=3, calls=player_calls)

    def fake_judge(model_config: Any, **_: Any) -> ScriptedApiClient:
        return ScriptedApiClient("judge", score_delta=3, calls=judge_calls)

    library = ModelLibrary(models=[SCRIPTED_MODEL])
    with (
        patch(
            "src.nomic_engine.main.load_model_library", return_value=library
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
        run_game(str(game_dir), max_turns=1)

    state = GameState.model_validate_json(
        state_path.read_text(encoding="utf-8")
    )
    assert state.scores["Ada"] == 3
    transcript = (game_dir / "game_transcript.md").read_text(encoding="utf-8")
    assert "### RNG Rolls" not in transcript
    assert judge_calls["judge_score"] == 1


def test_archive_includes_roll_evidence(tmp_path: Path) -> None:
    game_dir = tmp_path / "suber-archive"
    _make_seeded_game(game_dir)
    _run_suber(game_dir, max_turns=1)
    archive_path = tmp_path / "suber.lnomic.zip"
    export_game(game_dir, archive_path)
    verify_archive(archive_path)

    with zipfile.ZipFile(archive_path) as archive:
        transcript = archive.read("game/game_transcript.md").decode("utf-8")
        log_text = archive.read("game/game_log.jsonl").decode("utf-8")
        config = archive.read("game/config.yml").decode("utf-8")
    assert "### RNG Rolls" in transcript
    assert "EVENT: rng_roll" in log_text
    assert "rng_seed: 202" in config


def test_llm_judge_requests_rolls_then_scores(
    tmp_path: Path,
) -> None:
    manager = GameManager(tmp_path)
    manager.game_state = GameState(
        scores={"Alice": 0, "Bob": 0},
        current_player_name="Alice",
        move_number=1,
        turn_order=["Alice", "Bob"],
        next_proposal_id=301,
    )
    manager.rules_manager = Mock()
    manager.rules_manager.rules = [
        Rule(
            rule_id="202",
            text=SUBER_RULE_202,
            status=RuleStatus.MUTABLE,
        )
    ]
    manager.rng = GameRng(seed=SEED)
    expected = GameRng(seed=SEED).roll("1d6").total

    replies = [
        json.dumps(
            {
                "private_thoughts": "Need a d6.",
                "score_adjustments": [],
                "rolls": ["1d6"],
            }
        ),
        json.dumps(
            {
                "private_thoughts": "Award the roll.",
                "score_adjustments": [
                    {
                        "player": "Alice",
                        "delta": expected,
                        "reason": "Rule 202",
                    }
                ],
            }
        ),
    ]
    api_client = Mock()
    api_client.get_completion.side_effect = [
        CompletionResult(text=text, raw_response=None, client_latency_ms=0)
        for text in replies
    ]
    judge = LLMJudge(
        SCRIPTED_MODEL,
        prompt_builder=PromptBuilder(),
        api_client=api_client,
    )
    proposal = Mock()
    proposal.proposal_id = "301"
    proposal.proposer_name = "Alice"
    response = judge.assess_scores(
        manager, [], proposal, [], [], proposal_passed=True
    )
    assert response["score_adjustments"][0]["delta"] == expected
    assert response["rolls"][0]["expression"] == "1d6"
    assert response["rolls"][0]["total"] == expected
    assert response["rolls"][0]["values"] == [expected]
    assert api_client.get_completion.call_count == 2
    follow_up = judge.turn_history[3].content
    assert "The engine rolled these results." in follow_up
    assert f"total {expected}" in follow_up


def test_llm_judge_retries_unbounded_roll_without_consuming_rng(
    tmp_path: Path,
) -> None:
    manager = GameManager(tmp_path)
    manager.game_state = GameState(
        scores={"Alice": 0, "Bob": 0},
        current_player_name="Alice",
        move_number=1,
        turn_order=["Alice", "Bob"],
        next_proposal_id=301,
    )
    manager.rules_manager = Mock()
    manager.rules_manager.rules = [
        Rule(
            rule_id="202",
            text=SUBER_RULE_202,
            status=RuleStatus.MUTABLE,
        )
    ]
    manager.rng = GameRng(seed=SEED)
    before = manager.rng.export_state()

    replies = [
        json.dumps(
            {
                "private_thoughts": "Need a huge product.",
                "score_adjustments": [],
                "rolls": ["1d6 + 1000000 * 1000000"],
            }
        ),
        json.dumps(
            {
                "private_thoughts": "No scoring rule applies.",
                "score_adjustments": [],
            }
        ),
    ]
    api_client = Mock()
    api_client.get_completion.side_effect = [
        CompletionResult(text=text, raw_response=None, client_latency_ms=0)
        for text in replies
    ]
    judge = LLMJudge(
        SCRIPTED_MODEL,
        prompt_builder=PromptBuilder(),
        api_client=api_client,
    )
    proposal = Mock()
    proposal.proposal_id = "301"
    proposal.proposer_name = "Alice"
    response = judge.assess_scores(
        manager, [], proposal, [], [], proposal_passed=True
    )
    assert response["score_adjustments"] == []
    assert "rolls" not in response
    assert api_client.get_completion.call_count == 2
    assert manager.rng.export_state() == before
    retry_prompt = judge.turn_history[3].content
    assert "too large" in retry_prompt


def test_llm_judge_without_rolls_stays_single_call() -> None:
    manager = Mock()
    manager.game_state = GameState(
        scores={"Alice": 0, "Bob": 0},
        current_player_name="Alice",
        move_number=1,
        turn_order=["Alice", "Bob"],
        next_proposal_id=301,
    )
    manager.rules_manager = Mock()
    manager.rules_manager.rules = []
    api_client = Mock()
    api_client.get_completion.return_value = CompletionResult(
        text='{"private_thoughts":"ok","score_adjustments":[]}',
        raw_response=None,
        client_latency_ms=0,
    )
    judge = LLMJudge(
        SCRIPTED_MODEL,
        prompt_builder=PromptBuilder(),
        api_client=api_client,
    )
    proposal = Mock()
    proposal.proposal_id = "301"
    proposal.proposer_name = "Alice"
    response = judge.assess_scores(
        manager, [], proposal, [], [], proposal_passed=False
    )
    assert response["score_adjustments"] == []
    assert "rolls" not in response
    assert api_client.get_completion.call_count == 1


@patch("builtins.input", side_effect=["1d6", "0"])
def test_human_judge_accepts_dice_expression(
    mock_input: Mock, tmp_path: Path
) -> None:
    manager = GameManager(tmp_path)
    manager.game_state = GameState(
        scores={"Alice": 0, "Bob": 0},
        current_player_name="Alice",
        move_number=1,
        turn_order=["Alice", "Bob"],
        next_proposal_id=301,
    )
    manager.rules_manager = Mock()
    manager.rules_manager.rules = [
        Rule(
            rule_id="202",
            text=SUBER_RULE_202,
            status=RuleStatus.MUTABLE,
        )
    ]
    manager.rng = GameRng(seed=SEED)
    expected = GameRng(seed=SEED).roll("1d6").total
    players = [Mock(player_name="Alice"), Mock(player_name="Bob")]
    proposal = Mock()
    proposal.proposer_name = "Alice"
    judge = HumanJudge()
    response = judge.assess_scores(
        manager,
        players,
        proposal,
        [],
        [],
        proposal_passed=True,
    )
    assert response["score_adjustments"][0]["delta"] == expected
    assert response["score_adjustments"][1]["delta"] == 0
    assert response["rolls"][0]["total"] == expected
    assert mock_input.call_count == 2


def test_load_game_restores_rng_state(tmp_path: Path) -> None:
    game_dir = tmp_path / "rng-load"
    _make_seeded_game(game_dir)
    manager = GameManager(game_dir)
    manager.load_game()
    assert manager.rng is not None
    first = manager.rng.roll("1d6")
    manager.save_game_state()

    resumed = GameManager(game_dir)
    resumed.load_game()
    assert resumed.rng is not None
    second = resumed.rng.roll("1d6")
    replay = GameRng(seed=SEED)
    assert replay.roll("1d6") == first
    assert replay.roll("1d6") == second
