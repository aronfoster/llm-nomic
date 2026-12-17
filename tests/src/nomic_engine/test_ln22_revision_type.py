"""LN-22: a revision names the operation that is voted on.

Game ``live-20261216-190415``, turn 1, proposal 301: the proposer
revised a repeal of rule 206 into an amendment and both players voted
yes. The ballot still said Repeal, and the engine repealed 206 without
enacting 301. These tests keep that from happening again. They do not
call a live model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import pytest

from src.nomic_engine.constants import (
    GAME_TRANSCRIPT_FILE,
    RULES_JSONL_FILE,
)
from src.nomic_engine.core.rules_manager import RulesManager
from src.nomic_engine.data_models import (
    ChatMessage,
    CompletionResult,
    JudgeType,
    ModelDefinition,
    ModelLibrary,
    PlayerConfig,
    Proposal,
    ProposalType,
    Rule,
    RuleStatus,
)
from src.nomic_engine.game_creator import (
    create_game_files,
    load_initial_rules,
)
from src.nomic_engine.llm.parsers import parse_revision_response
from src.nomic_engine.llm.prompt_builder import PromptBuilder
from src.nomic_engine.main import run_game
from src.nomic_engine.validation.validator import apply_modify_revision
from tests.scripted_client import ScriptedApiClient

AMENDMENT = (
    "When a proposed rule-change is defeated, the player who proposed "
    "it loses 3 points."
)
FIVE_POINT = (
    "When a proposed rule-change is defeated, the player who proposed "
    "it loses 5 points."
)
SCRIPTED_MODEL = ModelDefinition(
    id="scripted-model",
    provider="openai",
    api_model_id="scripted-model",
    env_key_name="OPENAI_API_KEY",
)
PLAYERS = ["Ada", "Grace"]
Reply = Callable[[str, str, list[str]], str]


class _Call:
    def __init__(self, owner: str, phase: str, texts: list[str]) -> None:
        self.owner = owner
        self.phase = phase
        self.texts = texts


class _RecordingClient:
    """Offline client that records every prompt it is given."""

    def __init__(self, owner: str, reply: Reply, log: list[_Call]) -> None:
        self.owner = owner
        self._reply = reply
        self._log = log

    def get_completion(
        self,
        messages: list[ChatMessage],
        *,
        use_cache_control: bool = True,
    ) -> CompletionResult:
        phase = _phase(messages)
        texts = [message.content for message in messages]
        self._log.append(_Call(self.owner, phase, texts))
        return CompletionResult(
            text=self._reply(phase, self.owner, texts),
            raw_response=None,
            client_latency_ms=0,
        )


def _phase(messages: list[ChatMessage]) -> str:
    """Phase of this call, including a retry whose last message has none."""
    for message in reversed(messages):
        try:
            return ScriptedApiClient.phase_of(message.content)
        except AssertionError:
            continue
    raise AssertionError("Scripted client could not find a phase marker")


def _body(**fields: Any) -> str:
    return json.dumps(fields)


def _keep() -> str:
    return _body(
        private_thoughts="Keep the proposal.",
        action="KEEP",
        type=None,
        new_text=None,
        rationale=None,
    )


def _yes() -> str:
    return _body(
        private_thoughts="Yes.",
        public_reason="Yes.",
        vote="YES",
    )


def _judge(phase: str) -> str:
    if phase == "judge_veto":
        return _body(
            private_thoughts="The engine can apply this.",
            veto=False,
            reason="Legal.",
        )
    if phase == "judge_score":
        return _body(
            private_thoughts="No score change.",
            score_adjustments=[],
        )
    return _body(
        private_thoughts="No engine change.",
        flags={},
        target_score=None,
    )


def _memory(owner: str) -> str:
    return f"{owner} notes the rules now in force after this turn."


def _run(game_dir: Path, reply: Reply, max_turns: int) -> list[_Call]:
    log: list[_Call] = []
    names = iter(PLAYERS)

    def player_client(model_config: Any, **_: Any) -> _RecordingClient:
        return _RecordingClient(next(names), reply, log)

    def judge_client(model_config: Any, **_: Any) -> _RecordingClient:
        return _RecordingClient("judge", reply, log)

    library = ModelLibrary(models=[SCRIPTED_MODEL])
    with (
        patch(
            "src.nomic_engine.main.load_model_library",
            return_value=library,
        ),
        patch("src.nomic_engine.main.validate_startup"),
        patch(
            "src.nomic_engine.players.llm_player.create_api_client",
            player_client,
        ),
        patch(
            "src.nomic_engine.judge.llm_judge.create_api_client",
            judge_client,
        ),
    ):
        run_game(str(game_dir), max_turns=max_turns)
    return log


def _make_game(game_dir: Path) -> None:
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(
                name=name,
                model_id="scripted-model",
                personality="none",
            )
            for name in PLAYERS
        ],
        initial_rules=load_initial_rules(),
        judge_type=JudgeType.LLM,
        judge_model=SCRIPTED_MODEL,
        target_score=100,
    )


def _rules(game_dir: Path) -> dict[str, str]:
    text = (game_dir / RULES_JSONL_FILE).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return {row["rule_id"]: row["text"] for row in rows}


def _rules_block(prompt: str) -> str:
    marker = "=== ALL CURRENT RULES ==="
    start = prompt.find(marker)
    assert start != -1
    rest = prompt[start + len(marker) :]
    end = rest.find("\n===")
    return rest if end == -1 else rest[:end]


def _move(transcript: str, number: int) -> str:
    heading = f"## MOVE #{number}"
    start = transcript.index(heading)
    nxt = transcript.find("\n## MOVE #", start + len(heading))
    return transcript[start:] if nxt == -1 else transcript[start:nxt]


def test_parse_rejects_repeal_with_new_text() -> None:
    """REPEAL plus new text is not cast to an amendment."""
    raw = _body(
        private_thoughts="Change the penalty.",
        action="MODIFY",
        type="REPEAL",
        new_text=AMENDMENT,
        rationale="Let's amend Rule 206 rather than repeal it.",
    )
    with pytest.raises(ValueError) as exc_info:
        parse_revision_response(raw)
    message = str(exc_info.value)
    assert "REPEAL" in message
    assert "not inferred" in message


def test_parse_rejects_modify_without_a_type() -> None:
    raw = _body(
        private_thoughts="Change the text.",
        action="MODIFY",
        new_text=AMENDMENT,
        rationale="Updated.",
    )
    with pytest.raises(ValueError) as exc_info:
        parse_revision_response(raw)
    assert "explicit" in str(exc_info.value)


def test_parse_keep_ignores_a_missing_type() -> None:
    parsed = parse_revision_response(_keep())
    assert parsed["action"] == "KEEP"
    assert parsed["type"] is None


def test_repeal_revised_to_amend_replaces_the_rule() -> None:
    """The offline repro: copy-and-set-text used to leave type REPEAL."""
    original = Proposal(
        proposer_name="Ada",
        move_number=1,
        type=ProposalType.REPEAL,
        proposal_id="301",
        target_rule_id="206",
        new_text=None,
        rationale="The penalty is too harsh.",
    )
    parsed = parse_revision_response(
        _body(
            private_thoughts="Amend it.",
            action="MODIFY",
            type="AMEND",
            new_text=AMENDMENT,
            rationale="Let's amend Rule 206 rather than repeal it.",
        )
    )
    revised = apply_modify_revision(original, parsed)
    assert revised.type == ProposalType.AMEND
    assert revised.target_rule_id == "206"
    assert revised.new_text == AMENDMENT
    assert revised.proposal_id == "301"

    manager = RulesManager(
        rules=[
            Rule(
                rule_id="206",
                text="When a proposed rule-change is defeated, the "
                "player who proposed it loses 10 points.",
                status=RuleStatus.MUTABLE,
            )
        ]
    )
    manager.apply_proposal(revised)
    assert [rule.rule_id for rule in manager.rules] == ["301"]
    assert manager.rules[0].text == AMENDMENT


def test_amend_with_no_resulting_text_is_rejected() -> None:
    original = Proposal(
        proposer_name="Ada",
        move_number=1,
        type=ProposalType.REPEAL,
        proposal_id="301",
        target_rule_id="206",
        new_text=None,
        rationale="Repeal it.",
    )
    parsed = parse_revision_response(
        _body(
            private_thoughts="Call it an amendment.",
            action="MODIFY",
            type="AMEND",
            new_text=None,
            rationale="Let's amend Rule 206 rather than repeal it.",
        )
    )
    with pytest.raises(ValueError) as exc_info:
        apply_modify_revision(original, parsed)
    assert "no rule text" in str(exc_info.value)


def test_ordinary_amend_text_edit_keeps_the_type() -> None:
    original = Proposal(
        proposer_name="Ada",
        move_number=1,
        type=ProposalType.AMEND,
        proposal_id="301",
        target_rule_id="206",
        new_text=FIVE_POINT,
        rationale="Five points.",
    )
    parsed = parse_revision_response(
        _body(
            private_thoughts="Lower it.",
            action="MODIFY",
            type="amend",
            new_text=AMENDMENT,
            rationale="Three points is enough.",
        )
    )
    revised = apply_modify_revision(original, parsed)
    assert revised.type == ProposalType.AMEND
    assert revised.target_rule_id == "206"
    assert revised.new_text == AMENDMENT
    assert revised.rationale == "Three points is enough."


def test_rationale_only_amend_keeps_the_current_text() -> None:
    original = Proposal(
        proposer_name="Ada",
        move_number=1,
        type=ProposalType.AMEND,
        proposal_id="301",
        target_rule_id="206",
        new_text=FIVE_POINT,
        rationale="Old rationale.",
    )
    parsed = parse_revision_response(
        _body(
            private_thoughts="Explain it better.",
            action="MODIFY",
            type="AMEND",
            new_text=None,
            rationale="Clearer rationale.",
        )
    )
    revised = apply_modify_revision(original, parsed)
    assert revised.type == ProposalType.AMEND
    assert revised.new_text == FIVE_POINT
    assert revised.rationale == "Clearer rationale."


def test_revision_prompt_names_the_operation() -> None:
    message = PromptBuilder().build_revision_instruction(discussions=[])
    assert '"type": "AMEND"' in message.content
    assert '"type": null' in message.content
    assert "This is the operation that will be voted on." in message.content


def test_repeal_to_amend_is_voted_applied_and_shown_next_turn(
    tmp_path: Path,
) -> None:
    """One offline turn, then the next turn's player and judge prompts."""
    game_dir = tmp_path / "repeal-to-amend"

    def reply(phase: str, owner: str, _texts: list[str]) -> str:
        if phase == "memory":
            return _memory(owner)
        if phase == "propose" and owner == "Ada":
            return _body(
                private_thoughts="Start with a repeal.",
                type="REPEAL",
                target_rule_id="206",
                new_text=None,
                rationale="The penalty is too harsh.",
            )
        if phase == "propose":
            return _body(
                private_thoughts="A later harmless rule.",
                type="ADD",
                target_rule_id=None,
                new_text="Players may greet each other.",
                rationale="Harmless.",
            )
        if phase == "discuss":
            return _body(
                private_thoughts="Suggest an amendment.",
                discussion_text="An amendment would be better.",
            )
        if phase == "revise" and owner == "Ada":
            return _body(
                private_thoughts="Make the operation an amendment.",
                action="MODIFY",
                type="AMEND",
                new_text=AMENDMENT,
                rationale="Let's amend Rule 206 rather than repeal it.",
            )
        if phase == "revise":
            return _keep()
        if phase == "vote":
            return _yes()
        return _judge(phase)

    _make_game(game_dir)
    log = _run(game_dir, reply, max_turns=2)

    rules = _rules(game_dir)
    assert "206" not in rules
    assert rules["301"] == AMENDMENT

    transcript = (game_dir / GAME_TRANSCRIPT_FILE).read_text(encoding="utf-8")
    move = _move(transcript, 1)
    original = move.split("**Revised Submission**")[0]
    revised = move.split("**Revised Submission**")[1].split("### Votes")[0]
    assert "**Type:** Repeal" in original
    assert "**Type:** Amend" in revised
    assert AMENDMENT in revised

    ballots = [call.texts[-1] for call in log if call.phase == "vote"][:2]
    assert len(ballots) == 2
    for ballot in ballots:
        assert "**Type:** Amend" in ballot
        assert "**Type:** Repeal" not in ballot
        assert AMENDMENT in ballot

    judge_turn_1 = [call for call in log if call.phase == "judge_veto"][0]
    judge_text = "\n".join(judge_turn_1.texts)
    assert "**Type:** Amend" in judge_text
    assert AMENDMENT in judge_text

    grace_propose = [
        call
        for call in log
        if call.phase == "propose" and call.owner == "Grace"
    ][0]
    ada_discuss = [
        call for call in log if call.phase == "discuss" and call.owner == "Ada"
    ][0]
    judge_turn_2 = [call for call in log if call.phase == "judge_veto"][1]
    for prompt in (
        grace_propose.texts[0],
        ada_discuss.texts[0],
        judge_turn_2.texts[0],
    ):
        block = _rules_block(prompt)
        assert "### 301 (Mutable):" in block
        assert AMENDMENT in block
        assert "### 206 " not in block


def test_ordinary_amend_edit_is_what_the_ballot_shows(
    tmp_path: Path,
) -> None:
    game_dir = tmp_path / "amend-edit"

    def reply(phase: str, owner: str, _texts: list[str]) -> str:
        if phase == "memory":
            return _memory(owner)
        if phase == "propose":
            return _body(
                private_thoughts="Amend the penalty.",
                type="AMEND",
                target_rule_id="206",
                new_text=FIVE_POINT,
                rationale="Five points.",
            )
        if phase == "discuss":
            return _body(
                private_thoughts="Ask for three.",
                discussion_text="Three points would be fairer.",
            )
        if phase == "revise":
            return _body(
                private_thoughts="Lower the number.",
                action="MODIFY",
                type="AMEND",
                new_text=AMENDMENT,
                rationale="Three points is enough.",
            )
        if phase == "vote":
            return _yes()
        return _judge(phase)

    _make_game(game_dir)
    log = _run(game_dir, reply, max_turns=1)
    rules = _rules(game_dir)
    assert rules["301"] == AMENDMENT
    assert "206" not in rules
    ballot = [call.texts[-1] for call in log if call.phase == "vote"][0]
    assert "**Type:** Amend" in ballot
    assert AMENDMENT in ballot
    assert FIVE_POINT not in ballot


def test_keep_still_repeals(tmp_path: Path) -> None:
    game_dir = tmp_path / "keep-repeal"

    def reply(phase: str, owner: str, _texts: list[str]) -> str:
        if phase == "memory":
            return _memory(owner)
        if phase == "propose":
            return _body(
                private_thoughts="Repeal the penalty.",
                type="REPEAL",
                target_rule_id="206",
                new_text=None,
                rationale="The penalty is too harsh.",
            )
        if phase == "discuss":
            return _body(
                private_thoughts="No change.",
                discussion_text="I have no objection.",
            )
        if phase == "revise":
            return _keep()
        if phase == "vote":
            return _yes()
        return _judge(phase)

    _make_game(game_dir)
    log = _run(game_dir, reply, max_turns=1)
    rules = _rules(game_dir)
    assert "206" not in rules
    assert "301" not in rules
    for ballot in [call.texts[-1] for call in log if call.phase == "vote"]:
        assert "**Type:** Repeal" in ballot
        assert "**New Text:** N/A" in ballot
        assert AMENDMENT not in ballot


def test_contradictory_revision_is_retried_then_kept(
    tmp_path: Path,
) -> None:
    """REPEAL with new text never becomes the ballot or rule 301."""
    game_dir = tmp_path / "contradictory"

    def reply(phase: str, owner: str, _texts: list[str]) -> str:
        if phase == "memory":
            return _memory(owner)
        if phase == "propose":
            return _body(
                private_thoughts="Repeal the penalty.",
                type="REPEAL",
                target_rule_id="206",
                new_text=None,
                rationale="The penalty is too harsh.",
            )
        if phase == "discuss":
            return _body(
                private_thoughts="Suggest text.",
                discussion_text="Write the replacement down.",
            )
        if phase == "revise":
            return _body(
                private_thoughts="Attach text but leave the type.",
                action="MODIFY",
                type="REPEAL",
                new_text=AMENDMENT,
                rationale="Let's amend Rule 206 rather than repeal it.",
            )
        if phase == "vote":
            return _yes()
        return _judge(phase)

    _make_game(game_dir)
    log = _run(game_dir, reply, max_turns=1)
    revises = [call for call in log if call.phase == "revise"]
    assert len(revises) == 2
    rules = _rules(game_dir)
    assert "206" not in rules
    assert "301" not in rules
    assert AMENDMENT not in rules.values()
    for ballot in [call.texts[-1] for call in log if call.phase == "vote"]:
        assert "**Type:** Repeal" in ballot
        assert "**New Text:** N/A" in ballot
        assert AMENDMENT not in ballot
    judge_text = "\n".join(
        [call for call in log if call.phase == "judge_veto"][0].texts
    )
    assert "**Type:** Repeal" in judge_text
    assert AMENDMENT not in judge_text


def test_amend_without_text_is_retried_then_kept(tmp_path: Path) -> None:
    """An AMEND with no text is not inferred from the rationale."""
    game_dir = tmp_path / "amend-without-text"

    def reply(phase: str, owner: str, _texts: list[str]) -> str:
        if phase == "memory":
            return _memory(owner)
        if phase == "propose":
            return _body(
                private_thoughts="Repeal the penalty.",
                type="REPEAL",
                target_rule_id="206",
                new_text=None,
                rationale="The penalty is too harsh.",
            )
        if phase == "discuss":
            return _body(
                private_thoughts="Ask for an amendment.",
                discussion_text="Please amend it instead.",
            )
        if phase == "revise":
            return _body(
                private_thoughts="Name AMEND but supply no text.",
                action="MODIFY",
                type="AMEND",
                new_text=None,
                rationale="Let's amend Rule 206 rather than repeal it.",
            )
        if phase == "vote":
            return _yes()
        return _judge(phase)

    _make_game(game_dir)
    log = _run(game_dir, reply, max_turns=1)
    assert len([call for call in log if call.phase == "revise"]) == 2
    rules = _rules(game_dir)
    assert "206" not in rules
    assert "301" not in rules
    ballot = [call.texts[-1] for call in log if call.phase == "vote"][0]
    assert "**Type:** Repeal" in ballot
    assert "rather than repeal" not in ballot
