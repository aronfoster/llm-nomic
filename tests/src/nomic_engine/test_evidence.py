"""Offline evidence: replay rules, scores, and proposer; record prompts.

No live or paid model calls. Players and the judge are
``ScriptedApiClient`` fakes. Prompt records go through the same file
log the game process uses.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.nomic_engine.archive import (
    export_game,
    import_archive,
    verify_archive,
)
from src.nomic_engine.data_models import (
    ChatMessage,
    CompletionResult,
    GameState,
    JudgeType,
    ModelDefinition,
    ModelLibrary,
    PlayerConfig,
)
from src.nomic_engine.game_creator import create_game_files, load_initial_rules
from src.nomic_engine.llm.prompt_input_log import (
    PromptCall,
    PromptInputRecord,
    iter_prompt_inputs,
    log_prompt_input,
)
from src.nomic_engine.llm.retry_helper import llm_retry_loop
from src.nomic_engine.main import run_game, setup_logging
from src.nomic_engine.secret_canaries import redact_secret_canaries
from tests.scripted_client import ScriptedApiClient

SCRIPTED_MODEL = ModelDefinition(
    id="scripted-model",
    provider="openai",
    api_model_id="scripted-model",
    env_key_name="OPENAI_API_KEY",
)
PLAYERS = ("Ada", "Grace")
CANARY = "sk-ant-api03-CANARYVALUE99"
PEM_BODY = "MIIEowIBAAKCAQEAnotarealsecretkeybodyXXXX"
PEM_TAIL = "YWJj"
PEM_BLOCK = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    f"{PEM_BODY}\n"
    f"{PEM_TAIL}\n"
    "-----END RSA PRIVATE KEY-----\n"
)
ENV_SECRET = "OPENAI_API_KEY=placed-in-the-prompt"
BEARER = "Authorization: Bearer tokentokenvalue"
RULE_202 = "One turn consists of two parts"
FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "game_review"
    / "p3b-sample.lnomic.zip"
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


class _UniqueRuleClient(ScriptedApiClient):
    """ADD proposals whose text identifies which call produced them."""

    def __init__(self, owner: str, seq: list[int]) -> None:
        super().__init__(owner, score_delta=3)
        self._seq = seq

    def _reply(self, phase: str, messages: list[ChatMessage]) -> str:
        if phase != "propose":
            return super()._reply(phase, messages)
        self._proposal_count += 1
        self._seq[0] += 1
        number = self._seq[0]
        body = {
            "private_thoughts": "Scripted proposal.",
            "type": "ADD",
            "target_rule_id": None,
            "new_text": f"Unique scripted rule {number}",
            "rationale": "Politeness is harmless.",
        }
        return json.dumps(body)


def _make_game(game_dir: Path) -> None:
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(
                name=name,
                model_id=SCRIPTED_MODEL.id,
                personality="none",
            )
            for name in PLAYERS
        ],
        initial_rules=load_initial_rules(),
        judge_type=JudgeType.LLM,
        judge_model=SCRIPTED_MODEL,
        target_score=100,
    )


def _run(game_dir: Path, turns: int) -> None:
    library = ModelLibrary(models=[SCRIPTED_MODEL])
    seq = [0]

    def fake_player(model_config: Any, **_: Any) -> _UniqueRuleClient:
        return _UniqueRuleClient("player", seq)

    def fake_judge(model_config: Any, **_: Any) -> _UniqueRuleClient:
        return _UniqueRuleClient("judge", seq)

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
        run_game(str(game_dir), max_turns=turns)


def _load_state(game_dir: Path) -> GameState:
    return GameState.model_validate_json(
        (game_dir / "game_state.json").read_text(encoding="utf-8")
    )


def _records(game_dir: Path) -> list[PromptInputRecord]:
    text = (game_dir / "game_log.jsonl").read_text(encoding="utf-8")
    return iter_prompt_inputs(text)


def _one(
    records: list[PromptInputRecord],
    *,
    participant: str,
    call_type: str,
    move_number: int,
) -> PromptInputRecord:
    matches = [
        record
        for record in records
        if record.participant == participant
        and record.call_type == call_type
        and record.move_number == move_number
    ]
    assert len(matches) == 1
    return matches[0]


def _joined(record: PromptInputRecord) -> str:
    return "\n".join(message.content for message in record.messages)


def _rules_section(text: str) -> str:
    marker = "=== ALL CURRENT RULES ==="
    start = text.index(marker) + len(marker)
    rest = text[start:]
    end = rest.find("\n===")
    if end == -1:
        return rest
    return rest[:end]


def _completed_moves(transcript: str) -> list[tuple[int, str, dict[str, int]]]:
    """Return (move, proposer name, post-resolution scores) in order."""
    parts = re.split(r"(?m)^## MOVE #(\d+)\s*$", transcript)
    # parts[0] is the preamble. Then number, body, number, body, ...
    moves: list[tuple[int, str, dict[str, int]]] = []
    index = 1
    while index + 1 < len(parts):
        number = int(parts[index])
        body = parts[index + 1]
        index += 2
        if "**Vote Result:**" not in body:
            continue
        proposer_match = re.search(r"^\*\*Proposer:\*\* (\S+)", body, re.M)
        assert proposer_match is not None
        scores: dict[str, int] = {}
        score_at = body.index("### Scores")
        for name, points in re.findall(
            r"^- \*\*(.+):\*\* (-?\d+)\s*$",
            body[score_at:],
            re.M,
        ):
            scores[name] = int(points)
        moves.append((number, proposer_match.group(1), scores))
    return moves


def test_multi_turn_files_reconstruct_rules_scores_and_proposer(
    tmp_path: Path,
) -> None:
    game_dir = tmp_path / "evidence-game"
    _make_game(game_dir)
    _run(game_dir, turns=2)

    state = _load_state(game_dir)
    transcript = (game_dir / "game_transcript.md").read_text(encoding="utf-8")
    moves = _completed_moves(transcript)

    assert state.turn_order == ["Ada", "Grace"]
    assert state.current_player_name == "Ada"
    assert state.move_number == 3
    assert moves == [
        (1, "Ada", {"Ada": 3, "Grace": 0}),
        (2, "Grace", {"Ada": 3, "Grace": 3}),
    ]
    assert state.scores == moves[-1][2]

    rules = (game_dir / "rules.jsonl").read_text(encoding="utf-8")
    assert "Unique scripted rule 1" in rules
    assert "Unique scripted rule 2" in rules

    records = _records(game_dir)
    ada_propose = _one(
        records, participant="Ada", call_type="propose", move_number=1
    )
    grace_propose = _one(
        records, participant="Grace", call_type="propose", move_number=2
    )
    judge_turn_1 = _one(
        records, participant="Judge", call_type="judge_score", move_number=1
    )
    judge_turn_2 = _one(
        records, participant="Judge", call_type="judge_score", move_number=2
    )
    assert ada_propose.attempt == 1
    assert grace_propose.attempt == 1

    ada_system = ada_propose.messages[0].content
    grace_system = grace_propose.messages[0].content
    assert ada_propose.messages[0].role == "system"
    assert "Turn order: Ada, Grace" in ada_system
    assert "Turn order: Ada, Grace" in grace_system
    assert "- Ada: 0" in ada_system
    assert "- Grace: 0" in ada_system
    assert "- Ada: 3" in grace_system
    assert "- Grace: 0" in grace_system

    ada_rules = _rules_section(ada_system)
    grace_rules = _rules_section(grace_system)
    assert RULE_202 in ada_rules
    assert RULE_202 in grace_rules
    assert "Unique scripted rule 1" not in ada_rules
    assert "Unique scripted rule 2" not in ada_rules
    assert "Unique scripted rule 1" in grace_rules
    assert "Unique scripted rule 2" not in grace_rules

    judge_1 = judge_turn_1.messages[0].content
    judge_2 = judge_turn_2.messages[0].content
    assert "**Proposer:** Ada" in judge_1
    assert "**Proposer:** Grace" in judge_2
    assert "- Ada: 0" in judge_1
    assert "- Ada: 3" in judge_2
    assert "Unique scripted rule 1" not in _rules_section(judge_1)
    assert "Unique scripted rule 1" in _rules_section(judge_2)
    assert "Unique scripted rule 2" not in _rules_section(judge_2)
    assert "Unique scripted rule 2" in judge_2

    memory = _one(
        records,
        participant="Ada",
        call_type="memory_update",
        move_number=1,
    )
    assert memory.move_number == 1

    usage = (game_dir / "token_usage.jsonl").read_text(encoding="utf-8")
    assert "PROMPT_INPUT" not in usage
    assert "=== ALL CURRENT RULES ===" not in usage
    log_text = (game_dir / "game_log.jsonl").read_text(encoding="utf-8")
    assert CANARY not in log_text
    assert "Authorization:" not in log_text
    prompt_bytes = sum(
        len(line.encode("utf-8"))
        for line in log_text.splitlines()
        if "PROMPT_INPUT" in line
    )
    # This 2-turn game writes about 99 KiB of PROMPT_INPUT lines
    # (about 4.5 KiB per call) and the ruleset marker 6 times.
    # Logging every message in full was about 306 KiB and 22 copies.
    assert prompt_bytes < 120_000
    assert log_text.count("=== ALL CURRENT RULES ===") <= 8

    archive = export_game(game_dir, tmp_path / "evidence.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "resumable"
    parent = tmp_path / "restored"
    parent.mkdir()
    restored = import_archive(archive, parent)
    assert _load_state(restored).scores == {"Ada": 3, "Grace": 3}
    assert _records(restored) == records


def test_prompt_input_redacts_canaries_and_archive_accepts_the_log(
    tmp_path: Path,
) -> None:
    game_dir = tmp_path / "canary-game"
    _make_game(game_dir)
    original = (
        f"rule text\n{CANARY}\n{ENV_SECRET}\n{BEARER}\n"
        f"{PEM_BLOCK}"
        "after the key\n"
    )
    message = ChatMessage(role="user", content=original)
    with _file_log(game_dir):
        log_prompt_input(
            participant="Ada",
            call_type="propose",
            move_number=1,
            attempt=1,
            messages=[message],
        )
    assert message.content == original

    log_text = (game_dir / "game_log.jsonl").read_text(encoding="utf-8")
    assert CANARY not in log_text
    assert "placed-in-the-prompt" not in log_text
    assert "Bearer" not in log_text
    assert "PRIVATE KEY" not in log_text
    assert PEM_BODY not in log_text
    assert PEM_TAIL not in log_text
    assert "after the key" in log_text
    assert "[redacted]" in log_text

    records = iter_prompt_inputs(log_text)
    assert len(records) == 1
    assert records[0].messages[0].content.startswith("rule text\n")
    assert "rule text" in records[0].messages[0].content
    assert CANARY not in records[0].messages[0].content

    archive = export_game(game_dir, tmp_path / "redacted.lnomic.zip")
    verify_archive(archive)
    blob = archive.read_bytes()
    assert CANARY.encode() not in blob
    assert b"placed-in-the-prompt" not in blob
    with zipfile.ZipFile(archive) as zipped:
        logged = zipped.read("game/game_log.jsonl")
    assert b"[redacted]" in logged
    assert CANARY.encode() not in logged
    assert PEM_BODY.encode() not in logged
    assert PEM_BODY.encode() not in blob


def test_redact_removes_entire_private_key_block() -> None:
    redacted = redact_secret_canaries(f"before\n{PEM_BLOCK}after\n")
    assert redacted == "before\n[redacted]\nafter\n"
    assert PEM_BODY not in redacted
    assert PEM_TAIL not in redacted
    assert "PRIVATE KEY" not in redacted


def test_redact_removes_private_key_body_when_end_line_is_missing() -> None:
    text = (
        "before\n"
        "-----BEGIN OPENSSH PRIVATE KEY-----\n"
        f"{PEM_BODY}\n"
        f"{PEM_TAIL}\n"
        "still public\n"
    )
    redacted = redact_secret_canaries(text)
    assert PEM_BODY not in redacted
    assert PEM_TAIL not in redacted
    assert "PRIVATE KEY" not in redacted
    assert redacted == "before\n[redacted]\nstill public\n"


def test_redact_removes_encrypted_private_key_block() -> None:
    text = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "Proc-Type: 4,ENCRYPTED\n"
        "DEK-Info: DES-EDE3-CBC,0123456789ABCDEF\n"
        "\n"
        f"{PEM_BODY}\n"
        "-----END RSA PRIVATE KEY-----\n"
    )
    redacted = redact_secret_canaries(text)
    assert redacted == "[redacted]\n"
    assert PEM_BODY not in redacted
    assert "0123456789ABCDEF" not in redacted
    assert "ENCRYPTED" not in redacted


def test_redact_two_private_key_blocks_keeps_the_text_between() -> None:
    redacted = redact_secret_canaries(f"{PEM_BLOCK}middle\n{PEM_BLOCK}")
    assert redacted == "[redacted]\nmiddle\n[redacted]\n"
    assert PEM_BODY not in redacted


def test_prompt_input_stores_repeated_text_once_per_game_log(
    tmp_path: Path,
) -> None:
    shared = "=== ALL CURRENT RULES ===\n" + ("rule\n" * 40)
    for name in ("game-a", "game-b"):
        game_dir = tmp_path / name
        game_dir.mkdir()
        with _file_log(game_dir):
            for attempt, note in ((1, "one"), (2, "two")):
                log_prompt_input(
                    participant="Ada",
                    call_type="propose",
                    move_number=1,
                    attempt=attempt,
                    messages=[
                        ChatMessage(role="system", content=shared),
                        ChatMessage(role="user", content=note),
                    ],
                )
        raw = (game_dir / "game_log.jsonl").read_text(encoding="utf-8")
        assert raw.count("=== ALL CURRENT RULES ===") == 1
        assert "one" in raw
        assert "two" in raw
        records = iter_prompt_inputs(raw)
        assert records == iter_prompt_inputs(raw)
        assert records[0].messages[0].content == shared
        assert records[1].messages[0].content == shared
        assert (
            records[0].messages[0].content_sha256
            == records[1].messages[0].content_sha256
        )
        assert records[1].messages[1].content == "two"
        assert "unresolved_repeat" not in raw
        assert all(
            message.content is not None and message.unresolved_repeat is False
            for record in records
            for message in record.messages
        )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _prompt_line(messages: list[dict[str, str]]) -> str:
    payload = {
        "kind": "prompt_input",
        "participant": "Ada",
        "call_type": "propose",
        "move_number": 1,
        "attempt": 1,
        "messages": messages,
    }
    return "PROMPT_INPUT " + json.dumps(payload)


def _with_content(role: str, content: str) -> dict[str, str]:
    return {
        "role": role,
        "content": content,
        "content_sha256": _sha256(content),
    }


def _hash_only(role: str, digest: str) -> dict[str, str]:
    return {"role": role, "content_sha256": digest}


def test_missing_prompt_referent_marks_that_message_only() -> None:
    """A cited hash with no stored text does not fail the rest of the log.

    The middle record repeats a message that is in the file and cites
    one hash that is not. Only the missing citation is unresolved.
    """
    missing = "cd" * 32
    log_text = "\n".join(
        [
            _prompt_line([_with_content("system", "rules in force")]),
            _prompt_line(
                [
                    _hash_only("system", _sha256("rules in force")),
                    _hash_only("user", missing),
                ]
            ),
            _prompt_line([_with_content("user", "still readable")]),
        ]
    )
    records = iter_prompt_inputs(log_text)
    assert [len(record.messages) for record in records] == [1, 2, 1]
    assert records[0].messages[0].content == "rules in force"
    assert records[0].messages[0].unresolved_repeat is False
    resolved = records[1].messages[0]
    assert resolved.content == "rules in force"
    assert resolved.unresolved_repeat is False
    unresolved = records[1].messages[1]
    assert unresolved.content is None
    assert unresolved.unresolved_repeat is True
    assert unresolved.content_sha256 == missing
    assert unresolved.role == "user"
    assert records[2].messages[0].content == "still readable"
    assert records[2].messages[0].unresolved_repeat is False


def test_malformed_prompt_input_still_fails_the_read() -> None:
    valid = _prompt_line([_with_content("user", "kept")])
    log_text = valid + "\nPROMPT_INPUT {not-json}\n"
    with pytest.raises(ValueError, match="failed validation") as caught:
        iter_prompt_inputs(log_text)
    message = str(caught.value)
    assert "kept" not in message
    assert "not-json" not in message


def test_swallowed_write_failure_does_not_cite_unstored_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handler that swallows a failed write must not count as stored.

    Python logging reports that failure with Handler.handleError and
    then returns. The next record has to inline the text again.
    """
    game_dir = tmp_path / "full-disk"
    game_dir.mkdir()
    monkeypatch.setattr(logging, "raiseExceptions", False)
    failed = {"once": False}

    with _file_log(game_dir):
        handler = _game_log_handler()
        original = handler.emit

        def emit(record: logging.LogRecord) -> None:
            if not failed["once"]:
                failed["once"] = True
                try:
                    raise OSError("disk full")
                except OSError:
                    handler.handleError(record)
                return
            original(record)

        monkeypatch.setattr(handler, "emit", emit)
        for attempt in (1, 2):
            log_prompt_input(
                participant="Ada",
                call_type="propose",
                move_number=1,
                attempt=attempt,
                messages=[
                    ChatMessage(role="user", content="alpha-rules"),
                ],
            )

    raw = (game_dir / "game_log.jsonl").read_text(encoding="utf-8")
    records = iter_prompt_inputs(raw)
    assert len(records) == 1
    message = records[0].messages[0]
    assert message.content == "alpha-rules"
    assert message.unresolved_repeat is False
    assert raw.count("PROMPT_INPUT") == 1
    assert "alpha-rules" in raw


def _game_log_handler() -> logging.FileHandler:
    for handler in logging.getLogger().handlers:
        filename = getattr(handler, "baseFilename", None)
        if isinstance(filename, str) and filename.endswith("game_log.jsonl"):
            if isinstance(handler, logging.FileHandler):
                return handler
    raise AssertionError("game log handler missing")


def test_setup_logging_enables_prompt_input_capture(tmp_path: Path) -> None:
    game_dir = tmp_path / "level-game"
    game_dir.mkdir()
    prompt_logger = logging.getLogger("src.nomic_engine.llm.prompt_input_log")
    with _file_log(game_dir):
        assert prompt_logger.isEnabledFor(logging.INFO)
        log_prompt_input(
            participant="Ada",
            call_type="propose",
            move_number=1,
            attempt=1,
            messages=[ChatMessage(role="user", content="visible-to-the-log")],
        )
    log_text = (game_dir / "game_log.jsonl").read_text(encoding="utf-8")
    assert "PROMPT_INPUT" in log_text
    assert "visible-to-the-log" in log_text


def test_retry_records_each_attempt(tmp_path: Path) -> None:
    game_dir = tmp_path / "retry-game"
    game_dir.mkdir()
    (game_dir / "game_log.jsonl").write_text("", encoding="utf-8")
    calls = {"n": 0}

    def get_completion(
        messages: list[ChatMessage], *, use_cache_control: bool = True
    ) -> CompletionResult:
        del messages, use_cache_control
        calls["n"] += 1
        if calls["n"] == 1:
            text = "not-json"
        else:
            text = '{"ok": true}'
        return CompletionResult(
            text=text, raw_response=None, client_latency_ms=0
        )

    def parse_fn(text: str) -> dict[str, bool]:
        if text == "not-json":
            raise ValueError("bad json")
        return {"ok": True}

    class _Client:
        def get_completion(
            self,
            messages: list[ChatMessage],
            *,
            use_cache_control: bool = True,
        ) -> CompletionResult:
            return get_completion(
                messages, use_cache_control=use_cache_control
            )

    with _file_log(game_dir):
        parsed = llm_retry_loop(
            history=[ChatMessage(role="user", content="go")],
            api_client=_Client(),
            parse_fn=parse_fn,
            max_retries=2,
            retry_template="retry {validation_error}",
            actor_label="Ada",
            action_description="thinking",
            prompt_call=PromptCall("Ada", "propose", 4),
        )
    assert parsed == {"ok": True}
    records = _records(game_dir)
    assert [record.attempt for record in records] == [1, 2]
    assert records[1].messages[-1].content == "retry bad json"
    assert records[0].move_number == 4
    assert records[1].call_type == "propose"


def test_prior_sample_archive_is_unchanged() -> None:
    manifest = verify_archive(FIXTURE)
    assert manifest.game_id == "p3b-sample"
    with zipfile.ZipFile(FIXTURE) as zipped:
        log_text = zipped.read("game/game_log.jsonl").decode("utf-8")
        state = json.loads(zipped.read("game/game_state.json"))
    assert iter_prompt_inputs(log_text) == []
    assert "PROMPT_INPUT" not in log_text
    assert state["scores"]["Ada"] == 6
    assert state["scores"]["Grace"] == 3


def test_log_prompt_input_does_not_raise_when_logging_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(
        "src.nomic_engine.llm.prompt_input_log.logger.isEnabledFor",
        lambda _level: True,
    )
    monkeypatch.setattr(
        "src.nomic_engine.llm.prompt_input_log.logger.info",
        _boom,
    )
    log_prompt_input(
        participant="Ada",
        call_type="propose",
        move_number=1,
        attempt=1,
        messages=[ChatMessage(role="user", content="hello")],
    )
