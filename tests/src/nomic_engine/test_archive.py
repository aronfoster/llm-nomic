"""Offline tests for the game archive export, verify, and import."""

from __future__ import annotations

import hashlib
import json
import stat
import subprocess
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.nomic_engine.archive import (
    ArchiveError,
    export_game,
    import_archive,
    main,
    verify_archive,
)
from src.nomic_engine.core.rules_manager import RulesManager
from src.nomic_engine.data_models import (
    GameState,
    JudgeType,
    ModelDefinition,
    ModelLibrary,
    PlayerConfig,
    Proposal,
    ProposalType,
)
from src.nomic_engine.game_creator import create_game_files, load_initial_rules
from src.nomic_engine.main import run_game
from tests.scripted_client import ScriptedApiClient

SCRIPTED_MODEL = ModelDefinition(
    id="scripted-model",
    provider="openai",
    api_model_id="scripted-model",
    env_key_name="OPENAI_API_KEY",
)
LIBRARY_MODEL = ModelDefinition(
    id="gpt-5-mini",
    provider="openai",
    api_model_id="gpt-5-mini",
    env_key_name="OPENAI_API_KEY",
)
PLAYERS = ("Ada", "Grace")
CANARY = "sk-ant-api03-CANARYVALUE99"


def _make_game(
    game_dir: Path,
    *,
    model: ModelDefinition = SCRIPTED_MODEL,
    target_score: int | None = 100,
    personality: str = "none",
) -> None:
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(
                name=name,
                model_id=model.id,
                personality=personality,
            )
            for name in PLAYERS
        ],
        initial_rules=load_initial_rules(),
        judge_type=JudgeType.LLM,
        judge_model=model,
        target_score=target_score,
    )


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
    ):
        run_game(str(game_dir), max_turns=max_turns)


def _allowlisted(game_dir: Path) -> dict[str, bytes]:
    paths: list[Path] = []
    for name in (
        "config.yml",
        "turn_structure.yml",
        "game_state.json",
        "rules.jsonl",
        "rules.md",
        "game_transcript.md",
        "game_log.jsonl",
        "token_usage.jsonl",
    ):
        candidate = game_dir / name
        if candidate.is_file():
            paths.append(candidate)
    memory_dir = game_dir / "memories"
    if memory_dir.is_dir():
        paths.extend(
            sorted(
                path
                for path in memory_dir.rglob("*_MEMORY.md")
                if path.is_file() and not path.is_symlink()
            )
        )
    snapshot_dir = game_dir / "snapshots"
    if snapshot_dir.is_dir():
        paths.extend(
            sorted(path for path in snapshot_dir.rglob("*") if path.is_file())
        )
    return {
        path.relative_to(game_dir).as_posix(): path.read_bytes()
        for path in paths
    }


def _load_state(game_dir: Path) -> GameState:
    return GameState.model_validate_json(
        (game_dir / "game_state.json").read_text(encoding="utf-8")
    )


def _names(archive: Path) -> set[str]:
    with zipfile.ZipFile(archive) as handle:
        return set(handle.namelist())


def _repack(
    source: Path,
    destination: Path,
    replace: dict[str, bytes],
) -> None:
    with (
        zipfile.ZipFile(source) as incoming,
        zipfile.ZipFile(destination, "w") as outgoing,
    ):
        for info in incoming.infolist():
            payload = incoming.read(info)
            if info.filename in replace:
                payload = replace[info.filename]
            outgoing.writestr(info.filename, payload)


def test_fresh_game_round_trip_preserves_bytes(tmp_path: Path) -> None:
    game_dir = tmp_path / "fresh-game"
    _make_game(game_dir, model=LIBRARY_MODEL, personality="friendly")
    (game_dir / "snapshots").mkdir()
    (game_dir / "snapshots" / "note.txt").write_text(
        "boundary note\n", encoding="utf-8"
    )
    (game_dir / ".env").write_text(
        "OPENAI_API_KEY=not-exported\n", encoding="utf-8"
    )
    (game_dir / "CODEX_HOME").mkdir()
    (game_dir / "CODEX_HOME" / "auth.json").write_text(
        '{"token": "nope"}\n', encoding="utf-8"
    )
    (game_dir / "memories" / "secret.txt").write_text(
        "token=nope\n", encoding="utf-8"
    )
    (game_dir / "token_usage.jsonl").unlink()

    archive = export_game(game_dir, tmp_path / "fresh.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "resumable"
    assert manifest.checkpoint.verified is True
    assert manifest.checkpoint.completed_turn == 0
    assert manifest.checkpoint.current_move_number == 1
    assert manifest.status.status == "in_progress"
    assert manifest.status.stop_reason is None
    assert manifest.status.stop_reason_source == "missing"
    assert manifest.engine.commit_source == "git"
    assert manifest.engine.version is None
    assert manifest.engine.prompts_source == "present"
    assert manifest.ruleset.source == "present"
    assert manifest.ruleset.rules_in_force
    missing = [
        record
        for record in manifest.files
        if record.path == "game/token_usage.jsonl"
    ]
    assert missing[0].status == "missing"
    assert missing[0].sha256 is None
    names = _names(archive)
    assert "game/token_usage.jsonl" not in names
    assert not any(".env" in name or "CODEX_HOME" in name for name in names)
    assert "game/memories/secret.txt" not in names
    assert "game/snapshots/note.txt" in names
    ada = next(item for item in manifest.participants if item.name == "Ada")
    assert ada.provider == "openai"
    assert ada.api_model_id == "gpt-5-mini"
    assert ada.identifier_source == "model_library"
    judge = next(
        item for item in manifest.participants if item.role == "judge"
    )
    assert judge.provider == "openai"
    assert judge.identifier_source == "config"
    friendly = next(
        item for item in manifest.personalities if item.name == "friendly"
    )
    assert friendly.sha256 is not None
    personality_bytes = Path("personalities/friendly.md").read_bytes()
    assert friendly.sha256 == hashlib.sha256(personality_bytes).hexdigest()

    restored_parent = tmp_path / "restored"
    restored_parent.mkdir()
    restored = import_archive(archive, restored_parent)
    assert restored == restored_parent / "fresh-game"
    original = _allowlisted(game_dir)
    assert _allowlisted(restored) == original
    assert not (restored / ".env").exists()
    assert not (restored / "token_usage.jsonl").exists()


def test_scripted_game_resumes_at_verified_checkpoint(tmp_path: Path) -> None:
    original = tmp_path / "scripted-game"
    _make_game(original, target_score=4)
    _run_scripted(original, max_turns=1)
    after_one = _load_state(original)
    assert after_one.current_player_name == "Grace"
    assert after_one.scores["Ada"] == 3

    archive = export_game(original, tmp_path / "scripted.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "resumable"
    assert manifest.checkpoint.verified is True
    assert manifest.checkpoint.completed_turn == 1
    assert manifest.checkpoint.current_move_number == after_one.move_number
    assert manifest.game_id == "scripted-game"

    parent = tmp_path / "imported"
    parent.mkdir()
    restored = import_archive(archive, parent)
    assert _allowlisted(restored) == _allowlisted(original)

    _run_scripted(original, max_turns=1)
    _run_scripted(restored, max_turns=1)
    assert _load_state(restored) == _load_state(original)
    assert (restored / "rules.jsonl").read_bytes() == (
        original / "rules.jsonl"
    ).read_bytes()


def test_cli_export_verify_import(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    game_dir = tmp_path / "cli-game"
    _make_game(game_dir)
    archive = tmp_path / "cli.lnomic.zip"
    parent = tmp_path / "out"
    parent.mkdir()

    assert (
        main(["export", "--game-dir", str(game_dir), "--output", str(archive)])
        == 0
    )
    exported = capsys.readouterr()
    assert "checkpoint: resumable" in exported.out
    assert "resumable: yes" in exported.out

    assert main(["verify", str(archive)]) == 0
    verified = capsys.readouterr()
    assert "resumable: yes" in verified.out

    assert main(["import", str(archive), "--dest", str(parent)]) == 0
    imported = capsys.readouterr()
    assert "resumable: yes" in imported.out
    assert (parent / "cli-game" / "game_state.json").is_file()


def test_secret_canary_refuses_export(tmp_path: Path) -> None:
    game_dir = tmp_path / "canary-game"
    _make_game(game_dir)
    transcript = game_dir / "game_transcript.md"
    transcript.write_text(
        f"notes\n{CANARY}\n",
        encoding="utf-8",
    )
    archive = tmp_path / "should-not-exist.lnomic.zip"
    with pytest.raises(ArchiveError) as caught:
        export_game(game_dir, archive)
    message = str(caught.value)
    assert "secret canary" in message
    assert "openai-key" in message
    assert CANARY not in message
    assert not archive.exists()


def test_ordinary_words_are_not_openai_key_canaries(tmp_path: Path) -> None:
    game_dir = tmp_path / "ordinary-words"
    _make_game(game_dir)
    (game_dir / "game_transcript.md").write_text(
        "Use a task-specific, risk-adjusted, risk-management approach.\n",
        encoding="utf-8",
    )
    archive = export_game(game_dir, tmp_path / "ordinary.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "resumable"


def test_private_key_end_marker_refuses_export(tmp_path: Path) -> None:
    game_dir = tmp_path / "pem-end"
    _make_game(game_dir)
    body = "MIIEowIBAAKCAQEAnotarealsecretkeybodyXXXX"
    (game_dir / "game_transcript.md").write_text(
        f"-----END RSA PRIVATE KEY-----\n{body}\n",
        encoding="utf-8",
    )
    archive = tmp_path / "should-not-exist.lnomic.zip"
    with pytest.raises(ArchiveError) as caught:
        export_game(game_dir, archive)
    message = str(caught.value)
    assert "private-key" in message
    assert body not in message
    assert not archive.exists()


def test_env_assignment_canary_refuses_export(tmp_path: Path) -> None:
    game_dir = tmp_path / "env-canary"
    _make_game(game_dir)
    (game_dir / "game_log.jsonl").write_text(
        "OPENAI_API_KEY=placed-in-the-log\n",
        encoding="utf-8",
    )
    with pytest.raises(ArchiveError) as caught:
        export_game(game_dir, tmp_path / "nope.lnomic.zip")
    assert "env-assignment" in str(caught.value)
    assert "placed-in-the-log" not in str(caught.value)


def test_checksum_mismatch_refuses_verify_and_import(tmp_path: Path) -> None:
    game_dir = tmp_path / "checksum-game"
    _make_game(game_dir)
    archive = export_game(game_dir, tmp_path / "good.lnomic.zip")
    damaged = tmp_path / "damaged.lnomic.zip"
    with zipfile.ZipFile(archive) as handle:
        config = handle.read("game/config.yml")
    flipped = bytearray(config)
    flipped[0] ^= 0x01
    _repack(archive, damaged, {"game/config.yml": bytes(flipped)})

    with pytest.raises(ArchiveError) as caught:
        verify_archive(damaged)
    assert "inventory" in str(caught.value) or "checksum" in str(caught.value)
    parent = tmp_path / "dest"
    parent.mkdir()
    with pytest.raises(ArchiveError):
        import_archive(damaged, parent)
    assert list(parent.iterdir()) == []


def test_verify_rejects_checkpoint_lie(tmp_path: Path) -> None:
    game_dir = tmp_path / "lie-game"
    _make_game(game_dir)
    (game_dir / "game_transcript.md").write_text(
        "## MOVE #1\n\n**Vote Result:** PASSED\n",
        encoding="utf-8",
    )
    archive = export_game(game_dir, tmp_path / "partial.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "diagnostic_only"
    payload = json.loads(
        zipfile.ZipFile(archive).read("manifest.json").decode("utf-8")
    )
    payload["checkpoint"]["kind"] = "resumable"
    payload["checkpoint"]["verified"] = True
    payload["checkpoint"]["completed_turn"] = 0
    payload["checkpoint"]["reasons"] = []
    lied = tmp_path / "lied.lnomic.zip"
    _repack(
        archive,
        lied,
        {"manifest.json": (json.dumps(payload) + "\n").encode("utf-8")},
    )
    with pytest.raises(ArchiveError) as caught:
        verify_archive(lied)
    assert "checkpoint" in str(caught.value)


def _malicious_zip(
    path: Path, entries: list[tuple[str, bytes] | zipfile.ZipInfo]
) -> None:
    with zipfile.ZipFile(path, "w") as handle:
        for entry in entries:
            if isinstance(entry, zipfile.ZipInfo):
                handle.writestr(entry, b"../.env")
            else:
                name, payload = entry
                handle.writestr(name, payload)


def test_path_traversal_symlink_and_absolute_entries_are_refused(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "dest"
    parent.mkdir()
    sentinel = tmp_path / "outside.txt"

    traversal = tmp_path / "traversal.zip"
    _malicious_zip(
        traversal,
        [("manifest.json", b"{}"), ("../outside.txt", b"escaped\n")],
    )
    with pytest.raises(ArchiveError) as caught:
        import_archive(traversal, parent)
    assert "traversal" in str(caught.value)
    assert not sentinel.exists()
    assert list(parent.iterdir()) == []

    absolute = tmp_path / "absolute.zip"
    _malicious_zip(
        absolute,
        [("manifest.json", b"{}"), ("/tmp/outside.txt", b"escaped\n")],
    )
    with pytest.raises(ArchiveError) as caught:
        verify_archive(absolute)
    assert "absolute" in str(caught.value) or "traversal" in str(caught.value)

    link = tmp_path / "link.zip"
    info = zipfile.ZipInfo("game/config.yml")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    _malicious_zip(link, [("manifest.json", b"{}"), info])
    with pytest.raises(ArchiveError) as caught:
        verify_archive(link)
    assert "symlink" in str(caught.value)


def test_import_refuses_existing_game_directory(tmp_path: Path) -> None:
    game_dir = tmp_path / "collision-game"
    _make_game(game_dir)
    archive = export_game(game_dir, tmp_path / "collision.lnomic.zip")
    parent = tmp_path / "games"
    parent.mkdir()
    first = import_archive(archive, parent)
    original = (first / "config.yml").read_bytes()
    (first / "config.yml").write_bytes(original + b"# kept\n")
    kept = (first / "config.yml").read_bytes()

    with pytest.raises(ArchiveError) as caught:
        import_archive(archive, parent)
    assert "overwrite" in str(caught.value)
    assert (first / "config.yml").read_bytes() == kept


def test_rules_ahead_of_state_are_diagnostic_only(tmp_path: Path) -> None:
    game_dir = tmp_path / "partial-rules"
    _make_game(game_dir)
    with (game_dir / "rules.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"rule_id":"301","text":"partial","status":"mutable"}\n')
    archive = export_game(game_dir, tmp_path / "partial-rules.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "diagnostic_only"
    assert manifest.checkpoint.verified is False
    assert manifest.checkpoint.completed_turn is None
    assert any(
        "next_proposal_id" in reason for reason in manifest.checkpoint.reasons
    )
    parent = tmp_path / "dest"
    parent.mkdir()
    with pytest.raises(ArchiveError) as caught:
        import_archive(archive, parent)
    assert "diagnostic-only" in str(caught.value)
    assert list(parent.iterdir()) == []

    restored = import_archive(archive, parent, allow_diagnostic=True)
    assert restored.is_dir()
    code = main(["import", str(archive), "--dest", str(tmp_path / "unused")])
    assert code == 1


def test_resolved_transcript_without_saved_turn_is_diagnostic(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    game_dir = tmp_path / "partial-turn"
    _make_game(game_dir)
    (game_dir / "game_transcript.md").write_text(
        "## MOVE #1\n\n**Vote Result:** PASSED\n",
        encoding="utf-8",
    )
    archive = export_game(game_dir, tmp_path / "partial-turn.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "diagnostic_only"
    assert manifest.checkpoint.verified is False
    assert any(
        "transcript resolves MOVE #1" in reason
        for reason in manifest.checkpoint.reasons
    )
    parent = tmp_path / "dest"
    parent.mkdir()
    assert main(["import", str(archive), "--dest", str(parent)]) == 1
    captured = capsys.readouterr()
    assert "diagnostic-only" in captured.err
    assert "resumable: yes" not in captured.out
    assert list(parent.iterdir()) == []


def test_log_phrases_set_status_without_inventing_a_stop(
    tmp_path: Path,
) -> None:
    capped = tmp_path / "capped-game"
    _make_game(capped)
    (capped / "game_log.jsonl").write_text(
        '{"message": "Usage budget exceeded: max_calls_per_game"}\n',
        encoding="utf-8",
    )
    manifest = verify_archive(
        export_game(capped, tmp_path / "capped.lnomic.zip")
    )
    assert manifest.checkpoint.kind == "resumable"
    assert manifest.status.status == "capped"
    assert manifest.status.stop_reason == "Usage budget exceeded"
    assert manifest.status.stop_reason_source == "game_log"

    interrupted = tmp_path / "interrupted-game"
    _make_game(interrupted)
    (interrupted / "game_log.jsonl").write_text(
        "Game interrupted by user\n",
        encoding="utf-8",
    )
    manifest = verify_archive(
        export_game(interrupted, tmp_path / "interrupted.lnomic.zip")
    )
    assert manifest.status.status == "interrupted"
    assert manifest.status.stop_reason == "Game interrupted by user"

    failed = tmp_path / "failed-game"
    _make_game(failed)
    (failed / "game_log.jsonl").write_text(
        "Error during turn execution: boom\n",
        encoding="utf-8",
    )
    manifest = verify_archive(
        export_game(failed, tmp_path / "failed.lnomic.zip")
    )
    assert manifest.status.status == "failed"
    assert manifest.checkpoint.kind == "resumable"

    completed = tmp_path / "completed-game"
    _make_game(completed, target_score=4)
    state = json.loads(
        (completed / "game_state.json").read_text(encoding="utf-8")
    )
    state["scores"]["Ada"] = 4
    (completed / "game_state.json").write_text(
        json.dumps(state), encoding="utf-8"
    )
    manifest = verify_archive(
        export_game(completed, tmp_path / "completed.lnomic.zip")
    )
    assert manifest.status.status == "completed"
    assert manifest.status.stop_reason == "target_score_reached"
    assert manifest.status.stop_reason_source == "derived_from_game_state"
    assert manifest.checkpoint.kind == "resumable"
    assert manifest.checkpoint.completed_turn == 1


def test_clean_turns_completion_records_turn_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    game_dir = tmp_path / "turn-limit-game"
    _make_game(game_dir)
    _run_scripted(game_dir, max_turns=2)
    state = _load_state(game_dir)
    assert state.stop_reason == "turn_limit"
    assert state.move_number == 3

    archive = export_game(game_dir, tmp_path / "turn-limit.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "resumable"
    assert manifest.checkpoint.verified is True
    assert manifest.checkpoint.completed_turn == 2
    assert manifest.status.status == "capped"
    assert manifest.status.stop_reason == "turn_limit"
    assert manifest.status.stop_reason_source == "derived_from_game_state"

    assert main(["verify", str(archive)]) == 0
    printed = capsys.readouterr().out
    assert "status: capped" in printed
    assert "stop_reason: turn_limit" in printed
    assert "stop_reason_source: derived_from_game_state" in printed
    assert "resumable: yes" in printed


def test_legacy_game_without_stop_reason_stays_missing(
    tmp_path: Path,
) -> None:
    game_dir = tmp_path / "legacy-game"
    _make_game(game_dir)
    state = json.loads(
        (game_dir / "game_state.json").read_text(encoding="utf-8")
    )
    state.pop("stop_reason", None)
    (game_dir / "game_state.json").write_text(
        json.dumps(state), encoding="utf-8"
    )
    manifest = verify_archive(
        export_game(game_dir, tmp_path / "legacy.lnomic.zip")
    )
    assert manifest.status.status == "in_progress"
    assert manifest.status.stop_reason is None
    assert manifest.status.stop_reason_source == "missing"
    assert manifest.checkpoint.kind == "resumable"


def test_victory_overrides_recorded_turn_limit(tmp_path: Path) -> None:
    game_dir = tmp_path / "won-after-cap"
    _make_game(game_dir, target_score=4)
    state = json.loads(
        (game_dir / "game_state.json").read_text(encoding="utf-8")
    )
    state["scores"]["Ada"] = 4
    state["stop_reason"] = "turn_limit"
    (game_dir / "game_state.json").write_text(
        json.dumps(state), encoding="utf-8"
    )
    manifest = verify_archive(
        export_game(game_dir, tmp_path / "won-after-cap.lnomic.zip")
    )
    assert manifest.status.status == "completed"
    assert manifest.status.stop_reason == "target_score_reached"
    assert manifest.status.stop_reason_source == "derived_from_game_state"


def test_resume_after_turn_limit_clears_then_rerecords(
    tmp_path: Path,
) -> None:
    game_dir = tmp_path / "resume-turn-limit"
    _make_game(game_dir, target_score=100)
    _run_scripted(game_dir, max_turns=1)
    assert _load_state(game_dir).stop_reason == "turn_limit"

    archive = export_game(game_dir, tmp_path / "resume-limit.lnomic.zip")
    parent = tmp_path / "imported-limit"
    parent.mkdir()
    restored = import_archive(archive, parent)
    _run_scripted(restored, max_turns=1)
    resumed = _load_state(restored)
    assert resumed.stop_reason == "turn_limit"
    assert resumed.move_number == 3
    manifest = verify_archive(
        export_game(restored, tmp_path / "resumed-limit.lnomic.zip")
    )
    assert manifest.checkpoint.kind == "resumable"
    assert manifest.status.stop_reason == "turn_limit"


def test_symlink_game_file_is_refused(tmp_path: Path) -> None:
    game_dir = tmp_path / "link-game"
    _make_game(game_dir)
    secret = tmp_path / "secret.txt"
    secret.write_text("sk-ant-api03-NOTREAD99\n", encoding="utf-8")
    config = game_dir / "config.yml"
    config.unlink()
    config.symlink_to(secret)
    archive = tmp_path / "no-link.lnomic.zip"
    with pytest.raises(ArchiveError) as caught:
        export_game(game_dir, archive)
    assert "symlink" in str(caught.value)
    assert not archive.exists()
    assert "NOTREAD" not in str(caught.value)


def test_unsafe_directory_name_is_refused(tmp_path: Path) -> None:
    game_dir = tmp_path / "bad name"
    _make_game(game_dir)
    with pytest.raises(ArchiveError) as caught:
        export_game(game_dir, tmp_path / "bad.lnomic.zip")
    assert "game id" in str(caught.value)


def test_same_directory_exports_the_same_revision(tmp_path: Path) -> None:
    game_dir = tmp_path / "stable-game"
    _make_game(game_dir)
    first = verify_archive(export_game(game_dir, tmp_path / "one.lnomic.zip"))
    second = verify_archive(export_game(game_dir, tmp_path / "two.lnomic.zip"))
    assert first.revision == second.revision
    assert first.content_sha256 == second.content_sha256
    assert len(first.revision) == 16
    assert first.content_sha256.startswith(first.revision)


def test_recorded_engine_commit_is_head(tmp_path: Path) -> None:
    game_dir = tmp_path / "commit-game"
    _make_game(game_dir)
    manifest = verify_archive(
        export_game(game_dir, tmp_path / "commit.lnomic.zip")
    )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert manifest.engine.commit == head
    prompts = Path("src/nomic_engine/llm/prompts.py").read_bytes()
    assert (
        manifest.engine.prompts_sha256 == hashlib.sha256(prompts).hexdigest()
    )


def test_repeal_saved_before_state_is_diagnostic(tmp_path: Path) -> None:
    """A repeal persisted before transcript and state is not resumable.

    REPEAL removes the target and does not add the proposal id, so the
    rule-id check still passes and a re-rendered rules.md matches. The
    saved game_state is still the previous boundary.
    """
    game_dir = tmp_path / "repeal-gap"
    _make_game(game_dir)
    rules = RulesManager.load_from_jsonl(game_dir / "rules.jsonl")
    target = next(rule for rule in rules.rules if rule.rule_id == "201")
    rules.rules.remove(target)
    rules.save_to_jsonl(game_dir / "rules.jsonl")
    rules.render_to_markdown(game_dir / "rules.md")

    archive = export_game(game_dir, tmp_path / "repeal-gap.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "diagnostic_only"
    assert manifest.checkpoint.verified is False
    assert manifest.checkpoint.completed_turn is None
    assert any(
        "saved ahead of game_state" in reason
        for reason in manifest.checkpoint.reasons
    )
    assert not any(
        "rules.md" in reason for reason in manifest.checkpoint.reasons
    )
    assert not any(
        "next_proposal_id" in reason for reason in manifest.checkpoint.reasons
    )
    parent = tmp_path / "dest"
    parent.mkdir()
    with pytest.raises(ArchiveError) as caught:
        import_archive(archive, parent)
    assert "diagnostic-only" in str(caught.value)
    assert list(parent.iterdir()) == []


def test_multiline_rule_text_stays_resumable(tmp_path: Path) -> None:
    """A saved rule with paragraphs and markdown labels is a real boundary.

    The transcript stores that prose unchanged. Replay must not cut it
    at a blank line or a line starting with ``**`` or ``#`` and then
    claim the rules were saved ahead of game state.
    """
    game_dir = tmp_path / "multiline-rule"
    _make_game(game_dir)
    text = (
        "Players may trade points.\n"
        "\n"
        "Each trade costs 1 point.\n"
        "**Exception:** the Judge may veto a trade.\n"
        "# Notes\n"
        "Trades are public."
    )
    rules = RulesManager.load_from_jsonl(game_dir / "rules.jsonl")
    rules.apply_proposal(
        Proposal(
            proposer_name="Ada",
            move_number=1,
            type=ProposalType.ADD,
            proposal_id="301",
            new_text=text,
            rationale=None,
            private_thoughts=None,
        )
    )
    rules.save_to_jsonl(game_dir / "rules.jsonl")
    rules.render_to_markdown(game_dir / "rules.md")
    state = _load_state(game_dir)
    state.move_number = 2
    state.next_proposal_id = 302
    state.current_player_name = "Grace"
    (game_dir / "game_state.json").write_text(
        state.model_dump_json(indent=2), encoding="utf-8"
    )
    (game_dir / "game_transcript.md").write_text(
        "\n\n".join(
            (
                "## MOVE #1",
                "**Proposal ID:** 301",
                "**Proposer:** Ada",
                "**Type:** Add",
                f"**New Text:** {text}",
                "**Vote Result:** PASSED",
                "**Judge Approval:** YES",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = verify_archive(
        export_game(game_dir, tmp_path / "multiline-rule.lnomic.zip")
    )
    assert manifest.checkpoint.kind == "resumable"
    assert manifest.checkpoint.verified is True
    assert manifest.checkpoint.completed_turn == 1
    assert manifest.checkpoint.reasons == []


def test_ambiguous_transcript_does_not_claim_a_torn_save(
    tmp_path: Path,
) -> None:
    game_dir = tmp_path / "ambiguous-turn"
    _make_game(game_dir)
    (game_dir / "game_transcript.md").write_text(
        "\n\n".join(
            (
                "## MOVE #1",
                "**Proposal ID:** 301",
                "**Type:** Add",
                "**Type:** Repeal",
                "**Target Rule ID:** 201",
                "**Vote Result:** PASSED",
                "**Judge Approval:** YES",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = verify_archive(
        export_game(game_dir, tmp_path / "ambiguous-turn.lnomic.zip")
    )
    assert manifest.checkpoint.kind == "diagnostic_only"
    assert any(
        "could not be replayed" in reason
        for reason in manifest.checkpoint.reasons
    )
    assert not any(
        "rule ids do not match" in reason
        for reason in manifest.checkpoint.reasons
    )


def test_missing_initial_ruleset_is_not_resumable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    game_dir = tmp_path / "no-ruleset"
    _make_game(game_dir)
    monkeypatch.setattr(
        "src.nomic_engine.archive.INITIAL_RULES_FILE",
        "docs/rulesets/does-not-exist.md",
    )
    archive = export_game(game_dir, tmp_path / "no-ruleset.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "diagnostic_only"
    assert any(
        "initial ruleset is unavailable" in reason
        for reason in manifest.checkpoint.reasons
    )


def test_export_applies_entry_limit_before_writing(tmp_path: Path) -> None:
    game_dir = tmp_path / "wide"
    _make_game(game_dir)
    destination = tmp_path / "wide.lnomic.zip"
    partial = destination.with_name(destination.name + ".partial")
    with (
        patch("src.nomic_engine.archive.MAX_ENTRIES", 2),
        pytest.raises(ArchiveError, match="too many entries"),
    ):
        export_game(game_dir, destination)
    assert not destination.exists()
    assert not partial.exists()


def test_unicode_participant_memories_round_trip(tmp_path: Path) -> None:
    """Names the game creator accepts must not be dropped from the archive."""
    game_dir = tmp_path / "unicode-names"
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(
                name="José",
                model_id=SCRIPTED_MODEL.id,
                personality="none",
            ),
            PlayerConfig(
                name="O'Neil",
                model_id=SCRIPTED_MODEL.id,
                personality="none",
            ),
        ],
        initial_rules=load_initial_rules(),
        judge_type=JudgeType.LLM,
        judge_model=SCRIPTED_MODEL,
        target_score=100,
    )
    memories = {
        "memories/José_MEMORY.md": "José remembers the opening.\n",
        "memories/O'Neil_MEMORY.md": "O'Neil remembers the vote.\n",
        "memories/Ann/Marie_MEMORY.md": "Ann/Marie remembers the rule.\n",
    }
    for relative, text in memories.items():
        path = game_dir.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    archive = export_game(game_dir, tmp_path / "unicode-names.lnomic.zip")
    manifest = verify_archive(archive)
    assert manifest.checkpoint.kind == "resumable"
    names = _names(archive)
    for relative in memories:
        assert f"game/{relative}" in names
    restored_parent = tmp_path / "restored"
    restored_parent.mkdir()
    restored = import_archive(archive, restored_parent)
    for relative, text in memories.items():
        path = restored.joinpath(*relative.split("/"))
        assert path.read_text(encoding="utf-8") == text


def test_unsafe_memory_filename_refuses_export(tmp_path: Path) -> None:
    game_dir = tmp_path / "unsafe-memory"
    _make_game(game_dir)
    (game_dir / "memories" / "bad:name_MEMORY.md").write_text(
        "accumulated notes\n", encoding="utf-8"
    )
    destination = tmp_path / "unsafe.lnomic.zip"
    partial = destination.with_name(destination.name + ".partial")
    with pytest.raises(ArchiveError, match="cannot be archived safely"):
        export_game(game_dir, destination)
    assert not destination.exists()
    assert not partial.exists()


def test_export_applies_size_limit_before_writing(tmp_path: Path) -> None:
    game_dir = tmp_path / "bulky"
    _make_game(game_dir)
    destination = tmp_path / "bulky.lnomic.zip"
    partial = destination.with_name(destination.name + ".partial")
    with (
        patch("src.nomic_engine.archive.MAX_ARCHIVE_BYTES", 64),
        pytest.raises(ArchiveError, match="exceeds size limit"),
    ):
        export_game(game_dir, destination)
    assert not destination.exists()
    assert not partial.exists()
