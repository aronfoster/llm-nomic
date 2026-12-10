"""The P3b sample review cites a verified archive and its inventory."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from src.nomic_engine.archive import main, verify_archive

ARCHIVE = Path("tests/fixtures/game_review/p3b-sample.lnomic.zip")
REVIEW = Path("docs/examples/game_review/p3b-sample-review.md")
TEMPLATE = Path("docs/templates/game_review_template.md")
GUIDE = Path("docs/GAME_REVIEW.md")

CATEGORIES = (
    "judge_correctness",
    "missing_engine_automation",
    "scoring_correctness",
    "participant_information",
)
FIELDS = (
    "category",
    "game_id",
    "archive_revision",
    "engine_commit",
    "turn",
    "phase",
    "rule_ids",
    "applicable_text",
    "evidence",
    "expected",
    "actual",
    "impact",
    "suspected_component",
    "proposed_next_action",
    "uncertainty",
)
_FIELD = re.compile(r"^- ([a-z_]+): (.*)$")
_PATH = re.compile(r"`([^`]+)`")
_RULE_302 = (
    "In addition to any points awarded by other rules, at the start "
    "of each turn after this rule has taken effect, and before a "
    "proposal is made, add points equal to the move number of that "
    "turn to every player's score, once per turn."
)


def _findings(text: str) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    for part in text.split("### Finding")[1:]:
        fields: dict[str, str] = {}
        for line in part.splitlines():
            if line.startswith("#"):
                break
            match = _FIELD.match(line)
            if match is not None:
                fields[match.group(1)] = match.group(2).strip()
        findings.append(fields)
    return findings


def test_template_and_guide_cover_the_review_contract() -> None:
    template = TEMPLATE.read_text(encoding="utf-8")
    guide = re.sub(r"\s+", " ", GUIDE.read_text(encoding="utf-8"))
    for category in CATEGORIES:
        assert category in template
        phrase = category.replace("_", " ")
        assert phrase in guide or category in guide
    for field in FIELDS:
        assert f"- {field}:" in template
    assert "python -m src.nomic_engine.archive verify" in guide
    assert "does not call a model" in guide
    assert "rules in force at that turn" in guide
    assert "Effective prompt text is not in this archive" in guide
    assert str(REVIEW) in guide
    assert str(ARCHIVE) in guide


def test_sample_archive_verifies_and_review_cites_inventory() -> None:
    assert main(["verify", str(ARCHIVE)]) == 0
    manifest = verify_archive(ARCHIVE)
    review = REVIEW.read_text(encoding="utf-8")
    present = {
        record.path for record in manifest.files if record.status == "present"
    }
    assert manifest.game_id == "p3b-sample"
    assert manifest.revision == "44b06ad1cd720030"
    assert manifest.engine.commit == (
        "a99dfe39cdb7de58a3e19b143080be01ce05476d"
    )
    assert manifest.checkpoint.verified is True
    assert manifest.checkpoint.completed_turn == 3
    assert manifest.status.status == "in_progress"

    with zipfile.ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())
        state = json.loads(archive.read("game/game_state.json"))
        rules = archive.read("game/rules.jsonl").decode("utf-8")
        log = archive.read("game/game_log.jsonl").decode("utf-8")
        usage_line = json.loads(
            archive.read("game/token_usage.jsonl")
            .decode("utf-8")
            .splitlines()[0]
        )
    assert "p3b-sample-review.md" not in names
    assert all(not name.endswith("GAME_REVIEW.md") for name in names)
    assert state["scores"] == {"Ada": 6, "Grace": 3}
    assert _RULE_302 in rules
    assert _RULE_302 in review
    assert "Ada 6 and Grace 6" in review
    assert "Ada 6 and Grace 3" in review
    assert "Step 1: Ada proposing" in log
    assert "Applied score adjustment: Ada +3 points (Passed proposal)" in log
    assert usage_line["player_name"] == "Ada"
    assert usage_line["move_number"] == 1
    assert usage_line["call_type"] == "propose"
    assert usage_line["usage_available"] is False

    findings = _findings(review)
    assert len(findings) >= 4
    seen = set()
    for finding in findings:
        missing = [field for field in FIELDS if not finding.get(field)]
        assert missing == []
        assert finding["category"] in CATEGORIES
        seen.add(finding["category"])
        assert finding["game_id"] == manifest.game_id
        assert finding["archive_revision"] == manifest.revision
        commit = manifest.engine.commit
        assert commit is not None
        assert finding["engine_commit"] == commit
        paths = _PATH.findall(finding["evidence"])
        assert paths
        for path in paths:
            assert path == "manifest.json" or path in present
        assert any(path in present for path in paths)
    assert seen == set(CATEGORIES)


def test_builder_imports_when_run_as_a_file() -> None:
    """A direct run must resolve `src` without PYTHONPATH."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["P3B_SAMPLE_IMPORT_CHECK"] = "1"
    completed = subprocess.run(
        [sys.executable, "tests/fixtures/game_review/build_sample.py"],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert ARCHIVE.is_file()


def _load_builder() -> object:
    path = Path("tests/fixtures/game_review/build_sample.py")
    spec = importlib.util.spec_from_file_location("p3b_build_sample", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failed_export_keeps_the_existing_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_builder()
    destination = tmp_path / "p3b-sample.lnomic.zip"
    destination.write_bytes(b"keep")
    monkeypatch.setattr(module, "OUTPUT", destination)
    monkeypatch.setattr(module, "_build", lambda game_dir: None)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(1, "export")

    monkeypatch.setattr(module.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        module.main()
    assert destination.read_bytes() == b"keep"
    partial = destination.with_name(f".{destination.name}.partial")
    assert not partial.exists()
