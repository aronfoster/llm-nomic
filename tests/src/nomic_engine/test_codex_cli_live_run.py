"""Offline live_run coverage for the Codex CLI provider.

The fake executable records every spawn. Dry-run and the manual login
text must not spawn it. A bounded game uses the fake in place of codex.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
from pathlib import Path

import pytest

from src.nomic_engine import game_creator, live_run
from src.nomic_engine.data_models import GameState, ModelDefinition
from src.nomic_engine.llm import api_clients
from src.nomic_engine.llm.codex_cli_adapter import ISOLATION_OVERRIDES
from src.nomic_engine.utils.loaders import load_model_library

FAKE = Path(__file__).resolve().parents[2] / "fixtures" / "fake_codex.py"


@pytest.fixture(autouse=True)
def _clear_factory() -> None:
    api_clients.clear_codex_cli_client_factory()
    FAKE.chmod(0o755)
    yield
    api_clients.clear_codex_cli_client_factory()


def _args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "openai-codex-cli",
        "--codex-home",
        str(tmp_path / "codex-home"),
        "--codex-executable",
        str(FAKE),
        "--games-dir",
        str(tmp_path / "games"),
        *extra,
    ]


def _arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> Path:
    home = tmp_path / "codex-home"
    home.mkdir()
    records = tmp_path / "records"
    records.mkdir()
    monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_RECORD", str(records))
    monkeypatch.setenv("LLM_NOMIC_FAKE_CODEX_MODE", mode)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-run-must-not-leak")
    return records


def _saved(records: Path) -> list[dict[str, object]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(records.glob("*.json"))
    ]


def test_dry_run_does_not_spawn_or_create_a_game(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    records = _arm(tmp_path, monkeypatch, "game")
    assert live_run.main(_args(tmp_path, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "Codex CLI was not started" in out
    assert "--ephemeral" in out
    assert "features.shell_tool=false" in out
    assert "contents not read" in out or "present" in out
    assert not (tmp_path / "games").exists()
    assert _saved(records) == []


def test_dry_run_refuses_a_pinning_policy_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    records = _arm(tmp_path, monkeypatch, "game")
    home = tmp_path / "codex-home"
    (home / "cloud-requirements-cache.json").write_text(
        '{"canary-cloud-policy": true}\n', encoding="utf-8"
    )
    assert live_run.main(_args(tmp_path, "--dry-run")) == live_run.EXIT_REFUSED
    captured = capsys.readouterr()
    assert "cloud-requirements-cache.json" in captured.err
    assert "canary-cloud-policy" not in captured.err
    assert "canary-cloud-policy" not in captured.out
    assert not (tmp_path / "games").exists()
    assert _saved(records) == []


def test_game_refuses_a_pinning_policy_before_spawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    records = _arm(tmp_path, monkeypatch, "game")
    (tmp_path / "codex-home" / "managed_config.toml").write_text(
        "features.shell_tool = true\n", encoding="utf-8"
    )
    assert live_run.main(_args(tmp_path)) == live_run.EXIT_REFUSED
    assert "managed_config.toml" in capsys.readouterr().err
    assert not (tmp_path / "games").exists()
    assert _saved(records) == []


def test_dry_run_allows_a_missing_home(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert live_run.main(_args(tmp_path, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "MISSING" in out
    assert "not started" in out


def test_login_prints_the_manual_command_and_does_not_spawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    records = _arm(tmp_path, monkeypatch, "game")
    home = tmp_path / "codex-home"
    assert live_run.main(_args(tmp_path, "login")) == live_run.EXIT_REFUSED
    out = capsys.readouterr().out
    assert f"CODEX_HOME={home} codex login" in out
    assert "not a desktop" in out or "not on a desktop" in out
    assert "--dry-run" in out
    assert _saved(records) == []


def test_login_commands_quote_a_path_with_space_and_semicolon(
    tmp_path: Path,
) -> None:
    home = tmp_path / "codex home;touch pwned"
    text = live_run.codex_login_commands(home)
    quoted = shlex.quote(str(home))
    assert quoted.startswith("'")
    assert ";" in str(home)
    assert f"mkdir -p {quoted}" in text
    assert f"CODEX_HOME={quoted} codex login" in text
    assert f"--codex-home {quoted} --dry-run" in text
    assert text.rstrip().endswith(f"--codex-home {quoted}")
    assert f"CODEX_HOME={home}" not in text


def test_home_inside_the_repo_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = Path(__file__).resolve().parents[3]
    code = live_run.main(
        [
            "openai-codex-cli",
            "--codex-home",
            str(repo),
            "--dry-run",
        ]
    )
    assert code == live_run.EXIT_REFUSED
    assert "refused" in capsys.readouterr().err


def test_default_codex_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    default = home / ".codex"
    default.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    assert (
        live_run.main(
            ["openai-codex-cli", "--codex-home", str(default), "--dry-run"]
        )
        == live_run.EXIT_REFUSED
    )


def test_chatgpt_plan_rejects_codex_flags(tmp_path: Path) -> None:
    assert (
        live_run.main(
            [
                "openai-chatgpt-plan",
                "--codex-home",
                str(tmp_path),
                "--dry-run",
            ]
        )
        == live_run.EXIT_REFUSED
    )


def test_bounded_game_uses_the_fake_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = _arm(tmp_path, monkeypatch, "game")
    code = live_run.main(_args(tmp_path, "--turns", "2", "--max-calls", "200"))
    assert code == 0
    saved = _saved(records)
    assert saved
    for record in saved:
        argv = record["argv"]
        assert isinstance(argv, list)
        assert "--ephemeral" in argv
        assert "--ignore-user-config" in argv
        assert "--resume" not in argv
        assert "resume" not in argv
        for override in ISOLATION_OVERRIDES:
            assert override in argv
        assert record["cwd_entries"] == []
        assert record["user_config_loaded"] is False
        env = record["env"]
        assert isinstance(env, dict)
        assert "OPENAI_API_KEY" not in env
        assert isinstance(record["stdin"], str)
        assert record["stdin"]
    games = list((tmp_path / "games").iterdir())
    assert len(games) == 1
    state = GameState.model_validate_json(
        (games[0] / "game_state.json").read_text(encoding="utf-8")
    )
    assert sum(state.scores.values()) > 0
    usage = (games[0] / "token_usage.jsonl").read_text(encoding="utf-8")
    first = json.loads(usage.splitlines()[0])
    assert first["provider"] == "openai_codex_cli"
    assert first["input_tokens"] == 100
    assert first["usage_available"] is True
    model = ModelDefinition(
        id="codex-cli",
        provider="openai_codex_cli",
        api_model_id="gpt-5.2",
        env_key_name=None,
    )
    with pytest.raises(ValueError, match="disabled"):
        api_clients.create_api_client(model)


def test_call_cap_counts_every_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = _arm(tmp_path, monkeypatch, "game")
    assert live_run.main(_args(tmp_path, "--max-calls", "3")) != 0
    assert len(_saved(records)) == 3


def test_missing_usage_stops_a_token_capped_game(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = _arm(tmp_path, monkeypatch, "missing_usage")
    assert live_run.main(_args(tmp_path, "--max-calls", "200")) != 0
    assert len(_saved(records)) == 1


def test_auth_failure_is_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = _arm(tmp_path, monkeypatch, "auth")
    assert live_run.main(_args(tmp_path, "--max-calls", "20")) != 0
    assert len(_saved(records)) == 1
    game = next((tmp_path / "games").iterdir())
    row = json.loads(
        (game / "token_usage.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert row["error_kind"] == "terminal"
    assert row["provider"] == "openai_codex_cli"


def test_relative_codex_executable_is_absolute_before_the_game(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    records = _arm(tmp_path, monkeypatch, "game")
    repo = Path.cwd()
    bindir = tmp_path / "node_modules" / ".bin"
    bindir.mkdir(parents=True)
    wrapper = bindir / "codex"
    wrapper.symlink_to(FAKE)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "node_modules/.bin:/usr/bin:/bin")
    raw_flag = shutil.which("./node_modules/.bin/codex")
    raw_name = shutil.which("codex")
    assert raw_flag is not None and not Path(raw_flag).is_absolute()
    assert raw_name is not None and not Path(raw_name).is_absolute()
    via_flag = live_run.resolve_codex_executable("./node_modules/.bin/codex")
    via_path = live_run.resolve_codex_executable("codex")
    assert via_flag == str(wrapper)
    assert via_path == str(wrapper)
    assert wrapper.is_absolute() and wrapper.is_symlink()
    monkeypatch.chdir(repo)
    relative = os.path.relpath(wrapper, repo)
    assert not Path(relative).is_absolute()
    raw_from_repo = shutil.which(relative)
    assert raw_from_repo is not None
    assert not Path(raw_from_repo).is_absolute()
    resolved = live_run.resolve_codex_executable(relative)
    assert resolved is not None
    assert Path(resolved).is_absolute()
    assert Path(resolved).is_symlink()
    assert Path(resolved).samefile(FAKE)
    refused = live_run.CodexLivePlan(
        codex_home=tmp_path / "codex-home",
        executable="./node_modules/.bin/codex",
        games_dir=tmp_path / "no-game",
        model=ModelDefinition(
            id="codex-cli",
            provider="openai_codex_cli",
            api_model_id="gpt-5.2",
            env_key_name=None,
        ),
        turns=1,
        max_calls=1,
        max_tokens=1,
        max_wall_seconds=5.0,
        call_timeout_seconds=5.0,
        target_score=100,
    )
    assert (
        live_run._codex_game(refused, "./node_modules/.bin/codex")
        == live_run.EXIT_REFUSED
    )
    assert not (tmp_path / "no-game").exists()
    assert "absolute" in capsys.readouterr().err
    code = live_run.main(
        [
            "openai-codex-cli",
            "--codex-home",
            str(tmp_path / "codex-home"),
            "--codex-executable",
            relative,
            "--games-dir",
            str(tmp_path / "games"),
            "--max-calls",
            "1",
        ]
    )
    assert code != 0
    saved = _saved(records)
    assert len(saved) == 1
    argv = saved[0]["argv"]
    assert isinstance(argv, list)
    assert argv[0] == resolved
    assert Path(str(argv[0])).is_absolute()
    assert Path(str(argv[0])).is_symlink()


def test_codex_cli_is_hidden_from_the_picker() -> None:
    library = load_model_library()
    shown = game_creator.pickable_models(library)
    assert "codex-cli" not in {model.id for model in shown}
    assert any(model.id == "codex-cli" for model in library.models)
