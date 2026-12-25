"""Offline proof of the bounded ChatGPT-plan live run.

Sign-in runs against ``tests/fake_chatgpt_auth.py``. Responses calls go
to an ``httpx.MockTransport`` that answers like the Responses SSE stream
using the scripted game replies. The real ``live_run`` entry, token
provider, ``OpenAIChatGptPlanApiClient`` and usage guard all run. No
socket, sign-in or paid call is involved.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from src.nomic_engine import live_run
from src.nomic_engine.data_models import ChatMessage, GameState
from src.nomic_engine.llm import api_clients
from src.nomic_engine.llm import chatgpt_oauth as oauth
from tests.fake_chatgpt_auth import FakeAuthServer
from tests.scripted_client import ScriptedApiClient

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_REAL_CLIENT = httpx.Client


def _signed_in(
    config_dir: Path, fake: FakeAuthServer | None = None
) -> oauth.ChatGptCredential:
    fake = fake or FakeAuthServer()
    return oauth.sign_in(
        oauth.CredentialStore(config_dir),
        endpoints=fake.endpoints,
        http=_REAL_CLIENT(transport=fake.transport),
        open_browser=fake.authorize,
        port=0,
        timeout_seconds=5,
        notify=lambda _m: None,
        listener_factory=fake.listener_factory,
    )


class FakeResponses:
    """Responses API stand-in that plays the scripted game."""

    def __init__(self, *, usage: bool = True) -> None:
        self.usage = usage
        self.bodies: list[dict[str, Any]] = []
        self.auth: list[str] = []
        self.phases: Counter[str] = Counter()
        self._player = ScriptedApiClient("player", score_delta=3)
        self._judge = ScriptedApiClient("judge", score_delta=3)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.openai.com/v1/responses"
        body = json.loads(request.content)
        self.bodies.append(body)
        self.auth.append(request.headers["authorization"])
        messages = [ChatMessage(role="system", content=body["instructions"])]
        messages += [ChatMessage(**m) for m in body["input"]]
        phase = ScriptedApiClient.phase_of(messages[-1].content)
        self.phases[phase] += 1
        scripted = self._judge if phase.startswith("judge") else self._player
        text = scripted.get_completion(messages).text or ""
        done: dict[str, Any] = {"id": "resp_x", "status": "completed"}
        if self.usage:
            done["usage"] = {"input_tokens": 100, "output_tokens": 20}
        events = [
            {"type": "response.output_text.delta", "delta": text},
            {"type": "response.completed", "response": done},
        ]
        sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
        return httpx.Response(200, content=sse.encode())


@pytest.fixture
def responses(monkeypatch: pytest.MonkeyPatch) -> FakeResponses:
    fake = FakeResponses()
    transport = httpx.MockTransport(fake)

    def client(*_a: Any, **_k: Any) -> httpx.Client:
        return _REAL_CLIENT(transport=transport)

    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **_kw: _REAL_ASYNC_CLIENT(transport=transport),
    )
    # The plan client caches one process-wide httpx.Client. Drop it so
    # this test's fake transport is used, not a previous test's.
    from src.nomic_engine.llm import chatgpt_plan_client

    monkeypatch.setattr(chatgpt_plan_client, "_SHARED_HTTP", None)
    return fake


def _args(tmp_path: Path, *extra: str) -> list[str]:
    # argparse on some 3.12 builds rejects an optional positional after
    # flags, so keep the action immediately after the provider name.
    actions = [item for item in extra if item in live_run.ACTIONS]
    flags = [item for item in extra if item not in live_run.ACTIONS]
    return [
        "openai-chatgpt-plan",
        *actions,
        "--config-dir",
        str(tmp_path / "cfg"),
        "--games-dir",
        str(tmp_path / "games"),
        *flags,
    ]


def test_dry_run_creates_nothing(
    tmp_path: Path, responses: FakeResponses, capsys: Any
) -> None:
    assert live_run.main(_args(tmp_path, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "Dry run: nothing was created" in out
    assert "signed in      : NO" in out
    assert "store=false, stream=true" in out
    assert "players        : Ada, Grace + LLM judge" in out
    assert "personalities  : Ada=none, Grace=none" in out
    assert not (tmp_path / "games").exists()
    assert not responses.bodies


def test_run_refused_when_not_signed_in(
    tmp_path: Path, responses: FakeResponses
) -> None:
    assert live_run.main(_args(tmp_path)) == live_run.EXIT_REFUSED
    assert not (tmp_path / "games").exists() and not responses.bodies


def test_config_dir_inside_repo_is_refused(
    tmp_path: Path, responses: FakeResponses
) -> None:
    inside = Path(oauth.__file__).resolve().parents[3] / "cfg"
    args = ["openai-chatgpt-plan", "--config-dir", str(inside), "--dry-run"]
    if not (inside.parent / ".git").exists():
        pytest.skip("not a git checkout")
    assert live_run.main(args) == live_run.EXIT_REFUSED


def test_status_reports_sign_in(tmp_path: Path, capsys: Any) -> None:
    assert live_run.main(_args(tmp_path, "status")) == live_run.EXIT_REFUSED
    _signed_in(tmp_path / "cfg")
    assert live_run.main(_args(tmp_path, "status")) == 0
    assert "chatgpt.tokens.use.direct" in capsys.readouterr().out


def test_bounded_game_runs_on_the_plan_client(
    tmp_path: Path,
    responses: FakeResponses,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cred = _signed_in(tmp_path / "cfg")
    code = live_run.main(_args(tmp_path, "--turns", "2", "--max-calls", "200"))
    assert code == 0
    games = list((tmp_path / "games").iterdir())
    assert len(games) == 1
    state = GameState.model_validate_json(
        (games[0] / "game_state.json").read_text(encoding="utf-8")
    )
    assert sum(state.scores.values()) > 0
    assert {"propose", "vote"} <= set(responses.phases)
    assert any(p.startswith("judge") for p in responses.phases)
    assert set(responses.auth) == {f"Bearer {cred.access_token}"}
    for body in responses.bodies:
        assert body["store"] is False and body["stream"] is True
        assert body["model"] == "gpt-5.2"
        assert "max_output_tokens" not in body
    config = (games[0] / "config.yml").read_text(encoding="utf-8")
    assert "max_calls_per_game: 200" in config
    assert "max_total_tokens_per_game: 200000" in config
    assert state.turn_order == ["Ada", "Grace"]
    assert "Ada, Grace + LLM judge" in capsys.readouterr().out
    usage = (games[0] / "token_usage.jsonl").read_text(encoding="utf-8")
    first = json.loads(usage.splitlines()[0])
    assert first["provider"] == "openai_chatgpt_plan"
    assert first["input_tokens"] == 100 and first["usage_available"]
    # The registration is removed after the run.
    assert api_clients._CHATGPT_PLAN_TOKENS is None
    # Logging is set up like the normal entry point.
    game_log = (games[0] / "game_log.jsonl").read_text(encoding="utf-8")
    assert game_log.strip()


def test_call_cap_stops_the_game(
    tmp_path: Path, responses: FakeResponses
) -> None:
    _signed_in(tmp_path / "cfg")
    assert live_run.main(_args(tmp_path, "--max-calls", "3")) != 0
    assert len(responses.bodies) == 3
    assert api_clients._CHATGPT_PLAN_TOKENS is None


def test_missing_usage_stops_a_token_capped_run(
    tmp_path: Path, responses: FakeResponses
) -> None:
    responses.usage = False
    _signed_in(tmp_path / "cfg")
    assert live_run.main(_args(tmp_path, "--max-calls", "200")) != 0
    assert len(responses.bodies) == 1


def test_same_second_runs_get_separate_directories(tmp_path: Path) -> None:
    games = tmp_path / "games"
    first = live_run.reserve_game_dir(games, "20261130-140000")
    second = live_run.reserve_game_dir(games, "20261130-140000")
    assert first.name == "live-20261130-140000"
    assert second.name == "live-20261130-140000-2"
    assert first != second and first.is_dir() and second.is_dir()


def test_live_run_only_models_are_hidden_from_the_picker(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from src.nomic_engine import game_creator
    from src.nomic_engine.utils.loaders import load_model_library

    library = load_model_library()
    assert any(m.id == live_run.MODEL_ID for m in library.models)
    shown = game_creator.pickable_models(library)
    assert live_run.MODEL_ID not in {m.id for m in shown}
    answers = iter([live_run.MODEL_ID, "1"])
    monkeypatch.setattr("builtins.input", lambda _p: next(answers))
    chosen = game_creator.choose_llm_model(library)
    assert chosen == shown[0].id
    assert f"{live_run.MODEL_ID} (" not in capsys.readouterr().out


def test_explicit_busy_port_refuses_login(tmp_path: Path, capsys: Any) -> None:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        port = held.getsockname()[1]
        code = live_run.main(_args(tmp_path, "login", "--port", str(port)))
    assert code == live_run.EXIT_REFUSED
    err = capsys.readouterr().err
    assert f"port {port}" in err and "ssh -L" in err
    assert not (tmp_path / "cfg").exists()


def test_models_non_json_reply_is_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    _signed_in(tmp_path / "cfg")

    def reply(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>oops</html>")

    def client(*_a: Any, **_k: Any) -> httpx.Client:
        return _REAL_CLIENT(transport=httpx.MockTransport(reply))

    monkeypatch.setattr(httpx, "Client", client)
    assert live_run.main(_args(tmp_path, "models")) == 1
    assert "not JSON" in capsys.readouterr().err


def test_network_error_is_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    _signed_in(tmp_path / "cfg")

    def reply(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable", request=request)

    def client(*_a: Any, **_k: Any) -> httpx.Client:
        return _REAL_CLIENT(transport=httpx.MockTransport(reply))

    monkeypatch.setattr(httpx, "Client", client)
    assert live_run.main(_args(tmp_path, "models")) == 1
    assert "network error (ConnectError)" in capsys.readouterr().err


def test_dry_run_logout_preserves_credentials(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    signed_in = _signed_in(cfg)
    assert (
        live_run.main(_args(tmp_path, "logout", "--dry-run"))
        == live_run.EXIT_REFUSED
    )
    assert oauth.CredentialStore(cfg).load() == signed_in


def test_pending_logout_refuses_status_and_game(
    tmp_path: Path, responses: FakeResponses, capsys: Any
) -> None:
    cfg = tmp_path / "cfg"
    cred = _signed_in(cfg)
    cred.revocation_pending = True
    cred.access_token = cred.id_token = None
    oauth.CredentialStore(cfg).save(cred)
    assert live_run.main(_args(tmp_path, "status")) == live_run.EXIT_REFUSED
    assert live_run.main(_args(tmp_path)) == live_run.EXIT_REFUSED
    assert "Run logout again" in capsys.readouterr().err
    assert not (tmp_path / "games").exists() and not responses.bodies


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_nonfinite_or_negative_timeout_refused(
    tmp_path: Path, value: str
) -> None:
    assert (
        live_run.main(_args(tmp_path, "--call-timeout-seconds", value))
        == live_run.EXIT_REFUSED
    )
    assert not (tmp_path / "games").exists()


def test_plan_limit_stops_uncapped_tokens_game_and_logs_one_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    responses: FakeResponses,
) -> None:
    from src.nomic_engine.llm import chatgpt_plan_client

    _signed_in(tmp_path / "cfg")
    seen: list[httpx.Request] = []

    def limited(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            429,
            json={
                "error": {"code": "subscription_sharing_usage_limit_exceeded"}
            },
        )

    http = _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(limited))
    monkeypatch.setattr(chatgpt_plan_client, "_SHARED_HTTP", http)
    assert live_run.main(_args(tmp_path, "--allow-missing-usage")) != 0
    assert len(seen) == 1
    game = next((tmp_path / "games").iterdir())
    rows = (game / "token_usage.jsonl").read_text().splitlines()
    assert len(rows) == 1 and json.loads(rows[0])["error_kind"] == "quota"
    assert api_clients._CHATGPT_PLAN_TOKENS is None


def test_cli_requests_consent_only_on_explicit_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from functools import partial

    fake = FakeAuthServer()
    real_sign_in = oauth.sign_in
    with fake.client() as http:
        monkeypatch.setattr(
            oauth,
            "sign_in",
            partial(
                real_sign_in,
                endpoints=fake.endpoints,
                http=http,
                open_browser=fake.authorize,
                listener_factory=fake.listener_factory,
            ),
        )
        assert (
            live_run.main(_args(tmp_path, "status", "--enable-plan"))
            == live_run.EXIT_REFUSED
        )
        assert not (tmp_path / "cfg").exists()
        assert live_run.main(_args(tmp_path, "login")) == 0
        assert "prompt" not in fake.authorize_params[-1]
        assert live_run.main(_args(tmp_path, "login", "--enable-plan")) == 0
        assert fake.authorize_params[-1]["prompt"] == "consent"


def test_cli_logout_clears_tokens_when_revocation_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from functools import partial

    cfg = tmp_path / "cfg"
    original = _signed_in(cfg)
    fake = FakeAuthServer()
    fake.revoke_status = 503
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: _REAL_CLIENT(transport=fake.transport)
    )
    monkeypatch.setattr(
        oauth,
        "sign_out",
        partial(
            oauth.sign_out, endpoints=fake.endpoints, sleep=lambda _delay: None
        ),
    )
    assert live_run.main(_args(tmp_path, "logout")) == 0
    output = capsys.readouterr().out
    assert "NOT confirmed" in output and "ChatGPT Settings" in output
    assert len(fake.revocations) == oauth.REVOKE_MAX_ATTEMPTS
    saved = oauth.CredentialStore(cfg).load()
    assert saved and saved.client_id == original.client_id
    assert saved.access_token is saved.refresh_token is saved.id_token is None
    assert not saved.revocation_pending


@pytest.mark.parametrize(
    "payload, code, expected",
    [
        (["model"], 1, "unexpected reply shape"),
        ({"models": {"slug": "wrong"}}, 1, "missing model array"),
        ({"data": "wrong"}, 1, "missing model array"),
        ({"models": []}, 0, ""),
        (
            {
                "models": [
                    {"slug": "hidden", "visibility": "hide"},
                    {"slug": "unspecified"},
                    {
                        "slug": "shown",
                        "visibility": "list",
                        "display_name": "Visible",
                    },
                ]
            },
            0,
            "shown\tVisible",
        ),
        ({"data": [{"id": "other"}]}, 0, "other"),
    ],
)
def test_models_validates_catalog_at_the_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    payload: object,
    code: int,
    expected: str,
) -> None:
    _signed_in(tmp_path / "cfg")
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json=payload)
    )
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: _REAL_CLIENT(transport=transport)
    )
    assert live_run.main(_args(tmp_path, "models")) == code
    output = capsys.readouterr()
    if code:
        assert expected in output.err and len(output.err.splitlines()) == 1
    else:
        assert output.out.strip() == expected


@pytest.mark.parametrize(
    "block", ["lock", "token_endpoint", "lost_rotated_reply"]
)
@pytest.mark.parametrize("after_401", [False, True])
def test_auth_wait_respects_call_deadline_and_journal(
    tmp_path: Path,
    block: str,
    after_401: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import time

    import anyio

    from src.nomic_engine.llm.chatgpt_plan_client import (
        OpenAIChatGptPlanApiClient,
    )
    from src.nomic_engine.usage_budget import LlmCallOptions, UsageBudgetGuard
    from src.nomic_engine.utils.token_usage_logger import TokenUsageLogger

    store = oauth.CredentialStore(tmp_path / "cfg")
    auth = FakeAuthServer()
    cred = _signed_in(store.directory, auth)
    if not after_401:
        cred.expires_at = 0
        store.save(cred)
    auth_requests: list[httpx.Request] = []
    inference_requests: list[httpx.Request] = []
    cancelled = threading.Event()
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with store.refresh_lock():
            held.set()
            release.wait(3)

    async def stalled(request: httpx.Request) -> httpx.Response:
        auth_requests.append(request)
        if block == "lost_rotated_reply":
            reply = auth.transport.handle_request(request)
            if len(auth_requests) > 1:
                assert reply.json()["error"] == "refresh_token_reused"
                return reply
            assert reply.status_code == 200
            assert cred.refresh_token not in auth.refresh_tokens
        try:
            await anyio.sleep(3)
            return httpx.Response(503)
        finally:
            cancelled.set()

    def reject(request: httpx.Request) -> httpx.Response:
        inference_requests.append(request)
        return httpx.Response(401)

    model = live_run._library_model()
    assert not isinstance(model, str)
    budget = live_run.UsageBudget(max_calls_per_game=2)
    guard = UsageBudgetGuard(budget)
    with auth.client() as http:
        provider = oauth.ChatGptTokenProvider(
            store,
            endpoints=auth.endpoints,
            http=http,
            refresh_client_factory=lambda: _REAL_ASYNC_CLIENT(
                transport=httpx.MockTransport(stalled)
            ),
        )
        client = OpenAIChatGptPlanApiClient(
            model,
            provider,
            call_options=LlmCallOptions(per_call_timeout_seconds=0.15),
            http_client=_REAL_ASYNC_CLIENT(
                transport=httpx.MockTransport(reject)
            ),
            usage_guard=guard,
        )
        holder = threading.Thread(target=hold)
        if block == "lock":
            holder.start()
            assert held.wait(2)
        try:
            start = time.monotonic()
            result = client.get_completion(
                [ChatMessage(role="user", content="Vote")]
            )
            assert time.monotonic() - start < 1.5
        finally:
            release.set()
            if holder.is_alive():
                holder.join(3)
        assert result.error_kind == "timeout" and not result.provider_call_sent
        assert len(auth_requests) == (block != "lock")
        assert cancelled.is_set() == (block != "lock")
        assert len(inference_requests) == int(after_401)
        journal = tmp_path / "usage.jsonl"
        api_clients.log_token_usage(
            TokenUsageLogger(journal), result, model, "vote", 1, "Ada"
        )
        restored = UsageBudgetGuard(budget, log_path=journal)
        assert guard.calls == restored.calls == int(after_401)
        assert guard.known_total_tokens == restored.known_total_tokens == 0
        assert store.load() == cred
        with store.refresh_lock():
            assert not holder.is_alive()
        if block == "lost_rotated_reply":
            # At the next renewal, the issuer can now definitively reject
            # the spent token. The timed-out call never schedules a resend.
            monkeypatch.setattr(oauth, "_utc_now", lambda: cred.expires_at + 1)
            recovery = client.get_completion(
                [ChatMessage(role="user", content="Vote")]
            )
            assert recovery.error_kind == "terminal" and recovery.stop_reason
            assert "login" in recovery.stop_reason
            api_clients.log_token_usage(
                TokenUsageLogger(journal), recovery, model, "vote", 1, "Ada"
            )
            assert len(inference_requests) == int(after_401)
            assert UsageBudgetGuard(budget, log_path=journal).calls == int(
                after_401
            )
            saved = store.load()
            assert saved and saved.client_id == cred.client_id
            assert saved.access_token is saved.refresh_token is None


def test_concurrent_bounded_calls_share_one_rotation(tmp_path: Path) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from src.nomic_engine.llm.chatgpt_plan_client import (
        OpenAIChatGptPlanApiClient,
    )
    from src.nomic_engine.usage_budget import LlmCallOptions

    fake = FakeAuthServer()
    store = oauth.CredentialStore(tmp_path / "cfg")
    original = _signed_in(store.directory, fake)
    original.expires_at = 0
    store.save(original)
    bearers: list[str] = []

    def completed(request: httpx.Request) -> httpx.Response:
        bearers.append(request.headers["authorization"])
        return httpx.Response(
            200,
            content=(
                b'data: {"type":"response.completed",'
                b'"response":{"status":"completed"}}\n\n'
            ),
        )

    model = live_run._library_model()
    assert not isinstance(model, str)
    barrier = threading.Barrier(2)
    with fake.client() as http:
        provider = oauth.ChatGptTokenProvider(
            store,
            endpoints=fake.endpoints,
            http=http,
            refresh_client_factory=lambda: _REAL_ASYNC_CLIENT(
                transport=fake.transport
            ),
        )
        client = OpenAIChatGptPlanApiClient(
            model,
            provider,
            call_options=LlmCallOptions(per_call_timeout_seconds=2),
            http_client=_REAL_ASYNC_CLIENT(
                transport=httpx.MockTransport(completed)
            ),
        )

        def call() -> str | None:
            barrier.wait(3)
            return client.get_completion(
                [ChatMessage(role="user", content="Vote")]
            ).error_kind

        with ThreadPoolExecutor(max_workers=2) as pool:
            attempts = [pool.submit(call) for _ in range(2)]
            assert [a.result(timeout=4) for a in attempts] == [None, None]
    saved = store.load()
    assert saved and saved.refresh_token != original.refresh_token
    assert [f["grant_type"] for f in fake.token_requests].count(
        "refresh_token"
    ) == 1
    assert bearers == [f"Bearer {saved.access_token}"] * 2


def _game_dirs(tmp_path: Path) -> list[Path]:
    games = tmp_path / "games"
    if not games.exists():
        return []
    return sorted(path for path in games.iterdir() if path.is_dir())


def test_default_roster_is_ada_and_grace(tmp_path: Path) -> None:
    args = live_run.build_parser().parse_args(_args(tmp_path, "--dry-run"))
    store = live_run._store(args)
    plan = live_run.resolve_plan(args, store)
    assert not isinstance(plan, str)
    assert plan.players == ("Ada", "Grace")
    assert live_run.PLAYER_NAMES == ("Ada", "Grace")


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["--players", "3"], ("Ada", "Grace", "Alan")),
        (
            ["--players", "4"],
            ("Ada", "Grace", "Alan", "Katherine"),
        ),
        (
            ["--players", "9"],
            (
                "Ada",
                "Grace",
                "Alan",
                "Katherine",
                "Edsger",
                "Barbara",
                "Donald",
                "Margaret",
                "Player 9",
            ),
        ),
        (
            ["--player-names", "Ada,Grace,Alan,Katherine"],
            ("Ada", "Grace", "Alan", "Katherine"),
        ),
        (
            ["--player-names", " Ada, Grace , Alan "],
            ("Ada", "Grace", "Alan"),
        ),
        (
            ["--players", "3", "--player-names", "Tim,Frances,Radia"],
            ("Tim", "Frances", "Radia"),
        ),
    ],
)
def test_player_flags_resolve_roster(
    tmp_path: Path, flags: list[str], expected: tuple[str, ...]
) -> None:
    args = live_run.build_parser().parse_args(_args(tmp_path, *flags))
    assert live_run.resolve_players(args) == expected


def test_accepted_player_names_resolve_inside_memories(tmp_path: Path) -> None:
    from src.nomic_engine.memory.memory_manager import MemoryManager

    args = live_run.build_parser().parse_args(
        _args(tmp_path, "--player-names", "Ada Lovelace,Grace Hopper")
    )
    names = live_run.resolve_players(args)
    assert names == ("Ada Lovelace", "Grace Hopper")
    memories = tmp_path / "memories"
    manager = MemoryManager(tmp_path, 100)
    for name in names:
        path = manager.get_memory_path(name)
        assert path.parent == memories
        assert path.name == f"{name}_MEMORY.md"
        assert path.resolve().is_relative_to(memories.resolve())


@pytest.mark.parametrize(
    ("flags", "snippet"),
    [
        (["--players", "1"], "--players must be at least 2"),
        (["--players", "0"], "--players must be at least 2"),
        (["--player-names", "Ada"], "at least 2 players are required"),
        (["--player-names", "Ada,"], "player names must not be empty"),
        (["--player-names", "Ada,  "], "player names must not be empty"),
        (["--player-names", "   "], "player names must not be empty"),
        (
            ["--player-names", "Ada,ada"],
            "duplicate player name",
        ),
        (
            ["--player-names", "Ada,Judge"],
            "reserved",
        ),
        (
            ["--player-names", "Alice/Bob,Grace"],
            "cannot be used as a memory filename",
        ),
        (
            ["--player-names", "../escape,Grace"],
            "cannot be used as a memory filename",
        ),
        (
            ["--player-names", r"Alice\Bob,Grace"],
            "cannot be used as a memory filename",
        ),
        (
            ["--player-names", ".,Grace"],
            "cannot be used as a memory filename",
        ),
        (
            ["--player-names", "..,Grace"],
            "cannot be used as a memory filename",
        ),
        (
            ["--player-names", ".Ada,Grace"],
            "cannot be used as a memory filename",
        ),
        (
            ["--player-names", "Ada.,Grace"],
            "cannot be used as a memory filename",
        ),
        (
            ["--player-names", "Ada\nBob,Grace"],
            "cannot be used as a memory filename",
        ),
        (
            ["--player-names", "Ada:Grace,Alan"],
            "cannot be used as a memory filename",
        ),
        (
            ["--players", "3", "--player-names", "Ada,Grace"],
            "--players 3 does not match 2 names in --player-names",
        ),
    ],
)
def test_player_flag_validation_errors(
    tmp_path: Path,
    flags: list[str],
    snippet: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert live_run.main(_args(tmp_path, *flags)) == live_run.EXIT_REFUSED
    err = capsys.readouterr().err
    assert snippet in err
    assert err.startswith("refused:")
    assert _game_dirs(tmp_path) == []


def test_dry_run_prints_selected_players(
    tmp_path: Path,
    responses: FakeResponses,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = live_run.main(
        _args(
            tmp_path,
            "--dry-run",
            "--player-names",
            "Ada,Grace,Alan,Katherine",
            "--turns",
            "4",
        )
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "players        : Ada, Grace, Alan, Katherine + LLM judge" in out
    assert "turns          : 4" in out
    assert "Dry run: nothing was created" in out
    assert _game_dirs(tmp_path) == []
    assert not responses.bodies


def test_three_player_game_writes_roster_and_archive(
    tmp_path: Path,
    responses: FakeResponses,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from src.nomic_engine.archive import export_game, verify_archive

    _signed_in(tmp_path / "cfg")
    code = live_run.main(
        _args(tmp_path, "--players", "3", "--turns", "3", "--max-calls", "300")
    )
    assert code == 0
    games = _game_dirs(tmp_path)
    assert len(games) == 1
    state = GameState.model_validate_json(
        (games[0] / "game_state.json").read_text(encoding="utf-8")
    )
    assert state.turn_order == ["Ada", "Grace", "Alan"]
    assert set(state.scores) == {"Ada", "Grace", "Alan"}
    out = capsys.readouterr().out
    assert "players        : Ada, Grace, Alan + LLM judge" in out
    archive = export_game(games[0], tmp_path / "three.lnomic.zip")
    manifest = verify_archive(archive)
    players = [
        participant.name
        for participant in manifest.participants
        if participant.role == "player"
    ]
    assert players == ["Ada", "Grace", "Alan"]
    assert any(
        participant.role == "judge" for participant in manifest.participants
    )


def test_four_player_four_turn_custom_names(
    tmp_path: Path,
    responses: FakeResponses,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from src.nomic_engine.archive import export_game, verify_archive

    _signed_in(tmp_path / "cfg")
    names = "Ada,Grace,Alan,Katherine"
    code = live_run.main(
        _args(
            tmp_path,
            "--player-names",
            names,
            "--turns",
            "4",
            "--max-calls",
            "400",
        )
    )
    assert code == 0
    games = _game_dirs(tmp_path)
    assert len(games) == 1
    state = GameState.model_validate_json(
        (games[0] / "game_state.json").read_text(encoding="utf-8")
    )
    assert state.turn_order == ["Ada", "Grace", "Alan", "Katherine"]
    out = capsys.readouterr().out
    assert "Ada, Grace, Alan, Katherine + LLM judge" in out
    archive = export_game(games[0], tmp_path / "four.lnomic.zip")
    manifest = verify_archive(archive)
    players = [
        participant.name
        for participant in manifest.participants
        if participant.role == "player"
    ]
    assert players == ["Ada", "Grace", "Alan", "Katherine"]
    assert manifest.status.status == "capped"
    assert manifest.status.stop_reason == "turn_limit"
    assert manifest.checkpoint.kind == "resumable"


def _player_personalities(game_dir: Path) -> list[str]:
    loaded = yaml.safe_load(
        (game_dir / "config.yml").read_text(encoding="utf-8")
    )
    return [player["personality"] for player in loaded["players"]]


def test_omitted_personalities_default_to_none(
    tmp_path: Path, responses: FakeResponses
) -> None:
    _signed_in(tmp_path / "cfg")
    code = live_run.main(_args(tmp_path, "--turns", "1", "--max-calls", "200"))
    assert code == 0
    games = _game_dirs(tmp_path)
    assert _player_personalities(games[0]) == ["none", "none"]


def test_single_personality_applies_to_every_player(
    tmp_path: Path, responses: FakeResponses
) -> None:
    _signed_in(tmp_path / "cfg")
    code = live_run.main(
        _args(
            tmp_path,
            "--players",
            "3",
            "--personalities",
            "storyteller",
            "--turns",
            "1",
            "--max-calls",
            "200",
        )
    )
    assert code == 0
    games = _game_dirs(tmp_path)
    assert _player_personalities(games[0]) == [
        "storyteller",
        "storyteller",
        "storyteller",
    ]


def test_per_player_personalities_are_saved(
    tmp_path: Path, responses: FakeResponses
) -> None:
    _signed_in(tmp_path / "cfg")
    code = live_run.main(
        _args(
            tmp_path,
            "--player-names",
            "Ada,Grace,Alan,Katherine",
            "--personalities",
            "machiavellian,friendly,storyteller,none",
            "--turns",
            "1",
            "--max-calls",
            "300",
        )
    )
    assert code == 0
    games = _game_dirs(tmp_path)
    assert _player_personalities(games[0]) == [
        "machiavellian",
        "friendly",
        "storyteller",
        "none",
    ]


def test_resolve_personalities_random_prefers_distinct() -> None:
    available = ("friendly", "machiavellian", "none", "storyteller")
    resolved = live_run.resolve_personalities(
        "random",
        4,
        available=available,
        rng=random.Random(7),
    )
    assert isinstance(resolved, tuple)
    assert len(resolved) == 4
    assert "none" not in resolved
    assert set(resolved) == {"friendly", "machiavellian", "storyteller"}
    counts = {name: resolved.count(name) for name in set(resolved)}
    assert sorted(counts.values()) == [1, 1, 2]


def test_resolve_personalities_mixed_random_slots() -> None:
    available = ("friendly", "machiavellian", "none", "storyteller")
    resolved = live_run.resolve_personalities(
        "machiavellian,random,random,friendly",
        4,
        available=available,
        rng=random.Random(3),
    )
    assert isinstance(resolved, tuple)
    assert resolved[0] == "machiavellian"
    assert resolved[3] == "friendly"
    assert resolved[1] != "none"
    assert resolved[2] != "none"
    assert resolved[1] != resolved[2]


def test_resolve_personalities_random_uses_none_only_when_alone() -> None:
    resolved = live_run.resolve_personalities(
        "random",
        2,
        available=("none",),
        rng=random.Random(1),
    )
    assert resolved == ("none", "none")


def test_dry_run_prints_resolved_personalities(
    tmp_path: Path,
    responses: FakeResponses,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = live_run.main(
        _args(
            tmp_path,
            "--dry-run",
            "--players",
            "4",
            "--personalities",
            "machiavellian,friendly,storyteller,none",
        )
    )
    assert code == 0
    out = capsys.readouterr().out
    assert (
        "personalities  : Ada=machiavellian, Grace=friendly, "
        "Alan=storyteller, Katherine=none"
    ) in out
    assert "Dry run: nothing was created" in out
    assert _game_dirs(tmp_path) == []
    assert not responses.bodies


def test_dry_run_resolves_random_personalities(
    tmp_path: Path,
    responses: FakeResponses,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = live_run.main(
        _args(
            tmp_path,
            "--dry-run",
            "--players",
            "3",
            "--personalities",
            "random",
        )
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "personalities  :" in out
    assert "=none" not in out.split("personalities  :", 1)[1].splitlines()[0]
    assert _game_dirs(tmp_path) == []
    assert not responses.bodies


@pytest.mark.parametrize(
    ("flags", "snippet"),
    [
        (
            ["--personalities", "chaotic"],
            "unknown personality 'chaotic'",
        ),
        (
            ["--personalities", "friendly,chaotic"],
            "unknown personality 'chaotic'",
        ),
        (
            ["--players", "3", "--personalities", "friendly,none"],
            "--personalities lists 2 names but there are 3 players",
        ),
        (
            ["--personalities", ""],
            "--personalities must not be empty",
        ),
        (
            ["--personalities", "friendly,"],
            "personality names must not be empty",
        ),
    ],
)
def test_personality_flag_validation_errors(
    tmp_path: Path,
    flags: list[str],
    snippet: str,
    capsys: pytest.CaptureFixture[str],
    responses: FakeResponses,
) -> None:
    assert live_run.main(_args(tmp_path, *flags)) == live_run.EXIT_REFUSED
    err = capsys.readouterr().err
    assert snippet in err
    assert err.startswith("refused:")
    if "unknown personality" in snippet:
        assert "valid choices:" in err
        assert "random" in err
        assert "friendly" in err
        assert "none" in err
    assert _game_dirs(tmp_path) == []
    assert not responses.bodies
