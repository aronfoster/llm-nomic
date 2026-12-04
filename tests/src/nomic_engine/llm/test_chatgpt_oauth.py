"""Offline tests for Sign in with ChatGPT, against a fake auth server."""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest

from src.nomic_engine.llm import chatgpt_oauth as oauth
from tests.fake_chatgpt_auth import FakeAuthServer


@pytest.fixture
def fake() -> Iterator[FakeAuthServer]:
    yield FakeAuthServer()


@pytest.fixture
def store(tmp_path: Path) -> oauth.CredentialStore:
    return oauth.CredentialStore(tmp_path / "cfg")


def _silent(_message: str) -> None:
    return None


def _sign_in(
    store: oauth.CredentialStore,
    fake: FakeAuthServer,
    *,
    sub: str | None = None,
    scope_override: str | None = None,
    deny: bool = False,
    omit_client_id: bool = False,
    notify: Callable[[str], None] | None = None,
) -> oauth.ChatGptCredential:
    def _open(url: str) -> None:
        fake.authorize(
            url,
            sub=sub,
            scope_override=scope_override,
            deny=deny,
            omit_client_id=omit_client_id,
        )

    with fake.client() as http:
        return oauth.sign_in(
            store,
            endpoints=fake.endpoints,
            http=http,
            open_browser=_open,
            port=0,
            timeout_seconds=10,
            notify=notify or _silent,
            listener_factory=fake.listener_factory,
        )


def test_first_sign_in_registers_and_saves_private_file(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    cred = _sign_in(store, fake)
    params = fake.authorize_params[0]
    assert params["client_id"] == oauth.DYNAMIC_CLIENT_ID
    assert params["agent_name_hint"] == "llm-nomic"
    assert params["ext_agent_host_id"].startswith("urn:uuid:")
    assert params["redirect_uri"].startswith("http://127.0.0.1:")
    assert params["redirect_uri"].endswith("/auth/callback")
    assert params["scope"].split() == list(oauth.REQUESTED_SCOPES)
    assert params["resource"] == "https://api.openai.com/v1"
    assert params["code_challenge_method"] == "S256"
    assert "id_token_hint" not in params
    exchange = fake.token_requests[0]
    assert exchange["grant_type"] == "authorization_code"
    assert exchange["client_id"] == fake.issued_client_id
    assert "client_secret" not in exchange
    assert cred.client_id == fake.issued_client_id
    assert cred.subject == fake.subject and cred.has_plan_usage()
    mode = stat.S_IMODE(store.credential_path.stat().st_mode)
    assert mode == 0o600
    assert stat.S_IMODE(store.directory.stat().st_mode) == 0o700
    saved = json.loads(store.credential_path.read_text())
    assert saved["client_id"] != oauth.DYNAMIC_CLIENT_ID
    assert cred.access_token is not None
    assert cred.access_token not in repr(cred)


def test_reauth_reuses_issued_client_host_and_hint(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    first = _sign_in(store, fake)
    _sign_in(store, fake)
    params = fake.authorize_params[1]
    assert params["client_id"] == fake.issued_client_id
    assert "agent_name_hint" not in params
    assert params["ext_agent_host_id"] == first.ext_agent_host_id
    assert params["id_token_hint"] == first.id_token
    assert params["login_hint"] == fake.email
    assert params["state"] != fake.authorize_params[0]["state"]
    assert params["nonce"] != fake.authorize_params[0]["nonce"]


def test_reauth_as_other_account_is_refused(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    first = _sign_in(store, fake)
    with pytest.raises(oauth.ChatGptAuthError, match="different ChatGPT"):
        _sign_in(store, fake, sub="someone-else")
    saved = store.load()
    assert saved is not None
    assert saved.access_token == first.access_token


def test_first_sign_in_without_plan_scope_is_retained_disabled(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """A first authorization without plan usage is kept, not discarded.

    The ID token is valid, so the identity and both tokens stay in the
    credential file with plan usage disabled. Inference is refused and
    the access token is not sent. The next sign-in reuses the issued
    client and the saved account hints.
    """
    with pytest.raises(oauth.ChatGptAuthError, match="plan usage"):
        _sign_in(store, fake, scope_override="openid email profile")
    saved = store.load()
    assert saved is not None
    assert saved.client_id == fake.issued_client_id
    assert saved.subject == fake.subject
    assert saved.email == fake.email
    assert saved.id_token
    assert saved.access_token
    assert saved.refresh_token
    assert not saved.has_plan_usage()
    assert oauth.PLAN_USAGE_SCOPE not in saved.scopes
    sent = len(fake.token_requests)
    with (
        fake.client() as http,
        pytest.raises(oauth.ReauthRequired, match="sign in again"),
    ):
        oauth.ChatGptTokenProvider(
            store, endpoints=fake.endpoints, http=http
        ).access_token()
    assert len(fake.token_requests) == sent
    cred = _sign_in(store, fake)
    params = fake.authorize_params[-1]
    assert params["client_id"] == fake.issued_client_id
    assert "agent_name_hint" not in params
    assert params["id_token_hint"] == saved.id_token
    assert params["login_hint"] == fake.email
    assert cred.subject == fake.subject
    assert cred.has_plan_usage()


def test_denied_and_incomplete_registration(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    with pytest.raises(oauth.ChatGptAuthError, match="access_denied"):
        _sign_in(store, fake, deny=True)
    with pytest.raises(oauth.ChatGptAuthError, match="issued client_id"):
        _sign_in(store, fake, omit_client_id=True)
    assert store.load() is None


def test_state_mismatch_is_refused() -> None:
    attempt = oauth.new_attempt("http://127.0.0.1:1/auth/callback")
    with pytest.raises(oauth.ChatGptAuthError, match="state"):
        oauth.parse_callback(
            {"state": "wrong", "code": "c", "client_id": "oaiapp_x"},
            attempt,
            issued_client_id=None,
        )


def test_id_token_with_wrong_nonce_is_refused(fake: FakeAuthServer) -> None:
    token = fake.id_token("nonce-a", client_id=fake.issued_client_id)
    with fake.client() as http:
        validator = oauth.IdTokenValidator(http, fake.endpoints)
        with pytest.raises(oauth.ChatGptAuthError, match="nonce"):
            validator.validate(
                token, client_id=fake.issued_client_id, nonce="b"
            )
        with pytest.raises(oauth.ChatGptAuthError, match="InvalidAudience"):
            validator.validate(token, client_id="other", nonce="nonce-a")


def test_refresh_rotates_and_saves_together(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    cred = _sign_in(store, fake)
    with fake.client() as http:
        updated = oauth.refresh_credential(
            store, cred.access_token, endpoints=fake.endpoints, http=http
        )
    form = fake.token_requests[-1]
    assert form["grant_type"] == "refresh_token"
    assert form["client_id"] == fake.issued_client_id
    assert form["resource"] == "https://api.openai.com/v1"
    assert "scope" not in form
    assert updated.refresh_token != cred.refresh_token
    assert updated.access_token != cred.access_token
    saved = store.load()
    assert saved is not None and saved.refresh_token == updated.refresh_token


def test_second_refresh_with_stale_token_reuses_saved(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    cred = _sign_in(store, fake)
    with fake.client() as http:
        a = oauth.refresh_credential(
            store, cred.access_token, endpoints=fake.endpoints, http=http
        )
        b = oauth.refresh_credential(
            store, cred.access_token, endpoints=fake.endpoints, http=http
        )
    assert a.access_token == b.access_token
    assert len(fake.token_requests) == 2  # code exchange + one refresh


def test_terminal_refresh_error_clears_tokens(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    cred = _sign_in(store, fake)
    fake.refresh_error = "refresh_token_reused"
    with fake.client() as http, pytest.raises(oauth.ReauthRequired):
        oauth.refresh_credential(
            store, cred.access_token, endpoints=fake.endpoints, http=http
        )
    saved = store.load()
    assert saved is not None
    assert saved.access_token is None and saved.refresh_token is None
    assert saved.client_id == fake.issued_client_id


def test_server_error_keeps_tokens(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    cred = _sign_in(store, fake)
    fake.refresh_error, fake.refresh_status = "server_error", 503
    with fake.client() as http, pytest.raises(oauth.TransientAuthError):
        oauth.refresh_credential(
            store, cred.access_token, endpoints=fake.endpoints, http=http
        )
    saved = store.load()
    assert saved is not None
    assert saved.refresh_token == cred.refresh_token


def test_token_provider_refreshes_near_expiry_and_on_force(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    fake.expires_in = 60  # inside the refresh margin
    cred = _sign_in(store, fake)
    with fake.client() as http:
        provider = oauth.ChatGptTokenProvider(
            store, endpoints=fake.endpoints, http=http
        )
        fresh = provider.access_token()
        assert fresh != cred.access_token
        forced = provider.force_refresh(fresh)
        assert forced != fresh


def test_token_provider_without_sign_in(store: oauth.CredentialStore) -> None:
    with pytest.raises(oauth.ReauthRequired, match="login"):
        oauth.ChatGptTokenProvider(
            store, http=httpx.Client(transport=httpx.MockTransport(_unused))
        ).access_token()


def _unused(request: httpx.Request) -> httpx.Response:
    raise AssertionError("no request expected")


def test_token_provider_stops_after_sign_out(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """A provider that already handed out a token must see a sign-out."""
    cred = _sign_in(store, fake)
    with fake.client() as http:
        provider = oauth.ChatGptTokenProvider(
            store, endpoints=fake.endpoints, http=http
        )
        assert provider.access_token() == cred.access_token
        # Another process (or this one) signs out and clears the store.
        assert oauth.sign_out(store, endpoints=fake.endpoints, http=http)
        requests_before = len(fake.token_requests)
        with pytest.raises(oauth.ReauthRequired, match="login"):
            provider.access_token()
        with pytest.raises(oauth.ReauthRequired):
            provider.force_refresh(cred.access_token or "")
    assert len(fake.token_requests) == requests_before


def test_refresh_that_drops_plan_scope_requires_reauth(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """A refreshed grant without plan usage is refused, not used."""
    fake.expires_in = 60  # inside the refresh margin
    _sign_in(store, fake)
    fake.granted_scope = "openid email profile offline_access"
    with fake.client() as http:
        provider = oauth.ChatGptTokenProvider(
            store, endpoints=fake.endpoints, http=http
        )
        with pytest.raises(oauth.ReauthRequired, match="sign in again"):
            provider.access_token()
        with pytest.raises(oauth.ReauthRequired, match="sign in again"):
            provider.force_refresh("rejected")
    saved = store.load()
    assert saved is not None and not saved.has_plan_usage()


def test_reads_refuse_a_directory_that_is_no_longer_private(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """Read paths check the directory too, not only the file mode."""
    _sign_in(store, fake)
    os.chmod(store.directory, 0o770)
    with pytest.raises(oauth.ChatGptAuthError, match="not private"):
        store.load()
    with pytest.raises(oauth.ChatGptAuthError, match="not private"):
        store.host_id()
    with (
        fake.client() as http,
        pytest.raises(oauth.ChatGptAuthError, match="not private"),
    ):
        oauth.ChatGptTokenProvider(
            store, endpoints=fake.endpoints, http=http
        ).access_token()


def test_missing_directory_reads_as_signed_out(tmp_path: Path) -> None:
    store = oauth.CredentialStore(tmp_path / "absent")
    assert store.load() is None
    assert not store.directory.exists()


def test_sign_out_revokes_and_keeps_registration(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    cred = _sign_in(store, fake)
    with fake.client() as http:
        assert oauth.sign_out(store, endpoints=fake.endpoints, http=http)
    assert fake.revocations[0]["token"] == cred.refresh_token
    assert fake.revocations[0]["token_type_hint"] == "refresh_token"
    saved = store.load()
    assert saved is not None and saved.access_token is None
    assert saved.refresh_token is None
    assert saved.id_token is None
    assert saved.client_id == fake.issued_client_id
    assert saved.email == fake.email
    assert saved.subject == cred.subject
    _sign_in(store, fake)
    params = fake.authorize_params[-1]
    assert "id_token_hint" not in params
    assert params["login_hint"] == fake.email
    assert params["client_id"] == fake.issued_client_id


def test_world_readable_file_is_refused(store: oauth.CredentialStore) -> None:
    store.host_id()
    os.chmod(store.host_id_path, 0o644)
    with pytest.raises(oauth.ChatGptAuthError, match="chmod 600"):
        store.host_id()


def _stat_with(info: os.stat_result, *, uid: int, perm: int) -> os.stat_result:
    """Copy a stat result with a new owner and permission bits.

    ``os.stat_result`` stores the POSIX fields in a fixed order. Only
    ``st_mode`` (0) and ``st_uid`` (4) change; the file-type bits stay.
    """
    values = list(info)
    values[0] = (int(values[0]) & ~0o777) | perm
    values[4] = uid
    return os.stat_result(tuple(values))


def test_credential_dir_that_cannot_be_secured_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """chmod EPERM on a shared directory must not be followed by a write."""
    other_uid = os.getuid() + 1
    cases = (
        ("other-owner", other_uid, 0o777),
        ("group-writable", os.getuid(), 0o775),
    )
    for name, uid, perm in cases:
        directory = tmp_path / name
        directory.mkdir()
        store = oauth.CredentialStore(directory)
        real_chmod = os.chmod
        real_stat = os.stat
        target = os.fspath(directory)

        def refusing_chmod(
            path: str | os.PathLike[str],
            mode: int,
            *,
            dir_fd: int | None = None,
            follow_symlinks: bool = True,
            _target: str = target,
            _chmod: Callable[..., None] = real_chmod,
        ) -> None:
            if os.fspath(path) == _target:
                raise PermissionError(1, "Operation not permitted")
            _chmod(path, mode, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

        def foreign_stat(
            path: str | os.PathLike[str],
            *,
            dir_fd: int | None = None,
            follow_symlinks: bool = True,
            _target: str = target,
            _uid: int = uid,
            _perm: int = perm,
            _stat: Callable[..., os.stat_result] = real_stat,
        ) -> os.stat_result:
            info = _stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
            if os.fspath(path) == _target:
                return _stat_with(info, uid=_uid, perm=_perm)
            return info

        with monkeypatch.context() as patch:
            patch.setattr(os, "chmod", refusing_chmod)
            patch.setattr(os, "stat", foreign_stat)
            with pytest.raises(oauth.ChatGptAuthError, match="not private"):
                store.host_id()
        assert list(directory.iterdir()) == []


def test_store_inside_repo_is_refused() -> None:
    root = Path(oauth.__file__).resolve().parents[3]
    if not (root / ".git").exists():
        pytest.skip("not running from a git checkout")
    with pytest.raises(oauth.ChatGptAuthError, match="inside the repository"):
        oauth.CredentialStore(root / "secrets")


def test_default_dir_honours_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(oauth.CONFIG_DIR_ENV, str(tmp_path / "x"))
    assert oauth.default_config_dir() == tmp_path / "x"
    monkeypatch.delenv(oauth.CONFIG_DIR_ENV)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert oauth.default_config_dir() == tmp_path / "xdg" / "llm-nomic"


def test_production_endpoints_are_the_documented_ones() -> None:
    ep = oauth.PRODUCTION_ENDPOINTS
    assert ep.authorize_url == "https://auth.openai.com/api/accounts/authorize"
    assert ep.token_url == "https://auth.openai.com/api/accounts/oauth/token"
    assert ep.issuer == "https://auth.openai.com"


def test_loopback_listener_binds_127_0_0_1_only() -> None:
    listener = oauth.LoopbackListener(0)
    try:
        assert listener.redirect_uri.startswith("http://127.0.0.1:")
        assert listener.redirect_uri.endswith(oauth.CALLBACK_PATH)
        with pytest.raises(oauth.ChatGptAuthError, match="No sign-in"):
            listener.wait(0.01)
    finally:
        listener.close()


def test_reauth_url_shown_to_the_user_omits_the_id_token(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    first = _sign_in(store, fake)
    shown: list[str] = []
    _sign_in(store, fake, notify=shown.append)
    assert first.id_token is not None
    visible = "\n".join(shown)
    assert first.id_token not in visible
    assert "id_token_hint" not in visible
    assert "redacted" not in visible
    printed = [line for line in shown if line.startswith("http")]
    assert len(printed) == 1
    query = dict(
        urllib.parse.parse_qsl(urllib.parse.urlsplit(printed[0]).query)
    )
    assert "id_token_hint" not in query
    assert query["login_hint"] == fake.email
    assert query["client_id"] == fake.issued_client_id
    assert fake.authorize_params[-1]["id_token_hint"] == first.id_token


def test_sign_out_waits_for_in_flight_refresh(
    fake: FakeAuthServer,
    store: oauth.CredentialStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cred = _sign_in(store, fake)
    in_token = threading.Event()
    release_token = threading.Event()
    about_to_lock = threading.Semaphore(0)
    real_post = oauth._post_token
    real_lock = oauth.CredentialStore.refresh_lock

    def blocking_post(
        http: httpx.Client,
        endpoints: oauth.OAuthEndpoints,
        form: dict[str, str],
    ) -> dict[str, object]:
        if form.get("grant_type") == "refresh_token":
            in_token.set()
            assert release_token.wait(5)
        return real_post(http, endpoints, form)

    @contextlib.contextmanager
    def tracking_lock(self: oauth.CredentialStore) -> Iterator[None]:
        about_to_lock.release()
        with real_lock(self):
            yield

    monkeypatch.setattr(oauth, "_post_token", blocking_post)
    monkeypatch.setattr(oauth.CredentialStore, "refresh_lock", tracking_lock)
    errors: list[BaseException] = []

    def do_refresh() -> None:
        try:
            with fake.client() as http:
                oauth.refresh_credential(
                    store,
                    cred.access_token,
                    endpoints=fake.endpoints,
                    http=http,
                )
        except Exception as exc:
            errors.append(exc)

    def do_sign_out() -> None:
        try:
            with fake.client() as http:
                oauth.sign_out(store, endpoints=fake.endpoints, http=http)
        except Exception as exc:
            errors.append(exc)

    refresher = threading.Thread(target=do_refresh)
    signing_out = threading.Thread(target=do_sign_out)
    refresher.start()
    try:
        assert in_token.wait(5)
        assert about_to_lock.acquire(timeout=2)
        signing_out.start()
        locked = about_to_lock.acquire(timeout=5)
        assert locked, "sign_out did not take the refresh lock"
        release_token.set()
        refresher.join(5)
        signing_out.join(5)
    finally:
        release_token.set()
        refresher.join(5)
        if signing_out.is_alive():
            signing_out.join(5)
    assert errors == []
    assert not refresher.is_alive()
    assert not signing_out.is_alive()
    saved = store.load()
    assert saved is not None
    assert saved.access_token is None
    assert saved.refresh_token is None
    assert saved.id_token is None
    assert saved.client_id == fake.issued_client_id
    assert fake.refresh_tokens == set()
    assert fake.revocations[-1]["token"] != cred.refresh_token


def test_code_exchange_invalid_grant_keeps_issued_client(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    fake.code_exchange_error = "invalid_grant"
    with pytest.raises(oauth.ChatGptAuthError, match="invalid_grant"):
        _sign_in(store, fake)
    saved = store.load()
    assert saved is not None
    assert saved.client_id == fake.issued_client_id
    assert saved.subject == ""
    assert saved.access_token is None
    assert saved.refresh_token is None
    fake.code_exchange_error = None
    cred = _sign_in(store, fake)
    params = fake.authorize_params[-1]
    assert params["client_id"] == fake.issued_client_id
    assert "agent_name_hint" not in params
    assert cred.subject == fake.subject
    assert cred.access_token


def test_reauth_code_exchange_invalid_grant_keeps_saved_session(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    cred = _sign_in(store, fake)
    fake.code_exchange_error = "invalid_grant"
    with pytest.raises(oauth.ChatGptAuthError, match="invalid_grant"):
        _sign_in(store, fake)
    saved = store.load()
    assert saved is not None
    assert saved.access_token == cred.access_token
    assert saved.refresh_token == cred.refresh_token
    assert saved.client_id == cred.client_id


def test_id_token_tolerates_a_few_seconds_of_future_iat(
    fake: FakeAuthServer,
) -> None:
    token = fake.id_token(
        "nonce-skew",
        client_id=fake.issued_client_id,
        iat_offset=5,
    )
    with fake.client() as http:
        claims = oauth.IdTokenValidator(http, fake.endpoints).validate(
            token, client_id=fake.issued_client_id, nonce="nonce-skew"
        )
    assert claims["sub"] == fake.subject


def test_id_token_rejects_iat_beyond_leeway(fake: FakeAuthServer) -> None:
    token = fake.id_token(
        "nonce-skew",
        client_id=fake.issued_client_id,
        iat_offset=oauth.ID_TOKEN_LEEWAY_SECONDS + 30,
    )
    with fake.client() as http:
        validator = oauth.IdTokenValidator(http, fake.endpoints)
        with pytest.raises(oauth.ChatGptAuthError, match="ImmatureSignature"):
            validator.validate(
                token, client_id=fake.issued_client_id, nonce="nonce-skew"
            )


def test_discovery_and_jwks_failures_are_transient(
    fake: FakeAuthServer,
) -> None:
    token = fake.id_token("nonce-net", client_id=fake.issued_client_id)
    fake.discovery_status = 503
    with fake.client() as http:
        validator = oauth.IdTokenValidator(http, fake.endpoints)
        with pytest.raises(oauth.TransientAuthError, match="OpenID"):
            validator.validate(
                token, client_id=fake.issued_client_id, nonce="nonce-net"
            )
    fake.discovery_status = 200
    fake.jwks_status = 503
    with fake.client() as http:
        validator = oauth.IdTokenValidator(http, fake.endpoints)
        with pytest.raises(oauth.TransientAuthError, match="JWKS"):
            validator.validate(
                token, client_id=fake.issued_client_id, nonce="nonce-net"
            )
    fake.jwks_status = 200
    fake.discovery_disconnect = True
    with fake.client() as http:
        validator = oauth.IdTokenValidator(http, fake.endpoints)
        with pytest.raises(oauth.TransientAuthError, match="unreachable"):
            validator.validate(
                token, client_id=fake.issued_client_id, nonce="nonce-net"
            )


class _ManualClock:
    """Clock and sleep that record backoff delays without waiting."""

    def __init__(self) -> None:
        self.now = 0.0
        self.delays: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.delays.append(delay)
        self.now += delay


def _assert_revocation_pending(
    store: oauth.CredentialStore, cred: oauth.ChatGptCredential
) -> None:
    """Refresh token kept; access and ID tokens are not usable."""
    saved = store.load()
    assert saved is not None
    assert saved.revocation_pending is True
    assert saved.refresh_token == cred.refresh_token
    assert saved.access_token is None
    assert saved.id_token is None
    assert saved.client_id == cred.client_id
    assert saved.subject == cred.subject


def test_sign_out_retries_discovery_then_revokes(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """A transient discovery failure is retried while the token is stored.

    Two HTTP 503s are backed off, then discovery succeeds and the
    refresh token is revoked. The credential file still holds that
    token on every wait.
    """
    cred = _sign_in(store, fake)
    assert cred.refresh_token
    clock = _ManualClock()
    fake.discovery_status = 503
    discoveries = fake.discovery_requests

    def sleep(delay: float) -> None:
        _assert_revocation_pending(store, cred)
        clock.sleep(delay)
        if len(clock.delays) == 2:
            fake.discovery_status = 200

    with fake.client() as http:
        assert (
            oauth.sign_out(
                store,
                endpoints=fake.endpoints,
                http=http,
                sleep=sleep,
                clock=clock.clock,
            )
            is True
        )
    assert clock.delays == [
        oauth.REVOKE_BACKOFF_INITIAL_SECONDS,
        oauth.REVOKE_BACKOFF_INITIAL_SECONDS * 2,
    ]
    assert clock.now == sum(clock.delays)
    assert fake.discovery_requests == discoveries + 3
    assert len(fake.revocations) == 1
    assert fake.revocations[0]["token"] == cred.refresh_token
    saved = store.load()
    assert saved is not None
    assert saved.access_token is None
    assert saved.refresh_token is None
    assert saved.id_token is None
    assert saved.client_id == cred.client_id


def test_sign_out_keeps_token_when_revocation_stays_down(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """Network and HTTP 5xx exhaustion keep only a pending refresh token."""
    cases: tuple[tuple[str, str], ...] = (
        ("discovery-down", "unreachable"),
        ("discovery-503", "HTTP 503"),
        ("revoke-503", "HTTP 503"),
        ("revoke-down", "unreachable"),
    )
    for name, match in cases:
        fake.discovery_status = 200
        fake.discovery_disconnect = False
        fake.discovery_raw = None
        fake.revoke_status = 200
        fake.revoke_disconnect = False
        # The previous case left a revocation-pending record. Sign-in
        # will not replace it. Revoke that token now that the server
        # answers, then start this case from a new sign-in.
        pending = store.load()
        if pending is not None and pending.revocation_pending:
            assert _sign_out_again(fake, store) is True
        fresh = _sign_in(store, fake)
        assert fresh.refresh_token and fresh.access_token
        fake.discovery_status = 503 if name == "discovery-503" else 200
        fake.discovery_disconnect = name == "discovery-down"
        fake.revoke_status = 503 if name == "revoke-503" else 200
        fake.revoke_disconnect = name == "revoke-down"
        fake.revocations.clear()
        clock = _ManualClock()
        with (
            fake.client() as http,
            pytest.raises(
                oauth.TransientAuthError, match="not confirmed"
            ) as raised,
        ):
            oauth.sign_out(
                store,
                endpoints=fake.endpoints,
                http=http,
                sleep=clock.sleep,
                clock=clock.clock,
            )
        assert match in str(raised.value)
        assert fresh.refresh_token not in str(raised.value)
        assert fresh.access_token not in str(raised.value)
        _assert_revocation_pending(store, fresh)
        delay = oauth.REVOKE_BACKOFF_INITIAL_SECONDS
        expected: list[float] = []
        for _attempt in range(oauth.REVOKE_MAX_ATTEMPTS - 1):
            expected.append(delay)
            delay = min(delay * 2, oauth.REVOKE_BACKOFF_MAX_SECONDS)
        assert clock.delays == expected
        if name.startswith("revoke"):
            assert len(fake.revocations) == oauth.REVOKE_MAX_ATTEMPTS
            assert fresh.refresh_token in fake.refresh_tokens
        else:
            assert fake.revocations == []


def test_sign_out_4xx_clears_tokens_without_retry(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """HTTP 4xx is not a transient revocation failure."""
    cred = _sign_in(store, fake)
    clock = _ManualClock()
    fake.revoke_status = 400
    with fake.client() as http:
        assert (
            oauth.sign_out(
                store,
                endpoints=fake.endpoints,
                http=http,
                sleep=clock.sleep,
                clock=clock.clock,
            )
            is False
        )
    assert clock.delays == []
    assert len(fake.revocations) == 1
    saved = store.load()
    assert saved is not None
    assert saved.access_token is None
    assert saved.refresh_token is None
    assert saved.id_token is None
    assert saved.client_id == cred.client_id
    cred = _sign_in(store, fake)
    fake.revoke_status = 200
    fake.discovery_status = 401
    clock = _ManualClock()
    before = fake.discovery_requests
    with fake.client() as http:
        assert (
            oauth.sign_out(
                store,
                endpoints=fake.endpoints,
                http=http,
                sleep=clock.sleep,
                clock=clock.clock,
            )
            is False
        )
    assert clock.delays == []
    assert fake.discovery_requests == before + 1
    assert len(fake.revocations) == 1
    saved = store.load()
    assert saved is not None and saved.refresh_token is None
    assert saved.access_token is None


def test_sign_out_keeps_tokens_when_discovery_is_not_json(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """Non-JSON discovery is transient, so the refresh token stays."""
    cred = _sign_in(store, fake)
    assert cred.id_token and cred.refresh_token
    fake.discovery_raw = b"not-json"
    clock = _ManualClock()
    discoveries = fake.discovery_requests
    with (
        fake.client() as http,
        pytest.raises(oauth.TransientAuthError, match="not confirmed"),
    ):
        oauth.sign_out(
            store,
            endpoints=fake.endpoints,
            http=http,
            sleep=clock.sleep,
            clock=clock.clock,
        )
    _assert_revocation_pending(store, cred)
    assert fake.revocations == []
    assert len(clock.delays) == oauth.REVOKE_MAX_ATTEMPTS - 1
    assert fake.discovery_requests == (discoveries + oauth.REVOKE_MAX_ATTEMPTS)


def _assert_provider_refuses_pending(
    fake: FakeAuthServer,
    store: oauth.CredentialStore,
    cred: oauth.ChatGptCredential,
) -> None:
    """Pending sign-out must not issue or refresh an access token."""
    assert cred.refresh_token
    requests_before = len(fake.token_requests)
    with fake.client() as http:
        provider = oauth.ChatGptTokenProvider(
            store, endpoints=fake.endpoints, http=http
        )
        with pytest.raises(oauth.ReauthRequired, match="pending revocation"):
            provider.access_token()
        with pytest.raises(oauth.ReauthRequired, match="pending revocation"):
            provider.force_refresh(cred.access_token or "")
    assert len(fake.token_requests) == requests_before
    _assert_revocation_pending(store, cred)


def _sign_out_again(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> bool:
    fake.discovery_status = 200
    fake.discovery_disconnect = False
    fake.discovery_raw = None
    fake.revoke_status = 200
    fake.revoke_disconnect = False
    with fake.client() as http:
        return oauth.sign_out(store, endpoints=fake.endpoints, http=http)


def _leave_revocation_pending(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> oauth.ChatGptCredential:
    """Sign in, then exhaust revocation so the refresh token stays."""
    cred = _sign_in(store, fake)
    assert cred.refresh_token and cred.access_token
    fake.revoke_status = 503
    clock = _ManualClock()
    with (
        fake.client() as http,
        pytest.raises(oauth.TransientAuthError, match="not confirmed"),
    ):
        oauth.sign_out(
            store,
            endpoints=fake.endpoints,
            http=http,
            sleep=clock.sleep,
            clock=clock.clock,
        )
    fake.revoke_status = 200
    _assert_revocation_pending(store, cred)
    return cred


def test_exhausted_sign_out_blocks_tokens_until_revocation_retries(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """After retries fail, the provider stops and a later sign-out retries."""
    cred = _sign_in(store, fake)
    assert cred.refresh_token and cred.access_token
    fake.revoke_status = 503
    clock = _ManualClock()
    with (
        fake.client() as http,
        pytest.raises(oauth.TransientAuthError, match="not confirmed"),
    ):
        oauth.sign_out(
            store,
            endpoints=fake.endpoints,
            http=http,
            sleep=clock.sleep,
            clock=clock.clock,
        )
    assert len(fake.revocations) == oauth.REVOKE_MAX_ATTEMPTS
    _assert_provider_refuses_pending(fake, store, cred)
    before = len(fake.revocations)
    assert _sign_out_again(fake, store) is True
    assert len(fake.revocations) == before + 1
    assert fake.revocations[-1]["token"] == cred.refresh_token
    saved = store.load()
    assert saved is not None
    assert saved.refresh_token is None
    assert saved.access_token is None
    assert saved.revocation_pending is False
    assert saved.client_id == cred.client_id


def test_revocation_429_is_retried_then_pending(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """HTTP 429 is transient, like a 5xx, and then disables local tokens."""
    cred = _sign_in(store, fake)
    assert cred.refresh_token
    fake.revoke_status = 429
    clock = _ManualClock()
    with (
        fake.client() as http,
        pytest.raises(oauth.TransientAuthError, match="HTTP 429") as raised,
    ):
        oauth.sign_out(
            store,
            endpoints=fake.endpoints,
            http=http,
            sleep=clock.sleep,
            clock=clock.clock,
        )
    assert cred.refresh_token not in str(raised.value)
    delay = oauth.REVOKE_BACKOFF_INITIAL_SECONDS
    expected: list[float] = []
    for _attempt in range(oauth.REVOKE_MAX_ATTEMPTS - 1):
        expected.append(delay)
        delay = min(delay * 2, oauth.REVOKE_BACKOFF_MAX_SECONDS)
    assert clock.delays == expected
    assert len(fake.revocations) == oauth.REVOKE_MAX_ATTEMPTS
    _assert_provider_refuses_pending(fake, store, cred)
    before = len(fake.revocations)
    assert _sign_out_again(fake, store) is True
    assert fake.revocations[-1]["token"] == cred.refresh_token
    assert len(fake.revocations) == before + 1
    saved = store.load()
    assert saved is not None and saved.revocation_pending is False
    assert saved.refresh_token is None


def test_sign_in_refuses_while_revocation_is_pending(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """Signing in must not replace the only copy of an unrevoked token.

    The browser is not opened. A later sign-out can still revoke the
    refresh token that the pending record kept.
    """
    cred = _leave_revocation_pending(fake, store)
    assert cred.refresh_token
    opened: list[str] = []
    authorize_before = len(fake.authorize_params)
    tokens_before = len(fake.token_requests)

    def _open(url: str) -> None:
        opened.append(url)
        fake.authorize(url)

    with (
        fake.client() as http,
        pytest.raises(
            oauth.ChatGptAuthError,
            match="Run sign-out before signing in again",
        ) as raised,
    ):
        oauth.sign_in(
            store,
            endpoints=fake.endpoints,
            http=http,
            open_browser=_open,
            port=0,
            timeout_seconds=10,
            notify=_silent,
            listener_factory=fake.listener_factory,
        )
    assert cred.refresh_token not in str(raised.value)
    assert opened == []
    assert fake.authorize_params[authorize_before:] == []
    assert fake.token_requests[tokens_before:] == []
    _assert_revocation_pending(store, cred)
    revocations_before = len(fake.revocations)
    assert _sign_out_again(fake, store) is True
    assert len(fake.revocations) == revocations_before + 1
    assert fake.revocations[-1]["token"] == cred.refresh_token
    saved = store.load()
    assert saved is not None and saved.revocation_pending is False
    assert saved.refresh_token is None


def test_plan_disabled_sign_in_keeps_pending_refresh_token(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """The plan-disabled save must not drop a pending refresh token.

    ``sign_in`` refuses before the browser when the loaded record is
    pending, including a grant that would omit plan usage.
    ``_retain_plan_disabled_sign_in`` and ``_commit_sign_in`` refuse
    too, so neither save overwrites that token. A previous object that
    has lost the flag still loses to the pending file.
    """
    cred = _leave_revocation_pending(fake, store)
    assert cred.refresh_token
    pending = store.load()
    assert pending is not None and pending.revocation_pending
    replacement = oauth.ChatGptCredential.from_json(pending.to_json())
    replacement.revocation_pending = False
    replacement.refresh_token = "replacement-refresh-token"
    replacement.access_token = "replacement-access-token"
    replacement.id_token = "replacement-id-token"
    replacement.scopes = ["openid", "email"]
    stale = oauth.ChatGptCredential.from_json(pending.to_json())
    stale.revocation_pending = False
    with pytest.raises(
        oauth.ChatGptAuthError, match="Run sign-out before signing in again"
    ):
        oauth._retain_plan_disabled_sign_in(store, replacement, pending)
    _assert_revocation_pending(store, cred)
    with pytest.raises(
        oauth.ChatGptAuthError, match="Run sign-out before signing in again"
    ):
        oauth._retain_plan_disabled_sign_in(store, replacement, stale)
    _assert_revocation_pending(store, cred)
    with pytest.raises(
        oauth.ChatGptAuthError, match="Run sign-out before signing in again"
    ):
        oauth._commit_sign_in(store, replacement, pending, _silent)
    _assert_revocation_pending(store, cred)
    with pytest.raises(
        oauth.ChatGptAuthError, match="Run sign-out before signing in again"
    ):
        oauth._commit_sign_in(store, replacement, stale, _silent)
    _assert_revocation_pending(store, cred)
    raw = store.credential_path.read_text(encoding="utf-8")
    assert "replacement-refresh-token" not in raw
    assert cred.refresh_token in raw

    opened: list[str] = []

    def _open(url: str) -> None:
        opened.append(url)
        fake.authorize(url, scope_override="openid email profile")

    with (
        fake.client() as http,
        pytest.raises(
            oauth.ChatGptAuthError,
            match="Run sign-out before signing in again",
        ),
    ):
        oauth.sign_in(
            store,
            endpoints=fake.endpoints,
            http=http,
            open_browser=_open,
            port=0,
            timeout_seconds=10,
            notify=_silent,
            listener_factory=fake.listener_factory,
        )
    assert opened == []
    _assert_revocation_pending(store, cred)


def test_discovery_429_on_sign_out_is_retried_then_pending(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """HTTP 429 from discovery is transient, same as revocation.

    A rate limit is not a refusal of the refresh token. Sign-out retries
    it, then keeps the token as revocation-pending. No revocation
    request is sent until discovery succeeds.
    """
    cred = _sign_in(store, fake)
    assert cred.refresh_token
    fake.discovery_status = 429
    clock = _ManualClock()
    discoveries = fake.discovery_requests
    with (
        fake.client() as http,
        pytest.raises(oauth.TransientAuthError, match="HTTP 429") as raised,
    ):
        oauth.sign_out(
            store,
            endpoints=fake.endpoints,
            http=http,
            sleep=clock.sleep,
            clock=clock.clock,
        )
    assert cred.refresh_token not in str(raised.value)
    delay = oauth.REVOKE_BACKOFF_INITIAL_SECONDS
    expected: list[float] = []
    for _attempt in range(oauth.REVOKE_MAX_ATTEMPTS - 1):
        expected.append(delay)
        delay = min(delay * 2, oauth.REVOKE_BACKOFF_MAX_SECONDS)
    assert clock.delays == expected
    assert fake.discovery_requests == discoveries + oauth.REVOKE_MAX_ATTEMPTS
    assert fake.revocations == []
    _assert_provider_refuses_pending(fake, store, cred)
    before = len(fake.revocations)
    assert _sign_out_again(fake, store) is True
    assert len(fake.revocations) == before + 1
    assert fake.revocations[-1]["token"] == cred.refresh_token
    saved = store.load()
    assert saved is not None and saved.revocation_pending is False
    assert saved.refresh_token is None


def test_non_json_token_response_is_an_auth_error(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    fake.token_raw = b"not-json"
    with pytest.raises(oauth.ChatGptAuthError, match="not valid JSON"):
        _sign_in(store, fake)
    saved = store.load()
    assert saved is not None
    assert saved.client_id == fake.issued_client_id
    assert saved.subject == ""
    assert saved.access_token is None


def _drive_callback(listener: oauth.LoopbackListener, query: str) -> bytes:
    """Feed one callback request to the listener without ``connect``.

    ``socketpair`` stays inside this process. The offline guard blocks
    ``connect``, including loopback, so the test cannot open a TCP client.
    """
    raw = (
        f"GET {oauth.CALLBACK_PATH}?{query} HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "\r\n"
    ).encode()
    client, server_sock = socket.socketpair()
    try:
        client.settimeout(2)
        client.sendall(raw)
        client.shutdown(socket.SHUT_WR)
        listener.handler_class(server_sock, ("127.0.0.1", 0), listener._server)
        return client.recv(65536)
    finally:
        client.close()
        server_sock.close()


def test_loopback_ignores_callback_with_the_wrong_state() -> None:
    listener = oauth.LoopbackListener(0)
    try:
        listener.expect_state("good-state")
        stale = _drive_callback(listener, "code=stale&state=old-state")
        assert b"HTTP/1.0 200" in stale
        assert b"does not match" in stale
        with pytest.raises(oauth.ChatGptAuthError, match="No sign-in"):
            listener.wait(0.05)
        matched = _drive_callback(
            listener, "code=real&state=good-state&client_id=abc"
        )
        assert b"sign-in finished" in matched
        query = listener.wait(1)
        assert query["code"] == "real"
        assert query["state"] == "good-state"
    finally:
        listener.close()


def _read_callback_response(
    listener: oauth.LoopbackListener, query: str
) -> bytes:
    """Drive one callback and read until the server side closes.

    ``socketpair`` stays in-process. The offline guard blocks
    ``connect``, including loopback.
    """
    raw = (
        f"GET {oauth.CALLBACK_PATH}?{query} HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "\r\n"
    ).encode()
    client, server_sock = socket.socketpair()
    try:
        client.settimeout(2)
        client.sendall(raw)
        client.shutdown(socket.SHUT_WR)
        listener.handler_class(server_sock, ("127.0.0.1", 0), listener._server)
        chunks: list[bytes] = []
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        client.close()
        server_sock.close()


def test_callback_completion_page_is_written_before_close() -> None:
    """The browser gets the full page even if close runs when wait wakes.

    ``sign_in`` calls ``listener.close`` in a ``finally`` as soon as
    ``wait`` returns, and ``close`` shuts the accepted socket. Closing
    at the moment the waiter is signaled is that race. The completion
    page has to already be flushed, or the client reads nothing.
    """
    listener = oauth.LoopbackListener(0)
    try:
        listener.expect_state("good-state")
        real_set = listener._event.set

        def close_when_signaled() -> None:
            listener._close_accepted()
            real_set()

        listener._event.set = close_when_signaled
        page = _read_callback_response(
            listener, "code=real&state=good-state&client_id=abc"
        )
        head, separator, body = page.partition(b"\r\n\r\n")
        assert separator == b"\r\n\r\n"
        assert head.startswith(b"HTTP/1.0 200")
        assert f"Content-Length: {len(oauth._ACCEPTED_PAGE)}".encode() in head
        assert body == oauth._ACCEPTED_PAGE
        assert b"llm-nomic sign-in finished." in body
        assert body.endswith(b"</html>")
        query = listener.wait(1)
        assert query["code"] == "real"
        assert query["state"] == "good-state"
    finally:
        listener.close()


def test_loopback_handler_times_out_a_partial_request() -> None:
    """A partial request must not block the handler past the read timeout."""
    listener = oauth.LoopbackListener(0)
    assert (
        listener.handler_class.timeout == oauth.CALLBACK_READ_TIMEOUT_SECONDS
    )
    client, server_sock = socket.socketpair()
    done = threading.Event()

    def run() -> None:
        listener.handler_class(server_sock, ("127.0.0.1", 0), listener._server)
        done.set()

    worker = threading.Thread(target=run)
    worker.start()
    try:
        client.sendall(b"GET /auth/callback?code=partial HTTP/1.1")
        limit = oauth.CALLBACK_READ_TIMEOUT_SECONDS + 1
        started = time.monotonic()
        assert done.wait(limit)
        elapsed = time.monotonic() - started
        # Returned because the socket timed out, not because the
        # partial request was treated as a finished one.
        assert elapsed >= oauth.CALLBACK_READ_TIMEOUT_SECONDS - 0.25
    finally:
        client.close()
        worker.join(oauth.CALLBACK_READ_TIMEOUT_SECONDS + 1)
        server_sock.close()
        listener.close()


# The in-process guard blocks socket.connect, including 127.0.0.1. This
# child is a new interpreter, so it can open a TCP client to the
# listener only. It never names another host.
_PARTIAL_REQUEST_CLIENT = """\
import socket
import sys
import time
from pathlib import Path

port = int(sys.argv[1])
ready = Path(sys.argv[2])
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(5)
sock.connect(("127.0.0.1", port))
sock.settimeout(None)
sock.sendall(b"GET /auth/callback?code=partial HTTP/1.1")
ready.write_text("held\\n")
time.sleep(30)
sock.close()
"""


def test_loopback_close_does_not_wait_on_a_partial_request(
    tmp_path: Path,
) -> None:
    """close() returns while a local client holds an unfinished request."""
    listener = oauth.LoopbackListener(0)
    port = int(listener._server.server_address[1])
    ready = tmp_path / "held"
    proc = subprocess.Popen(
        [sys.executable, "-c", _PARTIAL_REQUEST_CLIENT, str(port), str(ready)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    closer: threading.Thread | None = None
    try:
        deadline = time.monotonic() + 5
        while not ready.exists():
            if proc.poll() is not None:
                err = b""
                if proc.stderr is not None:
                    err = proc.stderr.read()
                raise AssertionError(
                    "loopback client exited before sending: "
                    + err.decode("utf-8", "replace")
                )
            if time.monotonic() > deadline:
                raise AssertionError("partial request was not sent")
            time.sleep(0.01)
        accept_deadline = time.monotonic() + 2
        while not listener._has_accepted():
            if time.monotonic() > accept_deadline:
                raise AssertionError("listener did not accept the client")
            time.sleep(0.01)
        bound = oauth.CALLBACK_READ_TIMEOUT_SECONDS / 2
        closer = threading.Thread(target=listener.close)
        closer.start()
        closer.join(bound)
        assert not closer.is_alive()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=2)
        if closer is not None and closer.is_alive():
            closer.join(oauth.CALLBACK_READ_TIMEOUT_SECONDS + 1)
        listener.close()


def test_jwks_failure_on_first_sign_in_keeps_issued_client(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    fake.jwks_status = 503
    with pytest.raises(oauth.TransientAuthError, match="JWKS"):
        _sign_in(store, fake)
    saved = store.load()
    assert saved is not None
    assert saved.client_id == fake.issued_client_id
    assert saved.subject == ""
    assert saved.access_token is None
    assert saved.id_token is None
    fake.jwks_status = 200
    cred = _sign_in(store, fake)
    params = fake.authorize_params[-1]
    assert params["client_id"] == fake.issued_client_id
    assert "agent_name_hint" not in params
    assert cred.subject == fake.subject
    assert cred.has_plan_usage()


def test_reauth_validation_failure_keeps_saved_session(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    cred = _sign_in(store, fake)
    fake.jwks_status = 503
    with pytest.raises(oauth.TransientAuthError, match="JWKS"):
        _sign_in(store, fake)
    saved = store.load()
    assert saved is not None
    assert saved.access_token == cred.access_token
    assert saved.refresh_token == cred.refresh_token
    assert saved.id_token == cred.id_token
    assert saved.client_id == cred.client_id


def _concurrent_host_id(directory: str, start: str, out: str) -> None:
    """Wait for ``start``, then write this process's host id to ``out``."""
    deadline = time.monotonic() + 5
    while not os.path.exists(start):
        if time.monotonic() > deadline:
            raise TimeoutError("host-id workers were not released")
        time.sleep(0.01)
    value = oauth.CredentialStore(directory).host_id()
    Path(out).write_text(value + "\n")


def test_concurrent_host_id_creation_returns_the_persisted_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overlapping first creates all return the one persisted host id.

    ``uuid4`` sleeps so every worker is inside creation at once. Without
    a cross-process lock each worker would persist and return its own id.
    """
    directory = tmp_path / "cfg"
    real_uuid4 = uuid.uuid4

    def slow_uuid4() -> uuid.UUID:
        time.sleep(0.2)
        return real_uuid4()

    monkeypatch.setattr(uuid, "uuid4", slow_uuid4)
    ctx = multiprocessing.get_context("fork")
    start = tmp_path / "start"
    procs: list[multiprocessing.context.ForkProcess] = []
    outs: list[Path] = []
    try:
        for index in range(4):
            out = tmp_path / f"out-{index}"
            outs.append(out)
            proc = ctx.Process(
                target=_concurrent_host_id,
                args=(str(directory), str(start), str(out)),
            )
            procs.append(proc)
            proc.start()
        start.write_text("go\n")
        for proc in procs:
            proc.join(10)
        assert [proc.exitcode for proc in procs] == [0, 0, 0, 0]
        values = [path.read_text().strip() for path in outs]
        stored = (directory / oauth.HOST_ID_FILENAME).read_text().strip()
        assert stored.startswith("urn:uuid:")
        assert values == [stored, stored, stored, stored]
        mode = stat.S_IMODE(
            (directory / oauth.HOST_ID_FILENAME).stat().st_mode
        )
        assert mode == 0o600
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(2)


def test_sign_in_binds_callback_state_before_the_browser(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    seen: dict[str, str] = {}

    class RecordingListener:
        redirect_uri = "http://127.0.0.1:9/auth/callback"

        def expect_state(self, state: str) -> None:
            seen["state"] = state

        def wait(self, timeout: float) -> dict[str, str]:
            del timeout
            raise oauth.ChatGptAuthError("stopped after bind")

        def close(self) -> None:
            seen["closed"] = "yes"

    def factory(_port: int) -> RecordingListener:
        return RecordingListener()

    def browse(url: str) -> None:
        seen["url"] = url
        assert seen["state"] in url

    with (
        fake.client() as http,
        pytest.raises(oauth.ChatGptAuthError, match="stopped after bind"),
    ):
        oauth.sign_in(
            store,
            endpoints=fake.endpoints,
            http=http,
            open_browser=browse,
            port=0,
            timeout_seconds=1,
            notify=_silent,
            listener_factory=factory,
        )
    assert seen["closed"] == "yes"
    parsed = urllib.parse.parse_qs(urllib.parse.urlsplit(seen["url"]).query)
    assert parsed["state"] == [seen["state"]]


def test_plan_disabled_first_sign_in_keeps_a_concurrent_session(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """A plan-disabled first sign-in must not replace another session."""

    def _open(url: str) -> None:
        _other_session(store)
        fake.authorize(url, scope_override="openid email profile")

    with (
        fake.client() as http,
        pytest.raises(oauth.ChatGptAuthError, match="plan usage"),
    ):
        oauth.sign_in(
            store,
            endpoints=fake.endpoints,
            http=http,
            open_browser=_open,
            port=0,
            timeout_seconds=10,
            notify=_silent,
            listener_factory=fake.listener_factory,
        )
    saved = store.load()
    assert saved is not None
    assert saved.client_id == "other-issued-client"
    assert saved.access_token == "other-access"
    assert saved.has_plan_usage()


def test_reauth_that_declines_plan_usage_disables_the_saved_session(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """A returning user who drops plan usage must stop old-token use."""
    first = _sign_in(store, fake)
    with pytest.raises(oauth.ChatGptAuthError, match="plan usage"):
        _sign_in(store, fake, scope_override="openid email profile")
    saved = store.load()
    assert saved is not None and not saved.has_plan_usage()
    assert saved.access_token != first.access_token
    assert saved.client_id == first.client_id
    with (
        fake.client() as http,
        pytest.raises(oauth.ReauthRequired, match="sign in again"),
    ):
        oauth.ChatGptTokenProvider(
            store, endpoints=fake.endpoints, http=http
        ).access_token()


def _other_session(store: oauth.CredentialStore) -> oauth.ChatGptCredential:
    """A usable session saved by a concurrent first sign-in."""
    other = oauth.ChatGptCredential(
        client_id="other-issued-client",
        ext_agent_host_id=store.host_id(),
        issuer="https://auth.example",
        subject="other-sub",
        email=None,
        id_token="other-id",
        access_token="other-access",
        refresh_token="other-refresh",
        token_type="Bearer",
        expires_in=3600,
        expires_at=time.time() + 3600,
        scopes=[oauth.PLAN_USAGE_SCOPE],
        saved_at="2026-11-30T00:00:00Z",
    )
    store.save(other)
    return other


def _sign_in_racing(
    store: oauth.CredentialStore,
    fake: FakeAuthServer,
    messages: list[str],
) -> oauth.ChatGptCredential:
    """First sign-in during which another process commits a session."""

    def _open(url: str) -> None:
        _other_session(store)
        fake.authorize(url)

    with fake.client() as http:
        return oauth.sign_in(
            store,
            endpoints=fake.endpoints,
            http=http,
            open_browser=_open,
            port=0,
            timeout_seconds=10,
            notify=messages.append,
            listener_factory=fake.listener_factory,
        )


def test_concurrent_first_sign_in_keeps_the_session_saved_first(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    messages: list[str] = []
    result = _sign_in_racing(store, fake, messages)
    assert result.client_id == "other-issued-client"
    saved = store.load()
    assert saved is not None and saved.access_token == "other-access"
    assert any("finished first" in m for m in messages)


def test_concurrent_first_sign_in_rejects_a_plan_disabled_session(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    """A stored plan-disabled record is not a usable session to keep."""
    messages: list[str] = []

    def _open(url: str) -> None:
        store.save(
            oauth.ChatGptCredential(
                client_id="disabled-issued-client",
                ext_agent_host_id=store.host_id(),
                issuer="https://auth.example",
                subject="disabled-sub",
                email=None,
                id_token="disabled-id",
                access_token="disabled-access",
                refresh_token="disabled-refresh",
                token_type="Bearer",
                expires_in=3600,
                expires_at=time.time() + 3600,
                scopes=["openid", "email", "profile"],
                saved_at="2026-11-30T00:00:00Z",
            )
        )
        fake.authorize(url)

    with fake.client() as http:
        result = oauth.sign_in(
            store,
            endpoints=fake.endpoints,
            http=http,
            open_browser=_open,
            port=0,
            timeout_seconds=10,
            notify=messages.append,
            listener_factory=fake.listener_factory,
        )
    assert result.has_plan_usage()
    assert result.client_id == fake.issued_client_id
    assert result.access_token != "disabled-access"
    assert not any("finished first" in message for message in messages)
    saved = store.load()
    assert saved is not None
    assert saved.client_id == result.client_id
    assert saved.access_token == result.access_token
    assert saved.has_plan_usage()
    with fake.client() as http:
        token = oauth.ChatGptTokenProvider(
            store, endpoints=fake.endpoints, http=http
        ).access_token()
    assert token == result.access_token


def test_failed_first_sign_in_does_not_overwrite_a_concurrent_session(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    fake.jwks_status = 503
    with pytest.raises(oauth.TransientAuthError, match="JWKS"):
        _sign_in_racing(store, fake, [])
    saved = store.load()
    assert saved is not None
    assert saved.client_id == "other-issued-client"
    assert saved.access_token == "other-access"


def test_reauth_required_is_terminal_and_transient_is_not() -> None:
    """PR 2 stops the retry loop only when ``exc.terminal is True``.

    ``classify_provider_error`` there returns ``terminal`` for that
    flag, and ``llm_retry_loop`` does not spend the remaining
    ``max_retries`` on it. A revoked sign-in raises ``ReauthRequired``.
    A network or 5xx failure stays retryable.
    """
    revoked = oauth.ReauthRequired("run the login command again")
    transient = oauth.TransientAuthError("token endpoint unreachable")
    assert type(revoked).terminal is True
    assert getattr(revoked, "terminal", False) is True
    assert type(transient).terminal is False
    assert getattr(transient, "terminal", False) is False
    plain = oauth.ChatGptAuthError("sign-in was not completed")
    assert getattr(plain, "terminal", False) is False


class _TracingLock(oauth.CredentialStore):
    """Writes ``reached`` when the refresh lock is entered, then locks."""

    def __init__(self, directory: Path, reached: Path) -> None:
        super().__init__(directory)
        self._reached = reached

    @contextlib.contextmanager
    def refresh_lock(self) -> Iterator[None]:
        self._reached.write_text("lock\n")
        with super().refresh_lock():
            yield


def _hold_refresh_lock(directory: str, holding: str, release: str) -> None:
    """Hold the credential lock until ``release`` exists."""
    store = oauth.CredentialStore(directory)
    with store.refresh_lock():
        Path(holding).write_text("held\n")
        deadline = time.monotonic() + 15
        while not Path(release).exists():
            if time.monotonic() > deadline:
                raise TimeoutError("lock holder was not released")
            time.sleep(0.01)


def _sign_in_blocked_on_commit(directory: str, reached: str, out: str) -> None:
    """First sign-in. The commit must take the refresh lock."""
    store = _TracingLock(Path(directory), Path(reached))
    fake = FakeAuthServer()
    messages: list[str] = []

    def _open(url: str) -> None:
        fake.authorize(url)

    try:
        with fake.client() as http:
            cred = oauth.sign_in(
                store,
                endpoints=fake.endpoints,
                http=http,
                open_browser=_open,
                port=0,
                timeout_seconds=10,
                notify=messages.append,
                listener_factory=fake.listener_factory,
            )
    except oauth.ChatGptAuthError as exc:
        Path(out).write_text("error\n" + str(exc))
        return
    Path(out).write_text("ok\n" + cred.client_id + "\n" + "\n".join(messages))


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + 10
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {path.name}")
        time.sleep(0.01)


def test_first_sign_in_commit_waits_and_keeps_the_other_registration(
    tmp_path: Path,
) -> None:
    """The commit re-reads under the lock before it writes.

    The sign-in observes an empty store, then blocks on the refresh
    lock. A registration stored before the lock is released is kept,
    including its access token, instead of being overwritten.
    """
    directory = tmp_path / "cfg"
    store = oauth.CredentialStore(directory)
    host_id = store.host_id()
    holding = tmp_path / "holding"
    release = tmp_path / "release"
    reached = tmp_path / "reached"
    out = tmp_path / "out"
    ctx = multiprocessing.get_context("fork")
    holder = ctx.Process(
        target=_hold_refresh_lock,
        args=(str(directory), str(holding), str(release)),
    )
    racing = ctx.Process(
        target=_sign_in_blocked_on_commit,
        args=(str(directory), str(reached), str(out)),
    )
    planted = oauth.ChatGptCredential(
        client_id="oaiapp_planted",
        ext_agent_host_id=host_id,
        issuer="https://auth.fake.invalid",
        subject="planted-user",
        email=None,
        id_token="planted-id-token",
        access_token="planted-access",
        refresh_token="planted-refresh",
        token_type="Bearer",
        expires_in=3600,
        expires_at=time.time() + 3600,
        scopes=[oauth.PLAN_USAGE_SCOPE],
        saved_at="2026-01-01T00:00:00Z",
    )
    try:
        holder.start()
        _wait_for(holding)
        racing.start()
        _wait_for(reached)
        assert racing.is_alive()
        assert not store.credential_path.exists()
        store.save(planted)
        release.write_text("go\n")
        racing.join(10)
        holder.join(10)
        assert racing.exitcode == 0
        assert holder.exitcode == 0
        text = out.read_text(encoding="utf-8")
        assert text.startswith("ok\noaiapp_planted\n")
        assert "finished first" in text
        saved = store.load()
        assert saved is not None
        assert saved.client_id == planted.client_id
        assert saved.access_token == planted.access_token
        assert saved.subject == planted.subject
    finally:
        release.write_text("go\n")
        for proc in (racing, holder):
            if proc.is_alive():
                proc.terminate()
                proc.join(2)


def test_disconnected_browser_still_delivers_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener = oauth.LoopbackListener(0)
    try:
        listener.expect_state("ok")

        def disconnected(_handler: object) -> None:
            raise BrokenPipeError

        monkeypatch.setattr(
            listener.handler_class, "end_headers", disconnected
        )
        with contextlib.ExitStack() as sockets:
            client, server = socket.socketpair()
            sockets.enter_context(client)
            sockets.enter_context(server)
            client.sendall(
                b"GET /auth/callback?state=ok&code=received HTTP/1.0\r\n\r\n"
            )
            listener.handler_class(server, ("127.0.0.1", 0), listener._server)
        assert listener.wait(0)["code"] == "received"
    finally:
        listener.close()


@pytest.mark.parametrize("scope", [None, "", "   ", []])
def test_only_granted_scopes_enable_the_plan(
    fake: FakeAuthServer,
    store: oauth.CredentialStore,
    monkeypatch: pytest.MonkeyPatch,
    scope: object,
) -> None:
    token = fake.token

    def grant(form: dict[str, str]) -> tuple[int, dict[str, object]]:
        status, data = token(form)
        if scope is None:
            data.pop("scope")
        else:
            data["scope"] = scope
        return status, data

    monkeypatch.setattr(fake, "token", grant)
    with pytest.raises(oauth.ChatGptAuthError, match="plan usage"):
        _sign_in(store, fake)
    saved = store.load()
    assert saved is not None and saved.subject and not saved.scopes
    assert oauth._scopes(
        {} if scope is None else {"scope": scope}, ["old"]
    ) == (["old"] if scope is None else [])


def test_permanent_discovery_result_ends_revocation_retry(
    fake: FakeAuthServer,
    store: oauth.CredentialStore,
) -> None:
    _sign_in(store, fake)
    fake.discovery_status = 503

    def recovered(_delay: float) -> None:
        fake.discovery_status = 401

    with fake.client() as http:
        assert not oauth.sign_out(
            store, endpoints=fake.endpoints, http=http, sleep=recovered
        )
    saved = store.load()
    assert saved is not None and not saved.revocation_pending
    assert saved.access_token is saved.refresh_token is saved.id_token is None


@pytest.mark.parametrize(
    "scopes", ["openid", "openid chatgpt.tokens.use.direct"]
)
def test_returning_login_cannot_undo_completed_logout(
    fake: FakeAuthServer,
    store: oauth.CredentialStore,
    scopes: str,
) -> None:
    _sign_in(store, fake)
    with fake.client() as http:

        def browse(url: str) -> None:
            assert oauth.sign_out(store, endpoints=fake.endpoints, http=http)
            fake.authorize(url, scope_override=scopes)

        with pytest.raises(
            oauth.ChatGptAuthError, match="changed during login"
        ):
            oauth.sign_in(
                store,
                endpoints=fake.endpoints,
                http=http,
                open_browser=browse,
                notify=_silent,
                listener_factory=fake.listener_factory,
            )
    saved = store.load()
    assert (
        saved is not None and saved.access_token is saved.refresh_token is None
    )


def test_rejected_account_revokes_only_the_unused_grant(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    first = _sign_in(store, fake)
    with pytest.raises(
        oauth.ChatGptAuthError, match="different ChatGPT account"
    ):
        _sign_in(store, fake, sub="another-account")
    assert store.load() == first
    assert fake.refresh_tokens == {first.refresh_token}
    assert len(fake.revocations) == 1


def test_zero_lifetime_is_expired_even_after_rotation(
    fake: FakeAuthServer, store: oauth.CredentialStore
) -> None:
    fake.expires_in = 0
    first = _sign_in(store, fake)
    assert first.expires_in == 0
    with fake.client() as http:
        provider = oauth.ChatGptTokenProvider(
            store, endpoints=fake.endpoints, http=http
        )
        with pytest.raises(oauth.TransientAuthError, match="has expired"):
            provider.access_token()
        fake.expires_in = 3600
        assert provider.access_token() != first.access_token
