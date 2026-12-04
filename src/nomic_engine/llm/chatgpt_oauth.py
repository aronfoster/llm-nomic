"""Sign in with ChatGPT for open-source apps (OpenAI's SIWC preview).

This module implements the documented OAuth flow that lets llm-nomic use
a signed-in ChatGPT plan instead of an API key:

* PKCE (S256), a fresh ``state`` and OIDC ``nonce`` per attempt.
* A loopback callback listener on ``127.0.0.1`` (never ``localhost``).
* First sign-in registers a per-user client with
  ``client_id=dynamic_agent_client``. The callback returns the issued
  ``client_id``, which is saved and reused for every later sign-in and
  refresh. ``dynamic_agent_client`` is never saved or used for tokens.
  If that first login fails after the callback (code exchange or
  ID-token validation), the issued client ID is still saved and the
  next login does not register again. A completed exchange with a
  valid ID token that omits ``chatgpt.tokens.use.direct`` is saved
  in full and marked plan-disabled.
* Authorization-code exchange and ``refresh_token`` grants against the
  documented token endpoint. Refresh tokens rotate; the access token,
  expiry, scopes and replacement refresh token are saved together.
* ID-token validation against the issuer's published JWKS.
* One owner-only (0600) credential file outside the repository, written
  atomically. The directory defaults to ``~/.config/llm-nomic/`` and can
  be moved with ``LLM_NOMIC_CONFIG_DIR`` or an explicit path.

Docs: https://developers.openai.com/siwc/token-sharing-open-source

Only the documented endpoints and scopes are used. Nothing here calls a
model. Tokens are never logged; error messages never include them.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import datetime
import errno
import hashlib
import hmac
import http.server
import json
import logging
import os
import secrets
import socket
import tempfile
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
import jwt

from .refresh_deadline import current_refresh_deadline

logger = logging.getLogger(__name__)

APP_NAME = "llm-nomic"
DYNAMIC_CLIENT_ID = "dynamic_agent_client"
RESOURCE = "https://api.openai.com/v1"
IDENTITY_SCOPES = ("openid", "profile", "email")
PLAN_SCOPES = (
    "offline_access",
    "resource.invoke",
    "chatgpt.tokens.use.direct",
)
REQUESTED_SCOPES = IDENTITY_SCOPES + PLAN_SCOPES
PLAN_USAGE_SCOPE = "chatgpt.tokens.use.direct"
CALLBACK_PATH = "/auth/callback"
DEFAULT_CALLBACK_PORT = 1455
# Header read on one accepted loopback socket. The listener is a
# single thread; without this, a client that never finishes the
# request blocks ``serve_forever``, and ``shutdown`` waits with it.
CALLBACK_READ_TIMEOUT_SECONDS = 2.0
CONFIG_DIR_ENV = "LLM_NOMIC_CONFIG_DIR"
CREDENTIAL_FILENAME = "chatgpt_credentials.json"
HOST_ID_FILENAME = "chatgpt_host_id"
LOCK_FILENAME = "chatgpt_credentials.lock"
LOGOUT_GENERATION_FILENAME = "chatgpt_logout_generation"

# Refresh this long before the access token expires.
REFRESH_MARGIN_SECONDS = 300

# Transient revocation failures (network, HTTP 429, HTTP 5xx) are
# retried this many times while the refresh token is still stored.
# The wait doubles from the initial delay and is capped. Tests inject
# sleep and clock.
REVOKE_MAX_ATTEMPTS = 4
REVOKE_BACKOFF_INITIAL_SECONDS = 0.5
REVOKE_BACKOFF_MAX_SECONDS = 4.0

# PyJWT rejects an ID token whose ``iat`` is even a second in the
# future. A laptop clock a few seconds behind the issuer would fail
# every sign-in after the authorization code was already spent.
ID_TOKEN_LEEWAY_SECONDS = 60

# Refresh errors after which the refresh token can never work again.
TERMINAL_REFRESH_ERRORS = frozenset(
    {
        "invalid_grant",
        "invalid_refresh_token",
        "token_expired",
        "refresh_token_expired",
        "refresh_token_invalidated",
        "refresh_token_reused",
    }
)


class ChatGptAuthError(RuntimeError):
    """Sign-in or token handling failed. Messages never contain tokens."""


class ReauthRequired(ChatGptAuthError):
    """The saved session cannot be renewed; run the login command again.

    ``terminal`` tells the plan client's classifier (PR 2) to stop the
    retry loop. A revoked sign-in, a refresh the provider will never
    accept, and a grant without plan usage all raise this. Sending the
    same request again only spends ``max_retries`` calls.
    """

    terminal = True


class TransientAuthError(ChatGptAuthError):
    """A network failure, HTTP 429, or HTTP 5xx; tokens stay for a retry.

    ``terminal`` is false so that classifier keeps retrying. It is set
    explicitly so a flag on the base class cannot make a network error
    non-retryable.
    """

    terminal = False


@dataclasses.dataclass(frozen=True)
class OAuthEndpoints:
    """Where the flow talks to. Production defaults; tests pass a fake."""

    issuer: str = "https://auth.openai.com"
    authorize_url: str = "https://auth.openai.com/api/accounts/authorize"
    token_url: str = "https://auth.openai.com/api/accounts/oauth/token"
    discovery_url: str = (
        "https://auth.openai.com/.well-known/openid-configuration"
    )


PRODUCTION_ENDPOINTS = OAuthEndpoints()


# --------------------------------------------------------------------------
# Credential storage
# --------------------------------------------------------------------------


def _utc_now() -> float:
    return time.time()


def _iso(ts: float) -> str:
    return (
        datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


@dataclasses.dataclass
class ChatGptCredential:
    """One registration: issued client ID, verified identity and tokens.

    Field names follow the record in OpenAI's sign-in docs, plus
    ``expires_at`` and ``earliest_refresh_at`` as Unix seconds.

    ``subject`` is empty when the issued client ID was saved after a
    first sign-in failed following the callback and no account has been
    verified yet.

    ``revocation_pending`` is set while revocation is in progress.
    The refresh token stays so sign-out can be
    retried. The access token and ID token are cleared, and the
    provider must not use or refresh the session.
    """

    client_id: str
    ext_agent_host_id: str
    issuer: str
    subject: str
    email: str | None
    id_token: str | None
    access_token: str | None
    refresh_token: str | None
    token_type: str
    expires_in: int
    expires_at: float
    scopes: list[str]
    saved_at: str
    earliest_refresh_at: float | None = None
    revocation_pending: bool = False

    def has_plan_usage(self) -> bool:
        return PLAN_USAGE_SCOPE in self.scopes

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "ChatGptCredential":
        names = {f.name for f in dataclasses.fields(cls)}
        if not isinstance(data, dict):
            raise ValueError("Credential record must be an object")
        return cls(**{k: v for k, v in data.items() if k in names})

    def __repr__(self) -> str:  # never print tokens
        return (
            f"ChatGptCredential(client_id={self.client_id!r}, "
            f"email={self.email!r}, scopes={self.scopes!r}, "
            f"expires_at={_iso(self.expires_at)!r})"
        )


def default_config_dir() -> Path:
    """``$LLM_NOMIC_CONFIG_DIR`` or ``$XDG_CONFIG_HOME/llm-nomic``."""
    override = os.environ.get(CONFIG_DIR_ENV)
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / APP_NAME


def _repo_root() -> Path | None:
    """The source checkout this module runs from, if any."""
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    return None


class CredentialStore:
    """Owner-only credential file plus this host's stable host ID."""

    def __init__(self, directory: Path | str | None = None) -> None:
        if os.name != "posix":
            raise ChatGptAuthError(
                "ChatGPT plan sign-in requires a POSIX runtime. "
                "On Windows, run the game inside WSL or a Linux VM."
            )
        self.directory = (
            Path(directory).expanduser()
            if directory is not None
            else default_config_dir()
        )
        root = _repo_root()
        resolved = self.directory.resolve()
        if root is not None and (resolved == root or root in resolved.parents):
            raise ChatGptAuthError(
                f"Refusing to keep ChatGPT credentials inside the repository "
                f"({resolved}). Choose a directory outside {root}."
            )

    @property
    def credential_path(self) -> Path:
        return self.directory / CREDENTIAL_FILENAME

    @property
    def host_id_path(self) -> Path:
        return self.directory / HOST_ID_FILENAME

    def _ensure_dir(self) -> None:
        """Create the directory, then refuse it unless it is private to us.

        ``mkdir`` does not change the mode of a directory that already
        exists. ``chmod`` to 0700 raises EPERM when another user owns
        that directory; ignoring the error would let a shared 0777
        directory receive the credential, host-id, and lock files.
        """
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # EPERM here means we could not tighten the mode. The stat
        # below still decides, so an already-private directory is usable
        # and an unsecured one is refused before any secret is written.
        with contextlib.suppress(OSError):
            os.chmod(self.directory, 0o700)
        self._verify_dir()

    def _verify_dir(self) -> None:
        """Refuse the directory unless this user owns it at mode 0700.

        Reads call this too: a foreign-owned or group/other-writable
        directory lets another user remove or swap a 0600 file, so the
        file's own mode is not enough to trust what is read from it.
        """
        try:
            info = self.directory.stat()
        except OSError as exc:
            raise ChatGptAuthError(
                f"Credential directory {self.directory} could not be "
                f"checked: {type(exc).__name__}"
            ) from None
        mode = info.st_mode & 0o777
        if info.st_uid != os.getuid() or mode & 0o077:
            raise ChatGptAuthError(
                f"Credential directory {self.directory} is not private "
                f"to this user (owner uid {info.st_uid}, mode {oct(mode)})."
            )

    def _write_private(self, path: Path, text: str) -> None:
        """Atomic write with mode 0600 from the moment the file exists."""
        self._ensure_dir()
        fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=".tmp-")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def _read_private(self, path: Path) -> str | None:
        if not self.directory.exists():
            return None
        self._verify_dir()
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            return None
        if mode & 0o077:
            raise ChatGptAuthError(
                f"{path} is readable by other users (mode "
                f"{oct(mode & 0o777)}). Run: chmod 600 {path}"
            )
        return path.read_text(encoding="utf-8")

    def _read_host_id(self) -> str | None:
        text = self._read_private(self.host_id_path)
        if text is None:
            return None
        stripped = text.strip()
        return stripped or None

    def _publish_exclusive(self, path: Path, text: str) -> bool:
        """Create ``path`` at mode 0600. False if that name already exists.

        The bytes are written to a temp file in the same directory, then
        ``os.link`` publishes the name. Link fails with ``FileExistsError``
        when the name is taken, which is the exclusive-create rule
        (``O_EXCL``): the loser does not replace the winner's file, and
        readers never observe an empty file.
        """
        self._ensure_dir()
        fd, tmp_name = tempfile.mkstemp(dir=self.directory, prefix=".tmp-")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(tmp_name, path)
            except FileExistsError:
                return False
            return True
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)

    def host_id(self) -> str:
        """Stable ``ext_agent_host_id`` for this machine, created once.

        The refresh lock serializes the first create across processes.
        After the lock is held the file is read again, so a process that
        generated its own UUID still returns the value that was persisted.
        """
        existing = self._read_host_id()
        if existing is not None:
            return existing
        with self.refresh_lock():
            existing = self._read_host_id()
            if existing is not None:
                return existing
            value = f"urn:uuid:{uuid.uuid4()}"
            if self._publish_exclusive(self.host_id_path, value + "\n"):
                return value
            existing = self._read_host_id()
            if existing is None:
                raise ChatGptAuthError(
                    f"Host id file {self.host_id_path} could not be read "
                    "after another process created it."
                )
            return existing

    def logout_generation(self) -> str | None:
        """Identify the last logout, even when no credential exists."""
        return self._read_private(self.directory / LOGOUT_GENERATION_FILENAME)

    def cancel_pending_logins(self) -> None:
        """Called under the refresh lock before clearing or revoking tokens."""
        self._write_private(
            self.directory / LOGOUT_GENERATION_FILENAME, uuid.uuid4().hex
        )

    def load(self) -> ChatGptCredential | None:
        text = self._read_private(self.credential_path)
        if text is None:
            return None
        try:
            return ChatGptCredential.from_json(json.loads(text))
        except (ValueError, TypeError) as exc:
            raise ChatGptAuthError(
                f"Credential file {self.credential_path} is unreadable: "
                f"{type(exc).__name__}"
            ) from None

    def save(self, credential: ChatGptCredential) -> None:
        self._write_private(
            self.credential_path,
            json.dumps(credential.to_json(), indent=2, sort_keys=True) + "\n",
        )

    @contextlib.contextmanager
    def refresh_lock(self) -> Iterator[None]:
        """Serialize refreshes across processes (rotating refresh tokens)."""
        import fcntl

        self._ensure_dir()
        fd = os.open(
            self.directory / LOCK_FILENAME, os.O_RDWR | os.O_CREAT, 0o600
        )
        try:
            deadline = current_refresh_deadline.get()
            if deadline is None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                while True:
                    remaining = deadline.remaining()
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(min(0.025, remaining))
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


# --------------------------------------------------------------------------
# Authorization request
# --------------------------------------------------------------------------


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


@dataclasses.dataclass(frozen=True)
class AuthAttempt:
    """Per-attempt secrets. Never reused across attempts."""

    state: str
    nonce: str
    code_verifier: str
    redirect_uri: str

    @property
    def code_challenge(self) -> str:
        digest = hashlib.sha256(self.code_verifier.encode("ascii")).digest()
        return _b64url(digest)


def new_attempt(redirect_uri: str) -> AuthAttempt:
    return AuthAttempt(
        state=secrets.token_urlsafe(32),
        nonce=secrets.token_urlsafe(32),
        code_verifier=_b64url(secrets.token_bytes(48)),
        redirect_uri=redirect_uri,
    )


def build_authorize_url(
    endpoints: OAuthEndpoints,
    attempt: AuthAttempt,
    *,
    ext_agent_host_id: str,
    issued_client_id: str | None = None,
    id_token_hint: str | None = None,
    login_hint: str | None = None,
    request_consent: bool = False,
) -> str:
    """Authorization URL for first registration or reauthorization."""
    params: dict[str, str] = {
        "client_id": issued_client_id or DYNAMIC_CLIENT_ID,
        "ext_agent_host_id": ext_agent_host_id,
        "response_type": "code",
        "redirect_uri": attempt.redirect_uri,
        "scope": " ".join(REQUESTED_SCOPES),
        "resource": RESOURCE,
        "state": attempt.state,
        "nonce": attempt.nonce,
        "code_challenge_method": "S256",
        "code_challenge": attempt.code_challenge,
    }
    if request_consent:
        params["prompt"] = "consent"
    if issued_client_id is None:
        params["agent_name_hint"] = APP_NAME
    else:
        if id_token_hint:
            params["id_token_hint"] = id_token_hint
        if login_hint:
            params["login_hint"] = login_hint
    return (
        endpoints.authorize_url
        + "?"
        + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
    )


def redact_authorize_url(url: str) -> str:
    """Return ``url`` with ``id_token_hint`` removed.

    The hint is the user's ID token. The browser must receive it, but
    the copy printed in the terminal must not. A placeholder such as
    ``redacted`` would be sent to the authorize endpoint if a headless
    user pasted that URL, and the provider can reject it. Dropping the
    parameter leaves a valid request: the issued client ID and
    ``login_hint`` still select the account.
    """
    parts = urllib.parse.urlsplit(url)
    pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    if not any(key == "id_token_hint" for key, _value in pairs):
        return url
    kept = [(key, value) for key, value in pairs if key != "id_token_hint"]
    query = urllib.parse.urlencode(kept, quote_via=urllib.parse.quote)
    return urllib.parse.urlunsplit(parts._replace(query=query))


@dataclasses.dataclass(frozen=True)
class CallbackResult:
    code: str
    client_id: str


def parse_callback(
    query: dict[str, str],
    attempt: AuthAttempt,
    *,
    issued_client_id: str | None,
) -> CallbackResult:
    """Validate the loopback callback and return the code and client ID."""
    state = query.get("state", "")
    if not hmac.compare_digest(state.encode(), attempt.state.encode()):
        raise ChatGptAuthError("Sign-in callback state did not match.")
    if "error" in query:
        raise ChatGptAuthError(
            f"Sign-in was not completed: {_safe_oauth_error(query['error'])}"
        )
    code = query.get("code")
    if not code:
        raise ChatGptAuthError("Sign-in callback had no authorization code.")
    returned = query.get("client_id")
    if issued_client_id is None:
        if not returned or returned == DYNAMIC_CLIENT_ID:
            raise ChatGptAuthError(
                "Registration incomplete: the callback did not include an "
                "issued client_id."
            )
        client_id = returned
    else:
        if returned and returned != issued_client_id:
            raise ChatGptAuthError(
                "Callback client_id differs from the saved registration."
            )
        client_id = issued_client_id
    return CallbackResult(code=code, client_id=client_id)


# --------------------------------------------------------------------------
# Loopback listener
# --------------------------------------------------------------------------


_ACCEPTED_PAGE = (
    b"<html><body><p>llm-nomic sign-in finished. "
    b"You can close this window.</p></body></html>"
)
_IGNORED_PAGE = (
    b"<html><body><p>This page does not match the current "
    b"llm-nomic sign-in. You can close this window.</p></body></html>"
)


def _callback_matches(
    query: dict[str, str], expected_state: str | None
) -> bool:
    """True when ``query`` carries the state for the current attempt."""
    if expected_state is None:
        return False
    return hmac.compare_digest(
        query.get("state", "").encode(), expected_state.encode()
    )


class LoopbackListener:
    """One-shot HTTP listener on 127.0.0.1 for the OAuth redirect.

    A request whose ``state`` does not match the current attempt is
    answered and ignored, so a stale tab or another local client cannot
    end the sign-in.

    A matching callback is stored before the response is written, and
    ``wait`` is woken only after that response is flushed. ``sign_in``
    closes the listener as soon as ``wait`` returns. Waking it earlier
    lets that close reset the browser connection while the completion
    page is still being sent.

    Each accepted socket has a read timeout. The server is one thread,
    so a client that connects and never finishes the headers would
    otherwise block ``serve_forever``, and ``close`` would wait in
    ``shutdown`` for that read. ``close`` also drops accepted sockets
    before asking the server to stop, so a stall cannot outlive the
    call by the whole read timeout.
    """

    def __init__(self, port: int | None = None) -> None:
        self._result: dict[str, str] | None = None
        self._expected_state: str | None = None
        self._event = threading.Event()
        self._accepted: set[socket.socket] = set()
        self._accepted_lock = threading.Lock()
        self._closed = False
        listener = self

        class Handler(http.server.BaseHTTPRequestHandler):
            # StreamRequestHandler.setup applies this to the accepted
            # socket before header parsing.
            timeout = CALLBACK_READ_TIMEOUT_SECONDS

            # N802: BaseHTTPRequestHandler dispatches by method name and
            # calls do_GET for GET. A lowercase alias would never run,
            # and a wrapper the stdlib does not look up cannot replace
            # it. This suppression can go if the listener stops
            # subclassing BaseHTTPRequestHandler.
            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path != CALLBACK_PATH:
                    self.send_error(404)
                    return
                query = dict(urllib.parse.parse_qsl(parsed.query))
                accepted = listener._take_callback(query)
                body = _ACCEPTED_PAGE if accepted else _IGNORED_PAGE
                # ``sign_in`` closes this socket as soon as ``wait``
                # returns. Flush the page first, then wake it. A client
                # that goes away mid-write still wakes ``wait``: the
                # code is already recorded, and leaving it unsignaled
                # would hang the attempt until the callback timeout.
                try:
                    self.send_response(200)
                    self.send_header(
                        "Content-Type", "text/html; charset=utf-8"
                    )
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                finally:
                    if accepted:
                        listener._signal_callback()

            def setup(self) -> None:
                super().setup()
                with listener._accepted_lock:
                    listener._accepted.add(self.connection)

            def handle(self) -> None:
                try:
                    super().handle()
                except OSError:
                    # close() shuts this socket so a stalled header
                    # read cannot keep shutdown() waiting. The client
                    # going away is the same end state.
                    return

            def finish(self) -> None:
                with listener._accepted_lock:
                    listener._accepted.discard(self.connection)
                super().finish()

            def log_message(self, *args: Any) -> None:  # no code in logs
                return

        self.handler_class = Handler
        bind_port = DEFAULT_CALLBACK_PORT if port is None else port
        try:
            self._server = http.server.HTTPServer(
                ("127.0.0.1", bind_port),
                self.handler_class,
            )
        except OSError as exc:
            if port is not None or exc.errno != errno.EADDRINUSE:
                raise ChatGptAuthError(
                    f"Cannot bind callback port {bind_port} "
                    f"on 127.0.0.1 ({exc.strerror}). For an SSH forward, "
                    "use --port N and ssh -L N:127.0.0.1:N."
                ) from None
            # Only the implicit default may fall back when busy.
            self._server = http.server.HTTPServer(
                ("127.0.0.1", 0), self.handler_class
            )
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )
        self._thread.start()

    def expect_state(self, state: str) -> None:
        """Accept only a callback that echoes ``state``."""
        self._expected_state = state

    def _take_callback(self, query: dict[str, str]) -> bool:
        """Record ``query`` when it belongs to this attempt.

        Does not wake ``wait``. The handler does that after the
        response is flushed, so ``close`` cannot drop the page.
        """
        if self._result is not None:
            return False
        if not _callback_matches(query, self._expected_state):
            return False
        self._result = query
        return True

    def _signal_callback(self) -> None:
        """Wake ``wait`` after the callback response has been flushed."""
        self._event.set()

    @property
    def redirect_uri(self) -> str:
        port = self._server.server_address[1]
        return f"http://127.0.0.1:{port}{CALLBACK_PATH}"

    def wait(self, timeout: float) -> dict[str, str]:
        if not self._event.wait(timeout):
            raise ChatGptAuthError(
                f"No sign-in callback within {int(timeout)} seconds."
            )
        assert self._result is not None
        return self._result

    def _has_accepted(self) -> bool:
        """True while a request handler is still using a socket."""
        with self._accepted_lock:
            return bool(self._accepted)

    def _close_accepted(self) -> None:
        """Wake a handler blocked in header parsing."""
        with self._accepted_lock:
            connections = list(self._accepted)
        for conn in connections:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                conn.close()

    def close(self) -> None:
        """Stop the listener. A stalled client cannot hold this call.

        Accepted sockets are closed first, so a handler blocked in
        ``readline`` wakes and ``HTTPServer.shutdown`` can return. If
        that still does not finish (a client accepted after the
        snapshot), the wait is capped at the per-connection read
        timeout instead of blocking until the client goes away.
        """
        if self._closed:
            return
        self._closed = True
        self._close_accepted()
        stopper = threading.Thread(
            target=self._server.shutdown,
            name="chatgpt-oauth-shutdown",
            daemon=True,
        )
        stopper.start()
        stopper.join(CALLBACK_READ_TIMEOUT_SECONDS)
        with contextlib.suppress(OSError):
            self._server.server_close()
        self._thread.join(CALLBACK_READ_TIMEOUT_SECONDS)


# --------------------------------------------------------------------------
# Token endpoint and ID-token validation
# --------------------------------------------------------------------------


def _safe_oauth_error(value: object) -> str:
    known = {
        "access_denied",
        "invalid_request",
        "invalid_client",
        "invalid_scope",
        "unauthorized_client",
        "unsupported_grant_type",
        "invalid_target",
        "server_error",
        "temporarily_unavailable",
        "consent_required",
        "login_required",
    }
    if isinstance(value, str) and (
        value in known or value in TERMINAL_REFRESH_ERRORS
    ):
        return value
    return "unknown_error"


def _token_error(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return "unknown_error"
    error = data.get("error") if isinstance(data, dict) else None
    return _safe_oauth_error(
        error.get("code") if isinstance(error, dict) else error
    )


def _post_token(
    http: httpx.Client,
    endpoints: OAuthEndpoints,
    form: dict[str, str],
    *,
    refresh_client_factory: Callable[[], httpx.AsyncClient] | None = None,
) -> dict[str, Any]:
    try:
        deadline = current_refresh_deadline.get()
        if deadline is not None and form.get("grant_type") == "refresh_token":
            response = deadline.portal.call(
                deadline.post,
                refresh_client_factory or httpx.AsyncClient,
                endpoints.token_url,
                form,
            )
        else:
            response = http.post(
                endpoints.token_url,
                data=form,
                headers={"Accept": "application/json"},
            )
    except httpx.HTTPError as exc:
        if deadline is not None and isinstance(exc, httpx.TimeoutException):
            raise TimeoutError("ChatGPT token request timed out") from None
        raise TransientAuthError(
            f"Token endpoint unreachable: {type(exc).__name__}"
        ) from None
    if response.status_code >= 500 or response.status_code == 429:
        raise TransientAuthError(
            f"Token endpoint returned HTTP {response.status_code}."
        )
    if response.status_code != 200:
        code = _token_error(response)
        # These codes mean the refresh token is dead. An authorization
        # code that is rejected is not a refresh failure: the caller
        # still has the issued client ID from the callback and must
        # keep it for the next attempt.
        if (
            form.get("grant_type") == "refresh_token"
            and code in TERMINAL_REFRESH_ERRORS
        ):
            raise ReauthRequired(
                f"Token endpoint refused the grant ({code}). "
                "Run the login command again."
            )
        raise ChatGptAuthError(
            f"Token endpoint returned HTTP {response.status_code} "
            f"({code})."
        )
    try:
        data = response.json()
    except ValueError:
        raise ChatGptAuthError("Token response was not valid JSON.") from None
    if not isinstance(data, dict) or not data.get("access_token"):
        raise ChatGptAuthError("Token response had no access_token.")
    return data


def _get_json(http: httpx.Client, url: str, what: str) -> Any:
    """GET JSON. Network errors, HTTP 429, HTTP 5xx, and bad bodies.

    HTTP 429 is a rate limit, not a refusal of the saved refresh token.
    Sign-out discovers the revocation endpoint through here. A 429 or
    5xx enters the same bounded retry path as revocation itself.
    Any other HTTP status is a plain auth error.
    """
    try:
        response = http.get(url, headers={"Accept": "application/json"})
    except httpx.HTTPError as exc:
        raise TransientAuthError(
            f"{what} unreachable: {type(exc).__name__}"
        ) from None
    if response.status_code >= 500 or response.status_code == 429:
        raise TransientAuthError(
            f"{what} returned HTTP {response.status_code}."
        )
    if response.status_code != 200:
        raise ChatGptAuthError(f"{what} returned HTTP {response.status_code}.")
    try:
        return response.json()
    except ValueError:
        raise TransientAuthError(f"{what} was not valid JSON.") from None


class IdTokenValidator:
    """Checks signature (published JWKS), issuer, audience, expiry, nonce."""

    def __init__(self, http: httpx.Client, endpoints: OAuthEndpoints) -> None:
        self._http = http
        self._endpoints = endpoints
        self._jwks: jwt.PyJWKSet | None = None

    def _discovery(self) -> dict[str, Any]:
        data = _get_json(
            self._http,
            self._endpoints.discovery_url,
            "OpenID configuration",
        )
        if not isinstance(data, dict):
            raise ChatGptAuthError("OpenID configuration is not an object.")
        return data

    def _key_set(self) -> jwt.PyJWKSet:
        if self._jwks is None:
            jwks_uri = self._discovery().get("jwks_uri")
            if not isinstance(jwks_uri, str):
                raise ChatGptAuthError("OpenID configuration has no jwks_uri.")
            data = _get_json(self._http, jwks_uri, "JWKS")
            if not isinstance(data, dict) or not isinstance(
                data.get("keys"), list
            ):
                raise ChatGptAuthError("JWKS has no key list.")
            self._jwks = jwt.PyJWKSet.from_dict(data)
        return self._jwks

    def revocation_endpoint(self) -> str | None:
        value = self._discovery().get("revocation_endpoint")
        return value if isinstance(value, str) else None

    def validate(
        self, id_token: str, *, client_id: str, nonce: str
    ) -> dict[str, Any]:
        try:
            header = jwt.get_unverified_header(id_token)
            kid = header.get("kid")
            keys = [
                k
                for k in self._key_set().keys
                if kid is None or k.key_id == kid
            ]
            if not keys:
                raise ChatGptAuthError("ID token key is not in the JWKS.")
            claims = jwt.decode(
                id_token,
                key=keys[0].key,
                algorithms=["RS256"],
                audience=client_id,
                issuer=self._endpoints.issuer,
                leeway=ID_TOKEN_LEEWAY_SECONDS,
                options={"require": ["exp", "iat", "iss", "aud", "sub"]},
            )
        except jwt.PyJWTError as exc:
            raise ChatGptAuthError(
                f"ID token failed validation: {type(exc).__name__}"
            ) from None
        if not hmac.compare_digest(
            str(claims.get("nonce", "")).encode(), nonce.encode()
        ):
            raise ChatGptAuthError("ID token nonce did not match.")
        return dict(claims)


def _scopes(token_data: dict[str, Any], fallback: list[str]) -> list[str]:
    if "scope" not in token_data:
        return list(fallback)
    scope = token_data["scope"]
    return sorted(scope.split()) if isinstance(scope, str) else []


def _expiry(token_data: dict[str, Any], now: float) -> tuple[int, float]:
    try:
        expires_in = int(token_data.get("expires_in", 3600))
    except (TypeError, ValueError):
        expires_in = 3600
    return expires_in, now + expires_in


def _earliest(token_data: dict[str, Any]) -> float | None:
    value = token_data.get("earliest_refresh_at")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


# --------------------------------------------------------------------------
# Sign-in, refresh, sign-out
# --------------------------------------------------------------------------


# Shown when sign-in would replace a revocation-pending record. The
# refresh token in that file is the only handle left for sign-out.
_PENDING_SIGN_IN_REFUSAL = (
    "Saved sign-in is pending revocation. Run sign-out before "
    "signing in again."
)


def _refuse_pending_sign_in(credential: ChatGptCredential | None) -> None:
    """Refuse to replace a refresh token sign-out still has to revoke."""
    if credential is not None and credential.revocation_pending:
        raise ChatGptAuthError(_PENDING_SIGN_IN_REFUSAL)


def _check_login_snapshot(
    previous: ChatGptCredential | None, current: ChatGptCredential | None
) -> None:
    """Reject a concurrent logout or login while allowing refresh rotation.

    Each login verifies its own nonce-bound ID token. Rotation preserves
    that token and logout clears it.
    """
    _refuse_pending_sign_in(current)
    if previous is None and current is not None:
        raise ChatGptAuthError(
            "Another sign-in changed the saved registration. Run login again."
        )
    if previous is not None and (
        current is None
        or (current.client_id, current.id_token)
        != (previous.client_id, previous.id_token)
    ):
        raise ChatGptAuthError(
            "Saved sign-in changed during login. Run login again."
        )


def sign_in(
    store: CredentialStore,
    *,
    endpoints: OAuthEndpoints = PRODUCTION_ENDPOINTS,
    http: httpx.Client | None = None,
    open_browser: Callable[[str], Any] | None = None,
    port: int | None = None,
    timeout_seconds: float = 300.0,
    request_consent: bool = False,
    notify: Callable[[str], None] = print,
    listener_factory: Callable[[int], Any] | None = None,
) -> ChatGptCredential:
    """Run the browser sign-in once and save the credential file.

    Registers a new client on the first run. Later runs reuse the saved
    issued client ID, host ID and ID-token hint, and refuse to replace
    the saved account with a different one.

    The browser receives the real authorize URL, including
    ``id_token_hint`` on a returning sign-in. ``notify`` receives that
    URL with ``id_token_hint`` removed, so a pasted terminal URL stays
    valid. If the first sign-in fails after the callback returned an
    issued client ID and before a credential could be validated, that
    ID is saved with an empty subject and no tokens. A valid ID token
    that omits plan usage is saved with the identity and tokens, and
    plan usage stays disabled.

    A record with ``revocation_pending`` is refused before the browser
    opens. That file is the only copy of a refresh token sign-out has
    not revoked. Replacing it, including from the plan-disabled save,
    would drop that token. The message tells the user to run sign-out
    first.
    """
    owns_http = http is None
    client = http or httpx.Client(timeout=30.0)
    if open_browser is None:
        import webbrowser

        open_browser = webbrowser.open
    try:
        # Read the marker first. A logout between these reads or later
        # changes it, so the locked write refuses this pending flow.
        generation = store.logout_generation()
        previous = store.load()
        _refuse_pending_sign_in(previous)
        issued = previous.client_id if previous else None
        listener = (
            LoopbackListener(port)
            if listener_factory is None
            else listener_factory(
                DEFAULT_CALLBACK_PORT if port is None else port
            )
        )
        try:
            host_id = store.host_id()
            attempt = new_attempt(listener.redirect_uri)
            expect_state = getattr(listener, "expect_state", None)
            if expect_state is not None:
                expect_state(attempt.state)
            url = build_authorize_url(
                endpoints,
                attempt,
                ext_agent_host_id=host_id,
                issued_client_id=issued,
                id_token_hint=previous.id_token if previous else None,
                login_hint=previous.email if previous else None,
                request_consent=request_consent,
            )
            notify(
                "Opening your browser for Sign in with ChatGPT. If it does "
                "not open, paste this URL into a browser on this computer:"
            )
            notify(redact_authorize_url(url))
            open_browser(url)
            query = listener.wait(timeout_seconds)
        finally:
            listener.close()
        result = parse_callback(query, attempt, issued_client_id=issued)
        unclaimed_refresh: str | None = None
        try:
            token_data = _post_token(
                client,
                endpoints,
                {
                    "grant_type": "authorization_code",
                    "client_id": result.client_id,
                    "code": result.code,
                    "code_verifier": attempt.code_verifier,
                    "redirect_uri": attempt.redirect_uri,
                    "resource": RESOURCE,
                },
            )
            refresh = token_data.get("refresh_token")
            if isinstance(refresh, str) and refresh:
                unclaimed_refresh = refresh
            id_token = token_data.get("id_token")
            if not isinstance(id_token, str):
                raise ChatGptAuthError("Token response had no id_token.")
            claims = IdTokenValidator(client, endpoints).validate(
                id_token, client_id=result.client_id, nonce=attempt.nonce
            )
            if (
                previous is not None
                and previous.subject
                and claims["sub"] != previous.subject
            ):
                raise ChatGptAuthError(
                    "Signed in as a different ChatGPT account than the "
                    "saved registration. Use a different config directory "
                    "for it."
                )
            # SIWC requires plan permission from the token response. A
            # requested scope or a browser callback is not proof of consent.
            scopes = _scopes(token_data, [])
            now = _utc_now()
            expires_in, expires_at = _expiry(token_data, now)
            email = claims.get("email")
            credential = ChatGptCredential(
                client_id=result.client_id,
                ext_agent_host_id=host_id,
                issuer=endpoints.issuer,
                subject=str(claims["sub"]),
                email=email if isinstance(email, str) else None,
                id_token=id_token,
                access_token=str(token_data["access_token"]),
                refresh_token=token_data.get("refresh_token"),
                token_type=str(token_data.get("token_type") or "Bearer"),
                expires_in=expires_in,
                expires_at=expires_at,
                scopes=scopes,
                saved_at=_iso(now),
                earliest_refresh_at=_earliest(token_data),
            )
            _save_sign_in(store, credential, previous, generation)
            unclaimed_refresh = None
            if not credential.has_plan_usage():
                raise ChatGptAuthError(
                    f"ChatGPT plan usage was not granted ({PLAN_USAGE_SCOPE} "
                    "missing). Run login --enable-plan to request consent."
                )
            return credential
        except ChatGptAuthError:
            # A first registration that dies after the callback, and
            # before a credential was saved, still has an issued client
            # ID. Save it so the retry does not call
            # dynamic_agent_client again. A plan-disabled sign-in is
            # already stored by then, and so is a session another
            # process saved; neither is replaced.
            if previous is None:
                with store.refresh_lock():
                    if (
                        store.logout_generation() == generation
                        and store.load() is None
                    ):
                        _remember_issued_client(
                            store,
                            client_id=result.client_id,
                            host_id=host_id,
                            issuer=endpoints.issuer,
                        )
            raise
        finally:
            if unclaimed_refresh and (
                previous is None or previous.refresh_token != unclaimed_refresh
            ):
                # A token from a rejected exchange must never replace the
                # selected session, including when the browser race was lost.
                selected = store.load()
                shares_registration = previous is not None or (
                    selected is not None
                    and selected.refresh_token
                    and selected.client_id == result.client_id
                )
                revoked = False
                if not shares_registration:
                    try:
                        revoked = _revoke_refresh_token(
                            client,
                            endpoints,
                            result.client_id,
                            unclaimed_refresh,
                        )
                    except (ChatGptAuthError, httpx.HTTPError):
                        pass
                if not revoked:
                    notify(
                        "Remote revocation of the discarded sign-in was "
                        "unconfirmed. Disconnect that app in ChatGPT Settings."
                    )
    finally:
        if owns_http:
            client.close()


def _save_sign_in(
    store: CredentialStore,
    credential: ChatGptCredential,
    previous: ChatGptCredential | None,
    generation: str | None,
) -> None:
    """Commit only against the registration this browser flow started with."""
    with store.refresh_lock():
        if store.logout_generation() != generation:
            raise ChatGptAuthError(
                "Saved sign-in changed during login (logout). Run login again."
            )
        _check_login_snapshot(previous, store.load())
        store.save(credential)


def refresh_credential(
    store: CredentialStore,
    stale_access_token: str | None,
    *,
    endpoints: OAuthEndpoints = PRODUCTION_ENDPOINTS,
    http: httpx.Client,
    refresh_client_factory: Callable[[], httpx.AsyncClient] | None = None,
) -> ChatGptCredential:
    """Refresh under the cross-process lock and save the rotated tokens.

    If another process already refreshed (the saved access token differs
    from ``stale_access_token``), its result is used instead of spending
    the rotated refresh token twice.
    """
    with store.refresh_lock():
        current = store.load()
        if current is None:
            raise ReauthRequired("No saved ChatGPT sign-in. Run login first.")
        if current.revocation_pending:
            # Outside the terminal-refresh handler below: that path
            # deletes the refresh token, and sign-out still needs it.
            raise ReauthRequired(
                "Saved sign-in is pending revocation. Run sign-out again."
            )
        if not current.has_plan_usage():
            raise ReauthRequired(
                "Saved sign-in lacks plan usage; sign in again."
            )
        if (
            current.access_token
            and current.access_token != stale_access_token
            and current.expires_at - REFRESH_MARGIN_SECONDS > _utc_now()
        ):
            return current
        if not current.refresh_token:
            raise ReauthRequired("Saved sign-in has no refresh token.")
        try:
            token_data = _post_token(
                http,
                endpoints,
                {
                    "grant_type": "refresh_token",
                    "client_id": current.client_id,
                    "refresh_token": current.refresh_token,
                    "resource": RESOURCE,
                },
                refresh_client_factory=refresh_client_factory,
            )
        except ReauthRequired:
            current.access_token = None
            current.refresh_token = None
            store.save(current)
            raise
        now = _utc_now()
        expires_in, expires_at = _expiry(token_data, now)
        new_refresh = token_data.get("refresh_token")
        if not isinstance(new_refresh, str) or not new_refresh:
            logger.warning("Refresh response had no replacement refresh token")
            new_refresh = current.refresh_token
        updated = dataclasses.replace(
            current,
            access_token=str(token_data["access_token"]),
            refresh_token=new_refresh,
            expires_in=expires_in,
            expires_at=expires_at,
            scopes=_scopes(token_data, current.scopes),
            saved_at=_iso(now),
            earliest_refresh_at=_earliest(token_data),
        )
        store.save(updated)
        return updated


def _remember_issued_client(
    store: CredentialStore,
    *,
    client_id: str,
    host_id: str,
    issuer: str,
) -> None:
    """Save the issued client when a first sign-in fails after the callback.

    Covers a refused code exchange and an ID-token validation failure.
    A valid ID token that lacks plan usage is saved by
    ``_save_sign_in`` instead, tokens included. The next
    sign-in must reuse this client instead of registering again with
    ``dynamic_agent_client``. No account is verified yet, so ``subject``
    is empty and no tokens are stored.
    """
    now = _utc_now()
    store.save(
        ChatGptCredential(
            client_id=client_id,
            ext_agent_host_id=host_id,
            issuer=issuer,
            subject="",
            email=None,
            id_token=None,
            access_token=None,
            refresh_token=None,
            token_type="Bearer",
            expires_in=0,
            expires_at=0.0,
            scopes=[],
            saved_at=_iso(now),
        )
    )


def _wait_backoff(
    delay: float,
    *,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> None:
    """Pause between revocation attempts.

    The deadline comes from ``clock``. ``sleep`` is called once with the
    time still left, so a test can record the delay and advance the
    clock instead of waiting on wall time.
    """
    remaining = clock() + delay - clock()
    if remaining > 0:
        sleep(remaining)


def _revoke_refresh_token(
    http: httpx.Client,
    endpoints: OAuthEndpoints,
    client_id: str,
    refresh: str,
) -> bool:
    """POST the refresh token to the discovered revocation endpoint.

    True when the server returns HTTP 200. False when discovery has no
    endpoint or the server returns a non-transient status (HTTP 4xx
    other than 429). A network failure, HTTP 429, or HTTP 5xx raises
    ``TransientAuthError`` so the caller can retry. A 429 is a rate
    limit, not a refusal of this refresh token.
    """
    endpoint = IdTokenValidator(http, endpoints).revocation_endpoint()
    if not endpoint:
        return False
    try:
        response = http.post(
            endpoint,
            data={
                "token": refresh,
                "token_type_hint": "refresh_token",
                "client_id": client_id,
            },
        )
    except httpx.HTTPError as exc:
        raise TransientAuthError(
            f"Revocation endpoint unreachable: {type(exc).__name__}"
        ) from None
    if response.status_code >= 500 or response.status_code == 429:
        raise TransientAuthError(
            f"Revocation endpoint returned HTTP {response.status_code}."
        )
    return response.status_code == 200


def sign_out(
    store: CredentialStore,
    *,
    endpoints: OAuthEndpoints = PRODUCTION_ENDPOINTS,
    http: httpx.Client,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Revoke the refresh token, then clear tokens. True if revoked.

    Load, revocation, and the local clear share the refresh lock so a
    refresh in another process cannot rotate the token while sign-out
    is retrying. Access, refresh, and ID tokens are cleared after
    revocation is confirmed or the server refuses it with a
    non-transient status. The issued client ID, host ID, and account
    mapping (subject and email) stay.

    A network failure, HTTP 429, or HTTP 5xx from revocation or from
    discovery is retried with bounded backoff while the refresh token
    is still in the credential file.
    Local tokens are cleared after the last attempt, regardless of the
    remote result. An interrupted process leaves a disabled pending
    record that the next logout can finish. False means local sign-out
    finished but remote revocation was unconfirmed.
    """
    with store.refresh_lock():
        store.cancel_pending_logins()
        current = store.load()
        if current is None:
            return True
        revoked = current.refresh_token is None
        if current.refresh_token:
            delay = REVOKE_BACKOFF_INITIAL_SECONDS
            # Disable local use before the first network operation. If the
            # process is interrupted, the next logout can resume revocation.
            current.access_token = None
            current.id_token = None
            current.revocation_pending = True
            store.save(current)
            for attempt in range(REVOKE_MAX_ATTEMPTS):
                try:
                    revoked = _revoke_refresh_token(
                        http,
                        endpoints,
                        current.client_id,
                        current.refresh_token,
                    )
                    break
                except TransientAuthError:
                    if attempt + 1 == REVOKE_MAX_ATTEMPTS:
                        revoked = False
                        break
                    _wait_backoff(delay, sleep=sleep, clock=clock)
                    delay = min(delay * 2, REVOKE_BACKOFF_MAX_SECONDS)
                except ChatGptAuthError:
                    revoked = False
                    break
        current.access_token = None
        current.refresh_token = None
        current.id_token = None
        current.revocation_pending = False
        store.save(current)
        return revoked


class ChatGptTokenProvider:
    """Hands out a valid access token and refreshes it when needed.

    This is the object the ChatGPT-plan API client calls. ``access_token``
    refreshes near expiry; ``force_refresh`` is used after an HTTP 401.
    """

    def __init__(
        self,
        store: CredentialStore,
        *,
        endpoints: OAuthEndpoints = PRODUCTION_ENDPOINTS,
        http: httpx.Client | None = None,
        refresh_client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        self._store = store
        self._endpoints = endpoints
        self._refresh_client_factory = refresh_client_factory
        self._http = http or httpx.Client(timeout=30.0)

    def _current(self) -> ChatGptCredential:
        """Load the saved sign-in on every call.

        The store is the source of truth. A ``sign_out`` in this process
        or another one clears the saved tokens, and an in-memory copy
        would keep handing out the old access token until it expired.
        A revocation-pending record still has a refresh token; it must
        not be used or refreshed. Reading a small 0600 file per request
        is cheap next to the request itself.
        """
        loaded = self._store.load()
        if loaded is not None and loaded.revocation_pending:
            raise ReauthRequired(
                "Saved sign-in is pending revocation. Run sign-out again."
            )
        if loaded is None or not loaded.access_token:
            raise ReauthRequired(
                "No usable ChatGPT sign-in. Run the login command first."
            )
        return self._require_plan_usage(loaded)

    @staticmethod
    def _require_plan_usage(
        credential: ChatGptCredential,
    ) -> ChatGptCredential:
        if not credential.has_plan_usage():
            raise ReauthRequired(
                f"Saved sign-in lacks {PLAN_USAGE_SCOPE}; sign in again."
            )
        return credential

    def access_token(self) -> str:
        # Reads observe an atomic snapshot. All refreshes, including
        # threads in this process, serialize using the store's file lock.
        credential = self._current()
        now = _utc_now()
        near_expiry = credential.expires_at - REFRESH_MARGIN_SECONDS <= now
        too_early = (
            credential.earliest_refresh_at is not None
            and now < credential.earliest_refresh_at
            and credential.expires_at > now
        )
        if near_expiry and not too_early:
            credential = self._refresh(credential.access_token)
        assert credential.access_token is not None
        return credential.access_token

    def force_refresh(self, rejected_token: str) -> str:
        credential = self._refresh(rejected_token)
        assert credential.access_token is not None
        return credential.access_token

    def _refresh(self, stale: str | None) -> ChatGptCredential:
        """Refresh, then re-check plan usage on the refreshed grant.

        A refresh may return a reduced ``scope`` (for example after the
        user turns plan usage off). That token cannot be used for
        inference, so it is refused as needing a new sign-in instead of
        being sent and rejected.
        """
        refreshed = refresh_credential(
            self._store,
            stale,
            endpoints=self._endpoints,
            http=self._http,
            refresh_client_factory=self._refresh_client_factory,
        )
        if refreshed.expires_at <= _utc_now():
            raise TransientAuthError("The refreshed access token has expired.")
        return self._require_plan_usage(refreshed)
