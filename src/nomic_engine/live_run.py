"""Bounded games that spend a ChatGPT plan and no API key.

Sign in with ChatGPT (kept, currently blocked for this workspace):

    python -m src.nomic_engine.live_run openai-chatgpt-plan login
    python -m src.nomic_engine.live_run openai-chatgpt-plan --dry-run
    python -m src.nomic_engine.live_run openai-chatgpt-plan

Codex CLI (the current route; login is manual and is not spawned here):

    CODEX_HOME=~/.config/llm-nomic/codex-home codex login
    python -m src.nomic_engine.live_run openai-codex-cli --dry-run
    python -m src.nomic_engine.live_run openai-codex-cli

``--dry-run`` prints the plan and does not start a game or a CLI.
See docs/LIVE_RUN.md.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import shlex
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml

from .data_models import JudgeType, ModelDefinition, PlayerConfig, UsageBudget
from .game_creator import create_game_files, load_initial_rules
from .llm import chatgpt_oauth as oauth
from .llm.api_clients import (
    clear_chatgpt_plan_token_provider,
    clear_codex_cli_client_factory,
    register_chatgpt_plan_token_provider,
    register_codex_cli_client_factory,
)
from .llm.chatgpt_plan_client import PROVIDER
from .llm.codex_cli_adapter import (
    ISOLATION_OVERRIDES,
    CodexCliError,
    CodexCliSettings,
    reject_pinning_execution_policy,
    require_codex_home,
)
from .llm.codex_cli_adapter import PROVIDER as CODEX_PROVIDER
from .llm.codex_cli_client import CodexCliApiClient
from .usage_budget import LlmCallOptions
from .utils.loaders import load_model_library

MODEL_ID = "chatgpt-plan"
CODEX_MODEL_ID = "codex-cli"
PLAYER_NAMES = ("Ada", "Grace")
EXIT_REFUSED = 2
MODELS_URL = "https://api.openai.com/v1/models"
ACTIONS = ("run", "login", "logout", "status", "models")


@dataclass(frozen=True)
class LiveRunPlan:
    """Everything a live run will do, decided before anything starts."""

    config_dir: Path
    games_dir: Path
    model: ModelDefinition
    turns: int
    max_calls: int
    max_tokens: int | None
    max_wall_seconds: float
    call_timeout_seconds: float
    target_score: int

    @property
    def budget(self) -> UsageBudget:
        return UsageBudget(
            max_calls_per_game=self.max_calls,
            max_total_tokens_per_game=self.max_tokens,
            max_wall_seconds=self.max_wall_seconds,
            per_call_timeout_seconds=self.call_timeout_seconds,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.nomic_engine.live_run",
        description=(
            "Bounded game on a ChatGPT plan. openai-chatgpt-plan uses "
            "Sign in with ChatGPT. openai-codex-cli runs `codex exec`."
        ),
    )
    parser.add_argument(
        "provider", choices=["openai-chatgpt-plan", "openai-codex-cli"]
    )
    parser.add_argument("action", nargs="?", default="run", choices=ACTIONS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--enable-plan",
        action="store_true",
        help="On login, explicitly request consent for ChatGPT plan usage.",
    )
    parser.add_argument(
        "--config-dir",
        default=None,
        help=(
            "Credential directory (default $LLM_NOMIC_CONFIG_DIR or "
            "~/.config/llm-nomic). Must be outside the repository."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=(
            f"Callback port for login (default {oauth.DEFAULT_CALLBACK_PORT}"
            ", with a free port used if it is busy). Passing --port makes "
            "the port strict: login refuses at once if it is busy, so an "
            "SSH forward of that port cannot silently miss the callback."
        ),
    )
    parser.add_argument("--games-dir", default="games")
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--max-calls", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=200_000)
    parser.add_argument(
        "--allow-missing-usage",
        action="store_true",
        help="Drop the token cap; only call and time caps then apply.",
    )
    parser.add_argument("--max-wall-seconds", type=float, default=1200.0)
    parser.add_argument("--call-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--target-score", type=int, default=100)
    parser.add_argument(
        "--codex-home",
        default=None,
        help=(
            "Dedicated CODEX_HOME for openai-codex-cli "
            "(default $LLM_NOMIC_CODEX_HOME or "
            "~/.config/llm-nomic/codex-home). Not ~/.codex."
        ),
    )
    parser.add_argument(
        "--codex-executable",
        default=None,
        help="Codex CLI executable (default: codex on PATH).",
    )
    return parser


def _store(args: argparse.Namespace) -> oauth.CredentialStore:
    return oauth.CredentialStore(args.config_dir)


def _library_model(
    model_id: str = MODEL_ID, provider: str = PROVIDER
) -> ModelDefinition | str:
    for model in load_model_library().models:
        if model.id == model_id:
            if model.provider != provider:
                return f"models.yml entry {model_id} must use {provider}"
            return model
    return f"config/models.yml has no '{model_id}' entry"


def resolve_plan(
    args: argparse.Namespace, store: oauth.CredentialStore
) -> LiveRunPlan | str:
    for name in ("turns", "max_calls", "max_tokens", "target_score"):
        if getattr(args, name) <= 0:
            return f"--{name.replace('_', '-')} must be positive"
    if not all(
        math.isfinite(t) and t > 0
        for t in (args.max_wall_seconds, args.call_timeout_seconds)
    ):
        return "time limits must be finite and positive"
    model = _library_model()
    if isinstance(model, str):
        return model
    return LiveRunPlan(
        config_dir=store.directory,
        games_dir=Path(args.games_dir),
        model=model,
        turns=args.turns,
        max_calls=args.max_calls,
        max_tokens=None if args.allow_missing_usage else args.max_tokens,
        max_wall_seconds=args.max_wall_seconds,
        call_timeout_seconds=args.call_timeout_seconds,
        target_score=args.target_score,
    )


def _sign_in_problem(cred: oauth.ChatGptCredential | None) -> str | None:
    if cred is not None and cred.revocation_pending:
        return "Sign-out is pending. Run logout again."
    if cred is None or not cred.access_token:
        return "Not signed in. Run login."
    if not cred.has_plan_usage():
        return "ChatGPT plan usage is disabled. Run login --enable-plan."
    if (
        not cred.refresh_token
        and cred.expires_at <= time.time() + oauth.REFRESH_MARGIN_SECONDS
    ):
        return "Sign-in needs renewal. Run login."
    return None


def describe(plan: LiveRunPlan, cred: oauth.ChatGptCredential | None) -> str:
    tokens = plan.max_tokens if plan.max_tokens is not None else "NONE"
    who = f"yes ({cred.email or cred.subject})" if cred else "NO"
    lines = [
        "Live run plan (ChatGPT plan via Sign in with ChatGPT, no API key)",
        f"  players        : {', '.join(PLAYER_NAMES)} + LLM judge, all "
        f"'{MODEL_ID}' -> model '{plan.model.api_model_id}'",
        "  endpoint       : POST https://api.openai.com/v1/responses "
        "(store=false, stream=true)",
        f"  turns          : {plan.turns}",
        f"  max calls      : {plan.max_calls} (retries count)",
        f"  max tokens     : {tokens} (unknown usage stops the next call)",
        f"  max wall time  : {plan.max_wall_seconds:.0f}s",
        f"  per-call limit : {plan.call_timeout_seconds:.0f}s",
        f"  credentials    : {plan.config_dir / oauth.CREDENTIAL_FILENAME}",
        f"  signed in      : {who}",
        f"  game directory : {plan.games_dir}/live-<timestamp>[-N] "
        "(a new directory; an existing one is never reused)",
        "  billing        : ChatGPT plan; workspace credits may apply "
        "under your workspace settings. Check before running.",
    ]
    return "\n".join(lines)


MAX_DIR_ATTEMPTS = 100


def reserve_game_dir(games_dir: Path, stamp: str) -> Path:
    """Create a new, empty ``live-<stamp>`` directory and return it.

    ``mkdir`` without ``exist_ok`` is atomic, so two runs that start in
    the same second cannot share a directory: the second gets
    ``live-<stamp>-2``. ``create_game_files`` would otherwise rewrite the
    first run's config, state and rules in place.
    """
    games_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, MAX_DIR_ATTEMPTS + 1):
        suffix = "" if attempt == 1 else f"-{attempt}"
        candidate = games_dir / f"live-{stamp}{suffix}"
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError(
        f"Could not reserve a new live game directory under {games_dir} "
        f"after {MAX_DIR_ATTEMPTS} attempts"
    )


def create_live_game(plan: LiveRunPlan, *, model_id: str = MODEL_ID) -> Path:
    """Create a bounded two-player game in a new directory under games/."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    game_dir = reserve_game_dir(plan.games_dir, stamp)
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(name=name, model_id=model_id, personality="none")
            for name in PLAYER_NAMES
        ],
        initial_rules=load_initial_rules(),
        judge_type=JudgeType.LLM,
        judge_model=plan.model,
        target_score=plan.target_score,
    )
    config_path = game_dir / "config.yml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["budget"] = plan.budget.model_dump(mode="json")
    config["tuning"] = {
        "max_propose_retries": 2,
        "max_discuss_retries": 2,
        "max_revise_retries": 2,
        "max_vote_retries": 2,
        "max_judge_veto_retries": 2,
        "max_judge_score_retries": 2,
        "max_judge_maintain_state_retries": 2,
    }
    config["withdrawal_policy"] = "forfeit"
    config["max_withdrawal_retries"] = 0
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), "utf-8")
    return game_dir


def _login(args: argparse.Namespace, store: oauth.CredentialStore) -> int:
    if args.port is not None and not 1 <= args.port <= 65535:
        print("refused: --port must be between 1 and 65535", file=sys.stderr)
        return EXIT_REFUSED
    cred = oauth.sign_in(
        store, port=args.port, request_consent=args.enable_plan
    )
    print(
        f"Signed in as {cred.email or cred.subject}; plan usage granted. "
        f"Credentials saved to {store.credential_path} (mode 0600)."
    )
    return 0


def _logout(store: oauth.CredentialStore) -> int:
    with httpx.Client(timeout=30.0) as http:
        revoked = oauth.sign_out(store, http=http)
    print(
        "Signed out; tokens cleared."
        if revoked
        else "Tokens cleared locally; remote revocation was NOT confirmed. "
        "Disconnect llm-nomic in ChatGPT Settings to be sure."
    )
    return 0


def _status(store: oauth.CredentialStore) -> int:
    cred = store.load()
    problem = _sign_in_problem(cred)
    if problem or cred is None:
        print(f"{problem} ({store.credential_path})")
        return EXIT_REFUSED
    expires = time.strftime(
        "%Y-%m-%d %H:%M %Z", time.localtime(cred.expires_at)
    )
    print(
        f"Signed in as {cred.email or cred.subject}; access token expires "
        f"{expires}. Scopes: "
        f"{' '.join(cred.scopes)}"
    )
    return 0


def _models(store: oauth.CredentialStore) -> int:
    """List the account's model slugs (no inference, no plan usage)."""
    with httpx.Client(timeout=30.0) as http:
        provider = oauth.ChatGptTokenProvider(store, http=http)
        token = provider.access_token()
        response = http.get(
            MODELS_URL, headers={"Authorization": f"Bearer {token}"}
        )
        if response.status_code == 401:
            token = provider.force_refresh(token)
            response = http.get(
                MODELS_URL, headers={"Authorization": f"Bearer {token}"}
            )
    if response.status_code != 200:
        print(
            f"Model list failed: HTTP {response.status_code}", file=sys.stderr
        )
        return 1
    try:
        data = response.json()
    except ValueError:
        print("Model list failed: the reply was not JSON", file=sys.stderr)
        return 1
    if not isinstance(data, dict):
        print("Model list failed: unexpected reply shape", file=sys.stderr)
        return 1
    entries = data.get("models", data.get("data"))
    if not isinstance(entries, list):
        print("Model list failed: missing model array", file=sys.stderr)
        return 1
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        visibility = entry.get(
            "visibility", None if "models" in data else "list"
        )
        if visibility != "list":
            continue
        slug = entry.get("slug") or entry.get("id")
        if isinstance(slug, str) and slug:
            print(f"{slug}\t{entry.get('display_name', '')}")
    return 0


def default_codex_home() -> Path:
    """Dedicated login directory. Never the default ``~/.codex``."""
    override = os.environ.get("LLM_NOMIC_CODEX_HOME")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "llm-nomic" / "codex-home"


@dataclass(frozen=True)
class CodexLivePlan:
    """A Codex CLI game decided before any process is spawned."""

    codex_home: Path
    executable: str
    games_dir: Path
    model: ModelDefinition
    turns: int
    max_calls: int
    max_tokens: int | None
    max_wall_seconds: float
    call_timeout_seconds: float
    target_score: int

    @property
    def budget(self) -> UsageBudget:
        return UsageBudget(
            max_calls_per_game=self.max_calls,
            max_total_tokens_per_game=self.max_tokens,
            max_wall_seconds=self.max_wall_seconds,
            per_call_timeout_seconds=self.call_timeout_seconds,
        )


def _codex_limits(args: argparse.Namespace) -> str | None:
    for name in ("turns", "max_calls", "max_tokens", "target_score"):
        if getattr(args, name) <= 0:
            return f"--{name.replace('_', '-')} must be positive"
    if not all(
        math.isfinite(t) and t > 0
        for t in (args.max_wall_seconds, args.call_timeout_seconds)
    ):
        return "time limits must be finite and positive"
    return None


def codex_login_commands(home: Path) -> str:
    """Manual commands. llm-nomic does not run ``codex login`` itself.

    Paths are shell-quoted. A home containing a space or ``;`` is one
    argument, not a second command.
    """
    quoted = shlex.quote(str(home))
    dry = "python -m src.nomic_engine.live_run openai-codex-cli"
    return "\n".join(
        [
            "Codex login is manual. Run it on the VM, not on a desktop:",
            f"  mkdir -p {quoted}",
            f"  CODEX_HOME={quoted} codex login",
            "Choose the ChatGPT account. Do not pass an API key.",
            "Then, from the repository root:",
            f"  {dry} --codex-home {quoted} --dry-run",
            f"  {dry} --codex-home {quoted}",
        ]
    )


def describe_codex(plan: CodexLivePlan) -> str:
    """Printable plan. Does not read the login directory's files."""
    tokens = plan.max_tokens if plan.max_tokens is not None else "NONE"
    if plan.codex_home.is_dir():
        home_state = "present; contents not read"
    else:
        home_state = "MISSING"
    overrides = " ".join(f"-c {item}" for item in ISOLATION_OVERRIDES)
    lines = [
        "Live run plan (Codex CLI via `codex exec`, no API key)",
        f"  players        : {', '.join(PLAYER_NAMES)} + LLM judge, "
        f"all '{CODEX_MODEL_ID}' -> model '{plan.model.api_model_id}'",
        "  invocation     : one fresh `codex exec --ephemeral --json -` "
        "per call; prompt on stdin; final agent_message only",
        "  sandbox        : --sandbox read-only; "
        'approval_policy="never"; shell and code mode features false',
        "  execution      : a managed or requirements policy file "
        "refuses the run before codex starts",
        "  isolation      : --ignore-user-config --ignore-rules "
        "--skip-git-repo-check; empty temp cwd; throwaway HOME",
        f"  config         : {overrides}",
        "  features       : exec asks `codex features list` once per "
        "executable and sets every listed tool feature false. A list "
        "that cannot be read refuses the run. The line above is the "
        "CLI 0.163.0 floor printed by dry-run, which does not probe.",
        f"  CODEX_HOME     : {plan.codex_home} ({home_state})",
        f"  executable     : {plan.executable}",
        f"  turns          : {plan.turns}",
        f"  max calls      : {plan.max_calls} (retries count)",
        f"  max tokens     : {tokens} (unknown usage stops the next call)",
        f"  max wall time  : {plan.max_wall_seconds:.0f}s",
        f"  per-call limit : {plan.call_timeout_seconds:.0f}s",
        f"  game directory : {plan.games_dir}/live-<timestamp>[-N]",
        "  login          : manual `codex login` in that CODEX_HOME",
        "  billing        : ChatGPT plan through the Codex login. "
        "No API key and no Sign in with ChatGPT call.",
    ]
    return "\n".join(lines)


def resolve_codex_executable(name: str) -> str | None:
    """Absolute path of the CLI. Does not start it.

    ``shutil.which`` returns a relative path for ``./node_modules/.bin/codex``
    and for a relative ``PATH`` entry. The adapter rejects that path, so
    the result is made absolute here. Symlinks are not followed: a
    wrapper and its target are different child ``PATH`` entries.
    """
    candidate = Path(name)
    if candidate.is_absolute():
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        return None
    found = shutil.which(name)
    if found is None:
        return None
    absolute = Path(os.path.abspath(found))
    if (
        absolute.is_absolute()
        and absolute.is_file()
        and os.access(absolute, os.X_OK)
    ):
        return str(absolute)
    return None


def _codex_main(args: argparse.Namespace) -> int:
    if args.config_dir or args.port is not None or args.enable_plan:
        print(
            "refused: --config-dir, --port, and --enable-plan are only "
            "for openai-chatgpt-plan",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    if args.dry_run and args.action != "run":
        print("refused: --dry-run applies only to a game", file=sys.stderr)
        return EXIT_REFUSED
    home_arg = args.codex_home
    home = (
        Path(home_arg).expanduser()
        if home_arg is not None
        else default_codex_home()
    )
    if args.action in {"login", "logout", "models", "status"}:
        try:
            checked_home = require_codex_home(home, must_exist=False)
        except CodexCliError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        print(codex_login_commands(checked_home))
        if args.action == "status" and checked_home.is_dir():
            print(
                f"CODEX_HOME exists ({checked_home}). "
                "Contents were not read."
            )
            return 0
        if args.action == "logout":
            print(
                "llm-nomic did not run `codex logout` and holds no "
                "Codex tokens."
            )
        return EXIT_REFUSED
    problem = _codex_limits(args)
    if problem:
        print(f"refused: {problem}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        checked = require_codex_home(home, must_exist=not args.dry_run)
        reject_pinning_execution_policy(checked)
    except CodexCliError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    model = _library_model(CODEX_MODEL_ID, CODEX_PROVIDER)
    if isinstance(model, str):
        print(f"refused: {model}", file=sys.stderr)
        return EXIT_REFUSED
    executable = args.codex_executable or "codex"
    plan = CodexLivePlan(
        codex_home=checked,
        executable=executable,
        games_dir=Path(args.games_dir),
        model=model,
        turns=args.turns,
        max_calls=args.max_calls,
        max_tokens=None if args.allow_missing_usage else args.max_tokens,
        max_wall_seconds=args.max_wall_seconds,
        call_timeout_seconds=args.call_timeout_seconds,
        target_score=args.target_score,
    )
    print(describe_codex(plan))
    if args.dry_run:
        print(
            "\nDry run: the Codex CLI was not started and no game "
            "directory was created."
        )
        return 0
    resolved = resolve_codex_executable(executable)
    if resolved is None:
        print(
            f"refused: Codex CLI executable {executable!r} was not found. "
            "Install it on the VM, then re-run. Nothing was started.",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    return _codex_game(plan, resolved)


def _codex_game(plan: CodexLivePlan, executable: str) -> int:
    # The adapter rejects a relative path only after the game directory
    # exists. Refuse before creating it.
    if not Path(executable).is_absolute():
        print(
            "refused: Codex CLI executable must be an absolute path. "
            "Nothing was started.",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    from .main import run_game, setup_logging

    def factory(
        model_config: ModelDefinition, options: LlmCallOptions
    ) -> CodexCliApiClient:
        return CodexCliApiClient(
            model_config,
            CodexCliSettings(
                executable=(executable,),
                codex_home=plan.codex_home,
                model=model_config.api_model_id,
            ),
            options,
        )

    game_plan = LiveRunPlan(
        config_dir=plan.codex_home,
        games_dir=plan.games_dir,
        model=plan.model,
        turns=plan.turns,
        max_calls=plan.max_calls,
        max_tokens=plan.max_tokens,
        max_wall_seconds=plan.max_wall_seconds,
        call_timeout_seconds=plan.call_timeout_seconds,
        target_score=plan.target_score,
    )
    game_dir = create_live_game(game_plan, model_id=CODEX_MODEL_ID)
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    level_before = root.level
    register_codex_cli_client_factory(factory)
    try:
        setup_logging(str(game_dir))
        print(f"\nStarting live game in {game_dir}")
        run_game(str(game_dir), max_turns=plan.turns)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        print(f"\nGame stopped (exit {code}); partial state in {game_dir}")
        return code
    finally:
        clear_codex_cli_client_factory()
        for handler in list(root.handlers):
            if handler not in handlers_before:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(level_before)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    # parse_intermixed_args accepts `provider --flag value action`.
    # parse_args leaves that optional action unrecognized once a flag
    # appears between the two positionals. The ChatGPT tests and the
    # documented commands use that order.
    args = build_parser().parse_intermixed_args(argv)
    if args.provider == "openai-codex-cli":
        return _codex_main(args)
    if args.codex_home or args.codex_executable:
        print(
            "refused: --codex-home and --codex-executable are only for "
            "openai-codex-cli",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    try:
        if args.dry_run and args.action != "run":
            print("refused: --dry-run applies only to a game", file=sys.stderr)
            return EXIT_REFUSED
        if args.enable_plan and args.action != "login":
            print("refused: --enable-plan requires login", file=sys.stderr)
            return EXIT_REFUSED
        store = _store(args)
        if args.action == "login":
            return _login(args, store)
        if args.action == "logout":
            return _logout(store)
        if args.action == "status":
            return _status(store)
        if args.action == "models":
            return _models(store)
        plan = resolve_plan(args, store)
        if isinstance(plan, str):
            print(f"refused: {plan}", file=sys.stderr)
            return EXIT_REFUSED
        cred = store.load()
        problem = _sign_in_problem(cred)
        print(describe(plan, None if problem else cred))
        if args.dry_run:
            print("\nDry run: nothing was created and nothing was started.")
            return 0
        if problem:
            print(f"refused: {problem}", file=sys.stderr)
            return EXIT_REFUSED
    except oauth.ChatGptAuthError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except httpx.HTTPError as exc:
        # Network failures from login, logout or models: one line, no
        # traceback. Transport errors may contain request data.
        print(
            f"failed: network error ({type(exc).__name__})",
            file=sys.stderr,
        )
        return 1
    from .main import run_game, setup_logging

    game_dir = create_live_game(plan)
    # Same as the normal entry point: game_log.jsonl in the game dir.
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    level_before = root.level
    try:
        setup_logging(str(game_dir))
        print(f"\nStarting live game in {game_dir}")
        with httpx.Client(timeout=30.0) as http:
            register_chatgpt_plan_token_provider(
                oauth.ChatGptTokenProvider(store, http=http)
            )
            run_game(str(game_dir), max_turns=plan.turns)
    except SystemExit as exc:
        # run_game exits nonzero when a cap stops the game; state is saved.
        code = exc.code if isinstance(exc.code, int) else 1
        print(f"\nGame stopped (exit {code}); partial state in {game_dir}")
        return code
    finally:
        clear_chatgpt_plan_token_provider()
        for handler in list(root.handlers):
            if handler not in handlers_before:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(level_before)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
