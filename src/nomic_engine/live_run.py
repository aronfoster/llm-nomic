"""One-command bounded game on a signed-in ChatGPT plan (no API key).

    python -m src.nomic_engine.live_run openai-chatgpt-plan login
    python -m src.nomic_engine.live_run openai-chatgpt-plan status
    python -m src.nomic_engine.live_run openai-chatgpt-plan models
    python -m src.nomic_engine.live_run openai-chatgpt-plan --dry-run
    python -m src.nomic_engine.live_run openai-chatgpt-plan
    python -m src.nomic_engine.live_run openai-chatgpt-plan --players 4
    python -m src.nomic_engine.live_run openai-chatgpt-plan \\
        --player-names "Ada,Grace,Alan,Katherine"
    python -m src.nomic_engine.live_run openai-chatgpt-plan \\
        --personalities random
    python -m src.nomic_engine.live_run openai-chatgpt-plan logout

``login`` opens the browser for Sign in with ChatGPT and saves an
owner-only credential file (default ``~/.config/llm-nomic/``). The run
is a game with an LLM judge, capped by calls, tokens, wall time and
per-call timeout. With neither ``--players`` nor ``--player-names``,
the roster is Ada and Grace. A call whose usage is unknown stops the
game at the next call while a token cap is set. See docs/LIVE_RUN.md.
"""

from __future__ import annotations

import argparse
import logging
import math
import random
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
    register_chatgpt_plan_token_provider,
)
from .llm.chatgpt_plan_client import PROVIDER
from .utils.loaders import load_model_library

MODEL_ID = "chatgpt-plan"
# Built-in names used by --players. The first two remain the default
# roster when neither --players nor --player-names is passed.
DEFAULT_PLAYER_ROSTER = (
    "Ada",
    "Grace",
    "Alan",
    "Katherine",
    "Edsger",
    "Barbara",
    "Donald",
    "Margaret",
)
PLAYER_NAMES = DEFAULT_PLAYER_ROSTER[:2]
MIN_PLAYERS = 2
EXIT_REFUSED = 2
MODELS_URL = "https://api.openai.com/v1/models"
ACTIONS = ("run", "login", "logout", "status", "models")
DEFAULT_PERSONALITY = "none"
RANDOM_PERSONALITY = "random"
_PERSONALITIES_DIR = Path(__file__).resolve().parents[2] / "personalities"


@dataclass(frozen=True)
class LiveRunPlan:
    """Everything a live run will do, decided before anything starts."""

    config_dir: Path
    games_dir: Path
    model: ModelDefinition
    players: tuple[str, ...]
    personalities: tuple[str, ...]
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
        description="Bounded game on a ChatGPT plan via Sign in with ChatGPT.",
    )
    parser.add_argument("provider", choices=["openai-chatgpt-plan"])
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
    parser.add_argument(
        "--players",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Number of LLM players (N >= 2). Draws names from the "
            "built-in roster (Ada, Grace, Alan, ...), then Player N. "
            "Default without this flag or --player-names: 2 (Ada, Grace)."
        ),
    )
    parser.add_argument(
        "--player-names",
        default=None,
        metavar="NAMES",
        help=(
            "Comma-separated player names, for example "
            '"Ada,Grace,Alan,Katherine". At least two names. May be '
            "combined with --players only when the counts match."
        ),
    )
    parser.add_argument(
        "--personalities",
        default=None,
        metavar="NAMES",
        help=(
            "Personality for every player, or a comma-separated list "
            "matching the roster. Use a personalities/*.md stem, or "
            "'random'. Default without this flag: none for every player."
        ),
    )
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
    return parser


def _store(args: argparse.Namespace) -> oauth.CredentialStore:
    return oauth.CredentialStore(args.config_dir)


def _library_model() -> ModelDefinition | str:
    for model in load_model_library().models:
        if model.id == MODEL_ID:
            if model.provider != PROVIDER:
                return f"models.yml entry {MODEL_ID} must use {PROVIDER}"
            return model
    return f"config/models.yml has no '{MODEL_ID}' entry"


def default_player_roster(count: int) -> tuple[str, ...]:
    """Return *count* names from the built-in roster, then ``Player N``."""
    names: list[str] = []
    for index in range(count):
        if index < len(DEFAULT_PLAYER_ROSTER):
            names.append(DEFAULT_PLAYER_ROSTER[index])
        else:
            names.append(f"Player {index + 1}")
    return tuple(names)


def _unsafe_player_memory_name(name: str) -> bool:
    """True when *name* cannot be a single file under ``memories/``.

    ``MemoryManager`` writes ``memories/<name>_MEMORY.md`` with no extra
    sanitizing, so a separator or ``..`` can escape that directory.
    """
    if name.startswith(".") or name.endswith(".") or ".." in name:
        return True
    if any(ord(char) < 32 or ord(char) == 127 for char in name):
        return True
    if any(sep in name for sep in ("/", "\\", ":")):
        return True
    filename = f"{name}_MEMORY.md"
    relative = Path("memories") / filename
    return (
        relative.name != filename
        or relative.parent.as_posix() != "memories"
        or relative.as_posix() != f"memories/{filename}"
    )


def _validated_player_names(names: Sequence[str]) -> tuple[str, ...] | str:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in names:
        name = raw.strip()
        if not name:
            return "player names must not be empty"
        if _unsafe_player_memory_name(name):
            return f"player name {name!r} cannot be used as a memory filename"
        if name.lower() == "judge":
            return (
                f"player name {name!r} is reserved; "
                "'Judge' cannot be used as a player name"
            )
        key = name.lower()
        if key in seen:
            return (
                f"duplicate player name {name!r}; "
                "names must be unique (case-insensitive)"
            )
        seen.add(key)
        cleaned.append(name)
    if len(cleaned) < MIN_PLAYERS:
        return f"at least {MIN_PLAYERS} players are required"
    return tuple(cleaned)


def resolve_players(args: argparse.Namespace) -> tuple[str, ...] | str:
    """Resolve the player roster from ``--players`` and ``--player-names``.

    Neither flag keeps the historical two-player default (Ada, Grace).
    """
    count = args.players
    raw_names = args.player_names
    if count is not None and count < MIN_PLAYERS:
        return f"--players must be at least {MIN_PLAYERS}"
    if raw_names is None:
        if count is None:
            return PLAYER_NAMES
        return default_player_roster(count)
    parsed = _validated_player_names(raw_names.split(","))
    if isinstance(parsed, str):
        return parsed
    if count is not None and count != len(parsed):
        return (
            f"--players {count} does not match "
            f"{len(parsed)} names in --player-names"
        )
    return parsed


def available_personalities() -> tuple[str, ...]:
    """Return sorted personality stems from ``personalities/*.md``."""
    if not _PERSONALITIES_DIR.is_dir():
        return ()
    names = sorted(
        path.stem.lower()
        for path in _PERSONALITIES_DIR.glob("*.md")
        if path.is_file() and not path.is_symlink()
    )
    return tuple(names)


def _personality_choice_list(available: Sequence[str]) -> str:
    choices = list(available)
    if RANDOM_PERSONALITY not in choices:
        choices.append(RANDOM_PERSONALITY)
    return ", ".join(choices)


def _random_personality_pool(available: Sequence[str]) -> tuple[str, ...]:
    """Personalities eligible for ``random``.

    ``none`` is excluded unless it is the only personality file.
    """
    named = tuple(name for name in available if name != DEFAULT_PERSONALITY)
    if named:
        return named
    return tuple(available)


def _draw_random_personalities(
    count: int,
    pool: Sequence[str],
    rng: random.Random,
    reserved: set[str],
) -> list[str]:
    """Pick *count* names, preferring unused pool members first."""
    unused = [name for name in pool if name not in reserved]
    rng.shuffle(unused)
    drawn: list[str] = []
    while len(drawn) < count:
        if not unused:
            unused = list(pool)
            rng.shuffle(unused)
        drawn.append(unused.pop())
    return drawn


def resolve_personalities(
    raw: str | None,
    player_count: int,
    *,
    available: Sequence[str] | None = None,
    rng: random.Random | None = None,
) -> tuple[str, ...] | str:
    """Resolve ``--personalities`` for *player_count* seats.

    ``None`` keeps the historical default of ``none`` for every player.
    A single token applies to every player. A comma-separated list must
    match the roster length. ``random`` draws from the available
    personality files.
    """
    names = (
        tuple(available)
        if available is not None
        else available_personalities()
    )
    if raw is None:
        return tuple(DEFAULT_PERSONALITY for _ in range(player_count))
    text = raw.strip()
    if not text:
        return "--personalities must not be empty"
    if "," in text:
        tokens = [part.strip().lower() for part in text.split(",")]
        if any(not token for token in tokens):
            return "personality names must not be empty"
        if len(tokens) != player_count:
            return (
                f"--personalities lists {len(tokens)} names but there "
                f"are {player_count} players"
            )
    else:
        tokens = [text.lower()] * player_count

    allowed = set(names)
    for token in tokens:
        if token == RANDOM_PERSONALITY:
            continue
        if token not in allowed:
            return (
                f"unknown personality {token!r}; valid choices: "
                f"{_personality_choice_list(names)}"
            )

    pool = _random_personality_pool(names)
    if any(token == RANDOM_PERSONALITY for token in tokens) and not pool:
        return (
            "no personality files found in personalities/; "
            f"valid choices: {_personality_choice_list(names)}"
        )

    picker = rng if rng is not None else random.Random()
    reserved = {token for token in tokens if token != RANDOM_PERSONALITY}
    random_slots = sum(1 for token in tokens if token == RANDOM_PERSONALITY)
    drawn = (
        _draw_random_personalities(random_slots, pool, picker, reserved)
        if random_slots
        else []
    )
    resolved: list[str] = []
    draw_index = 0
    for token in tokens:
        if token == RANDOM_PERSONALITY:
            resolved.append(drawn[draw_index])
            draw_index += 1
        else:
            resolved.append(token)
    return tuple(resolved)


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
    players = resolve_players(args)
    if isinstance(players, str):
        return players
    personalities = resolve_personalities(args.personalities, len(players))
    if isinstance(personalities, str):
        return personalities
    model = _library_model()
    if isinstance(model, str):
        return model
    return LiveRunPlan(
        config_dir=store.directory,
        games_dir=Path(args.games_dir),
        model=model,
        players=players,
        personalities=personalities,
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
        f"  players        : {', '.join(plan.players)} + LLM judge, all "
        f"'{MODEL_ID}' -> model '{plan.model.api_model_id}'",
        "  personalities  : "
        + ", ".join(
            f"{name}={personality}"
            for name, personality in zip(
                plan.players, plan.personalities, strict=True
            )
        ),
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


def create_live_game(plan: LiveRunPlan) -> Path:
    """Create a bounded game in a new directory under games/."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    game_dir = reserve_game_dir(plan.games_dir, stamp)
    create_game_files(
        game_dir=game_dir,
        players=[
            PlayerConfig(
                name=name,
                model_id=MODEL_ID,
                personality=personality,
            )
            for name, personality in zip(
                plan.players, plan.personalities, strict=True
            )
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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
