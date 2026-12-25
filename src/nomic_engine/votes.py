"""Per-player vote allowances and ballot helpers.

Each player holds an integer number of votes. A missing entry in
``GameState.vote_counts`` means one vote, which keeps saved games from
before this facility equivalent to the historical one-vote-per-player
rules. Zero is allowed so a rule can temporarily strip a player's vote.
"""

from __future__ import annotations

from typing import Any, Literal

from .data_models import GameState, Vote

DEFAULT_VOTE_COUNT = 1
MAX_VOTES_PER_PLAYER = 100

VoteChoice = Literal["YES", "NO", "ABSTAIN"]


def validate_vote_count(value: object, *, label: str = "vote count") -> int:
    """Return a validated vote count.

    Rejects booleans (Pydantic would otherwise treat them as ints),
    non-integers, negatives, and values above ``MAX_VOTES_PER_PLAYER``.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{label} must be an integer, not a boolean or "
            f"{type(value).__name__}."
        )
    if value < 0:
        raise ValueError(f"{label} must be >= 0, got {value}.")
    if value > MAX_VOTES_PER_PLAYER:
        raise ValueError(
            f"{label} must be <= {MAX_VOTES_PER_PLAYER}, got {value}."
        )
    return value


def validate_vote_counts(
    vote_counts: object,
    *,
    known_players: list[str] | None = None,
) -> dict[str, int]:
    """Validate a player-name to vote-count mapping."""
    if not isinstance(vote_counts, dict):
        raise ValueError(
            "vote_counts must be an object mapping player names to "
            f"integers, got {type(vote_counts).__name__}."
        )

    known = set(known_players) if known_players is not None else None
    validated: dict[str, int] = {}
    for raw_name, raw_count in vote_counts.items():
        if not isinstance(raw_name, str) or not raw_name:
            raise ValueError(
                "vote_counts keys must be non-empty player name strings."
            )
        if known is not None and raw_name not in known:
            raise ValueError(
                f"vote_counts references unknown player '{raw_name}'. "
                f"Valid players: {', '.join(sorted(known))}."
            )
        validated[raw_name] = validate_vote_count(
            raw_count, label=f"vote_counts['{raw_name}']"
        )
    return validated


def player_vote_count(game_state: GameState, player_name: str) -> int:
    """Return how many votes ``player_name`` currently holds."""
    if player_name in game_state.vote_counts:
        return game_state.vote_counts[player_name]
    return DEFAULT_VOTE_COUNT


def format_vote_counts(game_state: GameState) -> str:
    """Format current vote allowances for prompts and transcripts."""
    names = list(game_state.turn_order) or list(game_state.scores)
    if not names:
        names = list(game_state.vote_counts)
    parts = [
        f"{name}: {player_vote_count(game_state, name)}" for name in names
    ]
    return ", ".join(parts) if parts else "none"


def ballot_counts(vote: Vote, allowance: int) -> tuple[int, int, int]:
    """Return (yes, no, abstain) counts for one player's ballot.

    When the Vote has no explicit ballot fields, the single ``vote``
    direction is applied to the whole allowance. That keeps legacy
    ``Vote(player_name=..., vote="YES")`` objects equivalent to one
    YES vote when the allowance is 1, and to a weighted YES ballot
    when the allowance is greater than 1.
    """
    if (
        vote.yes_votes is not None
        or vote.no_votes is not None
        or vote.abstain_votes is not None
    ):
        yes_votes = vote.yes_votes if vote.yes_votes is not None else 0
        no_votes = vote.no_votes if vote.no_votes is not None else 0
        abstain_votes = (
            vote.abstain_votes if vote.abstain_votes is not None else 0
        )
        return yes_votes, no_votes, abstain_votes

    if allowance <= 0:
        return 0, 0, 0
    if vote.vote == "YES":
        return allowance, 0, 0
    if vote.vote == "NO":
        return 0, allowance, 0
    return 0, 0, allowance


def primary_vote_choice(
    yes_votes: int, no_votes: int, abstain_votes: int
) -> VoteChoice:
    """Pick a display direction for a possibly split ballot."""
    if yes_votes >= no_votes and yes_votes >= abstain_votes and yes_votes > 0:
        return "YES"
    if no_votes >= abstain_votes and no_votes > 0:
        return "NO"
    if abstain_votes > 0:
        return "ABSTAIN"
    return "ABSTAIN"


def normalize_vote(vote: Vote, allowance: int) -> Vote:
    """Fill or check ballot counts so they match ``allowance``."""
    yes_votes, no_votes, abstain_votes = ballot_counts(vote, allowance)
    for label, count in (
        ("yes_votes", yes_votes),
        ("no_votes", no_votes),
        ("abstain_votes", abstain_votes),
    ):
        validate_vote_count(count, label=label)

    total = yes_votes + no_votes + abstain_votes
    if total != allowance:
        raise ValueError(
            f"{vote.player_name} cast {total} vote(s) but holds "
            f"{allowance}."
        )

    choice = vote.vote
    if allowance == 0:
        choice = "ABSTAIN"
    elif (
        vote.yes_votes is not None
        or vote.no_votes is not None
        or vote.abstain_votes is not None
    ):
        choice = primary_vote_choice(yes_votes, no_votes, abstain_votes)

    return vote.model_copy(
        update={
            "vote": choice,
            "yes_votes": yes_votes,
            "no_votes": no_votes,
            "abstain_votes": abstain_votes,
        }
    )


def zero_vote(player_name: str) -> Vote:
    """Ballot recorded when a player currently holds no votes."""
    return Vote(
        player_name=player_name,
        vote="ABSTAIN",
        reason="No votes held.",
        yes_votes=0,
        no_votes=0,
        abstain_votes=0,
    )


def vote_has_split_or_weight(vote: Vote) -> bool:
    """True when the ballot is not a single 1-vote YES/NO/ABSTAIN."""
    yes_votes, no_votes, abstain_votes = ballot_counts(
        vote, DEFAULT_VOTE_COUNT
    )
    nonzero = sum(1 for count in (yes_votes, no_votes, abstain_votes) if count)
    total = yes_votes + no_votes + abstain_votes
    return total != 1 or nonzero > 1


def format_ballot_line(vote: Vote) -> str:
    """Human-readable ballot summary for transcripts and the judge."""
    yes_votes, no_votes, abstain_votes = ballot_counts(
        vote, DEFAULT_VOTE_COUNT
    )
    total = yes_votes + no_votes + abstain_votes
    if total == 0:
        return "0 votes"
    if not vote_has_split_or_weight(vote):
        return vote.vote
    parts: list[str] = []
    if yes_votes:
        parts.append(f"YES {yes_votes}")
    if no_votes:
        parts.append(f"NO {no_votes}")
    if abstain_votes:
        parts.append(f"ABSTAIN {abstain_votes}")
    return f"{', '.join(parts)} ({total} votes)"


def ballot_record(vote: Vote) -> dict[str, Any]:
    """Structured ballot for game_log.jsonl."""
    yes_votes, no_votes, abstain_votes = ballot_counts(
        vote, DEFAULT_VOTE_COUNT
    )
    return {
        "player": vote.player_name,
        "vote": vote.vote,
        "yes_votes": yes_votes,
        "no_votes": no_votes,
        "abstain_votes": abstain_votes,
        "vote_count": yes_votes + no_votes + abstain_votes,
        "reason": vote.reason,
    }
