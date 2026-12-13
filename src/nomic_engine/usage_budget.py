"""Fail-closed usage bounds and reports built on token_usage.jsonl.

The guard runs before every provider call. Configured limits default to
unlimited, which keeps existing games on their previous behavior. A token
limit is not exact: the call that crosses it can overshoot by up to
max_output_tokens plus that call's prompt, and a call with no usage
metadata is unknown rather than zero.

Anthropic reports ``input_tokens`` as the uncached remainder. The guard,
the usage report, and a budget restored from this log add
``cache_creation_tokens`` and ``cache_read_tokens`` for that provider.
The jsonl line keeps those counts separate. OpenAI, xAI, and Google
input totals already include cache hits, so their cache fields are not
added again. A missing or null Anthropic cache count is zero when
input and output are present. A negative or non-integer cache count
is unavailable, not zero.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .data_models import UsageBudget

_TRUNCATED_FINISH_REASONS = frozenset(
    {"LENGTH", "MAX_TOKENS", "MAX_COMPLETION_TOKENS"}
)

_REPORT_NOTE = (
    "Unavailable usage is not counted as zero. "
    "max_total_tokens_per_game is not a precise token cap: "
    "one call can overshoot by up to max_output_tokens plus "
    "that call's prompt, and the engine stops before the next "
    "provider call. "
    "Anthropic input totals include cache write and cache read "
    "tokens. OpenAI, xAI, and Google input totals already include "
    "cache hits, so those cache fields are not added again. "
    "A missing or null Anthropic cache count is zero when input and "
    "output are present. A negative or non-integer cache count is "
    "unavailable, not zero."
)


class UsageBudgetExceeded(Exception):
    """Raised when the next provider call would break a configured limit.

    The call is not made. ``limit_name`` is the configured field that
    refused the call. ``prior_attempts`` holds attempts the client made
    and the guard already counted before the refusal (a ChatGPT-plan 401
    whose refresh retry was refused). Callers write them to the usage log
    with ``log_refused_attempts`` so a resumed game counts them.
    """

    def __init__(self, message: str, *, limit_name: str) -> None:
        super().__init__(message)
        self.limit_name = limit_name
        self.prior_attempts: tuple[Any, ...] = ()


def log_refused_attempts(
    exc: UsageBudgetExceeded, log_usage: Callable[[Any], None] | None
) -> None:
    """Write attempts carried on a cap refusal to the usage log.

    The guard already counted them, so writing the rows does not touch
    it. Without this, a resumed game would restore one call short.
    """
    if log_usage is None:
        return
    for attempt in exc.prior_attempts:
        log_usage(attempt)


@dataclass(frozen=True)
class LlmCallOptions:
    """Per-call SDK options derived from a game's usage budget.

    Both fields default to None. None leaves the provider client's
    historical parameters unchanged.
    """

    per_call_timeout_seconds: float | None = None
    max_output_tokens: int | None = None


def call_options_for(budget: object) -> LlmCallOptions:
    """Return SDK options for a real UsageBudget, else unlimited options."""
    if not isinstance(budget, UsageBudget):
        return LlmCallOptions()
    return LlmCallOptions(
        per_call_timeout_seconds=budget.per_call_timeout_seconds,
        max_output_tokens=budget.max_output_tokens,
    )


@dataclass
class UsageSummary:
    """Known token totals plus calls whose usage cannot be trusted.

    ``input_tokens`` and ``output_tokens`` sum only calls with usable
    usage metadata. For Anthropic, ``input_tokens`` is the total prompt:
    the uncached remainder plus cache writes and cache reads. Calls with
    unavailable usage are counted separately and are not added as zero.
    """

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    calls_with_unavailable_usage: int = 0
    calls_with_zero_tokens: int = 0
    calls_truncated: int = 0
    calls_quota: int = 0
    calls_timeout: int = 0
    unparsed_lines: int = 0

    @property
    def total_tokens(self) -> int:
        """Sum of known input and output tokens."""
        return self.input_tokens + self.output_tokens


def is_truncated_finish_reason(finish_reason: str | None) -> bool:
    """Return True when the provider stopped because the output was cut."""
    if finish_reason is None:
        return False
    normalized = finish_reason.strip().upper()
    if normalized.startswith("FINISHREASON."):
        normalized = normalized.split(".", 1)[1]
    return normalized in _TRUNCATED_FINISH_REASONS


def observed_finish_reason(raw_response: object) -> str | None:
    """Read a finish reason from an OpenAI, Anthropic, or Google response.

    Returns None when the response has no usable reason. MagicMock
    placeholders are ignored so an unconfigured test double is not
    treated as a truncated completion.
    """
    if raw_response is None:
        return None
    stop_reason = getattr(raw_response, "stop_reason", None)
    if isinstance(stop_reason, str) and stop_reason:
        return stop_reason
    for collection_name in ("choices", "candidates"):
        collection = getattr(raw_response, collection_name, None)
        if not collection:
            continue
        try:
            finish = getattr(collection[0], "finish_reason", None)
        except (IndexError, TypeError):
            continue
        if isinstance(finish, str) and finish:
            return finish
        if finish is None or type(finish).__name__ == "MagicMock":
            continue
        rendered = str(finish)
        if rendered:
            return rendered
    return None


def content_is_blank(text: str | None) -> bool:
    """True when the provider returned no visible completion text."""
    return text is None or not text.strip()


def _usable_token_count(value: object) -> int | None:
    """Return a non-negative int count, or None when the value is unusable.

    Booleans are rejected because ``bool`` is a subclass of ``int``.
    Other types and negatives are unavailable, not zero. None is
    unusable here; cache fields use ``_optional_cache_count`` instead.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def _optional_cache_count(value: object) -> int | None:
    """Return an Anthropic cache count, or None when it cannot be used.

    None is the SDK default and the value of a missing jsonl key. That
    is zero cache, not a reason to stop the game. A non-negative int is
    used as reported, including an explicit zero. A bool, other type,
    or negative is unusable.
    """
    if value is None:
        return 0
    return _usable_token_count(value)


def anthropic_prompt_tokens(
    input_tokens: int,
    cache_creation_tokens: object,
    cache_read_tokens: object,
) -> int | None:
    """Return Anthropic's total prompt tokens.

    The Messages API total is ``input_tokens`` plus
    ``cache_creation_input_tokens`` plus ``cache_read_input_tokens``.
    ``input_tokens`` is only the uncached remainder. A missing or null
    cache count is zero, which is what the SDK stores when the API
    omits the field. An explicit zero is the same total. A negative or
    non-integer cache count is not coerced: the total is unavailable
    and this returns None. A known cache integer is always added, even
    when the other cache field was omitted.

    The nested ``cache_creation`` TTL breakdown is already included in
    ``cache_creation_input_tokens`` and is not added again. OpenAI, xAI,
    and Google are not passed here. Their input totals already include
    cache hits (OpenAI and xAI ``prompt_tokens``; Google
    ``prompt_token_count``, which includes ``cached_content``).
    """
    base = _usable_token_count(input_tokens)
    created = _optional_cache_count(cache_creation_tokens)
    read = _optional_cache_count(cache_read_tokens)
    if base is None or created is None or read is None:
        return None
    return base + created + read


def _known_tokens(row: dict[str, Any]) -> tuple[bool, int, int]:
    """Return whether a log row has usable input and output counts.

    ``usage_available: false`` is unknown even if the numeric fields are
    present. Legacy rows written before that flag existed stored missing
    usage as zero, so a missing flag trusts the integers.

    Anthropic rows add cache write and cache read tokens to the input
    count. Those fields are kept raw on the row. A missing or null
    cache count is zero, so an older line that never stored cache
    fields still counts its input and output and a resumed game can
    continue. A negative or non-integer cache count makes the row
    unavailable. Other providers are unchanged: a cache field on an
    OpenAI, xAI, or Google row is not added, because that provider's
    input total already includes cache hits. A row with no provider is
    not treated as Anthropic.
    """
    flag = row.get("usage_available", None)
    if flag is False:
        return False, 0, 0
    raw_input = row.get("input_tokens")
    raw_output = row.get("output_tokens")
    if not isinstance(raw_input, int) or isinstance(raw_input, bool):
        return False, 0, 0
    if not isinstance(raw_output, int) or isinstance(raw_output, bool):
        return False, 0, 0
    if row.get("provider") == "anthropic":
        prompt = anthropic_prompt_tokens(
            raw_input,
            row.get("cache_creation_tokens"),
            row.get("cache_read_tokens"),
        )
        if prompt is None:
            return False, 0, 0
        raw_input = prompt
    return True, raw_input, raw_output


def _add_row(summary: UsageSummary, row: dict[str, Any]) -> None:
    summary.calls += 1
    known, input_tokens, output_tokens = _known_tokens(row)
    if not known:
        summary.calls_with_unavailable_usage += 1
    else:
        summary.input_tokens += input_tokens
        summary.output_tokens += output_tokens
        if input_tokens + output_tokens == 0:
            summary.calls_with_zero_tokens += 1
    finish_reason = row.get("finish_reason")
    if isinstance(finish_reason, str) and is_truncated_finish_reason(
        finish_reason
    ):
        summary.calls_truncated += 1
    error_kind = row.get("error_kind")
    if error_kind == "quota":
        summary.calls_quota += 1
    elif error_kind == "timeout":
        summary.calls_timeout += 1


def summarize_token_usage_log(
    log_path: Path,
) -> tuple[dict[int, UsageSummary], UsageSummary]:
    """Summarize token_usage.jsonl by turn and for the whole game.

    Blank lines are ignored. A line that is not a JSON object counts as
    one call with unavailable usage so a corrupt log cannot look empty.
    """
    per_turn: dict[int, UsageSummary] = {}
    game = UsageSummary()
    if not log_path.is_file():
        return per_turn, game
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            game.calls += 1
            game.calls_with_unavailable_usage += 1
            game.unparsed_lines += 1
            continue
        if not isinstance(row, dict):
            game.calls += 1
            game.calls_with_unavailable_usage += 1
            game.unparsed_lines += 1
            continue
        _add_row(game, row)
        move_number = row.get("move_number")
        if isinstance(move_number, int) and not isinstance(move_number, bool):
            bucket = per_turn.setdefault(move_number, UsageSummary())
            _add_row(bucket, row)
    return per_turn, game


def _format_turn_counts(summary: UsageSummary) -> str:
    return (
        f"calls={summary.calls} "
        f"input_tokens={summary.input_tokens} "
        f"output_tokens={summary.output_tokens} "
        f"total_tokens={summary.total_tokens} "
        f"unavailable={summary.calls_with_unavailable_usage} "
        f"zero_tokens={summary.calls_with_zero_tokens} "
        f"truncated={summary.calls_truncated}"
    )


def format_usage_report(log_path: Path | None) -> str:
    """Render a per-turn and per-game usage report from token_usage.jsonl."""
    missing_log = log_path is None or not log_path.is_file()
    if log_path is None or missing_log:
        per_turn: dict[int, UsageSummary] = {}
        game = UsageSummary()
    else:
        per_turn, game = summarize_token_usage_log(log_path)
    lines = [
        "Usage summary (game):",
        f"  calls: {game.calls}",
        f"  input_tokens: {game.input_tokens}",
        f"  output_tokens: {game.output_tokens}",
        f"  total_tokens: {game.total_tokens}",
        (
            "  calls_with_unavailable_usage: "
            f"{game.calls_with_unavailable_usage}"
        ),
        f"  calls_with_zero_tokens: {game.calls_with_zero_tokens}",
        f"  calls_truncated: {game.calls_truncated}",
        f"  calls_quota: {game.calls_quota}",
        f"  calls_timeout: {game.calls_timeout}",
        f"  unparsed_lines: {game.unparsed_lines}",
        "Usage by turn:",
    ]
    if not per_turn:
        lines.append("  (no calls recorded)")
    else:
        for move_number in sorted(per_turn):
            lines.append(
                f"  move {move_number}: "
                f"{_format_turn_counts(per_turn[move_number])}"
            )
    if missing_log:
        lines.append("No token_usage.jsonl was found.")
    lines.append(_REPORT_NOTE)
    return "\n".join(lines)


@dataclass
class UsageBudgetGuard:
    """In-memory budget checked before every provider call.

    Call and token totals are seeded from token_usage.jsonl when a log
    path is supplied, so a restarted process does not forget calls that
    already happened. Anthropic rows add cache write and cache read
    tokens to that restored input total. A missing or null cache count
    on those rows is zero, so a log from before cache fields were
    stored does not block resume. ``max_wall_seconds``
    is measured from construction of this guard (one process), not from
    the first line of the log.

    Within a process the guard counts a call even if the jsonl append
    fails. The logger still never raises. A failed append can under-count
    only after a later restart.
    """

    budget: UsageBudget
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    log_path: Path | None = None
    calls: int = 0
    known_input_tokens: int = 0
    known_output_tokens: int = 0
    unavailable_calls: int = 0
    zero_token_calls: int = 0
    _block_reason: str | None = field(default=None, init=False, repr=False)
    _started_at: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._started_at = self.clock()
        if self.log_path is not None and self.log_path.is_file():
            self._restore_from_log(self.log_path)

    @property
    def known_total_tokens(self) -> int:
        """Known input plus output tokens. Excludes unavailable calls."""
        return self.known_input_tokens + self.known_output_tokens

    def before_call(self) -> None:
        """Refuse the call when a configured limit is already exhausted.

        Raises:
            UsageBudgetExceeded: The provider call must not be made.
        """
        call_limit = self.budget.max_calls_per_game
        if call_limit is not None and self.calls >= call_limit:
            raise UsageBudgetExceeded(
                (
                    "Usage budget exceeded: "
                    f"max_calls_per_game={call_limit} already used "
                    f"({self.calls} calls, including retries, timeouts, "
                    "and quota errors). Refusing the next provider call."
                ),
                limit_name="max_calls_per_game",
            )
        wall_limit = self.budget.max_wall_seconds
        if wall_limit is not None:
            elapsed = self.clock() - self._started_at
            if elapsed >= wall_limit:
                raise UsageBudgetExceeded(
                    (
                        "Usage budget exceeded: "
                        f"max_wall_seconds={wall_limit} already elapsed "
                        f"({elapsed:.3f}s). Refusing the next provider "
                        "call. A call already in flight is bounded only "
                        "by per_call_timeout_seconds, when that is set."
                    ),
                    limit_name="max_wall_seconds",
                )
        if self._block_reason is not None:
            raise UsageBudgetExceeded(
                self._block_reason,
                limit_name="max_total_tokens_per_game",
            )
        token_limit = self.budget.max_total_tokens_per_game
        if token_limit is not None and self.known_total_tokens >= token_limit:
            raise UsageBudgetExceeded(
                (
                    "Usage budget exceeded: known input+output tokens "
                    f"{self.known_total_tokens} >= "
                    f"max_total_tokens_per_game={token_limit}. "
                    "Refusing the next provider call. This is not a "
                    "precise token cap: the call that crossed the limit "
                    "can overshoot by up to max_output_tokens plus that "
                    "call's prompt."
                ),
                limit_name="max_total_tokens_per_game",
            )

    def after_call(
        self,
        *,
        usage_available: bool,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> None:
        """Record a call that was actually sent to a provider.

        Unavailable, missing, or negative counts are unknown. When a
        token cap is configured, that unknown stops the next call.
        """
        self.calls += 1
        if (
            not usage_available
            or input_tokens is None
            or output_tokens is None
            or input_tokens < 0
            or output_tokens < 0
        ):
            self.unavailable_calls += 1
            if self.budget.max_total_tokens_per_game is not None:
                self._block_reason = self._unavailable_usage_message()
            return
        self.known_input_tokens += input_tokens
        self.known_output_tokens += output_tokens
        if input_tokens + output_tokens == 0:
            self.zero_token_calls += 1

    def _unavailable_usage_message(self) -> str:
        limit = self.budget.max_total_tokens_per_game
        return (
            "Usage budget exceeded: "
            f"max_total_tokens_per_game={limit} is set, but a previous "
            "call did not return usage metadata. That call is "
            "unavailable, not zero. Refusing the next provider call. "
            "A token cap cannot be enforced precisely when usage is "
            "missing."
        )

    def _restore_from_log(self, log_path: Path) -> None:
        _per_turn, game = summarize_token_usage_log(log_path)
        self.calls = game.calls
        self.known_input_tokens = game.input_tokens
        self.known_output_tokens = game.output_tokens
        self.unavailable_calls = game.calls_with_unavailable_usage
        self.zero_token_calls = game.calls_with_zero_tokens
        if (
            self.budget.max_total_tokens_per_game is not None
            and game.calls_with_unavailable_usage > 0
        ):
            self._block_reason = self._unavailable_usage_message()


def real_usage_guard(guard: object) -> UsageBudgetGuard | None:
    """Return ``guard`` when it is a UsageBudgetGuard, else None."""
    if isinstance(guard, UsageBudgetGuard):
        return guard
    return None
