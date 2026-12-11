"""Shared retry loop helper for LLM-powered player and judge actions."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, TypeVar

from ..data_models import ChatMessage, CompletionResult
from ..usage_budget import (
    UsageBudgetExceeded,
    content_is_blank,
    is_truncated_finish_reason,
    log_refused_attempts,
    observed_finish_reason,
)
from .prompt_input_log import PromptCall, log_prompt_input

if TYPE_CHECKING:
    from .api_clients import ApiClientProtocol

logger = logging.getLogger(__name__)

T = TypeVar("T")


def llm_retry_loop(
    *,
    history: list[ChatMessage],
    api_client: "ApiClientProtocol",
    parse_fn: Callable[[str], T],
    max_retries: int,
    retry_template: str,
    actor_label: str,
    action_description: str,
    log_usage: Callable[[CompletionResult], None] | None = None,
    secondary_append: list[ChatMessage] | None = None,
    post_parse_validator: Callable[[T], None] | None = None,
    legality_retry_template: str | None = None,
    prompt_call: PromptCall | None = None,
) -> T:
    """Run a retry loop for an LLM action.

    Prints a status message before each API call, handles None responses,
    and attempts to parse the response. A truncated finish reason with
    empty content is logged as a partial output and retried; it is not
    returned as success. On success, appends the assistant
    ChatMessage to history (and to secondary_append if provided) and returns
    the parsed result. On exhaustion, raises RuntimeError.

    Args:
        history: Conversation history list. Modified in-place: on each retry
            the bad response and a retry prompt are appended; on success the
            successful assistant message is appended.
        api_client: The LLM API client to use.
        parse_fn: Callable that parses a response string. Must raise
            ValueError on invalid input.
        max_retries: Maximum number of attempts.
        retry_template: Template string for retry messages used when
            ``parse_fn`` raises ValueError. Must contain a
            ``{validation_error}`` placeholder.
        actor_label: Display label for the actor (printed before each call).
        action_description: Short description of what the actor is doing
            (e.g. ``"thinking about a proposal"``).
        log_usage: Optional callable invoked with the CompletionResult
            immediately after each API call (for token usage logging).
        secondary_append: Optional list to which the successful assistant
            ChatMessage is also appended. Used by LLMJudge to track
            per-turn responses separately from the full turn history.
            Retried or rejected responses are never added to this list.
        post_parse_validator: Optional callable invoked with the parsed
            result after ``parse_fn`` succeeds. Must raise ValueError if
            the parsed result fails game-level validation (e.g. legality).
            When it raises, the attempt is treated as a failure and the loop
            retries using ``legality_retry_template`` (falling back to
            ``retry_template`` if not provided). Retried responses are never
            appended to ``secondary_append``.
        legality_retry_template: Optional template used when
            ``post_parse_validator`` raises ValueError. Must contain a
            ``{validation_error}`` placeholder. Falls back to
            ``retry_template`` when not provided.
        prompt_call: When set, each attempt appends a sanitized
            prompt-input record for these messages before the API call.
            ``None`` skips that record.

    Returns:
        The value returned by ``parse_fn`` on the first successful attempt
        that also passes ``post_parse_validator`` (if provided).

    Raises:
        RuntimeError: When all retry attempts are exhausted without a
            successful parse and validation, or at once when the provider
            reports a ``terminal`` error (the same request cannot
            succeed, so it is not resent).
        UsageBudgetExceeded: When the usage guard refuses a call. Any
            attempts the client already counted (``prior_attempts``) are
            passed to ``log_usage`` first.
    """
    for attempt in range(max_retries):
        print(f"\n{actor_label} is {action_description}...")

        if prompt_call is not None:
            log_prompt_input(
                participant=prompt_call.participant,
                call_type=prompt_call.call_type,
                move_number=prompt_call.move_number,
                attempt=attempt + 1,
                messages=history,
            )
        try:
            result = api_client.get_completion(history)
        except UsageBudgetExceeded as exc:
            log_refused_attempts(exc, log_usage)
            raise
        if log_usage is not None:
            log_usage(result)
        result.check_provider_stop()
        response_text = result.text
        finish_reason = observed_finish_reason(result.raw_response)
        # Reasoning models can spend the whole output cap on hidden
        # tokens and return finish_reason=length with no visible text.
        # That attempt already counted. It is not a successful action.
        if is_truncated_finish_reason(finish_reason) and content_is_blank(
            response_text
        ):
            logger.error(
                "%s: partial output on attempt %d/%d "
                "(finish_reason=%s, empty content). Counted against "
                "the usage budget. Retrying within the configured "
                "limit. Not treating this as success.",
                actor_label,
                attempt + 1,
                max_retries,
                finish_reason,
            )
            continue

        if response_text is None:
            kind = result.error_kind or "api_error"
            if kind == "quota":
                logger.error(
                    "%s: provider quota or rate limit on attempt %d/%d "
                    "(counted against the usage budget; no fallback "
                    "provider)",
                    actor_label,
                    attempt + 1,
                    max_retries,
                )
            elif kind == "terminal":
                # The provider says the same request cannot succeed.
                # Retrying would only spend the call budget.
                logger.error(
                    "%s: provider refused the request on attempt %d/%d "
                    "and a retry cannot fix it; not retrying",
                    actor_label,
                    attempt + 1,
                    max_retries,
                )
                raise RuntimeError(
                    f"LLM failed to complete '{action_description}': the "
                    "provider refused the request and a retry cannot "
                    "fix it."
                )
            elif kind == "timeout":
                logger.error(
                    "%s: provider call timed out on attempt %d/%d "
                    "(counted against the usage budget; no fallback "
                    "provider)",
                    actor_label,
                    attempt + 1,
                    max_retries,
                )
            else:
                logger.error(
                    "%s: API error on attempt %d/%d",
                    actor_label,
                    attempt + 1,
                    max_retries,
                )
            continue

        logger.info(
            "Raw LLM response from %s:\n%s", actor_label, response_text
        )

        try:
            parsed = parse_fn(response_text)
        except ValueError as e:
            logger.warning(
                "%s: Invalid response on attempt %d/%d. Error: %s",
                actor_label,
                attempt + 1,
                max_retries,
                e,
            )
            if attempt < max_retries - 1:
                history.append(
                    ChatMessage(role="assistant", content=response_text)
                )
                retry_msg = retry_template.format(validation_error=str(e))
                history.append(ChatMessage(role="user", content=retry_msg))
            continue

        # Parse succeeded; run optional legality validation
        if post_parse_validator is not None:
            try:
                post_parse_validator(parsed)
            except ValueError as e:
                logger.warning(
                    "%s: Illegal response on attempt %d/%d. Error: %s",
                    actor_label,
                    attempt + 1,
                    max_retries,
                    e,
                )
                if attempt < max_retries - 1:
                    history.append(
                        ChatMessage(role="assistant", content=response_text)
                    )
                    template = legality_retry_template or retry_template
                    retry_msg = template.format(validation_error=str(e))
                    history.append(ChatMessage(role="user", content=retry_msg))
                continue

        # Both parse and legality (if applicable) succeeded
        assistant_msg = ChatMessage(role="assistant", content=response_text)
        history.append(assistant_msg)
        if secondary_append is not None:
            secondary_append.append(assistant_msg)

        return parsed

    raise RuntimeError(
        f"LLM failed to complete '{action_description}' after "
        f"{max_retries} attempts."
    )
