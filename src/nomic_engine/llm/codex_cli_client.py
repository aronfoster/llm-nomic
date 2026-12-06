"""Game client that sends one engine prompt to a fresh ``codex exec``.

Disabled unless ``register_codex_cli_client_factory`` was called.
``create_api_client`` does not build this client on its own, and nothing
here falls back to an API key.

The stdin text is the engine's messages and nothing else. System text is
joined the same way the ChatGPT-plan API path joins ``instructions``.
Every other message keeps its role and content, in order. Offline tests
compare the two.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from ..data_models import ChatMessage, CompletionResult, ModelDefinition
from ..usage_budget import LlmCallOptions
from .codex_cli_adapter import (
    PROVIDER,
    CodexCliAuthError,
    CodexCliDisabled,
    CodexCliError,
    CodexCliIsolationError,
    CodexCliProcessAdapter,
    CodexCliResponse,
    CodexCliSettings,
)


def render_prompt(messages: list[ChatMessage]) -> str:
    """Serialize engine messages with no added instructions or context.

    The result is the only text written to the CLI's stdin.
    """
    if not messages:
        raise CodexCliError(
            "refusing an empty prompt", terminal=True, invoked=False
        )
    system = [
        message.content for message in messages if message.role == "system"
    ]
    rest = [message for message in messages if message.role != "system"]
    blocks: list[str] = []
    if system:
        blocks.append("system\n" + "\n\n".join(system))
    for message in rest:
        blocks.append(f"{message.role}\n{message.content}")
    prompt = "\n\n".join(blocks)
    if prompt == "":
        raise CodexCliError(
            "refusing an empty prompt", terminal=True, invoked=False
        )
    return prompt


class CodexCliApiClient:
    """``ApiClientProtocol`` implementation for one Codex CLI home."""

    def __init__(
        self,
        model_config: ModelDefinition,
        settings: CodexCliSettings,
        call_options: LlmCallOptions | None = None,
    ) -> None:
        if model_config.provider != PROVIDER:
            raise ValueError(f"CodexCliApiClient needs provider {PROVIDER!r}")
        options = call_options or LlmCallOptions()
        timeout = options.per_call_timeout_seconds
        if timeout is None:
            timeout = settings.wall_timeout_seconds
        applied = CodexCliSettings(
            executable=settings.executable,
            codex_home=settings.codex_home,
            model=model_config.api_model_id,
            wall_timeout_seconds=timeout,
            stdout_byte_cap=settings.stdout_byte_cap,
            stderr_byte_cap=settings.stderr_byte_cap,
            terminate_grace_seconds=settings.terminate_grace_seconds,
        )
        self.model_config = model_config
        self.model_id_for_api = model_config.api_model_id
        self._timeout = timeout
        self._adapter = CodexCliProcessAdapter(applied)
        if options.max_output_tokens is not None:
            logging.getLogger(__name__).warning(
                "max_output_tokens=%s cannot be sent to codex exec; "
                "only the game's token and call budgets apply.",
                options.max_output_tokens,
            )

    def get_completion(
        self, messages: list[ChatMessage], *, use_cache_control: bool = True
    ) -> CompletionResult:
        """Run one CLI process. Failures come back as completion results."""
        from .api_clients import _failed_result

        start = time.monotonic()
        try:
            prompt = render_prompt(messages)
            response = self._adapter.run(prompt)
            return CompletionResult(
                text=response.text,
                raw_response=response,
                client_latency_ms=_latency(start),
            )
        except Exception as exc:
            failed = _failed_result(
                provider=PROVIDER,
                exc=exc,
                started=start,
                timeout_seconds=self._timeout,
            )
            failed.provider_call_sent = bool(getattr(exc, "invoked", True))
            if isinstance(exc, CodexCliAuthError):
                failed.stop_reason = (
                    "Codex CLI login is missing or expired. On the VM, "
                    "run codex login in the dedicated CODEX_HOME, then "
                    "start the game again."
                )
            elif isinstance(exc, CodexCliDisabled):
                failed.stop_reason = str(exc)
            elif isinstance(exc, CodexCliIsolationError):
                failed.stop_reason = (
                    "Codex CLI emitted a tool or command event. The "
                    "call was rejected and was not retried."
                )
            elif failed.error_kind == "terminal":
                failed.stop_reason = (
                    "Codex CLI refused the call and a retry cannot fix it."
                )
            return failed


def extract_metadata(
    raw_response: Any, empty: dict[str, Any]
) -> dict[str, Any]:
    """Token metadata for the usage log and the budget guard."""
    result = dict(empty)
    if not isinstance(raw_response, CodexCliResponse):
        return result
    if (
        raw_response.usage_available
        and raw_response.input_tokens is not None
        and raw_response.output_tokens is not None
    ):
        result["usage_available"] = True
        result["input_tokens"] = raw_response.input_tokens
        result["output_tokens"] = raw_response.output_tokens
        result["reasoning_tokens"] = raw_response.reasoning_tokens
        result["cache_read_tokens"] = raw_response.cached_input_tokens
    result["finish_reason"] = raw_response.finish_reason
    return result


def _latency(started: float) -> int:
    return max(0, int((time.monotonic() - started) * 1000))
