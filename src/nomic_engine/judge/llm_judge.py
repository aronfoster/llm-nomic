"""LLM-powered Judge implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..data_models import ChatMessage, EngineTuningConfig, ModelDefinition
from ..judge_contracts import (
    JudgeScoreResponse,
    JudgeVetoResponse,
    RollRecord,
    StateUpdates,
)
from ..llm import (
    ApiClientProtocol,
    PromptBuilder,
    create_api_client,
    log_token_usage,
)
from ..llm import prompts as llm_prompts
from ..llm.api_clients import BudgetedApiClient
from ..llm.parsers import (
    MaintainStateResponse,
    ParseJudgeScoreResponse,
    parse_judge_maintain_state_response,
    parse_judge_score_response,
    parse_judge_veto_response,
)
from ..llm.prompt_input_log import PromptCall, log_prompt_input
from ..llm.retry_helper import llm_retry_loop
from ..memory.memory_manager import MemoryManager
from ..rng import DiceError, rng_for_game
from ..usage_budget import (
    LlmCallOptions,
    UsageBudgetExceeded,
    UsageBudgetGuard,
    log_refused_attempts,
)
from .base_judge import BaseJudge

if TYPE_CHECKING:
    from ..core.game_manager import GameManager
    from ..data_models import (
        CompletionResult,
        Discussion,
        GameState,
        Proposal,
        Rule,
        Vote,
    )
    from ..players.base_player import BasePlayer
    from ..utils.token_usage_logger import TokenUsageLogger

logger = logging.getLogger(__name__)


class LLMJudge(BaseJudge):
    """Judge strategy that delegates decisions to an LLM model."""

    def __init__(
        self,
        model_config: ModelDefinition,
        prompt_builder: PromptBuilder | None = None,
        api_client: ApiClientProtocol | None = None,
        tuning: EngineTuningConfig | None = None,
        memory_manager: MemoryManager | None = None,
        token_usage_logger: TokenUsageLogger | None = None,
        *,
        call_options: LlmCallOptions | None = None,
        usage_guard: UsageBudgetGuard | None = None,
    ) -> None:
        """Initialize the LLMJudge.

        Args:
            model_config (ModelDefinition): Configuration for the LLM model
                used for judging.
            prompt_builder (PromptBuilder, optional): Prompt builder instance.
                If None, a new PromptBuilder() is created.
            api_client (ApiClientProtocol, optional): API client for LLM
                calls. If None, create_api_client(model_config) is used.
            tuning: Optional engine tuning configuration.
            memory_manager: Optional MemoryManager for persistent memory
                injection. When None, no memory is injected.
            token_usage_logger: Optional TokenUsageLogger for recording token
                usage after every API call. When None, no usage is recorded.
            call_options: Per-call timeout and output cap used when this
                judge constructs its own client.
            usage_guard: Shared game budget checked before every provider
                call, including a caller-supplied api_client.
        """
        self.model_config = model_config
        self.tuning = tuning or EngineTuningConfig()
        self.prompt_builder = prompt_builder or PromptBuilder()
        if api_client is None:
            self.api_client = create_api_client(
                model_config,
                call_options=call_options,
                usage_guard=usage_guard,
            )
        elif usage_guard is not None and not isinstance(
            api_client, BudgetedApiClient
        ):
            self.api_client = BudgetedApiClient(
                api_client, usage_guard, model_config.provider
            )
        else:
            self.api_client = api_client
        self.memory_manager = memory_manager
        self.token_usage_logger = token_usage_logger
        # Accumulates the judge's assistant-role responses during a turn.
        # Reset each turn by GameLoop._reset_judge_turn_state().
        # Still used by GameLoop._update_all_memories() to pass judge context
        # to LLMPlayer.update_memory() calls.
        self._judge_turn_responses: list[ChatMessage] = []
        # Stateful conversation history for this turn's judge calls.
        # A passed proposal runs get_veto, then assess_scores, then
        # maintain_state when the proposal is adopted. A failed vote
        # skips get_veto, so assess_scores is the first call. The first
        # call seeds turn_history with the system message; later calls
        # only append. GameLoop._reset_judge_turn_state() clears it at
        # the start of each turn. The system message stays
        # byte-identical for the rest of the turn so later calls can
        # reuse a cache prefix.
        self.turn_history: list[ChatMessage] = []
        # Move number updated on each judge action for use in logging
        self._current_move_number: int = 0
        logger.info(
            "Initialized LLMJudge with model %s (provider: %s)",
            model_config.api_model_id,
            model_config.provider,
        )

    @property
    def _judge_label(self) -> str:
        """Return a display label for the judge (used in status messages)."""
        return f"⚖️ Judge [{self.model_config.api_model_id}]"

    def _build_judge_system_message(
        self,
        rules: list["Rule"],
        game_state: "GameState",
        proposal: "Proposal",
        votes: list["Vote"],
        discussions: list["Discussion"],
        memory_content: str = "",
    ) -> ChatMessage:
        """Build the judge system message with embedded turn context.

        Combines JUDGE_SYSTEM_PROMPT, the full turn context (rules,
        proposal, votes, scores, discussions), and an optional memory
        block. The memory block is always last so that it is the closest
        context to the model's next response.

        The returned message is byte-identical on every subsequent call
        within the same turn, enabling Anthropic/xAI cache hits from the
        second call onward.

        Args:
            rules: The current list of rules.
            game_state: The current game state (scores, flags, etc.).
            proposal: The proposal being evaluated this turn.
            votes: The votes cast on the proposal.
            discussions: The discussion contributions for this turn.
            memory_content: Optional memory content to append. Omitted
                when empty or whitespace.

        Returns:
            A ChatMessage with role="system".
        """
        context_block = self.prompt_builder.build_judge_context_block(
            rules=rules,
            game_state=game_state,
            proposal=proposal,
            votes=votes,
            discussions=discussions,
        )
        content = llm_prompts.JUDGE_SYSTEM_PROMPT + "\n\n" + context_block
        if memory_content.strip():
            content = (
                content
                + "\n\n"
                + llm_prompts.MEMORY_INJECTION.format(
                    full_memory_content=memory_content
                )
            )
        return ChatMessage(role="system", content=content)

    def _log_usage(self, result: CompletionResult, call_type: str) -> None:
        """Extract metadata and log token usage. Never raises.

        Args:
            result: The CompletionResult returned by get_completion().
            call_type: One of judge_veto, judge_score, judge_maintain_state,
                memory_update.
        """
        if self.token_usage_logger is None:
            return
        try:
            log_token_usage(
                self.token_usage_logger,
                result,
                self.model_config,
                call_type,
                self._current_move_number,
                "Judge",
            )
        except Exception as exc:
            logger.warning(
                "Judge: failed to build/log token usage record: %s", exc
            )

    def _ensure_turn_history(
        self,
        game_manager: "GameManager",
        proposal: "Proposal",
        votes: list["Vote"],
        discussions: list["Discussion"],
    ) -> None:
        """Seed ``turn_history`` when this is the first judge call.

        ``get_veto`` is the first call when the proposal passed. A
        failed vote skips ``get_veto`` and calls ``assess_scores``
        first. That call must write the same system message ``get_veto``
        would have written: operative rules, current scores, the
        proposal, votes, discussions, and prior judge memory. A
        non-empty history means that prefix is already present.
        Rebuilding it would duplicate the system message and the turn
        context, and would break the cache prefix for later calls.

        Engine flags stay in the veto instruction. They are not part of
        this shared prefix, so a failed vote does not include them.

        Args:
            game_manager: Loaded game manager for this turn.
            proposal: The proposal being judged.
            votes: Votes cast on the proposal.
            discussions: Discussion contributions for this turn.
        """
        if self.turn_history:
            return

        assert game_manager.game_state is not None
        assert game_manager.rules_manager is not None

        memory_content = (
            self.memory_manager.read("Judge") if self.memory_manager else ""
        )
        logger.debug(
            "Seeding judge turn history for proposal %s with %d votes"
            " and %d discussions",
            proposal.proposal_id,
            len(votes),
            len(discussions),
        )
        system_msg = self._build_judge_system_message(
            rules=game_manager.rules_manager.rules,
            game_state=game_manager.game_state,
            proposal=proposal,
            votes=votes,
            discussions=discussions,
            memory_content=memory_content,
        )
        self.turn_history = [system_msg]

    def get_veto(
        self,
        game_manager: "GameManager",
        proposal: "Proposal",
        votes: list["Vote"],
        discussions: list["Discussion"],
    ) -> JudgeVetoResponse:
        assert game_manager.game_state is not None
        assert game_manager.rules_manager is not None
        self._current_move_number = game_manager.game_state.move_number

        # Seed the shared system message, then append only the veto
        # instruction. A later call in this turn must not seed again.
        self._ensure_turn_history(game_manager, proposal, votes, discussions)
        veto_prompt = self.prompt_builder.build_judge_veto_prompt(
            game_state=game_manager.game_state,
        )
        self.turn_history.append(veto_prompt)

        logger.debug(
            "Requesting veto decision from model %s",
            self.model_config.api_model_id,
        )

        max_veto_retries = self.tuning.max_judge_veto_retries
        try:
            data = llm_retry_loop(
                history=self.turn_history,
                api_client=self.api_client,
                parse_fn=parse_judge_veto_response,
                max_retries=max_veto_retries,
                retry_template=llm_prompts.JUDGE_VETO_RETRY_TEMPLATE,
                actor_label=self._judge_label,
                action_description="deciding on a veto",
                log_usage=lambda result: self._log_usage(result, "judge_veto"),
                secondary_append=self._judge_turn_responses,
                prompt_call=PromptCall(
                    "Judge",
                    "judge_veto",
                    self._current_move_number,
                ),
            )
        except RuntimeError:
            logger.error(
                f"LLM Judge: Failed to generate valid veto decision after "
                f"{max_veto_retries} attempts."
            )
            raise RuntimeError(
                f"LLM Judge failed to generate a valid veto decision after "
                f"{max_veto_retries} attempts."
            )

        logger.info(
            "LLM Judge veto decision: %s | Reason: %s",
            "VETO" if data["veto"] else "ALLOW",
            data["reason"],
        )
        return {
            "veto": data["veto"],
            "reason": data["reason"],
            "private_thoughts": data["private_thoughts"],
        }

    def assess_scores(
        self,
        game_manager: "GameManager",
        players: list["BasePlayer"],
        proposal: "Proposal",
        votes: list["Vote"],
        discussions: list["Discussion"],
        proposal_passed: bool,
    ) -> JudgeScoreResponse:
        """Assess score adjustments using the accumulated turn history.

        When ``get_veto`` already ran, the system message is
        ``turn_history[0]`` and only the score prompt is appended. A
        failed vote skips ``get_veto``, leaving ``turn_history`` empty,
        so this method seeds that same system message first. It does
        not seed again when the prefix is already present.
        """
        assert game_manager.game_state is not None
        assert game_manager.rules_manager is not None
        _ = players

        self._current_move_number = game_manager.game_state.move_number

        # Failed votes never call get_veto. Seed the shared prefix
        # here when it is missing, then append only the score prompt.
        self._ensure_turn_history(game_manager, proposal, votes, discussions)
        score_prompt = self.prompt_builder.build_judge_score_prompt(
            proposal_passed=proposal_passed
        )
        self.turn_history.append(score_prompt)

        logger.debug(
            "Requesting score assessment from model %s (proposal %s)",
            self.model_config.api_model_id,
            "PASSED" if proposal_passed else "FAILED",
        )

        max_score_retries = self.tuning.max_judge_score_retries
        valid_players = list(game_manager.game_state.scores.keys())
        data = self._request_score_assessment(
            valid_players=valid_players,
            max_score_retries=max_score_retries,
            allow_roll_requests=True,
        )

        roll_records: list[RollRecord] = []
        requested_rolls = data["rolls"]
        if requested_rolls:
            roll_records = self._perform_score_rolls(
                game_manager, proposal, requested_rolls
            )
            follow_up = (
                self.prompt_builder.build_judge_score_after_rolls_prompt(
                    proposal_passed=proposal_passed,
                    rolls=roll_records,
                )
            )
            self.turn_history.append(follow_up)
            data = self._request_score_assessment(
                valid_players=valid_players,
                max_score_retries=max_score_retries,
                allow_roll_requests=False,
            )

        adjustments = data["score_adjustments"]
        if not adjustments:
            logger.info("LLM Judge proposed no score changes this turn.")
            response: JudgeScoreResponse = {
                "private_thoughts": data["private_thoughts"],
                "score_adjustments": [],
            }
            if roll_records:
                response["rolls"] = roll_records
            return response

        for adj in adjustments:
            logger.info(
                "LLM Judge proposed %s %+d points (%s)",
                adj["player"],
                adj["delta"],
                adj["reason"],
            )
        scored: JudgeScoreResponse = {
            "private_thoughts": data["private_thoughts"],
            "score_adjustments": adjustments,
        }
        if roll_records:
            scored["rolls"] = roll_records
        return scored

    def _request_score_assessment(
        self,
        *,
        valid_players: list[str],
        max_score_retries: int,
        allow_roll_requests: bool,
    ) -> ParseJudgeScoreResponse:
        """Run the score retry loop and return the parsed payload."""
        try:
            return llm_retry_loop(
                history=self.turn_history,
                api_client=self.api_client,
                parse_fn=lambda text: parse_judge_score_response(
                    text,
                    valid_players=valid_players,
                    allow_roll_requests=allow_roll_requests,
                ),
                max_retries=max_score_retries,
                retry_template=llm_prompts.JUDGE_SCORE_RETRY_TEMPLATE,
                actor_label=self._judge_label,
                action_description="assessing scores",
                log_usage=lambda result: self._log_usage(
                    result, "judge_score"
                ),
                secondary_append=self._judge_turn_responses,
                prompt_call=PromptCall(
                    "Judge",
                    "judge_score",
                    self._current_move_number,
                ),
            )
        except RuntimeError:
            logger.error(
                f"LLM Judge: Failed to generate valid score assessment after "
                f"{max_score_retries} attempts."
            )
            raise RuntimeError(
                f"LLM Judge failed to generate a valid score assessment after "
                f"{max_score_retries} attempts."
            )

    def _perform_score_rolls(
        self,
        game_manager: "GameManager",
        proposal: "Proposal",
        expressions: list[str],
    ) -> list[RollRecord]:
        """Evaluate requested roll expressions with the game RNG."""
        rng = rng_for_game(game_manager)
        records: list[RollRecord] = []
        move_number = (
            game_manager.game_state.move_number
            if game_manager.game_state is not None
            else self._current_move_number
        )
        for expression in expressions:
            try:
                result = rng.roll(expression)
            except DiceError as exc:
                raise RuntimeError(
                    f"Judge requested an invalid roll {expression!r}: {exc}"
                ) from exc
            record: RollRecord = {
                "expression": result.expression,
                "values": list(result.values),
                "total": result.total,
                "move_number": move_number,
                "proposer": proposal.proposer_name,
            }
            records.append(record)
            logger.info(
                "Engine rolled %s -> values %s, total %d (move %d, %s)",
                record["expression"],
                record["values"],
                record["total"],
                record["move_number"],
                record["proposer"],
            )
        if game_manager.game_state is not None:
            game_manager.game_state.rng_state = rng.export_state()
        return records

    def maintain_state(
        self,
        game_manager: "GameManager",
        proposal: "Proposal",
        original_rule_text: str | None,
        new_rule_text: str | None,
    ) -> StateUpdates:
        """
        LLM-powered state maintenance that updates GameState when rules change.

        Uses the accumulated turn history so the LLM reasons with full context
        of earlier judge decisions (veto and scores). Only the
        maintain_state prompt is appended. The ruleset and proposal
        context are already in turn_history from the first judge call
        this turn. The game loop calls this only after a passed proposal
        was not vetoed, so get_veto has already seeded that prefix.
        Includes retry logic for invalid responses.
        """
        assert game_manager.game_state is not None

        self._current_move_number = game_manager.game_state.move_number

        # Append only the maintain_state prompt. The shared prefix was
        # seeded by get_veto on this adopted-proposal path.
        from ..turn_structure import (
            TurnStructure,
            default_turn_structure,
            format_turn_structure,
        )

        structure = getattr(game_manager, "turn_structure", None)
        if not isinstance(structure, TurnStructure):
            structure = default_turn_structure()
        maintain_state_prompt = (
            self.prompt_builder.build_judge_maintain_state_prompt(
                proposal=proposal,
                original_rule_text=original_rule_text,
                new_rule_text=new_rule_text,
                game_state=game_manager.game_state,
                turn_structure_text=format_turn_structure(structure),
            )
        )
        self.turn_history.append(maintain_state_prompt)

        logger.debug(
            "Requesting state maintenance decision from model %s for "
            "proposal %s",
            self.model_config.api_model_id,
            proposal.proposal_id,
        )

        max_maintain_state_retries = (
            self.tuning.max_judge_maintain_state_retries
        )
        try:
            valid_players = list(game_manager.game_state.scores)

            def parse_fn(response_text: str) -> MaintainStateResponse:
                return parse_judge_maintain_state_response(
                    response_text, valid_players=valid_players
                )

            data = llm_retry_loop(
                history=self.turn_history,
                api_client=self.api_client,
                parse_fn=parse_fn,
                max_retries=max_maintain_state_retries,
                retry_template=llm_prompts.JUDGE_MAINTAIN_STATE_RETRY_TEMPLATE,
                actor_label=self._judge_label,
                action_description="maintaining game state",
                log_usage=lambda result: self._log_usage(
                    result, "judge_maintain_state"
                ),
                secondary_append=self._judge_turn_responses,
                prompt_call=PromptCall(
                    "Judge",
                    "judge_maintain_state",
                    self._current_move_number,
                ),
            )
        except RuntimeError:
            logger.error(
                f"LLM Judge: Failed to generate valid maintain_state decision "
                f"after {max_maintain_state_retries} attempts."
            )
            raise RuntimeError(
                "LLM Judge failed to generate a valid maintain_state "
                f"decision after {max_maintain_state_retries} attempts."
            )

        # Build StateUpdates from parsed data
        state_updates: StateUpdates = {}
        if data["flags"]:
            state_updates["flags"] = data["flags"]
        target_score_val = data["target_score"]
        if target_score_val is not None:
            state_updates["target_score"] = target_score_val
        vote_counts_val = data.get("vote_counts") or {}
        if vote_counts_val:
            state_updates["vote_counts"] = vote_counts_val
        turn_structure_val = data.get("turn_structure")
        if turn_structure_val is not None:
            state_updates["turn_structure"] = turn_structure_val

        if state_updates:
            logger.info(
                "LLM Judge recommends state updates: %s", state_updates
            )
        else:
            logger.info("LLM Judge recommends no state changes.")

        return state_updates

    def update_memory(self) -> None:
        """Update the judge's persistent memory file after a completed turn.

        Sends turn_history (which already contains the cached system prefix,
        full context, and all judge reasoning) plus the memory update prompt.
        The system message is the one seeded by the first judge call this
        turn (get_veto, or assess_scores when the vote failed), so a later
        provider call can reuse that prefix. A withdrawn proposal never
        reaches get_veto or assess_scores. The game loop still calls this
        method, but ``_judge_turn_responses`` is empty, so it returns
        before sending a prompt or writing memory. That empty cache is
        the designed withdrawal path, so the skip is logged at debug
        rather than as a warning.

        This method is a no-op when ``memory_manager`` is ``None``.
        """
        if self.memory_manager is None:
            return

        logger.info(
            f"⚖️ Judge ({self.model_config.api_model_id}) is remembering..."
        )

        if not self._judge_turn_responses:
            logger.debug(
                "Judge: no turn responses this turn; skipping memory update"
            )
            return

        character_limit = self.memory_manager.max_characters or 0
        if character_limit:
            update_prompt = llm_prompts.MEMORY_UPDATE_PROMPT_WITH_LIMIT.format(
                character_limit=character_limit
            )
        else:
            update_prompt = llm_prompts.MEMORY_UPDATE_PROMPT

        # Use accumulated turn history (system + full context + all judge
        # reasoning) plus the memory update prompt. The system message is
        # the prefix seeded earlier this turn, so this call can reuse it
        # rather than paying to write a new cache block.
        messages = self.turn_history + [
            ChatMessage(role="user", content=update_prompt)
        ]
        log_prompt_input(
            participant="Judge",
            call_type="memory_update",
            move_number=self._current_move_number,
            attempt=1,
            messages=messages,
        )

        try:
            result = self.api_client.get_completion(
                messages, use_cache_control=False
            )
        except UsageBudgetExceeded as exc:
            log_refused_attempts(
                exc, lambda r: self._log_usage(r, "memory_update")
            )
            raise
        self._log_usage(result, "memory_update")
        result.check_provider_stop()
        response = result.text

        if response is None:
            logger.warning(
                "Judge: memory update API call failed, keeping old memory"
            )
            return

        if len(response.strip()) < 50:
            logger.warning(
                f"Judge: memory update response too short "
                f"({len(response.strip())} chars), keeping old memory"
            )
            return

        self.memory_manager.write("Judge", response)
