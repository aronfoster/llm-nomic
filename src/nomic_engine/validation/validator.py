"""
Proposal validation logic.

This module contains functions for validating proposal legality
using side-effect-free dry runs.
"""

import logging

from ..core.game_manager import GameManager
from ..core.rules_manager import RulesManager
from ..data_models import Proposal, ProposalType
from ..llm.parsers import RevisionResponse

logger = logging.getLogger(__name__)


def validate_proposal(
    proposal: Proposal, player_name: str, game_manager: GameManager
) -> tuple[bool, str]:
    """
    Validate proposal legality using a side-effect-free dry run.

    This function performs validation by applying the proposal to a
    temporary copy of the rules, ensuring the real rules are never
    modified during validation.

    Args:
        proposal: The proposal to validate (must have proposal_id set)
        player_name: The name of the player making the proposal
        game_manager: The GameManager instance for accessing game state
            and rules

    Returns:
        Tuple of (is_valid, error_message)
        - is_valid: True if proposal is legal, False otherwise
        - error_message: Empty string if valid, error description if
          invalid
    """
    assert game_manager.game_state is not None
    assert game_manager.rules_manager is not None

    try:
        # Validate that proposer_name matches the player
        if proposal.proposer_name != player_name:
            return (
                False,
                f"Player {player_name} submitted an illegal proposal "
                f"attributed to {proposal.proposer_name}.",
            )

        # Create deep copies of all rules (Pydantic model_copy)
        rules_copy = [
            rule.model_copy(deep=True)
            for rule in game_manager.rules_manager.rules
        ]

        # Create a temporary RulesManager for validation
        temp_rules_manager = RulesManager(rules=rules_copy)

        # Try to apply the proposal on the TEMP manager
        # The real rules_manager is never touched
        temp_rules_manager.apply_proposal(proposal)

        # If we get here, the proposal is valid
        logger.info(
            f"Proposal validation passed for ID {proposal.proposal_id}"
        )
        return (True, "")

    except ValueError as e:
        logger.warning(f"Illegal proposal from {player_name}: {e}")
        return (False, str(e))


def apply_modify_revision(
    proposal: Proposal, revision: RevisionResponse
) -> Proposal:
    """Return the proposal a MODIFY revision puts to a vote.

    ``revision["type"]`` is the operation. It is copied onto the
    proposal before voting. ``new_text`` replaces the current text when
    the revision provides it. REPEAL and TRANSMUTE carry no rule text,
    so a null ``new_text`` clears any previous text. The target rule
    stays the original target.

    A REPEAL or TRANSMUTE that still has rule text, or an ADD or AMEND
    that has none, raises. The caller retries that response. Nothing
    here reads the rationale to choose an operation.

    Args:
        proposal: The proposal before this revision.
        revision: A parsed MODIFY revision with an explicit type.

    Returns:
        A new proposal with the revision applied.

    Raises:
        ValueError: The revision names no type, or the resulting type,
            target, and text cannot be voted on together.
    """
    type_name = revision["type"]
    if type_name is None:
        raise ValueError(
            "MODIFY requires an explicit type "
            "(ADD, AMEND, REPEAL, or TRANSMUTE). "
            "The operation is not inferred from the rationale."
        )

    revised = proposal.model_copy()
    revised.type = ProposalType(type_name)
    revised.private_thoughts = revision["private_thoughts"]
    new_text = revision["new_text"]
    rationale = revision["rationale"]
    if revised.type in (ProposalType.REPEAL, ProposalType.TRANSMUTE):
        if new_text is not None:
            raise ValueError(
                f"{revised.type.value.upper()} revisions must not have "
                "new_text. Set new_text to null, or set type to AMEND "
                "and provide the amendment text. The type is not "
                "inferred from the rationale."
            )
        revised.new_text = None
    elif new_text is not None:
        revised.new_text = new_text
    if rationale:
        revised.rationale = rationale
    _require_consistent_operation(revised)
    return revised


def _require_consistent_operation(proposal: Proposal) -> None:
    """Reject a proposal whose type, target, and text disagree.

    Args:
        proposal: The proposal that would be voted on.

    Raises:
        ValueError: The combination cannot be applied.
    """
    text = proposal.new_text
    has_text = isinstance(text, str) and bool(text.strip())
    target = proposal.target_rule_id
    if proposal.type == ProposalType.ADD:
        if target is not None:
            raise ValueError(
                "ADD revisions must not have a target_rule_id. "
                "A revision keeps the current target. Withdraw and "
                "propose an ADD, or choose a type that uses the "
                f"current target ({target})."
            )
        if not has_text:
            raise ValueError(
                "ADD revisions must include new_text. "
                "The resulting proposal has no rule text."
            )
        return
    if proposal.type == ProposalType.AMEND:
        if not target:
            raise ValueError("AMEND revisions must have a target_rule_id.")
        if not has_text:
            raise ValueError(
                "AMEND revisions must include new_text. "
                "The resulting proposal has no rule text. "
                "The type is not inferred from the rationale."
            )
        return
    if not target:
        raise ValueError(
            f"{proposal.type.value} revisions must have a target_rule_id."
        )
    if text is not None:
        raise ValueError(
            f"{proposal.type.value} revisions must not have new_text."
        )
