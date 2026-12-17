"""Apply a MODIFY revision without importing the game engine.

This module depends only on data models and the revision parser.
``llm_player`` imports it at module load, so it must not import
``core`` (that package imports the game loop, which imports the
player).
"""

from ..data_models import Proposal, ProposalType
from ..llm.parsers import RevisionResponse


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
