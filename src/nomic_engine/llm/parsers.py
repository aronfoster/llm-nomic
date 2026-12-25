"""
Parsers for LLM response formats.

This module handles parsing and validating LLM responses,
particularly for the vote action which requires strict JSON format.
"""

import json
import logging
from typing import Any, Literal, TypedDict

from ..judge_contracts import ScoreAdjustment
from ..rng import MAX_ROLLS_PER_REQUEST, DiceError, parse_expression
from ..votes import (
    primary_vote_choice,
    validate_vote_count,
    validate_vote_counts,
)

logger = logging.getLogger(__name__)


class VoteResponse(TypedDict):
    """Return type for parse_vote_response."""

    private_thoughts: str
    public_reason: str
    vote: Literal["YES", "NO", "ABSTAIN"]
    yes_votes: int
    no_votes: int
    abstain_votes: int


class DiscussionResponse(TypedDict):
    """Return type for parse_discussion_response."""

    private_thoughts: str
    discussion_text: str


class ProposalResponse(TypedDict):
    """Return type for parse_proposal_response."""

    private_thoughts: str
    type: Literal["Add", "Amend", "Repeal", "Transmute"]
    rationale: str
    target_rule_id: str | None
    new_text: str | None


OperationName = Literal["Add", "Amend", "Repeal", "Transmute"]

_OPERATION_TYPES: dict[str, OperationName] = {
    "ADD": "Add",
    "AMEND": "Amend",
    "REPEAL": "Repeal",
    "TRANSMUTE": "Transmute",
}


class RevisionResponse(TypedDict):
    """Return type for parse_revision_response.

    ``type`` is the operation a MODIFY revision will put to a vote.
    It is None for KEEP and WITHDRAW. The engine does not infer an
    operation from the rationale.
    """

    private_thoughts: str
    action: Literal["KEEP", "MODIFY", "WITHDRAW"]
    type: OperationName | None
    new_text: str | None
    rationale: str | None


class ParseJudgeVetoResponse(TypedDict):
    """Return type for parse_judge_veto_response."""

    private_thoughts: str
    veto: bool
    reason: str


class ParseJudgeScoreResponse(TypedDict):
    """Return type for parse_judge_score_response."""

    private_thoughts: str
    score_adjustments: list[ScoreAdjustment]
    rolls: list[str]


class MaintainStateResponse(TypedDict):
    """Return type for parse_judge_maintain_state_response."""

    private_thoughts: str
    flags: dict[str, Any]
    target_score: int | None
    vote_counts: dict[str, int]
    turn_structure: dict[str, Any] | None


def _parse_operation_type(raw: object) -> OperationName:
    """Normalize a proposal operation name.

    Args:
        raw: The JSON ``type`` value.

    Returns:
        The ``ProposalType`` value (``Add``, ``Amend``, ``Repeal``,
        or ``Transmute``).

    Raises:
        ValueError: ``raw`` is not one of the four operations.
    """
    if not isinstance(raw, str):
        raise ValueError(f"type must be a string, got {type(raw).__name__}.")
    normalized = raw.upper()
    if normalized not in _OPERATION_TYPES:
        valid = "ADD, AMEND, REPEAL, TRANSMUTE"
        raise ValueError(
            f"Invalid type value: '{raw}'. "
            f"Must be one of: {valid} (case-insensitive)."
        )
    return _OPERATION_TYPES[normalized]


def _extract_json_string(text: str) -> str:
    """
    Extract JSON object from text that may contain surrounding content.

    Many LLMs wrap JSON output in markdown code blocks or include
    conversational text. This function extracts the JSON substring
    by finding the first '{' and last '}' characters.

    Args:
        text: The raw text that may contain a JSON object.

    Returns:
        The extracted JSON substring if braces are found in valid positions,
        otherwise returns the original text unchanged.
    """
    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and start < end:
        return text[start : end + 1]

    return text


def _normalize_vote_choice(
    vote_value: object,
) -> Literal["YES", "NO", "ABSTAIN"]:
    """Normalize a YES/NO/ABSTAIN token."""
    if not isinstance(vote_value, str):
        raise ValueError(
            f"Vote must be a string, got {type(vote_value).__name__}."
        )
    vote_normalized = vote_value.upper()
    vote_lit_map: dict[str, Literal["YES", "NO", "ABSTAIN"]] = {
        "YES": "YES",
        "NO": "NO",
        "ABSTAIN": "ABSTAIN",
    }
    if vote_normalized not in vote_lit_map:
        raise ValueError(
            f"Invalid vote value: '{vote_value}'. "
            f"Must be one of: {', '.join(vote_lit_map)} (case-insensitive)."
        )
    return vote_lit_map[vote_normalized]


def _parse_ballot_counts(
    ballot: object, vote_count: int
) -> tuple[int, int, int]:
    """Validate a split ballot whose counts sum to ``vote_count``."""
    if not isinstance(ballot, dict):
        raise ValueError(
            "ballot must be an object with YES, NO, and ABSTAIN counts."
        )
    extra = [
        key
        for key in ballot
        if str(key).upper()
        not in {
            "YES",
            "NO",
            "ABSTAIN",
        }
    ]
    if extra:
        raise ValueError(
            "ballot may only contain YES, NO, and ABSTAIN counts."
        )

    counts = {"YES": 0, "NO": 0, "ABSTAIN": 0}
    seen: set[str] = set()
    for raw_key, raw_value in ballot.items():
        key = str(raw_key).upper()
        if key in seen:
            raise ValueError(f"ballot repeats the {key} count.")
        seen.add(key)
        counts[key] = validate_vote_count(raw_value, label=f"ballot {key}")

    total = counts["YES"] + counts["NO"] + counts["ABSTAIN"]
    if total != vote_count:
        raise ValueError(
            f"ballot counts sum to {total}, but you hold {vote_count} "
            "vote(s). Cast exactly that many votes."
        )
    return counts["YES"], counts["NO"], counts["ABSTAIN"]


def parse_vote_response(
    response_text: str, vote_count: int = 1
) -> VoteResponse:
    """
    Parse and validate a vote response from an LLM.

    Expected JSON format when the player holds one vote:
    {
        "private_thoughts": "Strategic analysis...",
        "public_reason": "Explanation for other players...",
        "vote": "YES" | "NO" | "ABSTAIN"
    }

    When the player holds more than one vote, ``vote`` may still be a
    single direction (all votes go that way) or the response may include
    a ``ballot`` object whose YES/NO/ABSTAIN counts sum to the allowance.

    Args:
        response_text: The raw text response from the LLM.
        vote_count: How many votes this player currently holds. Defaults
            to 1 so existing callers keep the historical format.

    Returns:
        A validated VoteResponse with keys: vote, public_reason,
        private_thoughts, yes_votes, no_votes, abstain_votes

    Raises:
        ValueError: If the response is not valid JSON, missing required keys,
                   or contains invalid values. Error messages are descriptive
                   to aid debugging and can be sent back to the LLM.
    """
    vote_count = validate_vote_count(vote_count, label="vote_count")
    if vote_count < 1:
        raise ValueError(
            "parse_vote_response requires a positive vote_count; "
            "players with 0 votes are not asked to vote."
        )
    # Step 1: Extract JSON from potential markdown/conversational wrapping
    cleaned_text = _extract_json_string(response_text)

    # Step 2: Parse JSON
    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Response is not valid JSON. Error: {e}. "
            f"Expected a JSON object with keys: private_thoughts, "
            f"public_reason, vote."
        )

    # Step 3: Validate that it's a dictionary
    if not isinstance(data, dict):
        raise ValueError(
            f"Response must be a JSON object (dict), "
            f"got {type(data).__name__}."
        )

    # Step 4: Validate required keys. One-vote players keep the
    # historical vote key. Multi-vote players may send vote or ballot.
    required_keys = ["public_reason", "private_thoughts"]
    if vote_count == 1:
        required_keys = ["vote", "public_reason", "private_thoughts"]
    missing_keys = [key for key in required_keys if key not in data]
    if missing_keys:
        raise ValueError(
            f"Missing required key(s): {', '.join(missing_keys)}. "
            f"Required keys are: {', '.join(required_keys)}."
        )

    if vote_count == 1 and "ballot" in data:
        raise ValueError(
            'Players with 1 vote must use the single "vote" field, '
            "not a ballot."
        )

    yes_votes = 0
    no_votes = 0
    abstain_votes = 0
    vote_lit: Literal["YES", "NO", "ABSTAIN"]

    if vote_count == 1:
        vote_lit = _normalize_vote_choice(data["vote"])
        if vote_lit == "YES":
            yes_votes = 1
        elif vote_lit == "NO":
            no_votes = 1
        else:
            abstain_votes = 1
    elif "ballot" in data:
        yes_votes, no_votes, abstain_votes = _parse_ballot_counts(
            data["ballot"], vote_count
        )
        if "vote" in data:
            declared = _normalize_vote_choice(data["vote"])
            unanimous = (
                (declared == "YES" and yes_votes == vote_count)
                or (declared == "NO" and no_votes == vote_count)
                or (declared == "ABSTAIN" and abstain_votes == vote_count)
            )
            if not unanimous:
                raise ValueError(
                    "vote and ballot disagree. Omit vote when splitting "
                    "votes across YES, NO, and ABSTAIN."
                )
        vote_lit = primary_vote_choice(yes_votes, no_votes, abstain_votes)
    elif "vote" in data:
        vote_lit = _normalize_vote_choice(data["vote"])
        if vote_lit == "YES":
            yes_votes = vote_count
        elif vote_lit == "NO":
            no_votes = vote_count
        else:
            abstain_votes = vote_count
    else:
        raise ValueError(
            "Missing required key(s): vote or ballot. Players with "
            f"{vote_count} votes must cast all of them."
        )

    # Step 6: Validate that public_reason and private_thoughts are strings
    if not isinstance(data["public_reason"], str):
        raise ValueError(
            f"public_reason must be a string, "
            f"got {type(data['public_reason']).__name__}."
        )

    if not isinstance(data["private_thoughts"], str):
        raise ValueError(
            f"private_thoughts must be a string, "
            f"got {type(data['private_thoughts']).__name__}."
        )

    private_thoughts: str = data["private_thoughts"]
    public_reason: str = data["public_reason"]
    return VoteResponse(
        private_thoughts=private_thoughts,
        public_reason=public_reason,
        vote=vote_lit,
        yes_votes=yes_votes,
        no_votes=no_votes,
        abstain_votes=abstain_votes,
    )


def parse_discussion_response(response_text: str) -> DiscussionResponse:
    """
    Parse and validate a discussion response from an LLM.

    Expected JSON format:
    {
        "private_thoughts": "Strategic analysis...",
        "discussion_text": "Public comment for other players..."
    }

    Args:
        response_text: The raw text response from the LLM.

    Returns:
        A validated DiscussionResponse with keys: private_thoughts,
        discussion_text

    Raises:
        ValueError: If the response is not valid JSON, missing required keys,
                   or contains invalid values. Error messages are descriptive
                   to aid debugging and can be sent back to the LLM.
    """
    # Step 1: Extract JSON from potential markdown/conversational wrapping
    cleaned_text = _extract_json_string(response_text)

    # Step 2: Parse JSON
    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Response is not valid JSON. Error: {e}. "
            f"Expected a JSON object with keys: private_thoughts, "
            f"discussion_text."
        )

    # Step 3: Validate that it's a dictionary
    if not isinstance(data, dict):
        raise ValueError(
            f"Response must be a JSON object (dict), "
            f"got {type(data).__name__}."
        )

    # Step 4: Validate required keys
    required_keys = ["private_thoughts", "discussion_text"]
    missing_keys = [key for key in required_keys if key not in data]
    if missing_keys:
        raise ValueError(
            f"Missing required key(s): {', '.join(missing_keys)}. "
            f"Required keys are: {', '.join(required_keys)}."
        )

    # Step 5: Validate that both fields are strings
    if not isinstance(data["private_thoughts"], str):
        raise ValueError(
            f"private_thoughts must be a string, "
            f"got {type(data['private_thoughts']).__name__}."
        )

    if not isinstance(data["discussion_text"], str):
        raise ValueError(
            f"discussion_text must be a string, "
            f"got {type(data['discussion_text']).__name__}."
        )

    private_thoughts: str = data["private_thoughts"]
    discussion_text: str = data["discussion_text"]
    return DiscussionResponse(
        private_thoughts=private_thoughts,
        discussion_text=discussion_text,
    )


def parse_proposal_response(response_text: str) -> ProposalResponse:
    """
    Parse and validate a proposal response from an LLM.

    Expected JSON format:
    {
        "private_thoughts": "Strategic analysis...",
        "type": "ADD" | "AMEND" | "REPEAL" | "TRANSMUTE",
        "target_rule_id": "201" | null,
        "new_text": "Rule text..." | null,
        "rationale": "Public explanation..."
    }

    Args:
        response_text: The raw text response from the LLM.

    Returns:
        A validated ProposalResponse with keys: private_thoughts, type,
        target_rule_id, new_text, rationale

    Raises:
        ValueError: If the response is not valid JSON, missing required keys,
                   contains invalid values, or violates game logic constraints.
                   Error messages are descriptive to aid debugging and can be
                   sent back to the LLM.
    """
    # Step 1: Extract JSON from potential markdown/conversational wrapping
    cleaned_text = _extract_json_string(response_text)

    # Step 2: Parse JSON
    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Response is not valid JSON. Error: {e}. "
            f"Expected a JSON object with keys: private_thoughts, type, "
            f"target_rule_id, new_text, rationale."
        )

    # Step 3: Validate that it's a dictionary
    if not isinstance(data, dict):
        raise ValueError(
            f"Response must be a JSON object (dict), "
            f"got {type(data).__name__}."
        )

    # Step 4: Validate required keys (always required)
    required_keys = ["private_thoughts", "type", "rationale"]
    missing_keys = [key for key in required_keys if key not in data]
    if missing_keys:
        raise ValueError(
            f"Missing required key(s): {', '.join(missing_keys)}. "
            f"Required keys are: private_thoughts, type, target_rule_id, "
            f"new_text, rationale."
        )

    # Step 5: Validate type value (case-insensitive)
    type_lit = _parse_operation_type(data["type"])
    proposal_type_upper = type_lit.upper()

    # Step 6: Validate that private_thoughts and rationale are strings
    if not isinstance(data["private_thoughts"], str):
        raise ValueError(
            f"private_thoughts must be a string, "
            f"got {type(data['private_thoughts']).__name__}."
        )

    if not isinstance(data["rationale"], str):
        raise ValueError(
            f"rationale must be a string, "
            f"got {type(data['rationale']).__name__}."
        )

    # Step 7: Validate target_rule_id type (string or null)
    target_rule_id = data.get("target_rule_id")
    if target_rule_id is not None and not isinstance(target_rule_id, str):
        raise ValueError(
            f"target_rule_id must be a string or null, "
            f"got {type(target_rule_id).__name__}."
        )

    # Step 8: Validate new_text type (string or null)
    new_text = data.get("new_text")
    if new_text is not None and not isinstance(new_text, str):
        raise ValueError(
            f"new_text must be a string or null, "
            f"got {type(new_text).__name__}."
        )

    # Step 9: CRITICAL Game Logic Validation
    # Use the uppercase version for comparisons
    proposal_type_upper = proposal_type_upper  # Already defined above

    if proposal_type_upper == "ADD":
        # ADD: new_text is required, target_rule_id must be None
        if not new_text:
            raise ValueError(
                "Missing 'new_text' for ADD proposal. "
                "ADD proposals must include the text of the new rule."
            )
        if target_rule_id is not None:
            # Clear it rather than error - the LLM might have included it
            # But log this is a deviation from spec - actually, let's be strict
            raise ValueError(
                "ADD proposals must not have a 'target_rule_id'. "
                "Set target_rule_id to null for ADD proposals."
            )

    elif proposal_type_upper == "AMEND":
        # AMEND: target_rule_id AND new_text are required
        if not target_rule_id:
            raise ValueError(
                "Missing 'target_rule_id' for AMEND proposal. "
                "AMEND proposals must specify which rule to modify."
            )
        if not new_text:
            raise ValueError(
                "Missing 'new_text' for AMEND proposal. "
                "AMEND proposals must include the new rule text."
            )

    elif proposal_type_upper == "REPEAL":
        # REPEAL: target_rule_id is required, new_text should be null
        if not target_rule_id:
            raise ValueError(
                "Missing 'target_rule_id' for REPEAL proposal. "
                "REPEAL proposals must specify which rule to delete."
            )
        if new_text is not None:
            raise ValueError(
                "REPEAL proposals must not have 'new_text'. "
                "Set new_text to null for REPEAL proposals."
            )

    elif proposal_type_upper == "TRANSMUTE":
        # TRANSMUTE: target_rule_id is required, new_text should be null
        if not target_rule_id:
            raise ValueError(
                "Missing 'target_rule_id' for TRANSMUTE proposal. "
                "TRANSMUTE proposals must specify which rule to transmute."
            )
        if new_text is not None:
            raise ValueError(
                "TRANSMUTE proposals must not have 'new_text'. "
                "Set new_text to null for TRANSMUTE proposals."
            )

    private_thoughts_p: str = data["private_thoughts"]
    rationale: str = data["rationale"]
    target_rule_id_val: str | None = target_rule_id
    new_text_val: str | None = new_text
    return ProposalResponse(
        private_thoughts=private_thoughts_p,
        type=type_lit,
        rationale=rationale,
        target_rule_id=target_rule_id_val,
        new_text=new_text_val,
    )


def parse_judge_veto_response(
    response_text: str,
) -> ParseJudgeVetoResponse:
    """Parse and validate a veto decision from the Judge LLM."""

    cleaned_text = _extract_json_string(response_text)

    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as e:
        raise ValueError(
            "Response is not valid JSON for judge veto. "
            f"Error: {e}. Expected keys: private_thoughts, veto, reason."
        )

    if not isinstance(data, dict):
        raise ValueError(
            "Judge veto response must be a JSON object with keys: "
            "private_thoughts, veto, reason."
        )

    required_keys = ["private_thoughts", "veto", "reason"]
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(
            "Missing required key(s) in judge veto response: "
            f"{', '.join(missing)}."
        )

    if not isinstance(data["private_thoughts"], str):
        raise ValueError("private_thoughts must be a string.")

    if not isinstance(data["reason"], str):
        raise ValueError("reason must be a string.")

    veto_value = data["veto"]
    if not isinstance(veto_value, bool):
        raise ValueError("veto must be a boolean (true or false).")

    private_thoughts: str = data["private_thoughts"]
    reason: str = data["reason"]
    veto: bool = veto_value
    return ParseJudgeVetoResponse(
        private_thoughts=private_thoughts,
        veto=veto,
        reason=reason,
    )


def parse_judge_score_response(
    response_text: str,
    valid_players: list[str],
    *,
    allow_roll_requests: bool = True,
) -> ParseJudgeScoreResponse:
    """Parse and validate score adjustments from the Judge LLM.

    ``rolls`` is optional so older responses that only return
    ``private_thoughts`` and ``score_adjustments`` still parse.
    """

    cleaned_text = _extract_json_string(response_text)

    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as e:
        raise ValueError(
            "Response is not valid JSON for judge scoring. "
            f"Error: {e}. Expected keys: private_thoughts, score_adjustments."
        )

    if not isinstance(data, dict):
        raise ValueError(
            "Judge score response must be a JSON object with keys: "
            "private_thoughts, score_adjustments."
        )

    required_keys = ["private_thoughts", "score_adjustments"]
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(
            "Missing required key(s) in judge score response: "
            f"{', '.join(missing)}."
        )

    if not isinstance(data["private_thoughts"], str):
        raise ValueError("private_thoughts must be a string.")

    adjustments = data["score_adjustments"]
    if not isinstance(adjustments, list):
        raise ValueError("score_adjustments must be a list.")

    typed_adjustments: list[ScoreAdjustment] = []
    for idx, adj in enumerate(adjustments):
        if not isinstance(adj, dict):
            raise ValueError(
                f"Adjustment #{idx + 1} must be an object with player, "
                "delta, reason."
            )

        for key in ["player", "delta", "reason"]:
            if key not in adj:
                raise ValueError(
                    f"Adjustment #{idx + 1} is missing required key: {key}."
                )

        if not isinstance(adj["player"], str):
            raise ValueError(f"Adjustment #{idx + 1} player must be a string.")

        if adj["player"] not in valid_players:
            raise ValueError(
                f"Adjustment #{idx + 1} references unknown player "
                f"'{adj['player']}'. Valid players: "
                f"{', '.join(valid_players)}."
            )

        if not isinstance(adj["delta"], int):
            raise ValueError(
                f"Adjustment #{idx + 1} delta must be an integer."
            )

        if not isinstance(adj["reason"], str):
            raise ValueError(f"Adjustment #{idx + 1} reason must be a string.")

        player: str = adj["player"]
        delta: int = adj["delta"]
        adj_reason: str = adj["reason"]
        typed_adjustments.append(
            ScoreAdjustment(player=player, delta=delta, reason=adj_reason)
        )

    typed_rolls = _parse_score_roll_requests(
        data.get("rolls", []),
        allow_roll_requests=allow_roll_requests,
    )
    if typed_rolls and typed_adjustments:
        raise ValueError(
            "When requesting rolls, score_adjustments must be empty. "
            "The engine will return the roll results and ask for scores."
        )

    private_thoughts_s: str = data["private_thoughts"]
    return ParseJudgeScoreResponse(
        private_thoughts=private_thoughts_s,
        score_adjustments=typed_adjustments,
        rolls=typed_rolls,
    )


def _parse_score_roll_requests(
    rolls_raw: object,
    *,
    allow_roll_requests: bool,
) -> list[str]:
    """Validate optional roll-request expressions from a score reply."""
    if rolls_raw is None:
        rolls_raw = []
    if not isinstance(rolls_raw, list):
        raise ValueError("rolls must be a list of dice expressions.")
    if len(rolls_raw) > MAX_ROLLS_PER_REQUEST:
        raise ValueError(
            "Too many roll expressions: "
            f"{len(rolls_raw)} exceeds the limit of "
            f"{MAX_ROLLS_PER_REQUEST}."
        )
    typed_rolls: list[str] = []
    for idx, expr in enumerate(rolls_raw):
        if not isinstance(expr, str):
            raise ValueError(
                f"Roll #{idx + 1} must be a dice expression string."
            )
        try:
            parse_expression(expr)
        except DiceError as exc:
            raise ValueError(
                f"Roll #{idx + 1} is not a valid dice expression: {exc}"
            ) from exc
        typed_rolls.append(expr.strip())
    if typed_rolls and not allow_roll_requests:
        raise ValueError(
            "Do not request more rolls after the engine has already "
            "returned roll results."
        )
    return typed_rolls


def parse_revision_response(response_text: str) -> RevisionResponse:
    """
    Parse and validate a revision response from an LLM.

    Expected JSON format:
    {
        "private_thoughts": "Strategic analysis...",
        "action": "KEEP" | "MODIFY" | "WITHDRAW",
        "type": "ADD" | "AMEND" | "REPEAL" | "TRANSMUTE" | null,
        "new_text": "New rule text..." | null,
        "rationale": "New rationale..." | null
    }

    MODIFY must name ``type``. That type is the operation. KEEP and
    WITHDRAW set ``type`` to null. A REPEAL or TRANSMUTE with new_text
    is invalid. The rationale is not an operation.

    Args:
        response_text: The raw text response from the LLM.

    Returns:
        A validated RevisionResponse with keys: private_thoughts, action,
        new_text, rationale

    Raises:
        ValueError: If the response is not valid JSON, missing required keys,
                   contains invalid values, or violates revision logic
                   constraints. Error messages are descriptive to aid debugging
                   and can be sent back to the LLM.
    """
    # Step 1: Extract JSON from potential markdown/conversational wrapping
    cleaned_text = _extract_json_string(response_text)

    # Step 2: Parse JSON
    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Response is not valid JSON. Error: {e}. "
            f"Expected a JSON object with keys: private_thoughts, action, "
            f"type, new_text, rationale."
        )

    # Step 3: Validate that it's a dictionary
    if not isinstance(data, dict):
        raise ValueError(
            f"Response must be a JSON object (dict), "
            f"got {type(data).__name__}."
        )

    # Step 4: Validate required keys
    required_keys = ["private_thoughts", "action"]
    missing_keys = [key for key in required_keys if key not in data]
    if missing_keys:
        raise ValueError(
            f"Missing required key(s): {', '.join(missing_keys)}. "
            f"Required keys are: private_thoughts, action, type, "
            f"new_text, rationale."
        )

    # Step 5: Validate action value (case-insensitive)
    action_value = data["action"]
    if not isinstance(action_value, str):
        raise ValueError(
            f"action must be a string, got {type(action_value).__name__}."
        )

    # Normalize to uppercase for validation
    action_normalized = action_value.upper()
    action_lit_map: dict[str, Literal["KEEP", "MODIFY", "WITHDRAW"]] = {
        "KEEP": "KEEP",
        "MODIFY": "MODIFY",
        "WITHDRAW": "WITHDRAW",
    }
    if action_normalized not in action_lit_map:
        raise ValueError(
            f"Invalid action value: '{action_value}'. "
            f"Must be one of: {', '.join(action_lit_map)} (case-insensitive)."
        )

    action_lit = action_lit_map[action_normalized]

    # Step 6: Validate that private_thoughts is a string
    if not isinstance(data["private_thoughts"], str):
        raise ValueError(
            f"private_thoughts must be a string, "
            f"got {type(data['private_thoughts']).__name__}."
        )

    # Step 7: Validate new_text type (string or null)
    new_text = data.get("new_text")
    if new_text is not None and not isinstance(new_text, str):
        raise ValueError(
            f"new_text must be a string or null, "
            f"got {type(new_text).__name__}."
        )
    if isinstance(new_text, str) and not new_text.strip():
        raise ValueError("new_text must be a non-empty string or null.")

    # Step 8: Validate rationale type (string or null)
    rationale = data.get("rationale")
    if rationale is not None and not isinstance(rationale, str):
        raise ValueError(
            f"rationale must be a string or null, "
            f"got {type(rationale).__name__}."
        )

    # Step 9: The operation is explicit. Prose does not choose it.
    raw_type = data.get("type")
    operation: OperationName | None
    if raw_type is None:
        operation = None
    else:
        operation = _parse_operation_type(raw_type)

    if action_normalized == "MODIFY":
        if operation is None:
            raise ValueError(
                "MODIFY requires an explicit 'type' "
                "(ADD, AMEND, REPEAL, or TRANSMUTE). "
                "The operation is not inferred from the rationale."
            )
        if operation in ("Repeal", "Transmute") and new_text is not None:
            raise ValueError(
                f"{operation.upper()} revisions must not have 'new_text'. "
                "Set new_text to null, or set type to AMEND and provide "
                "the amendment text. The type is not inferred from the "
                "rationale."
            )
        # MODIFY: At least one of new_text or rationale must be provided
        if not new_text and not rationale:
            raise ValueError(
                "MODIFY action requires at least one of 'new_text' or "
                "'rationale' to be provided. If you want to keep the "
                "proposal unchanged, use 'KEEP' instead."
            )
    elif operation is not None:
        raise ValueError(
            f"{action_lit} must set 'type' to null. "
            "Only MODIFY names an operation."
        )

    private_thoughts_r: str = data["private_thoughts"]
    new_text_r: str | None = new_text
    rationale_r: str | None = rationale
    return RevisionResponse(
        private_thoughts=private_thoughts_r,
        action=action_lit,
        type=operation,
        new_text=new_text_r,
        rationale=rationale_r,
    )


def parse_judge_maintain_state_response(
    response_text: str,
    valid_players: list[str] | None = None,
) -> MaintainStateResponse:
    """
    Parse and validate a maintain_state response from the Judge LLM.

    Expected JSON format:
    {
        "private_thoughts": "Reasoning about state changes...",
        "flags": {"vote_mode": "majority"},  # or {}
        "target_score": 100,  # or null
        "vote_counts": {"Ada": 2},  # optional; omit or {} to leave unchanged
        "turn_structure": null  # or {"steps": [...]}
    }

    Args:
        response_text: The raw text response from the LLM.

    Returns:
        A validated MaintainStateResponse with keys: private_thoughts,
        flags, target_score, vote_counts, turn_structure

    Raises:
        ValueError: If the response is not valid JSON, missing required
            keys, contains invalid values, or violates flag schema
            constraints. Error messages are descriptive to aid debugging
            and can be sent back to the LLM.
    """
    from ..utils.flag_schema import validate_state_updates

    # Step 1: Extract JSON from potential markdown/conversational wrapping
    cleaned_text = _extract_json_string(response_text)

    # Step 2: Parse JSON
    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Response is not valid JSON. Error: {e}. "
            f"Expected a JSON object with keys: private_thoughts, flags, "
            f"target_score. Optional keys: vote_counts, turn_structure."
        )

    # Step 3: Validate that it's a dictionary
    if not isinstance(data, dict):
        raise ValueError(
            f"Response must be a JSON object (dict), "
            f"got {type(data).__name__}."
        )

    # Step 4: Validate required keys
    required_keys = ["private_thoughts", "flags", "target_score"]
    missing_keys = [key for key in required_keys if key not in data]
    if missing_keys:
        raise ValueError(
            f"Missing required key(s): {', '.join(missing_keys)}. "
            f"Required keys are: {', '.join(required_keys)}."
        )

    # Step 5: Validate private_thoughts is a string
    if not isinstance(data["private_thoughts"], str):
        raise ValueError(
            f"private_thoughts must be a string, "
            f"got {type(data['private_thoughts']).__name__}."
        )

    # Step 6: Validate flags is a dict
    flags = data["flags"]
    if not isinstance(flags, dict):
        raise ValueError(
            f"flags must be a dict/object, got {type(flags).__name__}."
        )

    # Step 7: Validate target_score is int or None
    target_score = data["target_score"]
    if target_score is not None and not isinstance(target_score, int):
        raise ValueError(
            f"target_score must be an integer or null, "
            f"got {type(target_score).__name__}."
        )

    vote_counts_raw = data.get("vote_counts", {})
    if vote_counts_raw is None:
        vote_counts_raw = {}
    vote_counts = validate_vote_counts(
        vote_counts_raw, known_players=valid_players
    )

    # Step 8: Optional turn_structure. Null or omitted means no change.
    # An invalid structure raises ValueError so the judge retry loop
    # can ask again without writing the current file.
    turn_structure_raw = data.get("turn_structure")
    turn_structure_m: dict[str, Any] | None = None
    if turn_structure_raw is not None:
        from ..turn_structure import (
            parse_turn_structure,
            turn_structure_payload,
        )

        parsed_structure = parse_turn_structure(turn_structure_raw)
        turn_structure_m = turn_structure_payload(parsed_structure)

    # Step 9: Build StateUpdates and validate against schema
    state_updates: dict[str, Any] = {}
    if flags:
        state_updates["flags"] = flags
    if target_score is not None:
        state_updates["target_score"] = target_score
    if vote_counts:
        state_updates["vote_counts"] = vote_counts
    if turn_structure_m is not None:
        state_updates["turn_structure"] = turn_structure_m

    # This will validate flag names and values against the schema
    validate_state_updates(state_updates)

    private_thoughts_m: str = data["private_thoughts"]
    flags_m: dict[str, Any] = flags
    target_score_m: int | None = target_score
    return MaintainStateResponse(
        private_thoughts=private_thoughts_m,
        flags=flags_m,
        target_score=target_score_m,
        vote_counts=vote_counts,
        turn_structure=turn_structure_m,
    )
