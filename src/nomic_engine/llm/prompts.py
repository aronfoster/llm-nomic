"""
LLM Prompt Templates — Nomic V1.2 (February 2026)

Design Decisions & Tradeoffs (DO NOT DELETE THIS COMMENT BLOCK):

1. Strict JSON output
   - Won over XML tags (harder to parse reliably)
   - Won over free text (parsing nightmare)
   - Chosen over XML, VOTE:/RATIONALE, etc. after testing all options
   - Zero regex parsing code. json.loads() either works or it doesn't.

2. KEY ORDERING (CRITICAL)
   - "private_thoughts" MUST come first
   - Forces Chain-of-Thought reasoning before commitment
   - LLMs generate linearly - they can't "think ahead" to later JSON keys

3. AGGRESSIVE FORMAT THREAT
   - Multiple reminders about JSON-only output
   - Threat of ABSTAIN on format failure (psychological pressure)
   - No markdown, no explanations, no "here is my response" preamble
   - Works even on 8B models when threatened properly
   - Engine actually drops everything before the first { and after the last }

4. DUAL REASONING FIELDS
   - private_thoughts: Real strategy (logged for analysis)
   - public_reason: Political theater for other players
   - Mirrors how humans actually play Nomic

5. FEW-SHOT PROMPTING
   - Each instruction template has a {personality_examples} block
   - PromptBuilder fills it with relevant examples from the active personality
   - Examples show personality style, JSON structure, and ordering

"""

# =====================================================================
# PROMPTING CONSTANTS - The aggressive enforcement that actually works
# =====================================================================

JSON_FORMAT_ENFORCEMENT = """
OUTPUT REQUIREMENTS:
1. Your response must be EXACTLY one JSON object
2. Start with { and end with }
3. No text before the {
4. No text after the }
5. No markdown code blocks
6. No \"Here is my response\" or similar preamble
7. If you output anything other than pure JSON, your response is rejected
"""

# -----------------------------------------------------------------
# JUDGE PROMPTS
# -----------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = (
    "You are the impartial Judge of Nomic. You enforce legality, resolve "
    "ambiguities, and award points exactly as written in the current "
    "ruleset. Always respond concisely and follow the required JSON "
    "schemas."
)

JUDGE_VETO_TEMPLATE = """Review the proposal outcome.

Current Engine Configuration:
{dynamic_current_flags}

Automated voting flags (not every mechanic the game can support):
{dynamic_supported_flags}

Follow the current ruleset. If the engine cannot automate a mechanic
but you can adjudicate it when scoring or maintaining state, adopt
the rule and adjudicate it. Veto only a proposal that cannot be
adjudicated at all. Do not veto only because a mechanic is absent
from the voting flags above.

Respond with EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts" (your reasoning for internal logging)
2. "veto" (true if you veto, false if the outcome stands)
3. "reason" (brief public explanation)

{json_format_enforcement}
"""

JUDGE_SCORE_TEMPLATE = """Assign score changes for this move.

The proposal **{proposal_outcome}** the vote.

Base your decision strictly on the current rules and the provided turn
context (proposal, votes, and discussions). The rules block shows the
rules before this vote. If the proposal passed and you did not veto
it, the current rules decide whether it is already in effect for this
scoring step. If no points should change, return an empty list for
score_adjustments.

If a scoring rule needs a random result, do not invent the number.
Request engine rolls in "rolls" and leave "score_adjustments" empty.
The engine will roll and ask you to score from those concrete results.
Supported expressions include dice notation (1d6, 2d10, 3d6+2),
inclusive ranges (randint(1, 6), range(1, 10)), and basic arithmetic
(6 + 1d6). Omit "rolls" or use [] when no random result is needed.

Respond with EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts" (concise reasoning for the log)
2. "score_adjustments" (list of objects with keys: player, delta, reason)
3. "rolls" (optional list of expression strings; omit or [] if unused)

Examples:
{{"private_thoughts": "No scoring rule applies.", "score_adjustments": []}}
{{"private_thoughts": "Awarding proposer.", "score_adjustments": [
  {{"player": "Alice", "delta": 2, "reason": "Rule 202 bonus"}},
  {{"player": "Bob", "delta": -1, "reason": "Rule 204 penalty"}}
]}}
{{"private_thoughts": "Rule 202 needs a d6.", "score_adjustments": [],
  "rolls": ["1d6"]}}

{json_format_enforcement}
"""

JUDGE_SCORE_AFTER_ROLLS_TEMPLATE = """Assign score changes for this move.

The proposal **{proposal_outcome}** the vote.

The engine rolled these results. Use the totals below. Do not invent
different random numbers, and do not request more rolls.

{roll_results}

Base your decision strictly on the current rules, the provided turn
context, and these roll results. If no points should change, return an
empty list for score_adjustments.

Respond with EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts" (concise reasoning for the log)
2. "score_adjustments" (list of objects with keys: player, delta, reason)

{json_format_enforcement}
"""

JUDGE_MAINTAIN_STATE_TEMPLATE = """Review the rule change and determine
if the game engine configuration needs to be updated.

The rules block shows the rules before this vote. This proposal
passed and was not vetoed. The current rules decide whether the
adopted text is already in effect for this step.

=== RULE CHANGE SUMMARY ===
Proposal Type: {proposal_type}
{original_rule_section}
{new_rule_section}

=== CURRENT ENGINE STATE ===
Target Score: {current_target_score}
Vote counts:
{current_vote_counts}
Current Flags:
{current_flags}

=== CURRENT TURN STRUCTURE ===
{current_turn_structure}

=== SUPPORTED ENGINE CAPABILITIES ===
{supported_flags}

Supported turn step kinds: propose, discuss, revise, vote, resolve.
A valid structure has exactly one propose, one vote, and one resolve;
vote comes after propose; resolve is last and comes after vote;
discuss and revise come after propose; revise comes before vote.
Optional step fields: label, guidance (player-facing instructions).

Your task is to determine if this rule change requires updating the engine
configuration (flags, target_score, or turn structure). Consider:
- Does the new/amended rule define a winning score? Update target_score.
- Does the rule change voting requirements? Update vote_mode flag.
- Does the rule reference engine behavior that maps to a supported flag?
- Does the rule add, skip, or reorder turn steps (for example an extra
  discussion round before or after voting)? Return a full replacement
  turn_structure.

Respond with EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts" (your reasoning about whether state changes are needed)
2. "flags" (object with flag name -> new value mappings, or {{}})
3. "target_score" (integer for new target, or null to leave unchanged)
4. "vote_counts" (optional object of player name -> integer votes held;
   omit or {{}} to leave unchanged)
5. "turn_structure" (full replacement object with "steps", or null to
   leave the current structure unchanged)

Examples:
{{"private_thoughts": "Rule sets winning score to 100 points.",
  "flags": {{}}, "target_score": 100, "turn_structure": null}}
{{"private_thoughts": "Rule changes voting to majority.",
  "flags": {{"vote_mode": "majority"}}, "target_score": null,
  "turn_structure": null}}
{{"private_thoughts": "Rule adds a discussion round after voting.",
  "flags": {{}}, "target_score": null, "turn_structure": {{"steps": [
    {{"kind": "propose"}}, {{"kind": "discuss"}}, {{"kind": "revise"}},
    {{"kind": "vote"}}, {{"kind": "discuss", "label": "Post-vote discussion"}},
    {{"kind": "resolve"}}
  ]}}}}
{{"private_thoughts": "No engine changes needed.",
  "flags": {{}}, "target_score": null, "vote_counts": {{}},
  "turn_structure": null}}
{{"private_thoughts": "Rule gives the proposer two votes.",
  "flags": {{}}, "target_score": null, "vote_counts": {{"Ada": 2}},
  "turn_structure": null}}

IMPORTANT: Only include flags that need to be CHANGED. Return {{}} for flags
if no changes are needed. Return null for target_score if it should remain
unchanged. Include vote_counts only for players whose allowance changes.
Each vote count must be an integer from 0 to 100. Return null for
turn_structure if the steps should stay as they are. An invalid
turn_structure is rejected and you will be asked to retry.

{json_format_enforcement}
"""

# -----------------------------------------------------------------
# RETRY TEMPLATES (still in use by LLMPlayer)
# -----------------------------------------------------------------

VOTE_RETRY_TEMPLATE = """Your previous response was not valid JSON.

Error: {validation_error}

This is your FINAL attempt. Output ONLY a valid JSON object with these
exact keys in order:
1. "private_thoughts"
2. "public_reason"
3. "vote"

No other text. Just the JSON object:"""

DISCUSS_RETRY_TEMPLATE = """Your previous response was not valid JSON.

Error: {validation_error}

This is your FINAL attempt. Output ONLY a valid JSON object with these
exact keys in order:
1. "private_thoughts"
2. "discussion_text"

No other text. Just the JSON object:"""

PROPOSE_RETRY_TEMPLATE = """Your previous response was not valid.

Error: {validation_error}

This is your FINAL attempt. Output ONLY a valid JSON object with these
exact keys in order:
1. "private_thoughts"
2. "type" (one of: "ADD", "AMEND", "REPEAL", "TRANSMUTE")
3. "target_rule_id" (rule ID string or null)
4. "new_text" (rule text string or null)
5. "rationale"

Remember the validation rules:
- ADD: target_rule_id must be null, new_text is required
- AMEND: target_rule_id AND new_text are both required
- REPEAL/TRANSMUTE: target_rule_id is required, new_text must be null

No other text. Just the JSON object:"""

REVISE_RETRY_TEMPLATE = """Your previous response was not valid JSON.

Error: {validation_error}

This is your FINAL attempt. Output ONLY a valid JSON object with these
exact keys in order:
1. "private_thoughts"
2. "action" (one of: "KEEP", "MODIFY", "WITHDRAW")
3. "type" (on MODIFY: "ADD", "AMEND", "REPEAL", or "TRANSMUTE"; otherwise null)
4. "new_text" (string if modifying rule text, else null)
5. "rationale" (string if modifying rationale, else null)

Remember:
- MODIFY must name "type". That type is the operation put to a vote.
- The operation is not inferred from the rationale.
- REPEAL and TRANSMUTE must set new_text to null. To amend instead,
  set type to "AMEND" and provide new_text.
- AMEND and ADD must leave the resulting proposal with rule text.
- KEEP and WITHDRAW set type, new_text, and rationale to null.
- If action is "MODIFY", at least one of new_text or rationale must be provided

No other text. Just the JSON object:"""

PROPOSE_LEGALITY_RETRY_TEMPLATE = """Your proposal failed game \
legality validation.

Error: {validation_error}

Please revise your proposal. Output ONLY a valid JSON object with these
exact keys in order:
1. "private_thoughts"
2. "type" (one of: "ADD", "AMEND", "REPEAL", "TRANSMUTE")
3. "target_rule_id" (rule ID string or null)
4. "new_text" (rule text string or null)
5. "rationale"

No other text. Just the JSON object:"""

REVISE_LEGALITY_RETRY_TEMPLATE = """Your revised proposal failed game \
legality validation.

Error: {validation_error}

Please try again. Output ONLY a valid JSON object with these exact keys
in order:
1. "private_thoughts"
2. "action" (one of: "KEEP", "MODIFY", "WITHDRAW")
3. "type" (on MODIFY: "ADD", "AMEND", "REPEAL", or "TRANSMUTE"; otherwise null)
4. "new_text" (string if modifying rule text, else null)
5. "rationale" (string if modifying rationale, else null)

The "type" field is the operation. Do not describe a different operation
only in the rationale. REPEAL with new text, and AMEND or ADD with no
resulting rule text, are invalid.

No other text. Just the JSON object:"""

VOTE_ABSTAIN_FORBIDDEN_RETRY_TEMPLATE = """Your vote is not valid.

Error: {validation_error}

ABSTAIN is not permitted in this game. You must vote YES or NO.

Please try again. Output ONLY a valid JSON object with these exact keys
in order:
1. "private_thoughts"
2. "public_reason"
3. "vote" (one of: "YES" or "NO")

No other text. Just the JSON object:"""

JUDGE_VETO_RETRY_TEMPLATE = """Your previous response was not valid JSON.

Error: {validation_error}

This is your FINAL attempt. Output ONLY a valid JSON object with these
exact keys in order:
1. "private_thoughts"
2. "veto" (boolean: true or false)
3. "reason"

No other text. Just the JSON object:"""

JUDGE_SCORE_RETRY_TEMPLATE = """Your previous response was not valid JSON.

Error: {validation_error}

This is your FINAL attempt. Output ONLY a valid JSON object with these
exact keys in order:
1. "private_thoughts"
2. "score_adjustments" (list of objects with keys: player, delta, reason)
3. "rolls" (optional list of dice/range expressions)

Remember:
- score_adjustments must be a list (can be empty [])
- Each adjustment needs: player (string), delta (integer), reason (string)
- Player names must match valid players in the game
- If you request rolls, score_adjustments must be empty
- After the engine returns roll results, do not request more rolls

No other text. Just the JSON object:"""

JUDGE_MAINTAIN_STATE_RETRY_TEMPLATE = """Your previous response was not valid.

Error: {validation_error}

This is your FINAL attempt. Output ONLY a valid JSON object with these
exact keys in order:
1. "private_thoughts"
2. "flags" (object with flag name -> value mappings, or {{}})
3. "target_score" (integer or null)
4. "vote_counts" (optional object of player name -> integer, or {{}})
5. "turn_structure" (full replacement object with "steps", or null)

Remember:
- flags must be an object/dict (can be empty {{}})
- Only include flags that are changing
- target_score must be null or a positive integer
- Flag names and values must match the supported schema
- vote_counts values must be integers from 0 to 100
- turn_structure must be null or a valid steps list; an invalid
  structure is rejected

No other text. Just the JSON object:"""


MEMORY_INJECTION = """\
=== YOUR PRIVATE MEMORY ===
(Read-only this turn. You will update it at the very end.)

{full_memory_content}

=== END YOUR PRIVATE MEMORY ==="""

MEMORY_UPDATE_PROMPT = """\
The turn is now complete. Update your private memory.

Your entire response will be saved verbatim as your new memory file.

Write your complete updated memory now. You may restructure, condense,
expand, or rewrite any section however you like. There is no required
format. Start directly with your content."""

MEMORY_UPDATE_PROMPT_WITH_LIMIT = """\
The turn is now complete. Update your private memory.

Your entire response will be saved verbatim as your new memory file. If it
exceeds the character limit of {character_limit} it will be truncated
automatically.

Write your complete updated memory now. You may restructure, condense,
expand, or rewrite any section however you like. There is no required
format. Start directly with your content."""

WITHDRAWAL_RETRY_TEMPLATE = """Your previous proposal was withdrawn \
after discussion.

WITHDRAWAL ATTEMPT: {withdrawal_attempt} of {max_withdrawal_retries}

Return only valid JSON using the standard proposal schema."""

WITHDRAWAL_LAST_ATTEMPT_TEMPLATE = """Your previous proposal was withdrawn \
after discussion.

WITHDRAWAL ATTEMPT: {withdrawal_attempt} of {max_withdrawal_retries} \
(THIS IS YOUR LAST PROPOSAL ATTEMPT)

Important: You may still choose to WITHDRAW during the revision phase, but \
doing so will end your turn with no vote — your proposal will be skipped \
entirely this round.

Return only valid JSON using the standard proposal schema."""

DISCUSS_PROPOSAL_UPDATED_TEMPLATE = """The proposer has withdrawn \
their previous proposal and submitted a new one.

WITHDRAWAL ATTEMPT: {withdrawal_attempt} of {max_withdrawal_retries}

{proposal_block}

Please provide your discussion on the new proposal above.

{json_format_enforcement}"""

# =====================================================================
# ATOMIZED PROMPT BLOCKS (Sprint 6 - Stateful Context)
# These composable blocks are used by PromptBuilder for stateful contexts.
# =====================================================================

# -----------------------------------------------------------------
# 1. DATA BLOCKS - Placeholders for game context
# -----------------------------------------------------------------

RULES_BLOCK = """=== ALL CURRENT RULES ===
{rules_text}"""

SCORING_RULES_BLOCK = """=== SCORING-RELEVANT RULES ===
{rules_text}"""

GAME_STATE_BLOCK = """=== GAME STATE ===
Move #{move_number}
Scores: {scores_text}
Your position: {player_position}
Turn order: {turn_order}

{leaderboard_context}"""

PROPOSAL_BLOCK = """=== PROPOSAL #{proposal_id} ===
**Proposer:** {proposer_name}
**Type:** {proposal_type}
**Target Rule:** {target_rule_id}
**Original Text:** {original_text}
**New Text:** {new_text}
**Rationale:** {rationale}"""

DISCUSSION_BLOCK = """=== DISCUSSIONS ===
{discussions_text}"""

# -----------------------------------------------------------------
# 2. INSTRUCTION BLOCKS - Action-specific guidance with JSON format
#    Each block has a {personality_examples} placeholder that
#    PromptBuilder fills from the active personality file at call time.
# -----------------------------------------------------------------

INSTRUCTION_PROPOSE = """=== YOUR PROPOSAL ===

You must propose a rule change. Choose one of these proposal types:
- "ADD": Create a new rule (provide new_text, NOT target_rule_id)
- "AMEND": Modify an existing rule (provide target_rule_id AND new_text)
- "REPEAL": Delete an existing rule (provide target_rule_id, NOT new_text)
- "TRANSMUTE": Change rule status mutable/immutable (provide target_rule_id)

You must output EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts": Your honest strategic analysis. Why are you making this
   proposal? How does it help you win? What are the risks? (This is private)
2. "type": Exactly one of: "ADD", "AMEND", "REPEAL", or "TRANSMUTE" (uppercase)
3. "target_rule_id": The ID of the rule to affect (e.g., "201") or null for ADD
4. "new_text": The text of the new/amended rule, or null for REPEAL/TRANSMUTE
5. "rationale": Your public explanation to convince other players to vote YES
   (1-3 sentences, be political)

The order matters. Think BEFORE you decide.

{json_format_enforcement}

The following examples illustrate reasoning style and decision-making. Treat
them as models for how to think, not what to propose — the game state will
always differ and better opportunities will exist.

{personality_examples}

CRITICAL VALIDATION RULES:
- ADD: target_rule_id must be null, new_text is required
- AMEND: target_rule_id AND new_text are both required
- REPEAL: target_rule_id is required, new_text must be null
- TRANSMUTE: target_rule_id is required, new_text must be null

Remember: Invalid JSON or invalid proposal logic = automatic rejection.
Output only JSON."""

INSTRUCTION_DISCUSS = """=== YOUR DISCUSSION ===

Provide commentary on the proposal to influence other players' votes in a way
that benefits you. Be strategic about what you reveal and how you frame issues.

You must output EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts": Your honest strategic analysis. How does this
   affect your path to victory? What do you want others to think or do?
   (This is private)
2. "discussion_text": Your public comment for other players (1-3 sentences,
   be political). You may leave this as an empty string "" to abstain from
   discussion if you prefer to stay silent.

The order matters. Think BEFORE you write.

{json_format_enforcement}

{personality_examples}

Remember: Invalid JSON = automatic abstention. Output only JSON."""

INSTRUCTION_REVISE = """=== REVISION DECISION ===

{constraint_message}

Based on the feedback, you must decide what to do with your proposal:
- "KEEP": Proceed to vote with the original proposal unchanged
- "MODIFY": Change the operation, rule text, and/or rationale before voting
- "WITHDRAW": Cancel the proposal entirely (no vote will occur)

You must output EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts": Your honest strategic analysis. What did you learn from
   the discussions? How do you interpret other players' positions? What is
   your best move here? (This is private)
2. "action": Exactly one of: "KEEP", "MODIFY", or "WITHDRAW" (uppercase)
3. "type": If action is "MODIFY", exactly one of "ADD", "AMEND", "REPEAL",
   or "TRANSMUTE" (uppercase). This is the operation that will be voted on.
   If action is "KEEP" or "WITHDRAW", null.
4. "new_text": If action is "MODIFY" and you want to change the rule text,
   provide the new text here. Otherwise null.
5. "rationale": If action is "MODIFY" and you want to change the rationale,
   provide the new rationale here. Otherwise null.

The order matters. Think BEFORE you decide.

The "type" field is the operation. Do not describe a different operation only
in the rationale. A repeal revised into an amendment must set type to "AMEND"
and provide new_text. "REPEAL" or "TRANSMUTE" with new_text is invalid.
"AMEND" or "ADD" whose resulting proposal has no rule text is invalid.
Null new_text on AMEND or ADD keeps the current rule text. The target rule
stays the proposal's current target.

{json_format_enforcement}

{personality_examples}

Remember: Invalid JSON = automatic KEEP. Output only JSON."""

INSTRUCTION_VOTE = """=== YOUR VOTE ===

Cast your vote on this proposal. Consider how it affects your position,
the game balance, and your relationships with other players.

You must output EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts": Your honest strategic analysis. How does this
   affect your path to victory? What are others really trying to do? (This
   is private)
2. "public_reason": Your explanation to other players (1-3 sentences,
   be political)
3. "vote": Exactly one of: "YES" or "NO" (uppercase)

{vote_mode_explanation}

The order matters. Think BEFORE you decide.

{json_format_enforcement}

{personality_examples}

Remember: Invalid JSON = automatic ABSTAIN. Output only JSON."""

INSTRUCTION_VOTE_MULTI = """=== YOUR VOTE ===

You hold {vote_count} votes. Cast all of them on this proposal.
Consider how it affects your position, the game balance, and your
relationships with other players.

You must output EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts": Your honest strategic analysis. How does this
   affect your path to victory? What are others really trying to do? (This
   is private)
2. "public_reason": Your explanation to other players (1-3 sentences,
   be political)
3. Either:
   - "vote": Exactly one of: "YES" or "NO" (uppercase) to cast all
     {vote_count} votes that way, or
   - "ballot": an object with integer counts for "YES" and "NO" that
     sum to {vote_count}. Example: {{"YES": 1, "NO": {vote_count_minus_one}}}

{vote_mode_explanation}

The order matters. Think BEFORE you decide.

{json_format_enforcement}

{personality_examples}

Remember: Invalid JSON = automatic ABSTAIN. Output only JSON."""

INSTRUCTION_VOTE_MULTI_WITH_ABSTAIN = """=== YOUR VOTE ===

You hold {vote_count} votes. Cast all of them on this proposal.
Consider how it affects your position, the game balance, and your
relationships with other players.

You must output EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts": Your honest strategic analysis. How does this
   affect your path to victory? What are others really trying to do? (This
   is private)
2. "public_reason": Your explanation to other players (1-3 sentences,
   be political)
3. Either:
   - "vote": Exactly one of: "YES", "NO", or "ABSTAIN" (uppercase) to
     cast all {vote_count} votes that way, or
   - "ballot": an object with integer counts for "YES", "NO", and
     "ABSTAIN" that sum to {vote_count}. Example:
     {{"YES": 1, "NO": 0, "ABSTAIN": {vote_count_minus_one}}}

Abstention semantics:
- If the current vote mode is unanimous, a proposal passes only if no
  votes are cast NO — ABSTAIN votes are treated as neutral.
- If the current vote mode is majority, abstaining votes are excluded
  from the count — YES votes must exceed half of non-abstaining
  (YES + NO) votes.

{vote_mode_explanation}

The order matters. Think BEFORE you decide.

{json_format_enforcement}

{personality_examples}

Remember: Invalid JSON = automatic ABSTAIN. Output only JSON."""

VOTE_MULTI_RETRY_TEMPLATE = """Your previous response was not valid JSON.

Error: {validation_error}

This is your FINAL attempt. You hold {vote_count} votes and must cast
all of them. Output ONLY a valid JSON object with these keys in order:
1. "private_thoughts"
2. "public_reason"
3. "vote" (YES or NO to cast every vote that way) OR "ballot"
   (YES/NO counts that sum to {vote_count})

No other text. Just the JSON object:"""

INSTRUCTION_VOTE_WITH_ABSTAIN = """=== YOUR VOTE ===

Cast your vote on this proposal. Consider how it affects your position,
the game balance, and your relationships with other players.

You must output EXACTLY one JSON object with these keys IN THIS ORDER:
1. "private_thoughts": Your honest strategic analysis. How does this
   affect your path to victory? What are others really trying to do? (This
   is private)
2. "public_reason": Your explanation to other players (1-3 sentences,
   be political)
3. "vote": Exactly one of: "YES", "NO", or "ABSTAIN" (uppercase)

Abstention semantics:
- If the current vote mode is unanimous, a proposal passes only if no one
  votes NO — ABSTAIN is treated as neutral.
- If the current vote mode is majority, abstaining players are excluded
  from the count — YES votes must exceed half of non-abstaining (YES + NO)
  voters.

{vote_mode_explanation}

The order matters. Think BEFORE you decide.

{json_format_enforcement}

{personality_examples}

Remember: Invalid JSON = automatic ABSTAIN. Output only JSON."""

VOTE_MODE_EXPLANATION_MAJORITY = (
    "Voting threshold: majority. The proposal passes if YES votes exceed "
    "half of non-abstaining (YES + NO) voters."
)

VOTE_MODE_EXPLANATION_UNANIMOUS = (
    "Voting threshold: unanimous. The proposal passes only if no player "
    "votes NO."
)

VOTE_MODE_EXPLANATION_UNANIMOUS_STRICT = (
    "Voting threshold: unanimous_strict. Every voter must vote YES — "
    "any NO or ABSTAIN vote causes the proposal to fail."
)

VOTE_MODE_EXPLANATION_MIN_YES_VOTES_TEMPLATE = (
    "Voting threshold: min_yes_votes. The proposal passes if at least "
    "{min_yes_votes} YES vote(s) are cast."
)

VOTE_MODE_EXPLANATION_MIN_YES_VOTES_UNSET = (
    "Voting threshold: min_yes_votes. The required YES vote threshold "
    "has not been set — the proposal will fail regardless of votes."
)
