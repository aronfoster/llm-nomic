# Lessons learned register

This register keeps findings from real games that generalize beyond one
game. It is separate from authoritative game state and from any game
archive.

## Principle: the current game's ruleset is the only authority

The ruleset in force in the current game is the only authority on that
game's rules. Engine prompts, project docs and review procedures must not
add rules to it or override it. When a prompt, doc or procedure disagrees
with the ruleset, the ruleset wins and the prompt, doc or procedure is a
defect.

Aron, 2026-12-09 3:20 PM MT: "The ONLY THING THAT MATTERS is the ruleset
of the current nomic game."

## How a lesson is captured

A **game review** records what happened in one archive, finding by
finding, using the four review categories: judge correctness, missing
engine automation, scoring correctness and participant information. A
**lesson** is a review finding that would recur in other games: a
standing conflict between a prompt and the ruleset, a judge or player
reasoning pattern, or an engine gap. The review keeps its finding and
adds `lesson: LL-NNN`. The register keeps the generalized statement and
points back to the review.

Promotion test: would the same cause plausibly show up in a different
game with different proposals? If yes, write a lesson. A one-off
strategic move is not a lesson.

A lesson links an LN issue only when there is concrete work to do (a
prompt change, an engine change, a docs correction). The issue is the
work item; the register is the knowledge.

### Fields

| Field | Meaning |
| --- | --- |
| id | `LL-NNN`, sequential, never reused |
| date | Date recorded |
| source | `game_id` + `archive_revision` (archive manifest `revision`) + engine commit |
| turn / phase | Where in the game it showed up |
| actor | `judge`, `player:<name>`, `engine`, `prompt`, `docs` |
| category | `rule-interpretation`, `context-reading`, `engine-gap`, `prompt-design`, `process` |
| observation | What was seen |
| evidence | Archive paths with locators (transcript heading, log line, memory section); repo source for prompt text, marked as reconstruction when the sent prompt is not archived |
| root cause | Best current explanation |
| ruling | Aron's ruling, when one was given |
| proposed action | Smallest next step |
| linked LN issue | LN id, or `none` |
| status | `open`, `accepted`, `actioned`, `closed`, `rejected` |
| review | Where the underlying review finding is (appendix below, or a review beside the archive) |

## Index

| id | date | category | actor | status | linked |
| --- | --- | --- | --- | --- | --- |
| LL-001 | 2026-12-09 | rule-interpretation, prompt-design | judge, prompt (veto) | actioned | LN-18 |
| LL-002 | 2026-12-09 | prompt-design | prompt (judge scoring) | actioned | LN-18 |
| LL-003 | 2026-12-09 | prompt-design | prompt (judge context) | actioned | LN-18 |

Source for all three: game `live-20261209-144151`, archive revision
`40e0dd469091f164`, engine commit
`a99dfe39cdb7de58a3e19b143080be01ce05476d`. The archive is kept outside
the repository.

---

## LL-001: The turn-1 judge veto was wrong; unautomated mechanics should be adjudicated, not vetoed

- date: 2026-12-09
- turn / phase: turn 1 (proposal #301), resolution, judge veto
- actor: judge; prompt (veto)
- category: rule-interpretation, prompt-design
- observation: Revised #301 amended Rule 202 so the turn reward is 3
  points for the adoption round and 10 from the next round. It also said
  turn rewards are "recorded" and credited simultaneously at the end of
  each round, and that victory is decided only at the end of a round,
  with a shared win on equal qualifying scores. Both players voted YES.
  The judge vetoed it under Rule 117 because the engine cannot hold
  rewards until round end, credit them simultaneously, or apply the
  proposed victory and tie rules.
- evidence:
  - `game/game_transcript.md` (## MOVE #1, Revised Submission, New Text):
    "The turn reward is 3 points for the remainder of the round in which
    this amendment is adopted and 10 points beginning with the next
    round, whether or not the proposal passes. ... At the end of each
    round, after both turns are complete, any recorded turn rewards are
    credited simultaneously. This rule takes precedence over Rule 208:
    victory is determined only after the end-of-round credits. If both
    players have at least 100 points, the higher score wins; if their
    scores are equal, they share the win."
  - `game/game_transcript.md` (## MOVE #1, Judge Veto Response): "The
    proposal passed unanimously, but the engine cannot hold turn rewards
    until round end, credit them simultaneously, or apply the proposed
    victory and tie rules. Rule 202 remains unchanged, and Ada receives
    3 points."
  - `game/game_log.jsonl` (judge veto raw response, turn 1), private
    thoughts: "The engine has no supported mechanism to bank turn
    rewards, credit them simultaneously at round end, or defer victory
    checks and declare a shared win. Rule 117 requires a veto."
  - Rule 117 (I): "An impartial Judge will veto an adopted proposal
    before it takes effect if the game engine cannot support it, in which
    case points are awarded as if it passed but no change is made to the
    rules. The Judge also determines score changes each turn per the
    applicable rules, and updates engine state when rules require it."
  - Veto prompt (repo, `src/nomic_engine/llm/prompts.py`,
    `JUDGE_VETO_TEMPLATE`; its sha256 matches the archive manifest's
    `engine.prompts_sha256`): it lists "Supported Engine Capabilities"
    as the five flags in `flag_schema.json`, all of them voting flags,
    then says "You should veto proposals that require engine
    capabilities that are not currently supported."
- ruling: Aron, 2026-12-09 3:20 PM MT: "Wrong: should have adopted it and
  scored by hand."
- root cause: The judge treated mechanics the engine does not automate
  (round-end credit, delayed victory check) as mechanics the game cannot
  support. The judge itself determines score changes each turn under
  Rule 117 and can adjudicate such mechanics by hand. The veto prompt's
  capability framing likely contributed: its "Supported Engine
  Capabilities" list is only the voting flags, which invites the judge to
  treat that list as everything the game can do.
- proposed action: Fix the veto prompt (LN-18): describe capabilities
  without implying that only flags count, and tell the judge to adopt a
  rule and adjudicate unautomated mechanics by hand, reserving the veto
  for proposals that cannot be adjudicated at all.
- linked LN issue: LN-18
- status: actioned
- review: Appendix A, Finding F1

---

## LL-002: An engine prompt contradicted the current ruleset on when an adopted change takes effect

- date: 2026-12-09
- turn / phase: turns 1 and 2, player discussion, revision and votes;
  turn 2 resolution, judge scoring
- actor: prompt (judge scoring)
- category: prompt-design
- observation: The judge scoring prompt tells the judge that rule
  changes "take effect on future turns only". The ruleset says an adopted
  change takes effect when the vote completes, and Rule 202 places the
  scoring step after the vote in the same turn. In turn 2 the judge
  scored under "Pre-turn Rule 202". The players' own memories cite Rules
  107 and 205 and expect an adopted scoring change to apply to the
  adoption turn's scoring step.
- evidence:
  - Rules in force (initial set, `docs/rulesets/Nomic_Initial_Ruleset_v1.md`):
    - 107 (I): "No rule-change may take effect earlier than the moment of
      the completion of the vote that adopted it, even if its wording
      explicitly states otherwise. No rule-change may have retroactive
      application."
    - 205 (M): "An adopted rule-change takes full effect at the moment of
      the completion of the vote that adopted it."
    - 202 (M): "One turn consists of two parts in this order: (1)
      proposing one rule-change and having it voted on, and (2) adding 3
      to the proposer's score."
  - Judge scoring prompt (repo, `JUDGE_SCORE_TEMPLATE`, added in commit
    `49069b8`): "SCORING SCOPE: Apply only rules that were in effect
    before this turn's proposal. Even if the proposal passed and its text
    introduces or modifies a scoring rule, do not apply it to this turn's
    point calculation; rule changes take effect on future turns only,
    never retroactively on the turn they were adopted."
  - Judge, turn 2 (`game/game_log.jsonl`): "Pre-turn Rule 202 awards the
    proposer 3 points." Maintain-state: "The amendment changes only
    future turn scoring."
  - Players, `game/memories/Ada_MEMORY.md` (after turn 1): "An adopted
    change takes effect at completion of the vote, not retroactively. A
    direct change to Rule 202 can affect the current proposer's award
    because that scoring step comes after the vote."
  - Players, `game/memories/Grace_MEMORY.md` (after turn 1): "A supported
    change to the immediate proposer reward can potentially apply on the
    adopting turn". After turn 2: "Rule 205 says changes take effect at
    vote completion, but the actual ruling used the pre-turn rule."
  - Same conflicting reading elsewhere: `ROADMAP.md` bug list (Low
    Priority, "Rules 107, 202, and 205 interaction ... contrary to
    current interpretation") and an earlier revision of PR #156
    `docs/GAME_REVIEW.md` step 5 ("Do not apply that rule to ... the
    score of the turn that adopted it"), fixed in 7ddff2b before #156
    merged.
  - Prompt inclusion: `src/nomic_engine/llm/prompt_builder.py` puts an
    "=== ALL CURRENT RULES ===" block with every current rule into each
    player system message. The archive does not store the prompts that
    were sent.
- ruling: Aron, 2026-12-09 3:20 PM MT: "if scoring affects the moment the
  vote completes as per the rules then no notes needed. I thought scoring
  *and* voting happened before the rule took effect. The ONLY THING THAT
  MATTERS is the ruleset of the current nomic game." The written ruleset
  governs. The players followed it correctly, and the earlier concern
  that they had not read the rules is withdrawn.
- root cause: The judge scoring prompt added a timing rule ("future
  turns only") that the current game's ruleset does not contain. This is
  a reproduced prompt defect under the principle above. It did not change
  the turn-2 score, because old Rule 202 and new Rule 302 both award +3
  on a passed proposal, but the judge recorded it as a precedent in its
  memory.
- proposed action: Remove the SCORING SCOPE instruction and its example
  from the judge scoring prompt, and correct the matching ROADMAP and
  review-procedure wording, so scoring follows the current game's
  ruleset (LN-18).
- linked LN issue: LN-18
- status: actioned
- review: Appendix A, Findings F2 and F3

---

## LL-003 (note): The judge's proposal block labels the proposer "(YOU)"

- date: 2026-12-09
- turn / phase: turns 1 and 2, resolution, judge calls
- actor: prompt (judge context)
- category: prompt-design
- observation: `build_judge_context_block` in
  `src/nomic_engine/llm/prompt_builder.py` calls
  `_format_proposal(proposal, rules, proposal.proposer_name)`. The
  proposal block marks the proposer "(YOU)" when that name matches, so
  the judge's context reads "**Proposer:** Ada (YOU)". The marker is
  meant for the current player. A reconstruction from the engine code
  shows it; the sent prompt is not archived.
- root cause: The judge context reuses a player-oriented formatter.
- impact: Minor. There is no evidence that it affected a ruling.
- proposed action: Stop marking the proposer "(YOU)" in the judge
  context (LN-18).
- linked LN issue: LN-18
- status: actioned
- review: Appendix A, side note

---

## Appendix A: Game review for live-20261209-144151

Reviewed offline from the archive of `live-20261209-144151` (revision
`40e0dd469091f164`) after `python -m src.nomic_engine.archive verify`
passed. The archive was not imported, the game was not resumed, and no
model was called. Prompt text cited here is reconstructed from the engine
source at the manifest's prompt hash. It is engine context, not a
recorded input.

### Identity

- game_id: live-20261209-144151
- archive_revision: 40e0dd469091f164
- engine_commit: a99dfe39cdb7de58a3e19b143080be01ce05476d
- checkpoint: resumable, verified, completed turn 2, current move 3, Ada to play
- status: in_progress, stop_reason missing (stopped by the 2-turn limit)

Participants: Ada, Grace and an LLM judge, all `chatgpt-plan` with model
`gpt-6.2-sol` through the `openai_chatgpt_plan` provider. Usage: 21
calls, 83,697 tokens.

### Rules in force

- Turn 1, through the vote and scoring: initial set 101–210, including
  202. #301 was vetoed, so nothing changed.
- Turn 2, through the vote: initial set 101–210. Revised #302 takes
  effect at the completion of the vote and is stored as Rule 302.
- End state (`rules_in_force`): 101–210 without 202, plus 302.

### Checklist

- Judge correctness: the turn-1 VETO was wrong (F1, LL-001). The turn-2
  ALLOW was consistent with the rules.
- Missing engine automation: no enacted rule needed automation the engine
  lacked. The round-end credit and delayed victory check in #301 were
  vetoed before enactment; by Aron's ruling the judge should have adopted
  them and adjudicated them by hand.
- Scoring correctness: persisted totals match the judge's adjustments
  (F4). The turn-2 judge applied pre-turn scoring from its prompt, not
  from the ruleset (F2, LL-002).
- Participant information: by code, the full ruleset is in each player
  and judge system message. The sent prompts are not recorded (F3).

### Finding F1: turn 1 judge veto of #301

- category: judge_correctness
- turn: 1
- phase: resolution (judge veto)
- rule_ids: 106, 117, 202, 208
- applicable_text: Rule 117: "An impartial Judge will veto an adopted proposal before it takes effect if the game engine cannot support it, in which case points are awarded as if it passed but no change is made to the rules."
- evidence: `game/game_transcript.md` (## MOVE #1: Revised Submission, Votes 2 YES, Vote Result PASSED, Judge Approval NO, Judge Veto Response), `game/game_log.jsonl` (judge veto raw response, turn 1), `game/memories/Judge_MEMORY.md` (Vetoed Proposals)
- expected: Adopt the unanimously passed amendment and adjudicate the round-end credit and delayed victory check by hand (Aron's ruling).
- actual: VETO. "the engine cannot hold turn rewards until round end, credit them simultaneously, or apply the proposed victory and tie rules."
- impact: A unanimously adopted amendment did not take effect. Ada still received +3 under old Rule 202.
- suspected_component: judge reasoning; veto prompt capability framing (LL-001)
- proposed_next_action: LN-18. Do not rewrite this archive.
- uncertainty: The engine has no banked-reward state and checks victory at the end of every turn. That is missing automation, not a reason to veto, per Aron's ruling.
- lesson: LL-001

### Finding F2: judge scoring used pre-turn rules

- category: scoring_correctness
- turn: 2
- phase: resolution (judge score)
- rule_ids: 107, 202, 205, 302
- applicable_text: 107 and 205: an adopted change takes effect at the completion of the vote. 202: part (2), adding points, comes after part (1), the vote.
- evidence: `game/game_transcript.md` (## MOVE #2 Judge Veto Response and Judge Score Response), `game/game_log.jsonl` (judge score and maintain-state raw responses, turn 2), `game/memories/Judge_MEMORY.md` (Current scoring and precedents)
- expected: Under the ruleset, revised #302 is in effect once the vote completes, so it governs that turn's scoring step.
- actual: The judge scored under "Pre-turn Rule 202" (+3 to Grace), following the scoring prompt's SCORING SCOPE.
- impact: None on the score this turn: both rules give +3 on passage. The judge saved "Use only pre-turn rules to score a proposal turn" as a precedent in its memory.
- suspected_component: judge scoring prompt `JUDGE_SCORE_TEMPLATE`, SCORING SCOPE
- proposed_next_action: LN-18.
- uncertainty: None remaining after Aron's ruling.
- lesson: LL-002

### Finding F3: what the players were shown

- category: participant_information
- turn: 1 and 2
- phase: discussion, revision, voting
- rule_ids: 107, 202, 205
- evidence: `game/memories/Ada_MEMORY.md`, `game/memories/Grace_MEMORY.md`, `game/token_usage.jsonl` (Ada move 1 propose, input_tokens 2461), repo `src/nomic_engine/llm/prompt_builder.py`
- expected: Players see the full ruleset, including 107, 202 and 205.
- actual: By code, each player system message includes "=== ALL CURRENT RULES ===". The players' memories cite 107 and 205 and apply them to the adoption turn.
- impact: None. The players followed the ruleset.
- suspected_component: none
- proposed_next_action: none
- uncertainty: The sent prompts are not in the archive.

### Finding F4: score reconciliation

- category: scoring_correctness
- turn: 1 and 2
- phase: resolution
- rule_ids: 117, 202, 206
- evidence: `game/game_transcript.md` (Scores under ## MOVE #1 and ## MOVE #2), `game/game_state.json`, `game/game_log.jsonl` ("Applied score adjustment" lines)
- expected: Turn 1: passed and vetoed, scored as if passed, Ada +3. Turn 2: passed and allowed, Grace +3. No defeats, so no Rule 206 penalty.
- actual: Ada 3, Grace 3 in the transcript and `game_state.json`.
- impact: none
- suspected_component: none
- proposed_next_action: none

### Side note

The judge's proposal block reads "**Proposer:** Ada (YOU)"
(reconstructed). See LL-003.
