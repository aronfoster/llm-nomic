# Sample game review: p3b-sample

Reviewed from `tests/fixtures/game_review/p3b-sample.lnomic.zip` after
`python -m src.nomic_engine.archive verify`. The zip was not imported,
the game was not resumed, and no model was called. The bytes were
produced offline by `tests/fixtures/game_review/build_sample.py`. That
provenance is not evidence. The findings use the archive.

## Identity

- game_id: p3b-sample
- archive_revision: 44b06ad1cd720030
- engine_commit: a99dfe39cdb7de58a3e19b143080be01ce05476d
- checkpoint: resumable and verified, completed turn 3, current move 4, Grace to play
- status: in_progress, stop_reason missing

## Rules in force

Reconstructed from `game/game_transcript.md`. A passed and approved
proposal takes effect when the rules then in force say it does. In this
archive those are initial rules 107 and 205: at the completion of the
vote. Rule 202 scores after that vote, so a scoring change can apply
to the adopting turn's score. It does not apply to the proposal or the
vote. Rule 302 awards at the start of a turn, before the proposal, so
move 2's start has already passed when rule 302 takes effect. Its first
award is the start of move 3.

- Move 1, through the vote: rules 101–210. Rule 301 takes effect only
  when that vote completes.
- Move 2, through the vote: rules 101–210 and 301. Rule 302 takes
  effect only when that vote completes.
- Move 3, before the proposal: rules 101–210, 301, and 302.
- Move 3, through the vote: those same rules. Rule 303 takes effect
  only when that vote completes.

`manifest.json` `rules_in_force` lists 101–210 and 301, 302, and 303.
That list is the end state, not the rules of move 1.

## Checklist

- Judge correctness: move 1 ALLOW matches the rules then in force. Move 2
  ALLOW is uncertain under rule 117. Move 3 ALLOW is the same pattern as
  move 1 for a discussion-only rule.
- Missing engine automation: rule 302 names a start-of-turn award that
  move 3 does not show.
- Scoring correctness: the engine applied the three adjustments the
  judge emitted. Rule 117 also required the move 3 score response to
  include the rule 302 award. That output omitted it. Applying the
  output that was given was correct.
- Participant information: effective prompt text is not in this archive.
  Final rules and final scores are not what move 1 showed.

## Findings

### Finding — move 1 judge

- category: judge_correctness
- game_id: p3b-sample
- archive_revision: 44b06ad1cd720030
- engine_commit: a99dfe39cdb7de58a3e19b143080be01ce05476d
- turn: 1
- phase: resolution
- rule_ids: 104, 117, 203, 301
- applicable_text: Rule 203, in force during the vote: "A rule-change is adopted if and only if the vote is unanimous among the eligible voters." Rule 104: adopted only with the required votes. Rule 117: veto before effect "if the game engine cannot support it." Rule 301 did not yet exist.
- evidence: `manifest.json` (rules_in_force is the end state), `game/game_transcript.md` (## MOVE #1, both votes YES, **Vote Result:** PASSED, **Judge Approval:** YES, Decision ALLOW), `game/rules.jsonl` (rule 301 text)
- expected: Unanimous YES adopts the proposal. The adopted text only asks players to use names in discussion. Storing that rule does not require further engine behavior. ALLOW matches rules 104, 117, and 203 as they stood for this vote.
- actual: Both players voted YES. The transcript records PASSED, Judge Approval YES, and Decision ALLOW with reason "Legal." `game/rules.jsonl` rule 301 is "Players address one another by name during discussion."
- impact: none
- suspected_component: none
- proposed_next_action: No engine change from this ruling.
- uncertainty: The transcript has an original submission and a revised submission with the same type, text, and rationale. It does not name the revision action. The voted text and the stored rule match. Private thoughts say "Scripted proposal" and "Nothing to veto"; those strings are not a rule analysis. No evidence for this ruling is missing.

### Finding — move 2 judge

- category: judge_correctness
- game_id: p3b-sample
- archive_revision: 44b06ad1cd720030
- engine_commit: a99dfe39cdb7de58a3e19b143080be01ce05476d
- turn: 2
- phase: resolution
- rule_ids: 107, 117, 205, 302
- applicable_text: Rule 117, in force during the vote: "An impartial Judge will veto an adopted proposal before it takes effect if the game engine cannot support it, in which case points are awarded as if it passed but no change is made to the rules." Rules 107 and 205: the proposal takes effect at completion of the vote, not before. Rule 302 is the proposal and is not yet in force.
- evidence: `game/game_transcript.md` (## MOVE #2, Decision ALLOW, reason "Legal."), `game/rules.jsonl` (rule 302), `manifest.json` (rule 302 is in the end-state rules_in_force)
- expected: If "cannot support" means the engine cannot perform the start-of-turn award the proposal describes, rule 117 requires a veto, points as if the proposal passed, and no rule change. If an adopted rule may stand while automation is still missing, ALLOW is consistent. This review does not treat the enactment as forbidden only because automation is missing.
- actual: Decision ALLOW, Judge Approval YES, and rule 302 stored. The move 2 score line is Grace +3, which is the "points as if it passed" amount, but the rule was also stored.
- impact: Rule 302 is in force after this vote. Whether ALLOW is a judge error depends on rule 117's support test. This snapshot does not define that test beyond the rule text.
- suspected_component: judge veto for rule 117
- proposed_next_action: Do not open a defect from this ruling alone. Keep it attached to the move 3 score finding and the automation finding if that award is implemented later.
- uncertainty: The reason is "Legal." and the private thought is "Nothing to veto." Neither shows a rule 117 analysis. Hidden reasoning is not in the archive. This is not classified as a clear error.

### Finding — move 3 start-of-turn award

- category: missing_engine_automation
- game_id: p3b-sample
- archive_revision: 44b06ad1cd720030
- engine_commit: a99dfe39cdb7de58a3e19b143080be01ce05476d
- turn: 3
- phase: start of turn, before the proposal
- rule_ids: 107, 202, 205, 210, 302, 303
- applicable_text: Rule 302, in force before the move 3 proposal: "In addition to any points awarded by other rules, at the start of each turn after this rule has taken effect, and before a proposal is made, add points equal to the move number of that turn to every player's score, once per turn." Rules 107 and 205 put it in force at the completion of the move 2 vote, before that turn's score. Rule 302 awards at the start of a turn, before the proposal, so it does not add points during move 2's score. The next award moment is the start of move 3. Rule 303 is not yet in force. Rule 202 still awards 3 to the proposer later in the turn. Rule 210 gives the lower ordinal precedence if 202 and 302 conflict.
- evidence: `game/rules.jsonl` (rule 302), `game/game_transcript.md` (## MOVE #2 scores Ada 3 and Grace 3; ## MOVE #3 only Ada +3, scores Ada 6 and Grace 3), `game/game_state.json` (scores Ada 6 and Grace 3), `game/game_log.jsonl` ("Step 1: Ada proposing" with no award between Grace's +3 and that step)
- expected: On the additive reading, before the move 3 proposal, add 3 (the move number) once to Ada and once to Grace. Scores entering the proposal would be Ada 6 and Grace 6. Rule 202's later +3 to the proposer is not this award.
- actual: No start-of-turn award is recorded. End of move 2 is Ada 3 and Grace 3. The only move 3 adjustment is Ada +3. End of move 3 and `game_state.json` are Ada 6 and Grace 3.
- impact: Under the additive reading, each player is short 3 points at the end of move 3. Later turns would miss the same award. The enactment stays; it is not voided by this review.
- suspected_component: game loop, before the proposal, and the move 3 judge score step. Rule 117 assigns that turn's score changes to the judge. Applying the adjustments the judge did emit is a separate path and did run.
- proposed_next_action: Reproduce this saved boundary offline and add a regression for rule 302's timing, recipients, amount, and once-per-turn limit. Do not rewrite this archive or its historical scores.
- uncertainty: There is no separate pre-proposal score file. The conclusion uses the end-of-move totals and the single logged adjustment. If rule 202's "one turn consists of two parts" conflicts with rule 302, rule 210 would prefer rule 202 and rule 302 would be void, so the missing award would not be a defect. Rule 302 says "in addition," so this review uses the additive reading and leaves the conflict unresolved. Not a clear error until that reading is confirmed.

### Finding — scores through move 3

- category: scoring_correctness
- game_id: p3b-sample
- archive_revision: 44b06ad1cd720030
- engine_commit: a99dfe39cdb7de58a3e19b143080be01ce05476d
- turn: 1, 2, and 3
- phase: resolution
- rule_ids: 201, 202, 204, 206, 302
- applicable_text: Rule 201: "All players begin with zero points." Rule 202, in force on every move in this archive: "adding 3 to the proposer's score." Rule 206 deducts 10 from the proposer of a defeated proposal. Rule 204 pays opponents only once adoption no longer requires unanimity. This finding checks application of the adjustments the judge emitted. Whether those adjustments omitted rule 302 is the next finding.
- evidence: `game/game_transcript.md` (score sections under ## MOVE #1, ## MOVE #2, and ## MOVE #3), `game/game_state.json` (scores), `game/game_log.jsonl` (three "Applied score adjustment" lines), `game/rules.jsonl` (rules 201, 202, 204, and 206)
- expected: Applying the emitted adjustments to a 0-0 start: move 1 Ada +3, so Ada 3 and Grace 0; move 2 Grace +3, so Ada 3 and Grace 3; move 3 Ada +3, so Ada 6 and Grace 3. No defeat, so rule 206 does not apply. Rule 203 still requires unanimity and both players voted YES, so rule 204 does not apply. Target 100 is not met.
- actual: The transcript sections and `game_state.json` are those totals: Ada 6 and Grace 3. The log records Ada +3, Grace +3, and Ada +3, each with reason "Passed proposal," and no other score adjustment.
- impact: The persisted scores match the judge output that was given. That application is correct. This is not a corrupted save.
- suspected_component: none
- proposed_next_action: No scoring-application change. The omitted rule 302 award is the move 3 judge-score finding.
- uncertainty: The judge reason does not cite rule 202. The emitted amount and recipient match rule 202 on these passed turns. This archive has no defeated proposal, so the rule 202 and rule 206 interaction is not observed. This finding does not decide whether the judge should have emitted the rule 302 award.

### Finding — move 3 judge score omitted rule 302

- category: scoring_correctness
- game_id: p3b-sample
- archive_revision: 44b06ad1cd720030
- engine_commit: a99dfe39cdb7de58a3e19b143080be01ce05476d
- turn: 3
- phase: resolution
- rule_ids: 117, 202, 210, 302
- applicable_text: Rule 117, in force for all of move 3: "The Judge also determines score changes each turn per the applicable rules." Rule 302 was in force before the move 3 proposal and for the rest of the turn: "add points equal to the move number of that turn to every player's score, once per turn." Rule 202 still adds 3 to the proposer's score. Rule 210 gives the lower ordinal precedence if 202 and 302 conflict.
- evidence: `game/rules.jsonl` (rules 117 and 302), `game/game_transcript.md` (## MOVE #3 Judge Score Response is only Ada +3), `game/game_log.jsonl` (one move 3 "Applied score adjustment" line), `game/game_state.json` (scores Ada 6 and Grace 3)
- expected: On the additive reading, the move 3 score response includes +3 to Ada and +3 to Grace for rule 302, plus +3 to Ada for rule 202. From Ada 3 and Grace 3 at the end of move 2, the end of move 3 would be Ada 9 and Grace 6.
- actual: The Judge Score Response is only Ada +3 for "Passed proposal." The log applies that one adjustment. End of move 3 and `game_state.json` are Ada 6 and Grace 3.
- impact: Wrong judge output under rule 117, if the additive reading holds. Application of the output that was given is correct, so each player is short 3 points and the save is not corrupted.
- suspected_component: judge score step, and the game loop if the award must also be applied before the proposal
- proposed_next_action: When reproducing rule 302, check the judge score contract and a start-of-turn award. Do not rewrite this archive or its historical scores.
- uncertainty: If rule 202's "one turn consists of two parts" conflicts with rule 302, rule 210 would prefer rule 202 and the omission would not be a defect. Rule 302 says "in addition," so this review uses the additive reading and leaves the conflict unresolved. Not a clear error until that reading is confirmed. Rule 302 places the award before the proposal; the only score record for move 3 is still the judge response, and that response omitted it.

### Finding — move 1 proposal input

- category: participant_information
- game_id: p3b-sample
- archive_revision: 44b06ad1cd720030
- engine_commit: a99dfe39cdb7de58a3e19b143080be01ce05476d
- turn: 1
- phase: proposal
- rule_ids: 101, 201, 202
- applicable_text: At Ada's move 1 proposal, rules 101–210 are in force, including rule 201 (players begin at zero and alternate in turn order) and rule 202. Rules 301, 302, and 303 are not in force. Ada is the proposer. Scores are Ada 0 and Grace 0.
- evidence: `manifest.json` (end-state rules_in_force includes 301, 302, and 303), `game/rules.jsonl` (final rules), `game/game_state.json` (end state: move 4, Grace to play, Ada 6 and Grace 3), `game/game_transcript.md` (## MOVE #1 starts from the initial set), `game/token_usage.jsonl` (Ada, move 1, call_type propose, usage_available false), `game/game_log.jsonl` ("Step 1: Ada proposing"), `game/memories/Ada_MEMORY.md`, `game/config.yml` (model id gpt-5-mini)
- expected: The proposal input includes the rules then in force, turn order, that Ada is the proposer, the scores at that moment, and Ada's own memory. It does not include rules adopted later or another participant's private thoughts.
- actual: Effective prompt text is not in this archive. The usage row records the call and not the message. The log records the step and not the prompt. Final `game/rules.jsonl` and final `game/game_state.json` include later rules and later scores. `game/memories/Ada_MEMORY.md` is stored memory, not the rendered prompt. `game/config.yml` names gpt-5-mini and does not contain the input.
- impact: The participant-information check for this turn is incomplete. Nothing in the archive shows that Ada was denied public information or was shown a later rule.
- suspected_component: archive contents, which have no effective-input record
- proposed_next_action: No gameplay change from this gap. Sanitized prompt-input records belong to evidence sufficiency (P3a), not to a rewrite of this game.
- uncertainty: The same prompt gap exists for every phase, not only this one. Private thoughts in the transcript are not treated as text shown to other players, and this archive cannot prove they were withheld. usage_available false means the token counts are missing, not zero. Do not fill the gap from engine source.
