# Game review

Copy this file for one archive. Keep the finished review outside the
game directory and outside the archive zip. It is not authoritative
game state.

Review each turn against the rules in force at that turn. Do not judge
an earlier turn by rules that were enacted, amended, or repealed later.
An unusual but valid strategic move is not a defect. If a file or fact
is absent, write `missing` and say so under uncertainty. Do not invent
it, and do not infer hidden reasoning.

Fill identity from `manifest.json` after `verify` succeeds.

- game_id:
- archive_revision:
- engine_commit:
- checkpoint:
- status:

`engine_commit` is `engine.commit`. Write `missing` when that field is
null.

## Checklist

Answer each category for every turn you review. Record the answer as a
finding block below, including a clean pass you rely on.

### 1. Judge correctness (`judge_correctness`)

Was the ruling consistent with the rules then in force, the timing, the
votes, precedence, and the facts in the archive? Separate an ambiguous
rule from a clear error. Rule 117's veto for behavior the engine cannot
perform is a ruling question. A legal rule the engine cannot yet
automate is not, by itself, forbidden.

### 2. Missing engine automation (`missing_engine_automation`)

Did an enacted rule require behavior the engine should perform on its
own, and did this archive show that behavior missing? Name the intended
timing, recipients, amount, and recurrence. Do not treat the enactment
as illegal only because automation is missing.

### 3. Scoring correctness (`scoring_correctness`)

From the rules then in force and the recorded events, calculate the
awards, deductions, recipients, timing, totals, and any victory
consequence. The ruleset in force decides that timing. In the initial
set, scoring is after the vote, so a change adopted on that turn can
apply to that turn's score when its own text covers that step. Separate
wrong judge output, wrong application of correct judge output, missing
automation, and incorrect persisted state.

### 4. Participant information (`participant_information`)

Did a player or the judge lack public information a human in that role
would have had (turn order, current proposer, rules then in force,
scores, prior public rulings, relevant public history)? Use the
effective input when the archive has it. The final transcript and the
final rules file are not that input. Do not require that a participant
see information they should not see. Private thoughts in the transcript
are not proof of what anyone else was shown.

## Findings

Copy this block once per finding. `category` is one of
`judge_correctness`, `missing_engine_automation`,
`scoring_correctness`, or `participant_information`.

`evidence` lists archive paths in backticks. Each path is `manifest.json`
or a `files` entry in `manifest.json`. Add a short locator after the
path (heading, rule id, or log message) when it helps.

### Finding

- category:
- game_id:
- archive_revision:
- engine_commit:
- turn:
- phase:
- rule_ids:
- applicable_text:
- evidence:
- expected:
- actual:
- impact:
- suspected_component:
- proposed_next_action:
- uncertainty:
