# Evidence for a correctness review (LN-19)

A reviewer of one game must be able to reconstruct, at each relevant
turn and phase, the rules in force, every player's score, the turn
order and current proposer, and the public information each participant
was actually given. This note says where that evidence lives in the
game directory and in an LN-15 archive. The review procedure is
[GAME_REVIEW.md](GAME_REVIEW.md). The archive format is
[ARCHIVE.md](ARCHIVE.md).

`rules.jsonl`, `rules.md`, and `game_state.json` are the latest saved
state. They are overwritten on each save. Per-turn facts come from
replaying `game_transcript.md` and, for LLM calls made after this
change, from `PROMPT_INPUT` lines in `game_log.jsonl`. There is no
second state store. The `snapshots/` directory is allowlisted, and the
engine does not write it.

## Rules in force

**Where.** End state: `game/rules.jsonl` (authoritative) and
`game/rules.md` (a render of that file). Initial text: the ruleset
named by `manifest.json` `ruleset.sha256`, which `verify` reads from
`docs/rulesets/Nomic_Initial_Ruleset_v1.md` in the matching checkout.
Per turn: `game/game_transcript.md`.

**Replay.** Start from that initial ruleset, including the rule 208
target-score substitution game creation applies when `target_score` is
not 100. Walk `## MOVE #N` sections in order. A proposal with
`**Vote Result:** PASSED` and `**Judge Approval:** YES` is adopted.
Use the revised submission when the transcript has one. Apply `ADD`,
`AMEND`, `REPEAL`, and `TRANSMUTE` the way the engine does: amend and
transmute repeal the target and add the proposal id; repeal removes
the target and does not add the proposal id. Failed votes, vetoes,
withdrawals, and illegal proposals change nothing.

Under the initial set, rules 107 and 205 put that change at the
completion of the vote, and rule 202 scores after the vote. Phases
before the vote (proposal, discussion, revision, voting) still use the
rules from the previous completed move. The scoring step can use the
rule just adopted. If 107, 202, or 205 have themselves been changed,
follow the text then in force.

**Gap.** The files do not store a per-turn rules snapshot. Replay is
the record. One transcript field is easy to misread: for an adopted
amend, repeal, or transmute, `**Original Text (Rule …):**` is looked
up after the old rule has been removed, so the line is absent. The
previous text is the initial ruleset, or the `**New Text:**` of the
earlier turn that added it. A separate snapshot file is deferred. A
transcript fix that writes the pre-change text is deferred with it;
replay already recovers the text.

## Scores

**Where.** End of each completed move: `### Scores` in that move's
transcript section, written after the adjustments are applied. Deltas:
`### Judge Score Response` in the same section, and `Applied score
adjustment:` lines in `game_log.jsonl`. Latest save: `scores` in
`game_state.json`.

**Replay.** The `### Scores` list is every player's total after that
move's resolution. Scores change only in resolution, so proposal,
discussion, revision, and voting use the previous move's totals.
Before the first move, subtract that move's adjustments from its
`### Scores`. Creation starts every player at 0, and the subtraction
checks that without trusting the overwritten `game_state.json`.

**Gap.** None that blocks a review. A per-turn score file would copy
the transcript. It is deferred.

## RNG rolls

**Where.** When the scoring judge requests a random result, each
engine-computed roll is written in three places for that move:
`### RNG Rolls` in `game_transcript.md` (expression, individual
values, total, move number, and proposer), an `EVENT: rng_roll` line
in `game_log.jsonl` with the same fields, and the archive copies of
those two files. The latest RNG stream is `rng_state` in
`game_state.json`. An optional `rng_seed` in `config.yml` makes a
new game's rolls reproducible. Games that never request a roll omit
the transcript section. Saved games from before this facility still
load: missing `rng_seed` means OS entropy, and missing `rng_state`
starts a fresh stream.

**Replay.** Read `### RNG Rolls` for the move, then check that the
score adjustments use those totals. Do not treat a judge-invented
number as a roll; only engine-recorded results are authoritative.

## Votes

**Where.** Each completed move lists every player's ballot under
`### Votes` in `game_transcript.md`. A player who holds one vote is
recorded as `YES`, `NO`, or `ABSTAIN`. A player who holds more than
one vote, or who splits a ballot, is recorded with the directional
counts and the total, for example `YES 2 (2 votes)` or
`YES 1, NO 1 (2 votes)`. A player who currently holds zero votes is
recorded as `0 votes`. The same move then has a `**Vote Tally:**`
line with YES, NO, ABSTAIN, and TOTAL vote weights. The structured
`EVENT: vote_tally` line in `game_log.jsonl` repeats those totals and
the per-player ballots. Current allowances live in `vote_counts` in
`game_state.json`. A missing mapping, or a missing player, means one
vote, so games saved before this facility still load. Judge
`maintain_state` updates are listed under `### Judge State Maintenance`
when a vote-count change is applied. Archives copy those files.

**Replay.** Sum the recorded ballot weights. Do not count one vote
per player when a ballot shows a different allowance. Threshold,
majority, and unanimity checks use those summed weights.

## Turn structure

**Where.** Current steps: `game/turn_structure.yml`, written at game
creation and rewritten when the judge changes the sequence during
state maintenance. Games created before this file existed have no
copy; load uses the default propose, discuss, revise, vote, resolve
sequence. Each adopted change is also recorded as
`EVENT: turn_structure_updated` in `game_log.jsonl` (previous steps,
new steps, and the full structure) and under `### Judge State
Maintenance` in that move's `game_transcript.md` section. Archives
include `game/turn_structure.yml` when the file is present.

**Replay.** The structure in force for a move is the file as of the
previous completed move, plus any `turn_structure_updated` event on
an earlier adopted proposal. A missing file means the default
sequence. Step `guidance` text is player-facing and appears in
`PROMPT_INPUT` records when a model call received it.

## Turn order and proposer

**Where.** `turn_order` and `current_player_name` in
`game_state.json`. The player list in `config.yml` is the order game
creation wrote into `turn_order`. Each completed move names its
proposer on `**Proposer:**`. The label is the player name, then
personality and model in parentheses. The name is the first token.

**Replay.** The engine sets `turn_order` at creation and does not
change it. Judge state updates can change flags, `target_score`, and
`vote_counts`. They do not change `turn_order`. The proposer of move N is that
move's transcript line. After a non-victory save, `current_player_name`
is the next proposer and `move_number` is the next move, because the
turn advances before the save. On victory the turn does not advance,
so `current_player_name` is still the player who just moved.

**Gap.** None. The order is one stable list plus one proposer per
move, not a history that has to be inferred from a changing list.

## What each participant was given

**Where this was missing.** `token_usage.jsonl` records the move,
participant, call type, and token counts. It does not record the
messages. `game_log.jsonl` recorded the model's raw reply
(`Raw LLM response from …`) and not the request. `memories/` is what
the model wrote afterward. Prompt files in the checkout are templates,
not the text sent in that game. The sample archive in
`tests/fixtures/game_review/` and the game behind
[LESSONS.md](LESSONS.md) have no copy of the sent messages.

**Where it lives now.** Each LLM call appends one INFO line to
`game_log.jsonl`. The line is a logging JSON object whose `message`
is `PROMPT_INPUT ` plus one JSON object:

```json
{
  "kind": "prompt_input",
  "participant": "Ada",
  "call_type": "propose",
  "move_number": 1,
  "attempt": 1,
  "messages": [
    {
      "role": "system",
      "content": "...",
      "content_sha256": "<64 lowercase hex digits>"
    },
    {
      "role": "user",
      "content_sha256": "<64 lowercase hex digits>"
    }
  ]
}
```

`content_sha256` is the SHA-256 of the redacted text. `content` is
present the first time that text is written to this `game_log.jsonl`
in the current process. A later message with the same text omits
`content` and keeps the hash. Fill it from the earlier message in
this file with that hash. `iter_prompt_inputs` does that. When the
text is there, the message it returns has `content` set and
`unresolved_repeat` false. When the hash has no stored text earlier
in the file, that message is an unresolved repeat: `content` is
null and `unresolved_repeat` is true.

```json
{
  "role": "user",
  "content_sha256": "<64 lowercase hex digits>",
  "unresolved_repeat": true
}
```

The on-disk line has no `unresolved_repeat` field. The reader sets
it. Other messages in that record, and the other records in the
file, are still returned. Do not treat an unresolved repeat as an
empty prompt, and do not invent the missing text. A prompt line that
is not a valid record still fails the read. The error does not
include the line. A new process writes the text again the next time
it appears, so a resumed game stays readable on its own. A hash is
not treated as stored when this game-log file is known not to have
grown, so a write the logging module swallowed is not cited by a
later record.

`participant` is the player name, or `Judge`. `call_type` is one of
`propose`, `discuss`, `revise`, `vote`, `judge_veto`, `judge_score`,
`judge_maintain_state`, `memory_update`. `attempt` starts at 1. A
retry records the history sent on that attempt, including an earlier
assistant reply when the engine appended one. `memory_update` is sent
after the turn advances; its `move_number` is the move that just
finished, because that is the conversation being sent.

The player system message includes `=== GAME STATE ===` (move, scores,
turn order) and `=== ALL CURRENT RULES ===`. The judge system message
includes the rules, the proposal (with `**Proposer:**`), discussions,
votes, and `=== SCORES ===`. Those blocks are the public facts the
call received. Read them from the record, filling an omitted
`content` from the earlier message with the same `content_sha256`.
When that message is an unresolved repeat, the text is not in the
log. Do not reconstruct a prompt from the final transcript and then
treat that reconstruction as what was sent.

**Sanitization.** The logged copy replaces secret canaries with
`[redacted]`. Bearer tokens, `sk-` / `sk-ant-` / `sk-proj-` keys,
GitHub and Slack tokens, AWS access-key ids, and provider
`KEY=value` assignments are replaced where they match. A private-key
PEM is removed as a whole block: the BEGIN line, the encoded body,
and the END line. The archive scanner matches those delimiter lines
only, so replacing the BEGIN line alone would leave a usable key and
`export` would then accept the file. A BEGIN line with no END line
still drops the following PEM body lines. The messages actually sent
are not modified. The record has no auth headers, no environment
values, and no provider reasoning tokens. Assistant text is included
only when it was already part of the sent history. A match that
survives redaction still fails `export` and `verify`, because those
commands scan `game_log.jsonl`.

**Size.** `export` and `verify` refuse one file over 32 MiB, and a
refusal leaves no archive. Logging every message in full on every
call repeats the ruleset and the standing instructions often enough
that a long game can hit that limit after the game is over. The log
stores each distinct redacted message once per process and cites the
hash after that. What still grows is text that actually changed.
Unique prompt text that itself exceeds 32 MiB still cannot be
archived.

**Older games.** A log with no `PROMPT_INPUT` line has no effective
input. Absence is missing evidence, not an empty prompt. A
`PROMPT_INPUT` line from a build that stored `content` on every
message and no `content_sha256` does not match this record. Those
lines were never in a released archive.

**Deferred.** Human turns have no model call; the console text a human
saw is still only in the process output. Capturing it is a separate
change, and the sample games under review are LLM participants.
Changing what the judge or a player is shown, including the judge
proposal label and the scoring-scope wording, stays with LN-18. This
packet records the input the engine already builds.
