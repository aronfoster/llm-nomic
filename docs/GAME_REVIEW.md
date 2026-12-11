# Game review (LN-16)

A review is a Markdown checklist stored beside a game archive. It is
not authoritative game state. Do not put it in the game directory, and
do not add it to the archive zip. Drive handoff (P1b) is where a review
will sit next to the archive. An actionable defect is referenced from
YouTrack. This procedure does not open a ticket by itself.

The checklist covers the four P3 categories: judge correctness, missing
engine automation, scoring correctness, and participant information.
Review each turn against the rules in force at that turn, not the final
ruleset.

## What you need

- The `.lnomic.zip` archive produced by
  `python -m src.nomic_engine.archive export`
- A checkout that can run `verify` against that archive (the checkpoint
  replay reads `docs/rulesets/Nomic_Initial_Ruleset_v1.md`)
- No model API, no credentials, and no game process

`verify` does not call a model. It does not execute the archive.

## Produce a review

1. Verify the archive. Do not run the game.

   ```bash
   python -m src.nomic_engine.archive verify path/to/game.lnomic.zip
   ```

   Exit 0 means the manifest matches the bytes. The command writes
   nothing. Exit 1 means the archive was refused. Record that refusal as
   the finding. Do not review past a failed integrity check by guessing
   missing files.

2. Unzip to a scratch directory and read the files. Do not import the
   archive into a game directory and then start a turn. Unzipping only
   reads. `import` is for resume, which is outside a review.

3. Copy [docs/templates/game_review_template.md](templates/game_review_template.md).

4. Copy identity from `manifest.json`:

   - `game_id`
   - `revision` (this is the archive revision, the first 16 hex digits
     of `content_sha256`)
   - `engine.commit` (write `missing` when it is null)
   - `checkpoint` (`kind`, `verified`, `completed_turn`)
   - `status` and `stop_reason`

   `engine.commit` names the exporter's checkout. Prompt-template files
   in that checkout describe what the engine intended to send. They are
   not a copy of the messages this game sent. Cite them only as engine
   context, never as the effective input, unless the archive itself
   contains that input. Games run with the P3a recorder store that
   input in `game/game_log.jsonl` as `PROMPT_INPUT` lines. How to read
   them, and how to reconstruct rules, scores, and the proposer from
   the files that already existed, is in
   [docs/EVIDENCE.md](EVIDENCE.md). An archive with no `PROMPT_INPUT`
   line does not contain the effective input.

5. Reconstruct the rules in force at each step from
   `game/game_transcript.md`. The ruleset in force in that game decides
   when an adopted change takes effect. A proposal that shows
   `**Vote Result:** PASSED` and `**Judge Approval:** YES` is adopted.
   In the initial set, rules 107 and 205 put that moment at the
   completion of the vote, and rule 202 scores after the vote, so the
   new rule can already apply to that turn's score. Do not apply it to
   the proposal or the vote that adopted it, and do not apply a later
   rule to an earlier turn. If 107, 202, or 205 have been changed,
   follow the text then in force instead of this initial reading.
   The final `rules_in_force` list and the final `game/rules.jsonl` are
   the end state. Quote rule text from `game/rules.jsonl` only when
   that text is the text that was in force at the step you are judging.
   If a rule was amended or repealed later, replay the transcript onto
   the initial ruleset as described in
   [docs/EVIDENCE.md](EVIDENCE.md). An adopted amend, repeal, or
   transmute does not leave the replaced rule's previous text in an
   Original Text line: that line is written after the old rule has
   already been removed. The previous text is the initial ruleset, or
   the New Text of the earlier turn that added it.

6. Walk the four categories in the template for each turn. Phases in
   the engine log are proposal (`Step 1`), discussion (`Step 2`),
   revision (`Step 3`), voting (`Step 4`), and resolution (`Step 5`,
   covering veto, score, and state maintenance). Use the phase the rule
   names when the log has no separate step for it, such as an award at
   the start of a turn before the proposal.

7. Write one finding block per observation. That includes a clean pass
   you rely on and an explicit gap. Every finding has:

   - game id and archive revision
   - engine commit (`missing` when the manifest has none)
   - turn and phase
   - rule ids and the applicable text
   - evidence pointers
   - expected and actual behavior
   - impact
   - suspected component
   - proposed next action
   - uncertainty, including missing evidence

   Evidence paths are `manifest.json` or a path listed in `files`. If
   the inventory marks a file `missing`, cite that entry and describe
   the gap. Do not invent a score, a prompt, or a rule.

8. Save the Markdown beside the archive, outside the game directory.
   A later Drive upload keeps that same split. Do not edit
   `game_state.json`, `rules.jsonl`, or the zip to match the review.

An unusual but valid strategic move is not a defect. Ambiguous rules
stay marked uncertain. Do not infer hidden reasoning from a short
`private_thoughts` string.

## The four categories

**Judge correctness.** Was the ruling consistent with the rules then
in force, the timing, the votes, precedence, and the facts on record?
Separate an ambiguous rule from a clear error.

**Missing engine automation.** Did an enacted rule require behavior the
engine should perform automatically, and is that behavior missing from
this archive? Name timing, recipients, amount, and recurrence. Do not
prohibit the rule only because the engine cannot yet automate it.

**Scoring correctness.** Independently calculate awards, deductions,
recipients, timing, totals, and victory consequences. The ruleset in
force decides that timing. Under the initial set, scoring follows the
vote, so the adopting turn's score can include the new rule. Separate
wrong judge output, wrong application of correct judge output, missing
automation, and incorrect persisted state.

**Participant information.** Did a player or the judge lack public
information a human in that role would have had? Inspect the effective
input when the archive contains it. `PROMPT_INPUT` records in
`game/game_log.jsonl` are that input. Do not treat the final transcript
as that input, and do not require a participant to see information they
should not see.

## Sample

The checked-in pair is a three-turn game built offline with fakes:

- Archive: `tests/fixtures/game_review/p3b-sample.lnomic.zip`
- Review: [docs/examples/game_review/p3b-sample-review.md](examples/game_review/p3b-sample-review.md)
- Builder: `tests/fixtures/game_review/build_sample.py`

The builder uses in-process fakes. It does not call a model. Run it
from the repository root. The script puts that root on `sys.path`, so
`PYTHONPATH` is not required:

```bash
python tests/fixtures/game_review/build_sample.py
```

The committed zip was exported with:

```bash
python -m src.nomic_engine.archive export \
  --game-dir <p3b-sample> \
  --output tests/fixtures/game_review/p3b-sample.lnomic.zip
```

`game_log.jsonl` and `token_usage.jsonl` contain timestamps, so running
the builder again does not reproduce the committed revision. Review the
committed zip. Do not regenerate it in order to make a test pass.

```bash
python -m src.nomic_engine.archive verify \
  tests/fixtures/game_review/p3b-sample.lnomic.zip
```

The sample review was written by reading that zip. It records a clean
judge pass, an uncertain veto question, a missing start-of-turn award,
a move 3 judge score that omits that award, a correct application of
the adjustments the judge did emit, and a participant-information gap.
Effective prompt text is not in this archive.

## What a review must not do

- Start `python -m src.nomic_engine.main`, resume the game, or call a
  model to see what a judge would say now
- Execute anything stored in the archive
- Treat private thoughts as text other participants were shown
- Treat the final ruleset as the rules of an earlier turn
- Copy credentials, `.env` files, or tokens into the review
