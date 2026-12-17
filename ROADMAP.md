# **Project Plan: Nomic LLM Engine**

> **Active sprint tasks are tracked in [SPRINT.md](./SPRINT.md).**
> This file tracks the long-term backlog, bug lists, and future work.

This document tracks the high-level plan for the `llm-nomic` project.

## Near-term delivery roadmap: real games and correctness

The immediate objective is a repeatable, virtual-first development loop:
run inexpensive subscription-backed games starting on the Grok Bot
virtual machine, later on a ChatGPT Dot VM (P0e), save them to Google
Drive, review correctness, and fix demonstrated engine and prompt
defects. No new competitive features are needed for this loop.

### How the daily team should use this roadmap

- Chief of Staff coordinates and maintains the existing YouTrack queue;
  PM/planner turns the next ready packet below into small LN issues with
  acceptance criteria; engineer implements; independent reviewer checks
  and merges under the current [team decisions](https://foster.youtrack.cloud/articles/LN-A-1).
  Preserve the existing roles and review gates.
- Each pass: read current LN issues, active claims and exact GitHub PR
  metadata; reconcile completed work and outstanding review findings.
  Do not create duplicate tickets or repeat already accepted work.
- Keep at least one independent offline packet ready when live sign-in,
  provider access, or another PR blocks progress. Continue ready work in
  dependency order; do not wait for the entire milestone to finish.
- Put active specifications in YouTrack and use SPRINT.md for sprint
  tracking. Keep this roadmap current as packets are accepted. Record
  blockers, next actor, evidence and the next actionable packet in the
  existing coordination process. Escalate genuine owner decisions only;
  no new scheduling service or coordination mechanism is required.
- Code changes require offline regression tests, make ci, independent
  review and the existing merge gates. Never run live inference in CI.

### P0 — Subscription-backed execution, OpenAI first (existing LN-1)

Container setup, bounded API game support (LN-5), and offline test
isolation (LN-7) are implemented. Live subscription acceptance is
not established. Follow the owner decisions recorded in the
[updated PR #152 review](https://github.com/aronfoster/llm-nomic/pull/152#issuecomment-7203821808)
and the later virtual-first correction: the first live sign-in and
game run on a VM, starting with the Grok Bot box, not on a personal
desktop.
Keep existing LN tickets and reconcile their scope and dependencies
rather than opening duplicates.

**P0a — First ChatGPT Business game on the Grok Bot VM, via Codex CLI.**
Sign in with ChatGPT (`dynamic_agent_client`) is implemented and
merged ([#149](https://github.com/aronfoster/llm-nomic/pull/149),
[#150](https://github.com/aronfoster/llm-nomic/pull/150),
[#151](https://github.com/aronfoster/llm-nomic/pull/151)). Keep that
code. The live route is blocked for Aron's ChatGPT Business org:
OpenAI returns `3p_delegated_access_policy_denied` even when the admin
settings allow third-party plan use. Do not keep retrying that route
for the first game.

The Codex CLI adapter is implemented and disabled by default
([#154](https://github.com/aronfoster/llm-nomic/pull/154)). The first
bounded game goes through OpenAI's official Codex CLI (`codex exec`)
on the Codex login that already works on this plan. llm-nomic invokes
that CLI as a subprocess. It does not borrow Codex's client id or
tokens, and it does not read or copy Codex auth files.
`create_api_client` refuses `openai_codex_cli` until
`python -m src.nomic_engine.live_run openai-codex-cli` registers it,
and the new-game picker does not offer `codex-cli`. The child
environment is an allowlist. It does not inherit the caller's
environment. `PATH` is `/usr/bin:/bin` plus the executable's directory
and, when that file is a wrapper whose target lives elsewhere, the
real interpreter's directory.

**Offline validation is done.** A fake executable records argv, cwd,
env, and stdin. Tests do not start the real `codex` binary and do not
make a network call. They cover a fresh process per call, the isolation
flags (shell, unified exec, and Code Mode features set false), feature
overrides limited to names from `codex features list` (a list that
cannot be read refuses the run; the CLI 0.163.0 floor does not send
`code_mode_mcp_result_dedup`), a
config-warning `error` item that does not hide a later command item, a
byte cap whose retained prefix cannot prove isolation stopping the game
instead of retrying, no parent API keys, missing usage as unavailable,
retry versus terminal auth, a tool item plus a 5xx stopping the game, a
tool item that stays terminal when a byte cap cuts a later line inside
a multi-byte character, an npm-style `#!/usr/bin/env node` wrapper whose
`node` is found on the allowlisted child PATH, a relative Codex
executable (or one found through a relative PATH entry) made absolute
before the game directory is created, and a refusal before any process
starts when a managed or requirements policy file is present or cannot
be statted. A top-level `managed-config-<namespace>.json` is included:
the home directory is listed by name, the file is not opened, and an
existing directory that cannot be listed refuses the start. A missing
home has no cache file. A per-call timeout
whose retained stdout is not the whole stream stops the game instead of
retrying. Exit 0 with an agent message and no `turn.completed` is a
protocol error. A deadline that elapses during the feature probe does
not count as a started `codex exec`. The cache refusal names the file
and points at docs/LIVE_RUN.md.
Preserve existing API-key modes without silent
paid fallback. Exact-head CI and independent review still gate the merge.

The offline checks do not prove the real CLI's effective tool mode.
`features.unified_exec=false` is ignored unless a managed requirement
pins it false. A model catalog `tool_mode` of Code Mode only still
registers `exec` and `wait`. A ChatGPT Business cloud requirements
fetch happens inside `codex exec`, after the preflight, when no cache
file is already on disk. The read-only sandbox still permits reads of
`CODEX_HOME`. Rejecting the JSONL event afterward does not undo that
read. macOS MDM preferences are not a file this check can see. An
offline `codex features list` cannot prove that no command-capable
tool will be exposed. Hiding the credential directory from tool
subprocesses is filesystem isolation and is not in this repository.
The options that do not copy auth are a separate OS user for the tool
sandbox, a container whose mount namespace does not expose
`CODEX_HOME` to tool processes, or a bind mount the sandbox cannot
read. That choice is still Aron's, before the first live game.

**Live acceptance is outstanding.** It is Aron's manual steps on the
Grok Bot VM, not a personal desktop and not a CI job. Before the first
live game, decide whether that VM isolates `CODEX_HOME` so a tool
subprocess cannot read it. The adapter will also refuse to start when
a cloud requirements cache or other pinning policy file is already in
the dedicated home. Codex 0.163.0 writes
`cloud-config-bundle-cache.json` on a Business, Enterprise, or
Education cloud-config fetch, and `--ephemeral` does not select the
without-cache loader. If that file (or `cloud-requirements-cache.json`,
or `managed-config-*`) appears after login and one real `codex exec`,
stop. Do not delete it and do not copy auth into a temporary
`CODEX_HOME`. Filesystem isolation of `CODEX_HOME` from tool
subprocesses is the follow-up decision, and it is not implemented
here. The commands are in docs/LIVE_RUN.md:

1. Sign in on that VM. llm-nomic does not run this command and does not
   read the auth file:

   ```sh
   mkdir -p "$HOME/.config/llm-nomic/codex-home"
   CODEX_HOME="$HOME/.config/llm-nomic/codex-home" codex login
   ```

   Choose the ChatGPT account. Do not pass an API key. Do not point
   `CODEX_HOME` at `~/.codex`.

2. One real `codex exec` (a plan call, not llm-nomic `--dry-run`), then
   list that `CODEX_HOME`. If `cloud-requirements-cache.json`,
   `cloud-config-bundle-cache.json`, or `managed-config-*` is present,
   stop. The live game waits on the filesystem-isolation decision
   above. The command is in docs/LIVE_RUN.md, "Cloud cache check before
   the live game".

3. Dry run. It prints the plan, does not start `codex`, and creates no
   game directory:

   ```sh
   python -m src.nomic_engine.live_run openai-codex-cli \
     --codex-home "$HOME/.config/llm-nomic/codex-home" --dry-run
   ```

4. Capped bounded game on that same VM, only if step 2 did not find a
   cloud cache:

   ```sh
   python -m src.nomic_engine.live_run openai-codex-cli \
     --codex-home "$HOME/.config/llm-nomic/codex-home"
   ```

Record the model, completed turns, stop reason, and sanitized usage in
LN-3/LN-1. A dry run is not acceptance. The game does not depend on a
ChatGPT Dot, Drive, or a sign-in on a personal desktop.

The Sign in with ChatGPT loopback
(`http://127.0.0.1:1455/auth/callback`) is the other route. It stays
implemented and blocked for this org. It is not the Codex login step,
and forwarding port 1455 does not sign Codex in.

**P0b — CLI context-isolation contract and offline harness.**
Independent offline planning and fixture work can proceed without
resuming the held Grok PRs. The Codex adapter in P0a is the first
implementation of this contract: offline tests pass, and a live
`codex` binary has not been shown to honor every flag. Further CLI
providers use the same contract against the engine's API input path:

- One fresh stateless invocation per call: no session continuation,
  CLI memory, or resume. Engine-owned game memory remains authoritative.
- Isolated working directory and HOME; no automatic project or context
  files (AGENTS.md, CLAUDE.md, GEMINI.md, rules directories or equivalent).
- Disable tools, MCP servers, hooks and web access. No arbitrary
  commands or host tools exposed to players or judges.
- The engine supplies the full prompt and system instructions. The
  CLI must not inject undisclosed agent context or change the intended
  participant information. Compare effective input against API-path
  fixtures; a fake executable alone cannot establish real CLI behavior.
- Usage must meet the budget guard's contract; missing usage is
  unavailable, not zero, and stops further calls. Preserve call,
  timeout, cancellation, output and process-cleanup safeguards.
- Share the adapter contract and lifecycle; provider-specific differences
  should be limited to flags and output parsing wherever practical.

Acceptance: offline tests with synthetic context/memory/tool canaries,
success/failure and repeated calls demonstrate the engine-side contract;
document evidence from supported CLI configuration and distinguish it
from unverified provider-side behavior. If context isolation cannot be
established, refuse live trial and retain only an eligible API path or
omit that provider.

**P0c — Grok CLI trial remains on hold.** The existing LN-4/LN-14
work and [#145](https://github.com/aronfoster/llm-nomic/pull/145) /
[#147](https://github.com/aronfoster/llm-nomic/pull/147) stay open and
untouched. They are not the path for the first game, and they are not
the next packet. Codex CLI is the first-game path. Revisit Grok only
after a bounded Codex game succeeds, then reconcile the adapter against
P0b, including existing LN-10/11 and review findings. Do not assume
earlier offline tests prove the real CLI contract. No silent paid
fallback or credential extraction.

**P0d — Claude Code, then Antigravity, offline.** Two small packets,
in that order, while Grok stays on hold and while the live Codex game
waits on Aron. Each provider is disabled by default and has to pass
the same offline isolation proofs as the Codex adapter: a fake
executable, no live CLI, no network call, fresh process per call,
isolated HOME and cwd, no tools, MCP, hooks, or web, engine-owned
prompt, and missing usage treated as unavailable. Only supported and
eligible invocation and authentication mechanisms. No assumption that
a subscription permits automated use. No unsupported sign-in and no
undocumented routes. Exclude a provider that cannot meet the contract
unless an approved API path is available. Separately billed inference
requires owner approval. These packets do not wait on the held Grok
PRs.

**P0e — Later ChatGPT Dot VM and other host acceptance.** Preserve
[LN-2](https://foster.youtrack.cloud/issue/LN-2) and
[LN-6](https://foster.youtrack.cloud/issue/LN-6) as the readiness and
later host-matrix goals. After P0a succeeds on the Grok Bot VM, pursue
the same supported subscription-backed path on at least one ChatGPT
Dot VM, independently of the CLI trial where possible. Verify actual
supported host/provider combinations, restart behavior, tool isolation,
usage and session persistence; record unsupported combinations without
quietly weakening the matrix. Prefer a fresh supported ``login`` on
each host so the credential file stays on that VM. If an
owner-authorized credential migration is used, follow the security
instructions in docs/LIVE_RUN.md: rotating refresh credentials must not
be used concurrently on different machines; use one machine at a time
or independent supported sign-ins. Never put credentials in game
archives, Drive, tickets, logs or Git. Do not copy another
application's credentials.

Acceptance: a genuine bounded game on a ChatGPT Dot VM (and any other
required host) using an eligible subscription, with sanitized evidence
and restart behavior. Do not conflate this later milestone with the
first Grok Bot VM game.

### P1 — Portable game records (start offline in parallel with P0)

**P1a — Archive contract and local export/import.** PM can schedule now.
Reuse the existing game instance directory as the authoritative data;
do not create a second game-state database.

- Export a uniquely identified, versioned snapshot of a game directory,
  including config, game_state.json, rules.jsonl, rules.md, transcript,
  structured game log, token_usage.jsonl, and any game-local memory,
  snapshots or other files needed for review and resume. Include a
  manifest with game ID, engine commit/version, ruleset, provider/model
  identifiers, personalities, effective non-secret settings, timestamps,
  completed turn/checkpoint, status and stop reason, file inventory and
  checksums. Preserve effective prompts or references plus exact
  revision sufficient to reconstruct them.
- Export completed, capped, failed and interrupted games. Make a
  consistent snapshot at a safe boundary; distinguish a resumable
  checkpoint from a diagnostic-only partial turn. Never imply a
  mid-turn state is safe to resume unless verified.
- Exclude credentials, environment files, provider homes, auth headers
  and tokens, unrelated files and sensitive diagnostic material. Use
  an explicit file selection and sanitized output; do not publish runtime
  game records to the public source repo. Record missing evidence rather
  than inventing it. Validate archive paths and integrity before import;
  no path traversal, symlink escapes or overwrite of an existing game.
- Acceptance: synthetic game export/import round-trip into a fresh
  directory preserves authoritative state and resumes at a verified
  checkpoint using fakes; negative tests cover secret canaries,
  corruption, collision and incomplete games. Reviewers can inspect
  the archive without executing its contents or invoking a model.
  Document the format and reproducible commands.

**P1a status:** implemented for review in
[LN-15](https://foster.youtrack.cloud/issue/LN-15)
([PR #155](https://github.com/aronfoster/llm-nomic/pull/155)).
`python -m src.nomic_engine.archive` exports, verifies, and imports a
sanitized zip. The format and commands are in
[docs/ARCHIVE.md](docs/ARCHIVE.md). Drive upload remains P1b.

**P1b — Google Drive handoff.** Depends on P1a; investigate authorized
Drive access on both hosts in parallel. Use an owner-controlled private
Drive location for game archives, not a public link or source repo.
Start with a simple supported upload/download workflow; automate only
where necessary for unattended daily runs. No new storage service.

- Give each snapshot a stable game ID and distinct revision; preserve
  originals, avoid duplicate uploads on retry, verify readback/checksum,
  and retain the local archive if upload fails.
- Acceptance: GrokBot exports a synthetic game, uploads it, and a Dot
  independently downloads and verifies/imports it (and vice versa).
  Record Drive file links/IDs and checksums in the relevant LN issue,
  not credentials. If a host lacks authorized access, record that
  blocker and retain local export capability.
- Status (2026-12-13): the Grok Bot side passed with the offline sample
  `p3b-sample` revision `44b06ad1cd720030`, in the private folder
  `Nomic/llm-nomic archives`. File ids, links, and checksums are in
  LN-21, and the procedure is in
  [docs/ARCHIVE.md](docs/ARCHIVE.md#google-drive-handoff-p1b). The
  cross-host half (a ChatGPT Dot VM downloading and verifying) is
  blocked until a Dot host exists (P0e).

### P2 — Inexpensive sample games

Depends on P0 for the selected host/provider and P1a for local capture;
P1b enables unattended cross-host review. Do not delay a locally
archivable authorized smoke game solely because Drive upload is pending.

- First use the existing cheap profile as a starting point (two players,
  one LLM judge, three turns; 60 calls, 150000 tokens, 1200 seconds per
  process, 60-second call timeout, 2048 output tokens). Select an
  actually supported inexpensive subscription model, adjusting the profile
  only as needed for its contract. Record exact limits and any differences.
  The ChatGPT-plan Responses route cannot send max_output_tokens;
  do not claim a 2048-token output cap for that route. Call, total-token,
  wall-time and per-call-timeout caps still apply. The token cap is
  approximate and can overshoot by one call. That call's prompt and
  output count, and for Anthropic the prompt includes cache write and
  cache read tokens. A restart restores the same total from
  `token_usage.jsonl`. No uncapped or separately billed runs without
  authorization.
- Run one short game per ready host, archive every outcome, and review
  before escalating length. Then run a small set of roughly 5–10-turn
  games, with varied personalities or proposals where useful to exercise
  rule changes, scoring and participant information. Increase length
  only when previous evidence is usable and budgets permit. Do not
  require games to reach victory; capped games are valuable.
- Acceptance: at least one genuine archived game from each required host,
  followed by several reviewable sample games. Each record identifies
  the exact engine revision, models, limits, usage and outcome. Stop
  repetitive live runs when a reproducible defect blocks meaningful play;
  route it to the fix queue instead.

### P3 — Correctness review of every sample game

PM may develop the review checklist and synthetic review fixtures in
parallel with P0/P1. Actual game review depends on recorded evidence.
Review against the rules and information in force at the specific turn,
not the final ruleset. Focus on four categories:

1. **Judge correctness:** Was the judge's ruling consistent with the
   applicable rules, timing, votes, precedence and available facts?
   Distinguish ambiguous rules from clear errors.
2. **Missing engine automation:** Did an enacted rule introduce behavior
   that the engine should be able to perform automatically but did not?
   Example: award every player points equal to the turn count at the
   specified phase. Determine the intended timing, recipients, amount
   and recurrence; identify the missing engine capability. Do not
   prohibit legitimate game-breaking rule changes merely because the
   engine cannot yet automate them.
3. **Scoring correctness:** Independently calculate expected point
   awards/deductions, recipients, timing, totals and victory consequences
   from applicable rules and events. Distinguish wrong judge output
   from wrong application of correct output, missing automation, or
   incorrect persisted state.
4. **Participant information:** Did a player or judge lack information
   a human in that role would reasonably know (e.g. turn order, current
   proposer, public rules, scores, prior rulings or relevant public
   history)? Inspect the actual effective input, not merely the final
   transcript. Do not reveal information a participant should not know.

For every finding record game/archive ID, engine revision, turn and
phase, rule IDs and applicable text, evidence pointers, expected versus
actual behavior, impact, suspected component and proposed next action.
Mark uncertainty and missing evidence explicitly; do not infer hidden
reasoning. Review artifacts are separate from authoritative game state.
An unusual but valid strategic move is not itself a defect.

**P3a — Evidence sufficiency:** verify a reviewer can reconstruct rules,
scores and turn order at each relevant step and inspect the public
information supplied to each participant, using existing logs first.
If necessary add minimal structured events/snapshots and sanitized
prompt-input records; test them offline. No hidden chain-of-thought
capture is required.

**P3a status:** Rules, end-of-turn scores, turn order, and the proposer
are reconstructed from the transcript, `game_state.json`, and the
initial ruleset. The messages sent to each player and the judge were
not recorded. The engine now appends one sanitized `PROMPT_INPUT`
record per LLM call to `game_log.jsonl` (no credentials, tokens, auth
headers, env values, or provider reasoning). Repeated message text is
stored once in that log; later copies cite its sha256, which keeps
the file under the archive's 32 MiB limit for ordinary games. See
[docs/EVIDENCE.md](docs/EVIDENCE.md) and
[LN-19](https://foster.youtrack.cloud/issue/LN-19)
([PR #159](https://github.com/aronfoster/llm-nomic/pull/159)).
Deferred: per-turn rules/score snapshot files (replay already yields
them), human-console capture, and writing the pre-change rule text
into the transcript's Original Text line. Prompt wording changes stay
with LN-18.

**LN-20:** A swallowed `game_log.jsonl` write was still remembered as
stored. Later `PROMPT_INPUT` lines cited that sha256 and omitted the
text, and reading the log then failed every record. Addressed in
[LN-20](https://foster.youtrack.cloud/issue/LN-20)
([PR #160](https://github.com/aronfoster/llm-nomic/pull/160)): a citation with
no stored text is `unresolved_repeat` on that message, and the other
records are still returned. A hash is not remembered when that log
file is known not to have grown. Malformed prompt lines still fail
the read. See
[docs/EVIDENCE.md](docs/EVIDENCE.md).

**P3b — Review workflow:** establish a repeatable Markdown review
template/checklist with the four categories and a sample reviewed
synthetic archive. Store reviews separately alongside the game in Drive
and reference actionable findings in LN. Independent review is useful
for disputed rulings; avoid duplicate tickets.

**P3b status:** the offline review checklist and a sample reviewed
synthetic archive are implemented for review in
[LN-16](https://foster.youtrack.cloud/issue/LN-16)
([PR #156](https://github.com/aronfoster/llm-nomic/pull/156)).
The procedure is in [docs/GAME_REVIEW.md](docs/GAME_REVIEW.md).
Reviews stay outside the game archive. Drive storage of reviews remains
with P1b.

### P4 — Gameplay-driven fixes and regression loop

- Triage concrete findings into existing or new LN issues. Prioritize
  incorrect rulings, corrupted state or scores, missing executable rule
  behavior and missing participant context over speculative features.
  Group duplicate manifestations by root cause, while retaining game
  evidence. Existing LN-8/9/13 and other open work remain in the queue
  with their existing dependencies and containment.
- For each fix, reproduce the smallest relevant game state and recorded
  model output offline; add regression tests that fail before the fix
  and pass afterward. Separate deterministic engine/scoring tests from
  judge/prompt-input contract tests. A mocked response alone does not
  establish improved live judge judgment; check that on a later bounded
  game. Do not rewrite prior game archives or silently change historical
  scores.
- For enacted automation, design bounded, validated engine behavior
  that applies at the correct phase and exactly once, survives resume,
  and preserves rule authority. Test the demonstrated rule, relevant
  negative cases and timing/recipient boundaries. Do not execute
  arbitrary model-generated code or grant access to host tools.
- Run offline CI and independent review; then use the next authorized
  short game to confirm practical behavior and discover the next set of
  issues. Compare against earlier archives; keep unresolved findings
  visible. This is a recurring loop, not a one-time milestone.

### Scheduling and completion

P0a is the first delivery priority. Offline Codex CLI validation is
done in [#154](https://github.com/aronfoster/llm-nomic/pull/154) and
the adapter stays disabled by default. Live acceptance is still Aron's
`codex login`, one real `codex exec` that lists `CODEX_HOME` for a
cloud cache, dry run, and capped game on the Grok Bot VM. If that
cache is present, the game waits on filesystem isolation of
`CODEX_HOME`. The Sign
in with ChatGPT route stays in the tree and stays blocked by
`3p_delegated_access_policy_denied`. P1a, P3 planning/fixtures and the
rest of the P0b contract are independent offline packets. Grok CLI
([#145](https://github.com/aronfoster/llm-nomic/pull/145) /
[#147](https://github.com/aronfoster/llm-nomic/pull/147)) remains on
hold. The next CLI packets are Claude Code, then Antigravity, each
with the same offline isolation proofs. P1b access discovery can proceed without
credentials being copied or new permissions being granted. The first P0a Grok Bot VM acceptance game need not wait for P1a; P2
sample runs begin as soon as an eligible route and local capture are ready. P3/P4 repeat
after each run. The PM should keep enough small, non-overlapping tickets
ready for daily work and use actual gameplay evidence to select further
engine improvements. Defer speculative UI, dynamic game structure and
other long-term features unless a review finding justifies them.

## LN-1 container readiness

Container bootstrap and quality checks: done
([Container readiness](docs/CONTAINERS.md)). SOCKS proxy support is included
without changing the container proxy settings. First Grok Bot VM subscription sign-in, capped live games and later ChatGPT
Dot host milestone acceptance remain open in
[LN-1](https://foster.youtrack.cloud/issue/LN-1). This does not replace the
coordinator/planner roles or close the milestone.

## Core Principles

Our architecture is built on these principles:

1.  **Security, Structure First:** Code will be secure and clean (ala Uncle Bob)
2.  **Engine vs. Instance:** The Game Engine is stateless and operates on "Game Instance" directories.
3.  **Permit Play** The Game Engine should allow game-breaking behavior if the players vote on it and judge allows it.
4.  **Authoritative Data:** The Game Instance is the sole authority on game state. `rules.jsonl` and `game_state.json` are the sources of truth.
5.  **Stand alone PRs:** All PRs are small enough to understand, `make ci` passes, and contain unit tests that cover new code

## Bug List Game Engine

### HIGH PRIORITY

- Addressed. [LN-18](https://foster.youtrack.cloud/issue/LN-18): Judge
  prompts follow the current ruleset. The current game's ruleset is
  the only authority (see [docs/LESSONS.md](docs/LESSONS.md)).
  - Judge scoring prompt: the SCORING SCOPE instruction (commit
    49069b8) is removed. The rules block is the pre-vote snapshot.
    The current rules decide whether an adopted change is already in
    effect for that scoring step (Rules 107, 202, and 205; LL-002).
    The state-maintenance prompt states the same fact, because it
    reads that block.
  - Judge veto prompt: voting flags are not the only mechanics the
    game can support. The judge adopts a rule and adjudicates
    unautomated mechanics, and vetoes only a proposal that cannot be
    adjudicated at all (LL-001).
  - Judge context: the proposal block no longer labels the proposer
    "(YOU)" (LL-003).
  - Evidence: game `live-20261209-144151`, archive revision
    `40e0dd469091f164`. The archive and its scores are unchanged.
- Addressed. [LN-22](https://foster.youtrack.cloud/issue/LN-22): A
  revision names its operation. A repeal revised into an amendment is
  voted on and applied as that amendment (rule 108 numbering). A
  revision that pairs REPEAL with new text, or AMEND with no resulting
  text, is retried and otherwise kept as the original proposal. The
  type is not inferred from the rationale, and the ballot is not
  reinterpreted after the vote.
  - Evidence: game `live-20261216-190415`, turn 1, proposal 301,
    rule 206. The historical archive is unchanged.

### Low Priority

- Rules 107, 202, and 205 interaction: an adopted change takes full effect at the completion of the vote that adopted it (Rules 107 and 205). Rule 202 scores after that vote, so a scoring change adopted this turn applies to this turn's score and does not apply before the vote. The judge scoring prompt follows the rules then in force and does not add a timing rule of its own. If 107, 202, or 205 are later amended, scoring follows the amended text.


## Future Work

This is the long-term backlog and TODO scratchpad.

### Engine Features

* **Improve LLM API Efficiency**
  * Should remove json instruction and have per-provider json flags set for 4 big providers. Fallback to the instruction for Ollama + new providers.
  * Implement async behavior (per model provider?)
    * Batch processing for 24 hour turn around (game summary?). Unlikely to benefit for the near future.
  * Can we get the "thinking" from thinking llm models? Add that as a new field into the logs and transcript?
    * Apparently you just tell them to put it in `<thinking>` blocks. Anthropic lets you pass a parameter, too. Gemini needs a parameter set. OpenAI doesn't share. Open models usually respect the `<thinking>` prompt.
    * We will not include this because it conflicts with json flags.
  * Explore https://openrouter.ai/ support for tokens/models, along with other providers
  * Cache token usage tested on xAI and Anthropic. Need to test behavior with Google, OpenAI, and Ollama.
    * Ollama should correctly log tokens but not use caching
    * Google and OpenAI should log token usage and show significant caching.
    * Need to add a note somewhere about minimum 16k tokens, recommend 32k tokens as a model context requirement

* **Rate Limiting & Cost Tracking**
  * Per-turn and per-game usage reports, optional call/token/wall bounds, per-call timeouts, and `max_output_tokens` landed with LN-5. Reports are built from `token_usage.jsonl`. Unavailable usage is listed separately from zero. A token cap is not precise: one call can overshoot by up to `max_output_tokens` plus its prompt, and missing usage stops the next call.
  * LN-8: Anthropic cache write and cache read tokens count in the live guard, in per-turn and per-game reports, and in totals restored from `token_usage.jsonl`. Each log line still stores the raw split. OpenAI, xAI, and Google input totals already include cache hits and are not increased again. A missing or null Anthropic cache count is zero when input and output are present, so older logs still resume. A negative or non-integer cache count is unavailable, not zero, including on a live response. A non-integer is logged with usage unavailable so resume does not read that null as zero.
  * Dollar cost per game is still open. It would need a price per million tokens, with optional per-game overrides.
  * Startup API-key checks are outside the game usage budget.
  * See README.md, "Inexpensive test games", for the cheap profile and `python -m src.nomic_engine.main --game_dir <dir> --turns 3`.
  
* **Game State & Rules**
  * Flag for whether to assess points after a withdrawal
  * Create more personalities: chaos monkey: tries to break the engine
  * Think more about the llm model picker
    * Should we allow custom model config per game (e.g., for new/local models not in `models.yml`)?
    * Shoudl we query provider APIs to get a list of available models?
  * Add the ability of the scoring judge to use random numbers, which would allow Suber's original rule 202 that used a D6 for scoring
    * Would be ideal to allow arbitary random ranges and math to enable creative scoring rules (e.g. 6 points plus a random 1-6 points)
  * Rule 113 asserts that players can quit. Right now we assume all players play forever. Should we remove this rule or add a way to quit the game? Need to track turns differently. Could be part of a more dynamic turn handling system.
  * Rule snapshots, memory snapshots, score snapshots for replays

* **Dynamic Game Structure**
  * Create "turn structure" game file that defines each step, and can be changed by the judge (maybe players, too, by consensus?). This allows extra steps to be created, or order of steps to be changed.
    * Therefore if rules change the turn steps (e.g an additional round of discussion after voting) it can be supported. Might need to ask the judge to define the steps and provide some guidance to the players.
  * Explore tool calling/MCP to allow players+judge to dynamically modify turn processing.
  * Update judge prompt to have it remind itself on future turns if game state must change.
  * Support for multiple votes per player

* **Game Loop: Looping**
  * ~~Explore running more than one turn on application execution~~ *(Sprint 39)*
  * ~~Improve console logging to only show game output, not INFO logging about engine steps~~ *(Sprint 39)*
  * ~~**Graceful soft-interrupt**: Detect a keypress (e.g., any non-Ctrl+C key) while a turn is running
    and finish the current turn cleanly before pausing, rather than hard-terminating. Requires
    background thread polling for input while the turn executes. Ctrl+C remains a hard interrupt.~~ *(Sprint 40)*
  * ~~**Full interactive CLI app**: Replace the current "one invocation =
    one turn" model with a single long-running process that is the primary way to play.
    The operator launches the CLI once and is presented with a menu to continue an existing
    game or create a new one. The selected game then runs turn-by-turn with no manual
    re-launch. When a game ends (or the operator quits), the menu returns. The CLI should
    never require the operator to pass `--game_dir` flags or know about internal file paths.~~ *(Sprint 40)*

### Visualization (Web app)

* Deferred: consider a read-only game viewer only if actual correctness reviews demonstrate that the existing transcript and structured archive are insufficient.

### Graphical UI

* Have a GUI for running the game in Electron (?)

### Development

* ~~Offline unit tests: importing the engine does not load `.env`. The
  suite drops provider credentials and, inside the pytest process,
  blocks synchronous TCP connects, non-loopback DNS lookups
  (`getaddrinfo` / `gethostbyname`), and non-loopback UDP `sendto`.
  A subprocess can still open its own sockets. `main()` loads `.env`
  after arguments are accepted; `--help` does not.~~ *(LN-7)*
* ~~Unexplained `# type: ignore` comments in the usage-budget tests
  are gone. The guarded SDK client is typed as `ApiClientProtocol`,
  typo payloads go through `model_validate`, and the shared-guard
  test builds a real `GameManager`. Assertions are unchanged.~~ *(LN-9)*
* Improve code documentation using markdown files for developers (especially Claude Code and Codex) to read
