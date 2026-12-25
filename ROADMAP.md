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

### Status (2026-12-25)

- **P0a done.** The first native `openai-chatgpt-plan` game ran on the
  Grok Bot VM on 2026-12-09: `live-20261209-144151`.
- **P2.** The first sample, `live-20261216-190415`, ran 3 turns on
  2026-12-16 and found LN-22. Fixed and merged in
  [#164](https://github.com/aronfoster/llm-nomic/pull/164)
  (`623ccaea`).
- **Next gameplay, not bot work.** An 8-turn P2 sample, owned by
  Aron / the parent chat, then a P3 review of that archive.
- **CLI adapters.** P0b.1 (LN-24) merged in
  [#167](https://github.com/aronfoster/llm-nomic/pull/167)
  (`8f559576`). P0b.2 (LN-26) merged in
  [#168](https://github.com/aronfoster/llm-nomic/pull/168)
  (`198f3a91`). P0b.3 (LN-28) merged in
  [#169](https://github.com/aronfoster/llm-nomic/pull/169).
  Offline, disabled-by-default adapters for Antigravity CLI
  (`agy`, LN-31,
  [#170](https://github.com/aronfoster/llm-nomic/pull/170)) and
  Claude Code (LN-30,
  [#171](https://github.com/aronfoster/llm-nomic/pull/171),
  `dfb6e44a`) are merged. A live CLI trial remains deferred
  pending Aron's go-ahead. LN-27 context-isolation follow-ups and
  LN-32 Claude adapter cleanup are merged in
  [#176](https://github.com/aronfoster/llm-nomic/pull/176).
- **LN-42 / LN-43 (this packet).** A clean `--turns` stop now records
  `stop_reason: turn_limit` on `game_state.json`, and archive export
  reports that reason while the checkpoint stays resumable. Older
  games without the field still export `stop_reason: missing`.
  `live_run` accepts `--personalities` for a single name, a per-player
  list, or `random`. See
  [LN-42](https://foster.youtrack.cloud/issue/LN-42) and
  [LN-43](https://foster.youtrack.cloud/issue/LN-43).
- **LN-25 / LN-29.** Offline CLI runner safety boundary and pre-set
  cancellation. Launch is bound to verified fixture bytes and a
  private copy. `_refuse_provider_argv` splits shell-wrapper tokens.
  Child env is synthetic-only. Recorded `cwd` and prompt paths are
  checked before any prompt-file read. An already-cancelled call
  refuses before `Popen` and does not charge the budget. Grandchild
  cleanup documents the host `PID 1` reaper. See
  [LN-25](https://foster.youtrack.cloud/issue/LN-25) and
  [LN-29](https://foster.youtrack.cloud/issue/LN-29).
- **On hold, untouched (Aron's decision).** Codex CLI
  [#154](https://github.com/aronfoster/llm-nomic/pull/154)
  (`ln-codex-cli-provider`) and Grok CLI
  [#145](https://github.com/aronfoster/llm-nomic/pull/145)
  (`ln-4-grok-cli-contract`) /
  [#147](https://github.com/aronfoster/llm-nomic/pull/147)
  (`ln-13-live-run`).
- **Merged.** LN-8
  [#161](https://github.com/aronfoster/llm-nomic/pull/161),
  LN-9 [#163](https://github.com/aronfoster/llm-nomic/pull/163),
  LN-16 [#156](https://github.com/aronfoster/llm-nomic/pull/156),
  LN-17 [#157](https://github.com/aronfoster/llm-nomic/pull/157),
  LN-18 [#158](https://github.com/aronfoster/llm-nomic/pull/158),
  LN-19 [#159](https://github.com/aronfoster/llm-nomic/pull/159),
  LN-20 [#160](https://github.com/aronfoster/llm-nomic/pull/160),
  LN-21 [#162](https://github.com/aronfoster/llm-nomic/pull/162),
  LN-22 [#164](https://github.com/aronfoster/llm-nomic/pull/164),
  LN-24 [#167](https://github.com/aronfoster/llm-nomic/pull/167)
  (`8f559576`),
  LN-26 [#168](https://github.com/aronfoster/llm-nomic/pull/168)
  (`198f3a91`),
  LN-28 [#169](https://github.com/aronfoster/llm-nomic/pull/169),
  LN-31 [#170](https://github.com/aronfoster/llm-nomic/pull/170),
  LN-30 [#171](https://github.com/aronfoster/llm-nomic/pull/171)
  (`dfb6e44a`).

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
isolation (LN-7) are implemented. P0a is done: the first native
`openai-chatgpt-plan` game ran on the Grok Bot VM on 2026-12-09.
CLI subscription trials are not established. The owner decisions in
the
[updated PR #152 review](https://github.com/aronfoster/llm-nomic/pull/152#issuecomment-7203821808)
and the later virtual-first correction still apply: live sign-in and
games run on a VM, starting with the Grok Bot box, not on a personal
desktop.
Keep existing LN tickets and reconcile their scope and dependencies
rather than opening duplicates.

**P0a — DONE. First `openai-chatgpt-plan` game on the Grok Bot VM.**
Merged as
[#149](https://github.com/aronfoster/llm-nomic/pull/149),
[#150](https://github.com/aronfoster/llm-nomic/pull/150), and
[#151](https://github.com/aronfoster/llm-nomic/pull/151).
On 2026-12-09 the first native `openai-chatgpt-plan` game ran on the
Grok Bot VM: `live-20261209-144151` (archive revision
`40e0dd469091f164`, engine commit `a99dfe39`). It completed turn 2
and stopped on the 2-turn cap. Ada, Grace, and an LLM judge used
`chatgpt-plan` (`gpt-6.2-sol`, provider `openai_chatgpt_plan`). The
review is Appendix A of [docs/LESSONS.md](docs/LESSONS.md). The
archive stays outside the repository. The procedure for a later run
is [docs/LIVE_RUN.md](docs/LIVE_RUN.md). This game did not depend on
a ChatGPT Dot, Drive, or a sign-in on a personal desktop. Later hosts
are P0e.

**P0b — CLI context-isolation contract and offline harness.**
Merged. Independent of the held Grok CLI PRs
([#145](https://github.com/aronfoster/llm-nomic/pull/145),
[#147](https://github.com/aronfoster/llm-nomic/pull/147)) and the held
Codex CLI PR
([#154](https://github.com/aronfoster/llm-nomic/pull/154)). Do not
rebase, retarget, or otherwise touch those branches. No live CLI
trial in these packets. Any live trial is Aron's decision. If a
provider cannot meet the contract offline, do not add a live path
for it.

Shared contract, against the engine's API input path:

- One fresh stateless invocation per call: no session continuation,
  CLI memory, or resume. Engine-owned game memory remains authoritative.
- Isolated working directory and HOME; no automatic project or context
  files (AGENTS.md, CLAUDE.md, GEMINI.md, rules directories or equivalent).
- Disable tools, MCP servers, hooks and web access. No arbitrary
  commands or host tools exposed to players or judges.
- The engine supplies the full prompt and system instructions. The
  CLI must not inject undisclosed agent context or change the intended
  participant information. Compare what the CLI receives with the API
  path. A fake executable that is never compared to that path does not
  pass.
- Usage must meet the budget guard's contract; missing usage is
  unavailable, not zero, and stops further calls. Preserve call,
  timeout, cancellation, output and process-cleanup safeguards.
- Only documented invocation and authentication routes.
- Share the adapter contract and lifecycle; provider-specific differences
  should be limited to flags and output parsing wherever practical.

Document which evidence is engine-side (the invocation record) and
which provider-side behavior the tests do not prove. If context
isolation cannot be established, refuse a live trial and retain only
an eligible API path, or omit that provider.

Three small PRs, in order. Each needs offline tests and `make ci`.
No provider binary and no live or paid model call.

**P0b.1 — Invocation and prompt-fidelity contract.**
Encode the shared contract: one new process per call, no session or
resume, engine-built prompt, and a record of argv, cwd, env, and
stdin. Compare that record to the API-path input for the same call.
See [docs/CLI_CONTRACT.md](docs/CLI_CONTRACT.md).

Acceptance:

- Two sequential calls do not share a session id, resume flag, or
  CLI memory file.
- The recorded prompt matches the API-path fixture for that call.
- An invocation that continues a session fails the test.
- No provider binary is executed.

Status: merged in
[#167](https://github.com/aronfoster/llm-nomic/pull/167)
(`8f559576`, LN-24). The harness records a stub executable and
compares that record with the OpenAI, Anthropic, and Google
API-path input for the same engine messages.

LN-25 binds launch to verified fixture bytes, restricts the child
environment, validates recorded `cwd` and prompt paths before
reading, and splits shell-wrapper tokens in `_refuse_provider_argv`.
A token such as `'claude --print'` is refused. See
[LN-25](https://foster.youtrack.cloud/issue/LN-25). LN-29 refuses
an already-cancelled call before `Popen` and documents the host
`PID 1` orphan reaper. See
[LN-29](https://foster.youtrack.cloud/issue/LN-29).

**P0b.2 — Context-isolation harness.**
Depends on P0b.1. Give each call an isolated working directory and
HOME outside the repository. Plant canaries (`AGENTS.md`, `CLAUDE.md`,
`GEMINI.md`, and a rules directory) where a CLI would auto-load them.

Acceptance:

- Tests fail if cwd is the repository, if HOME is the real home, or
  if a canary path appears in argv, env, or stdin.
- Each call gets a fresh directory. Project files are not copied in.
- The notes distinguish the invocation record from provider-side
  behavior the tests do not prove.

Status: merged in
[#168](https://github.com/aronfoster/llm-nomic/pull/168)
(`198f3a91`, LN-26). Each call gets a fresh cwd and HOME outside
the repository and the caller home. Canaries are planted at
auto-load paths. See
[docs/CLI_CONTRACT.md](docs/CLI_CONTRACT.md).

**P0b.3 — Tools, MCP, hooks, web, and the usage lifecycle.**
Depends on P0b.2. The recorded invocation must disable tools, MCP,
hooks, and web access. Wire that record to the existing budget guard
and to timeout, cancellation, and process cleanup.

Acceptance:

- A fixture that enables a tool, an MCP server, a hook, or web
  access fails.
- Missing usage is unavailable, not zero, and stops the next call.
- Timeout and cancel tests reap the child process group.
- No live or paid call. Provider adapters are later packets.

Status: merged in
[#169](https://github.com/aronfoster/llm-nomic/pull/169)
(LN-28). Recorded invocations disable tools, MCP servers, hooks,
and web access. Missing usage is unavailable, not zero, and stops
the next call through the existing budget guard. Timeout and
cancellation reap the child process group. See
[docs/CLI_CONTRACT.md](docs/CLI_CONTRACT.md).

LN-27 follow-ups for the P0b.2 harness: temp-repo canary planting
so a hard-killed test cannot leave files in the live checkout;
synthetic multiline canary markers that do not treat a gameplay
filename mention as a leak; and a post-call cleanliness check that
can allow an adapter-declared provider state directory under the
isolated HOME. See
[docs/CLI_CONTRACT.md](docs/CLI_CONTRACT.md).

**P0c — Grok CLI, on hold (Aron's decision).**
[#145](https://github.com/aronfoster/llm-nomic/pull/145) (LN-4,
branch `ln-4-grok-cli-contract`) and
[#147](https://github.com/aronfoster/llm-nomic/pull/147) (LN-14,
branch `ln-13-live-run`) stay open and untouched. P0a no longer
gates them, and they are not the next bot packet. Do not rebase,
retarget, or reconcile them, including LN-10/11 and existing review
findings, unless Aron asks. Earlier offline tests on those branches
are not evidence that the real CLI meets P0b. A live Grok CLI trial
remains Aron's decision. No silent paid fallback or credential
extraction.

**Codex CLI, on hold (Aron's decision).**
[#154](https://github.com/aronfoster/llm-nomic/pull/154) (branch
`ln-codex-cli-provider`) stays open and untouched. It is not the
next adapter packet.

**P0d — Offline CLI adapters after P0b.**
Not gated on a Grok CLI trial. After P0b.1–P0b.3 merged, one
disabled-by-default adapter per provider was added. Each
adapter must prove offline, against a fake executable, that the
engine controls exactly what each call sees:

- one fresh stateless invocation per call
- no CLI-side memory, sessions, project files, or auto-loaded context
  files (AGENTS.md, CLAUDE.md, GEMINI.md, rules directories)
- tools, MCP, hooks, and web disabled
- the full prompt built by the engine
- what the CLI receives compared with the API path
- only documented invocation and authentication routes

Neither adapter is on the default game path. There is no silent paid
fallback and no undocumented sign-in. A live trial of either CLI is
Aron's decision and is outside these packets. A provider that cannot
meet the contract is omitted unless an approved API path already
exists. Separately billed inference requires owner approval.

**P0d.1 — Claude Code (Claude CLI), disabled by default.**
Offline adapter for the Claude CLI. Canaries include `CLAUDE.md`.

Acceptance:

- Fake-CLI tests show a fresh process per call, no session, and no
  load of `CLAUDE.md`, `AGENTS.md`, or a rules directory.
- Tools, MCP, hooks, and web are disabled in the recorded invocation.
- Prompt bytes match the API-path fixture.
- Missing usage stops the next call.
- The default game path does not select this provider.
- `make ci` passes with no live or paid call.

Status: offline adapter merged as LN-30 in
[#171](https://github.com/aronfoster/llm-nomic/pull/171)
(`dfb6e44a`). The adapter stays disabled by default and is not
selected by the default game path. Live trials remain deferred
pending Aron's go-ahead. LN-32 wired the unused adapter helpers
into the default-path refusal and contract tests.

**P0d.2 — Antigravity CLI (`agy`, Gemini), disabled by default.**
Same packet for Google's Antigravity CLI. Canaries include
`GEMINI.md`.

Acceptance:

- The same offline proof as P0d.1, against a fake `agy`, including
  `GEMINI.md`.
- Disabled by default. `make ci` passes with no live or paid call.

Status: offline adapter merged as LN-31 in
[#170](https://github.com/aronfoster/llm-nomic/pull/170). Live
trials remain deferred pending Aron's go-ahead.

**P0e — Later ChatGPT Dot VM and other host acceptance.** Preserve
[LN-2](https://foster.youtrack.cloud/issue/LN-2) and
[LN-6](https://foster.youtrack.cloud/issue/LN-6) as the readiness and
later host-matrix goals. P0a has succeeded on the Grok Bot VM. This
later packet pursues the same supported subscription-backed path on
at least one ChatGPT Dot VM, independently of the CLI work where
possible. Verify actual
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

### P1 — Portable game records

**P1a — Archive contract and local export/import.** Merged; see status
below.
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

**P1a status:** merged in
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
  [docs/ARCHIVE.md](docs/ARCHIVE.md#google-drive-handoff-p1b).
  That write-up is merged in
  [LN-21](https://foster.youtrack.cloud/issue/LN-21)
  ([PR #162](https://github.com/aronfoster/llm-nomic/pull/162)).
  The cross-host half (a ChatGPT Dot VM downloading and verifying) is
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

**P2 status:** the first sample, `live-20261216-190415`, ran 3 turns
on 2026-12-16 and found
[LN-22](https://foster.youtrack.cloud/issue/LN-22). `LLMPlayer.revise`
kept the original proposal type, so a repeal revised into an amendment
deleted the rule and never enacted the new one (turn 1, proposal 301,
rule 206 removed, rule 301 not enacted). Fixed and merged in
[PR #164](https://github.com/aronfoster/llm-nomic/pull/164)
(merge commit `623ccaea`). The historical archive was not rewritten.

Next sample: an 8-turn P2 game, owned by Aron / the parent chat, not
by this backlog. After that archive exists, P3 review of it is the
next correctness pass. Do not start that run as bot work.

### P3 — Correctness review of every sample game

The review checklist (LN-16) and prompt-input evidence (LN-19, LN-20)
are merged. The next review is of the 8-turn P2 sample after Aron /
the parent chat runs it. That review is not bot work until the archive
exists. Actual game review depends on recorded evidence.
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
[docs/EVIDENCE.md](docs/EVIDENCE.md). Merged in
[LN-19](https://foster.youtrack.cloud/issue/LN-19)
([PR #159](https://github.com/aronfoster/llm-nomic/pull/159)).
Deferred: per-turn rules/score snapshot files (replay already yields
them), human-console capture, and writing the pre-change rule text
into the transcript's Original Text line. Prompt wording changes are
merged with LN-18
([PR #158](https://github.com/aronfoster/llm-nomic/pull/158)).

**LN-20:** A swallowed `game_log.jsonl` write was still remembered as
stored. Later `PROMPT_INPUT` lines cited that sha256 and omitted the
text, and reading the log then failed every record. Addressed and
merged in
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

**P3b status:** merged. The offline review checklist and a sample
reviewed synthetic archive landed in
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
  evidence. LN-8
  ([#161](https://github.com/aronfoster/llm-nomic/pull/161)) and LN-9
  ([#163](https://github.com/aronfoster/llm-nomic/pull/163)) are merged.
  LN-22
  ([#164](https://github.com/aronfoster/llm-nomic/pull/164)) is merged.
  LN-13 stays with the held Grok CLI PRs
  ([#145](https://github.com/aronfoster/llm-nomic/pull/145) /
  [#147](https://github.com/aronfoster/llm-nomic/pull/147)), Aron's
  decision, and is not next bot work.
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

P0a is done (2026-12-09). The next sample is an 8-turn P2 game owned
by Aron / the parent chat, then a P3 review of that archive. Neither
is bot work.

Next eligible bot work:

1. Live CLI trials stay deferred pending Aron's go-ahead. P0b.1
   merged in
   [#167](https://github.com/aronfoster/llm-nomic/pull/167)
   (`8f559576`). P0b.2 merged in
   [#168](https://github.com/aronfoster/llm-nomic/pull/168)
   (`198f3a91`). P0b.3 merged in
   [#169](https://github.com/aronfoster/llm-nomic/pull/169).
   Offline P0d.1 (LN-30,
   [#171](https://github.com/aronfoster/llm-nomic/pull/171)) and
   P0d.2 (LN-31,
   [#170](https://github.com/aronfoster/llm-nomic/pull/170)) are
   merged and remain disabled by default. LN-25 and LN-29 are the
   offline harness follow-ups for launch binding, cancellation, and
   cleanup evidence. Independent of the held CLI PRs.

On hold, untouched, Aron's decision: Codex CLI
[#154](https://github.com/aronfoster/llm-nomic/pull/154) and Grok CLI
[#145](https://github.com/aronfoster/llm-nomic/pull/145) /
[#147](https://github.com/aronfoster/llm-nomic/pull/147).

P1a is merged (LN-15, #155). P1b's Grok Bot upload is recorded
(LN-21, #162); the Dot half waits on P0e. Do not copy credentials or
grant new permissions for that half. P3a evidence logging (LN-19,
#159; LN-20, #160), the lessons register (LN-17, #157), the judge-prompt
fix (LN-18, #158), and the P3b checklist (LN-16, #156) are merged.
P3/P4 repeat after each recorded game. Defer speculative UI, dynamic
game structure, and other long-term features unless a review finding
justifies them.

## LN-1 container readiness

Container bootstrap and quality checks: done
([Container readiness](docs/CONTAINERS.md)). SOCKS proxy support is included
without changing the container proxy settings. The first Grok Bot VM
`openai-chatgpt-plan` game ran on 2026-12-09 (P0a). Later ChatGPT Dot
host acceptance remains open in
[LN-1](https://foster.youtrack.cloud/issue/LN-1) and P0e. This does not
replace the coordinator/planner roles or close the milestone.

## Core Principles

Our architecture is built on these principles:

1.  **Security, Structure First:** Code will be secure and clean (ala Uncle Bob)
2.  **Engine vs. Instance:** The Game Engine is stateless and operates on "Game Instance" directories.
3.  **Permit Play** The Game Engine should allow game-breaking behavior if the players vote on it and judge allows it.
4.  **Authoritative Data:** The Game Instance is the sole authority on game state. `rules.jsonl` and `game_state.json` are the sources of truth.
5.  **Stand alone PRs:** All PRs are small enough to understand, `make ci` passes, and contain unit tests that cover new code

## Bug List Game Engine

### HIGH PRIORITY

- Addressed and merged in
  [#158](https://github.com/aronfoster/llm-nomic/pull/158).
  [LN-18](https://foster.youtrack.cloud/issue/LN-18): Judge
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
- Addressed and merged in
  [#164](https://github.com/aronfoster/llm-nomic/pull/164)
  (`623ccaea`).
  [LN-22](https://foster.youtrack.cloud/issue/LN-22): `LLMPlayer.revise`
  kept the original proposal type, so a repeal revised into an
  amendment deleted the rule and never enacted the new one. A
  revision now names its operation. A repeal revised into an amendment is
  voted on and applied as that amendment (rule 108 numbering). A
  revision that pairs REPEAL with new text, or AMEND with no resulting
  text, is retried and otherwise kept as the original proposal. The
  type is not inferred from the rationale, and the ballot is not
  reinterpreted after the vote.
  - Evidence: game `live-20261216-190415`, turn 1, proposal 301,
    rule 206. The historical archive is unchanged.
- Addressed. [LN-23](https://foster.youtrack.cloud/issue/LN-23): A
  failed vote skips `get_veto`, and `LLMJudge.turn_history` was seeded
  only there. `assess_scores` and the following `update_memory` then
  ran without the system message, the ruleset, the turn, or prior
  judge memory, and the memory update overwrote `Judge_MEMORY.md`.
  The first judge call of a turn now seeds that prefix, and a call
  that already has it does not seed again. A withdrawal never reaches
  scoring; the judge memory update on that path returns before any
  model call. Passed-but-vetoed scoring and Rule 117 stay with LN-18.
  - Evidence: game `live-20261217-135744`. The archive and its scores
    are unchanged.
- Addressed. [LN-40](https://foster.youtrack.cloud/issue/LN-40): A
  forfeit withdrawal omitted `MOVE #N` from `game_transcript.md`, and
  the judge logged `no turn responses cached, skipping memory update`.
  The withdrawn turn is now written with the proposal, discussion,
  forfeit outcome, and scores. An empty judge cache on that path is
  the designed skip, so the memory update returns without a warning.
  - Evidence: game `live-20261224-184207`, turn 2.
- Addressed. [LN-41](https://foster.youtrack.cloud/issue/LN-41): A
  withdrawn proposal kept its ID available, so the next proposal
  reused it. `next_proposal_id` now advances when a proposal is
  withdrawn, including a retry pivot, so IDs stay unique across
  turns.
  - Evidence: game `live-20261224-184207`, proposals 302 on turns 2
    and 3.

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
  * Done, merged in [LN-8](https://foster.youtrack.cloud/issue/LN-8) ([#161](https://github.com/aronfoster/llm-nomic/pull/161)): Anthropic cache write and cache read tokens count in the live guard, in per-turn and per-game reports, and in totals restored from `token_usage.jsonl`. Each log line still stores the raw split. OpenAI, xAI, and Google input totals already include cache hits and are not increased again. A missing or null Anthropic cache count is zero when input and output are present, so older logs still resume. A negative or non-integer cache count is unavailable, not zero, including on a live response. A non-integer is logged with usage unavailable so resume does not read that null as zero.
  * Dollar cost per game is still open. It would need a price per million tokens, with optional per-game overrides.
  * Startup API-key checks are outside the game usage budget.
  * See README.md, "Inexpensive test games", for the cheap profile and `python -m src.nomic_engine.main --game_dir <dir> --turns 3`.
  
* **Game State & Rules**
  * Flag for whether to assess points after a withdrawal
  * Create more personalities: chaos monkey: tries to break the engine
  * Think more about the llm model picker
    * Should we allow custom model config per game (e.g., for new/local models not in `models.yml`)?
    * Shoudl we query provider APIs to get a list of available models?
  * ~~Add the ability of the scoring judge to use random numbers, which would allow Suber's original rule 202 that used a D6 for scoring~~ *(LN-33, [#173](https://github.com/aronfoster/llm-nomic/pull/173))*
    * ~~Would be ideal to allow arbitary random ranges and math to enable creative scoring rules (e.g. 6 points plus a random 1-6 points)~~
  * Rule 113 asserts that players can quit. Right now we assume all players play forever. Should we remove this rule or add a way to quit the game? Need to track turns differently. Could be part of a more dynamic turn handling system.
  * Rule snapshots, memory snapshots, score snapshots for replays

* **Dynamic Game Structure**
  * ~~Create "turn structure" game file that defines each step, and can be changed by the judge (maybe players, too, by consensus?). This allows extra steps to be created, or order of steps to be changed.~~ *(LN-35)*
    * ~~Therefore if rules change the turn steps (e.g an additional round of discussion after voting) it can be supported. Might need to ask the judge to define the steps and provide some guidance to the players.~~
    * Implemented: `turn_structure.yml` holds the ordered steps. Missing files keep the default sequence. The judge can replace the structure during `maintain_state`; invalid updates retry and do not overwrite the file. Changes are logged in `game_log.jsonl`, `game_transcript.md`, and archives. Player consensus edits are still open.
  * Explore tool calling/MCP to allow players+judge to dynamically modify turn processing.
  * Update judge prompt to have it remind itself on future turns if game state must change.
  * ~~Support for multiple votes per player~~ *(LN-36, [#174](https://github.com/aronfoster/llm-nomic/pull/174))*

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
  test builds a real `GameManager`. Assertions are unchanged.~~ *(LN-9, [#163](https://github.com/aronfoster/llm-nomic/pull/163))*
* Improve code documentation using markdown files for developers (especially Claude Code and Codex) to read
