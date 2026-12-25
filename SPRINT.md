# Sprint 41 — P0b CLI context isolation

Sprint 40 (full interactive CLI console) is complete. This file is the
active sprint. Acceptance criteria match
[ROADMAP.md](./ROADMAP.md) P0b and P0d.

**Goals:**

- Land the offline CLI context-isolation contract and harness
  (P0b.1, then P0b.2, then P0b.3).
- After that contract is merged, add one offline, disabled-by-default
  adapter each for Claude Code (the Claude CLI) and Google's
  Antigravity CLI (`agy`, Gemini).
- No live or paid model call. Any live CLI trial is Aron's decision.

## Current status (2026-12-25)

- P0a is done. The first native `openai-chatgpt-plan` game ran on the
  Grok Bot VM on 2026-12-09 (`live-20261209-144151`).
- The first P2 sample, `live-20261216-190415`, ran 3 turns on
  2026-12-16 and found LN-22 (`LLMPlayer.revise` kept the original
  proposal type). Fixed and merged in
  [#164](https://github.com/aronfoster/llm-nomic/pull/164)
  (`623ccaea`).
- Merged: LN-8
  [#161](https://github.com/aronfoster/llm-nomic/pull/161), LN-9
  [#163](https://github.com/aronfoster/llm-nomic/pull/163), LN-16
  [#156](https://github.com/aronfoster/llm-nomic/pull/156), LN-17
  [#157](https://github.com/aronfoster/llm-nomic/pull/157), LN-18
  [#158](https://github.com/aronfoster/llm-nomic/pull/158), LN-19
  [#159](https://github.com/aronfoster/llm-nomic/pull/159), LN-20
  [#160](https://github.com/aronfoster/llm-nomic/pull/160), LN-21
  [#162](https://github.com/aronfoster/llm-nomic/pull/162), LN-22
  [#164](https://github.com/aronfoster/llm-nomic/pull/164), LN-24
  [#167](https://github.com/aronfoster/llm-nomic/pull/167)
  (`8f559576`), LN-26
  [#168](https://github.com/aronfoster/llm-nomic/pull/168)
  (`198f3a91`), LN-28
  [#169](https://github.com/aronfoster/llm-nomic/pull/169), LN-31
  [#170](https://github.com/aronfoster/llm-nomic/pull/170), LN-30
  [#171](https://github.com/aronfoster/llm-nomic/pull/171)
  (`dfb6e44a`). P0b.1–P0b.3 and the offline P0d.1 / P0d.2 adapters
  are merged. Live CLI trials remain deferred pending Aron's
  go-ahead. LN-27 and LN-32 isolation/adapter follow-ups are
  implemented in this packet.
- LN-42 records `turn_limit` when a run stops cleanly at `--turns`,
  and LN-43 adds `--personalities` (including `random`) to
  `live_run`. Both are implemented offline in this packet.

## Not this sprint

- The next 8-turn P2 sample, and the P3 review of it, are owned by
  Aron / the parent chat. Do not start that run from this backlog.
- On hold, untouched, Aron's decision. Do not rebase, retarget, or
  push these branches:
  - Codex CLI [#154](https://github.com/aronfoster/llm-nomic/pull/154)
    (`ln-codex-cli-provider`)
  - Grok CLI [#145](https://github.com/aronfoster/llm-nomic/pull/145)
    (`ln-4-grok-cli-contract`) and
    [#147](https://github.com/aronfoster/llm-nomic/pull/147)
    (`ln-13-live-run`)
- P0b does not depend on those PRs. The adapters below are not gated
  on a Grok CLI trial.

## Task overview

| # | Task | Depends on |
|---|------|------------|
| 1 | P0b.1 Invocation and prompt-fidelity contract | — |
| 2 | P0b.2 Context-isolation harness | 1 |
| 3 | P0b.3 Tools, MCP, hooks, web, and usage lifecycle | 2 |
| 4 | P0d.1 Claude Code adapter, disabled by default | 3 |
| 5 | P0d.2 Antigravity CLI (`agy`) adapter, disabled by default | 3 |

Tasks 4 and 5 can proceed in parallel once task 3 is merged.

---

## DONE ✅ Task 1 — P0b.1 Invocation and prompt-fidelity contract

**Priority:** High

**Description:**

Encode the shared CLI adapter contract with no provider binary. One
new process per call. No session continuation, CLI memory, or resume.
Engine-owned game memory stays authoritative. The engine builds the
full prompt and system instructions. Record argv, cwd, env, and stdin,
and compare that record to the API-path input for the same call. Only
documented invocation flags. A fake executable that is never compared
to the API path does not pass.

**Acceptance criteria:**

- [x] Two sequential calls do not share a session id, resume flag, or
  CLI memory file
- [x] The recorded prompt matches the API-path fixture for that call
- [x] An invocation that continues a session fails the test
- [x] No provider binary is executed
- [x] `make ci` passes

---

## DONE ✅ Task 2 — P0b.2 Context-isolation harness

**Priority:** High

**Depends on:** Task 1

**Description:**

Give each call an isolated working directory and HOME outside the
repository. Plant canaries (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, and
a rules directory) where a CLI would auto-load them. Notes must
distinguish the invocation record (engine-side evidence) from
provider-side behavior the tests do not prove.

**Acceptance criteria:**

- [x] Tests fail if cwd is the repository, if HOME is the real home, or
  if a canary path appears in argv, env, or stdin
- [x] Each call gets a fresh directory. Project files are not copied in
- [x] The notes distinguish the invocation record from unverified
  provider-side behavior
- [x] `make ci` passes
- [x] No live or paid model call

---

## DONE ✅ Task 3 — P0b.3 Tools, MCP, hooks, web, and the usage lifecycle

**Priority:** High

**Depends on:** Task 2

**Description:**

The recorded invocation must disable tools, MCP servers, hooks, and
web access. No arbitrary commands or host tools are exposed. Wire the
record to the existing budget guard and to timeout, cancellation,
output caps, and process cleanup. Missing usage is unavailable, not
zero, and stops the next call. Provider adapters are not part of this
task.

**Acceptance criteria:**

- [x] A fixture that enables a tool, an MCP server, a hook, or web
  access fails
- [x] Missing usage is unavailable, not zero, and stops the next call
- [x] Timeout and cancel tests reap the child process group
- [x] `make ci` passes
- [x] No live or paid model call, and no provider binary

---

## DONE ✅ Task 4 — P0d.1 Claude Code adapter, disabled by default

**Priority:** Medium

**Depends on:** Task 3

**Description:**

Offline adapter for the Claude CLI (Claude Code), built against the
P0b contract. Not on the default game path. Prove, against a fake
`claude` executable, that the engine controls exactly what each call
sees: one fresh stateless invocation; no CLI-side memory, sessions,
project files, or auto-loaded context files (`CLAUDE.md`, `AGENTS.md`,
rules directories); tools, MCP, hooks, and web disabled; the full
prompt built by the engine; the invocation record compared with the
API path; only documented invocation and authentication routes. No
undocumented sign-in and no silent paid fallback. A live trial is
Aron's decision and is not part of this task.

Status: offline adapter merged as LN-30 in
[#171](https://github.com/aronfoster/llm-nomic/pull/171)
(`dfb6e44a`). Live trials remain deferred pending Aron's go-ahead.
LN-32 wired the previously unused adapter helpers into the
default-path refusal and contract tests.

**Acceptance criteria:**

- [x] Fake-CLI tests show a fresh process per call, no session, and no
  load of `CLAUDE.md`, `AGENTS.md`, or a rules directory
- [x] Tools, MCP, hooks, and web are disabled in the recorded invocation
- [x] Prompt bytes match the API-path fixture
- [x] Missing usage stops the next call
- [x] The default game path does not select this provider
- [x] `make ci` passes with no live or paid call

---

## DONE ✅ Task 5 — P0d.2 Antigravity CLI adapter, disabled by default

**Priority:** Medium

**Depends on:** Task 3

**Description:**

Same packet as Task 4 for Google's Antigravity CLI (`agy`, Gemini).
Canaries include `GEMINI.md`. Disabled by default. A live trial is
Aron's decision and is not part of this task.

Status: offline adapter merged as LN-31 in
[#170](https://github.com/aronfoster/llm-nomic/pull/170). Live
trials remain deferred pending Aron's go-ahead.

**Acceptance criteria:**

- [x] The same offline proof as Task 4, against a fake `agy`, including
  `GEMINI.md`
- [x] The default game path does not select this provider
- [x] `make ci` passes with no live or paid call
