# CLI invocation, prompt-fidelity, and context-isolation contract

This note is the shared offline contract for later CLI adapters. It
does not add a provider, run a live or paid model call, or execute a
provider binary.

P0b.1 records each invocation and checks prompt fidelity. P0b.2 adds
isolated cwd and HOME plus project-file canaries. P0b.3 (tools, MCP,
hooks, web, budget, timeout, and process cleanup) is a separate
packet.

## What each call must do

- Launch one fresh process. No session continuation, CLI-side memory,
  or resume across calls. Engine-owned game memory stays authoritative.
- Send the prompt and system instructions the engine already built
  for the API path of that same call.
- Record `argv`, `cwd`, `env`, and `stdin`, plus the process id and
  an engine invocation id so two sequential calls can be shown to be
  distinct processes.
- Pass only documented invocation flags. The shared harness documents
  `--system-instructions`. System text uses the same `"\n\n".join`
  split as the Anthropic and Google API clients. Non-system messages
  go on stdin as a JSON array of `{role, content}` objects, matching
  the remaining API-path messages.
- Give the child a fresh working directory and a fresh `HOME`, both
  outside the repository and outside the real/caller home. Do not
  copy project files into those directories. Remove them after the
  call.

## Prompt-fidelity check

The API-path fixture is produced from the engine message list that
`get_completion` receives:

- OpenAI-compatible clients dump that list as-is.
- Anthropic sends joined system text as `system` and the rest as
  `messages`.
- Google sends joined system text as `system_instruction` and the
  rest as `contents`.

The recorded CLI invocation is compared with that fixture. A stub
executable whose output is never compared to the API path does not
satisfy the contract.

## Context isolation and canaries

Each call receives its own empty `cwd` and `HOME`. Two sequential
calls must not share those directories.

Canary files are planted where a CLI would auto-load project or user
instructions: `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, and a rules
directory, in a bait project tree and a bait home tree. The
repository `AGENTS.md` is also treated as a project instruction file
that must not be copied into the isolated directories.

Contract validation and the offline tests fail when:

- `cwd` is the repository, or a path inside it
- `HOME` is missing, is the real/caller home, is inside the caller
  home, or is inside the repository
- a canary path or canary content appears in `argv`, `env`, or
  `stdin`
- a canary or other project file is present in the isolated `cwd` or
  `HOME`

## Invocation record versus unverified provider-side behavior

The invocation record is engine-side evidence: the process the engine
started, the isolated `cwd` and `HOME` it assigned, and the bytes it
passed on argv, in the environment, and on stdin. Directory listings
of those isolated paths, taken by the harness, are also engine-side
evidence about what the child could see on disk at launch.

These tests do not prove how a real provider CLI behaves after it
starts. They do not prove that a live binary:

- ignores a session file or resume flag
- skips `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, or a rules directory
- honors the isolated `HOME` instead of another config path
- refrains from walking parent directories
- honors a disable flag for tools, MCP, hooks, or web access

That remains unverified until a later, owner-authorized live trial.
If isolation cannot be established, the provider is omitted.

## Offline harness

`OfflineCliRunner` launches `tests/fixtures/fake_cli_contract.py`
with the current interpreter. Known provider binary names are
refused. The child environment is an allowlist plus an isolated
`HOME`, the harness record path, and the invocation id. Provider API
keys are not copied. The real/caller `HOME` is not passed through.
