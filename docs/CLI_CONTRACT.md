# CLI invocation, prompt-fidelity, and context-isolation contract

This note is the shared offline contract for later CLI adapters. It
does not add a provider, run a live or paid model call, or execute a
provider binary.

P0b.1 records each invocation and checks prompt fidelity. P0b.2 adds
isolated cwd and HOME plus project-file canaries. P0b.3 disables
tools, MCP servers, hooks, and web access, and wires usage, timeout,
cancellation, output caps, and process-group cleanup.

## What each call must do

- Launch one fresh process. No session continuation, CLI-side memory,
  or resume across calls. Engine-owned game memory stays authoritative.
- Send the prompt and system instructions the engine already built
  for the API path of that same call.
- Record `argv`, `cwd`, `env`, and `stdin`, plus the process id and
  an engine invocation id so two sequential calls can be shown to be
  distinct processes.
- Pass only documented invocation flags. The shared harness documents
  `--system-instructions` and the disablement switches
  `--disable-tools`, `--disable-mcp`, `--disable-hooks`, and
  `--disable-web`. System text uses the same `"\n\n".join` split as
  the Anthropic and Google API clients. Non-system messages go on
  stdin as a JSON array of `{role, content}` objects, matching the
  remaining API-path messages.
- Give the child a fresh working directory and a fresh `HOME`, both
  outside the repository and outside the real/caller home. Do not
  copy project files into those directories. Remove them after the
  call.
- Disable tools, MCP servers, hooks, and web access on the recorded
  invocation. No arbitrary commands or host tools are exposed to
  players or judges.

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

## Capability disablement

The shared harness records disablement on both argv and the child
environment:

- argv includes `--disable-tools`, `--disable-mcp`,
  `--disable-hooks`, and `--disable-web`
- env sets `LLM_NOMIC_CLI_TOOLS`, `LLM_NOMIC_CLI_MCP`,
  `LLM_NOMIC_CLI_HOOKS`, and `LLM_NOMIC_CLI_WEB` to `disabled`

Contract validation and the offline tests fail when a fixture:

- enables a tool, an MCP server, a hook, or web access on argv, in
  env, or in stdin
- omits a required disablement flag or disablement environment value

Provider-specific adapter flags are later packets (P0d.1 and P0d.2).
Known provider binary names are still refused. No real provider
binary is executed.

## Usage lifecycle and the budget guard

The runner checks the existing `UsageBudgetGuard` before launching a
call and reports the child's usage afterward. It does not keep a
second budget.

Stdout JSON may include `usage.input_tokens` and
`usage.output_tokens`. Missing, non-integer, boolean, or negative
counts are unavailable, not zero. When a token cap is configured,
unavailable usage stops the next call. Explicit zero counts are
valid reported usage. Valid reported usage is added to the guard,
and budget exhaustion stops subsequent calls.

A timeout, cancellation, or output-cap stop is counted as a call
with unavailable usage.

## Timeout, cancellation, output caps, and process cleanup

Each child runs in its own session and process group. The runner
enforces a per-call timeout, an optional cancellation event, and
stdout/stderr byte caps. On timeout, cancellation, cap overflow, or
any other stop, the runner reaps the entire child process group,
including a grandchild the stub spawned.

Offline tests prove that timeout and cancellation terminate that
grandchild and leave no running process or zombie, and that output
caps fail the call cleanly.

## Invocation record versus unverified provider-side behavior

The invocation record is engine-side evidence: the process the engine
started, the isolated `cwd` and `HOME` it assigned, the disablement
flags and environment it passed, and the bytes it passed on argv, in
the environment, and on stdin. Directory listings of those isolated
paths, taken by the harness, are also engine-side evidence about what
the child could see on disk at launch. Usage parsed from stub stdout,
timeouts, cancellation, output caps, and process-group cleanup are
also engine-side observations of the harness.

These tests do not prove how a real provider CLI behaves after it
starts. They do not prove that a live binary:

- ignores a session file or resume flag
- skips `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, or a rules directory
- honors the isolated `HOME` instead of another config path
- refrains from walking parent directories
- honors a disable flag for tools, MCP, hooks, or web access
- reports usage the same way the stub does
- exits its whole process tree when the engine kills the group

That remains unverified until a later, owner-authorized live trial.
If isolation cannot be established, the provider is omitted.

## Offline harness

`OfflineCliRunner` launches `tests/fixtures/fake_cli_contract.py`
with the current interpreter. Known provider binary names are
refused. The child environment is an allowlist plus an isolated
`HOME`, the harness record path, the invocation id, and the
capability-disablement keys. Provider API keys are not copied. The
real/caller `HOME` is not passed through.

## Flag arity

Every documented flag has a declared arity: valued or valueless.
Contract checks skip the value of a valued flag and never skip the
token after a valueless flag. A valueless adapter flag that is
treated as valued would consume the next argv token and could hide
a following `--mcp`, `--resume`, or tool flag. Adapters must declare
arity for every documented flag they add. A documented flag with no
declared arity fails the contract.

## Antigravity CLI adapter (P0d.2)

The offline `agy` adapter is disabled by default and is not selected
by `create_api_client` or the default game path. Tests launch
`tests/fixtures/fake_agy.py`, bound by resolved path identity to
that checked-in fixture. A marker string in another script is not
enough. The runner still refuses provider binary names, including
`agy`. An arbitrary host executable is refused before launch. They
do not execute a real provider binary and they do not make a live
or paid model call.

Each call is one fresh headless process:

```
agy -p <api-path-json> --output-format json --input-format text
  --model <slug> --settings <deny-tools-mcp-web>
  --print-timeout 0s --disable-slash-commands --no-server --sandbox
```

`-p` carries the Google API-path fixture: joined
`system_instruction` plus the remaining `contents`. Stdin is empty,
and exactly one prompt operand is allowed. Documented headless
invocation has no prompt-file flag, and stdin `stream-json`
continues a session, so a prompt that exceeds the Linux argv token
limit fails with a contract error before launch.
`--continue`, `--conversation`, `-c`, and `--input-format
stream-json` are refused. Isolated cwd and HOME keep `GEMINI.md`,
`AGENTS.md`, and rules directories out of the launch directories.

Tools, MCP, and web are denied with documented `--settings`
permission rules (`command(*)`, `read_file(*)`, `write_file(*)`,
`read_url(*)`, `execute_url(*)`, `mcp(*)`). Hooks are not loaded
from the isolated HOME or empty cwd. Documented authentication
routes are `agy login`, `agy login --no-browser`, and
`agy login --status`. The adapter does not run those commands, does
not copy credentials, and refuses `GEMINI_API_KEY`,
`GOOGLE_API_KEY`, and `AGY_ADC_AUTH` so a missing CLI session cannot
silently fall back to a paid API.

Missing usage is unavailable, not zero, and stops the next call.
Timeout, cancellation, output caps, and process-group cleanup reuse
the P0b runner.

These tests prove the engine-side invocation record. They do not
prove that a live `agy` binary honors isolation, deny rules, or
usage reporting. A live trial is an owner decision.
