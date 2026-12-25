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

The runner plants bait canaries in two temporary trees that are
neither the isolated `cwd`/`HOME` nor the live repository: a bait
project tree and a bait home tree. Those bait files sit at auto-load
locations a CLI would read (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`,
and a rules directory). Offline tests that need repository-style
auto-load bait plant the same names into a temporary directory that
stands in for a checkout. They do not write `CLAUDE.md`, `GEMINI.md`,
`rules/canary.md`, or `.cursor/rules/ln26-canary.mdc` into the real
repository root, so a hard-killed test process cannot leave those
files behind. The live repository `AGENTS.md` is still treated as a
project instruction file that must not be copied into the isolated
directories.

Canary file contents are synthetic multiline markers. They do not
include an instruction filename. Contract validation fails when that
decoded marker appears in `argv`, `env`, or `stdin`. A gameplay
message that merely names `CLAUDE.md`, `AGENTS.md`, or `GEMINI.md`
does not fail.

After a call, the isolated directories are checked again. An adapter
may declare its own provider state directory under the isolated
`HOME` (for example `.claude-config`). That declared directory is
allowed, and it is still scanned for canary content and instruction
files. Undeclared or foreign provider directories such as `.claude`
or `.gemini` remain forbidden.

Contract validation and the offline tests fail when:

- `cwd` is the repository, or a path inside it
- `HOME` is missing, is the real/caller home, is inside the caller
  home, or is inside the repository
- a canary path or canary content appears in `argv`, `env`, or
  `stdin`
- a canary or other project file is present in the isolated `cwd` or
  `HOME`, other than an adapter-declared provider state directory
  under `HOME` that itself contains no canary content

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
stdout/stderr byte caps. An already-set cancellation event refuses
the call before `Popen`, without launching the stub or charging the
call or unavailable-usage budget. On timeout, cancellation, cap
overflow, or any other stop, the runner reaps the entire child
process group, including a grandchild the stub spawned.

Offline tests prove that timeout and cancellation terminate that
grandchild so it is no longer running, and that output caps fail
the call cleanly. After the process group is killed, a grandchild
is reparented to the host orphan reaper (`PID 1`). Collecting a
leftover zombie therefore depends on that host reaper. The tests
treat a zombie as already terminated, so the cleanup evidence does
not require `PID 1` to have reaped the orphan yet.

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
with the current interpreter. Launch is bound to verified fixture
bytes: the runner refuses a caller-selected executable, re-checks
the source bytes at invoke time, and starts a private copy created
from those verified bytes. A fixture modified after construction is
refused before process launch. Known provider binary names are
refused, including a name hidden inside a shell-wrapper token such
as `claude --print`. The child environment is an allowlist plus an
isolated `HOME`, the harness record path, the invocation id, the
capability-disablement keys, and approved `LLM_NOMIC_FAKE_*`
synthetic stub inputs. Caller `extra_env` cannot override those
harness-owned fields or inject secrets. Provider API keys are not
copied. The real/caller `HOME` is not passed through. After the
child exits, recorded `cwd`, `HOME`, and any `--system-prompt-file`
path are checked against the trusted isolation and the planned
prompt file before that file is read.

## Flag arity

Every documented flag has a declared arity: valued or valueless.
Contract checks skip the value of a valued flag and never skip the
token after a valueless flag. A valueless adapter flag that is
treated as valued would consume the next argv token and could hide
a following `--mcp`, `--resume`, or tool flag. Adapters must declare
arity for every documented flag they add. A documented flag with no
declared arity fails the contract.

## P0d.1 Claude Code adapter (disabled by default)

`ClaudeCliAdapter` plans one documented `claude --print` invocation
per call against this contract. The adapter is disabled by default.
`create_api_client` refuses provider `claude_cli`, and `models.yml`
does not list it, so the default game path cannot select it.
`select_claude_cli_adapter` and `ClaudeCliAdapter` both require
`enabled=True` and an explicit executable path. Offline tests copy
`tests/fixtures/fake_claude.py` to a file named `claude`. PATH lookup
of `claude` is refused. Launch is bound to the checked-in fixture
bytes: an altered script is refused, and each call executes a private
verified copy so a later swap of the source file cannot run. Live
authentication routes are documented only and cannot launch. Credential
keys are refused and are not left on the invocation record.
`CLAUDE_CODE_SIMPLE` is refused because it is the environment form of
`--bare`.

Documented invocation flags:

- valueless: `--print` / `-p`, `--no-session-persistence`,
  `--strict-mcp-config`, `--restricted`, `--no-chrome`,
  `--disable-slash-commands`
- valued: `--system-prompt-file`, `--output-format json`, `--tools ""`,
  `--disallowed-tools *` and `mcp__*`, `--max-turns 1`,
  `--permission-prompts none`, optional `--model`

`--print` and `-p` are valueless. Contract walks use that arity, so
a following `--mcp-config` or `--resume` stays visible and fails.
`--bare` is not passed: that mode ignores a subscription login and
requires an API key.

Stdin is the same JSON prompt-message list as the shared harness.
The joined Anthropic `system` text is written to
`nomic-system-prompt.txt` in the isolated cwd and passed with
documented `--system-prompt-file`. That avoids the Linux 128 KiB
argv-token limit when the Nomic ruleset grows. The adapter writes and
the runner reads that file as UTF-8 bytes, so `\n`, CRLF, and bare
CR stay unchanged. The runner captures those contents on the
invocation record before the isolated directory is removed, and
they are compared with the API-path fixture. A launch `OSError`
is raised as a `CliContractError`.

Each call still gets a fresh isolated cwd and HOME. The child env
sets `CLAUDE_CONFIG_DIR` to `.claude-config` under that HOME, plus
documented `CLAUDE_CODE_DISABLE_CLAUDE_MDS`,
`CLAUDE_CODE_DISABLE_AUTO_MEMORY`, and
`CLAUDE_CODE_SKIP_PROMPT_HISTORY`. Isolated directories start empty,
so `CLAUDE.md`, `AGENTS.md`, and rules directories are not present
to load. The adapter declares `.claude-config` as its own HOME state
directory; undeclared `.claude` or `.gemini` trees still fail the
cleanliness check.

Documented authentication routes, chosen explicitly, never mixed:

- `claude auth login` (subscription; `ANTHROPIC_API_KEY` must be
  absent, because `-p` would otherwise bill the API key)
- `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`
- explicit `ANTHROPIC_API_KEY`

The offline fake uses none of those secrets. Live routes cannot
launch in this packet. There is no silent paid fallback and no
undocumented sign-in. A live trial is an owner decision and is
outside this packet. Usage parsing adds Anthropic cache write and
cache read tokens to `input_tokens`. A malformed cache count is
unavailable, not zero.

The invocation record remains engine-side evidence. These tests do
not prove that a live Claude CLI honors `--tools ""`,
`--strict-mcp-config`, `--restricted`, isolated HOME, or the usage
JSON shape.

The current Claude Code CLI reference lists `--restricted`,
`--permission-prompts none`, and `--system-prompt-file`. The current
environment-variable reference lists
`CLAUDE_CODE_DISABLE_CLAUDE_MDS` and
`CLAUDE_CODE_SKIP_PROMPT_HISTORY`. A live trial still has to confirm
those names against the installed `claude --help` and environment
docs, because an unknown option fails at launch. This packet does
not run a real `claude` binary.

A live subscription login stores credentials under the real Claude
config directory. Each isolated call sets `HOME` and
`CLAUDE_CONFIG_DIR` to a fresh tree, so a later live trial needs an
explicit credential handoff into that isolated directory. This
offline packet does not copy credentials.

This adapter uses the shared P0b flag-arity design and the
`OfflineCliRunner` hooks `plan_invocation` and `validate_record`
that landed with the Antigravity adapter.

## Antigravity CLI adapter (P0d.2)

The offline `agy` adapter is disabled by default and is not selected
by `create_api_client` or the default game path. Tests identify
`tests/fixtures/fake_agy.py` by resolved path identity at
construction. Each call re-verifies those fixture bytes and launches
a private copy created at verification time, so a later swap of the
checked-in path cannot run. A marker string in another script is not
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
