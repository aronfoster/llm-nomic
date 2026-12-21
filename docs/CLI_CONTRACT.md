# CLI invocation and prompt-fidelity contract (P0b.1)

This note is the shared offline contract for later CLI adapters. It
does not add a provider, run a live or paid model call, or execute a
provider binary.

P0b.2 (isolated cwd and HOME, project-file canaries) and P0b.3
(tools, MCP, hooks, web, budget, timeout, and process cleanup) build
on this record. They are separate packets.

## What each call must do

- Launch one fresh process. No session continuation, CLI-side memory,
  or resume across calls. Engine-owned game memory stays authoritative.
- Send the prompt and system instructions the engine already built
  for the API path of that same call.
- Record `argv`, `cwd`, `env`, and `stdin`, plus the process id and
  an engine invocation id so two sequential calls can be shown to be
  distinct processes.
- Pass only documented invocation flags. The P0b.1 harness documents
  `--system-instructions`. System text uses the same `"\n\n".join`
  split as the Anthropic and Google API clients. Non-system messages
  go on stdin as a JSON array of `{role, content}` objects, matching
  the remaining API-path messages.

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

## What the tests prove, and what they do not

The invocation record is engine-side evidence: the process the engine
started, and the bytes it passed on argv, in the environment, and on
stdin.

These tests do not prove how a real provider CLI behaves after it
starts. They do not prove that a live binary ignores a session file,
skips project instructions, or honors a disable flag. That remains
unverified until a later, owner-authorized live trial. If isolation
cannot be established, the provider is omitted.

## Offline harness

`OfflineCliRunner` launches `tests/fixtures/fake_cli_contract.py`
with the current interpreter. Known provider binary names are
refused. The child environment is an allowlist plus the harness
record path and invocation id. Provider API keys are not copied.
