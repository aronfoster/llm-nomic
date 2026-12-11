# Live runs on a ChatGPT plan (no API key)

Two routes exist. **Codex CLI is the one to use for the first bounded
game.** Sign in with ChatGPT is implemented and stays in the tree, but
OpenAI denies it for this ChatGPT Business org with
`3p_delegated_access_policy_denied` even when the admin settings allow
third-party plan use. Do not use that route for the first game.

Both routes are virtual-first: the Grok Bot VM, not a personal desktop.

## Codex CLI (current route)

llm-nomic runs OpenAI's official `codex exec` once per model call. It
does not borrow Codex's client id or tokens, and it never reads, copies,
or logs Codex auth files. You sign in with the Codex CLI itself. The
adapter only points `CODEX_HOME` at a dedicated directory.

The engine builds the full prompt and passes it on stdin. Each call is a
new process (`--ephemeral`, no resume) in an empty temp directory, with
tools, hooks, web search, MCP, and history disabled. Shell, unified
exec, and Code Mode features (`code_mode`, `code_mode_only`,
`code_mode_host`, and the other live code-mode keys) are set false on
the command line, but only when `codex features list` names that key.
A list that times out, exits nonzero, or cannot be parsed refuses the
run. It is not replaced with a pinned floor. CLI 0.163.0 does not list
`code_mode_mcp_result_dedup`,
`code_mode_host_output_truncation`, `code_mode_all_tools_schema`, or
`code_mode_schema_composition`. Those keys are not sent unless a later
CLI lists them. See `src/nomic_engine/llm/codex_cli_adapter.py` for the
flag list and the doc citations.

The run refuses, before `codex` starts, when a managed or requirements
policy file is present or cannot be checked. That includes
`/etc/codex/requirements.toml`, `/etc/codex/managed_config.toml`, and,
inside the dedicated `CODEX_HOME`, `requirements.toml`,
`managed_config.toml`, `cloud-requirements-cache.json`, and
`cloud-config-bundle-cache.json`. Those paths are statted only. They
are not opened, and `config.toml` is not one of them
(`--ignore-user-config` skips it). Deleting a cloud cache does not make
the next `codex exec` safe: a ChatGPT Business login can fetch
requirements again inside that process and pin features above `-c`.

That check does not make the credential directory unreadable. A model
catalog that selects Code Mode only, or a cloud requirements fetch
during `codex exec`, can still register command execution. The read-only
sandbox allows reads, so a tool subprocess could read `CODEX_HOME`
before the adapter sees the JSONL event. Rejecting the event does not
undo that read. Closing it needs filesystem isolation so tool
subprocesses cannot read the credential directory. That isolation is
not implemented here. Decide that before the first live game.

### 1. Install Codex and sign in, on the VM

From the repository root, after `pip install -r requirements.txt`:

```sh
mkdir -p "$HOME/.config/llm-nomic/codex-home"
CODEX_HOME="$HOME/.config/llm-nomic/codex-home" codex login
```

Choose the ChatGPT account (the plan that already works in Codex). Do
not pass an API key. Do not point `CODEX_HOME` at `~/.codex`. llm-nomic
refuses that directory so a desktop Codex profile is not picked up.

This login is not run by llm-nomic. `openai-codex-cli login` only prints
these commands.

### 2. Cloud cache check before the live game

`codex exec` on a ChatGPT Business, Enterprise, or Education login can
write a cloud config cache into `CODEX_HOME` the first time it fetches
workspace requirements. llm-nomic then refuses every later call.
`cloud-requirements-cache.json`, `cloud-config-bundle-cache.json`, and
any top-level `managed-config-<namespace>.json` are on the refuse list.
The namespaced name is found by listing the directory. If that directory
cannot be listed, the start refuses. The files are not opened. Deleting
the file is not a recovery: the next exec can fetch and write it again.
`--ephemeral` does not stop that write. In
Codex 0.163.0 (`codex-rs/cloud-config/src/service.rs` and `cache.rs`) the
disk cache is on by default, and the without-cache constructor is a
separate API. `--ephemeral` only skips persisting the session rollout.
It is not that constructor.

`cloud-requirements-cache.json` is not a filename in the 0.163.0 binary
or in the current Codex default branch. `cloud-config-bundle-cache.json`
is. `CloudConfigBundleCache::for_source` can also write
`managed-config-<namespace>.json`. List the directory; do not look for
only one name.

Do this after `codex login` and before the bounded game. llm-nomic's
`--dry-run` does not start `codex`, so it cannot create the cache. One
real `codex exec` is required. That call uses the ChatGPT plan. It is
not the game.

```sh
mkdir -p "$HOME/codex-cache-check"
cd "$HOME/codex-cache-check"
CODEX_HOME="$HOME/.config/llm-nomic/codex-home" \
  codex exec --ephemeral --skip-git-repo-check --sandbox read-only \
  "Reply with the single word ok."
find "$HOME/.config/llm-nomic/codex-home" -maxdepth 1 -printf '%f\n'
```

Stop before the live game if that listing contains
`cloud-requirements-cache.json`, `cloud-config-bundle-cache.json`, or
`managed-config-`. The design has to change first. Do not delete the
cache and continue. Do not copy auth files into a temporary
`CODEX_HOME`. The likely change is filesystem isolation so a tool
subprocess cannot read `CODEX_HOME`. That isolation is not in this
repository. It is Aron's decision.

If the listing has neither cache, continue to the dry run and the
bounded game. A cache that appears later still refuses the next start,
and the error names the file and points back at this section.

### 3. Dry run, then the bounded game

```sh
python -m src.nomic_engine.live_run openai-codex-cli \
  --codex-home "$HOME/.config/llm-nomic/codex-home" \
  --dry-run

python -m src.nomic_engine.live_run openai-codex-cli \
  --codex-home "$HOME/.config/llm-nomic/codex-home"
```

The dry run prints the players, model, caps, `CODEX_HOME`, and the
isolation flags. It does not create a game directory and it does not
start `codex`. The live command plays Ada and Grace plus an LLM judge
on model `codex-cli` (`config/models.yml`, default `api_model_id`
`gpt-5.2`). Change that id if this Codex login rejects it.

| Cap | Default | Flag |
| --- | --- | --- |
| turns | 2 | `--turns` |
| provider calls (retries count) | 40 | `--max-calls` |
| total tokens | 200,000 | `--max-tokens` |
| wall time | 1200 s | `--max-wall-seconds` |
| per-call timeout | 120 s | `--call-timeout-seconds` |

- A missing or expired Codex login stops the game. Sign in again with
  the same `CODEX_HOME`. That error is not retried.
- A rate limit or a 5xx is retryable. If the failed attempt reports no
  usage and a token cap is set, the next call is still refused: missing
  usage is unavailable, not zero.
- `--allow-missing-usage` drops the token cap.
- The game directory is a new `games/live-<timestamp>/`. Usage is in
  `token_usage.jsonl`.

To sign out of Codex, run `CODEX_HOME="$HOME/.config/llm-nomic/codex-home" codex logout` yourself. llm-nomic does not store those tokens and does not run logout.

## Sign in with ChatGPT (implemented, blocked for this org)

llm-nomic can play a bounded game on your ChatGPT plan (Plus, Pro,
Business, Enterprise) through OpenAI's documented
[Sign in with ChatGPT for open-source apps](https://developers.openai.com/siwc/token-sharing-open-source)
flow. The game uses the selected ChatGPT plan. It has no API-key fallback.
Business workspaces can use credits beyond included usage. Before the
first VM run, verify the selected workspace is eligible, third-party
plan usage is enabled, and its current allowance and credit settings
permit the intended run. If the run must use included usage only and
you cannot confirm that, stop before inference.

All commands run from the repository root, in the project's virtualenv
(`pip install -r requirements.txt`).

## 1. Sign in (once per VM, on the machine that will run the game)

The first live sign-in and game are virtual-first: start on the Grok Bot
VM, not on a personal desktop. Run `login` on that VM so the VM's own
browser opens the consent page. The credential file stays on that VM.

```sh
python -m src.nomic_engine.live_run openai-chatgpt-plan login
```

- This opens the VM browser at `auth.openai.com`. Choose the ChatGPT
  account or workspace, keep the agent name **llm-nomic**, and approve
  **ChatGPT plan usage**.
- The browser returns to `http://127.0.0.1:1455/auth/callback` on the VM,
  a listener started by the command that only accepts loopback
  connections. Without `--port`, if port 1455 is busy a free port is
  used instead. Passing `--port N` makes the port strict: if N is busy,
  `login` refuses at once instead of falling back.
- If the VM has no display (headless), forward the callback port and
  **always pass the same port to `login`**, so it cannot fall back to a
  port the tunnel does not forward:

  ```sh
  ssh -L 1455:127.0.0.1:1455 the-vm
  # on the VM:
  python -m src.nomic_engine.live_run openai-chatgpt-plan login --port 1455
  # open the printed URL in a browser on the machine that holds the
  # forwarded port
  ```

  If `login` reports the port is busy, pick another port N and use it on
  both ends (`ssh -L N:127.0.0.1:N` and `--port N`). Before opening the
  printed URL, check that its `redirect_uri` is
  `http://127.0.0.1:N/auth/callback` with the forwarded N.

- The first sign-in registers a per-user client. Its issued `client_id`
  is saved and reused, so later logins skip the consent screen.
- If the token response omits plan permission, login retains the verified
  account with plan usage disabled. To request consent explicitly, use
  `login --enable-plan` (with the same `--port` if forwarding).
  Ordinary login does not force consent.

Check it:

```sh
python -m src.nomic_engine.live_run openai-chatgpt-plan status
python -m src.nomic_engine.live_run openai-chatgpt-plan models   # lists model slugs; no inference
```

If `gpt-5.2` isn't in the `models` list, change `api_model_id` of the
`chatgpt-plan` entry in `config/models.yml` to a slug that is.

## 2. Where the credential file lives

| File | Contents |
| --- | --- |
| `~/.config/llm-nomic/chatgpt_credentials.json` | issued client ID, verified account (`sub`, email), ID/access/refresh tokens, scopes, expiry |
| `~/.config/llm-nomic/chatgpt_host_id` | this computer's stable `ext_agent_host_id` |
| `~/.config/llm-nomic/chatgpt_credentials.lock` | cross-process credential lock (empty) |
| `~/.config/llm-nomic/chatgpt_logout_generation` | opaque marker used to cancel sign-ins still open in a browser when logout runs |

- The directory is `0700` and the files are `0600`, written atomically. A
  file readable by group or others is refused.
- To use another directory, set `LLM_NOMIC_CONFIG_DIR=/path` or pass
  `--config-dir /path`. A directory inside the repository is refused.
- Access tokens last 1 hour and refresh automatically. Refresh tokens
  last 30 days and rotate on every refresh, so the file changes while a
  game runs.
- Never commit, paste, or log these files.

## 3. Dry run, then the first bounded game

```sh
python -m src.nomic_engine.live_run openai-chatgpt-plan --dry-run
python -m src.nomic_engine.live_run openai-chatgpt-plan
```

The dry run prints the plan and creates and calls nothing. The live run
plays two LLM players (Ada and Grace) and an LLM judge, all on model
`chatgpt-plan`, under these default caps:

| Cap | Default | Flag |
| --- | --- | --- |
| turns | 2 | `--turns` |
| provider calls (retries count) | 40 | `--max-calls` |
| total tokens | 200,000 | `--max-tokens` |
| wall time | 1200 s | `--max-wall-seconds` |
| per-call timeout | 120 s | `--call-timeout-seconds` |

- The call timeout includes waiting for the credential lock, token refresh,
  the Responses stream, and any permitted resend after a 401. A timeout
  before the first Responses POST consumes zero inference calls. A timeout
  during recovery after a 401 leaves exactly one usage row.
- A timeout can happen after the provider rotates a refresh token but
  before the replacement reaches this machine. The deadline still applies.
  If the next renewal confirms the saved token was spent or revoked, the
  game stops and asks you to run `login` again. Use the same config
  directory on the VM so login reuses its saved client registration.
  The timed-out call never sends a late inference request.
- Every inference request is `POST https://api.openai.com/v1/responses` with
  `store: false` and `stream: true`. The system prompt goes in
  `instructions`.
- Reported usage is recorded on completed, failed, and incomplete
  responses. Only a completed response can supply a move. The game stops
  before the next call once a cap is reached. If a call reports no usage,
  the game stops at the next call while a token cap is set.
- `--allow-missing-usage` drops the token cap, leaving only the call and
  time caps.
- The route can't set `max_output_tokens`, so the token cap can overshoot
  by one call's input and output.
- If your plan's usage limit is hit (HTTP 429
  `subscription_sharing_usage_limit_exceeded`), the call counts as a
  quota error and stops the game. Check ChatGPT Settings → Usage.

The game directory is a new `games/live-<timestamp>/` (`-2`, `-3`, ...
is appended if two runs start in the same second; an existing directory
is never reused). Per-call usage is in `token_usage.jsonl`, the engine
log is in `game_log.jsonl`, and a usage summary prints at the end.

## 4. Using the sign-in on another machine

The first game's credentials stay on the VM that signed in. The
recommended way to use another host (for example a later ChatGPT Dot
VM) is a fresh `login` on that machine, so its browser completes the
loopback and its own credential file is created. If that VM is
headless, forward port 1455 as in section 1.

A fresh sign-in gives each runtime its own host ID, registration and
rotating refresh token. Two machines sharing one refresh token can
invalidate each other's sessions.

## 5. Sign out

```sh
python -m src.nomic_engine.live_run openai-chatgpt-plan logout
```

This revokes the refresh token at OpenAI and clears the local tokens. The
registration (client ID and host ID) is kept for the next login. You can
also disconnect llm-nomic in ChatGPT Settings.

Logout disables local access before contacting the provider and retries
temporary failures a bounded number of times. When the command finishes,
all local tokens are cleared. If remote revocation could not be confirmed,
disconnect llm-nomic in ChatGPT Settings. If the process itself was
interrupted during revocation, run `logout` again to finish.
