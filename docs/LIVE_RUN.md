# Live run on a ChatGPT plan (Sign in with ChatGPT, no API key)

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

The dry run prints the plan and creates and calls nothing. With neither
player flag, the live run plays two LLM players (Ada and Grace) and an
LLM judge, all on model `chatgpt-plan`, under these default caps:

| Cap | Default | Flag |
| --- | --- | --- |
| players | 2 (Ada, Grace) | `--players`, `--player-names` |
| personalities | `none` for every player | `--personalities` |
| turns | 2 | `--turns` |
| provider calls (retries count) | 40 | `--max-calls` |
| total tokens | 200,000 | `--max-tokens` |
| wall time | 1200 s | `--max-wall-seconds` |
| per-call timeout | 120 s | `--call-timeout-seconds` |

### Players

`--players N` (`N >= 2`) draws the first `N` names from the built-in
roster: Ada, Grace, Alan, Katherine, Edsger, Barbara, Donald, Margaret.
If `N` is larger than that roster, the remaining seats are `Player 9`,
`Player 10`, and so on.

`--player-names` takes a comma-separated list, for example
`--player-names "Ada,Grace,Alan,Katherine"`. Surrounding whitespace is
stripped. Names must be non-empty, unique ignoring case, and must not
be `Judge`. At least two names are required. A name also cannot contain
path separators (`/` or `\`), `..`, `:`, or control characters, and
cannot start or end with `.`, because each player's memory is stored as
`memories/<name>_MEMORY.md`.

`--players` and `--player-names` may be passed together only when `N`
equals the number of names. A mismatch is refused. Passing neither flag
keeps the historical Ada and Grace roster, so existing commands stay
unchanged.

The chosen roster is printed in the dry-run and live-run plan, written
to `config.yml` and `game_state.json` when the game is created, and
recorded as archive `participants` on export.

### Personalities

`--personalities` assigns a persona from `personalities/*.md` to each
player. Omit the flag to keep the historical default of `none` for
every player.

A single name applies to the whole roster, for example
`--personalities storyteller`. A comma-separated list must match the
player count, for example
`--personalities machiavellian,friendly,storyteller,none`. Surrounding
whitespace is stripped and names are matched in lowercase.

`random` is accepted as the whole value or in individual slots, for
example `--personalities random` or
`--personalities machiavellian,random,random,friendly`. Random draws
come from the personality files, excluding `none` unless `none` is the
only file. When several seats are random, distinct non-`none`
personalities are preferred before any name is repeated.

Unknown names are refused before any game directory is created or any
model is called. The error lists the valid personality files plus
`random`. The dry-run plan prints each player's resolved personality,
including the names chosen for `random`. Those resolved names are
saved on each player in `config.yml`.

A clean stop at `--turns` records `stop_reason: turn_limit` in
`game_state.json`. Archive export then reports that reason. The
checkpoint stays resumable. Older game directories without a recorded
stop reason still export `stop_reason: missing`.

A four-player, four-turn game needs a higher call cap than the default
40, because each turn has propose, discuss, vote, and judge calls for
every player:

```sh
python -m src.nomic_engine.live_run openai-chatgpt-plan --dry-run \
  --players 4 --turns 4 --max-calls 200
python -m src.nomic_engine.live_run openai-chatgpt-plan \
  --player-names "Ada,Grace,Alan,Katherine" --turns 4 --max-calls 200
python -m src.nomic_engine.live_run openai-chatgpt-plan --dry-run \
  --players 4 --personalities random --turns 4 --max-calls 200
```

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
