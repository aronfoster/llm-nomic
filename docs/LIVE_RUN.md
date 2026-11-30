# Live run on a ChatGPT plan (Sign in with ChatGPT, no API key)

llm-nomic can play a bounded game on your ChatGPT plan (Plus, Pro,
Business, Enterprise) through OpenAI's documented
[Sign in with ChatGPT for open-source apps](https://developers.openai.com/siwc/token-sharing-open-source)
flow. There's no API key, no client secret, and no pay-as-you-go billing.
Calls count against your ChatGPT plan's usage limits. On Business, a
workspace admin must have ChatGPT plan usage for third-party apps
switched on.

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
- If the plan-usage scope isn't granted, login fails and saves nothing.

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
| `~/.config/llm-nomic/chatgpt_credentials.lock` | refresh lock (empty) |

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

- Every request is `POST https://api.openai.com/v1/responses` with
  `store: false` and `stream: true`. The system prompt goes in
  `instructions`.
- Usage is read from each `response.completed` event. The game stops
  before the next call once a cap is reached. If a call reports no usage,
  the game stops at the next call while a token cap is set.
- `--allow-missing-usage` drops the token cap, leaving only the call and
  time caps.
- The route can't set `max_output_tokens`, so the token cap can overshoot
  by one call's output.
- If your plan's usage limit is hit (HTTP 429
  `subscription_sharing_usage_limit_exceeded`), the call counts as a
  quota error. Check ChatGPT Settings → Usage.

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

The fallback is to copy the credential file. Do not treat a copy as
the default:

```sh
ssh other-host 'mkdir -p ~/.config/llm-nomic && chmod 700 ~/.config/llm-nomic'
scp -p ~/.config/llm-nomic/chatgpt_credentials.json other-host:~/.config/llm-nomic/
ssh other-host 'chmod 600 ~/.config/llm-nomic/chatgpt_credentials.json'
```

- Copy only `chatgpt_credentials.json`. The other machine creates its own
  `chatgpt_host_id`.
- Refresh tokens rotate, so once copied, **use the sign-in on one machine
  only**. Whichever machine refreshes first invalidates the other copy
  (`refresh_token_reused`), and that one must run `login` again.

## 5. Sign out

```sh
python -m src.nomic_engine.live_run openai-chatgpt-plan logout
```

This revokes the refresh token at OpenAI and clears the local tokens. The
registration (client ID and host ID) is kept for the next login. You can
also disconnect llm-nomic in ChatGPT Settings.
