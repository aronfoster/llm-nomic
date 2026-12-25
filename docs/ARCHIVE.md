# Game archive (LN-15)

A game archive is a zip snapshot of one game directory. The directory
stays the only authoritative store: export reads it, import writes a
new directory, and nothing in this format is a second game database.

Reviewers can unzip an archive and read the files. Verification does
not execute the archive and does not call a model.

## Commands

Run these from the repository root so `config/models.yml`,
`personalities/`, and the initial ruleset can be recorded.

```bash
python -m src.nomic_engine.archive export \
  --game-dir games/<game-id> \
  --output /tmp/<game-id>.lnomic.zip

python -m src.nomic_engine.archive verify /tmp/<game-id>.lnomic.zip

python -m src.nomic_engine.archive import /tmp/<game-id>.lnomic.zip \
  --dest /tmp/restored-games

python -m src.nomic_engine.main \
  --game-dir /tmp/restored-games/<game-id> \
  --turns 1
```

`export` without `--output` writes `<game-id>-<revision>.lnomic.zip` in
the current directory. The revision is the first 16 hex digits of the
content hash below, so the same directory produces the same revision.
An existing output path is not overwritten.

`verify` checks the zip, then prints the checkpoint and status. Exit 0
means the manifest matches the bytes. Exit 1 means the archive was
refused. `verify` writes nothing.

`import` runs the same checks, then creates `<dest>/<game-id>/`. It
refuses when that directory already exists. It also refuses a
diagnostic-only snapshot unless `--allow-diagnostic` is set. That flag
unpacks the files for inspection and does not turn the snapshot into a
verified checkpoint. Resume a game only when verify prints
`resumable: yes`.

## Archive layout

```text
manifest.json
game/config.yml
game/turn_structure.yml
game/game_state.json
game/rules.jsonl
game/rules.md
game/game_transcript.md
game/game_log.jsonl
game/token_usage.jsonl
game/memories/<Name>_MEMORY.md
game/snapshots/<safe-relative-path>
```

Paths use forward slashes. The zip is rejected when an entry is
absolute, contains `..`, is a symlink, is encrypted, or is not on this
list. `manifest.json` is not copied into the restored game directory.

### Allowlist

Only these game files are read:

| Path | Role |
| --- | --- |
| `config.yml` | Players, judge, budget, and other effective settings |
| `turn_structure.yml` | Ordered turn steps. Absent on games created before this file existed; those games use the default propose, discuss, revise, vote, resolve sequence |
| `game_state.json` | Scores, turn, flags, vote counts |
| `rules.jsonl` | Authoritative rules |
| `rules.md` | Rendered rules, checked against `rules.jsonl` when present |
| `game_transcript.md` | Human-readable history |
| `game_log.jsonl` | Structured engine log. A game run with file logging also appends one `PROMPT_INPUT` record per LLM call: the messages sent, with secret canaries replaced by `[redacted]`. Repeated redacted message text is stored once per process; a later copy cites `content_sha256`. Logs from earlier engines have no such lines |
| `token_usage.jsonl` | Per-call usage |
| `memories/<Name>_MEMORY.md` | Game-local memory. `<Name>` is the participant name, including Unicode, apostrophes, and slashes. The path must stay under `memories/`, end in `_MEMORY.md`, and must not be absolute or contain `..`, a backslash, or a colon. Export refuses a memory file that cannot be stored that way instead of leaving it out |
| `snapshots/<path>` | Game-local snapshot files. Each path segment is a letter or digit followed by letters, digits, `.`, `_`, or `-`, at most four segments deep |

A listed file that is absent is recorded as `missing` with null
checksum, size, and mtime. Export does not invent an empty file, and
import does not create one.

Anything else is ignored, including `.env`, `CODEX_HOME/`, provider
config directories, auth headers, and notes dropped beside the game.
Symlinks are refused rather than followed, including when an allowlisted
name points outside the game directory.

Included text is scanned for secret canaries (private-key `BEGIN` and
`END` lines, bearer tokens, `sk-` / `sk-ant-` / `sk-proj-` keys,
GitHub and Slack tokens, AWS access-key ids, and `KEY=value`
assignments for provider credentials). An `sk-` key must begin at a
token boundary, so a word such as `task-specific` is not a key. A
match refuses the export or verify. The error names the pattern and
the archive path, not the matched text. Prompt logs redact a whole
private-key block before that scan; see [EVIDENCE.md](EVIDENCE.md).

## manifest.json

`format_version` is `1` and `archive_type` is `lnomic-game-archive`.
Unknown keys are rejected. The file is UTF-8 JSON.

### Identity

- `game_id`: the game directory name. It must match
  `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`.
- `content_sha256`: SHA-256 of the UTF-8 lines
  `<archive-path>\t<file-sha256>\n` for every present file, sorted by
  path. `manifest.json` is not an input.
- `revision`: the first 16 hex digits of `content_sha256`.
- `exported_at`: UTC time of the export, `YYYY-MM-DDTHH:MM:SSZ`.

### Engine, ruleset, models, personalities

These are observations from the exporter's checkout. A missing file is
`source: "missing"` and `sha256: null`. The package does not publish a
version, so `engine.version` is null and `engine.version_source` is
`missing`.

| Field | Meaning |
| --- | --- |
| `engine.commit` | `git rev-parse HEAD`, or null when git cannot provide a full commit |
| `engine.prompts_sha256` | SHA-256 of `src/nomic_engine/llm/prompts.py` |
| `ruleset` | SHA-256 of `docs/rulesets/Nomic_Initial_Ruleset_v1.md`, plus `rules_in_force` (rule ids from `rules.jsonl`, or null when that file does not parse) |
| `model_library` | SHA-256 of `config/models.yml` |
| `personalities` | One record per safe lowercase personality name used by a player, with the SHA-256 of `personalities/<name>.md` when that file exists |
| `participants` | Players and the judge. Judge provider and model id come from `config.yml`. A non-human player's provider is a lookup in `config/models.yml` (`identifier_source: "model_library"`) or null when the id is not in that file (`missing`). Human players use `identifier_source: "human"`. |
| `settings` | `config.yml` parsed as the engine's game config. `env_key_name` is kept only when it is a plain `UPPER_SNAKE` variable name. Invalid config is `null`. |

`verify` recomputes `rules_in_force`, `settings`, personality names, and
the config-derived participant fields from the archived `config.yml`.
When the local `config/models.yml` has the same SHA-256 the manifest
recorded, player provider lookups are checked against that file too.
Prompt and personality hashes are evidence of the exporter's tree. They
are not required to equal a different checkout. The checkpoint replay
below reads `docs/rulesets/Nomic_Initial_Ruleset_v1.md` again, so a
different copy of that file makes `verify` fail. Recompute a
personality hash with:

```bash
sha256sum personalities/friendly.md
```

### Checkpoint

`checkpoint.kind` is `resumable` or `diagnostic_only`.

A snapshot is resumable only when all of the following hold:

- `config.yml`, `game_state.json`, and `rules.jsonl` parse as the
  engine's models.
- `move_number` is at least 1 and `next_proposal_id` is at least 301.
- Every numeric rule id of 301 or higher is strictly below
  `next_proposal_id`. A rule id that has not been consumed means
  `rules.jsonl` was saved ahead of `game_state.json`.
- `rules.jsonl` has the same rule ids and statuses as the repository
  initial ruleset after the same rule 208 target-score substitution game
  creation applies, then after every transcript turn whose vote passed
  and whose judge approved. Replay uses the revised submission when the
  transcript has one, and it does not read the rule prose back out of
  the transcript. A multi-paragraph rule, or a line that starts with
  `**` or `#`, stays resumable. Failed votes, vetoes, withdrawals, and
  illegal proposals are not applied. A repeal removes its target and
  does not add the proposal id, so this replay is what catches rules
  saved after `save_rules` and before the transcript and
  `game_state.json`. A missing initial ruleset, or a passed and approved
  turn whose id, type, or target cannot be read, is diagnostic-only.
- When `rules.md` is present, its bytes equal a fresh render of
  `rules.jsonl`. A missing `rules.md` is a note, not a failure; resume
  uses `rules.jsonl`.
- The transcript does not contain a resolved turn (`**Vote Result:**`
  under `## MOVE #N`) for the current move, or for a later move, unless
  the saved scores already meet `target_score`. The engine writes that
  transcript section before it saves state, and it does not advance
  `move_number` on victory.

`verified` is true only for `resumable`. `completed_turn` is the last
saved boundary: `move_number` when the scores meet the target, otherwise
`move_number - 1` (0 before the first turn is saved). A diagnostic
snapshot sets `completed_turn` to null and lists the reasons. It must
not be resumed as a checkpoint.

`notes` record residue that does not by itself make the saved boundary
unsafe: a missing `rules.md`, usage rows or a transcript heading for
the current move, a token log that is not JSONL, or a personality name
that was not a safe identifier and was omitted from `personalities`.
Calls logged for the current move mean that turn started and the saved
state is still the previous boundary. Resuming replays that turn from
the start.

### Status and stop reason

Status is derived from `game_state.json` and recognized game-log
phrases. A clean `--turns` stop is the exception that the engine
records: when a run reaches the requested turn cap without a victory,
it writes `stop_reason: turn_limit` on `game_state.json`. Older game
directories omit that field.

| `status` | When | `stop_reason` | `stop_reason_source` |
| --- | --- | --- | --- |
| `completed` | Some score is greater than or equal to `target_score` | `target_score_reached` | `derived_from_game_state` |
| `capped` | `game_state.stop_reason` is `turn_limit` and the game is not complete | `turn_limit` | `derived_from_game_state` |
| `capped` | The game log contains `Usage budget exceeded` and the game is not complete | that phrase | `game_log` |
| `interrupted` | The log contains `Game interrupted by user` or `Game paused by soft interrupt.` | the phrase that occurs last | `game_log` |
| `failed` | The log contains `Error during game execution` or `Error during turn execution` | the phrase that occurs last | `game_log` |
| `in_progress` | State parses, the target is not met, no turn-limit stop is recorded, and none of those phrases appear | null | `missing` |
| `unknown` | State does not parse and none of those phrases appear | null | `missing` |

A completed score overrides a recorded turn limit and log phrases. A
recorded `turn_limit` overrides older log phrases from a previous
invocation. Resuming play clears `game_state.stop_reason` so a later
interrupt or budget stop is not hidden. A capped, failed, or
interrupted game can still be a resumable checkpoint when the files
above agree. The status says why the process stopped. The checkpoint
says whether the bytes are a safe boundary.

### File inventory

Each `files` entry is:

```json
{
  "path": "game/config.yml",
  "status": "present",
  "sha256": "<64 lowercase hex digits>",
  "size": 1234,
  "mtime_utc": "2026-01-02T03:04:05Z"
}
```

A missing entry uses null for `sha256`, `size`, and `mtime_utc`.
`mtime_utc` is the source file's modification time at export. Checksums
are SHA-256 of the file bytes. `verify` recomputes path, status,
checksum, and size. It does not recompute mtimes from the zip.

## What verify refuses

- A bad zip, a missing manifest, or a manifest that fails the schema
- A path that escapes the archive, a symlink entry, or a file that is
  not on the allowlist
- A checksum, revision, checkpoint, status, or `rules_in_force` value
  that does not match the archived bytes
- Settings or participant identities that do not match `config.yml`
- A secret canary in an included file
- More than 500 entries, or a single file or total payload over the
  reader limits (32 MiB per file, 128 MiB total). `export` applies
  those same limits, including the manifest, before it creates the zip.
  A game that would exceed them is refused and no archive is left on
  disk.

Import adds two refusals: the destination game directory already
exists, or the checkpoint is diagnostic-only and
`--allow-diagnostic` was not passed.

## Google Drive handoff (P1b)

Drive storage of archives is a manual handoff by the host's agent. The
archive tool does not talk to Drive. Use the Google Drive connector that
supports file upload and download. The grok.com search-only Drive
connection can search, list, and create folders, but it cannot transfer
files.

Location: the private, owner-controlled folder `Nomic/llm-nomic
archives` (folder id `1EQjV-j3zEZKOeoy_HjEwk71GgWrrevFt`), inside
`Nomic`. Do not share it or its files by link, and do not put archives
in the source repository.

Names carry the identity from `manifest.json`:

- Archive: `<game_id>-<revision>.lnomic.zip`
- Review: `<game_id>-<revision>-review.md`, stored beside the archive
  as a separate file. Never add a review to the zip.

Procedure:

1. Export and verify locally, and record the SHA-256 of the zip.
2. Search the folder for the exact file name. If a file with that name
   exists, do not upload again. Download it and run `verify` on the
   downloaded copy. Treat it as the same revision when `verify` passes
   and its manifest `revision` and `content_sha256` match the local
   export. Two exports of one revision have different zip bytes, because
   the manifest records `exported_at`, so compare zip SHA-256 only when
   re-checking the exact local file that was uploaded. If `verify` fails
   or the identity differs, stop and record it on the LN issue. Never
   overwrite an existing revision.
3. Upload the zip, then the review if there is one.
4. Download the zip into a fresh directory and compare its SHA-256 with
   the local zip. Then run `verify`, and `import` into a new destination,
   on the downloaded copy, from the repository root.
5. Keep the local archive if the upload or the readback fails.
6. Record the folder link, file ids and links, and SHA-256 values before
   and after in the relevant LN issue. Never record credentials.

The Grok Bot side was checked on 2026-12-13 with the offline sample
`p3b-sample` revision `44b06ad1cd720030`: upload, exact-name retry check
(one file), byte-identical readback, and `verify` and `import` exit 0.
See LN-21. The cross-host half, a ChatGPT Dot VM downloading and
verifying the archive, waits for a Dot host (P0e).

## Limits

Player provider strings are checked against `config/models.yml` only
when that file's hash matches the manifest. Otherwise `model_id` in
`config.yml` is the identity verify enforces. Checkpoint replay reads
the repository copy of the initial ruleset in addition to the archived
files. Google Drive upload is not part of the archive tool; see
[Google Drive handoff (P1b)](#google-drive-handoff-p1b). The archive does not
add a turn-phase file to the game directory; the checkpoint is computed
from the files the engine already writes plus that ruleset. Effective
prompt inputs are recorded inside `game_log.jsonl`, not in a second
state file. See [EVIDENCE.md](EVIDENCE.md).
