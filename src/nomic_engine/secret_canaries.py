"""Secret-canary patterns shared by the archive scanner and prompt log.

A match refuses an archive. Prompt-input records replace the same
matches in the logged copy so a game file does not keep credentials,
tokens, auth headers, or provider env assignments. A private-key PEM
is removed as a whole block. The scanner matches only the BEGIN and
END lines, so replacing a delimiter by itself would leave the key
body and hide it from export.
"""

from __future__ import annotations

import re

SECRET_CANARIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private-key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
            r"|-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    (
        "authorization-bearer",
        re.compile(r"(?i)authorization:\s*bearer\s+\S+"),
    ),
    (
        "openai-key",
        re.compile(
            r"(?<![A-Za-z0-9])" r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{8,}"
        ),
    ),
    (
        "github-token",
        re.compile(r"(?:ghp_|github_pat_)[A-Za-z0-9_]{8,}"),
    ),
    (
        "slack-token",
        re.compile(r"xox[baprs]-[A-Za-z0-9\-]{8,}"),
    ),
    (
        "aws-access-key",
        re.compile(r"AKIA[0-9A-Z]{12,}"),
    ),
    (
        "env-assignment",
        re.compile(
            r"(?im)^[ \t]*(?:export[ \t]+)?"
            r"(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|GOOGLE_API_KEY|"
            r"XAI_API_KEY|AWS_SECRET_ACCESS_KEY|ANTHROPIC_AUTH_TOKEN|"
            r"CODEX_API_KEY|LLM_NOMIC_SECRET)\s*=\s*\S+"
        ),
    ),
)

# Redaction-only. The scanner pattern above is the delimiter line.
# Substituting that line deletes the marker export looks for and leaves
# the encoded body, which is enough to reconstruct the key.
_PRIVATE_KEY_BEGIN = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_SAME_LINE_BODY = re.compile(r"[ \t]+[A-Za-z0-9+/]{16,}={0,2}")
_SAME_LINE_END = re.compile(r"[ \t]*-----END [A-Z0-9 ]*PRIVATE KEY-----")
_END_LINE = re.compile(r"[ \t]*-----END [A-Z0-9 ]*PRIVATE KEY-----[ \t]*")
_PEM_BODY_LINE = re.compile(
    r"[ \t]*(?:"
    r"[A-Za-z0-9+/=]+"
    r"|Proc-Type:[^\r\n]*"
    r"|DEK-Info:[^\r\n]*"
    r")[ \t]*"
)


def _private_key_block_end(text: str, start: int) -> int:
    """Index just after the PEM block whose header ended at ``start``."""
    cursor = start
    same_line = _SAME_LINE_BODY.match(text, cursor)
    if same_line is not None:
        cursor = same_line.end()
    end = _SAME_LINE_END.match(text, cursor)
    if end is not None:
        return end.end()
    while cursor < len(text) and text[cursor] in " \t\r":
        cursor += 1
    while cursor < len(text) and text[cursor] == "\n":
        line_start = cursor + 1
        newline = text.find("\n", line_start)
        line_stop = len(text) if newline == -1 else newline
        line = text[line_start:line_stop]
        if line.endswith("\r"):
            line = line[:-1]
        if _END_LINE.fullmatch(line):
            return line_stop
        if line.strip() != "" and _PEM_BODY_LINE.fullmatch(line) is None:
            break
        cursor = line_stop
    return cursor


def _redact_private_key_blocks(text: str) -> str:
    """Remove each private-key PEM, including the encoded body."""
    parts: list[str] = []
    cursor = 0
    for begin in _PRIVATE_KEY_BEGIN.finditer(text):
        if begin.start() < cursor:
            continue
        parts.append(text[cursor : begin.start()])
        cursor = _private_key_block_end(text, begin.end())
        parts.append("[redacted]")
    parts.append(text[cursor:])
    return "".join(parts)


def redact_secret_canaries(text: str) -> str:
    """Replace secret-canary matches with ``[redacted]``.

    Private-key material is removed as a whole PEM block: the BEGIN
    line, the encoded body, and the END line when one is present. A
    BEGIN line with no END line still drops the following PEM body
    lines. Other canaries are replaced match by match.

    The replacement is not itself a canary. Callers apply this to text
    they are about to persist. The messages sent to a model are left
    unchanged.
    """
    redacted = _redact_private_key_blocks(text)
    for _name, pattern in SECRET_CANARIES:
        redacted = pattern.sub("[redacted]", redacted)
    return redacted
