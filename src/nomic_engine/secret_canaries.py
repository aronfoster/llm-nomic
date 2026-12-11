"""Secret-canary patterns shared by the archive scanner and prompt log.

A match refuses an archive. Prompt-input records replace the same
matches in the logged copy so a game file does not keep credentials,
tokens, auth headers, or provider env assignments.
"""

from __future__ import annotations

import re

SECRET_CANARIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private-key",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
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


def redact_secret_canaries(text: str) -> str:
    """Replace secret-canary matches with ``[redacted]``.

    The replacement is not itself a canary. Callers apply this to text
    they are about to persist. The messages sent to a model are left
    unchanged.
    """
    redacted = text
    for _name, pattern in SECRET_CANARIES:
        redacted = pattern.sub("[redacted]", redacted)
    return redacted
