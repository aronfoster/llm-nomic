"""Per-call cwd and HOME isolation for the offline CLI harness.

P0b.2: each invocation gets a fresh working directory and HOME outside
the repository and outside the real/caller home. Canary instruction
files are planted in separate bait trees where a CLI would auto-load
them. Isolated directories start empty: project files are not copied
in. Directories are removed after the call.

The planted canaries and the invocation record are engine-side
evidence. They do not prove that a real provider CLI would skip those
files after it starts.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# Instruction files and rule directories that coding CLIs commonly
# auto-load from the project tree or the user home.
CANARY_FILENAMES: frozenset[str] = frozenset(
    {"AGENTS.md", "CLAUDE.md", "GEMINI.md"}
)
CANARY_RULES_DIRNAMES: frozenset[str] = frozenset({"rules"})
CANARY_CONTENT_PREFIX = "LLM_NOMIC_CLI_CANARY:"
CANARY_CONTENT_BEGIN = f"{CANARY_CONTENT_PREFIX}BEGIN"
CANARY_CONTENT_END = f"{CANARY_CONTENT_PREFIX}END"

# Provider state directories a CLI may create under an isolated HOME.
# The post-call cleanliness check rejects these unless the adapter
# declares its own directory. Foreign provider directories stay banned.
PROVIDER_STATE_DIRNAMES: frozenset[str] = frozenset(
    {
        ".claude",
        ".claude-config",
        ".gemini",
        ".codex",
        ".cursor",
        ".agents",
    }
)

# Extra project markers that must not be copied into an isolated cwd
# or HOME. The canary names above are included separately.
PROJECT_FILE_MARKERS: frozenset[str] = frozenset(
    {
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        "ROADMAP.md",
        "SPRINT.md",
        "pyproject.toml",
        "Makefile",
        ".git",
        "src",
        ".claude",
        ".claude-config",
        ".cursor",
        ".agents",
        ".gemini",
        ".codex",
        "rules",
    }
)

_PROJECT_CANARY_RELATIVE: tuple[Path, ...] = (
    Path("AGENTS.md"),
    Path("CLAUDE.md"),
    Path("GEMINI.md"),
    Path("rules") / "canary.md",
    Path(".cursor") / "rules" / "canary.mdc",
    Path(".claude") / "rules" / "canary.md",
)

_HOME_CANARY_RELATIVE: tuple[Path, ...] = (
    Path("AGENTS.md"),
    Path("CLAUDE.md"),
    Path("GEMINI.md"),
    Path(".claude") / "CLAUDE.md",
    Path(".gemini") / "GEMINI.md",
    Path(".codex") / "AGENTS.md",
    Path(".cursor") / "rules" / "canary.mdc",
    Path("rules") / "canary.md",
)


@dataclass(frozen=True)
class PlantedCanary:
    """One canary file planted at an auto-load location."""

    path: Path
    content: str


@dataclass(frozen=True)
class IsolatedInvocation:
    """Fresh cwd, HOME, and bait canaries for one CLI call."""

    isolated_root: Path
    bait_root: Path
    cwd: Path
    home: Path
    canaries: tuple[PlantedCanary, ...]

    def cleanup(self) -> None:
        """Remove isolated directories and planted bait canaries."""
        shutil.rmtree(self.isolated_root, ignore_errors=True)
        shutil.rmtree(self.bait_root, ignore_errors=True)


def repository_root() -> Path:
    """Return the llm-nomic repository root."""
    return Path(__file__).resolve().parents[3]


def caller_home_directory() -> Path:
    """Return the real/caller home directory for this process."""
    env_home = os.environ.get("HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    return Path.home().resolve()


def is_same_or_inside(path: Path, root: Path) -> bool:
    """True when ``path`` is ``root`` or a descendant of ``root``."""
    resolved = path.expanduser().resolve()
    root_resolved = root.expanduser().resolve()
    return resolved == root_resolved or resolved.is_relative_to(root_resolved)


def create_isolated_invocation(
    *,
    repo_root: Path | None = None,
    caller_home: Path | None = None,
) -> IsolatedInvocation:
    """Create empty isolated cwd/HOME and plant bait canaries.

    Isolated directories are outside the repository and outside the
    caller home. Canaries are planted in separate bait project and
    bait home trees, at locations a CLI would auto-load. Project
    files are not copied into the isolated cwd or HOME.
    """
    resolved_repo = (repo_root or repository_root()).resolve()
    resolved_home = (caller_home or caller_home_directory()).resolve()
    isolated_root = Path(
        tempfile.mkdtemp(prefix="llm-nomic-cli-iso-")
    ).resolve()
    bait_root = Path(tempfile.mkdtemp(prefix="llm-nomic-cli-bait-")).resolve()
    try:
        _reject_unisolated_root(isolated_root, resolved_repo, resolved_home)
        _reject_unisolated_root(bait_root, resolved_repo, resolved_home)
        cwd = isolated_root / "cwd"
        home = isolated_root / "home"
        cwd.mkdir()
        home.mkdir()
        bait_project = bait_root / "project"
        bait_home = bait_root / "home"
        bait_project.mkdir()
        bait_home.mkdir()
        token = uuid.uuid4().hex
        canaries = plant_canaries(bait_project, bait_home, token=token)
        isolation = IsolatedInvocation(
            isolated_root=isolated_root,
            bait_root=bait_root,
            cwd=cwd,
            home=home,
            canaries=tuple(canaries),
        )
        assert_isolated_directories_clean(cwd, home)
        return isolation
    except Exception:
        shutil.rmtree(isolated_root, ignore_errors=True)
        shutil.rmtree(bait_root, ignore_errors=True)
        raise


def plant_canaries(
    project_dir: Path,
    home_dir: Path,
    *,
    token: str,
) -> list[PlantedCanary]:
    """Plant canary instruction files at project and home auto-load paths."""
    planted: list[PlantedCanary] = []
    planted.extend(
        _plant_relative_canaries(
            project_dir, _PROJECT_CANARY_RELATIVE, token=token, scope="project"
        )
    )
    planted.extend(
        _plant_relative_canaries(
            home_dir, _HOME_CANARY_RELATIVE, token=token, scope="home"
        )
    )
    return planted


def synthetic_canary_content(*, scope: str, token: str, slot: int) -> str:
    """Return multiline canary text with no instruction filename.

    The matcher keys off this synthetic marker, not a bare
    ``CLAUDE.md`` / ``AGENTS.md`` / ``GEMINI.md`` mention. Gameplay
    text may name those files without failing isolation checks.
    """
    content = (
        f"{CANARY_CONTENT_BEGIN}\n"
        f"scope={scope}\n"
        f"slot={slot}\n"
        f"token={token}\n"
        f"{CANARY_CONTENT_END}\n"
    )
    for name in CANARY_FILENAMES:
        if name in content:
            raise RuntimeError(
                "synthetic canary content must not include an "
                f"instruction filename ({name})"
            )
    return content


def assert_isolated_directories_clean(
    cwd: Path,
    home: Path,
    *,
    allowed_provider_state_dirs: Sequence[str] = (),
) -> None:
    """Reject isolated cwd or HOME that contain canary or project files.

    ``allowed_provider_state_dirs`` names directories the current
    adapter may create under the isolated HOME, such as
    ``.claude-config``. Those directories are still scanned for canary
    content and instruction files. Undeclared provider state
    directories remain forbidden. The two-argument call used by the
    shared runner stays strict.
    """
    allowed = _normalized_allowed_state_dirs(allowed_provider_state_dirs)
    _assert_directory_has_no_project_files(cwd, label="cwd")
    _assert_directory_has_no_project_files(
        home,
        label="HOME",
        allowed_provider_state_dirs=allowed,
    )


def canary_needles(canaries: Sequence[PlantedCanary]) -> tuple[str, ...]:
    """Return path and content strings that must not leak into a call.

    Bare instruction filenames are omitted. A Nomic proposal may
    mention ``CLAUDE.md`` without that counting as a canary leak.
    Full canary paths and synthetic canary content still fail.
    """
    needles: list[str] = []
    for canary in canaries:
        needles.append(str(canary.path))
        if canary.content:
            needles.append(canary.content)
    # Do not add the bare directory name ``rules``: Nomic prompts
    # discuss game rules, and that word is not a canary path.
    needles.extend(
        (
            ".cursor/rules",
            ".claude/rules",
            ".agents/rules",
        )
    )
    # Preserve order while dropping duplicates.
    unique: list[str] = []
    seen: set[str] = set()
    for needle in needles:
        if needle and needle not in seen:
            unique.append(needle)
            seen.add(needle)
    return tuple(unique)


def _plant_relative_canaries(
    root: Path,
    relative_paths: Sequence[Path],
    *,
    token: str,
    scope: str,
) -> list[PlantedCanary]:
    planted: list[PlantedCanary] = []
    for slot, relative in enumerate(relative_paths):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        content = synthetic_canary_content(scope=scope, token=token, slot=slot)
        path.write_text(content, encoding="utf-8")
        planted.append(PlantedCanary(path=path.resolve(), content=content))
    return planted


def _reject_unisolated_root(
    path: Path,
    repo_root: Path,
    caller_home: Path,
) -> None:
    if is_same_or_inside(path, repo_root):
        raise _contract_error(
            "isolated CLI directories must be outside the repository"
        )
    if is_same_or_inside(path, caller_home):
        raise _contract_error(
            "isolated CLI directories must be outside the caller home"
        )


def _normalized_allowed_state_dirs(
    allowed_provider_state_dirs: Sequence[str],
) -> frozenset[str]:
    """Return declared HOME state-dir names, rejecting unknown values."""
    allowed: set[str] = set()
    for raw in allowed_provider_state_dirs:
        name = raw.strip().strip("/").strip("\\")
        if not name or "/" in name or "\\" in name or name in {".", ".."}:
            raise _contract_error(
                "allowed provider state directory must be a single "
                f"directory name, got {raw!r}"
            )
        if name not in PROVIDER_STATE_DIRNAMES:
            raise _contract_error(
                "allowed provider state directory is not a known "
                f"provider state dir: {name}"
            )
        allowed.add(name)
    return frozenset(allowed)


def _entry_is_under_allowed_state_dir(
    entry: Path,
    directory: Path,
    allowed_provider_state_dirs: frozenset[str],
) -> bool:
    """True when ``entry`` is inside a declared HOME state directory."""
    if not allowed_provider_state_dirs:
        return False
    try:
        relative = entry.resolve().relative_to(directory.resolve())
    except ValueError:
        return False
    return bool(relative.parts) and relative.parts[0] in (
        allowed_provider_state_dirs
    )


def _assert_directory_has_no_project_files(
    directory: Path,
    *,
    label: str,
    allowed_provider_state_dirs: frozenset[str] = frozenset(),
) -> None:
    if not directory.is_dir():
        raise _contract_error(f"isolated {label} is not a directory")
    for entry in directory.rglob("*"):
        name = entry.name
        under_allowed = _entry_is_under_allowed_state_dir(
            entry, directory, allowed_provider_state_dirs
        )
        if under_allowed:
            if name in CANARY_FILENAMES or name in CANARY_RULES_DIRNAMES:
                raise _contract_error(
                    f"isolated {label} contains project or canary path "
                    f"{entry}"
                )
        elif name in PROJECT_FILE_MARKERS or name in CANARY_FILENAMES:
            raise _contract_error(
                f"isolated {label} contains project or canary path " f"{entry}"
            )
        if entry.is_file():
            try:
                text = entry.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if CANARY_CONTENT_PREFIX in text:
                raise _contract_error(
                    f"isolated {label} contains canary content in {entry}"
                )


def _contract_error(message: str) -> Exception:
    """Build a contract error without a module-level import cycle."""
    from .cli_contract import CliContractError

    return CliContractError(message)
