#!/usr/bin/env python3
"""Keep tool-attribution lines out of commit messages, history, and tracked files.

Usage:
    check_attribution.py msg <file>   commit-msg hook: strip trailers, reject leftovers
    check_attribution.py files        scan every tracked file
    check_attribution.py history      scan every commit object (author, committer, message)
    check_attribution.py all          files + history

The banned phrases are assembled from pieces so this file never contains them
verbatim and does not flag itself when tracked files are scanned.

Standard library only, so the hook works before any virtualenv exists.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

BANNED: tuple[str, ...] = (
    "co-" + "authored-by",
    "generated" + " with",
    "claude" + "-session",
    "noreply" + "@" + "anthropic.com",
)

# Whole lines that are attribution trailers or footers. These get removed.
_TRAILER = re.compile(
    r"^\s*(?:"
    + re.escape(BANNED[0])
    + r"|"
    + re.escape(BANNED[2])
    + r")\s*:.*$"
    + r"|^.*"
    + re.escape(BANNED[1])
    + r"\s+\[?claude.*$",
    re.IGNORECASE,
)


def find_banned(text: str) -> list[str]:
    """Return the banned phrases that occur in text, case-insensitively."""
    lowered = text.lower()
    return [phrase for phrase in BANNED if phrase in lowered]


def strip_trailers(message: str) -> str:
    """Drop attribution trailer lines and any blank lines left dangling at the end."""
    kept = [line for line in message.splitlines() if not _TRAILER.match(line)]
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept) + "\n" if kept else ""


def check_message_file(path: Path) -> int:
    """Hook entry point. Rewrites the message in place; returns a process exit code."""
    original = path.read_text(encoding="utf-8")
    removed = sum(1 for line in original.splitlines() if _TRAILER.match(line))
    cleaned = original
    # Only rewrite when a trailer was found. Whitespace tidying alone is git's job,
    # and treating it as a removal made the hook report changes it never made.
    if removed:
        cleaned = strip_trailers(original)
        path.write_text(cleaned, encoding="utf-8")
        print(f"commit-msg: removed {removed} attribution trailer line(s).", file=sys.stderr)
    # Git ignores comment lines, so only check what will be stored.
    stored = "\n".join(line for line in cleaned.splitlines() if not line.startswith("#"))
    leftovers = find_banned(stored)
    if leftovers:
        print(f"commit-msg: rejected, message still contains: {leftovers}", file=sys.stderr)
        return 1
    return 0


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


def scan_files(repo: Path) -> list[str]:
    """Return 'path: phrase' for each tracked text file containing a banned phrase."""
    hits: list[str] = []
    for name in _git(repo, "ls-files", "-z").split("\0"):
        if not name:
            continue
        path = repo / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary file
        hits.extend(f"{name}: {phrase}" for phrase in find_banned(text))
    return hits


def scan_history(repo: Path) -> list[str]:
    """Return 'sha: phrase' for each commit whose raw object contains a banned phrase."""
    try:
        shas = _git(repo, "rev-list", "--all").split()
    except subprocess.CalledProcessError:
        return []  # no commits yet
    hits: list[str] = []
    for sha in shas:
        raw = _git(repo, "cat-file", "commit", sha)
        hits.extend(f"{sha[:12]}: {phrase}" for phrase in find_banned(raw))
    return hits


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "msg":
        return check_message_file(Path(argv[1]))
    if len(argv) != 1 or argv[0] not in {"files", "history", "all"}:
        print(__doc__, file=sys.stderr)
        return 2
    repo = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    hits: list[str] = []
    if argv[0] in {"files", "all"}:
        hits += scan_files(repo)
    if argv[0] in {"history", "all"}:
        hits += scan_history(repo)
    for hit in hits:
        print(hit)
    print(f"attribution check: {len(hits)} hit(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
