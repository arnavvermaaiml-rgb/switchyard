"""Tests for scripts/check_attribution.py, including the real git hook end to end."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import check_attribution as ca
import pytest

ROOT = Path(__file__).resolve().parents[1]
# Build the phrases the same way the script does, so this file stays clean too.
CO = "Co-" + "Authored-By"
GEN = "Generated" + " with"
SESSION = "Claude" + "-Session"
EMAIL = "noreply" + "@" + "anthropic.com"


def test_find_banned_is_case_insensitive() -> None:
    assert ca.find_banned(f"x {CO.upper()} y") == [ca.BANNED[0]]
    assert ca.find_banned("plain message") == []


@pytest.mark.parametrize(
    "trailer",
    [
        f"{CO}: Bot <{EMAIL}>",
        f"{CO.lower()}: someone <a@b.c>",
        f"{SESSION}: abc123",
        f"🤖 {GEN} [Claude Code](https://example.invalid)",
    ],
)
def test_trailers_are_stripped(trailer: str) -> None:
    message = f"feat: add thing\n\nBody line.\n\n{trailer}\n"
    assert ca.strip_trailers(message) == "feat: add thing\n\nBody line.\n"


def test_strip_keeps_clean_messages_unchanged() -> None:
    message = "fix: handle empty input\n\nExplain why.\n"
    assert ca.strip_trailers(message) == message


def test_strip_of_only_trailers_is_empty() -> None:
    assert ca.strip_trailers(f"{CO}: x <y@z>\n") == ""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(text)
    return path


def test_hook_accepts_and_cleans(tmp_path: Path) -> None:
    path = write(tmp_path, f"feat: x\n\n{CO}: Bot <{EMAIL}>\n")
    assert ca.check_message_file(path) == 0
    assert path.read_text() == "feat: x\n"


def test_hook_reports_how_many_lines_it_removed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write(tmp_path, f"feat: x\n\n{CO}: A <a@b.c>\n{SESSION}: 1\n")
    assert ca.check_message_file(path) == 0
    assert "removed 2 attribution trailer line(s)" in capsys.readouterr().err


def test_hook_is_silent_and_leaves_clean_message_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Regression: trailing blank lines (as in git's merge message file) used to
    # make the hook claim it removed trailers when it had removed nothing.
    original = "Merge phase 0: foundation\n\nSummary line.\n\n"
    path = write(tmp_path, original)
    assert ca.check_message_file(path) == 0
    assert path.read_text() == original
    assert capsys.readouterr().err == ""


def test_hook_rejects_phrase_in_body(tmp_path: Path) -> None:
    path = write(tmp_path, f"feat: x\n\nThis was {GEN.lower()} a tool.\n")
    assert ca.check_message_file(path) == 1


def test_hook_ignores_git_comment_lines(tmp_path: Path) -> None:
    path = write(tmp_path, f"feat: x\n# {EMAIL} in a comment git will drop\n")
    assert ca.check_message_file(path) == 0


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=repo, check=check, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A throwaway repo wired to the real hook and script."""
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "check_attribution.py", tmp_path / "scripts")
    shutil.copytree(ROOT / ".githooks", tmp_path / ".githooks")
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "core.hooksPath", ".githooks")
    git(tmp_path, "config", "commit.gpgsign", "false")
    return tmp_path


def test_real_hook_strips_trailer(repo: Path) -> None:
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "chore: init", "-m", f"{CO}: Bot <{EMAIL}>")
    body = git(repo, "log", "-1", "--format=%B").stdout
    assert body.strip() == "chore: init"
    assert ca.scan_history(repo) == []


def test_real_hook_rejects_leftover(repo: Path) -> None:
    git(repo, "add", ".")
    result = git(repo, "commit", "-q", "-m", f"chore: {GEN.lower()} stuff", check=False)
    assert result.returncode != 0
    assert git(repo, "rev-list", "--all", check=False).stdout == ""


def test_scans_find_bypassed_commits_and_files(repo: Path) -> None:
    assert ca.scan_history(repo) == []  # no commits yet
    (repo / "notes.txt").write_text(f"contact {EMAIL}\n")
    (repo / "blob.bin").write_bytes(b"\xff\xfe\x00binary")
    git(repo, "add", ".")
    # --no-verify skips the hook. This is exactly what CI must still catch.
    git(repo, "commit", "-q", "--no-verify", "-m", f"x\n\n{SESSION}: 1")
    assert ca.scan_files(repo) == [f"notes.txt: {ca.BANNED[3]}"]
    assert [hit.split(": ")[1] for hit in ca.scan_history(repo)] == [ca.BANNED[2]]


def test_cli_modes(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "chore: init")
    monkeypatch.chdir(repo)
    assert ca.main(["all"]) == 0
    assert ca.main(["files"]) == 0
    assert ca.main(["history"]) == 0
    assert ca.main(["bogus"]) == 2
    (repo / "bad.md").write_text(f"{CO}: x\n")
    git(repo, "add", "bad.md")
    assert ca.main(["files"]) == 1
    msg = repo / "msg.txt"
    msg.write_text("ok: fine\n")
    assert ca.main(["msg", str(msg)]) == 0


def test_this_repository_is_clean() -> None:
    assert ca.scan_files(ROOT) == []
    assert ca.scan_history(ROOT) == []
