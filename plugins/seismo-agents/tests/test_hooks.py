"""The outward-action hook blocks what rule F1 names and lets ordinary work through.

A guard without a negative test is decoration (EXP-243). Pushes to a publicly served branch are
publications (EXP-300).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "hooks" / "scripts" / "guard-outward.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")


def _run(cmd: str, approvals: Path) -> int:
    env = dict(os.environ, SEISMO_APPROVALS_DIR=str(approvals))
    payload = json.dumps({"tool_input": {"command": cmd}})
    return subprocess.run(["bash", str(HOOK)], input=payload, text=True, env=env,
                          capture_output=True).returncode


BLOCKED = [
    "git push origin main",
    "git push origin gh-pages",
    "git push origin HEAD:gh-pages",
    "git -C /tmp/x push --force origin gh-pages",
    "ghp-import -n -p site",
    "gh pr merge 12",
    "gh release create v1",
]
ALLOWED = [
    "git push origin agents/plugin-v1",
    "git push origin gh-pages-preview",
    "git checkout gh-pages",
    "git log gh-pages",
    "ls -la",
]


@pytest.mark.parametrize("cmd", BLOCKED)
def test_blocked_without_approval(cmd, tmp_path):
    assert _run(cmd, tmp_path) == 2


@pytest.mark.parametrize("cmd", ALLOWED)
def test_allowed(cmd, tmp_path):
    assert _run(cmd, tmp_path) == 0


def test_gh_pages_allowed_with_publish_approval(tmp_path):
    (tmp_path / "publish").touch()
    assert _run("git push origin gh-pages", tmp_path) == 0


def test_session_start_reminds_ledger_check():
    """SessionStart prints the look-before-you-run reminder and never blocks."""
    hooks = json.loads((ROOT / "hooks" / "hooks.json").read_text())["hooks"]
    assert "SessionStart" in hooks
    r = subprocess.run(["bash", str(ROOT / "hooks" / "scripts" / "session-start.sh")], input="{}", text=True,
                       capture_output=True)
    assert r.returncode == 0
    assert "seismo ledger check" in r.stdout and "pi-doubt" in r.stdout and "CONSTITUTION" in r.stdout
