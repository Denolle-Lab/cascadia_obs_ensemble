"""Shared helpers for the catalog, stats, prereg and provenance tests (synthetic data only)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

PLUGIN = Path(__file__).resolve().parents[1]
LIB = PLUGIN / "lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))


def run_cli(module: str, *args: Any, cwd: str | Path | None = None) -> tuple[int, dict[str, Any]]:
    """Run `python -m seismo_agents.<module> args...`; return (exit code, parsed JSON stdout)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(LIB) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    p = subprocess.run([sys.executable, "-m", f"seismo_agents.{module}", *map(str, args)],
                       capture_output=True, text=True, cwd=cwd, env=env)
    try:
        payload = json.loads(p.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"stdout is not one JSON object: {p.stdout!r}\nstderr: {p.stderr}") from exc
    return p.returncode, payload


def status_of(payload: dict[str, Any], check_id: str) -> str:
    """Status of a check in a CLI payload (raises if the check is absent)."""
    for c in payload["checks"]:
        if c["check_id"] == check_id:
            return c["status"]
    raise KeyError(f"{check_id} not in {[c['check_id'] for c in payload['checks']]}")


def by_id(checks: list[Any], check_id: str) -> Any:
    for c in checks:
        if c.check_id == check_id:
            return c
    raise KeyError(check_id)


class GitRepo:
    """Throwaway git repository with deterministic, hook-free, unsigned commits."""

    CFG = ["-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
           "-c", "core.hooksPath=/dev/null", "-c", "init.defaultBranch=main"]

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q")

    def git(self, *args: str) -> str:
        p = subprocess.run(["git", *self.CFG, "-C", str(self.path), *args], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"git {args}: {p.stderr}")
        return p.stdout

    def write(self, rel: str, text: str) -> Path:
        f = self.path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
        return f

    def commit(self, message: str, *paths: str) -> str:
        self.git("add", *(paths or ["-A"]))
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD").strip()
