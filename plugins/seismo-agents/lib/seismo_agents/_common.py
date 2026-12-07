"""Shared helpers: check results, exit codes, clock time, hashing."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

STATUSES = ("pass", "warn", "fail", "not_applicable", "error")
EXIT_OK, EXIT_ERROR, EXIT_FAIL = 0, 1, 2


def now_iso() -> str:
    """Local clock time with offset. Never a guessed time."""
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_commit(path: str | Path = ".") -> dict[str, Any]:
    """Commit hash and dirty flag of the repository containing `path` (None if not a repo)."""
    try:
        commit = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(path), "status", "--porcelain"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


@dataclass
class CheckResult:
    check_id: str
    status: str
    lesson_ids: list[str] = field(default_factory=list)
    severity: str = "major"          # critical | major | minor
    value: Any = None
    threshold: str = ""
    unit: str = ""
    message: str = ""
    evidence: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verdict(results: list[CheckResult]) -> str:
    """block if a critical check fails or errors; caution if anything fails or warns; else clear."""
    if any(r.severity == "critical" and r.status in ("fail", "error") for r in results):
        return "block"
    if any(r.status in ("fail", "warn", "error") for r in results):
        return "caution"
    return "clear"


def summarize(results: list[CheckResult]) -> dict[str, int]:
    return {s: sum(r.status == s for r in results) for s in STATUSES}


def exit_code_for(results: list[CheckResult]) -> int:
    """Exit code for a list of checks: 1 if any errored, 2 if any failed, else 0."""
    if any(r.status == "error" for r in results):
        return EXIT_ERROR
    if any(r.status == "fail" for r in results):
        return EXIT_FAIL
    return EXIT_OK


def emit(obj: Any, exit_code: int | None = None) -> None:
    """Print a JSON object and exit. With a CheckResult or list of them, pick the exit code."""
    if isinstance(obj, CheckResult):
        payload, results = obj.to_dict(), [obj]
    elif isinstance(obj, list) and obj and all(isinstance(r, CheckResult) for r in obj):
        payload = {"checks": [r.to_dict() for r in obj], "summary": summarize(obj), "verdict": verdict(obj)}
        results = obj
    else:
        payload, results = obj, []
    print(json.dumps(payload, indent=2, default=str))
    if exit_code is None:
        if any(r.status == "error" for r in results):
            exit_code = EXIT_ERROR
        elif any(r.status == "fail" for r in results):
            exit_code = EXIT_FAIL
        else:
            exit_code = EXIT_OK
    sys.exit(exit_code)
