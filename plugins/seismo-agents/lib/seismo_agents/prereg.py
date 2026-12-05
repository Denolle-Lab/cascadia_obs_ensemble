"""Pre-registration: write RULES.md from the template, stamp it, and check the git order.

Commands
  python -m seismo_agents.prereg template <out_path> [--study s] [--question q] [--force]
  python -m seismo_agents.prereg stamp <rules_path>        # registered_at from the clock, before commit
  python -m seismo_agents.prereg check <repo> <rules_path> "<results_glob>" [--pre]

`check` (rule C1, lesson L087) fails when
  - the RULES file was never committed, or its working copy differs from HEAD;
  - any file matching the results glob was first committed in a commit that does not strictly
    descend from the commit that first added the RULES file (same commit counts as a violation),
    or an uncommitted result file is older than that commit;
  - the RULES file changed after registration in a commit that does not add a deviation entry;
  - a registered output does not exist (skipped with --pre, for use before the analysis);
  - a result file is neither registered nor listed under `post_hoc_outputs`.
Results glob and registered paths: the glob is relative to the repository root (git glob
pathspec, `**` allowed); registered paths are relative to the RULES file's directory (or the
repository root).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import fnmatch
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from seismo_agents._common import (EXIT_ERROR, EXIT_FAIL, EXIT_OK, CheckResult, exit_code_for, emit, now_iso,
                                   summarize, verdict)

TEMPLATE = Path(__file__).resolve().parents[2] / "skills" / "preregister" / "templates" / "RULES_template.md"
FENCE_RE = re.compile(r"^```yaml[ \t]+(registered|deviations)[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)
DEV_HEADING_RE = re.compile(r"^#{1,6}[ \t]*(?:\d+[.)]?[ \t]*)?deviations\b", re.I | re.M)
GLOB_CHARS = set("*?[")
LESSON = ["L087"]


_exit_code = exit_code_for


def _template_path() -> Path:
    root = os.environ.get("CLAUDE_PLUGIN_ROOT")
    if root:
        p = Path(root) / "skills" / "preregister" / "templates" / "RULES_template.md"
        if p.exists():
            return p
    return TEMPLATE


# ----------------------------------------------------------------------------- template / stamp
def write_template(out_path: str | Path, study: str = "", question: str = "",
                   template: str | Path | None = None, force: bool = False) -> dict[str, Any]:
    tpl = Path(template) if template else _template_path()
    out = Path(out_path)
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; pass --force to overwrite a draft (never a committed RULES)")
    created = now_iso()
    text = tpl.read_text()
    subs = {"{{study_json}}": json.dumps(study or "TODO"),
            "{{question_json}}": json.dumps(question or "TODO"),
            "{{study}}": study or "TODO", "{{question}}": question or "TODO",
            "{{created_at}}": created}
    for k, v in subs.items():
        text = text.replace(k, v)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    parse_rules(text)  # the written file must parse
    return {"command": "template", "out": str(out), "template": str(tpl), "created_at": created}


def stamp(rules_path: str | Path) -> dict[str, Any]:
    """Write registered_at from the clock. Refused once the file is committed."""
    p = Path(rules_path).resolve()
    root = _toplevel(p.parent)
    if root is not None:
        rel = os.path.relpath(p, root)
        if subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"HEAD:{rel}"],
                          capture_output=True).returncode == 0:
            raise RuntimeError(f"{rel} is already committed; registered_at cannot change after "
                               "registration (record a deviation instead)")
    text = p.read_text()
    m = [m for m in FENCE_RE.finditer(text) if m.group(1) == "registered"]
    if not m:
        raise ValueError("no ```yaml registered block in the RULES file")
    blk = m[0]
    body = blk.group(2)
    t = now_iso()
    if re.search(r"^registered_at:.*$", body, re.M):
        new_body = re.sub(r"^registered_at:.*$", f'registered_at: "{t}"', body, count=1, flags=re.M)
    else:
        new_body = body + f'registered_at: "{t}"\n'
    text = text[:blk.start(2)] + new_body + text[blk.end(2):]
    p.write_text(text)
    parse_rules(text)
    return {"command": "stamp", "rules": str(p), "registered_at": t}


# ----------------------------------------------------------------------------- parsing
def parse_rules(text: str) -> dict[str, Any]:
    """Split RULES into the registered part and the deviations part; parse both YAML blocks."""
    out: dict[str, Any] = {"registered": None, "deviations": None}
    for m in FENCE_RE.finditer(text):
        try:
            data = yaml.safe_load(m.group(2)) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"YAML block '{m.group(1)}' does not parse: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"YAML block '{m.group(1)}' is not a mapping")
        if out[m.group(1)] is not None:
            raise ValueError(f"two YAML blocks named '{m.group(1)}'")
        out[m.group(1)] = data
    if out["registered"] is None:
        raise ValueError("no ```yaml registered block")
    h = DEV_HEADING_RE.search(text)
    out["registered_part"] = text[:h.start()] if h else text
    out["deviations_part"] = text[h.start():] if h else ""
    dev = out["deviations"] or {}
    out["n_deviations"] = len(dev.get("deviations") or [])
    out["post_hoc_outputs"] = list(dev.get("post_hoc_outputs") or [])
    out["registered_outputs"] = list(out["registered"].get("registered_outputs") or [])
    return out


# ----------------------------------------------------------------------------- git helpers
def _git(root: str | Path, *args: str, check: bool = True) -> str:
    p = subprocess.run(["git", "-c", "core.quotePath=off", "-c", "log.showSignature=false",
                        "-C", str(root), *args], capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout


def _toplevel(path: str | Path) -> Path | None:
    p = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                       capture_output=True, text=True)
    return Path(p.stdout.strip()).resolve() if p.returncode == 0 else None


def _is_strict_ancestor(root: Path, a: str, b: str) -> bool:
    if a == b:
        return False
    r = subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", a, b],
                       capture_output=True)
    return r.returncode == 0


def _commits_adding(root: Path, pathspec: str) -> list[dict[str, Any]]:
    """Commits (oldest first) that add files matching a pathspec, with the files they add."""
    out = _git(root, "log", "--reverse", "--diff-filter=A", "--no-renames",
               "--format=@@%H %ct", "--name-only", "--", pathspec, check=False)
    commits: list[dict[str, Any]] = []
    for line in out.splitlines():
        if line.startswith("@@"):
            sha, ct = line[2:].split()
            commits.append({"commit": sha, "time": int(ct), "files": []})
        elif line.strip() and commits:
            commits[-1]["files"].append(line.strip())
    return commits


def _glob_spec(root: Path, results_glob: str) -> str:
    g = results_glob
    if os.path.isabs(g):
        g = os.path.relpath(g, root)
    g = g.replace(os.sep, "/")
    if not (set(g) & GLOB_CHARS) and (g.endswith("/") or (root / g).is_dir()):
        g = g.rstrip("/") + "/**"
    return g


# ----------------------------------------------------------------------------- outputs
def _has_glob(s: str) -> bool:
    return bool(set(s) & GLOB_CHARS)


def _resolve_entry(root: Path, rules_dir_rel: str, path: str, disk_files: list[str]) -> list[str]:
    """Repo-relative files matching a registered path (relative to the RULES dir, else the root)."""
    cands = []
    for base in (rules_dir_rel, ""):
        rel = os.path.normpath(os.path.join(base, path)).replace(os.sep, "/")
        if rel not in cands:
            cands.append(rel)
    hits: list[str] = []
    for rel in cands:
        if _has_glob(rel):
            hits = [f for f in disk_files if fnmatch.fnmatchcase(f, rel)]
        elif (root / rel).is_file():
            hits = [rel]
        elif (root / rel).is_dir():
            hits = [f for f in disk_files if f.startswith(rel.rstrip("/") + "/")]
        if hits:
            return hits
    return []


def _contains_statistic(path: Path, stat: str, max_bytes: int = 20 << 20) -> bool:
    try:
        if path.stat().st_size > max_bytes:
            return False
        text = path.read_text(errors="replace")
    except OSError:
        return False
    if path.suffix.lower() == ".json":
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = None
        if obj is not None:
            stack = [obj]
            while stack:
                cur = stack.pop()
                if isinstance(cur, dict):
                    if stat in cur or any(v == stat for v in cur.values() if isinstance(v, str)):
                        return True
                    stack.extend(cur.values())
                elif isinstance(cur, list):
                    stack.extend(cur)
                elif cur == stat:
                    return True
            return False
    return re.search(rf"(?<![\w.]){re.escape(stat)}(?![\w])", text) is not None


def _disk_files(root: Path) -> list[str]:
    """Tracked and untracked (incl. ignored) files in the working tree, repo-relative."""
    tracked = _git(root, "ls-files", "-z").split("\0")
    others = _git(root, "ls-files", "--others", "-z").split("\0")
    return sorted({f for f in tracked + others if f and (root / f).is_file()})


# ----------------------------------------------------------------------------- check
def check_prereg(repo: str | Path, rules_path: str | Path, results_glob: str, pre: bool = False,
                 registered_at_tolerance_s: int = 300) -> tuple[list[CheckResult], dict[str, Any]]:
    root = _toplevel(repo)
    if root is None:
        raise RuntimeError(f"{repo} is not inside a git repository")
    rp = Path(rules_path)
    if not rp.is_absolute():
        rp = (Path(repo) / rp) if (Path(repo) / rp).exists() or not rp.exists() else rp
    rp = rp.resolve()
    rules_rel = os.path.relpath(rp, root).replace(os.sep, "/")
    rules_dir_rel = os.path.dirname(rules_rel)
    gspec = _glob_spec(root, results_glob)
    pathspec = f":(glob){gspec}"
    checks: list[CheckResult] = []
    details: dict[str, Any] = {"command": "check", "repo": str(root), "rules": rules_rel,
                               "results_glob": gspec, "pre": pre}

    # 1. registration commit
    added = _commits_adding(root, rules_rel)
    if not added:
        checks.append(CheckResult(
            check_id="PREREG_RULES_COMMITTED", status="fail", lesson_ids=LESSON, severity="critical",
            message=f"{rules_rel} has never been committed; nothing is registered."))
        res_commits = [c for c in _commits_adding(root, pathspec)
                       if [f for f in c["files"] if f != rules_rel]]
        if res_commits:
            checks.append(CheckResult(
                check_id="PREREG_ORDER", status="fail", lesson_ids=LESSON, severity="critical",
                value=len(res_commits),
                message=f"results were committed ({res_commits[0]['commit'][:10]}) with no RULES commit."))
        return checks, details
    reg = added[0]
    details["rules_commit"] = reg["commit"]
    details["rules_commit_time"] = _dt.datetime.fromtimestamp(reg["time"]).astimezone().isoformat()
    checks.append(CheckResult(
        check_id="PREREG_RULES_COMMITTED", status="pass", lesson_ids=LESSON, severity="critical",
        value=reg["commit"][:10], message=f"{rules_rel} first committed in {reg['commit'][:10]}."))

    # 2. order: every commit adding results strictly descends from the registration commit
    violations = []
    res_commits = []
    for c in _commits_adding(root, pathspec):
        files = [f for f in c["files"] if f != rules_rel]
        if not files:
            continue
        res_commits.append({"commit": c["commit"][:10], "files": files[:10]})
        if not _is_strict_ancestor(root, reg["commit"], c["commit"]):
            violations.append(f"{c['commit'][:10]} adds {files[:3]} without descending from the RULES commit"
                              if c["commit"] != reg["commit"] else
                              f"{c['commit'][:10]} adds results in the same commit as the RULES")
    others = [f for f in _git(root, "ls-files", "--others", "-z", "--", pathspec).split("\0") if f]
    early = [f for f in others if f != rules_rel and (root / f).is_file()
             and int((root / f).stat().st_mtime) < reg["time"]]
    if early:
        violations.append(f"uncommitted result files older than the RULES commit: {early[:5]}")
    details["results_commits"] = res_commits[:20]
    checks.append(CheckResult(
        check_id="PREREG_ORDER", status="fail" if violations else "pass", lesson_ids=LESSON,
        severity="critical", value=len(violations), threshold="RULES commit strictly precedes every result",
        message="; ".join(violations) if violations else
        f"RULES commit precedes all {len(res_commits)} result commits."))

    # 3. RULES unchanged since registration, or every change adds a deviation entry
    reg_text = _git(root, "show", f"{reg['commit']}:{rules_rel}")
    try:
        reg_parsed = parse_rules(reg_text)
    except ValueError as exc:
        checks.append(CheckResult(check_id="PREREG_YAML", status="error", lesson_ids=LESSON,
                                  severity="critical", message=f"registered RULES: {exc}"))
        return checks, details
    later = [s for s in _git(root, "log", "--reverse", "--format=%H",
                             f"{reg['commit']}..HEAD", "--", rules_rel).split() if s]
    prev = reg_parsed
    bad_changes, reg_part_changed = [], []
    for sha in later:
        show = subprocess.run(["git", "-C", str(root), "show", f"{sha}:{rules_rel}"],
                              capture_output=True, text=True)
        if show.returncode != 0:
            bad_changes.append(f"{sha[:10]} deletes the RULES file")
            continue
        try:
            cur = parse_rules(show.stdout)
        except ValueError as exc:
            bad_changes.append(f"{sha[:10]} breaks the YAML blocks ({exc})")
            continue
        if cur["n_deviations"] <= prev["n_deviations"]:
            bad_changes.append(f"{sha[:10]} changes the RULES without a new deviation entry")
        if cur["registered_part"] != reg_parsed["registered_part"]:
            reg_part_changed.append(sha[:10])
        prev = cur
    details["later_rules_commits"] = [s[:10] for s in later]
    checks.append(CheckResult(
        check_id="PREREG_RULES_UNCHANGED", status="fail" if bad_changes else "pass", lesson_ids=LESSON,
        severity="critical", value=len(later),
        threshold="no change after registration unless listed under deviations",
        message="; ".join(bad_changes) if bad_changes else
        (f"{len(later)} later changes, each with a deviation entry." if later
         else "RULES unchanged since registration.")))
    if reg_part_changed:
        checks.append(CheckResult(
            check_id="PREREG_REGISTERED_PART_EDITED", status="warn", lesson_ids=LESSON, severity="major",
            value=len(reg_part_changed),
            message=(f"sections above the deviations log were edited after registration in "
                     f"{reg_part_changed}; the verifier must confirm each edit is a declared deviation "
                     "and label affected results post hoc if it was made after seeing a statistic.")))

    # 4. working copy equals HEAD
    dirty = subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", rules_rel],
                           capture_output=True).returncode != 0
    missing_wt = not rp.exists()
    checks.append(CheckResult(
        check_id="PREREG_WORKTREE_CLEAN", status="fail" if (dirty or missing_wt) else "pass",
        lesson_ids=LESSON, severity="critical",
        message=("the RULES file is missing from the working tree" if missing_wt else
                 "the working copy of the RULES file differs from HEAD (uncommitted edits)" if dirty
                 else "Working copy equals HEAD.")))

    # 5. parse the current RULES
    try:
        cur_text = rp.read_text() if rp.exists() else _git(root, "show", f"HEAD:{rules_rel}")
        parsed = parse_rules(cur_text)
    except ValueError as exc:
        checks.append(CheckResult(check_id="PREREG_YAML", status="error", lesson_ids=LESSON,
                                  severity="critical", message=str(exc)))
        return checks, details

    # 6. registered_at from the clock, not after the registering commit
    ra = reg_parsed["registered"].get("registered_at")
    if ra in (None, "", "null") or "<" in str(ra):
        checks.append(CheckResult(check_id="PREREG_REGISTERED_AT", status="warn", lesson_ids=LESSON,
                                  severity="minor", message="registered_at was not filled (run `prereg stamp` before committing)."))
    else:
        try:
            t = ra if isinstance(ra, _dt.datetime) else _dt.datetime.fromisoformat(str(ra))
            if t.tzinfo is None:
                t = t.astimezone()
            late = t.timestamp() > reg["time"] + registered_at_tolerance_s
            checks.append(CheckResult(
                check_id="PREREG_REGISTERED_AT", status="warn" if late else "pass", lesson_ids=LESSON,
                severity="minor", value=str(ra),
                message=(f"registered_at {ra} is later than the registering commit ({details['rules_commit_time']})"
                         if late else f"registered_at {ra}.")))
        except (TypeError, ValueError):
            checks.append(CheckResult(check_id="PREREG_REGISTERED_AT", status="warn", lesson_ids=LESSON,
                                      severity="minor", message=f"registered_at {ra!r} is not an ISO 8601 time."))

    # 7. registered outputs exist; every result file is registered or post hoc
    disk = _disk_files(root)
    result_files = sorted({f for f in _git(root, "ls-files", "-z", "--", pathspec).split("\0") if f}
                          | {f for f in others if (root / f).is_file()})
    result_files = [f for f in result_files if f != rules_rel and (root / f).is_file()]
    registered_files: set[str] = set()
    missing, stats_missing = [], []
    for entry in parsed["registered_outputs"]:
        path = entry if isinstance(entry, str) else (entry or {}).get("path")
        stat = None if isinstance(entry, str) else (entry or {}).get("statistic")
        hits = _resolve_entry(root, rules_dir_rel, str(path), disk) if path else []
        registered_files.update(hits)
        if path and not hits:
            missing.append(str(path))
        if stat:
            pool = hits if path else result_files
            if not any(_contains_statistic(root / f, str(stat)) for f in pool):
                stats_missing.append(str(stat))
    post_hoc: set[str] = set()
    for entry in parsed["post_hoc_outputs"]:
        path = entry if isinstance(entry, str) else (entry or {}).get("path")
        if path:
            post_hoc.update(_resolve_entry(root, rules_dir_rel, str(path), disk))
    unregistered = [f for f in result_files if f not in registered_files and f not in post_hoc]
    details.update(registered_files=sorted(registered_files), post_hoc_files=sorted(post_hoc),
                   result_files=result_files[:200], unregistered=unregistered[:200])
    if pre:
        checks.append(CheckResult(check_id="PREREG_OUTPUTS_EXIST", status="not_applicable",
                                  lesson_ids=LESSON, severity="critical",
                                  message="--pre: outputs are not expected yet."))
    else:
        msgs = ([f"registered outputs missing: {missing}"] if missing else []) + \
               ([f"registered statistics not found in any result file: {stats_missing}"] if stats_missing else [])
        checks.append(CheckResult(
            check_id="PREREG_OUTPUTS_EXIST", status="fail" if msgs else "pass", lesson_ids=LESSON,
            severity="critical", value=len(missing) + len(stats_missing),
            threshold="every registered output exists",
            message="; ".join(msgs) if msgs else
            f"All {len(parsed['registered_outputs'])} registered outputs exist."))
    checks.append(CheckResult(
        check_id="PREREG_RESULTS_REGISTERED", status="fail" if unregistered else "pass",
        lesson_ids=LESSON, severity="critical", value=len(unregistered),
        threshold="every result file registered or listed under post_hoc_outputs",
        message=(f"{len(unregistered)} result files are neither registered nor post hoc: {unregistered[:5]}"
                 if unregistered else f"All {len(result_files)} result files are registered or post hoc.")))
    return checks, details


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.prereg", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("template", help="write RULES.md from the template")
    t.add_argument("out_path")
    t.add_argument("--study", default="")
    t.add_argument("--question", default="")
    t.add_argument("--template", default=None)
    t.add_argument("--force", action="store_true")
    s = sub.add_parser("stamp", help="fill registered_at from the clock (before the registering commit)")
    s.add_argument("rules_path")
    c = sub.add_parser("check", help="git order, unchanged RULES, registered outputs")
    c.add_argument("repo")
    c.add_argument("rules_path")
    c.add_argument("results_glob")
    c.add_argument("--pre", action="store_true", help="before the analysis: skip output existence")
    args = ap.parse_args(argv)
    try:
        if args.command == "template":
            emit(write_template(args.out_path, args.study, args.question, args.template, args.force), EXIT_OK)
            return
        if args.command == "stamp":
            emit(stamp(args.rules_path), EXIT_OK)
            return
        checks, payload = check_prereg(args.repo, args.rules_path, args.results_glob, pre=args.pre)
    except Exception as exc:
        res = CheckResult(check_id=f"PREREG_{args.command.upper()}", status="error", lesson_ids=LESSON,
                          severity="critical", message=f"{type(exc).__name__}: {exc}")
        emit({"command": args.command, "checks": [res.to_dict()], "summary": summarize([res]),
              "verdict": verdict([res])}, EXIT_ERROR)
        return
    payload.update(checks=[c.to_dict() for c in checks], summary=summarize(checks), verdict=verdict(checks))
    emit(payload, _exit_code(checks))


if __name__ == "__main__":
    main(sys.argv[1:])
