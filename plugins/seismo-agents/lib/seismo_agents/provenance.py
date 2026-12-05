"""Provenance: run manifests, downstream products of a superseded input, licence scan.

Commands
  python -m seismo_agents.provenance manifest start  <run_dir> --stage s --agent a [--region r --study s]
  python -m seismo_agents.provenance manifest write  <run_dir> --stage s --agent a
        --inputs PATH[::ROLE[::LICENCE]] ... --outputs PATH[::ROLE] ...
        [--params JSON|@file] [--tools JSON|@file] [--region r --study s] [--started-at t]
        [--supersedes SHA_OR_PATH ...] [--notes text] [--code-repo dir]
  python -m seismo_agents.provenance manifest verify <run_dir>
  python -m seismo_agents.provenance downstream <superseded_file_or_sha> --runs-root <dir> [--out table.csv]
  python -m seismo_agents.provenance licence-scan (--git-index <repo> | --dir <path> | --archive <tar|zip>)
        [--patterns file] [--config region.yaml]

Lessons: L012 (record source, version, hash and licence of every input), L061 (list every product
built on a superseded input, with a rerun or keep decision), L118 (licence-restricted code such as
tomoDD never goes into git, a bundle or a deposit).

Relative input paths are resolved against the current directory, then the run directory; relative
output paths against the run directory first. Paths inside the run directory are stored relative to it, others as
absolute paths. A directory is hashed as a tree (sorted relative paths and file hashes).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd
import yaml

from seismo_agents import __version__
from seismo_agents._common import (EXIT_ERROR, EXIT_FAIL, EXIT_OK, CheckResult, exit_code_for, emit, git_commit,
                                   now_iso, sha256, summarize, verdict)

SCHEMA = "seismo-agents/manifest/1"
MANIFEST = "manifest.json"
DECISIONS = "decisions.csv"
VALID_DECISIONS = ("rerun", "keep")


_exit_code = exit_code_for


# ----------------------------------------------------------------------------- hashing
def hash_path(path: str | Path) -> tuple[str, dict[str, Any]]:
    """sha256 of a file, or a tree hash of a directory (sorted 'relpath\\0sha256\\n' lines)."""
    p = Path(path)
    if p.is_file():
        return sha256(p), {}
    if p.is_dir():
        lines = [f"{f.relative_to(p).as_posix()}\0{sha256(f)}\n"
                 for f in sorted(p.rglob("*")) if f.is_file()]
        return hashlib.sha256("".join(lines).encode()).hexdigest(), {"kind": "dir", "n_files": len(lines)}
    raise FileNotFoundError(f"no such file or directory: {p}")


def _resolve(path: str, run_dir: Path, prefer_run_dir: bool = False) -> Path:
    """Absolute path; relative paths are tried against cwd and the run dir (outputs: run dir first)."""
    p = Path(path)
    if p.is_absolute():
        return p
    bases = [run_dir, Path.cwd()] if prefer_run_dir else [Path.cwd(), run_dir]
    for b in bases:
        if (b / p).exists():
            return (b / p).resolve()
    return (bases[0] / p).resolve()


def _stored(p: Path, run_dir: Path) -> str:
    try:
        return p.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        return str(p.resolve())


def _split_spec(spec: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(spec, dict):
        return dict(spec)
    parts = str(spec).split("::")
    out: dict[str, Any] = {"path": parts[0]}
    if len(parts) > 1 and parts[1]:
        out["role"] = parts[1]
    if len(parts) > 2 and parts[2]:
        out["licence"] = parts[2]
    return out


def file_entry(spec: str | dict[str, Any], run_dir: Path, prefer_run_dir: bool = False) -> dict[str, Any]:
    e = _split_spec(spec)
    p = _resolve(str(e["path"]), run_dir, prefer_run_dir)
    digest, extra = hash_path(p)
    entry = {"path": _stored(p, run_dir), "sha256": digest, "role": e.get("role", "")}
    if "licence" in e:
        entry["licence"] = e["licence"]
    entry.update(extra)
    return entry


def _json_arg(value: str | None, default: Any) -> Any:
    if value in (None, ""):
        return default
    if value.startswith("@"):
        return json.loads(Path(value[1:]).read_text())
    return json.loads(value)


# ----------------------------------------------------------------------------- manifest
def _infer_ids(run_dir: Path) -> tuple[str | None, str | None]:
    """<runs_root>/<region_id>/<study_id>/<stage>: infer ids when the study dir is yyyymmdd-slug."""
    study = run_dir.resolve().parent
    if re.match(r"^\d{8}-", study.name):
        return study.parent.name, study.name
    return None, None


def _read_manifest(run_dir: Path) -> dict[str, Any] | None:
    f = run_dir / MANIFEST
    if f.exists():
        return json.loads(f.read_text())
    return None


def start_manifest(run_dir: str | Path, stage: str, agent: str, region: str | None = None,
                   study: str | None = None) -> dict[str, Any]:
    """Write a partial manifest holding started_at from the clock."""
    rd = Path(run_dir)
    rd.mkdir(parents=True, exist_ok=True)
    r0, s0 = _infer_ids(rd)
    m = {"schema": SCHEMA, "region_id": region or r0, "study_id": study or s0, "stage": stage,
         "agent": agent, "started_at": now_iso(), "finished_at": None, "code": {}, "tools": [],
         "inputs": [], "params": {}, "outputs": [], "supersedes": [], "notes": ""}
    (rd / MANIFEST).write_text(json.dumps(m, indent=2) + "\n")
    return m


def write_manifest(run_dir: str | Path, stage: str, agent: str,
                   inputs: Iterable[str | dict[str, Any]] = (),
                   outputs: Iterable[str | dict[str, Any]] = (),
                   params: dict[str, Any] | None = None, tools: list[dict[str, Any]] | None = None,
                   region: str | None = None, study: str | None = None,
                   started_at: str | None = None, supersedes: Iterable[str] = (), notes: str = "",
                   code_repo: str | Path | None = None) -> dict[str, Any]:
    """Write manifest.json (DESIGN 3.2) with sha256 of every input, output and tool binary."""
    rd = Path(run_dir)
    rd.mkdir(parents=True, exist_ok=True)
    old = _read_manifest(rd) or {}
    r0, s0 = _infer_ids(rd)
    repo = Path(code_repo) if code_repo else Path.cwd()
    top = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    code = {"repo": top.stdout.strip() if top.returncode == 0 else None, **git_commit(repo),
            "plugin_version": __version__,
            "plugin_commit": git_commit(Path(__file__).resolve().parent)["commit"]}
    tool_entries = []
    for t in tools or []:
        t = dict(t)
        if t.get("path") and not t.get("sha256") and Path(t["path"]).is_file():
            t["sha256"] = sha256(t["path"])
        tool_entries.append(t)
    sup = []
    for s in supersedes:
        sup.append(sha256(s) if Path(s).is_file() else s)
    m = {
        "schema": SCHEMA,
        "region_id": region or old.get("region_id") or r0,
        "study_id": study or old.get("study_id") or s0,
        "stage": stage, "agent": agent,
        "started_at": started_at or old.get("started_at"),
        "finished_at": now_iso(),
        "code": code, "tools": tool_entries,
        "inputs": [file_entry(i, rd) for i in inputs],
        "params": params or {},
        "outputs": [file_entry(o, rd, prefer_run_dir=True) for o in outputs],
        "supersedes": sup, "notes": notes,
    }
    (rd / MANIFEST).write_text(json.dumps(m, indent=2) + "\n")
    return m


def verify_manifest(run_dir: str | Path) -> tuple[list[CheckResult], dict[str, Any]]:
    """Recompute every hash; fail on a mismatch or a missing input/output."""
    rd = Path(run_dir)
    m = _read_manifest(rd)
    if m is None:
        return [CheckResult(check_id="PROVENANCE_MANIFEST", status="fail", lesson_ids=["L012"],
                            severity="critical", message=f"no {MANIFEST} in {rd}")], {}
    required = ("schema", "stage", "agent", "code", "inputs", "outputs", "finished_at")
    missing_keys = [k for k in required if k not in m]
    problems, warns, rows = [], [], []
    for kind in ("inputs", "outputs", "tools"):
        for e in m.get(kind, []) or []:
            if not e.get("path") or not e.get("sha256"):
                if kind != "tools":
                    problems.append(f"{kind} entry without path or sha256: {e}")
                continue
            p = Path(e["path"]) if os.path.isabs(e["path"]) else rd / e["path"]
            if not p.exists():
                (warns if kind == "tools" else problems).append(f"{kind[:-1]} missing: {e['path']}")
                rows.append({"kind": kind, "path": e["path"], "status": "missing"})
                continue
            digest, _ = hash_path(p)
            ok = digest == e["sha256"]
            rows.append({"kind": kind, "path": e["path"], "status": "ok" if ok else "mismatch"})
            if not ok:
                problems.append(f"{kind[:-1]} changed since the manifest: {e['path']}")
    if missing_keys:
        problems.append(f"manifest lacks keys {missing_keys}")
    if m.get("schema") not in (None, SCHEMA) and not missing_keys:
        warns.append(f"unexpected schema {m.get('schema')!r}")
    if not m.get("started_at"):
        warns.append("started_at is empty (use `manifest start` when the stage begins)")
    status = "fail" if problems else ("warn" if warns else "pass")
    n_ok = sum(r["status"] == "ok" for r in rows)
    res = CheckResult(check_id="PROVENANCE_MANIFEST", status=status, lesson_ids=["L012"],
                      severity="critical", value=len(problems),
                      threshold="every recorded file exists with the recorded sha256",
                      message="; ".join(problems + warns) if (problems or warns)
                      else f"All {n_ok} recorded files match their sha256.",
                      evidence=[str(rd / MANIFEST)])
    return [res], {"files": rows}


# ----------------------------------------------------------------------------- downstream (L061)
def scan_manifests(runs_root: str | Path) -> tuple[list[tuple[Path, dict[str, Any]]], list[str]]:
    found, unreadable = [], []
    for f in sorted(Path(runs_root).rglob(MANIFEST)):
        try:
            found.append((f.parent, json.loads(f.read_text())))
        except (OSError, json.JSONDecodeError) as exc:
            unreadable.append(f"{f}: {exc}")
    return found, unreadable


def _abs(path: str, run_dir: Path) -> Path:
    return Path(path) if os.path.isabs(path) else (run_dir / path)


def _find_decision(out_abs: Path, run_dir: Path, digest: str,
                   decisions_name: str = DECISIONS) -> dict[str, Any] | None:
    for d in dict.fromkeys([out_abs.parent, run_dir]):
        f = d / decisions_name
        if not f.is_file():
            continue
        try:
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError):
            return {"file": str(f), "decision": "", "reason": "", "error": "unreadable decisions file"}
        if not {"product", "decision", "reason"} <= set(df.columns):
            return {"file": str(f), "decision": "", "reason": "",
                    "error": "decisions file needs columns product, decision, reason"}
        names = {out_abs.name, str(out_abs), digest, "*"}
        for base in (d, run_dir):
            try:
                names.add(out_abs.relative_to(base).as_posix())
            except ValueError:
                pass
        for _, row in df.iterrows():
            if row["product"].strip() in names:
                return {"file": str(f), "decision": row["decision"].strip(),
                        "reason": row["reason"].strip()}
    return None


def downstream(target: str, runs_root: str | Path, decisions_name: str = DECISIONS,
               ) -> tuple[list[dict[str, Any]], list[CheckResult], dict[str, Any]]:
    """Products whose inputs include `target` (a file or a sha256), directly or transitively."""
    if Path(target).is_file():
        target_sha, target_desc = hash_path(target)[0], str(target)
    else:
        target_sha, target_desc = target.strip().lower(), "sha256"
        if not re.fullmatch(r"[0-9a-f]{7,64}", target_sha):
            raise ValueError(f"{target!r} is neither an existing file nor a sha256 (prefix of 7+ hex)")
    manifests, unreadable = scan_manifests(runs_root)

    def matches(digest: str | None, wanted: str) -> bool:
        if not digest:
            return False
        return digest == wanted or (len(wanted) < 64 and digest.startswith(wanted))

    depth = {target_sha: 0}
    queue = [target_sha]
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    while queue:
        cur = queue.pop(0)
        for rd, m in manifests:
            via = [i for i in m.get("inputs", []) or [] if matches(i.get("sha256"), cur)]
            if not via:
                continue
            outs = m.get("outputs", []) or []
            if not outs:
                outs = [{"path": str(rd), "sha256": "", "role": "(run without listed outputs)"}]
            for o in outs:
                key = (str(rd), str(o.get("path")))
                if key in seen:
                    continue
                seen.add(key)
                out_abs = _abs(str(o.get("path")), rd)
                dec = _find_decision(out_abs, rd, o.get("sha256", ""), decisions_name)
                ok = bool(dec and not dec.get("error") and dec["decision"].lower() in VALID_DECISIONS
                          and dec["reason"])
                rows.append({"product": str(out_abs), "sha256": o.get("sha256", ""),
                             "role": o.get("role", ""), "run_dir": str(rd), "stage": m.get("stage"),
                             "study_id": m.get("study_id"), "depth": depth[cur] + 1,
                             "via_input": via[0].get("path"),
                             "decision": dec["decision"] if dec else "",
                             "reason": dec["reason"] if dec else "",
                             "decision_file": dec["file"] if dec else "",
                             "decision_ok": ok,
                             "decision_problem": (None if ok else dec.get("error") if dec and dec.get("error")
                                                  else "no decisions.csv row" if not dec
                                                  else f"decision must be one of {VALID_DECISIONS} with a reason")})
                s = o.get("sha256")
                if s and s not in depth:
                    depth[s] = depth[cur] + 1
                    queue.append(s)
    lacking = [r for r in rows if not r["decision_ok"]]
    checks = [CheckResult(
        check_id="PROVENANCE_DOWNSTREAM", status="fail" if lacking else "pass", lesson_ids=["L061"],
        severity="critical", value=len(lacking),
        threshold=f"every dependant product has a {decisions_name} row (product, decision in {VALID_DECISIONS}, reason)",
        message=(f"{len(lacking)} of {len(rows)} products built on the superseded input lack a rerun/keep "
                 f"decision, e.g. {[r['product'] for r in lacking[:3]]}" if lacking else
                 f"{len(rows)} dependant products, each with a decision." if rows else
                 "No product lists the superseded input."))]
    if unreadable:
        checks.append(CheckResult(check_id="PROVENANCE_MANIFESTS_READABLE", status="error",
                                  lesson_ids=["L061"], severity="critical", value=len(unreadable),
                                  message=f"unreadable manifests (dependants may be missed): {unreadable[:5]}"))
    details = {"command": "downstream", "target": target_desc, "target_sha256": target_sha,
               "runs_root": str(runs_root), "n_manifests": len(manifests), "n_products": len(rows)}
    return rows, checks, details


# ----------------------------------------------------------------------------- licence-scan (L118)
DEFAULT_RESTRICTED = [
    "tomoDD*.f", "tomoDD*.f77", "tomoDD*.f90", "tomoDD*.for", "tomoDD*.inc", "tomoDD*.c", "tomoDD*.h",
    "tomoFDD*.f", "tomoFDD*.f90", "tomoFDD*.inc", "tomoFDD*.c", "tomoFDD*.h",
    "PATCH_*tomoDD*.diff", "PATCH_*tomoDD*.patch", "PATCH_*tomoFDD*.diff",
    "tomoDD", "tomoDD-SE", "tomoDD2", "tomoFDD", "tomoDD.exe", "tomoDD-SE.exe", "tomoFDD.exe",
]
DEFAULT_ALLOWED = ["ph2dt", "ph2dt.exe", "ph2dt*.f", "ph2dt*.c", "ph2dt*.inc", "ph2dt*.h"]
DEFAULT_HEADER = [r"tomo-?F?DD"]
SOURCE_EXT = {".f", ".f77", ".f90", ".f95", ".for", ".inc", ".c", ".h", ".diff", ".patch"}
SIBLING_NAMES = {"makefile", "gnumakefile"}
MAX_HEADER_BYTES = 1 << 20
HEADER_LINES = 50


def load_patterns(patterns_file: str | Path | None = None, config: str | Path | None = None,
                  ) -> dict[str, list[str]]:
    """Restricted name globs, allowed globs and header regexes (defaults + file + region config).

    Patterns file: one entry per line; '#' comments; '!glob' allows; 're:REGEX' adds a header
    signature; anything else is a restricted name glob (matched on the base name, or on the
    whole path when it contains '/'), case-insensitive.
    """
    pats = {"restricted": list(DEFAULT_RESTRICTED), "allowed": list(DEFAULT_ALLOWED),
            "header": list(DEFAULT_HEADER)}
    if patterns_file:
        for line in Path(patterns_file).read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("!"):
                pats["allowed"].append(s[1:].strip())
            elif s.startswith("re:"):
                pats["header"].append(s[3:].strip())
            else:
                pats["restricted"].append(s)
    if config:
        cfg = yaml.safe_load(Path(config).read_text()) or {}
        for t in cfg.get("tools", []) or []:
            if isinstance(t, dict):
                pats["restricted"].extend(str(p) for p in t.get("restricted_patterns", []) or [])
    return pats


def _match(path: str, globs: list[str]) -> str | None:
    low = path.replace("\\", "/").lower()
    base = low.rsplit("/", 1)[-1]
    for g in globs:
        gl = g.lower()
        if fnmatch.fnmatchcase(low if "/" in gl else base, gl):
            return g
    return None


def _header_hit(head: bytes, regexes: list[re.Pattern[str]]) -> str | None:
    if b"\0" in head[:8192]:
        return None                      # binary: names only
    text = "\n".join(head.decode("latin-1").splitlines()[:HEADER_LINES])
    for rx in regexes:
        if rx.search(text):
            return rx.pattern
    return None


def scan_entries(entries: Iterable[tuple[str, int, Any]], pats: dict[str, list[str]],
                 ) -> tuple[list[dict[str, str]], int]:
    """entries: (path, size, reader) where reader() returns the first bytes of a file."""
    regexes = [re.compile(r, re.I) for r in pats["header"]]
    hits: list[dict[str, str]] = []
    restricted_dirs: set[str] = set()
    candidates: list[str] = []
    n = 0
    for path, size, reader in entries:
        n += 1
        if _match(path, pats["allowed"]):
            continue
        g = _match(path, pats["restricted"])
        ext = os.path.splitext(path)[1].lower()
        if g:
            hits.append({"path": path, "reason": "name", "pattern": g})
            if ext in SOURCE_EXT:
                restricted_dirs.add(os.path.dirname(path))
            continue
        if ext in SOURCE_EXT or os.path.basename(path).lower() in SIBLING_NAMES:
            candidates.append(path)
        if ext in SOURCE_EXT and size is not None and size < MAX_HEADER_BYTES:
            head = reader()
            if head is not None:
                rx = _header_hit(head, regexes)
                if rx:
                    hits.append({"path": path, "reason": "header", "pattern": rx})
                    restricted_dirs.add(os.path.dirname(path))
    hit_paths = {h["path"] for h in hits}
    for path in candidates:
        if path not in hit_paths and os.path.dirname(path) in restricted_dirs:
            hits.append({"path": path, "reason": "same directory as restricted source", "pattern": ""})
    return hits, n


def _dir_entries(root: str | Path) -> Iterator[tuple[str, int, Any]]:
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            size = p.stat().st_size
            yield rel, size, (lambda p=p: p.open("rb").read(MAX_HEADER_BYTES))


def _archive_entries(path: str | Path) -> Iterator[tuple[str, int, Any]]:
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                yield info.filename, info.file_size, (lambda i=info: z.read(i)[:MAX_HEADER_BYTES])
        return
    with tarfile.open(path, "r:*") as t:
        for m in t:
            if not m.isfile():
                continue
            def reader(m: tarfile.TarInfo = m) -> bytes | None:
                f = t.extractfile(m)
                return f.read(MAX_HEADER_BYTES) if f else None
            yield m.name, m.size, reader


def _git_index_entries(repo: str | Path) -> list[tuple[str, int, Any]]:
    """Index entries (what would be committed), with blob contents read from the index."""
    out = subprocess.run(["git", "-C", str(repo), "ls-files", "-s", "-z"], capture_output=True, check=True).stdout
    items, special = [], []
    for rec in out.split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, oid, _stage = meta.split()
        if mode in (b"100644", b"100755"):
            items.append((path.decode("utf-8", "replace"), oid.decode()))
        else:                              # symlinks and submodules: names only
            special.append((path.decode("utf-8", "replace"), None, lambda: None))
    if not items:
        return special
    chk = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch-check"],
                         input="".join(f"{o}\n" for _, o in items).encode(), capture_output=True,
                         check=True).stdout.decode().splitlines()
    sizes = {}
    for line in chk:
        parts = line.split()
        if len(parts) == 3:
            sizes[parts[0]] = int(parts[2])
    want = [o for p, o in items if os.path.splitext(p)[1].lower() in SOURCE_EXT
            and sizes.get(o, MAX_HEADER_BYTES) < MAX_HEADER_BYTES]
    blobs: dict[str, bytes] = {}
    if want:
        raw = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch"],
                             input="".join(f"{o}\n" for o in dict.fromkeys(want)).encode(),
                             capture_output=True, check=True).stdout
        buf = io.BytesIO(raw)
        while True:
            header = buf.readline()
            if not header:
                break
            oid, _typ, size = header.split()
            blobs[oid.decode()] = buf.read(int(size))
            buf.read(1)
    return [(p, sizes.get(o), (lambda o=o: blobs.get(o))) for p, o in items] + special


def licence_scan(git_index: str | Path | None = None, directory: str | Path | None = None,
                 archive: str | Path | None = None, patterns_file: str | Path | None = None,
                 config: str | Path | None = None) -> tuple[list[CheckResult], dict[str, Any]]:
    pats = load_patterns(patterns_file, config)
    if sum(x is not None for x in (git_index, directory, archive)) != 1:
        raise ValueError("give exactly one of --git-index, --dir, --archive")
    if git_index is not None:
        mode, target = "git-index", str(git_index)
        entries: Iterable[tuple[str, int, Any]] = _git_index_entries(git_index)
    elif directory is not None:
        mode, target = "dir", str(directory)
        if not Path(directory).is_dir():
            raise FileNotFoundError(f"no such directory: {directory}")
        entries = _dir_entries(directory)
    else:
        mode, target = "archive", str(archive)
        if not Path(archive).is_file():
            raise FileNotFoundError(f"no such archive: {archive}")
        entries = _archive_entries(archive)
    hits, n = scan_entries(entries, pats)
    res = CheckResult(
        check_id="LICENCE_SCAN", status="fail" if hits else "pass", lesson_ids=["L118"],
        severity="critical", value=len(hits), threshold="0 licence-restricted files",
        message=(f"{len(hits)} licence-restricted files in the {mode} ({target}); remove them before "
                 f"committing or bundling: {[h['path'] for h in hits[:10]]}" if hits
                 else f"No licence-restricted files among {n} scanned."),
        evidence=[h["path"] for h in hits[:50]])
    return [res], {"command": "licence-scan", "mode": mode, "target": target, "n_scanned": n,
                   "hits": hits, "n_patterns": {k: len(v) for k, v in pats.items()}}


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.provenance", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    m = sub.add_parser("manifest", help="start, write or verify manifest.json")
    msub = m.add_subparsers(dest="action", required=True)
    for name in ("start", "write"):
        w = msub.add_parser(name)
        w.add_argument("run_dir")
        w.add_argument("--stage", required=True)
        w.add_argument("--agent", required=True)
        w.add_argument("--region", default=None)
        w.add_argument("--study", default=None)
        if name == "write":
            w.add_argument("--inputs", nargs="*", default=[], help="PATH[::ROLE[::LICENCE]]")
            w.add_argument("--outputs", nargs="*", default=[], help="PATH[::ROLE]")
            w.add_argument("--params", default=None, help="JSON object or @file.json")
            w.add_argument("--tools", default=None, help="JSON list or @file.json")
            w.add_argument("--started-at", default=None)
            w.add_argument("--supersedes", nargs="*", default=[])
            w.add_argument("--notes", default="")
            w.add_argument("--code-repo", default=None)
    v = msub.add_parser("verify")
    v.add_argument("run_dir")
    d = sub.add_parser("downstream", help="products built on a superseded input")
    d.add_argument("target", help="superseded file or its sha256")
    d.add_argument("--runs-root", required=True)
    d.add_argument("--out", default=None, help="write the table as CSV")
    d.add_argument("--decisions-name", default=DECISIONS)
    s = sub.add_parser("licence-scan", help="refuse licence-restricted files")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--git-index", default=None)
    g.add_argument("--dir", default=None)
    g.add_argument("--archive", default=None)
    s.add_argument("--patterns", default=None)
    s.add_argument("--config", default=None, help="region config: tools[].restricted_patterns")
    args = ap.parse_args(argv)

    label = args.command if args.command != "manifest" else f"manifest_{args.action}"
    try:
        if args.command == "manifest" and args.action == "start":
            man = start_manifest(args.run_dir, args.stage, args.agent, args.region, args.study)
            emit({"command": "manifest start", "manifest": str(Path(args.run_dir) / MANIFEST),
                  "started_at": man["started_at"]}, EXIT_OK)
            return
        if args.command == "manifest" and args.action == "write":
            man = write_manifest(args.run_dir, args.stage, args.agent, args.inputs, args.outputs,
                                 _json_arg(args.params, {}), _json_arg(args.tools, []), args.region,
                                 args.study, args.started_at, args.supersedes, args.notes, args.code_repo)
            emit({"command": "manifest write", "manifest": str(Path(args.run_dir) / MANIFEST),
                  "n_inputs": len(man["inputs"]), "n_outputs": len(man["outputs"]),
                  "code": man["code"], "started_at": man["started_at"],
                  "finished_at": man["finished_at"]}, EXIT_OK)
            return
        if args.command == "manifest":
            checks, payload = verify_manifest(args.run_dir)
            payload = {"command": "manifest verify", "run_dir": args.run_dir, **payload}
        elif args.command == "downstream":
            rows, checks, payload = downstream(args.target, args.runs_root, args.decisions_name)
            payload["products"] = rows
            if args.out:
                cols = ["product", "sha256", "run_dir", "stage", "depth", "via_input", "decision", "reason"]
                pd.DataFrame(rows, columns=cols).to_csv(args.out, index=False)
                payload["table"] = args.out
        else:
            checks, payload = licence_scan(args.git_index, args.dir, args.archive, args.patterns, args.config)
    except Exception as exc:
        res = CheckResult(check_id=f"PROVENANCE_{label.upper().replace('-', '_')}", status="error",
                          severity="critical", message=f"{type(exc).__name__}: {exc}")
        emit({"command": label, "checks": [res.to_dict()], "summary": summarize([res]),
              "verdict": verdict([res])}, EXIT_ERROR)
        return
    payload.update(checks=[c.to_dict() for c in checks], summary=summarize(checks), verdict=verdict(checks))
    emit(payload, _exit_code(checks))


if __name__ == "__main__":
    main(sys.argv[1:])
