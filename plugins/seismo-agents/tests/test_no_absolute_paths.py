"""No machine path or personal identifier in the plugin's files; paths come from the site config.

The repository is public. Every file git would publish (tracked, or untracked and not ignored) is
scanned, plus the repository's marketplace file and the attributes of every NetCDF file: no lab
disk, home folder, session folder, mount root, e-mail address (example domains aside), workflow run
id, Claude Code session id written next to the word session or stream, or absolute default inside
${VAR:-...}. Identities of the machine running the tests (user name, host name, unix group names,
names of this repository's other work trees, the Claude Code session ids under the local Claude
configuration folder, and every absolute path the user's site config holds) are checked at run
time, so this public file does not have to name them. Private patterns (a collaborator's labels,
private record ids) live outside git: SEISMO_LEAK_PATTERNS, from the environment or the site config
(several files joined by ':'); without it that test skips and says so.

The structural tests check that region files hold portable paths only, that the committed site
template holds placeholders only, and that a missing site config stops the tools with an error that
names the variable and the site file (never a pass, a skip or a lab default).
"""
from __future__ import annotations

import getpass
import grp
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

PLUGIN = Path(__file__).resolve().parents[1]
LIB = PLUGIN / "lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

from seismo_agents import site as S  # noqa: E402

SELF = "tests/test_no_absolute_paths.py"
_HEX8 = r"(?<![0-9A-Za-z])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{8}(?![0-9A-Za-z])"
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
URL = re.compile(r"\b(?:https?|ftp|s3|gs)://[^\s\"'<>`)\]]+")
PUBLIC = {
    "lab disk": r"(?<![\w./-])/wd\d+\b",
    "home folder": r"(?<![\w./-])/(?:home|Users)/(?!<)[\w.-]+",
    "session folder": r"/tmp/claude-|\.claude/(?:projects|todos|shell-snapshots)\b",
    "mount root": r"(?<![\w./-])/(?:mnt|gscratch|scratch|net|nfs|media|srv|storage|gpfs|mmfs1|auto|data|projects|lustre)/[\w.-]+",
    "another user's home": r"(?<![\w$/])~[a-z][\w-]*/",
    "home-relative path": r"(?<![\w$])~/(?=[\w-])",          # ~/project, ~/data; generic dot-folders allowed
    "e-mail address": r"[A-Za-z0-9._%+-]+@(?!example\.(?:org|com|net|invalid)\b)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b",
    "workflow run id": r"\bwf_[0-9a-f]{8}\b",
    # an 8-hex token (letters and digits) written near the word session or stream: a Claude Code session id
    "session id": (r"(?i)\b(?:sessions?|streams?)\b[^\n.;]{0,60}?" + _HEX8 + r"|" + _HEX8 + r"[^\n.;]{0,25}?\bsessions?\b"),
    "absolute default": r"\$\{[A-Za-z_][A-Za-z0-9_]*:-/",
}
PUBLIC_RE = {k: re.compile(v) for k, v in PUBLIC.items()}
PATH_KINDS = ("lab disk", "home folder", "session folder", "mount root")
# (file, regex searched in the line of the match, or None for the whole file, reason)
ALLOW = [
    (SELF, None, "this file holds the patterns"),
    ("tests/test_region.py", r"\$\{SA_TOY_UNSET:-/opt/toy/approvals\}", "toy default of a unit test, not a machine path"),
]
GENERIC_USERS = {"root", "runner", "user", "users", "admin", "ubuntu", "vscode", "jovyan", "claude", "test", "build",
                 "docker", "node", "circleci", "travis", "ec2-user", "debian", "pi", "home", "data"}
GENERIC_GROUPS = GENERIC_USERS | {"wheel", "staff", "adm", "sudo", "everyone", "admin", "lpadmin", "plugdev", "dialout",
                                  "cdrom", "audio", "video", "netdev", "systemd-journal", "docker", "podman", "libvirt",
                                  "kvm", "render", "input", "games", "nogroup", "nobody", "_developer", "com.apple.access_ssh"}


# ------------------------------------------------------------------------------ file set
def _files() -> list[str]:
    """Paths (relative to the plugin) git would publish: tracked plus untracked-not-ignored."""
    try:
        p = subprocess.run(["git", "-C", str(PLUGIN), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, timeout=60)
        if p.returncode == 0:
            names = sorted({n for n in p.stdout.decode().split("\0") if n})
            return [n for n in names if (PLUGIN / n).is_file()]
    except (OSError, subprocess.SubprocessError):
        pass
    skip = {".pixi", "__pycache__", ".pytest_cache", "results", ".git"}
    out = []
    for root, dirs, files in os.walk(PLUGIN):
        dirs[:] = [d for d in dirs if d not in skip]
        out += [str(Path(root, f).relative_to(PLUGIN)) for f in files]
    return sorted(out)


# Published with the plugin from the repository root (the marketplace that installs it).
EXTRA = [rel for rel in ("../../.claude-plugin/marketplace.json",) if (PLUGIN / rel).is_file()]
FILES = _files() + EXTRA


def _nc_attributes(path: Path) -> str:
    """Global and variable attributes of a NetCDF file as text (they may be compressed in the bytes)."""
    try:
        import xarray as xr
        with xr.open_dataset(path, decode_cf=False, decode_times=False) as ds:
            parts = [f"{k}: {v}" for k, v in ds.attrs.items()]
            for name, var in ds.variables.items():
                parts += [f"{name}.{k}: {v}" for k, v in var.attrs.items()]
        return "\n".join(parts)
    except Exception:  # noqa: BLE001 - no reader here: the raw bytes are still scanned
        return ""


def _text(rel: str) -> tuple[str, bool]:
    b = (PLUGIN / rel).read_bytes()
    binary = b"\0" in b[:8192]
    t = b.decode("utf-8", errors="replace")
    if rel.endswith(".nc"):
        t += "\n" + _nc_attributes(PLUGIN / rel)
    return t, binary


def _blank_urls(t: str) -> str:
    return URL.sub(lambda m: " " * len(m.group(0)), t)


def _allowed(rel: str, line: str) -> bool:
    return any(f == rel and (rx is None or re.search(rx, line)) for f, rx, _ in ALLOW)


def _line(t: str, pos: int) -> int:
    return t.count("\n", 0, pos) + 1


def _scan(patterns: dict[str, re.Pattern], kinds_for_binary=PATH_KINDS) -> list[str]:
    hits = []
    for rel in FILES:
        t, binary = _text(rel)
        t = _blank_urls(t)
        for kind, rx in patterns.items():
            if binary and kind not in kinds_for_binary and not rel.endswith(".nc"):
                continue
            for m in rx.finditer(t):
                a, b = t.rfind("\n", 0, m.start()) + 1, t.find("\n", m.end())
                if not _allowed(rel, t[a:b if b >= 0 else len(t)]):
                    hits.append(f"{rel}:{_line(t, m.start())}: {kind}: {m.group(0)!r}")
    return hits


def test_file_set_is_not_empty():
    assert len(FILES) > 100 and "regions/cascadia.yaml" in FILES and "site.env.example" in FILES
    assert any(f.endswith(".nc") for f in FILES)


def test_public_patterns_catch_planted_leaks():
    s = "/"   # samples are assembled here so that scanners reading this file see no path-like text
    planted = {
        "lab disk": "data under " + s + "wd7" + s + "someone_data" + s + "x",
        "home folder": "see " + s + "home" + s + "someone" + s + "project",
        "session folder": s + "tmp" + s + "claude" + "-1234" + s + "s",
        "mount root": s + "lustre" + s + "proj" + s + "x",
        "e-mail address": "write to someone" + "@" + "university.edu",
        "workflow run id": "workflow wf" + "_0a1b2c3d",
        "session id": "the stream 'v62' (" + "0a1b2c3d" + ", 2 tool calls)",
        "absolute default": "${SOME_ROOT:-" + s + "opt" + s + "lab}",
    }
    for kind, text in planted.items():
        assert PUBLIC_RE[kind].search(text), kind
    assert PUBLIC_RE["session id"].search("9f8e7d6c" + " session")
    for ok in ("commit e1eabce5 of the plugin", "session start hook", "2026-12-07 session", "/path/to/data",
               "someone@example.org", "${SEISMO_DATA_ROOT}/catalog.csv"):
        assert not any(rx.search(ok) for rx in PUBLIC_RE.values()), ok


def test_no_machine_paths_or_identifiers():
    hits = _scan(PUBLIC_RE)
    assert not hits, "machine paths or identifiers in published files:\n" + "\n".join(hits[:50])


def _identity_patterns() -> dict[str, re.Pattern]:
    """The running machine's own identity and site paths, never written in this file."""
    pats: dict[str, re.Pattern] = {}
    user = getpass.getuser()
    if len(user) >= 4 and user.lower() not in GENERIC_USERS:
        pats["user name"] = re.compile(rf"(?i)(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])")
    fqdn, short = socket.getfqdn(), socket.gethostname().split(".")[0]
    if "." in fqdn and not fqdn.startswith("localhost"):
        pats["host name"] = re.compile(re.escape(fqdn), re.I)
        dom = fqdn.split(".", 1)[1]
        if dom.count(".") >= 2:
            pats["host domain"] = re.compile(re.escape(dom), re.I)
    if len(short) >= 6 and short.lower() not in ("localhost", "codespaces") and re.search(r"[\d-]", short):
        pats["short host name"] = re.compile(rf"(?<![\w-]){re.escape(short)}(?![\w-])", re.I)
    groups = set()
    try:
        groups = {grp.getgrgid(g).gr_name for g in os.getgroups()} | {grp.getgrgid(os.getgid()).gr_name}
    except (KeyError, OSError):
        pass
    for g in sorted(groups):
        if len(g) >= 4 and g.lower() not in GENERIC_GROUPS and not g.startswith("jupyter"):
            pats[f"unix group {g[:2]}..."] = re.compile(rf"(?<![\w-]){re.escape(g)}(?![\w-])")
    for name in _worktree_names():
        pats[f"work tree {name[:3]}..."] = re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")
    try:
        site = S.Site()
        for key in site.raw:
            try:
                v = site.get(key)
            except S.SiteConfigError:
                continue
            if v and v.startswith("/") and v.count("/") >= 2 and not v.startswith(S.PLACEHOLDER_PREFIX):
                pats[f"site value {key}"] = re.compile(re.escape(v.rstrip("/")))
    except S.SiteConfigError:
        pass
    return pats


def _worktree_names() -> list[str]:
    """Folder names of this repository's other work trees (private names; the repository's own is public)."""
    try:
        p = subprocess.run(["git", "-C", str(PLUGIN), "worktree", "list", "--porcelain"], capture_output=True,
                           text=True, timeout=30)
        top = subprocess.run(["git", "-C", str(PLUGIN), "rev-parse", "--show-toplevel"], capture_output=True,
                             text=True, timeout=30).stdout.strip()
        main = subprocess.run(["git", "-C", str(PLUGIN), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return []
    public = {Path(main).parent.name, "seismo-agents", "cascadia_obs_ensemble"}
    names = {Path(l.split(" ", 1)[1]).name for l in p.stdout.splitlines() if l.startswith("worktree ")}
    names.add(Path(top).name) if top else None
    return sorted(n for n in names if len(n) >= 6 and re.search(r"[_-]", n) and n not in public)


def _session_ids() -> set[str]:
    """8-hex prefixes of the Claude Code sessions recorded on this machine (transcript names)."""
    base = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    out: set[str] = set()
    for sub in ("projects", "todos", "session-env", "file-history"):
        d = base / sub
        if not d.is_dir():
            continue
        for e in d.iterdir():
            out |= {u[:8] for u in _UUID.findall(e.name)}
            if e.is_dir():
                try:
                    out |= {u[:8] for c in e.iterdir() for u in _UUID.findall(c.name)}
                except OSError:
                    pass
    return out


def test_no_session_ids_of_this_machine():
    ids = _session_ids()
    if not ids:
        pytest.skip("no Claude Code sessions recorded on this machine: session ids not checked")
    rx = re.compile(r"(?<![0-9A-Za-z])(?:" + "|".join(sorted(ids)) + r")(?![0-9A-Za-z])")
    hits = _scan({"session id": rx}, kinds_for_binary=("session id",))
    assert not hits, "Claude Code session ids in published files:\n" + "\n".join(hits[:50])


def test_no_identity_of_this_machine():
    pats = _identity_patterns()
    hits = _scan(pats, kinds_for_binary=tuple(pats))
    assert not hits, "identities of this machine in published files:\n" + "\n".join(hits[:50])


def _private_pattern_files() -> list[Path]:
    v = os.environ.get("SEISMO_LEAK_PATTERNS")
    if not v:
        try:
            v = S.Site().get("SEISMO_LEAK_PATTERNS")
        except S.SiteConfigError:
            v = None
    return [Path(f) for f in (v or "").split(os.pathsep) if f and Path(f).is_file()]


def test_no_private_patterns():
    files = _private_pattern_files()
    if not files:
        pytest.skip("SEISMO_LEAK_PATTERNS not set (environment or site config): private patterns not checked")
    pats = {}
    for f in files:
        for i, l in enumerate(f.read_text().splitlines(), 1):
            if l.strip() and not l.lstrip().startswith("#"):
                pats[f"private pattern {f.name}:{i}"] = re.compile(l.strip())
    hits = [h for h in _scan(pats, kinds_for_binary=()) if not h.startswith(SELF)]
    # the message names file and pattern number only, never the pattern itself
    assert not hits, "private patterns in published files:\n" + "\n".join(h.rsplit(": ", 1)[0] for h in hits[:50])


def test_allowlist_entries_still_needed():
    for f, rx, why in ALLOW:
        assert why and (PLUGIN / f).is_file(), f
        if rx is not None:
            assert re.search(rx, (PLUGIN / f).read_text()), f"allowlist entry no longer matches: {f} {rx}"


# ------------------------------------------------------------------------------ structure
def _path_values(obj, loc=""):
    from seismo_agents.region import PATH_KEYS, PATH_LIST_KEYS
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{loc}/{k}" if loc else str(k)
            if k in PATH_KEYS and isinstance(v, str):
                yield here, v
            elif k in PATH_LIST_KEYS and isinstance(v, list):
                yield from ((f"{here}/{i}", p) for i, p in enumerate(v) if isinstance(p, str))
            else:
                yield from _path_values(v, here)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _path_values(v, f"{loc}/{i}")


def _portable(v: str) -> bool:
    from seismo_agents.region import is_placeholder
    v = v.strip()
    return (not v or is_placeholder(v) or "://" in v or v.startswith(("${SEISMO_", "~/.seismo-agents"))
            or not v.startswith(("/", "~", "$")))


REGION_FILES = sorted([f for f in FILES if re.fullmatch(r"regions/[^/]+\.ya?ml", f)]
                      + [f for f in FILES if f.startswith("evals/fixtures/") and f.endswith("region.yaml")]
                      + [f for f in FILES if f.startswith("evals/fixtures/") and "/_regions/" in f])


@pytest.mark.parametrize("rel", REGION_FILES)
def test_region_paths_are_portable(rel):
    raw = yaml.safe_load((PLUGIN / rel).read_text()) or {}
    bad = [f"{loc}: {v}" for loc, v in _path_values(raw) if not _portable(v)]
    assert not bad, f"{rel}: machine paths (write them under ${{SEISMO_*}} roots):\n" + "\n".join(bad)


def test_shipped_regions_use_site_variables():
    for rel in ("regions/cascadia.yaml", "regions/aacse.yaml"):
        assert "${SEISMO_DATA_ROOT}" in (PLUGIN / rel).read_text(), rel


def test_site_template_holds_placeholders_only():
    entries = S.parse((PLUGIN / "site.env.example").read_text(), "site.env.example")
    assert {"SEISMO_DATA_ROOT", "SEISMO_RUNS_ROOT", "SEISMO_KB_DIR", "SEISMO_PROJECT_DATA", "SEISMO_APPROVALS_DIR",
            "SEISMO_NLL_BIN", "SEISMO_TOMODD_BIN", "SEISMO_EVAL_STAGING"} <= set(entries)
    for k, (v, _, n) in entries.items():
        assert (v == "" or v.startswith(S.PLACEHOLDER_PREFIX) or v.startswith("$HOME/.seismo-agents/")), \
            f"site.env.example:{n} {k}={v!r} is not a placeholder"


def test_site_file_patterns_are_ignored_by_git():
    if shutil.which("git") is None:
        pytest.skip("git not available")
    for name in ("site.env", "regions/x.local.yaml", "regions/x.local.yml", "evals_local/x.local.env", "site.env.bak",
                 "site.env.local", ".env", "../../site.env", "../../.claude-plugin/site.env", "../site.env"):
        p = subprocess.run(["git", "-C", str(PLUGIN), "check-ignore", "-q", name], capture_output=True)
        if p.returncode == 128:
            pytest.skip("not a git work tree")
        assert p.returncode == 0, f"{name} is not ignored"
    p = subprocess.run(["git", "-C", str(PLUGIN), "check-ignore", "-q", "site.env.example"], capture_output=True)
    assert p.returncode == 1, "the template site.env.example must stay tracked"


# ------------------------------------------------------------------------------ behaviour without a site config
def _env_without_site(tmp_path: Path, site_text: str | None = "") -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SEISMO_")}
    site = tmp_path / "site.env"
    if site_text is not None:
        site.write_text(site_text)
    env["SEISMO_SITE_CONFIG"] = str(site)
    env["PYTHONPATH"] = str(LIB) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _run(args, env, cwd=None) -> tuple[int, str]:
    p = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, env=env, cwd=cwd)
    return p.returncode, p.stdout + p.stderr


@pytest.mark.parametrize("site_text", ["", None], ids=["empty-site-file", "no-site-file"])
def test_need_path_names_variable_and_site_file(tmp_path, monkeypatch, site_text):
    for k in [k for k in os.environ if k.startswith("SEISMO_")]:
        monkeypatch.delenv(k)
    site = tmp_path / "site.env"
    if site_text is not None:
        site.write_text(site_text)
    monkeypatch.setenv("SEISMO_SITE_CONFIG", str(site))
    S.load(reload=True)
    with pytest.raises(S.SiteConfigError) as e:
        S.need_path("${SEISMO_DATA_ROOT}/catalog.csv", "catalogs[x].path")
    msg = str(e.value)
    assert "SEISMO_DATA_ROOT" in msg and str(site) in msg and "No default path" in msg
    assert ("seismo site init" in msg) == (site_text is None)


def test_battery_errors_without_site_config(tmp_path, toy):
    rd = tmp_path / "run"
    (rd / "outputs").mkdir(parents=True)
    toy.catalog("clean").to_csv(rd / "outputs" / "catalog.csv", index=False)
    code, out = _run(["-m", "seismo_agents.battery", "run", rd, "--config", PLUGIN / "regions" / "cascadia.yaml",
                      "--dry-run", "--no-external"], _env_without_site(tmp_path))
    assert code == 1 and '"status": "error"' in out and "SEISMO_DATA_ROOT" in out and "site.env" in out, out


def test_ledger_errors_without_site_config(tmp_path):
    plan = tmp_path / "plan.yaml"
    plan.write_text("title: toy\n")
    code, out = _run([PLUGIN / "skills" / "experiment-ledger" / "scripts" / "ledger.py", "check", plan, "--no-shipped",
                      "--region-config", PLUGIN / "regions" / "cascadia.yaml"], _env_without_site(tmp_path))
    rep = json.loads(out)
    assert code == 1 and rep["status"] == "error", out
    assert "SEISMO_RUNS_ROOT" in rep["message"] and str(tmp_path / "site.env") in rep["message"]


def test_region_units_errors_without_site_config(tmp_path):
    cat = tmp_path / "cat.csv"
    cat.write_text("lat,lon,depth_km\n44.0,-127.0,10.0\n")
    code, out = _run(["-m", "seismo_agents.region", "units", PLUGIN / "regions" / "cascadia.yaml", cat,
                      tmp_path / "out.csv"], _env_without_site(tmp_path))
    rep = json.loads(out)
    assert code == 1 and rep["status"] == "error" and "SEISMO_DATA_ROOT" in rep["message"], out
    assert not (tmp_path / "out.csv").exists()


def test_region_validate_runs_and_reports_site(tmp_path):
    code, out = _run(["-m", "seismo_agents.region", "validate", PLUGIN / "regions" / "cascadia.yaml"],
                     _env_without_site(tmp_path, None))
    by = {c["check_id"]: c for c in json.loads(out)["checks"]}
    assert by["REGION_ENV"]["status"] == "warn" and "SEISMO_DATA_ROOT" in by["REGION_ENV"]["message"]
    assert by["REGION_SITE"]["status"] == "warn" and "seismo site init" in by["REGION_SITE"]["message"]


def test_cascadia_paths_resolve_under_a_site_file(tmp_path):
    roots = {k: tmp_path / k.lower() for k in ("SEISMO_DATA_ROOT", "SEISMO_PROJECT_DATA", "SEISMO_RUNS_ROOT",
                                                "SEISMO_KB_DIR", "SEISMO_NLL_BIN", "SEISMO_TOMODD_BIN")}
    text = "".join(f'{k}="{v}"\n' for k, v in roots.items())
    code, out = _run(["-c", "import json,sys; from seismo_agents import region as R; "
                            "c = R.load_config(sys.argv[1]); print(json.dumps(c))", PLUGIN / "regions" / "cascadia.yaml"],
                     _env_without_site(tmp_path, text))
    assert code == 0, out
    c = json.loads(out)
    assert c["_meta"]["unresolved_env"] == []
    assert c["runs_root"] == str(roots["SEISMO_RUNS_ROOT"])
    assert c["catalogs"][0]["path"].startswith(str(roots["SEISMO_DATA_ROOT"]) + "/")
    assert c["kb"]["index"] == str(roots["SEISMO_KB_DIR"] / "index")
    assert c["slab_model"]["path"].startswith(str(roots["SEISMO_PROJECT_DATA"]) + "/")
    tools = {t["name"]: t["path"] for t in c["tools"]}
    assert any(p.startswith(str(roots["SEISMO_NLL_BIN"]) + "/") for p in tools.values())
    assert any(p.startswith(str(roots["SEISMO_TOMODD_BIN"]) + "/") for p in tools.values())
    assert c["gates"]["approval_dir"].endswith("/.seismo-agents/approvals")


# ------------------------------------------------------------------------------ hooks
needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")


def _hook(script: str, cmd: str, env: dict) -> subprocess.CompletedProcess:
    payload = json.dumps({"tool_input": {"command": cmd}})
    return subprocess.run(["bash", str(PLUGIN / "hooks" / "scripts" / script)], input=payload, text=True, env=env,
                          capture_output=True)


@needs_bash
def test_hooks_read_approvals_dir_from_site_file(tmp_path):
    appr = tmp_path / "approvals"
    env = _env_without_site(tmp_path, f'SEISMO_APPROVALS_DIR="{appr}"\n')
    r = _hook("guard-outward.sh", "git push origin main", env)
    assert r.returncode == 2 and str(appr) in r.stderr, r.stderr
    appr.mkdir()
    (appr / "push-main").touch()
    assert _hook("guard-outward.sh", "git push origin main", env).returncode == 0


@needs_bash
def test_delete_data_guard_uses_configured_roots(tmp_path):
    root = tmp_path / "labroot"
    env = _env_without_site(tmp_path, f'SEISMO_DATA_ROOT="{root}"\nSEISMO_APPROVALS_DIR="{tmp_path}/appr"\n')
    assert _hook("guard-outward.sh", f"rm -rf {root}/old_products", env).returncode == 2
    assert _hook("guard-outward.sh", f"rm -rf {tmp_path}/scratch_build", env).returncode == 0


@needs_bash
def test_bash_and_python_site_readers_agree(tmp_path):
    text = ('# comment\nexport SEISMO_DATA_ROOT="/x/data"\nSEISMO_RUNS_ROOT="${SEISMO_DATA_ROOT}/runs"\n'
            "SEISMO_KB_DIR=$SEISMO_DATA_ROOT/kb   # note\nSEISMO_LIT='${NOT_EXPANDED}/x'\n"
            'SEISMO_APPROVALS_DIR="~/.seismo-agents/approvals"\nSEISMO_DEF="${SEISMO_UNSET_X:-fallback}/y"\n')
    env = _env_without_site(tmp_path, text)
    site = S.Site(tmp_path / "site.env", environ=env)
    sh = PLUGIN / "lib" / "seismo_agents" / "site.sh"
    for k in ("SEISMO_DATA_ROOT", "SEISMO_RUNS_ROOT", "SEISMO_KB_DIR", "SEISMO_LIT", "SEISMO_APPROVALS_DIR", "SEISMO_DEF"):
        p = subprocess.run(["bash", "-c", f'source "{sh}"; seismo_site_get {k}'], env=env, capture_output=True, text=True)
        assert p.returncode == 0 and p.stdout == site.get(k), (k, p.stdout, site.get(k), p.stderr)
    p = subprocess.run(["bash", "-c", f'source "{sh}"; seismo_site_get SEISMO_ABSENT'], env=env, capture_output=True,
                       text=True)
    assert p.returncode == 1 and site.get("SEISMO_ABSENT") is None


@pytest.mark.parametrize("line", ['SEISMO_X="$(id)"', "SEISMO_X=`id`", 'SEISMO_X="unterminated', "not a line"])
def test_site_file_rejects_code_and_bad_lines(line):
    with pytest.raises(S.SiteConfigError):
        S.parse(line + "\n")


def test_site_reference_to_unset_key_is_an_error(tmp_path):
    f = tmp_path / "site.env"
    f.write_text('SEISMO_RUNS_ROOT="${SEISMO_NOT_SET_ANYWHERE}/runs"\n')
    with pytest.raises(S.SiteConfigError, match="SEISMO_NOT_SET_ANYWHERE"):
        S.Site(f, environ={"HOME": str(tmp_path)}).get("SEISMO_RUNS_ROOT")


# ------------------------------------------------------------------------------ review fixes (2026-12-07 PM)
def test_model_audit_errors_without_site_config(tmp_path, toy):
    """The unit assignment of model audit must not fall back to the inline polygons when a site variable
    is unset (it dropped the ridge, transform and arc units and changed the result)."""
    nc = toy.model_grid(tmp_path / "model.nc", "oceanic")
    code, out = _run(["-m", "seismo_agents.model", "audit", "--model", nc, "--config",
                      PLUGIN / "regions" / "cascadia.yaml"], _env_without_site(tmp_path))
    rep = json.loads(out[: out.rfind("}") + 1])
    checks = {c["check_id"]: c for c in rep["checks"]} if "checks" in rep else {rep["check_id"]: rep}
    assert code != 0 and checks["MODEL_AUDIT"]["status"] == "error", out
    msg = checks["MODEL_AUDIT"]["message"]
    assert "SiteConfigError" in msg and "SEISMO_DATA_ROOT" in msg and str(tmp_path / "site.env") in msg, msg


def test_units_from_config_propagates_region_errors(monkeypatch):
    from seismo_agents import model as M
    from seismo_agents import region as R

    def boom(*a, **k):
        raise S.SiteConfigError("seismo-agents: SEISMO_DATA_ROOT is not set")
    monkeypatch.setattr(R, "assign_units", boom)
    with pytest.raises(S.SiteConfigError):
        M.units_from_config({"tectonic_units": [{"id": "x", "type": "oceanic_plate"}]}, [0.0], [0.0])


@needs_bash
@pytest.mark.parametrize("bad", ["not a line", 'SEISMO_X="$(id)"', 'SEISMO_X="open', "SEISMO_X='a' b"])
def test_hooks_fail_closed_on_malformed_site_file(tmp_path, bad):
    root, appr = tmp_path / "labroot", tmp_path / "appr"
    appr.mkdir()
    for action in ("push-main", "delete-data"):
        (appr / action).touch()            # approvals exist, but cannot be trusted with a broken file
    env = _env_without_site(tmp_path, f'SEISMO_DATA_ROOT="{root}"\nSEISMO_APPROVALS_DIR="{appr}"\n{bad}\n')
    for cmd in (f"rm -rf {root}/old", f"rm -rf {tmp_path}/scratch_build", "git push origin main"):
        r = _hook("guard-outward.sh", cmd, env)
        assert r.returncode == 2, (cmd, r.stderr)
        assert f"{tmp_path / 'site.env'}:3" in r.stderr and "malformed" in r.stderr, r.stderr
    assert _hook("guard-outward.sh", "ls -la", env).returncode == 0
    assert _hook("guard-licence.sh", "ls -la", env).returncode == 0


@needs_bash
def test_protected_roots_extend_the_delete_guard(tmp_path):
    disk = tmp_path / "disk1"
    env = _env_without_site(tmp_path, f'SEISMO_PROTECTED_ROOTS="{disk}:~/not_a_real_folder_x"\n'
                                      f'SEISMO_APPROVALS_DIR="{tmp_path}/appr"\n')
    assert _hook("guard-outward.sh", f"rm -rf {disk}/anything", env).returncode == 2
    assert _hook("guard-outward.sh", f"rm -rf {Path.home()}/not_a_real_folder_x/y", env).returncode == 2
    assert _hook("guard-outward.sh", f"rm -rf {tmp_path}/build", env).returncode == 0


@needs_bash
def test_agents_do_not_rewrite_the_site_config(tmp_path):
    appr = tmp_path / "appr"
    env = _env_without_site(tmp_path, f'SEISMO_APPROVALS_DIR="{appr}"\n')
    site = tmp_path / "site.env"
    for cmd in (f"echo 'SEISMO_APPROVALS_DIR=/tmp/x' >> {site}", "sed -i s/a/b/ ~/.config/seismo-agents/site.env",
                f"cp /tmp/other.env {site}"):
        r = _hook("guard-outward.sh", cmd, env)
        assert r.returncode == 2 and "site config" in r.stderr, (cmd, r.stderr)
    for cmd in (f"cat {site}", "cp plugins/seismo-agents/site.env.example /tmp/x", "seismo site init"):
        assert _hook("guard-outward.sh", cmd, env).returncode == 0, cmd
    w = subprocess.run(["bash", str(PLUGIN / "hooks" / "scripts" / "guard-approvals.sh")], text=True, env=env,
                       input=json.dumps({"tool_input": {"file_path": str(site)}}), capture_output=True)
    assert w.returncode == 2 and "site config" in w.stderr
    appr.mkdir()
    (appr / "site-config").touch()
    w = subprocess.run(["bash", str(PLUGIN / "hooks" / "scripts" / "guard-approvals.sh")], text=True, env=env,
                       input=json.dumps({"tool_input": {"file_path": str(site)}}), capture_output=True)
    assert w.returncode == 0, w.stderr


@needs_bash
@pytest.mark.parametrize("bad", ['SEISMO_X="$(id)"', "SEISMO_X=`id`", 'SEISMO_X="unterminated', "not a line",
                                 "SEISMO_X='a' trailing"])
def test_bash_reader_rejects_what_python_rejects(tmp_path, bad):
    env = _env_without_site(tmp_path, f'SEISMO_DATA_ROOT="/x/data"\n{bad}\n')
    with pytest.raises(S.SiteConfigError):
        S.Site(tmp_path / "site.env", environ=env)
    sh = PLUGIN / "lib" / "seismo_agents" / "site.sh"
    p = subprocess.run(["bash", "-c", f'source "{sh}"; seismo_site_get SEISMO_DATA_ROOT'], env=env,
                       capture_output=True, text=True)
    assert p.returncode == 2 and f"{tmp_path / 'site.env'}:2" in p.stderr, (p.returncode, p.stderr)


@needs_bash
def test_bash_builtins_match_python(tmp_path):
    env = _env_without_site(tmp_path, "")
    sh = PLUGIN / "lib" / "seismo_agents" / "site.sh"
    site = S.Site(tmp_path / "site.env", environ=env, cwd=PLUGIN)
    for k in ("SEISMO_PLUGIN_ROOT", "SEISMO_PROJECT_ROOT"):
        p = subprocess.run(["bash", "-c", f'source "{sh}"; seismo_site_get {k}'], env=env, capture_output=True,
                           text=True, cwd=PLUGIN)
        assert p.returncode == 0 and p.stdout == site.get(k), (k, p.stdout, site.get(k))


@needs_bash
def test_empty_root_is_an_error_not_a_path_at_root(tmp_path, monkeypatch):
    text = 'SEISMO_DATA_ROOT=""\nSEISMO_RUNS_ROOT="${SEISMO_DATA_ROOT}/runs"\nSEISMO_A="${SEISMO_DATA_ROOT:-/x/fallback}"\n'
    env = _env_without_site(tmp_path, text)
    site = S.Site(tmp_path / "site.env", environ=env)
    with pytest.raises(S.SiteConfigError, match="empty"):
        site.get("SEISMO_RUNS_ROOT")
    assert site.get("SEISMO_A") == "/x/fallback"
    with pytest.raises(S.SiteConfigError, match="SEISMO_DATA_ROOT is empty"):
        site.expand("${SEISMO_DATA_ROOT}/catalog.csv")
    sh = PLUGIN / "lib" / "seismo_agents" / "site.sh"
    for k, code, out in (("SEISMO_RUNS_ROOT", 2, ""), ("SEISMO_A", 0, "/x/fallback")):
        p = subprocess.run(["bash", "-c", f'source "{sh}"; seismo_site_get {k}'], env=env, capture_output=True,
                           text=True)
        assert p.returncode == code and p.stdout == out, (k, p.returncode, p.stdout, p.stderr)
    # a site value that refers to an empty key is a broken site file: loading a region stops on it
    for k in [k for k in os.environ if k.startswith("SEISMO_")]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("SEISMO_SITE_CONFIG", str(tmp_path / "site.env"))
    S.load(reload=True)
    from seismo_agents import region as R
    with pytest.raises(S.SiteConfigError, match="empty"):
        R.load_config(PLUGIN / "regions" / "cascadia.yaml")
    # region loading with an empty root: the path stays unresolved (an error when opened), never /catalog...
    (tmp_path / "site.env").write_text('SEISMO_DATA_ROOT=""\n')
    S.load(reload=True)
    c = R.load_config(PLUGIN / "regions" / "cascadia.yaml")
    assert "SEISMO_DATA_ROOT" in c["_meta"]["unresolved_env"]
    assert c["catalogs"][0]["path"].startswith("${SEISMO_DATA_ROOT}")
    S.load(reload=True)


def test_region_site_passes_for_self_contained_regions(tmp_path):
    fixture = PLUGIN / "evals" / "fixtures" / "depth_chain" / "region.yaml"
    if "${SEISMO_" in fixture.read_text():
        pytest.skip("fixture uses site variables")
    code, out = _run(["-m", "seismo_agents.region", "validate", fixture], _env_without_site(tmp_path, None))
    by = {c["check_id"]: c for c in json.loads(out)["checks"]}
    assert by["REGION_SITE"]["status"] == "pass", by["REGION_SITE"]


def test_battery_placeholder_input_is_a_config_error(tmp_path):
    from seismo_agents import battery as B
    with pytest.raises(S.SiteConfigError, match="placeholder"):
        B._resolve("/path/to/data/catalog.csv", None, tmp_path)


def test_site_init_outside_git_passes(tmp_path, monkeypatch):
    for k in [k for k in os.environ if k.startswith("SEISMO_")]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("SEISMO_SITE_CONFIG", str(tmp_path / "cfg" / "site.env"))
    out = S.init()
    assert out["status"] == "pass" and (tmp_path / "cfg" / "site.env").is_file()
    assert oct((tmp_path / "cfg" / "site.env").stat().st_mode & 0o777) == "0o600"
    assert S.init()["message"].endswith("seismo site check <region.yaml>)")   # never overwrites
    S.load(reload=True)
