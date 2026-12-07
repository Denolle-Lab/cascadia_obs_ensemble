"""Site config: where this machine keeps data, tools, run folders and approvals.

Region files in git name products (file names, versions, hashes) under variables such as
${SEISMO_DATA_ROOT}; this module says where this machine keeps them. The values come from:

1. the process environment;
2. one site file per user, never in git:
   $SEISMO_SITE_CONFIG, else ${XDG_CONFIG_HOME:-~/.config}/seismo-agents/site.env;
3. built-ins: SEISMO_PLUGIN_ROOT (this plugin's folder), SEISMO_PROJECT_ROOT (git top level of the
   working directory, else the working directory) and HOME.

No lab path has a default anywhere. A variable that is set nowhere is an error at the moment a path
needs it (SiteConfigError, naming the variable, who needed it, the file read and the fix). An empty
value counts as unset where a path refers to it: ${KEY} is an error and ${KEY:-default} gives the
default (shell rules), so an empty root never turns region paths into paths at the file system root.

Site file format: lines KEY="value", KEY='value' or KEY=value, '#' comments, optional 'export '.
Double-quoted and bare values may use $HOME, a leading ~, and other keys of the file or the
environment as ${KEY} or $KEY. Single-quoted values are literal. A value with $( or a backtick is
rejected. The file is parsed, never sourced, so it cannot run code. The bash reader
(lib/seismo_agents/site.sh) follows the same rules. Standard library only.

    python -m seismo_agents.site path            # the site file this machine reads
    python -m seismo_agents.site show            # every key, its value and where it came from
    python -m seismo_agents.site check [region.yaml ...]
    python -m seismo_agents.site init            # copy the template (never overwrites)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = PLUGIN_ROOT / "site.env.example"
BUILTINS = ("SEISMO_PLUGIN_ROOT", "SEISMO_PROJECT_ROOT", "HOME")
PLACEHOLDER_PREFIX = "/path/to/"
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_MAX_DEPTH = 20


class SiteConfigError(Exception):
    """A path needs a site variable that is set nowhere, or the site file is malformed."""


# ------------------------------------------------------------------------------ the file
def site_path(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    if env.get("SEISMO_SITE_CONFIG"):
        return Path(os.path.expanduser(env["SEISMO_SITE_CONFIG"]))
    home = env.get("HOME") or os.path.expanduser("~")
    base = env.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")
    return Path(base) / "seismo-agents" / "site.env"


def parse(text: str, where: str = "site file") -> dict[str, tuple[str, bool, int]]:
    """Raw entries of a site file: {KEY: (value, expand, line number)}. The last assignment wins."""
    out: dict[str, tuple[str, bool, int]] = {}
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _LINE_RE.match(s)
        if not m:
            raise SiteConfigError(f"{where}:{n}: not a KEY=value line: {s[:80]!r}")
        key, val = m.group(1), m.group(2).strip()
        if "$(" in val or "`" in val:
            raise SiteConfigError(f"{where}:{n}: {key}: command substitution ($( or `) is not allowed; "
                                  "the site file is parsed, never run")
        expand = True
        if val[:1] in ("'", '"'):
            q = val[0]
            end = val.find(q, 1)
            if end < 0:
                raise SiteConfigError(f"{where}:{n}: {key}: unterminated {q} quote")
            rest = val[end + 1:].strip()
            if rest and not rest.startswith("#"):
                raise SiteConfigError(f"{where}:{n}: {key}: text after the closing quote: {rest[:40]!r}")
            expand = q == '"'
            val = val[1:end]
        else:
            val = re.split(r"\s+#", val, maxsplit=1)[0].strip()
        out[key] = (val, expand, n)
    return out


def _git_toplevel(cwd: Path) -> Path | None:
    try:
        p = subprocess.run(["git", "-C", str(cwd), "rev-parse", "--show-toplevel"], capture_output=True,
                           text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(p.stdout.strip()) if p.returncode == 0 and p.stdout.strip() else None


class Site:
    """Values with their source: 'environment', the site file, or 'built-in'."""

    def __init__(self, path: Path | None = None, environ: Mapping[str, str] | None = None,
                 cwd: Path | None = None):
        self.env = dict(os.environ if environ is None else environ)
        self.path = Path(path) if path is not None else site_path(self.env)
        self.exists = self.path.is_file()
        self.cwd = Path(cwd) if cwd is not None else Path.cwd()
        self.raw = parse(self.path.read_text(), str(self.path)) if self.exists else {}
        self._cache: dict[str, str] = {}
        self._project_root: str | None = None

    # ---- lookup
    def builtin(self, name: str) -> str | None:
        if name == "SEISMO_PLUGIN_ROOT":
            return str(PLUGIN_ROOT)
        if name == "SEISMO_PROJECT_ROOT":
            if self._project_root is None:
                self._project_root = str(_git_toplevel(self.cwd) or self.cwd.resolve())
            return self._project_root
        if name == "HOME":
            return os.path.expanduser("~")
        return None

    def source(self, name: str) -> str | None:
        if name in self.env:
            return "environment"
        if name in self.raw:
            return str(self.path)
        if name in BUILTINS:
            return "built-in"
        return None

    def get(self, name: str, _stack: tuple[str, ...] = ()) -> str | None:
        """The value of `name` (environment, then site file, then built-ins), or None."""
        if name in self.env:
            return self.env[name]
        if name in self._cache:
            return self._cache[name]
        if name in self.raw:
            if name in _stack or len(_stack) > _MAX_DEPTH:
                raise SiteConfigError(f"{self.path}: {name}: circular reference ({' -> '.join(_stack + (name,))})")
            val, expand, n = self.raw[name]
            if expand:
                val = self._expand_value(val, f"{self.path}:{n} {name}", _stack + (name,))
            self._cache[name] = val
            return val
        return self.builtin(name)

    def _expand_value(self, val: str, where: str, stack: tuple[str, ...]) -> str:
        if val == "~" or val.startswith("~/"):
            val = (self.get("HOME", stack) or "") + val[1:]

        def repl(m: re.Match) -> str:
            name = m.group(1) or m.group(3)
            got = self.get(name, stack)
            if not got and m.group(2) is not None:
                return m.group(2)
            if got is None:
                raise SiteConfigError(f"{where} refers to ${{{name}}}, which is set neither in the environment "
                                      f"nor in {self.path}")
            if got == "":
                raise SiteConfigError(f"{where} refers to ${{{name}}}, which is empty ({self.source(name)})")
            return got
        return _REF_RE.sub(repl, val)

    def require(self, name: str, where: str = "") -> str:
        val = self.get(name)
        if val is None or val == "":
            raise SiteConfigError(self.missing_message(name, where))
        if val.startswith(PLACEHOLDER_PREFIX):
            raise SiteConfigError(f"seismo-agents: {name} in {self.source(name)} still holds the template value "
                                  f"{val}{f' (needed by {where})' if where else ''}. Set it to this machine's folder.")
        return val

    def missing_message(self, name: str, where: str = "") -> str:
        need = f" (needed by {where})" if where else ""
        try:
            empty = self.get(name) == ""
        except SiteConfigError:
            empty = False
        if empty:
            return (f"seismo-agents: {name} is empty in {self.source(name)}{need}. Set it to this machine's folder "
                    "(an empty root would put region paths at the file system root). No default path is used.")
        if not self.exists:
            return (f"seismo-agents: {name} is not set{need}. No site config at {self.path}. Create it with "
                    f"\"seismo site init\" (template: {TEMPLATE}) and set {name}, or export {name}. "
                    "No default path is used.")
        return (f"seismo-agents: {name} is set neither in the environment nor in {self.path}{need}. Add it "
                "there; \"seismo site check <region.yaml>\" lists every value a region needs. "
                "No default path is used.")

    def expand(self, text: str, where: str = "", strict: bool = True, missing: set[str] | None = None) -> str:
        """Expand ${KEY}, ${KEY:-default} and $KEY in `text`. strict: an unknown KEY raises
        SiteConfigError; otherwise it is left as written and added to `missing`."""
        if "$" not in text:
            return text

        def repl(m: re.Match) -> str:
            name, default = m.group(1) or m.group(3), m.group(2)
            got = self.get(name)
            if got:
                return got
            if default is not None:
                return default
            if strict:
                raise SiteConfigError(self.missing_message(name, where))
            if missing is not None:
                missing.add(name)
            return m.group(0)
        return _REF_RE.sub(repl, text)

    def items(self) -> list[dict[str, Any]]:
        names = sorted(set(self.raw) | {k for k in self.env if k.startswith("SEISMO_")})
        out = []
        for k in names:
            try:
                v, err = self.get(k), None
            except SiteConfigError as e:
                v, err = None, str(e)
            out.append({"key": k, "value": v, "source": self.source(k), **({"error": err} if err else {})})
        for k in ("SEISMO_PLUGIN_ROOT", "SEISMO_PROJECT_ROOT"):
            if k not in names:
                out.append({"key": k, "value": self.builtin(k), "source": "built-in"})
        return out


_SITE: Site | None = None
_SITE_KEY: tuple | None = None


def load(reload: bool = False) -> Site:
    """The current site (cached per site file, environment and working directory)."""
    global _SITE, _SITE_KEY
    p = site_path()
    try:
        mtime = p.stat().st_mtime if p.is_file() else None
    except OSError:
        mtime = None
    key = (str(p), mtime, tuple(sorted(os.environ.items())), os.getcwd())   # any variable may be referenced
    if reload or _SITE is None or key != _SITE_KEY:
        _SITE, _SITE_KEY = Site(p), key
    return _SITE


def get(name: str) -> str | None:
    return load().get(name)


def require(name: str, where: str = "") -> str:
    return load().require(name, where)


def expand(text: str, where: str = "", strict: bool = True, missing: set[str] | None = None) -> str:
    return load().expand(text, where, strict, missing)


def need_path(value: Any, where: str = "") -> str:
    """A configured path ready to open. A value that still holds ${VAR} (set nowhere) raises
    SiteConfigError naming the variable, the site file and the fix; never a silent skip."""
    if value is None or str(value).strip() == "":
        raise SiteConfigError(f"seismo-agents: no path configured{f' for {where}' if where else ''}")
    s = str(value)
    m = _REF_RE.search(s)
    if m:
        name = m.group(1) or m.group(3)
        raise SiteConfigError(load().missing_message(name, f"{where}: {s}" if where else s))
    if s.startswith(PLACEHOLDER_PREFIX):
        raise SiteConfigError(f"seismo-agents: {where or 'a configured path'} is the template placeholder {s}; "
                              f"set the site value in {site_path()}")
    return s


def inside_git_tree(path: Path) -> Path | None:
    parent = path.parent if path.parent.exists() else None
    return _git_toplevel(parent) if parent else None


# ------------------------------------------------------------------------------ check
_VAR_IN_TEXT = re.compile(r"\$\{(SEISMO_[A-Z0-9_]+)(?::-[^}]*)?\}")


def variables_used(text: str) -> list[str]:
    return sorted(set(_VAR_IN_TEXT.findall(text)))


def check(configs: list[str] | None = None) -> dict[str, Any]:
    """Which site variables each region file needs, which are unset, placeholders, missing paths."""
    s = load(reload=True)
    problems, warnings, regions = [], [], []
    if not s.exists:
        warnings.append(f"no site config at {s.path} (create it with: seismo site init)")
    else:
        top = inside_git_tree(s.path)
        if top is not None:
            warnings.append(f"the site file {s.path} sits inside the git work tree {top}; keep it out of git")
    for c in configs or []:
        text = Path(c).read_text()
        rows = []
        for name in variables_used(text):
            row: dict[str, Any] = {"key": name, "source": s.source(name)}
            try:
                v = s.get(name)
            except SiteConfigError as e:
                v = None
                row["error"] = str(e)
            row["value"] = v
            if v is None:
                if f"${{{name}:-" not in text:
                    problems.append(f"{c}: {name} is not set ({s.missing_message(name)})")
            elif v.startswith(PLACEHOLDER_PREFIX):
                problems.append(f"{c}: {name} still holds the template value {v}")
            elif not Path(os.path.expanduser(v)).exists():
                warnings.append(f"{c}: {name} = {v} does not exist on this machine")
            rows.append(row)
        regions.append({"config": str(c), "variables": rows})
    for row in s.items():
        if row.get("error"):
            problems.append(row["error"])
        elif isinstance(row.get("value"), str) and row["value"].startswith(PLACEHOLDER_PREFIX):
            problems.append(f"{row['key']} in {row['source']} still holds the template value {row['value']}")
    status = "fail" if problems else ("warn" if warnings else "pass")
    return {"command": "site check", "status": status, "site_config": str(s.path), "site_config_exists": s.exists,
            "regions": regions, "problems": problems, "warnings": warnings}


def init(force: bool = False) -> dict[str, Any]:
    p = site_path()
    if p.exists() and not force:
        return {"command": "site init", "status": "pass", "site_config": str(p),
                "message": f"{p} exists; left unchanged (edit it, then run: seismo site check <region.yaml>)"}
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p.parent, 0o700)
    except OSError:
        pass
    shutil.copyfile(TEMPLATE, p)
    os.chmod(p, 0o600)
    out = {"command": "site init", "status": "pass", "site_config": str(p),
           "message": f"copied {TEMPLATE.name} to {p}; replace every /path/to/... value with this machine's folders"}
    top = inside_git_tree(p)
    if top is not None and not _git_ignored(top, p):
        out["status"] = "warn"
        out["warnings"] = [f"{p} sits inside the git work tree {top} and git does not ignore it. The site file will "
                           "hold this machine's paths: move it outside every repository (set SEISMO_SITE_CONFIG or "
                           "XDG_CONFIG_HOME) or add it to that repository's .gitignore before editing it."]
    return out


def _git_ignored(top: Path, path: Path) -> bool:
    try:
        p = subprocess.run(["git", "-C", str(top), "check-ignore", "-q", str(path)], capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="seismo site", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("path", help="the site file this machine reads")
    sub.add_parser("show", help="every key, its value and its source")
    c = sub.add_parser("check", help="variables region files need; unset ones, placeholders, missing paths")
    c.add_argument("configs", nargs="*")
    sub.add_parser("init", help="copy the template to the site path (never overwrites)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "path":
            s = load(reload=True)
            out: dict[str, Any] = {"site_config": str(s.path), "exists": s.exists}
        elif a.cmd == "show":
            s = load(reload=True)
            out = {"site_config": str(s.path), "exists": s.exists, "values": s.items()}
        elif a.cmd == "check":
            out = check(a.configs)
        else:
            out = init()
    except (SiteConfigError, OSError) as e:
        print(json.dumps({"status": "error", "message": str(e)}, indent=2))
        return 1
    print(json.dumps(out, indent=2))
    return 2 if out.get("status") == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
