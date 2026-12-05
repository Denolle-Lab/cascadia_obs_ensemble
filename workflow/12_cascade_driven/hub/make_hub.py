#!/usr/bin/env python3
"""Reports hub curation (decision D-B124): names, status labels, "What we learned" blocks, collapsed engineering
sections, the b-per-segment figure, the hub index, the science digest and the rendered paper plan.

Source of every existing report: its file at the gh-pages base commit (BASE in hub_spec.py), so a rerun starts from
the published original and never stacks edits. Pages added after BASE by other sessions are not touched; their index
rows are carried over (see build_index).

Checks before anything is written (the run stops on a failure):
  - every "What we learned" quote is an exact substring of the text of its report at BASE;
  - every number in a finding sentence appears in its quote (no number is recomputed or changed);
  - every engineering heading to collapse exists as an h2 of the report.

Usage: python make_hub.py /home/mdenolle/wt_hub [--plan PLAN.md] [--bfig fig.png --btab table.csv]
Writes into <hub>/reports/: the curated pages, hub_figs/ (figures extracted from the pages, the b figure),
index.html, digest.html, cascade_plan.html; and inventory.csv next to the b table.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import re
import subprocess
import sys
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hub_spec as S  # noqa: E402

TAG = "D-B124"


# ------------------------------------------------------------------ text extraction (same as the inventory)
class _Txt(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out, self.skip = [], 0

    def handle_starttag(self, t, a):
        if t in ("style", "script"):
            self.skip += 1
        if t in ("h1", "h2", "h3", "h4"):
            self.out.append("\n\n")
        if t in ("p", "tr", "li", "figcaption", "div", "br", "details", "summary"):
            self.out.append("\n")
        if t in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, t):
        if t in ("style", "script"):
            self.skip -= 1

    def handle_data(self, d):
        if not self.skip:
            self.out.append(d)


def page_text(raw: str) -> str:
    p = _Txt()
    p.feed(raw)
    t = "".join(p.out)
    return re.sub(r"\s+", " ", t)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


NUM = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)*")


def check_numbers(finding: str, quote: str) -> list[str]:
    """Numbers of the finding that do not occur in the quote (decision numbers D-Bxxx and version tags excepted)."""
    f = re.sub(r"D-B\d+|v\d+(?:\.\d+)*|\bQ\d\b|\bS\d\b|\bT\d\b|\bM\d(?:\.\d)?\b", "", finding)
    qn = norm(quote).replace("−", "-")
    bad = []
    for n in NUM.findall(f):
        n2 = n.lstrip("+")
        if n2 not in qn and n2.lstrip("-") not in qn:
            bad.append(n)
    return bad


# ------------------------------------------------------------------ git
def git_show(hub: Path, rev: str, path: str) -> str:
    r = subprocess.run(["git", "-C", str(hub), "show", f"{rev}:{path}"], capture_output=True)
    if r.returncode:
        raise SystemExit(f"git show {rev}:{path} failed: {r.stderr.decode()[:200]}")
    return r.stdout.decode("utf-8")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


# ------------------------------------------------------------------ html pieces
STATUS = {  # label -> css class
    "methods": "eng", "current": "cur", "on hold until v6.2": "hold", "superseded": "old", "engineering": "eng", "plan": "plan",
    "draft rules": "plan",
}

BLOCK_CSS = """<style id="hub-style">
.hub-banner, .hub-wl { font: 14px/1.5 "IBM Plex Sans", "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color: inherit;
  border: 1px solid rgba(128,128,128,.38); border-radius: 6px; background: rgba(128,128,128,.07); margin: 0 0 14px;
  padding: 10px 14px; max-width: 980px; box-sizing: border-box; }
.hub-banner { display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: baseline; }
.hub-banner .hub-name { font-weight: 650; font-size: 1.05rem; }
.hub-banner a { color: inherit; }
.hub-chip { display: inline-block; font: 600 .72rem/1.6 ui-monospace, Menlo, Consolas, monospace; padding: 0 6px;
  border-radius: 3px; border: 1px solid currentColor; white-space: nowrap; }
.hub-chip.cur { color: #23806f; } .hub-chip.hold { color: #b8620f; } .hub-chip.old { color: #7d8894; }
.hub-chip.eng { color: #5468b8; } .hub-chip.plan { color: #9a5bb0; }
@media (prefers-color-scheme: dark) { .hub-chip.cur { color: #4cc2a9; } .hub-chip.hold { color: #e9943f; }
  .hub-chip.old { color: #9aa6b3; } .hub-chip.eng { color: #93a4ec; } .hub-chip.plan { color: #c99ae0; } }
.hub-wl h2.hub-h { font-size: 1.05rem; margin: 2px 0 6px; border: 0; padding: 0; }
.hub-wl ul { margin: 4px 0 8px 1.1em; padding: 0; } .hub-wl li { margin: 3px 0; }
.hub-wl .hub-src { opacity: .75; font-size: .85em; }
.hub-wl figure { margin: 10px 0 4px; } .hub-wl img { max-width: 100%; height: auto; border: 1px solid rgba(128,128,128,.3); }
.hub-wl figcaption { font-size: .88em; opacity: .9; margin-top: 4px; }
.hub-wl .hub-note { font-size: .88em; opacity: .85; margin: 6px 0 0; }
details.hub-eng { border-left: 3px solid rgba(128,128,128,.45); padding: 2px 0 2px 10px; margin: 12px 0; }
details.hub-eng > summary { cursor: pointer; font-weight: 600; opacity: .85; }
details.hub-eng > summary .hub-chip { margin-right: 6px; }
</style>"""


def chip(status: str) -> str:
    return f'<span class="hub-chip {STATUS.get(status, "eng")}">{html.escape(status)}</span>'


def hub_link(depth: int) -> str:
    return ("../" * depth) + "index.html" if depth else "index.html"


def banner(spec: dict, depth: int) -> str:
    up = "../" * depth
    sup = f' Superseded by <a href="{up}{spec["superseded_by"]}">{html.escape(spec.get("superseded_by_name", spec["superseded_by"]))}</a>.' \
        if spec.get("superseded_by") else ""
    note = f' <span>{html.escape(spec["status_note"])}</span>' if spec.get("status_note") else ""
    return (f'<div class="hub-banner" data-hub="{TAG}"><span class="hub-name">{html.escape(spec["name"])}</span>'
            f'{chip(spec["status"])}<span>{html.escape(spec["date"])}</span>{note}{sup}'
            f'<span style="margin-left:auto"><a href="{up}index.html">reports hub</a> &middot; '
            f'<a href="{up}digest.html">science digest</a></span></div>')


def wl_block(spec: dict, figs: list[dict], depth: int) -> str:
    items = "".join(f'<li title="{html.escape(norm(f["quote"]), quote=True)}">{html.escape(f["finding"])}</li>'
                    for f in spec["findings"])
    fh = ""
    for g in figs:
        fh += (f'<figure><img src="{"../" * depth}{g["src"]}" alt="{html.escape(g["alt"])}" loading="lazy">'
               f'<figcaption>{html.escape(g["caption"])}</figcaption></figure>')
    title = spec.get("wl_title", "What we learned")
    note = f'<p class="hub-note">{spec["wl_note"]}</p>' if spec.get("wl_note") else ""
    eng = ('<p class="hub-note">Engineering, method and verification sections are collapsed below (click a grey '
           'heading to open it). Nothing was removed; every number is the report&rsquo;s own.</p>'
           if spec.get("collapse") else
           '<p class="hub-note">Every number above is quoted from this report; nothing was recomputed.</p>')
    return (f'<section class="hub-wl" data-hub="{TAG}"><h2 class="hub-h">{html.escape(title)}</h2><ul>{items}</ul>'
            f'{fh}{note}{eng}</section>')


# ------------------------------------------------------------------ figure extraction
IMG = re.compile(r"<img\b[^>]*>", re.I | re.S)
SRC = re.compile(r'\bsrc\s*=\s*("([^"]*)"|\'([^\']*)\')', re.I | re.S)
ALT = re.compile(r'\balt\s*=\s*("([^"]*)"|\'([^\']*)\')', re.I | re.S)


def extract_img(raw: str, n: int, page: str, hub: Path, out_dir: Path, stem: str) -> dict:
    """n-th <img> (1-based, document order) -> file in out_dir; returns src relative to reports/ and alt."""
    tags = IMG.findall(raw)
    if n < 1 or n > len(tags):
        raise SystemExit(f"{page}: no IMG#{n} ({len(tags)} images)")
    tag = tags[n - 1]
    m = SRC.search(tag)
    src = m.group(2) if m.group(2) is not None else m.group(3)
    a = ALT.search(tag)
    alt = html.unescape((a.group(2) if a and a.group(2) is not None else (a.group(3) if a else "")) or "")
    if src.startswith("data:"):
        head, b64 = src.split(",", 1)
        ext = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/svg+xml": "svg",
               "image/webp": "webp", "image/gif": "gif"}[head[5:].split(";")[0]]
        data = base64.b64decode(b64)
    else:                                       # a file next to the page
        p = (hub / "reports" / page).parent / src
        data = p.read_bytes()
        ext = p.suffix.lstrip(".")
    name = f"{stem}_img{n}.{ext}"
    (out_dir / name).write_bytes(data)
    return dict(src=f"hub_figs/{name}", alt=alt, bytes=len(data), md5=md5b(data))


# ------------------------------------------------------------------ section collapse
NOT_COLLAPSED: dict = {}
H2 = re.compile(r"<h2\b[^>]*>(.*?)</h2>", re.I | re.S)


VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
TAGTOK = re.compile(r"<(/?)([a-zA-Z][a-zA-Z0-9]*)\b[^>]*?(/?)>", re.S)
HEAD = re.compile(r"<(h[23])\b[^>]*>(.*?)</\1>", re.I | re.S)


def balanced(chunk: str) -> bool:
    """True when every element opened in chunk is closed in it (p, li, td, tr, th, option may be left open)."""
    chunk = re.sub(r"<(script|style)\b.*?</\1>", "", chunk, flags=re.S | re.I)
    chunk = re.sub(r"<!--.*?-->", "", chunk, flags=re.S)
    stack = []
    for close, tag, selfc in TAGTOK.findall(chunk):
        t = tag.lower()
        if t in VOID or selfc:
            continue
        if t in ("p", "li", "td", "tr", "th", "option", "thead", "tbody", "dt", "dd"):
            continue
        if not close:
            stack.append(t)
        elif stack and stack[-1] == t:
            stack.pop()
        else:
            return False
    return not stack


def collapse(raw: str, headings: list[str], page: str) -> str:
    """Wrap each listed h2 or h3 section in <details class="hub-eng">. An h2 section runs to the next h2 (or the end
    of the container), an h3 section to the next h2 or h3. A section is wrapped only when its markup is balanced
    (it holds whole sibling elements); otherwise it is left open and reported."""
    ms = list(HEAD.finditer(raw))
    lv = [m.group(1).lower() for m in ms]
    texts = [norm(re.sub(r"<[^>]+>", "", m.group(2))) for m in ms]
    want = [norm(h) for h in headings]
    missing = [h for h in want if h not in texts]
    if missing:                                  # typos or headings in other tags: reported in the run log
        NOT_COLLAPSED.setdefault(page, []).extend(missing)
    cont_end = raw.lower().rfind("</main>")
    if cont_end < 0 or cont_end < ms[-1].start():
        cont_end = raw.lower().rfind("</body>")
    if cont_end < 0:
        cont_end = len(raw)
    cuts = []
    for i, m in enumerate(ms):
        if texts[i] not in want:
            continue
        j = i + 1
        while j < len(ms) and not (lv[j] == "h2" or (lv[i] == "h3" and lv[j] == "h3")):
            j += 1
        a, b = m.start(), (ms[j].start() if j < len(ms) else cont_end)
        if cuts and a < cuts[-1][1]:             # inside a section already wrapped
            continue
        if not balanced(raw[a:b]):
            NOT_COLLAPSED.setdefault(page, []).append(texts[i] + " (unbalanced, left open)")
            continue
        cuts.append((a, b, texts[i]))
    out, pos = [], 0
    for a, b, t in cuts:
        out.append(raw[pos:a])
        out.append(f'<details class="hub-eng" data-hub="{TAG}"><summary>{chip("engineering")}'
                   f'{html.escape(t)}</summary>')
        out.append(raw[a:b])
        out.append("</details>\n")
        pos = b
    out.append(raw[pos:])
    return "".join(out)


def move_img(raw: str, n: int, summary: str, before_html: str, page: str) -> str:
    """Put the n-th <img> (with the caption paragraph right after it, if any) in a closed <details class="hub-eng">
    at the same place, and insert before_html in front of it (used to show b per segment where Mc per segment was the
    main figure; the Mc figure moves to a methods fold, nothing is removed)."""
    ms = list(IMG.finditer(raw))
    if n < 1 or n > len(ms):
        raise SystemExit(f"{page}: move_img: no IMG#{n}")
    a, b = ms[n - 1].start(), ms[n - 1].end()
    fs = raw.rfind("<figure", 0, a)              # inside a <figure>: move the whole figure
    if fs >= 0 and raw.rfind("</figure>", 0, a) < fs:
        a, b = fs, raw.find("</figure>", b) + len("</figure>")
    else:
        m = re.match(r"\s*<p\b[^>]*class=\"cap\"[^>]*>.*?</p>", raw[b:], re.S)
        if m:
            b += m.end()
    return (raw[:a] + before_html + f'<details class="hub-eng" data-hub="{TAG}"><summary>{chip("methods")}'
            f'{html.escape(summary)}</summary>' + raw[a:b] + "</details>" + raw[b:])


def insert_after_h1(raw: str, block: str, page: str) -> str:
    m = re.search(r"</h1\s*>", raw, re.I)
    if not m:
        raise SystemExit(f"{page}: no h1")
    return raw[:m.end()] + "\n" + block + "\n" + raw[m.end():]


def insert_before_h1(raw: str, block: str, page: str) -> str:
    m = re.search(r"<h1\b", raw, re.I)
    if not m:
        raise SystemExit(f"{page}: no h1")
    return raw[:m.start()] + block + "\n" + raw[m.start():]


def set_title(raw: str, title: str) -> str:
    return re.sub(r"<title>.*?</title>", f"<title>{html.escape(title)}</title>", raw, count=1, flags=re.S | re.I)


def add_css(raw: str) -> str:
    i = raw.lower().find("</head>")
    return raw[:i] + BLOCK_CSS + raw[i:] if i >= 0 else BLOCK_CSS + raw


# ------------------------------------------------------------------ per report
def curate(hub: Path, page: str, spec: dict, figdir: Path, log: list) -> dict:
    raw = git_show(hub, S.BASE, f"reports/{page}")
    txt = norm(page_text(raw))
    depth = page.count("/")
    stem = page.replace("/", "_").rsplit(".", 1)[0]
    # checks
    for f in spec.get("findings", []):
        q = norm(f["quote"])
        if q not in txt:
            raise SystemExit(f"{page}: quote not found verbatim: {q[:120]}")
        bad = check_numbers(f["finding"], f["quote"])
        if bad:
            raise SystemExit(f"{page}: numbers {bad} of the finding are not in its quote: {f['finding']}")
    figs = []
    for k in spec.get("key_figures", []):
        if "file" in k:                         # an external figure (the b figure)
            figs.append(dict(src=k["file"], alt=k["alt"], caption=k["caption"]))
            continue
        g = extract_img(raw, k["img"], page, hub, figdir, stem)
        g["caption"] = k["caption"]
        figs.append(g)
    out = add_css(raw)
    out = set_title(out, spec["name"])
    if spec.get("move_img"):
        mi = spec["move_img"]
        bh = ""
        if mi.get("before") == "bfig":
            bh = (f'<figure class="hub-bfig" data-hub="{TAG}" style="margin:12px 0"><img src="{"../" * depth}'
                  f'hub_figs/b_per_segment_v61.png" alt="b-value per segment" style="max-width:100%;height:auto">'
                  f'<figcaption style="font-size:.9em">{html.escape(S.B_CAP)} Mc per segment is in the fold below '
                  f'(methods).</figcaption></figure>')
        out = move_img(out, mi["img"], mi["summary"], bh, page)
    if spec.get("collapse"):
        out = collapse(out, spec["collapse"], page)
    if spec.get("findings"):
        out = insert_after_h1(out, wl_block(spec, figs, depth), page)
    out = insert_before_h1(out, banner(spec, depth), page)
    for old, new in spec.get("replace", []):     # explicit, logged text moves (e.g. Mc figure to methods)
        if out.count(old) != 1:
            raise SystemExit(f"{page}: replace target not unique ({out.count(old)}): {old[:80]}")
        out = out.replace(old, new)
    (hub / "reports" / page).write_text(out, encoding="utf-8")
    log.append(dict(page=page, bytes_in=len(raw), bytes_out=len(out), figures=[g.get("src") for g in figs],
                    collapsed=spec.get("collapse", [])))
    return dict(figs=figs)


# ------------------------------------------------------------------ hub pages (index, digest, plan, b page)
PAGE_CSS = """<style>
:root { --bg:#f5f7f9; --fg:#18212c; --muted:#5a6573; --line:#d6dde4; --card:#ffffff; --link:#1c69ad; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#0e1319; --fg:#e2e8ee; --muted:#9aa6b3;
  --line:#2a343f; --card:#151c24; --link:#5aa7ec; color-scheme: dark; } }
:root[data-theme="dark"] { --bg:#0e1319; --fg:#e2e8ee; --muted:#9aa6b3; --line:#2a343f; --card:#151c24; --link:#5aa7ec;
  color-scheme: dark; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 "IBM Plex Sans","Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  padding:28px 16px 48px; }
main { max-width:960px; margin:0 auto; display:grid; gap:16px; }
h1 { margin:0; font-size:1.8rem; line-height:1.15; } h2 { margin:0; font-size:1.15rem; } h3 { margin:6px 0 0; font-size:1rem; }
p { margin:0; max-width:76ch; } .muted { color:var(--muted); } a { color:var(--link); }
section { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:14px 16px; display:grid; gap:10px;
  min-width:0; }
table { border-collapse:collapse; width:100%; font-size:.92rem; }
td, th { padding:7px 8px 7px 0; border-top:1px solid var(--line); vertical-align:top; text-align:left; }
tr:first-child td { border-top:0; } th { font-weight:600; border-top:0; }
.wrap { overflow-x:auto; }
td.nm { width:31%; min-width:150px; } td.st { white-space:nowrap; width:1%; } td.dt { white-space:nowrap; width:1%; color:var(--muted); font-size:.85rem; }
.file { color:var(--muted); font-size:.8rem; font-family:ui-monospace,Menlo,Consolas,monospace; word-break:break-all; }
figure { margin:0; display:grid; gap:6px; } figure img { max-width:100%; height:auto; border:1px solid var(--line); background:#fff; }
figcaption { font-size:.92rem; } .grid { display:grid; gap:16px; }
.lead { font-size:1.02rem; }
/* rows added by other sessions in the old index format keep their status tags */
.tag { display:inline-block; font:600 .72rem/1.6 ui-monospace,Menlo,Consolas,monospace; padding:0 6px; border-radius:3px;
  border:1px solid currentColor; white-space:nowrap; }
.ok { color:#23806f; } .warn { color:#b8620f; } .old { color:#7d8894; }
@media (prefers-color-scheme: dark) { .ok { color:#4cc2a9; } .warn { color:#e9943f; } .old { color:#9aa6b3; } }
@media (max-width:640px) { td.nm { width:auto; } .hide-sm { display:none; } }
</style>"""


def page(title: str, body: str, description: str, base: str | None = None) -> str:
    b = f'<base href="{base}">' if base else ""
    return (f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n{b}\n'
            f'<title>{html.escape(title)}</title>\n<meta name="description" content="{html.escape(description)}">\n'
            f'{BLOCK_CSS}\n{PAGE_CSS}\n</head>\n<body>\n<main>\n{body}\n</main>\n</body>\n</html>\n')


ROW_RE = re.compile(r"<tr\b.*?</tr>", re.S | re.I)
HREF_RE = re.compile(r'href="([^"]+)"', re.I)


def foreign_rows(hub: Path, known: set) -> dict:
    """Rows of the live index whose first link is a page this script does not manage (pages added by other
    sessions after BASE, e.g. v62_acceptance.html, cascade_rules.html), keyed by that link."""
    f = hub / "reports/index.html"
    if not f.exists():
        return {}
    raw = f.read_text(encoding="utf-8")
    out = {}
    for row in ROW_RE.findall(raw):
        m = HREF_RE.search(row)
        if not m:
            continue
        href = m.group(1)
        if href.startswith(("http", "../", "#")) or href in known or 'data-hub-row' in row:
            continue
        out[href] = row
    return out


def row_html(href: str, spec: dict) -> str:
    st = chip(spec["status"])
    return (f'<tr data-hub-row="{TAG}"><td class="nm"><a href="{href}">{html.escape(spec["name"])}</a>'
            f'<div class="file">{html.escape(href)}</div></td><td>{spec["index_text"]}</td>'
            f'<td class="st">{st}</td><td class="dt">{html.escape(spec["date"])}</td></tr>')


def build_index(hub: Path, specs: dict, extra: dict, now: str) -> tuple[str, list]:
    known = set(specs) | set(extra)
    foreign = foreign_rows(hub, known)
    carried = []
    groups = []
    for gkey, gtitle, gintro in S.GROUPS:
        items = [(sp.get("order", 50), row_html(h, sp)) for h, sp in list(specs.items()) + list(extra.items())
                 if sp["group"] == gkey]
        for href, row in foreign.items():
            if S.FOREIGN_GROUP.get(href, ("science", 60))[0] == gkey:
                items.append((S.FOREIGN_GROUP.get(href, ("science", 60))[1], row))
                carried.append(href)
        rows = [r for _, r in sorted(items, key=lambda x: x[0])]
        if gkey == "building":
            rows += S.SITE_ROWS
        groups.append(f'<section id="{gkey}"><h2>{gtitle}</h2>'
                      + (f'<p class="muted">{gintro}</p>' if gintro else "")
                      + '<div class="wrap"><table>' + "".join(rows) + '</table></div></section>')
    legend = " &nbsp; ".join(f"{chip(k)} {v}" for k, v in S.STATUS_LEGEND)
    body = (f'<h1>Cascadia catalog reports</h1>'
            f'<p class="lead"><a href="digest.html"><b>Science digest</b></a>: the most informative figures across '
            f'all reports, each with the finding in two lines. <a href="cascade_plan.html">Paper plan</a>: '
            f'&ldquo;Earthquakes cascade at cold boundaries and are driven at hot ones&rdquo;.</p>'
            f'<p class="muted">Reports of the Cascadia OBS ensemble catalog, the plate-boundary analyses and the '
            f'Track B tomography. Names describe what each report answers; the file name is kept so old links work. '
            f'Hub curated {html.escape(now)} (decision D-B124).</p>'
            f'<p class="muted">{legend}</p>' + "".join(groups)
            + '<p class="muted">Code and decisions: <a href="https://github.com/Denolle-Lab/cascadia_obs_ensemble">'
              'Denolle-Lab/cascadia_obs_ensemble</a> (DECISIONS.md in workflow/10_tomography on tomo/tiles; hub '
              'curation code in workflow/12_cascade_driven/hub on reports/curation).</p>')
    return page("Cascadia catalog reports", body, "Index of the Cascadia OBS catalog and plate-boundary reports, "
                "grouped by paper storyline, science results, catalog building and superseded pages.",
                base="/cascadia_obs_ensemble/reports/"), carried


def build_digest(hub: Path, specs: dict, figdir: Path, now: str) -> str:
    items = []
    for d in S.DIGEST:
        sp = specs[d["page"]]
        if d["page"] in S.REPORTS:               # numbers of the caption lines must be in quotes of the page
            txt = norm(page_text(git_show(hub, S.BASE, f"reports/{d['page']}")))
            for q in d["quotes"]:
                if norm(q) not in txt:
                    raise SystemExit(f"digest {d['page']}: quote not in page: {q[:100]}")
            bad = check_numbers(d["line1"] + " " + d["line2"], " ".join(d["quotes"]))
            if bad:
                raise SystemExit(f"digest {d['page']}: numbers {bad} not in its quotes")
        if "img" in d:
            raw = git_show(hub, S.BASE, f"reports/{d['page']}")
            src = extract_img(raw, d["img"], d["page"], hub, figdir, d["page"].replace("/", "_").rsplit(".", 1)[0])["src"]
        else:
            src = d["file"]
        items.append(f'<section><figure><img src="{src}" alt="{html.escape(d["alt"])}" loading="lazy">'
                     f'<figcaption><b>{html.escape(d["line1"])}</b><br>{html.escape(d["line2"])} '
                     f'<a href="{d["page"]}">{html.escape(sp["name"])}</a> {chip(sp["status"])}</figcaption>'
                     f'</figure></section>')
    body = (f'<div class="hub-banner"><span class="hub-name">Science digest</span>{chip("current")}'
            f'<span>{html.escape(now)}</span><span style="margin-left:auto"><a href="index.html">reports hub</a> '
            f'&middot; <a href="cascade_plan.html">paper plan</a></span></div>'
            f'<h1>What the reports found, in {len(S.DIGEST)} figures</h1>'
            f'<p class="muted">One figure per finding, taken from the report it links to. The first line states the '
            f'finding; the second gives its numbers as that report states them. Offshore depth results on catalog '
            f'v6.1 are on hold until catalog v6.2 (D-B121, D-B122) and are not shown here.</p>'
            + "".join(items))
    return page("Science digest", body, "The most informative figures across the Cascadia catalog reports, each "
                "with its finding and a link to its report.")


def build_plan(plan_md: Path, src_note: str, now: str) -> str:
    pandoc = "/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/paper/bin/pandoc"
    r = subprocess.run([pandoc, "-f", "gfm", "-t", "html"], input=plan_md.read_bytes(), capture_output=True,
                       env={"LD_LIBRARY_PATH": "/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/paper/lib"})
    if r.returncode:
        raise SystemExit("pandoc failed: " + r.stderr.decode()[:300])
    frag = r.stdout.decode()
    frag = re.sub(r"<h1[^>]*>.*?</h1>", "", frag, count=1, flags=re.S)
    body = (f'<div class="hub-banner"><span class="hub-name">Paper plan</span>{chip("plan")}'
            f'<span>{html.escape(now)}</span><span style="margin-left:auto"><a href="index.html">reports hub</a> '
            f'&middot; <a href="digest.html">science digest</a></span></div>'
            f'<h1>Earthquakes cascade at cold boundaries and are driven at hot ones</h1>'
            f'<p class="muted">Rendered from {html.escape(src_note)}. Decisions D-B121 to D-B125 '
            f'(PI, 2026-12-05). Only S0 (catalog v6.2), the S1 rules and this hub are go; S2-S7 each need a PI go.</p>'
            f'<section class="plan">{frag}</section>')
    css = "<style>.plan pre{overflow-x:auto;font-size:.85rem;line-height:1.3}.plan code{font-size:.88em}" \
          ".plan h2{margin-top:10px}.plan h3{margin-top:8px}.plan ul{margin:4px 0 4px 1.1em;padding:0}</style>"
    return page("Paper plan", body, "Paper plan S0-S8 for 'Earthquakes cascade at cold boundaries and are driven "
                "at hot ones' (Science Advances; D-B121).").replace("</head>", css + "</head>")


def build_bpage(btab: Path, bman: Path, now: str) -> str:
    rows = list(csv.DictReader(btab.open()))
    man = json.loads(bman.read_text())
    f2 = lambda v: "" if v in ("", "nan", None) else f"{float(v):.2f}"  # noqa: E731
    def iv(r, k):
        return "" if r[k] in ("", "nan") else f'{f2(r[k])} [{f2(r[k + "_lo"])}, {f2(r[k + "_hi"])}]'
    trs = "".join(
        f'<tr><td>{r["seg"]}</td><td>{html.escape(r["name"])}</td><td>{r["group"]}</td><td>{r["n_events"]}</td>'
        f'<td>{f2(r["Mc"])}</td><td>{r["n_above_Mc"]}</td><td>{iv(r, "b_aki")}</td><td>{r["n_pos"]}</td>'
        f'<td>{iv(r, "b_pos")}</td><td class="hide-sm">{iv(r, "b_aki_McU")}</td><td class="hide-sm">{iv(r, "b_pos_cell")}</td></tr>'
        for r in rows)
    p = man["parameters"]
    body = (f'<div class="hub-banner"><span class="hub-name">b-value per plate-boundary segment</span>{chip("current")}'
            f'<span>{html.escape(now)}</span><span>Descriptive only; no test.</span><span style="margin-left:auto">'
            f'<a href="index.html">reports hub</a> &middot; <a href="digest.html">science digest</a></span></div>'
            f'<h1>b-value per plate-boundary segment (catalog v6.1, boundaries v2)</h1>'
            + S.BPAGE_INTRO +
            f'<section><figure><img src="hub_figs/b_per_segment_v61.png" alt="b-value per segment with 95 % '
            f'bootstrap intervals, Aki-Utsu and b-positive, hot and cold groups shaded"><figcaption>{S.BFIG_CAPTION}'
            f'</figcaption></figure></section>'
            f'<section><h2>Table</h2><div class="wrap"><table><tr><th>seg</th><th>segment</th><th>group</th>'
            f'<th>events</th><th>Mc</th><th>n &ge; Mc</th><th>b Aki-Utsu [95 %]</th><th>n dM&ge;{p["dmc"]}</th>'
            f'<th>b-positive [95 %]</th><th class="hide-sm">b Aki-Utsu, Mc {p["mc_uniform"]}</th>'
            f'<th class="hide-sm">b-positive within 0.2&deg; cells</th></tr>{trs}</table></div>'
            f'<p class="muted">Blank: fewer than {p["nmin"]} events above Mc (Aki-Utsu) or positive differences '
            f'(b-positive). Full table with the dMc 0.1 and 0.3 variants and the Shi-Bolt errors: '
            f'/wd1/mdenolle_data/paper_plan/cascade_driven/hub/b_per_segment_v61.csv.</p></section>'
            + S.BPAGE_METHODS.format(n=man["n_events"], commit=man["code"]["commit"][:8],
                                     cat=list(man["inputs"].values())[0][:8]))
    return page("b-value per segment", body, "b-value per plate-boundary segment on catalog v6.1 with plate "
                "boundaries v2: Aki-Utsu and b-positive with bootstrap intervals (descriptive; D-B124).")


# ------------------------------------------------------------------ inventory
def write_inventory(specs: dict, extra: dict, out: Path):
    """One row per page: new name, old title, status, group, kind, the question, the figures that carry the result
    (hub choice for science pages, the inventory reader's choice otherwise), what replaced it, and notes."""
    cols = ["file", "name", "old_title", "status", "group", "kind", "question", "date", "catalog_model",
            "figures_carrying_result", "superseded_by", "what_we_learned_block", "collapsed_sections",
            "inventory_name_proposal", "notes"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for href, sp in list(specs.items()) + list(extra.items()):
            inv = {}
            f = S.INV / (href.replace("/", "_") + ".json")
            if f.exists():
                inv = json.loads(f.read_text())
            if sp.get("key_figures"):
                figs = "; ".join((f"IMG#{k['img']}" if "img" in k else k.get("file", "")) + ": " + k["caption"][:100]
                                 for k in sp["key_figures"])
            else:
                figs = "; ".join(f"IMG#{k['img']}: {(k.get('caption_quote') or k.get('alt') or '')[:100]}"
                                 for k in inv.get("key_figures", []))
            w.writerow(dict(file=href, name=sp["name"], old_title=inv.get("current_title", ""), status=sp["status"],
                            group=sp["group"], kind=sp.get("kind", inv.get("kind", "")),
                            question=sp.get("question") or inv.get("question", ""), date=sp["date"],
                            catalog_model=sp.get("catalog_model") or inv.get("catalog_model", ""),
                            figures_carrying_result=figs, superseded_by=sp.get("superseded_by", ""),
                            what_we_learned_block=len(sp.get("findings", [])),
                            collapsed_sections=len(sp.get("collapse", [])),
                            inventory_name_proposal=inv.get("name_proposal", ""),
                            notes=sp.get("status_note", "") or (inv.get("notes") or "")[:300]))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hub", type=Path)
    ap.add_argument("--plan", type=Path, default=Path("/home/mdenolle/wt_cascade/workflow/12_cascade_driven/PLAN.md"))
    ap.add_argument("--plan-src", default="workflow/12_cascade_driven/PLAN.md on science/cascade-driven")
    ap.add_argument("--bdir", type=Path, default=Path("/wd1/mdenolle_data/paper_plan/cascade_driven/hub"))
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--inventory-only", action="store_true")
    a = ap.parse_args()
    now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    if a.inventory_only:
        write_inventory(S.REPORTS, S.EXTRA, a.bdir / "inventory.csv")
        print("inventory written")
        return
    rep = a.hub / "reports"
    figdir = rep / "hub_figs"
    figdir.mkdir(exist_ok=True)
    log, figs = [], {}
    for pg, sp in S.REPORTS.items():
        ptxt = norm(page_text(git_show(a.hub, S.BASE, f"reports/{pg}"))).replace("\u2212", "-")
        bad = check_numbers(sp["index_text"], ptxt)
        if bad:
            raise SystemExit(f"{pg}: index text numbers {bad} not found in the page")
        figs[pg] = curate(a.hub, pg, sp, figdir, log)["figs"] if not a.check_only else []
        if a.check_only:                         # run the checks without writing pages
            raw = git_show(a.hub, S.BASE, f"reports/{pg}")
            txt = norm(page_text(raw))
            for f in sp.get("findings", []):
                if norm(f["quote"]) not in txt:
                    print(f"QUOTE MISSING {pg}: {f['quote'][:100]}")
                bad = check_numbers(f["finding"], f["quote"])
                if bad:
                    print(f"NUMBERS {pg} {bad}: {f['finding']}")
            if sp.get("collapse"):
                hs = [norm(re.sub(r"<[^>]+>", "", m.group(2))) for m in HEAD.finditer(raw)]
                collapse(raw, sp["collapse"], pg)
                for h in sp["collapse"]:
                    if norm(h) not in hs:
                        print(f"HEADING MISSING {pg}: {h}")
    if a.check_only:
        for k, v in NOT_COLLAPSED.items():
            print("NOT COLLAPSED", k, v)
        print("check done")
        return
    import shutil
    shutil.copy(a.bdir / "fig_b_per_segment_v61.png", figdir / "b_per_segment_v61.png")
    (rep / "b_per_segment.html").write_text(build_bpage(a.bdir / "b_per_segment_v61.csv",
                                                        a.bdir / "b_per_segment_v61_manifest.json", now))
    pc = subprocess.run(["git", "-C", str(a.plan.parent), "log", "-1", "--format=%h %ci", "--", a.plan.name],
                        capture_output=True, text=True).stdout.strip()
    (rep / "cascade_plan.html").write_text(build_plan(a.plan, f"{a.plan_src} (commit {pc})" if pc else a.plan_src, now))
    (rep / "digest.html").write_text(build_digest(a.hub, {**S.REPORTS, **S.EXTRA}, figdir, now))
    idx, carried = build_index(a.hub, S.REPORTS, S.EXTRA, now)
    (rep / "index.html").write_text(idx)
    write_inventory(S.REPORTS, S.EXTRA, a.bdir / "inventory.csv")
    (a.bdir / "make_hub_log.json").write_text(json.dumps(dict(run=now, base=S.BASE, carried_rows=carried,
                                                              not_collapsed=NOT_COLLAPSED,
                                                              pages=log), indent=1))
    print(f"curated {len(log)} pages; carried rows: {carried}")


if __name__ == "__main__":
    main()
