"""Knowledge base: a local embedding index over a project's notes, decision logs and reports.

Commands
  python -m seismo_agents.kb build  --config kb.yaml [--index DIR] [--full] [--backend fastembed|hash]
  python -m seismo_agents.kb search "query" --index DIR [-k 8] [--filter KEY=VALUE ...]
        [--mode hybrid|dense|lexical] [--max-per-file 3] [--snippet 600] [--format json|text]
  python -m seismo_agents.kb info   --index DIR
  python -m seismo_agents.kb eval   --index DIR --queries queries.yaml [-k 5] [--min-hit-rate R]

Everything runs on this machine. The only network access is the first download of the open
embedding model (default BAAI/bge-small-en-v1.5 through fastembed, ONNX on CPU). Text never leaves
the machine. The `hash` backend needs no download (deterministic token hashing; tests, offline).

Config (YAML): sources (files, folders or globs, each with a type, a privacy label and a format),
chunking (max_chars, overlap_chars), id_patterns (ids recorded per chunk, e.g. decision ids),
privacy_rules (raise a chunk's label when its path or text matches), embedding (backend, model).
Chunking: markdown and HTML by headings, LaTeX by sections, JSON Lines by record, PDF by page,
plain text by paragraphs; long sections are split by paragraph with an overlap. Metadata per chunk:
path, section (last heading, record fields, page or line range), heading path, first line, source,
source type, privacy label, date (first ISO date in the heading, text or record; else the file's
modification date), ids found (id_patterns), file sha256.

Index directory: chunks.parquet (text and metadata), vectors.npy (unit vectors, one row per
chunk), lexical.npz and vocab.json (BM25 term counts), manifest.json (file hashes for incremental
rebuilds, settings, counts, timings). A rebuild re-embeds only files whose sha256 changed.

Search is hybrid: cosine similarity on the embeddings and BM25 on tokens that keep ids whole
("D-B122", "v0.4.2"), fused by reciprocal rank. A query that contains an id-like token gives the
lexical ranking more weight. In hybrid and lexical mode, a query that contains an id of id_patterns
puts the entry whose own heading starts with that id first (field "entry": true), ahead of chunks
that only mention it.
Chunks with identical text in several files (staging copies, mirrors) are returned once; the other
copies are listed in "also_in". Every result carries path#section, source type and privacy label.

Privacy: the index holds full text. Build refuses to write an index inside a git work tree when
any label is not "public" (override: allow_index_in_git: true). Respect the labels when quoting.
Privacy rules are matched on the heading path, the section and the text of each chunk. With
privacy_scope: section (default) a label raised on one chunk applies to every chunk of the same
section or record (one long JSON record or markdown section split in parts is labelled as a whole);
privacy_scope: chunk labels each chunk on its own.

Lesson: L012 (record the source and version of every input) applies to the index as well: the
manifest records each file's hash, the model and the settings.
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import hashlib
import html as _html
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd
import yaml

from seismo_agents import __version__
from seismo_agents._common import EXIT_ERROR, EXIT_FAIL, EXIT_OK, emit, now_iso, sha256

SCHEMA = "seismo-agents/kb/1"
CHUNKS, VECTORS, LEXICAL, VOCAB, MANIFEST = "chunks.parquet", "vectors.npy", "lexical.npz", "vocab.json", "manifest.json"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_INCLUDE = ["*.md", "*.markdown", "*.txt", "*.html", "*.htm", "*.jsonl", "*.pdf", "*.tex"]
DEFAULT_ID_PATTERNS = [r"\bD-[A-Z]{1,2}\d{2,4}\b"]
FORMATS = ("markdown", "html", "latex", "text", "jsonl", "pdf")
HASH_DIM = 512
BM25_K1, BM25_B = 1.2, 0.75
RRF_K = 60
ENTRY_BONUS = 1.0           # added to the fused score of an entry whose heading starts with a queried id
PART_RE = re.compile(r"\s\(part \d+\)$")
FILTER_ALIASES = {"type": "source_type", "id": "ids", "file": "path"}
DATE_RE = re.compile(r"\b(20\d{2}|19\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-_/][a-z0-9]+)*")
SPLIT_RE = re.compile(r"[.\-_/]")
STOPWORDS = frozenset("""a an and are as at be by for from has have in is it its of on or that the this to was were
will with which what why when where who how not no but if then than so do does did can could should would
we our you your they their there here into about over under""".split())


# ----------------------------------------------------------------------------- config
def load_config(path: str | Path) -> dict[str, Any]:
    """Read and check a kb config; resolve relative paths against the config file's folder."""
    p = Path(path).expanduser().resolve()
    cfg = yaml.safe_load(p.read_text()) or {}
    if not isinstance(cfg, dict) or not cfg.get("sources"):
        raise ValueError(f"{p}: config needs a non-empty 'sources' list")
    base = p.parent
    cfg["_path"] = str(p)
    cfg["_base"] = str(base)
    emb = cfg.setdefault("embedding", {})
    emb.setdefault("backend", "fastembed")
    emb.setdefault("model", DEFAULT_MODEL if emb["backend"] == "fastembed" else f"hash-{HASH_DIM}")
    emb.setdefault("cache_dir", "~/.cache/seismo-agents/fastembed")
    emb.setdefault("batch_size", 64)
    emb.setdefault("threads", None)
    if "query_prefix" not in emb:
        m = str(emb["model"]).lower()
        emb["query_prefix"] = BGE_QUERY_PREFIX if ("bge-" in m and "-en" in m) else ""
    ch = cfg.setdefault("chunking", {})
    ch.setdefault("max_chars", 1800)
    ch.setdefault("overlap_chars", 200)
    ch.setdefault("min_chars", 40)
    if ch["overlap_chars"] >= ch["max_chars"]:
        raise ValueError("chunking.overlap_chars must be smaller than chunking.max_chars")
    cfg.setdefault("id_patterns", DEFAULT_ID_PATTERNS)
    cfg.setdefault("privacy_rules", [])
    cfg.setdefault("privacy_scope", "section")
    if cfg["privacy_scope"] not in ("section", "chunk"):
        raise ValueError("privacy_scope must be 'section' or 'chunk'")
    cfg.setdefault("allow_index_in_git", False)
    names = set()
    for i, s in enumerate(cfg["sources"]):
        if not isinstance(s, dict) or not s.get("paths"):
            raise ValueError(f"source {i}: needs 'paths'")
        s.setdefault("name", f"source{i}")
        if s["name"] in names:
            raise ValueError(f"duplicate source name {s['name']!r}")
        names.add(s["name"])
        s.setdefault("type", s["name"])
        s.setdefault("privacy", "internal")
        s.setdefault("format", "auto")
        if s["format"] not in ("auto",) + FORMATS:
            raise ValueError(f"source {s['name']}: format must be auto or one of {FORMATS}")
        s.setdefault("include", DEFAULT_INCLUDE)
        s.setdefault("exclude", [])
        s.setdefault("max_bytes", 20_000_000)
        s.setdefault("jsonl", {})
        if isinstance(s["paths"], str):
            s["paths"] = [s["paths"]]
    for r in cfg["privacy_rules"]:
        if not r.get("label") or not (r.get("path_regex") or r.get("text_regex")):
            raise ValueError("each privacy rule needs a label and a path_regex or text_regex")
    idx = cfg.get("index_dir")
    cfg["index_dir"] = str(_abs(idx, base)) if idx else None
    return cfg


def _abs(p: str, base: Path) -> Path:
    """${VAR} and $VAR from the environment, the site config or the built-ins (site.py,
    SEISMO_PLUGIN_ROOT included); a variable set nowhere raises SiteConfigError instead of
    staying in the path as written."""
    from .site import expand
    q = Path(expand(str(p), f"kb config path {p}")).expanduser()
    return q if q.is_absolute() else (base / q)


def _settings_key(cfg: dict[str, Any]) -> str:
    """Settings that change chunks or vectors: a change forces a full re-embed."""
    emb = cfg["embedding"]
    key = {"backend": emb["backend"], "model": emb["model"], "chunking": cfg["chunking"], "v": 1}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def _chunk_key(src: dict[str, Any]) -> str:
    key = {"format": src["format"], "jsonl": src.get("jsonl", {})}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- source files
def _is_glob(s: str) -> bool:
    return any(c in s for c in "*?[")


def _match_any(path: str, patterns: Iterable[str]) -> bool:
    name = os.path.basename(path)
    return any(fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(name, pat) for pat in patterns)


def iter_source_files(src: dict[str, Any], base: Path) -> Iterator[Path]:
    """Files of one source: explicit files, globs (recursive **), or folders filtered by include."""
    seen = set()
    for entry in src["paths"]:
        entry_s = str(_abs(entry, base))
        if _is_glob(entry_s):
            cands = [Path(p) for p in sorted(glob.glob(entry_s, recursive=True))]
        elif os.path.isdir(entry_s):
            cands = []
            for root, dirs, files in os.walk(entry_s):
                dirs.sort()
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for f in sorted(files):
                    fp = os.path.join(root, f)
                    if _match_any(fp, src["include"]):
                        cands.append(Path(fp))
        else:
            cands = [Path(entry_s)]
        for c in cands:
            cs = str(c)
            if cs in seen or not c.is_file() or _match_any(cs, src["exclude"]):
                continue
            seen.add(cs)
            yield c


def detect_format(path: Path, declared: str = "auto") -> str:
    if declared != "auto":
        return declared
    ext = path.suffix.lower()
    return {".md": "markdown", ".markdown": "markdown", ".html": "html", ".htm": "html", ".tex": "latex",
            ".jsonl": "jsonl", ".pdf": "pdf"}.get(ext, "text")


# ----------------------------------------------------------------------------- text conversion
class _HTMLText(HTMLParser):
    """HTML to markdown-like text: headings become '#' lines, block tags become line breaks;
    script, style, svg, noscript, template and math content is dropped; of <head>, only <title>
    is kept (as the page title)."""
    SKIP = {"script", "style", "svg", "noscript", "template", "math"}
    BLOCK = {"p", "div", "li", "tr", "br", "section", "article", "table", "ul", "ol", "pre", "blockquote",
             "dd", "dt", "figcaption", "header", "footer", "main", "nav", "details", "summary", "hr", "caption"}
    END_PARA = {"p", "div", "section", "article", "table", "ul", "ol", "pre", "blockquote", "details"}
    HEAD = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.title: list[str] = []
        self.skip = 0
        self.in_head = self.in_title = self.in_heading = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "head":
            self.in_head = True
        elif tag == "title":
            self.in_title = True
        elif self.skip or self.in_head:
            return
        elif tag in self.HEAD:
            self.in_heading = True
            self.out.append("\n\n" + "#" * self.HEAD[tag] + " ")
        elif tag in ("td", "th"):
            self.out.append(" | ")
        elif tag in self.BLOCK:
            self.out.append(" " if self.in_heading else "\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag == "head":
            self.in_head = False
        elif tag == "title":
            self.in_title = False
        elif self.skip or self.in_head:
            return
        elif tag in self.HEAD:
            self.in_heading = False
            self.out.append("\n\n")
        elif tag in self.END_PARA:
            self.out.append("\n\n")

    def handle_data(self, data):
        if self.skip:
            return
        if self.in_title:
            self.title.append(data)
        elif not self.in_head:
            self.out.append(" ".join(data.split()) if self.in_heading else data)


def html_to_text(raw: str) -> tuple[str, str]:
    """(markdown-like text, page title)."""
    p = _HTMLText()
    try:
        p.feed(raw)
        p.close()
    except Exception:      # malformed HTML: fall back to tag stripping
        return re.sub(r"<[^>]+>", " ", _html.unescape(raw)), ""
    text = "".join(p.out)
    lines = []
    for line in text.splitlines():
        s = re.sub(r"[ \t ]+", " ", line).strip()
        if s.startswith("#"):
            s = re.sub(r"^(#+)\s*\n?\s*", r"\1 ", s)
            if re.fullmatch(r"#+\s*", s):
                continue
        lines.append(s)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return text, " ".join("".join(p.title).split())


_LATEX_HEADS = {"part": 1, "chapter": 1, "section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}


def latex_to_text(raw: str) -> str:
    """LaTeX to markdown-like text: sectioning commands become headings; comments are dropped."""
    out = []
    for line in raw.splitlines():
        line = re.sub(r"(?<!\\)%.*$", "", line)
        m = re.match(r"\s*\\(part|chapter|section|subsection|subsubsection|paragraph)\*?\{(.+)\}\s*$", line)
        if m:
            out.append("")
            out.append("#" * _LATEX_HEADS[m.group(1)] + " " + m.group(2).strip())
            out.append("")
        else:
            out.append(line.rstrip())
    return "\n".join(out)


def pdf_pages(path: Path) -> tuple[list[str], str]:
    """Text per page (pypdf, or pdftotext when pypdf is missing) and the document title."""
    try:
        from pypdf import PdfReader
    except ImportError:
        exe = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True)
        return exe.stdout.split("\f"), ""
    import logging
    logging.getLogger("pypdf").setLevel(logging.ERROR)      # malformed-PDF warnings are noise here
    reader = PdfReader(str(path))
    pages = []
    for pg in reader.pages:
        try:
            pages.append(pg.extract_text() or "")
        except Exception:
            pages.append("")
    title = ""
    try:
        title = str((reader.metadata or {}).get("/Title") or "")
    except Exception:
        pass
    return pages, title


# ----------------------------------------------------------------------------- chunking
@dataclass
class Para:
    text: str
    line0: int = -1
    line1: int = -1


@dataclass
class Chunk:
    path: str
    section: str
    heading_path: str
    text: str
    line_start: int = -1
    date: str = ""
    title: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def _clean_heading(h: str) -> str:
    h = re.sub(r"[*_`]+", "", h)
    h = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", h)
    return " ".join(h.split())


def split_markdown(text: str) -> list[tuple[list[str], list[Para], int]]:
    """Sections as (heading path, paragraphs, heading line or -1). Headings inside code fences
    are ignored."""
    sections: list[tuple[list[str], list[Para], int]] = []
    path: list[tuple[int, str]] = []
    buf: list[tuple[int, str]] = []
    in_fence = False
    hline = -1

    def flush() -> None:
        paras = paragraphs_from_lines(buf)
        if paras:
            sections.append(([h for _, h in path], paras, hline))
        buf.clear()

    for i, line in enumerate(text.splitlines(), start=1):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append((i, line))
            continue
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            flush()
            hline = i
            level = len(m.group(1))
            path = [(lv, h) for lv, h in path if lv < level] + [(level, _clean_heading(m.group(2)))]
        else:
            buf.append((i, line))
    flush()
    return sections


def paragraphs_from_lines(lines: list[tuple[int, str]]) -> list[Para]:
    """Group numbered lines into paragraphs separated by blank lines (code fences kept whole)."""
    paras: list[Para] = []
    cur: list[tuple[int, str]] = []
    in_fence = False
    for i, line in lines:
        if FENCE_RE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if cur:
                paras.append(Para("\n".join(t for _, t in cur).strip(), cur[0][0], cur[-1][0]))
                cur = []
            continue
        cur.append((i, line))
    if cur:
        paras.append(Para("\n".join(t for _, t in cur).strip(), cur[0][0], cur[-1][0]))
    return [p for p in paras if p.text]


def _split_long(p: Para, max_chars: int) -> list[Para]:
    """Split a paragraph longer than max_chars: by lines, then sentences, then words."""
    if len(p.text) <= max_chars:
        return [p]
    pieces: list[str] = []
    for unit_re in (r"\n", r"(?<=[.!?;])\s+", r"\s+"):
        units = [u for u in re.split(unit_re, p.text) if u.strip()]
        if len(units) > 1 and max(len(u) for u in units) <= max_chars:
            break
    else:
        units = [p.text[i:i + max_chars] for i in range(0, len(p.text), max_chars)]
    sep = "\n" if unit_re == r"\n" else " "
    cur = ""
    for u in units:
        if len(u) > max_chars:                     # one unit still too long: hard split
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.extend(u[i:i + max_chars] for i in range(0, len(u), max_chars))
            continue
        if cur and len(cur) + len(sep) + len(u) > max_chars:
            pieces.append(cur)
            cur = u
        else:
            cur = u if not cur else cur + sep + u
    if cur:
        pieces.append(cur)
    return [Para(t, p.line0, p.line1) for t in pieces]


def _tail(text: str, n: int) -> str:
    if n <= 0 or len(text) <= n:
        return "" if n <= 0 else text
    t = text[-n:]
    k = t.find(" ")
    return t[k + 1:] if 0 <= k < len(t) - 1 else t


def pack(paras: list[Para], max_chars: int, overlap: int) -> list[tuple[str, int, int]]:
    """Pack paragraphs into chunks of at most ~max_chars; each new chunk starts with the last
    `overlap` characters of the previous one. Returns (text, first line, last line)."""
    items: list[Para] = []
    for p in paras:
        items.extend(_split_long(p, max_chars))
    out: list[tuple[str, int, int]] = []
    cur, l0, l1 = "", -1, -1
    for p in items:
        if cur and len(cur) + 2 + len(p.text) > max_chars:
            out.append((cur, l0, l1))
            tail = _tail(cur, overlap)
            cur, l0 = ((tail + "\n\n" + p.text) if tail else p.text), p.line0
        else:
            if not cur:
                l0 = p.line0
            cur = p.text if not cur else cur + "\n\n" + p.text
        l1 = p.line1
    if cur:
        out.append((cur, l0, l1))
    return out


def _first_date(*texts: str) -> str:
    for t in texts:
        if t:
            m = DATE_RE.search(t)
            if m:
                return m.group(0)
    return ""


def chunk_markdown_text(text: str, rel: str, ch: dict[str, Any], title: str = "",
                        keep_lines: bool = True) -> list[Chunk]:
    out = []
    for heads, paras, hline in split_markdown(text):
        hp = " > ".join(heads)
        sec = heads[-1] if heads else "(top)"
        pieces = pack(paras, ch["max_chars"], ch["overlap_chars"])
        for j, (t, l0, _) in enumerate(pieces):
            if len(t) < ch["min_chars"] and len(pieces) == 1 and not heads:
                continue
            s = sec if len(pieces) == 1 else f"{sec} (part {j + 1})"
            if j == 0 and hline > 0:
                l0 = hline
            out.append(Chunk(rel, s, hp, t, l0 if keep_lines else -1, _first_date(hp, t), title))
    return out


def chunk_text_plain(text: str, rel: str, ch: dict[str, Any]) -> list[Chunk]:
    paras = paragraphs_from_lines(list(enumerate(text.splitlines(), start=1)))
    return [Chunk(rel, f"L{l0}-L{l1}", "", t, l0, _first_date(t)) for t, l0, l1 in
            pack(paras, ch["max_chars"], ch["overlap_chars"]) if len(t) >= ch["min_chars"]]


def _render_value(v: Any) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return "\n".join(f"{k}: {_render_value(x)}" for k, x in v.items() if x not in (None, "", [], {}))
    if isinstance(v, list):
        return "\n".join(f"- {_render_value(x)}" for x in v)
    return json.dumps(v, default=str)


def chunk_jsonl(text: str, rel: str, ch: dict[str, Any], opts: dict[str, Any]) -> list[Chunk]:
    """One record per line. opts: text_fields (default: the whole record as 'key: value' lines),
    field_labels (prefix each text field with its name), section_fields, date_field, title_field."""
    tf, sf = opts.get("text_fields"), opts.get("section_fields") or []
    df, tif = opts.get("date_field"), opts.get("title_field")
    lab = bool(opts.get("field_labels"))
    out = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            rec = {"value": rec}
        body = "\n\n".join((f"{k}: " if lab else "") + _render_value(rec[k]) for k in tf
                             if rec.get(k) not in (None, "")) if tf else _render_value(rec)
        if len(body.strip()) < ch["min_chars"]:
            continue
        sec = " | ".join(str(rec.get(k)) for k in sf if rec.get(k) not in (None, "")) or f"line {n}"
        date = str(rec.get(df) or "")[:10] if df else ""
        if date and not DATE_RE.fullmatch(date):
            date = _first_date(date)
        title = str(rec.get(tif) or "") if tif else ""
        paras = paragraphs_from_lines(list(enumerate(body.splitlines(), start=1)))
        pieces = pack(paras, ch["max_chars"], ch["overlap_chars"])
        for j, (t, _, _) in enumerate(pieces):
            s = sec if len(pieces) == 1 else f"{sec} (part {j + 1})"
            out.append(Chunk(rel, s, title, t, n, date or _first_date(t), title))
    return out


def chunk_pdf(path: Path, rel: str, ch: dict[str, Any]) -> list[Chunk]:
    pages, title = pdf_pages(path)
    out = []
    for i, pg in enumerate(pages, start=1):
        pg = re.sub(r"-\n(?=[a-z])", "", pg)              # re-join hyphenated words
        paras = paragraphs_from_lines(list(enumerate(pg.splitlines(), start=1)))
        if len(paras) <= 2:                                  # pypdf often gives no blank lines
            paras = [Para(re.sub(r"\s*\n\s*", " ", pg).strip(), 1, 1)] if pg.strip() else []
        pieces = pack(paras, ch["max_chars"], ch["overlap_chars"])
        for j, (t, _, _) in enumerate(pieces):
            if len(t) < ch["min_chars"]:
                continue
            s = f"p. {i}" if len(pieces) == 1 else f"p. {i} (part {j + 1})"
            out.append(Chunk(rel, s, title, t, -1, _first_date(t), title))
    return out


def chunk_file(path: Path, fmt: str, ch: dict[str, Any], opts: dict[str, Any] | None = None) -> list[Chunk]:
    """Chunks of one file. `path` is stored as given (absolute in an index)."""
    rel = str(path)
    if fmt == "pdf":
        return chunk_pdf(path, rel, ch)
    raw = path.read_text(errors="replace")
    if fmt == "markdown":
        return chunk_markdown_text(raw, rel, ch)
    if fmt == "html":
        text, title = html_to_text(raw)
        return chunk_markdown_text(text, rel, ch, title=title, keep_lines=False)
    if fmt == "latex":
        return chunk_markdown_text(latex_to_text(raw), rel, ch)
    if fmt == "jsonl":
        return chunk_jsonl(raw, rel, ch, opts or {})
    return chunk_text_plain(raw, rel, ch)


# ----------------------------------------------------------------------------- labels
def find_ids(text: str, patterns: list[str]) -> list[str]:
    found: set[str] = set()
    for pat in patterns:
        found.update(m.group(0) for m in re.finditer(pat, text))
    return sorted(found)


def _rule_index(path: str, text: str, rules: list[dict[str, Any]]) -> int:
    """Index of the last rule whose path_regex or text_regex matches, or -1."""
    hit = -1
    for j, r in enumerate(rules):
        if (r.get("path_regex") and re.search(r["path_regex"], path)) or \
           (r.get("text_regex") and re.search(r["text_regex"], text)):
            hit = j
    return hit


def privacy_label(path: str, text: str, default: str, rules: list[dict[str, Any]]) -> str:
    """Apply rules in order; a rule whose path_regex or text_regex matches sets the label."""
    j = _rule_index(path, text, rules)
    return rules[j]["label"] if j >= 0 else default


def section_groups(chunks: pd.DataFrame) -> pd.Series:
    """One key per section or record: path, heading path and section without its '(part n)'."""
    return (chunks["path"].astype(str) + "\x00" + chunks["heading_path"].fillna("").astype(str) + "\x00" +
            chunks["section"].fillna("").astype(str).str.replace(PART_RE, "", regex=True))


# ----------------------------------------------------------------------------- tokens and BM25
def tokenize(text: str) -> list[str]:
    """Lower-case tokens; compound tokens ("d-b122", "v0.4.2", "file_name") are kept whole and
    also split into parts, so exact ids match and so do their pieces."""
    out: list[str] = []
    for m in TOKEN_RE.finditer(text.lower()):
        t = m.group(0)
        if len(t) > 48:
            continue
        if t not in STOPWORDS:
            out.append(t)
        if SPLIT_RE.search(t):
            out.extend(p for p in SPLIT_RE.split(t) if p and p not in STOPWORDS)
    return out


def build_lexical(texts: list[str]) -> tuple[Any, dict[str, int], np.ndarray]:
    """Term-count matrix (CSC, chunks x terms), vocabulary, chunk lengths in tokens."""
    from scipy import sparse

    vocab: dict[str, int] = {}
    rows, cols, vals = [], [], []
    lengths = np.zeros(len(texts), dtype=np.float32)
    for i, t in enumerate(texts):
        toks = tokenize(t)
        lengths[i] = len(toks)
        counts: dict[int, int] = {}
        for tok in toks:
            j = vocab.setdefault(tok, len(vocab))
            counts[j] = counts.get(j, 0) + 1
        rows.extend([i] * len(counts))
        cols.extend(counts.keys())
        vals.extend(counts.values())
    m = sparse.csc_matrix((np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int64),
                          np.asarray(cols, dtype=np.int64))), shape=(len(texts), max(len(vocab), 1)))
    return m, vocab, lengths


def bm25_scores(query: str, tf: Any, vocab: dict[str, int], lengths: np.ndarray) -> np.ndarray:
    n = tf.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    if n == 0:
        return scores
    avgdl = float(lengths.mean()) or 1.0
    norm = BM25_K1 * (1 - BM25_B + BM25_B * lengths / avgdl)
    for term in dict.fromkeys(tokenize(query)):
        j = vocab.get(term)
        if j is None:
            continue
        a, b = tf.indptr[j], tf.indptr[j + 1]
        rows, cnt = tf.indices[a:b], tf.data[a:b]
        df = b - a
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        scores[rows] += idf * cnt * (BM25_K1 + 1) / (cnt + norm[rows])
    return scores


# ----------------------------------------------------------------------------- embedding
class HashEmbedder:
    """Deterministic bag-of-tokens embedding (blake2b feature hashing). No download; for tests
    and offline use. Semantic quality is low: it matches shared words only."""

    def __init__(self, dim: int = HASH_DIM) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm > 0 else v

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class FastEmbedder:
    """fastembed (ONNX runtime, CPU). Weights come from the public model hub on first use and are
    cached in cache_dir; set HF_HUB_OFFLINE=1 afterwards to forbid any network access."""

    def __init__(self, model: str, cache_dir: str, batch_size: int = 64, threads: int | None = None,
                 query_prefix: str = "") -> None:
        cache = str(Path(cache_dir).expanduser())
        os.makedirs(cache, exist_ok=True)
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        stem = model.split("/")[-1].lower()
        if any(stem in d.name.lower() for d in Path(cache).glob("models--*")):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")      # weights cached: no network at all
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError("fastembed is not installed: run in the plugin's 'kb' pixi environment "
                               "(pixi run -e kb ...) or use embedding.backend: hash") from exc
        self.model = TextEmbedding(model_name=model, cache_dir=cache, threads=threads)
        self.name = model
        self.batch_size = int(batch_size)
        self.query_prefix = query_prefix or ""
        self.dim = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        vecs = np.asarray(list(self.model.embed(texts, batch_size=self.batch_size)), dtype=np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        self.dim = vecs.shape[1]
        return vecs

    def embed_query(self, text: str) -> np.ndarray:
        v = np.asarray(list(self.model.embed([self.query_prefix + text]))[0], dtype=np.float32)
        return v / max(float(np.linalg.norm(v)), 1e-12)


def make_embedder(emb: dict[str, Any]):
    if emb["backend"] == "hash":
        return HashEmbedder(int(str(emb.get("model", f"hash-{HASH_DIM}")).split("-")[-1])
                            if str(emb.get("model", "")).startswith("hash-") else HASH_DIM)
    if emb["backend"] == "fastembed":
        return FastEmbedder(emb["model"], emb["cache_dir"], emb["batch_size"], emb.get("threads"),
                            emb.get("query_prefix", ""))
    raise ValueError(f"unknown embedding backend {emb['backend']!r} (fastembed | hash)")


def embed_input(c: dict[str, Any]) -> str:
    """Text given to the embedding model: file name and heading path, then the chunk."""
    head = Path(c["path"]).name
    if c.get("heading_path"):
        head += " | " + c["heading_path"]
    elif c.get("section"):
        head += " | " + c["section"]
    return head + "\n" + c["text"]


# ----------------------------------------------------------------------------- build
def _inside_git(path: Path) -> str | None:
    p = path
    while not p.exists():
        p = p.parent
    try:
        r = subprocess.run(["git", "-C", str(p), "rev-parse", "--show-toplevel"], capture_output=True,
                           text=True)
    except FileNotFoundError:
        return None
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def _load_index(index_dir: Path) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]] | None:
    if not (index_dir / MANIFEST).exists():
        return None
    man = json.loads((index_dir / MANIFEST).read_text())
    chunks = pd.read_parquet(index_dir / CHUNKS)
    vecs = np.load(index_dir / VECTORS)
    if len(chunks) != len(vecs):
        raise ValueError(f"{index_dir}: {len(chunks)} chunks but {len(vecs)} vectors; rebuild with --full")
    return chunks, vecs, man


COLUMNS = ["chunk_id", "path", "section", "heading_path", "line_start", "source", "source_type", "privacy",
           "date", "mtime", "file_sha256", "ord", "ids", "title", "text", "n_chars"]


def build(config: str | Path, index_dir: str | Path | None = None, full: bool = False,
          backend: str | None = None, log=None) -> dict[str, Any]:
    """Build or update an index. Returns a summary (counts, timings, sizes, skipped files)."""
    t0 = time.time()
    cfg = load_config(config)
    if backend:
        cfg["embedding"]["backend"] = backend
        if backend == "hash":
            cfg["embedding"]["model"] = f"hash-{HASH_DIM}"
            cfg["embedding"]["query_prefix"] = ""
    idx = Path(index_dir).expanduser().resolve() if index_dir else (Path(cfg["index_dir"]) if cfg["index_dir"] else None)
    if idx is None:
        raise ValueError("no index directory: give --index or index_dir in the config")
    labels = {s["privacy"] for s in cfg["sources"]} | {r["label"] for r in cfg["privacy_rules"]}
    repo = _inside_git(idx)
    if repo and labels - {"public"} and not cfg["allow_index_in_git"]:
        raise PermissionError(f"index {idx} is inside the git work tree {repo} and the sources carry non-public "
                              f"labels {sorted(labels - {'public'})}; put the index outside git "
                              "(or set allow_index_in_git: true)")
    base = Path(cfg["_base"])
    skey = _settings_key(cfg)
    old = None if full else _load_index(idx)
    if old is not None and old[2].get("settings_key") != skey:
        old = None                                  # model or chunking changed: re-embed everything
    old_chunks, old_vecs, old_man = old if old is not None else (None, None, {})
    old_files = old_man.get("files", {})

    files: list[tuple[Path, dict[str, Any]]] = []
    owner: dict[str, str] = {}
    duplicates, skipped = [], []
    for src in cfg["sources"]:
        n_src = 0
        for f in iter_source_files(src, base):
            fs = str(f)
            if fs in owner:
                duplicates.append({"path": fs, "kept_in": owner[fs], "also_in": src["name"]})
                continue
            if f.stat().st_size > src["max_bytes"]:
                skipped.append({"path": fs, "reason": f"larger than max_bytes={src['max_bytes']}"})
                continue
            owner[fs] = src["name"]
            files.append((f, src))
            n_src += 1
        if n_src == 0:
            skipped.append({"path": ",".join(map(str, src["paths"])), "reason": f"source {src['name']}: no files"})

    keep_rows, keep_vecs, new_chunks = [], [], []
    file_meta: dict[str, Any] = {}
    n_reused = n_changed = n_new = 0
    t_chunk = time.time()
    for f, src in files:
        fs = str(f)
        digest = sha256(f)
        ck = _chunk_key(src)
        st = f.stat()
        prev = old_files.get(fs)
        if old_chunks is not None and prev and prev.get("sha256") == digest and prev.get("chunk_key") == ck:
            sel = np.flatnonzero(old_chunks["path"].to_numpy() == fs)
            keep_rows.append(old_chunks.iloc[sel])
            keep_vecs.append(old_vecs[sel])
            n_reused += 1
            file_meta[fs] = {**prev, "source": src["name"]}
            continue
        if prev:
            n_changed += 1
        else:
            n_new += 1
        fmt = detect_format(f, src["format"])
        try:
            cks = chunk_file(f, fmt, cfg["chunking"], src.get("jsonl"))
        except Exception as exc:
            skipped.append({"path": fs, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        mtime = time.strftime("%Y-%m-%d", time.localtime(st.st_mtime))
        for j, c in enumerate(cks):
            new_chunks.append({"chunk_id": f"{hashlib.sha256(fs.encode()).hexdigest()[:10]}-{j:05d}",
                               "path": fs, "section": c.section, "heading_path": c.heading_path,
                               "line_start": int(c.line_start), "date": c.date or "", "mtime": mtime,
                               "file_sha256": digest, "ord": j, "title": c.title, "text": c.text,
                               "n_chars": len(c.text)})
        file_meta[fs] = {"sha256": digest, "chunk_key": ck, "n_chunks": len(cks), "source": src["name"],
                         "format": fmt, "bytes": st.st_size, "mtime": mtime}
    t_chunk = time.time() - t_chunk

    t_emb = time.time()
    embedder = None
    new_vecs = np.zeros((0, 0), dtype=np.float32)
    if new_chunks:
        embedder = make_embedder(cfg["embedding"])
        inputs = [embed_input(c) for c in new_chunks]
        parts = []
        step = 2048
        for i in range(0, len(inputs), step):
            parts.append(embedder.embed(inputs[i:i + step]))
            if log:
                log(f"embedded {min(i + step, len(inputs))}/{len(inputs)} chunks")
        new_vecs = np.vstack(parts)
    t_emb = time.time() - t_emb

    frames = keep_rows + ([pd.DataFrame(new_chunks)] if new_chunks else [])
    chunks = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    vec_parts = [v for v in keep_vecs if len(v)] + ([new_vecs] if len(new_vecs) else [])
    if vec_parts:
        dims = {v.shape[1] for v in vec_parts}
        if len(dims) != 1:
            raise ValueError(f"vector dimensions differ {dims}; rebuild with --full")
        vecs = np.vstack(vec_parts).astype(np.float32)
    else:
        vecs = np.zeros((0, 1), dtype=np.float32)
    # labels from the current config for every chunk (cheap; no re-embedding)
    src_by_name = {s["name"]: s for s in cfg["sources"]}
    src_of = chunks["path"].map(lambda p: file_meta[p]["source"]) if len(chunks) else pd.Series(dtype=str)
    chunks["source"] = src_of
    chunks["source_type"] = src_of.map(lambda s: src_by_name[s]["type"])
    heads = (chunks["heading_path"].fillna("") + "\n" + chunks["text"]) if len(chunks) else pd.Series(dtype=str)
    rules = cfg["privacy_rules"]
    if len(chunks):
        hay = chunks["heading_path"].fillna("") + "\n" + chunks["section"].fillna("") + "\n" + chunks["text"]
        hit = pd.Series([_rule_index(p, h, rules) for p, h in zip(chunks["path"], hay)], index=chunks.index)
        if cfg["privacy_scope"] == "section":       # a label raised on one part covers its whole section/record
            hit = hit.groupby(section_groups(chunks).to_numpy()).transform("max")
        chunks["privacy"] = [rules[j]["label"] if j >= 0 else src_by_name[s]["privacy"]
                             for j, s in zip(hit.to_numpy(), src_of)]
    else:
        chunks["privacy"] = pd.Series(dtype=str)
    chunks["ids"] = [";".join(find_ids(h, cfg["id_patterns"])) for h in heads]
    if len(chunks):                 # no date in the heading, text or record: use the file's modification date
        chunks["date"] = chunks["date"].fillna("").where(chunks["date"].fillna("") != "", chunks["mtime"])
    chunks = chunks[COLUMNS]
    order = np.lexsort((chunks["ord"].to_numpy(), chunks["path"].to_numpy()))
    chunks = chunks.iloc[order].reset_index(drop=True)
    vecs = vecs[order]

    t_lex = time.time()
    # BM25 sees what the embedding sees (file name, heading path, text) plus the chunk's own heading
    # once more, so an entry outranks chunks that only mention its id or title
    tf, vocab, lengths = build_lexical([embed_input(r) + "\n" + str(r["section"])
                                        for r in chunks.to_dict("records")])
    t_lex = time.time() - t_lex

    idx.mkdir(parents=True, exist_ok=True)
    from scipy import sparse
    tmp = idx / ".tmp_build"
    tmp.mkdir(exist_ok=True)
    chunks.to_parquet(tmp / CHUNKS, index=False)
    np.save(tmp / VECTORS, vecs)
    sparse.save_npz(tmp / LEXICAL, tf)
    np.save(tmp / "lengths.npy", lengths)
    (tmp / VOCAB).write_text(json.dumps(vocab))
    dim = int(vecs.shape[1]) if len(vecs) else 0
    removed = sorted(set(old_files) - set(file_meta))
    manifest = {
        "schema": SCHEMA, "name": cfg.get("name", ""), "built_at": now_iso(), "plugin_version": __version__,
        "config": cfg["_path"], "settings_key": skey,
        "embedding": {"backend": cfg["embedding"]["backend"], "model": cfg["embedding"]["model"], "dim": dim,
                      "query_prefix": cfg["embedding"].get("query_prefix", ""),
                      "cache_dir": cfg["embedding"]["cache_dir"]},
        "chunking": cfg["chunking"], "id_patterns": cfg["id_patterns"], "privacy_rules": cfg["privacy_rules"],
        "privacy_scope": cfg["privacy_scope"],
        "n_files": len(file_meta), "n_chunks": int(len(chunks)), "n_terms": len(vocab),
        "by_type": {k: int(v) for k, v in chunks["source_type"].value_counts().items()},
        "by_privacy": {k: int(v) for k, v in chunks["privacy"].value_counts().items()},
        "by_source": {k: int(v) for k, v in chunks["source"].value_counts().items()},
        "files": file_meta,
        "last_build": {"files_new": n_new, "files_changed": n_changed, "files_reused": n_reused,
                       "files_removed": len(removed), "chunks_embedded": len(new_chunks),
                       "seconds": {"chunk": round(t_chunk, 2), "embed": round(t_emb, 2),
                                   "lexical": round(t_lex, 2), "total": round(time.time() - t0, 2)},
                       "skipped": skipped, "duplicates": len(duplicates)},
    }
    (tmp / MANIFEST).write_text(json.dumps(manifest, indent=1))
    for name in (CHUNKS, VECTORS, LEXICAL, "lengths.npy", VOCAB, MANIFEST):
        os.replace(tmp / name, idx / name)
    tmp.rmdir()
    size = sum((idx / n).stat().st_size for n in (CHUNKS, VECTORS, LEXICAL, "lengths.npy", VOCAB, MANIFEST))
    return {"command": "build", "index": str(idx), "n_files": len(file_meta), "n_chunks": int(len(chunks)),
            "dim": dim, "model": cfg["embedding"]["model"], **manifest["last_build"],
            "files_removed_list": removed[:50], "bytes_on_disk": size, "by_type": manifest["by_type"],
            "by_privacy": manifest["by_privacy"], "duplicates_list": duplicates[:20]}


# ----------------------------------------------------------------------------- search
class Index:
    """A loaded index: chunks, vectors, BM25 matrix. Load once, search many times."""

    def __init__(self, index_dir: str | Path) -> None:
        from scipy import sparse

        self.dir = Path(index_dir).expanduser().resolve()
        if not (self.dir / MANIFEST).exists():
            raise FileNotFoundError(f"no index at {self.dir} (missing {MANIFEST}); run kb build first")
        self.manifest = json.loads((self.dir / MANIFEST).read_text())
        self.chunks = pd.read_parquet(self.dir / CHUNKS)
        self.vectors = np.load(self.dir / VECTORS, mmap_mode="r")
        self.tf = sparse.load_npz(self.dir / LEXICAL).tocsc()
        self.lengths = np.load(self.dir / "lengths.npy")
        self.vocab = json.loads((self.dir / VOCAB).read_text())
        self._embedder = None

    @property
    def embedder(self):
        if self._embedder is None:
            emb = dict(self.manifest["embedding"])
            emb.setdefault("cache_dir", "~/.cache/seismo-agents/fastembed")
            emb.setdefault("batch_size", 32)
            self._embedder = make_embedder(emb)
        return self._embedder

    def mask(self, filters: list[str]) -> np.ndarray:
        m = np.ones(len(self.chunks), dtype=bool)
        for f in filters or []:
            mt = re.match(r"^([A-Za-z_]+)\s*(!=|>=|<=|~=|=)\s*(.*)$", f)
            if not mt:
                raise ValueError(f"bad filter {f!r}: use key=value, key!=value, key~=regex, key>=value")
            key, op, val = FILTER_ALIASES.get(mt.group(1), mt.group(1)), mt.group(2), mt.group(3)
            if key not in self.chunks.columns:
                raise ValueError(f"unknown filter key {mt.group(1)!r}; keys: {', '.join(self.chunks.columns)}")
            col = self.chunks[key].astype(str)
            if op == "=":
                vals = set(val.split(","))
                if key == "ids":       # ids are ';'-joined: match any single id
                    m &= col.str.split(";").map(lambda xs: bool(vals & set(xs))).to_numpy(dtype=bool)
                else:
                    m &= col.isin(vals).to_numpy()
            elif op == "!=":
                m &= ~col.isin(set(val.split(","))).to_numpy()
            elif op == "~=":
                m &= col.str.contains(val, regex=True, na=False).to_numpy()
            elif op == ">=":
                m &= (col >= val).to_numpy()
            else:
                m &= (col <= val).to_numpy()
        return m

    def search(self, query: str, k: int = 8, filters: list[str] | None = None, mode: str = "hybrid",
               max_per_file: int = 3, lexical_weight: float | None = None, depth: int = 200) -> list[dict[str, Any]]:
        n = len(self.chunks)
        if n == 0:
            return []
        allowed = self.mask(filters or [])
        dense = np.zeros(n)
        lex = np.zeros(n)
        if mode in ("hybrid", "dense"):
            q = self.embedder.embed_query(query)
            dense = np.asarray(self.vectors @ q, dtype=np.float64)
        if mode in ("hybrid", "lexical"):
            lex = bm25_scores(query, self.tf, self.vocab, self.lengths)
        ids_in_query = bool(find_ids(query, self.manifest.get("id_patterns", []))) or \
            bool(re.search(r"\b[a-z]*\d+(?:[.\-_]\d+)+[a-z]*\b|\b[a-z]+-?[a-z]*\d{2,}\b", query.lower()))
        wl = lexical_weight if lexical_weight is not None else (2.0 if ids_in_query else 1.0)

        def ranks(score: np.ndarray, positive_only: bool) -> dict[int, int]:
            s = np.where(allowed, score, -np.inf)
            if positive_only:
                s = np.where(s > 0, s, -np.inf)
            top = np.argsort(-s, kind="stable")[:depth]
            return {int(i): r for r, i in enumerate(top, start=1) if np.isfinite(s[i])}

        rd = ranks(dense, False) if mode in ("hybrid", "dense") else {}
        rl = ranks(lex, True) if mode in ("hybrid", "lexical") else {}
        fused: dict[int, float] = {}
        for i, r in rd.items():
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
        for i, r in rl.items():
            fused[i] = fused.get(i, 0.0) + wl / (RRF_K + r)
        # an entry whose own heading starts with a queried id (decision, lesson, ledger record) comes first;
        # an exact-id match is lexical, so dense mode stays a pure embedding ranking
        entries = set(self.entries_for(find_ids(query, self.manifest.get("id_patterns", [])), allowed)) \
            if mode in ("hybrid", "lexical") else set()
        for i in entries:
            fused[i] = fused.get(i, 0.0) + ENTRY_BONUS
        order = sorted(fused, key=lambda i: (-fused[i], i))
        out, per_file, seen_text = [], {}, {}
        for i in order:
            row = self.chunks.iloc[i]
            key = (hashlib.sha1(str(row.text).encode()).hexdigest(), row.privacy)
            if key in seen_text:                      # same text and label in another file: list it, do not repeat it
                seen_text[key]["also_in"].append(f"{row.path}#{row.section}")
                continue
            if max_per_file and per_file.get(row.path, 0) >= max_per_file:
                continue
            per_file[row.path] = per_file.get(row.path, 0) + 1
            out.append({"rank": len(out) + 1, "score": round(fused[i], 6), "ref": f"{row.path}#{row.section}",
                        "path": row.path, "section": row.section, "heading_path": row.heading_path,
                        "line_start": int(row.line_start), "source_type": row.source_type, "privacy": row.privacy,
                        "date": row.date, "ids": row.ids, "dense": round(float(dense[i]), 4),
                        "bm25": round(float(lex[i]), 3), "dense_rank": rd.get(i), "lexical_rank": rl.get(i),
                        "entry": i in entries, "also_in": [], "text": row.text, "chunk_id": row.chunk_id})
            seen_text[key] = out[-1]
            if len(out) >= k:
                break
        return out

    def entries_for(self, ids: list[str], allowed: np.ndarray | None = None) -> list[int]:
        """Rows whose section starts with one of the ids (the entry itself, not a mention)."""
        if not ids or not len(self.chunks):
            return []
        pat = r"^\s*(?:" + "|".join(re.escape(x) for x in ids) + r")(?![\w-])"
        sec = self.chunks["section"].astype(str)
        m = sec.str.contains(pat, regex=True, na=False).to_numpy(dtype=bool, copy=True)
        if allowed is not None:
            m = m & np.asarray(allowed, dtype=bool)
        return [int(i) for i in np.flatnonzero(m)]


def _snip(text: str, n: int) -> str:
    return text if n <= 0 or len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


def info(index_dir: str | Path) -> dict[str, Any]:
    d = Path(index_dir).expanduser().resolve()
    man = json.loads((d / MANIFEST).read_text())
    size = sum(p.stat().st_size for p in d.iterdir() if p.is_file())
    return {"command": "info", "index": str(d), "name": man.get("name"), "built_at": man.get("built_at"),
            "embedding": man.get("embedding"), "n_files": man.get("n_files"), "n_chunks": man.get("n_chunks"),
            "n_terms": man.get("n_terms"), "by_type": man.get("by_type"), "by_privacy": man.get("by_privacy"),
            "by_source": man.get("by_source"), "last_build": man.get("last_build"), "bytes_on_disk": size}


def evaluate(index_dir: str | Path, queries: str | Path, k: int = 5, mode: str = "hybrid",
             max_per_file: int = 3) -> dict[str, Any]:
    """Known-answer retrieval check. queries YAML: list of {id, query, expect: [regex on 'path#section
    text'], filter: [..]}. A query hits when any of the top k results matches any expect regex."""
    ix = Index(index_dir)
    qs = yaml.safe_load(Path(queries).read_text())
    qs = qs.get("queries", qs) if isinstance(qs, dict) else qs
    rows = []
    for q in qs:
        res = ix.search(q["query"], k=k, filters=q.get("filter"), mode=mode, max_per_file=max_per_file)
        first = None
        for r in res:
            hay = f"{r['ref']}\n{r['text']}"
            if any(re.search(pat, hay, flags=re.I | re.S) for pat in q["expect"]):
                first = r["rank"]
                break
        rows.append({"id": q.get("id", q["query"][:30]), "query": q["query"], "hit": first is not None,
                     "first_hit_rank": first, "top": [r["ref"] for r in res]})
    n_hit = sum(r["hit"] for r in rows)
    mrr = float(np.mean([1.0 / r["first_hit_rank"] if r["hit"] else 0.0 for r in rows])) if rows else 0.0
    return {"command": "eval", "index": str(ix.dir), "k": k, "mode": mode, "n_queries": len(rows),
            "n_hit": n_hit, "hit_rate": round(n_hit / len(rows), 3) if rows else 0.0, "mrr": round(mrr, 3),
            "queries": rows}


# ----------------------------------------------------------------------------- CLI
def _print_text(payload: dict[str, Any], snippet: int) -> None:
    print(f"query: {payload['query']}  ({payload['n_results']} results, {payload['elapsed_s']} s)")
    for r in payload["results"]:
        print(f"\n[{r['rank']}] {r['ref']}  ({r['source_type']}, {r['privacy']}, {r['date'] or 'no date'})")
        if r.get("also_in"):
            print(f"    same text also in: {'; '.join(r['also_in'][:3])}" + (" ..." if len(r["also_in"]) > 3 else ""))
        print("    " + _snip(r["text"], snippet).replace("\n", "\n    "))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.kb", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build or update an index from a config")
    b.add_argument("--config", required=True)
    b.add_argument("--index", default=None, help="index folder (default: index_dir in the config)")
    b.add_argument("--full", action="store_true", help="re-embed every file")
    b.add_argument("--backend", default=None, choices=["fastembed", "hash"])
    b.add_argument("--quiet", action="store_true")
    s = sub.add_parser("search", help="ranked chunks for a query")
    s.add_argument("query")
    s.add_argument("--index", required=True)
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--filter", action="append", default=[],
                   help="key=value[,value] | key!=value | key~=regex | key>=value (keys: type, privacy, source, "
                        "path, date, ids, section)")
    s.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "lexical"])
    s.add_argument("--max-per-file", type=int, default=3)
    s.add_argument("--lexical-weight", type=float, default=None)
    s.add_argument("--snippet", type=int, default=600, help="characters of text per result (0: all)")
    s.add_argument("--format", default="json", choices=["json", "text"])
    i = sub.add_parser("info", help="index summary")
    i.add_argument("--index", required=True)
    e = sub.add_parser("eval", help="hit@k on known-answer queries")
    e.add_argument("--index", required=True)
    e.add_argument("--queries", required=True)
    e.add_argument("-k", type=int, default=5)
    e.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "lexical"])
    e.add_argument("--min-hit-rate", type=float, default=None)
    args = ap.parse_args(argv)
    try:
        if args.command == "build":
            log = None if args.quiet else (lambda m: print(m, file=sys.stderr, flush=True))
            emit(build(args.config, args.index, args.full, args.backend, log), EXIT_OK)
        elif args.command == "search":
            t = time.time()
            ix = Index(args.index)
            res = ix.search(args.query, args.k, args.filter, args.mode, args.max_per_file, args.lexical_weight)
            for r in res:
                r["text"] = _snip(r["text"], args.snippet)
            payload = {"command": "search", "query": args.query, "index": str(ix.dir), "mode": args.mode,
                       "filters": args.filter, "n_results": len(res), "elapsed_s": round(time.time() - t, 2),
                       "privacy_labels": sorted({r["privacy"] for r in res}), "results": res}
            if args.format == "text":
                _print_text(payload, args.snippet)
                sys.exit(EXIT_OK)
            emit(payload, EXIT_OK)
        elif args.command == "info":
            emit(info(args.index), EXIT_OK)
        else:
            out = evaluate(args.index, args.queries, args.k, args.mode)
            code = EXIT_OK
            if args.min_hit_rate is not None and out["hit_rate"] < args.min_hit_rate:
                out["status"] = "fail"
                code = EXIT_FAIL
            emit(out, code)
    except SystemExit:
        raise
    except Exception as exc:
        emit({"command": args.command, "status": "error", "message": f"{type(exc).__name__}: {exc}"}, EXIT_ERROR)


if __name__ == "__main__":
    main(sys.argv[1:])
