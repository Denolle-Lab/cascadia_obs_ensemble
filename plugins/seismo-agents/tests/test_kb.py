"""kb: chunking, labels, hybrid search, incremental rebuild and the git guard on a tiny synthetic
corpus. The deterministic `hash` backend is used, so no model is downloaded. Set
SEISMO_KB_TEST_FASTEMBED=1 to also run one query through the default fastembed model."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("pyarrow")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import LIB  # noqa: E402

from seismo_agents import kb  # noqa: E402

DECISIONS = """# Decision log

Preamble that explains the log.

## D-X001 Start model for the ocean (2026-01-03)

The starting velocity model had no oceanic mantle below the crust. Events offshore located too deep
because the slow mantle traded against depth. Fix: add an 8 km/s mantle (see D-X002).

## D-X002 Rebuild of catalog c2.1 (2026-01-05)

Adopted. Rebuild catalog c2.1 with model m0.4.3 and compare with moment-tensor centroid depths.

```
# not a heading: a comment inside a code fence
```

## D-X003 Ensemble calibration gate (2026-01-07)

The ensemble e0.3.2 failed its calibration gate: the coverage of the 90 percent interval was 0.61.
"""

NOTES_HTML = """<html><head><title>Ray tracer check</title><style>body{color:red}</style></head>
<body><h1>Forward check</h1><p>The ray tracer had a 10 km segment floor, so travel times were too slow.</p>
<script>var secret = "do not index";</script>
<h2>Fix</h2><p>Patch the minimum segment length to 1 km and rerun the pilot.</p></body></html>
"""

LATEX = r"""\section{Introduction}
Clusters at cold ridges behave as cascades. % a comment that must vanish
\subsection{Rules}
Pre-registered rules came before any statistic.
"""

PLAIN = "First paragraph about amplitude reruns at 0.5 Hz that did not fix saturation.\n\n" \
        "Second paragraph: keep the 1 Hz high-pass for magnitudes.\n"


def write_corpus(root: Path) -> dict[str, Path]:
    d = root / "corpus"
    (d / "notes").mkdir(parents=True)
    (d / "unpublished").mkdir()
    paths = {"decisions": d / "DECISIONS.md", "html": d / "notes" / "raytracer.html",
             "tex": d / "notes" / "paper.tex", "txt": d / "notes" / "amps.txt",
             "jsonl": d / "messages.jsonl", "private": d / "unpublished" / "colleague.md"}
    paths["decisions"].write_text(DECISIONS)
    paths["html"].write_text(NOTES_HTML)
    paths["tex"].write_text(LATEX)
    paths["txt"].write_text(PLAIN)
    recs = [{"timestamp": "2026-02-01T10:00:00Z", "session": "s1", "text": "PI: never clamp events above ground; "
             "impossible results are computation errors."},
            {"timestamp": "2026-02-02T11:00:00Z", "session": "s1", "text": "ok"},
            {"timestamp": "2026-02-03T12:00:00Z", "session": "s2", "text": "Use worktrees for parallel sessions "
             "so that branches do not collide."}]
    paths["jsonl"].write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    paths["private"].write_text("# Colleague catalog\n\nThe collaborator catalog cB is unpublished; depths differ.\n")
    return paths


def write_config(root: Path, **over) -> Path:
    cfg = {
        "schema": "seismo-agents/kb/1", "name": "toy", "index_dir": "index",
        "embedding": {"backend": "hash"},
        "chunking": {"max_chars": 400, "overlap_chars": 60, "min_chars": 10},
        "id_patterns": [r"\bD-X\d{3}\b"],
        "privacy_rules": [{"label": "private-unpublished", "path_regex": "/unpublished/"},
                          {"label": "private-unpublished", "text_regex": r"\bcB\b"}],
        "sources": [
            {"name": "decisions", "paths": ["corpus/DECISIONS.md"], "type": "decision-log", "privacy": "internal"},
            {"name": "notes", "paths": ["corpus/notes"], "type": "notes", "privacy": "internal",
             "include": ["*.html", "*.tex", "*.txt"]},
            {"name": "messages", "paths": ["corpus/*.jsonl"], "type": "pi-messages", "privacy": "internal",
             "jsonl": {"text_fields": ["text"], "section_fields": ["session", "timestamp"],
                       "date_field": "timestamp"}},
            {"name": "colleague", "paths": ["corpus/unpublished/**/*.md"], "type": "notes", "privacy": "internal"},
        ],
    }
    cfg.update(over)
    p = root / "kb.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


@pytest.fixture
def corpus(tmp_path):
    paths = write_corpus(tmp_path)
    cfg = write_config(tmp_path)
    return tmp_path, paths, cfg


# ---------------------------------------------------------------------------------------------- chunking
def test_markdown_sections_follow_headings_and_ignore_fenced_hashes():
    secs = kb.split_markdown(DECISIONS)
    heads = [" > ".join(h) for h, _, _ in secs]
    assert heads[0] == "Decision log"
    assert heads[1] == "Decision log > D-X001 Start model for the ocean (2026-01-03)"
    assert not any("not a heading" in h for h in heads)
    assert len(secs) == 4
    assert secs[1][2] == 5                                 # heading line


def test_long_text_is_packed_with_overlap_and_bounded_size():
    paras = [kb.Para(f"Paragraph {i} " + "word " * 40, i, i) for i in range(10)]
    out = kb.pack(paras, max_chars=500, overlap=80)
    assert len(out) > 1
    assert all(len(t) <= 500 + 80 + 2 for t, _, _ in out)
    # each chunk after the first starts with the tail of the previous one
    for (prev, _, _), (nxt, _, _) in zip(out, out[1:]):
        assert nxt.split("\n\n")[0] in prev


def test_html_drops_script_and_style_and_keeps_headings():
    text, title = kb.html_to_text(NOTES_HTML)
    assert title == "Ray tracer check"
    assert "secret" not in text and "color:red" not in text
    assert "# Forward check" in text and "## Fix" in text


def test_latex_sections_and_comments():
    t = kb.latex_to_text(LATEX)
    assert "# Introduction" in t and "## Rules" in t and "comment" not in t


def test_tokenize_keeps_ids_whole_and_split():
    toks = kb.tokenize("See D-B122 and model v0.4.2.")
    assert "d-b122" in toks and "b122" in toks and "v0.4.2" in toks and "v0" in toks


# ---------------------------------------------------------------------------------------------- build + search
def test_build_labels_and_metadata(corpus):
    root, paths, cfg = corpus
    out = kb.build(cfg)
    assert out["n_files"] == 6 and out["chunks_embedded"] == out["n_chunks"] > 0
    ix = kb.Index(root / "index")
    ch = ix.chunks
    d2 = ch[ch.section.str.startswith("D-X002")].iloc[0]
    assert d2.source_type == "decision-log" and d2.date == "2026-01-05" and d2.ids == "D-X002"
    d1 = ch[ch.section.str.startswith("D-X001")].iloc[0]
    assert d1.ids == "D-X001;D-X002"                      # ids found in the text too
    assert d1.line_start == 5
    priv = ch[ch.path == str(paths["private"])]
    assert set(priv.privacy) == {"private-unpublished"}
    msg = ch[ch.source == "messages"]
    assert len(msg) == 2                                  # the short "ok" record is dropped
    assert set(msg.date) == {"2026-02-01", "2026-02-03"}
    assert msg.iloc[0].section == "s1 | 2026-02-01T10:00:00Z"
    assert "secret" not in " ".join(ch.text)
    assert (ch.date != "").all()                          # undated chunks take the file date
    tex = ch[ch.path == str(paths["tex"])]
    assert set(tex.date) == set(tex.mtime)
    vec = np.load(root / "index" / kb.VECTORS)
    assert vec.shape == (len(ch), kb.HASH_DIM)
    assert np.allclose(np.linalg.norm(vec, axis=1), 1.0, atol=1e-5)


def test_exact_id_query_ranks_the_entry_first(corpus):
    root, _, cfg = corpus
    kb.build(cfg)
    ix = kb.Index(root / "index")
    res = ix.search("D-X003", k=3)
    assert res[0]["section"].startswith("D-X003")
    assert res[0]["ref"].endswith("DECISIONS.md#" + res[0]["section"])
    res = ix.search("D-X002", k=3, mode="lexical")          # D-X001 mentions D-X002; the entry itself wins
    assert res[0]["section"].startswith("D-X002")
    res = ix.search("catalog c2.1 rebuild", k=3, mode="lexical")
    assert res[0]["section"].startswith("D-X002")


def test_long_entry_outranks_short_notes_that_name_its_id(tmp_path):
    # BM25 favours short chunks: two short notes with the id in their heading used to beat the long entry
    d = tmp_path / "corpus"
    d.mkdir()
    body = " ".join(f"Sentence {i} about node values averaged over each depth cell." for i in range(40))
    (d / "DECISIONS.md").write_text(f"# Log\n\n## D-X160 Node values averaged in slowness (2026-01-09)\n\n{body}\n")
    (d / "a.md").write_text("# Pilot review (D-X158 / D-X160): data fit\n\nShort note.\n")
    (d / "b.md").write_text("# Review lens: depth, paired (D-X160 pilot)\n\nAnother short note.\n")
    (d / "c.md").write_text("# Plain\n\nAlso see L160-L170 and D-X160x, which are not the entry.\n")
    cfg = write_config(tmp_path, sources=[{"name": "all", "paths": ["corpus"], "include": ["*.md"]}])
    kb.build(cfg)
    ix = kb.Index(tmp_path / "index")
    res = ix.search("D-X160", k=4)
    assert res[0]["section"].startswith("D-X160") and res[0]["entry"] is True
    assert all(not r["entry"] for r in res if not r["section"].startswith("D-X160"))
    assert not any(r["entry"] for r in ix.search("D-X160", k=4, mode="dense"))   # dense stays pure
    res = ix.search("D-X160", k=4, filters=["path~=a\\.md|b\\.md"])      # filters still apply
    assert res and all(not r["entry"] for r in res)


def test_privacy_label_covers_the_whole_record_and_section(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    long = " ".join(f"word{i}" for i in range(150))
    recs = [{"id": "R-1", "title": "Pilot on a colleague catalog", "approach": long, "privacy": "private"},
            {"id": "R-2", "title": "Ordinary entry", "approach": long, "privacy": "public-safe"}]
    (d / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    (d / "notes.md").write_text("# Notes\n\n## Table\n\nRows of catalog cB first.\n\n" + "\n\n".join(
        f"| row {i} | {i * 1.5} km |" for i in range(60)) + "\n\n## Other\n\nNothing private here.\n")
    rules = [{"label": "private-unpublished", "text_regex": r"\bprivacy: private\b"},
             {"label": "private-unpublished", "text_regex": r"\bcB\b"}]
    srcs = [{"name": "ledger", "paths": ["corpus/ledger.jsonl"], "jsonl": {"section_fields": ["id", "title"]}},
            {"name": "notes", "paths": ["corpus/notes.md"]}]
    kb.build(write_config(tmp_path, privacy_rules=rules, sources=srcs))
    ch = kb.Index(tmp_path / "index").chunks
    r1, r2 = ch[ch.section.str.startswith("R-1")], ch[ch.section.str.startswith("R-2")]
    assert len(r1) > 1 and set(r1.privacy) == {"private-unpublished"}     # the field sits in the last part only
    assert set(r2.privacy) == {"internal"}
    tab = ch[ch.heading_path == "Notes > Table"]
    assert len(tab) > 1 and set(tab.privacy) == {"private-unpublished"}   # the name sits in the first part only
    assert set(ch[ch.heading_path == "Notes > Other"].privacy) == {"internal"}
    kb.build(write_config(tmp_path, privacy_rules=rules, sources=srcs, privacy_scope="chunk"))
    ch = kb.Index(tmp_path / "index").chunks
    assert set(ch[ch.section.str.startswith("R-1")].privacy) == {"internal", "private-unpublished"}


def test_identical_text_in_two_files_is_returned_once(tmp_path):
    d = tmp_path / "corpus"
    (d / "staging").mkdir(parents=True)
    text = "# Catalog README\n\nThe weekly artificial test signal produced false events near the volcano.\n"
    (d / "README.md").write_text(text)
    (d / "staging" / "README.md").write_text(text)
    (d / "other.md").write_text("# Other\n\nA test signal is mentioned here as well, with other words.\n")
    kb.build(write_config(tmp_path, sources=[{"name": "all", "paths": ["corpus"], "include": ["*.md"]}]))
    res = kb.Index(tmp_path / "index").search("weekly artificial test signal", k=5)
    readmes = [r for r in res if r["path"].endswith("README.md")]
    assert len(readmes) == 1 and len(readmes[0]["also_in"]) == 1
    assert any(r["path"].endswith("other.md") for r in res)


def test_search_answers_known_questions(corpus):
    root, paths, cfg = corpus
    kb.build(cfg)
    ix = kb.Index(root / "index")
    assert ix.search("which ensemble failed its calibration gate", k=1)[0]["section"].startswith("D-X003")
    assert ix.search("ray tracer segment floor", k=1)[0]["path"] == str(paths["html"])
    assert ix.search("clamp events above ground", k=1)[0]["source_type"] == "pi-messages"
    assert ix.search("offshore events too deep mantle", k=1, mode="dense")[0]["section"].startswith("D-X001")


def test_filters(corpus):
    root, paths, cfg = corpus
    kb.build(cfg)
    ix = kb.Index(root / "index")
    res = ix.search("catalog depths", k=10, filters=["privacy!=private-unpublished"])
    assert res and all(r["privacy"] != "private-unpublished" for r in res)
    res = ix.search("catalog", k=10, filters=["type=pi-messages,notes", "date>=2026-02-02"])
    assert res and all(r["source_type"] in ("pi-messages", "notes") and r["date"] >= "2026-02-02" for r in res)
    res = ix.search("model", k=10, filters=["ids=D-X002"])
    assert {r["section"][:6] for r in res} == {"D-X001", "D-X002"}
    res = ix.search("anything", k=10, filters=["path~=raytracer"])
    assert res and all("raytracer" in r["path"] for r in res)
    with pytest.raises(ValueError):
        ix.search("x", filters=["nokey=1"])


def test_incremental_rebuild_reembeds_only_changed_files(corpus):
    root, paths, cfg = corpus
    first = kb.build(cfg)
    second = kb.build(cfg)
    assert second["chunks_embedded"] == 0 and second["files_reused"] == first["n_files"]
    paths["txt"].write_text(PLAIN + "\nThird paragraph added later about station terms.\n")
    paths["tex"].unlink()
    third = kb.build(cfg)
    n_txt = len(kb.chunk_file(paths["txt"], "text", kb.load_config(cfg)["chunking"]))
    assert third["files_changed"] == 1 and third["files_removed"] == 1
    assert third["chunks_embedded"] == n_txt
    ix = kb.Index(root / "index")
    assert str(paths["tex"]) not in set(ix.chunks.path)
    assert ix.search("station terms", k=1)[0]["path"] == str(paths["txt"])
    # vectors stay aligned with chunks after reuse: each stored vector equals a fresh embedding
    emb = kb.HashEmbedder()
    fresh = emb.embed([kb.embed_input(r) for r in ix.chunks.to_dict("records")])
    assert np.allclose(fresh, np.asarray(ix.vectors), atol=1e-6)
    full = kb.build(cfg, full=True)
    assert full["chunks_embedded"] == full["n_chunks"]


def test_relabel_without_reembedding(corpus):
    root, _, cfg = corpus
    kb.build(cfg)
    c = yaml.safe_load(cfg.read_text())
    c["sources"][0]["privacy"] = "public"
    cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    out = kb.build(cfg)
    assert out["chunks_embedded"] == 0
    ch = kb.Index(root / "index").chunks
    assert set(ch[ch.source == "decisions"].privacy) == {"public"}


def test_refuses_index_inside_git_repo(tmp_path):
    write_corpus(tmp_path)
    cfg = write_config(tmp_path)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    with pytest.raises(PermissionError):
        kb.build(cfg)
    cfg2 = write_config(tmp_path, allow_index_in_git=True)
    assert kb.build(cfg2)["n_chunks"] > 0


def test_eval_reports_hit_at_k(corpus):
    root, _, cfg = corpus
    kb.build(cfg)
    q = root / "queries.yaml"
    q.write_text(yaml.safe_dump([
        {"id": "gate", "query": "which ensemble failed its calibration gate", "expect": ["D-X003"]},
        {"id": "floor", "query": "ray tracer segment floor", "expect": [r"raytracer\.html"]},
        {"id": "miss", "query": "zzzz qqqq", "expect": ["no-such-file"]},
    ]))
    out = kb.evaluate(root / "index", q, k=3)
    assert out["n_queries"] == 3 and out["n_hit"] == 2
    assert {r["id"]: r["hit"] for r in out["queries"]} == {"gate": True, "floor": True, "miss": False}


def test_cli_build_search_info(corpus, cli):
    root, _, cfg = corpus
    code, out = cli("kb", "build", "--config", cfg, "--quiet")
    assert code == 0 and out["n_chunks"] > 0
    code, out = cli("kb", "search", "D-X001", "--index", root / "index", "-k", "2")
    assert code == 0 and out["results"][0]["section"].startswith("D-X001")
    assert "privacy_labels" in out
    code, out = cli("kb", "info", "--index", root / "index")
    assert code == 0 and out["n_files"] == 6 and out["embedding"]["backend"] == "hash"
    code, out = cli("kb", "search", "x", "--index", root / "nowhere")
    assert code == 1 and out["status"] == "error"


@pytest.mark.skipif(os.environ.get("SEISMO_KB_TEST_FASTEMBED") != "1", reason="downloads a model")
def test_fastembed_backend(corpus):
    root, _, cfg = corpus
    c = yaml.safe_load(cfg.read_text())
    c["embedding"] = {"backend": "fastembed"}
    cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    kb.build(cfg)
    ix = kb.Index(root / "index")
    assert ix.manifest["embedding"]["dim"] == 384
    res = ix.search("why were the offshore earthquakes located too deep", k=2, mode="dense")
    assert any(r["section"].startswith("D-X001") for r in res)
