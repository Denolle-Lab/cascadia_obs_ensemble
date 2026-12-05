"""Self-contained HTML report for a run directory (lesson L112).

Command
  html <run_dir> [--claims claims.json] [--out report.html]

Reads manifest.json, checks.json and the tables in outputs/, and claims.json (keys can_claim,
cannot_claim, limitations, reproduction, optional manuscript_bullets; each a list of strings).
Without --claims, <run_dir>/claims.json is used if present. Writes one HTML file with inline CSS
and figures embedded as base64 PNG. No number is computed here that is not in a table of the run.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from ._common import now_iso

STATUS_ORDER = ("fail", "error", "warn", "pass", "not_applicable")
# reserved status colours (good / warning / serious / critical) plus a neutral grey
STATUS_COLOUR = {"pass": "#0aac23", "warn": "#fbb315", "error": "#f18a59", "fail": "#dc3c3d",
                 "not_applicable": "#9c9c9c"}
VERDICT_TEXT = {
    "block": "A critical check failed or could not run. Do not use these products downstream until the "
             "cause is found and fixed.",
    "caution": "Some checks failed, warned or could not run. Read them before using these products.",
    "clear": "Every applicable check passed.",
}
CLAIM_SECTIONS = (("can_claim", "What we can claim"), ("cannot_claim", "What we cannot claim"),
                  ("limitations", "Limitations"), ("reproduction", "Reproduction commands"))

CSS = """
body{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;color:#191919;background:#fff;
max-width:1100px;margin:2em auto;padding:0 1em;line-height:1.45}
h1{font-size:1.6em;margin-bottom:.2em}h2{font-size:1.2em;margin-top:1.8em;border-bottom:1px solid #ddd;
padding-bottom:.2em}h3{font-size:1em;margin:1.2em 0 .3em}
table{border-collapse:collapse;width:100%;font-size:.86em;margin:.4em 0}
th,td{border-bottom:1px solid #e5e5e5;padding:4px 6px;text-align:left;vertical-align:top}
th{background:#f6f6f6;font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
.meta td:first-child{color:#666;width:12em}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:.85em;font-weight:600;color:#191919}
.s-fail{background:#dc3c3d;color:#fff}.s-error{background:#f18a59}.s-warn{background:#fbb315}
.s-pass{background:#0aac23;color:#fff}.s-not_applicable{background:#e0e0e0}
.verdict{padding:.8em 1em;border-radius:6px;margin:1em 0;border-left:8px solid}
.v-block{background:#fdecec;border-color:#dc3c3d}.v-caution{background:#fff6e0;border-color:#fbb315}
.v-clear{background:#e8f7ea;border-color:#0aac23}.v-none{background:#f0f0f0;border-color:#9c9c9c}
.verdict b{font-size:1.15em}.missing{color:#a33;font-style:italic}
pre{background:#f6f6f6;padding:.6em;overflow-x:auto;font-size:.85em}
img{max-width:100%;height:auto}.small{color:#666;font-size:.85em}
"""


def _esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _load_json(p: Path) -> tuple[Any, str | None]:
    if not p.exists():
        return None, f"{p.name} not found"
    try:
        return json.loads(p.read_text()), None
    except json.JSONDecodeError as exc:
        return None, f"{p.name} is not valid JSON: {exc}"


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, dict)):
        return _esc(json.dumps(v)[:200])
    return _esc(v)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _status_figure(checks: list[dict]) -> str | None:
    if not checks:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = {s: sum(c.get("status") == s for c in checks) for s in STATUS_ORDER}
    labels = [s.replace("_", " ") for s in STATUS_ORDER]
    fig, ax = plt.subplots(figsize=(6.0, 2.2))
    y = range(len(STATUS_ORDER))
    ax.barh(list(y), [counts[s] for s in STATUS_ORDER], color=[STATUS_COLOUR[s] for s in STATUS_ORDER],
            height=0.6, edgecolor="white", linewidth=2)
    for i, s in enumerate(STATUS_ORDER):
        ax.text(counts[s] + 0.1, i, str(counts[s]), va="center", fontsize=9, color="#191919")
    ax.set_yticks(list(y), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("number of checks", fontsize=9, color="#666666")
    ax.set_xlim(0, max(counts.values()) + 1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.set_title("Check results by status", fontsize=10, color="#191919", loc="left")
    return _png(fig)


def _depth_figure(tables: list[tuple[Path, pd.DataFrame]]) -> str | None:
    for _, df in tables:
        if {"depth_km", "dist_min_km"} <= set(df.columns) and len(df) > 1:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6.0, 3.4))
            ax.scatter(pd.to_numeric(df["dist_min_km"], errors="coerce"),
                       pd.to_numeric(df["depth_km"], errors="coerce"), s=12, color="#257de0",
                       edgecolor="white", linewidth=0.5)
            ax.invert_yaxis()
            ax.set_xlabel("distance to the nearest station with a pick (km)", fontsize=9, color="#666666")
            ax.set_ylabel("depth (km, catalog datum)", fontsize=9, color="#666666")
            ax.set_title("Depth against nearest-station distance", fontsize=10, color="#191919", loc="left")
            ax.grid(color="#eeeeee", linewidth=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors="#666666", labelsize=9)
            return _png(fig)
    return None


def _find_tables(rd: Path, limit: int = 12) -> list[tuple[Path, pd.DataFrame]]:
    out = []
    od = rd / "outputs"
    if not od.is_dir():
        return out
    for p in sorted(od.rglob("*")):
        if p.suffix.lower() not in (".csv", ".parquet", ".tsv") or not p.is_file():
            continue
        try:
            df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else \
                pd.read_csv(p, sep="\t" if p.suffix.lower() == ".tsv" else ",")
        except Exception:
            continue
        out.append((p, df))
        if len(out) >= limit:
            break
    return out


def _table_html(df: pd.DataFrame, n_rows: int = 8, n_cols: int = 12) -> str:
    cols = list(df.columns[:n_cols])
    head = "".join(f"<th>{_esc(c)}</th>" for c in cols)
    rows = []
    for _, r in df.head(n_rows).iterrows():
        cells = []
        for c in cols:
            v = r[c]
            num = pd.api.types.is_number(v) and not isinstance(v, bool)
            cells.append(f"<td class='num'>{_fmt(v)}</td>" if num else f"<td>{_fmt(v)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    more = f" (first {n_cols} of {len(df.columns)} columns)" if len(df.columns) > n_cols else ""
    return (f"<p class='small'>{len(df)} rows, {len(df.columns)} columns{more}; first "
            f"{min(n_rows, len(df))} rows shown.</p><table><tr>{head}</tr>{''.join(rows)}</table>")


def _list_section(items: Any, code: bool = False) -> str:
    if not items:
        return "<p class='missing'>Not provided.</p>"
    if isinstance(items, str):
        items = [items]
    if code:
        return "<pre>" + "\n".join(_esc(i) for i in items) + "</pre>"
    return "<ul>" + "".join(f"<li>{_esc(i)}</li>" for i in items) + "</ul>"


def render_html(run_dir, claims=None, out=None) -> dict[str, Any]:
    """Write the report; return a summary (path, verdict, counts, missing sections)."""
    rd = Path(run_dir).resolve()
    if not rd.is_dir():
        raise FileNotFoundError(f"run directory not found: {rd}")
    manifest, m_err = _load_json(rd / "manifest.json")
    checks_doc, c_err = _load_json(rd / "checks.json")
    if isinstance(claims, dict):
        claims_doc, cl_err = claims, None
    else:
        cp = Path(claims) if claims else rd / "claims.json"
        claims_doc, cl_err = _load_json(cp) if (claims or cp.exists()) else (None, "claims.json not provided")
    manifest = manifest or {}
    checks = (checks_doc or {}).get("checks", [])
    verdict = (checks_doc or {}).get("verdict")
    tables = _find_tables(rd)
    code = manifest.get("code") or {}
    title = f"{manifest.get('region_id') or (checks_doc or {}).get('region_id') or 'region'} / " \
            f"{manifest.get('study_id', 'study')} / {manifest.get('stage', rd.name)}"
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{_esc(title)}</title>"
             f"<style>{CSS}</style></head><body>", f"<h1>{_esc(title)}</h1>"]
    meta = [("Region", manifest.get("region_id") or (checks_doc or {}).get("region_id")),
            ("Study", manifest.get("study_id")), ("Stage", manifest.get("stage")), ("Agent", manifest.get("agent")),
            ("Started", manifest.get("started_at")), ("Finished", manifest.get("finished_at")),
            ("Code commit", f"{code.get('commit')}{' (uncommitted changes)' if code.get('dirty') else ''}"
             if code else None),
            ("Checks generated", (checks_doc or {}).get("generated_at")),
            ("Checks code commit", (checks_doc or {}).get("code_commit")),
            ("Report generated", now_iso()), ("Run directory", str(rd))]
    parts.append("<table class='meta'>" + "".join(
        f"<tr><td>{_esc(k)}</td><td>{_esc(v) if v not in (None, '') else '<span class=missing>not recorded</span>'}"
        "</td></tr>" for k, v in meta) + "</table>")
    if m_err:
        parts.append(f"<p class='missing'>{_esc(m_err)}: the run has no trace of inputs and code.</p>")

    # verdict
    vclass = verdict if verdict in VERDICT_TEXT else "none"
    vtext = VERDICT_TEXT.get(verdict, f"No verdict: {c_err or 'checks.json has no verdict'}. Run the battery first.")
    summ = (checks_doc or {}).get("summary") or {}
    stext = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in summ.items() if v) if summ else ""
    parts.append(f"<div class='verdict v-{vclass}'><b>Verdict: {_esc(verdict or 'none')}</b><br>{_esc(vtext)}"
                 + (f"<br><span class='small'>{_esc(stext)}</span>" if stext else "") + "</div>")

    # checks
    parts.append("<h2>Checks</h2>")
    if checks:
        fig = _status_figure(checks)
        if fig:
            parts.append(f"<img alt='Bar chart of check results by status' src='{fig}'>")
        order = {s: i for i, s in enumerate(STATUS_ORDER)}
        rows = []
        for c in sorted(checks, key=lambda c: (order.get(c.get("status"), 9), c.get("check_id", ""))):
            st = c.get("status", "")
            ev = "<br>".join(_esc(e) for e in c.get("evidence", []) or [])
            rows.append(f"<tr><td>{_esc(c.get('check_id'))}</td><td><span class='badge s-{_esc(st)}'>"
                        f"{_esc(st.replace('_', ' '))}</span></td><td>{_esc(c.get('severity', ''))}</td>"
                        f"<td>{_esc(', '.join(c.get('lesson_ids', []) or []))}</td>"
                        f"<td class='num'>{_fmt(c.get('value'))}</td><td>{_esc(c.get('threshold'))}</td>"
                        f"<td>{_esc(c.get('message'))}</td><td class='small'>{ev}</td></tr>")
        parts.append("<table><tr><th>Check</th><th>Status</th><th>Severity</th><th>Lessons</th><th>Value</th>"
                     "<th>Threshold</th><th>Message</th><th>Evidence</th></tr>" + "".join(rows) + "</table>")
    else:
        parts.append(f"<p class='missing'>No checks to show ({_esc(c_err or 'empty checks list')}).</p>")

    # tables and figures from outputs
    parts.append("<h2>Tables in outputs/</h2>")
    dfig = _depth_figure(tables)
    if dfig:
        parts.append(f"<img alt='Scatter of depth against nearest-station distance' src='{dfig}'>")
    if tables:
        for p, df in tables:
            parts.append(f"<h3>{_esc(p.relative_to(rd))}</h3>" + _table_html(df))
    else:
        parts.append("<p class='missing'>No tables found in outputs/.</p>")

    # inputs and outputs from the manifest
    io_rows = []
    for kind in ("inputs", "outputs", "tools"):
        for e in manifest.get(kind, []) or []:
            io_rows.append(f"<tr><td>{kind[:-1]}</td><td>{_esc(e.get('role') or e.get('name'))}</td>"
                           f"<td>{_esc(e.get('path'))}</td><td class='small'>{_esc((e.get('sha256') or '')[:12])}"
                           f"</td><td>{_esc(e.get('licence', ''))}</td></tr>")
    if io_rows:
        parts.append("<h2>Inputs and outputs (manifest)</h2><table><tr><th>Kind</th><th>Role</th><th>Path</th>"
                     "<th>sha256</th><th>Licence</th></tr>" + "".join(io_rows) + "</table>")

    # claims
    missing = []
    if claims_doc is None:
        parts.append(f"<h2>Claims</h2><p class='missing'>{_esc(cl_err)}: the can-claim, cannot-claim, "
                     "limitations and reproduction sections are empty.</p>")
    for key, head in CLAIM_SECTIONS:
        items = (claims_doc or {}).get(key)
        if not items:
            missing.append(key)
        parts.append(f"<h2>{_esc(head)}</h2>" + _list_section(items, code=(key == "reproduction")))
    if claims_doc and claims_doc.get("manuscript_bullets"):
        parts.append("<h2>Manuscript bullets</h2>" + _list_section(claims_doc["manuscript_bullets"]))
    parts.append("<p class='small'>Every number above comes from a file in the run directory. "
                 "Generated by seismo-agents report.</p></body></html>")

    out_path = Path(out) if out else rd / "report.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return {"report": str(out_path), "verdict": verdict, "n_checks": len(checks), "n_tables": len(tables),
            "claims_provided": claims_doc is not None, "missing_sections": missing,
            "notes": [e for e in (m_err, c_err, cl_err) if e]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("html", help="render a self-contained HTML report")
    h.add_argument("run_dir")
    h.add_argument("--claims")
    h.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        res = render_html(a.run_dir, a.claims, a.out)
    except Exception as exc:
        print(json.dumps({"status": "error", "message": f"could not run: {type(exc).__name__}: {exc}"}))
        sys.exit(1)
    print(json.dumps(res, indent=2))
    sys.exit(0)


if __name__ == "__main__":
    main(sys.argv[1:])
