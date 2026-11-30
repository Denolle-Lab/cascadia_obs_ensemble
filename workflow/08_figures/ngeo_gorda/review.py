"""Self-contained review page of the Nature Geoscience figure set, storyline Gorda: <out>/review.html.

Every figure is embedded as a web JPEG (data URI, 1,800 px wide), with its size in mm, its status tag (complete /
provisional / awaiting gate result), the caption draft and the inputs; plus the gate-table status, the format and
colour checks, the Extended Data list (built and planned) and the rerun recipe. Nothing outside <out> is written.
"""
from __future__ import annotations

import base64
import html
import io
import json
from datetime import datetime
from pathlib import Path

import common as C
import ngeo_style as S

MAIN = ["fig1_setting", "fig2_sections", "fig3_gate_test", "fig4_age_depth", "fig5_stress"]
ED = ["ed1_isotherm_variants", "ed2_matching_calibration", "ed3_controls", "ed4_time"]
ED_PLANNED = [
    ("Extended Data · Secondary and tertiary depth sources", "Gong & Lee (2025) GrowClust and Liu et al. (2026) "
     "Mendocino catalogs against the isotherms (gate table secondary.csv), moment-tensor source-by-source table "
     "(mt_offsets.csv, mt_steps.csv). Planned; built after the verdict is committed."),
    ("Extended Data · Station geometry and depth", "D90 residuals against distance to the nearest station (Q2 control "
     "C3) and the near-OBS subsets of both catalogs (geom, b-geom). Planned."),
    ("Extended Data · Transform geotherm choice", "MFZ base against the young-side, old-side and two-sided 800 °C "
     "isotherms for every decisive run (decisive_runs.csv old_side_below; RULES 9.5). Planned."),
]
STYLE = [
    ("Widths", f"Nature Geoscience final widths: {S.COL1 * 10:.0f} mm (single column, Fig. 4) and {S.COL2 * 10:.0f} mm "
               f"(double column); every figure at most {S.MAX_H * 10:.0f} mm tall."),
    ("Type", f"One sans-serif family (Nimbus Sans, Helvetica metrics), {S.FS['small']:g} pt ticks and notes, "
             f"{S.FS['base']:g} pt labels, {S.FS['letter']:g} pt bold lowercase panel letters a, b, c."),
    ("Output", "Vector PDF with embedded fonts (pdf.fonttype 42; dense layers rasterised at 300 dpi) and a 300 dpi PNG."),
    ("Colour maps", "Crameri: batlow (plate age), vik (depth relative to the 800 °C isotherm, centred on 0), lajolla "
                    "(isotherm depth), lipari kept for time; categorical: Okabe-Ito for depth sources and faulting "
                    "styles, the paper's boundary-type palette (with markers) for segment types."),
    ("Isotherms", "600 and 800 °C (350 °C where shown) in three lightness steps of one hue; half-space solid, GDH1 "
                  "plate dashed; labelled in line."),
    ("Symbols", "Marker area from magnitude with the paper_style law (diameter 0.8 pt × 10^(0.2 M))."),
    ("Maps", "Mercator, GMRT relief, scale bar and north arrow on every map, plate boundaries v2 (D-B117)."),
    ("Axes", "Units on every axis; no dual y axes (time series are stacked panels on one time axis)."),
    ("Numbers", "Captions take numbers from the files only (manifest facts, gate tables, Q2 tables)."),
]
CSS = """
:root { --ink:#1b1b1b; --ink2:#5c5c5c; --rule:#e4e4e4; --bg:#ffffff; --panel:#f7f7f5; --accent:#2B6CB0;
        --ok:#1f7a4d; --wait:#b03a2e; --prov:#8a4b00; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 "Helvetica Neue", Helvetica, Arial, sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 28px 16px 80px; }
h1 { font-size: 26px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 19px; margin: 44px 0 10px; padding-top: 14px; border-top: 1px solid var(--rule); }
h3 { font-size: 16px; margin: 0 0 6px; }
.meta { color: var(--ink2); font-size: 13px; }
.fig { margin: 26px 0 38px; }
.fig img { width: 100%; height: auto; border: 1px solid var(--rule); background: #fff; }
.cap { background: var(--panel); border-radius: 6px; padding: 10px 14px; margin: 10px 0 0; font-size: 14px; }
.tag { display:inline-block; font-size: 12px; font-weight: 600; padding: 1px 8px; border-radius: 10px; margin-left: 8px;
       vertical-align: 2px; border: 1px solid currentColor; }
.tag.complete { color: var(--ok); } .tag.awaiting { color: var(--wait); } .tag.provisional { color: var(--prov); }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0; display:block; overflow-x:auto; }
td, th { border-bottom: 1px solid var(--rule); padding: 4px 10px 4px 0; text-align: left; vertical-align: top; }
th { color: var(--ink2); font-weight: 600; }
.sw { display:inline-block; width: 12px; height: 12px; border-radius: 2px; vertical-align: -1px; margin-right: 6px; }
code, pre { font: 12.5px/1.45 Menlo, Consolas, monospace; background: var(--panel); border-radius: 4px; }
pre { padding: 10px 12px; overflow-x: auto; white-space: pre-wrap; }
.toc a { margin-right: 14px; color: var(--accent); text-decoration: none; font-size: 14px; }
.verdict { border-left: 4px solid var(--wait); padding: 6px 12px; background: #fbf3f2; margin: 12px 0; }
.verdict.final { border-color: var(--ok); background: #f1f8f4; }
@media (max-width: 640px) { body { font-size: 14px; } }
"""


def md(s):
    """Caption markup: **bold** -> <b>."""
    import re
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(s))


def jpeg_uri(png, width=1800, quality=86):
    from PIL import Image
    im = Image.open(png).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def tag(status):
    s = str(status)
    cls = "complete" if s == "complete" else "awaiting" if s.startswith("awaiting") else "provisional"
    return f"<span class='tag {cls}'>{html.escape(s)}</span>"


def make(cfg):
    out = Path(cfg["out"])
    man = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    gate = C.Gate(cfg)
    head = C.git("rev-parse", "--short", "HEAD").strip()
    branch = C.git("rev-parse", "--abbrev-ref", "HEAD").strip()
    built = datetime.now().astimezone().strftime("%a %d %b %Y %H:%M %Z")
    # gate status
    import f3_test
    vt = f3_test.verdict_text(gate)
    if vt is None:
        vhtml = "<div class='verdict'><b>Gate verdict:</b> awaiting gate result (verdict.csv not written).</div>"
    else:
        vhtml = (f"<div class='verdict{' final' if gate.final else ''}'><b>Gate verdict (D-B118):</b> "
                 f"{html.escape(vt[0])}{(' — ' + html.escape(vt[1])) if vt[1] else ''}. "
                 + ("Committed on the gate branch." if gate.final else
                    "<b>verdict.csv is written but not committed</b>: test panels are provisional; rerun "
                    "<code>fig3 ed2 ed3 review</code> after the commit.") + "</div>")
    st = gate.status()
    gtab = ["<table><tr><th>gate table (RULES §15)</th><th>state</th></tr>"]
    for k, v in st.items():
        gtab.append(f"<tr><td><code>{k}.csv</code></td><td>{html.escape(v) if v else 'not written'}</td></tr>")
    gtab.append("</table>")
    # figure list
    rows, body, toc = [], [], []
    for sec, names in (("Main figures", MAIN), ("Extended Data", ED)):
        body.append(f"<h2 id='{sec.split()[0].lower()}'>{sec}</h2>")
        for n in names:
            e = man.get(n)
            if e is None:
                body.append(f"<div class='fig'><h3>{html.escape(n)}</h3><p class='meta'>not built</p></div>")
                continue
            title = e.get("title", n)
            toc.append(f"<a href='#{n}'>{html.escape(title.split(' · ')[0])}</a>")
            w, h = e.get("size_cm", (0, 0))
            rows.append(f"<tr><td><a href='#{n}'>{html.escape(title)}</a></td><td>{w * 10:.0f} × {h * 10:.0f} mm</td>"
                        f"<td>{tag(e.get('status', ''))}</td><td>{html.escape(', '.join(e.get('gate_inputs', [])) or '—')}"
                        "</td></tr>")
            png = out / f"{n}.png"
            img = jpeg_uri(png) if png.exists() else ""
            body.append(
                f"<div class='fig' id='{n}'><h3>{html.escape(title)}{tag(e.get('status', ''))}</h3>"
                f"<div class='meta'>{w * 10:.0f} × {h * 10:.0f} mm · files {html.escape(', '.join(e.get('files', [])))} "
                f"in {html.escape(str(out))} · built {html.escape(str(e.get('built', '')))}</div>"
                f"<img loading='lazy' src='{img}' alt='{html.escape(title)}'>"
                f"<div class='cap'>{md(e.get('caption', ''))}</div>"
                f"<div class='meta' style='margin-top:6px'>Inputs: {html.escape(', '.join(e.get('inputs', [])))}"
                + (f" · gate tables: {html.escape(', '.join(e.get('gate_inputs', [])))}" if e.get('gate_inputs') else "")
                + "</div></div>")
    for t, d in ED_PLANNED:
        rows.append(f"<tr><td>{html.escape(t)}</td><td>—</td><td>{tag('awaiting gate result')}</td>"
                    f"<td>{html.escape(d)}</td></tr>")
    # colour checks
    chk = json.loads((out / "palette_check.json").read_text()) if (out / "palette_check.json").exists() else None
    pal = ["<h2 id='style'>Format and colour</h2><table>"]
    for k, v in STYLE:
        pal.append(f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>")
    pal.append("</table>")
    if chk:
        for key, lab in (("sources", "Depth-source colours (Okabe-Ito)"), ("isotherms", "Isotherm colours")):
            pal.append(f"<h3 style='margin-top:18px'>{lab}</h3><table><tr><th>pair</th><th>normal ΔE</th>"
                       "<th>worst protan/deutan ΔE</th><th>tritan ΔE</th><th>verdict</th></tr>")
            for r in chk[key]:
                pal.append(f"<tr><td>{html.escape(r['a'])} / {html.escape(r['b'])}</td><td>{r['normal']}</td>"
                           f"<td>{r['cvd']}</td><td>{r['tritan']}</td><td>{html.escape(r['verdict'])}</td></tr>")
            pal.append("</table>")
        pal.append("<p class='meta'>OKLab ΔE × 100 with Machado et al. (2009) dichromacy simulation (paper_style "
                   "method): target ≥ 8 under dichromacy and ≥ 15 for normal vision. Every source also has its own "
                   "marker and row label, every isotherm its line label, so identity never rests on colour alone.</p>")
        p = out / "palette_cvd.png"
        if p.exists():
            pal.append(f"<img src='{jpeg_uri(p, 1400)}' style='max-width:100%' alt='colour maps under CVD'>")
    fmt = []
    for n in MAIN + ED:
        e = man.get(n)
        if e:
            w, h = e["size_cm"]
            ok = (abs(w - S.COL1) < 0.05 or abs(w - S.COL2) < 0.05) and h <= S.MAX_H + 0.05
            fmt.append(f"<tr><td>{html.escape(n)}</td><td>{w * 10:.0f} mm</td><td>{h * 10:.0f} mm</td>"
                       f"<td>{'pass' if ok else 'check'}</td></tr>")
    fonts = (out / "pdffonts.txt").read_text() if (out / "pdffonts.txt").exists() else "pdffonts not run"
    rerun = f"""<h2 id='rerun'>Rerun</h2>
<p>All figures, the manifest and this page (niced, two threads):</p>
<pre>bash workflow/08_figures/ngeo_gorda/run_ngeo_gorda_figs.sh            # everything
bash workflow/08_figures/ngeo_gorda/run_ngeo_gorda_figs.sh fig3 ed2 ed3 review   # after the gate verdict is committed</pre>
<p>The gate is read from <code>{html.escape(cfg['gate_tables'])}</code> and <code>{html.escape(cfg['gate_big'])}</code>;
the verdict counts as final only when <code>verdict.csv</code> is committed on <code>{html.escape(cfg.get('gate_branch', ''))}</code>
with the same content. Q2 code is loaded from git blobs {html.escape(cfg['q2_common_blob'][:10])} (q2_common.py) and
{html.escape(cfg['q2_analysis_blob'][:10])} (q2_analysis.py), the hashes the gate test asserts.</p>
<p class='meta'>Configuration: {html.escape(cfg['config_path'])}</p>
<h3>Size check</h3><table><tr><th>figure</th><th>width</th><th>height</th><th>Nature Geoscience</th></tr>{''.join(fmt)}</table>
<h3>Embedded fonts (pdffonts)</h3><pre>{html.escape(fonts)}</pre>"""
    page = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'><title>Gorda figures review</title><style>{CSS}</style>
</head><body><main>
<h1>Nature Geoscience figures: Gorda storyline</h1>
<div class='meta'>"A young oceanic plate breaks below its thermal limit." Draft figure set for the D-B118 gate (Gorda
depths). Catalog {html.escape(cfg['label'])}, segments on plate boundaries v2 (D-B117), Q2 (D-B115) units and
isotherms. Built {built}; branch {html.escape(branch)} at {html.escape(head)}. Private working page.</div>
{vhtml}
<p class='toc'>{''.join(toc)} <a href='#style'>Format</a> <a href='#rerun'>Rerun</a></p>
<h2 id='list'>Display items</h2>
<table><tr><th>item</th><th>size</th><th>status</th><th>gate inputs / plan</th></tr>{''.join(rows)}</table>
<p class='meta'>Status: <b>complete</b> = outcome-independent, drawn from committed inputs; <b>awaiting gate
result</b> = reads gate tables whose verdict is not committed yet (drawn as they stand, or a stamped placeholder
where a table is missing); <b>provisional</b> = an outcome-independent figure that overlays a gate table.</p>
<h3>Gate tables</h3>{''.join(gtab)}
{''.join(body)}
{''.join(pal)}
{rerun}
</main></body></html>"""
    (out / "review.html").write_text(page)
    print(f"wrote {out / 'review.html'} ({len(page) / 1e6:.1f} MB)")
