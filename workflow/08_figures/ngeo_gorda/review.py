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
ED = ["ed1_isotherm_variants", "ed2_matching_calibration", "ed3_controls", "ed4_time", "ed5_mt_centroids",
      "ed6_depth_evidence", "ed7_age_full", "ed8_sources"]
ED_PLANNED = [
    ("Extended Data · Per-bin depth histograms", "Depth histogram of every GP, MFZ and BL 0.5° bin with its D90 and the "
     "800 °C isotherm band (critique should-fix). Not built in this pass."),
    ("Extended Data · Relocation sensitivity", "Q2's no-tomography and Vp/Vs draws (draws_notomo.npz etc.) per segment; "
     "ED6e already shows a +3% Vp/Vs synthetic and ED1 the 7.5/8.0 km/s levels. Not built in this pass."),
    ("Fig. 4 literature · global compilations", "Wiens & Stein (1983), Chen & Molnar (1983) and McKenzie et al. (2005) "
     "tables still to be transcribed into literature_depth_age.csv (source and page recorded per row); the figure "
     "reads the file and draws whatever rows it holds."),
]
CHANGES = [
    ("must", "Gate machinery out of the publication build", "Fig. 3, ED2, ED3 have no verdict banner, no provisional "
     "line and no run codes; plain words throughout (this study / independent catalog, same events / all events / "
     "≤ 15 km from an OBS / without aftershock sequences / below sea level / below the seafloor). The coded build is "
     "kept: NGEO_CODED=1 bash run_ngeo_gorda_figs.sh fig3 ed3 writes coded/fig3_gate_test_coded and "
     "coded/ed3_controls_coded (f3_test_coded.py, ed3_controls_coded.py)."),
    ("must", "Fig. 3b,c too dense", "Replaced by ECDFs of depth minus the local 800 °C isotherm (a GP, b MFZ: ours, ours "
     "on the matched events, independent same events and all events, each independent curve a band between the two "
     "datum readings; D90 line at 0.9; 3 km band shaded) and one compact summary (d): 5 sources × 2 segments + Blanco "
     "reference, half-space dot with GDH1 tick, both readings as one range. The calibrated, declustered and other runs "
     "are in ED3. Deviation: the offset-shifted run (a) stays in the main figure because it alone makes MFZ marginal; "
     "without it the main figure would hide the reason for the verdict."),
    ("must", "Not-computable runs drawn", "Never drawn: Fig. 3d and ED3 write 'n = 21, below the minimum' (or 'too few "
     "matched events')."),
    ("must", "MT stars and centroid offset", "Fig. 3e labels each subset (GP all located n = 24; MFZ quality A–C n = 17; "
     "MFZ all located n = 23; committed mt_offsets.csv). New ED5: quantised ComCat depths (most common 18, 24, 8, 11, "
     "11.5, 21 km; grid step 3 km nc, 1 km nn, 0.1 km us from mt_steps.csv), ours − MT by subset and Mw cut, "
     "independent − MT, centroid depth vs age (old Fig. 5d, caption corrected), centroid − isotherm. The 1-D model "
     "name is NOT in the ComCat product metadata; the caption says so (see awaiting)."),
    ("must", "Direct depth evidence", "New ED6 (outcome-independent): waveforms of a deep GP (GB281.Z5, 9 km) and a deep "
     "MFZ (GB331.Z5, 3 km) event with our picks and the S predicted for 10/20/30 km; S − P depth vs our depth for all "
     "206 near-OBS events; S − P residuals; synthetic recovery with the real station geometry and the relocation "
     "grids (with a +3% Vp/Vs error). Result: GP S − P depths are slightly deeper than ours, MFZ S − P depths a few km "
     "shallower (still 15–30 km below sea level), consistent with MFZ marginal."),
    ("must", "Independent events in the water (Fig. 2b)", "Each independent event is a vertical bar from its sea-level "
     "to its seafloor reading (same symbol both ends), stated in the panel; also in 2c and ED2a. Nothing moved or hidden."),
    ("must", "Colour clash independent catalog vs isotherms", "Independent catalog is Okabe-Ito blue (sky blue for all "
     "events) everywhere; isotherms keep the lajolla yellow-red family only. One meaning per colour (ngeo_style.py)."),
    ("must", "Isotherm uncertainty", "Pink band = 2.5–97.5% of the half-space 800 °C isotherm over Q2's thermal draws "
     "(κ × U(0.8, 1.2), Tm U(1300, 1400), age × exp(0.15 N)) in Fig. 2b–d, Fig. 4a and ED5c; in 2b the band also spans "
     "the ±45 km swath."),
    ("must", "Implied temperature", "Fig. 4b: temperature at D90 under half-space cooling for every bin (GP 1,126–1,154 °C, "
     "MFZ 1,064–1,135 °C, BL 513–1,199 °C); Fig. 5d compares it with the brittle–ductile transition (688–731 °C)."),
    ("must", "Gorda Ridge axis bins", "Removed from Fig. 4 (ages < 0.3 Myr) and shown in full, labelled GR and AX, in ED7 "
     "with a caption sentence. Raised to the coordinator as a root-cause item (below)."),
    ("must", "Literature in Fig. 4", "literature_depth_age.csv (source, DOI, datum, transcription source per row): "
     "Choy & McGarr 2002 (Gorda 7–29 km bsf), Kuna et al. 2019 (Blanco Ridge mantle events 8–13 km bsf), Ren et al. "
     "2023 (eastern Blanco 4–10 km bsf), drawn as green ranges. Wiens & Stein, Chen & Molnar, McKenzie et al. tables "
     "and Wei & McGuire 2014 could not be transcribed here (no verified access); listed as awaiting."),
    ("must", "Fig. 5 P axes of normal events", "Bars are SHmax (Lund & Townend 2007, R = 0.5); roses are SHmax without "
     "normal-faulting tensors (count stated), with a radial count scale and a 95% bootstrap wedge on the axial mean."),
    ("must", "Fig. 5d caption wrong, clipped centroids", "Panel moved to ED5c with the corrected caption (depth minus the "
     "water depth) and arrows plus a count for centroids above the seafloor."),
    ("must", "Quantitative 'why'", "Fig. 5d is now a strength envelope: Byerlee strike-slip friction and dry-olivine "
     "creep (Hirth & Kohlstedt 2003) for 3 and 5 Myr at 1e-15 and 1e-14 1/s; transition at 9.7–12.9 km and 688–731 °C, "
     "against D90 at 18.5–24.3 km bsf (GP) and 25.8–32.8 km (MFZ)."),
    ("must", "Overclaiming", "Every MFZ statement carries the verdict word ('independent test: marginal') in Fig. 1b, "
     "2c, 3, 4; caption titles are built from the committed verdict (GP below, MFZ marginal); Fig. 4 title is about GP "
     "with Blanco at the isotherm."),
    ("must", "Captions", "No D-B codes, hashes, P_abc, Q2, tier, phase18 or file names in captions; one finding sentence "
     "as title; Fig. 3 caption ~250 words."),
    ("should", "Fig. 1a clutter", "Smaller grey stations, other events at alpha 0.25, 5 and 10 Myr isochrons labelled, "
     "PA–NA arrow on the Pacific plate, JdF–NA labelled 'MORVEL has no Gorda plate', MORVEL (DeMets et al. 2010) "
     "cited, inset removed, MFZ label on the zone, white M ≥ 5 stars."),
    ("should", "Fig. 1b", "Asymmetric vik scale −6 to +21 km with 0 marked; shares with 95% over depth-error and thermal "
     "draws; note that the test uses D90 per bin."),
    ("should", "Map extents and furniture", "Fig. 1 and Fig. 5 share one extent; Fig. 2a is a stated zoom; scale bar "
     "lower left, north arrow upper right on every map."),
    ("should", "Fig. 5a and title", "Plain relief with labelled 10/15/20 km isotherm-depth contours; title states N–S "
     "compression of the plate interior and right-lateral shear on the MFZ; no empty 'thrust' legend entry."),
    ("should", "Fig. 2 details", "Sections 1–1′, 2–2′, 3–3′; VE on every section; ±20 km lines of 2–2′ drawn; D90 at "
     "bin centres (no 40 km bars); Gorda-side and Pacific-side 800 °C lines labelled; age step drawn in 2a and shaded "
     "in 2d with the offset from the trace in the caption."),
    ("should", "Fig. 3a bimodality", "Offsets shown as histograms (both readings). Offset vs along-strike distance: not "
     "built (ED planned)."),
    ("should", "Fig. 4 layout", "One panel (half-space solid, GDH1 dashed), labels GP/MFZ/BL/MTJ, legend markers match, "
     "datum 'below the seafloor' on its axis."),
    ("should", "Blanco as control", "BL highlighted in Fig. 4 and a reference row in Fig. 3d."),
    ("should", "ED4", "Count axis log10(1 + n) with event labels; D90 per deployment year (MFZ 28 → 36 km between "
     "2012–13 and 2014–15) stated in the caption."),
    ("should", "ED additions", "ED5 (MT), ED6 (S − P and synthetic), ED7 (ridge axis), ED8 (Gong & Lee and Liu from "
     "secondary.csv, transform geotherm choice, D90 against nearest-station distance)."),
    ("should", "ED2", "Blue for the independent catalog, R1–R2 bars, legend spacing fixed, plain row labels. Marginal "
     "histograms not added."),
    ("should", "Wording", "'base of seismicity (D90)', 'well-constrained depths', 'located earthquakes (quality A–C)'. "
     "Deviation: 'all located events' is not used for tier A–C because it would be wrong (all located GP events are "
     "5,497; quality A–C 356)."),
]
STYLE = [
    ("Widths", f"Nature Geoscience final widths: {S.COL1 * 10:.0f} mm (single column, Fig. 4) and {S.COL2 * 10:.0f} mm "
               f"(double column); every figure at most {S.MAX_H * 10:.0f} mm tall."),
    ("Type", f"One sans-serif family (Nimbus Sans, Helvetica metrics), {S.FS['small']:g} pt ticks and notes, "
             f"{S.FS['base']:g} pt labels, {S.FS['letter']:g} pt bold lowercase panel letters a, b, c."),
    ("Output", "Vector PDF with embedded fonts (pdf.fonttype 42; dense layers rasterised at 300 dpi) and a 300 dpi PNG."),
    ("Colour maps", "Crameri: batlow (plate age), vik (depth relative to the 800 °C isotherm, −6 to +21 km, 0 marked). "
                    "One meaning per categorical colour: greys/black = this study; blue = independent catalog (sky "
                    "blue = its full population); reddish purple = moment-tensor centroids; bluish green = published "
                    "depth ranges; lajolla yellow-red = isotherms only; faulting styles in greys with line style."),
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
    import f3_test_coded
    vt = f3_test_coded.verdict_text(gate)
    if vt is None:
        vhtml = "<div class='verdict'><b>Gate verdict:</b> awaiting gate result (verdict.csv not written).</div>"
    else:
        vhtml = (f"<div class='verdict{' final' if gate.final else ''}'><b>Gate verdict (D-B118):</b> "
                 f"{html.escape(vt[0])}{(' — ' + html.escape(vt[1])) if vt[1] else ''}. "
                 + ("Committed on the gate branch (verdict.csv blob matches); test panels are final." if gate.final else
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
                   "method): target ≥ 8 under dichromacy and ≥ 15 for normal vision. Sources are told apart by colour family "
                   "plus row label (Fig. 3d, ED3), marker shape where points are drawn (Fig. 3d: circle, diamond, "
                   "square, triangle) or line style (ECDF edges); isotherms carry in-line labels. The two blues are one "
                   "family by design (same catalog). The pairs below the floor (grey 'this study, matched events' "
                   "against purple centroids or green literature; purple against green) never share a panel.</p>")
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
    ch = ["<table><tr><th></th><th>critique item</th><th>what was done</th></tr>"]
    for kind, item, what in CHANGES:
        ch.append(f"<tr><td>{'must' if kind == 'must' else 'should'}</td><td>{html.escape(item)}</td>"
                  f"<td>{html.escape(what)}</td></tr>")
    ch.append("</table>")
    changes = "".join(ch)
    rerun = f"""<h2 id='rerun'>Rerun</h2>
<p>All figures, the manifest and this page (niced, two threads):</p>
<pre>bash workflow/08_figures/ngeo_gorda/run_ngeo_gorda_figs.sh            # everything
NGEO_CODED=1 bash workflow/08_figures/ngeo_gorda/run_ngeo_gorda_figs.sh fig3 ed3   # coded build for the coordinator (out/coded/)</pre>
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
<p class='toc'><a href='#changes'>Changes</a> {''.join(toc)} <a href='#style'>Format</a> <a href='#rerun'>Rerun</a></p>
<h2 id='changes'>What changed after critique</h2>
{changes}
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
