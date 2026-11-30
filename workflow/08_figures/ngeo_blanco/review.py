"""Self-contained review page of the Nature Geoscience figure set, storyline Blanco: <out>/review.html.

Every figure is embedded as a web JPEG (data URI), with its size, status tag (complete / awaiting gate result), caption
draft and inputs; the gate outputs are listed with their git status in the gate worktree; the colour checks and the
rerun recipe close the page. Numbers come from manifest.json and the gate tables.
"""
from __future__ import annotations

import base64
import html
import json
import subprocess
from datetime import datetime
from pathlib import Path

import data as D

PLAN = [
    ("Main figures", ["fig1_blanco_geometry", "fig2_blanco_test", "fig3_blanco_sequences", "fig4_blanco_mendocino"]),
    ("Extended Data", ["ed1_class_maps", "ed2_coverage", "ed3_power", "ed4_controls", "ed5_secondaries"]),
]
CHANGES = [
    "Fig. 1: the map is a strip in the transform frame (s along strike, west on the left), so the map, the class map, "
    "the bathymetric profile, the mechanisms and the event counts share one along-strike axis. A coding matrix (b) "
    "shows how the pre-registered rule classed each depression. A small location map (a) replaces a regional map.",
    "Fig. 2: the swarm share per bin with the class means, the circular-shift null with the bootstrap interval, the "
    "time-shuffle null, the rate adjustment and a summary of the checks, all read from the gate outputs. Burstiness "
    "per bin is drawn as a descriptive row and labelled as outside the test.",
    "Fig. 3: three sequences instead of two. The West Blanco swarm of June 2015 lies in the West Blanco Depression, "
    "which the pre-registered rule classes non-releasing (0 of 3 counted sources), so it cannot stand for releasing "
    "geometry. The figure adds the largest swarm centred in a releasing zone (Cascadia Depression, June 2015) and keeps "
    "the largest Blanco Ridge mainshock-aftershock sequence. Families are chosen by fixed rules. The time axis is "
    "logarithmic so that a 3-day swarm and a 587-day sequence fit on the same axes.",
    "Fig. 4: the faulting mix of each transform (Frohlich triangles of ComCat tensors) stands in for the "
    "transtension/transpression context. Plate-motion obliquity was not drawn because NNR-MORVEL56 has no separate "
    "Gorda plate, so the Pacific-Gorda motion at the Mendocino transform is not available from it. Panel c is the Q1 "
    "magnitude-ordering diagnostic per segment; panel d is the same diagnostic per geometry class inside the Blanco "
    "(gate secondary S2).",
]
CSS = """
:root { --ink:#1b1b1b; --ink2:#5c5c5c; --rule:#e4e4e4; --bg:#ffffff; --panel:#f7f7f5; --accent:#2B6CB0;
        --ok:#1d6b3a; --okbg:#e3f1e7; --wait:#8a4b00; --waitbg:#fbefdc; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 "Helvetica Neue", Helvetica, Arial, sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 28px 16px 80px; }
h1 { font-size: 26px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 19px; margin: 44px 0 10px; padding-top: 14px; border-top: 1px solid var(--rule); }
h3 { font-size: 16px; margin: 0 0 6px; }
.meta { color: var(--ink2); font-size: 13px; }
.fig { margin: 26px 0 40px; }
.fig img { width: 100%; height: auto; border: 1px solid var(--rule); background: #fff; }
.cap { background: var(--panel); border-radius: 6px; padding: 10px 14px; margin: 10px 0 0; font-size: 14px; }
.tag { display:inline-block; font-size:12px; font-weight:600; border-radius:10px; padding:1px 9px; margin-left:8px;
       vertical-align: 2px; }
.tag.complete { color: var(--ok); background: var(--okbg); }
.tag.awaiting { color: var(--wait); background: var(--waitbg); }
.box { border-left: 3px solid var(--accent); background: var(--panel); padding: 10px 14px; margin: 14px 0; }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0; width: 100%; }
td, th { border-bottom: 1px solid var(--rule); padding: 4px 10px 4px 0; text-align: left; vertical-align: top; }
th { color: var(--ink2); font-weight: 600; }
code, pre { font: 12.5px/1.45 Menlo, Consolas, monospace; background: var(--panel); border-radius: 4px; }
pre { padding: 10px 12px; overflow-x: auto; white-space: pre-wrap; }
code { padding: 1px 4px; word-break: break-all; }
.toc a { margin-right: 14px; color: var(--accent); text-decoration: none; font-size: 14px; }
.sw { display:inline-block; width: 12px; height: 12px; border-radius: 2px; vertical-align: -1px; margin-right: 4px; }
ul { padding-left: 20px; }
@media (max-width: 640px) { body { font-size: 14px; } main { padding: 18px 16px 60px; } }
"""


def _img(out, name):
    p = Path(out) / "web" / f"{name}.jpg"
    if not p.exists():
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()


def _git(root, *a):
    try:
        return subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return "?"


def gate_box(cfg):
    res = D.gate(cfg, "result")
    st = D.gate_status(cfg, D.gate_path(cfg, "result"))
    if res is None:
        return ("<div class='box'><b>Gate result:</b> not written yet. The test panels show placeholders; rerun this "
                "page after the verdict commit.</div>")
    A, B, w = res["option_a"], res["option_b"], res["wording"]
    fails = "; ".join(A.get("fails", [])) or "none"
    return f"""<div class='box'><b>Gate result read at build</b> (result.json, {html.escape(st)}; mode {html.escape(res['mode'])}).
Option a (binding): <b>{html.escape(A['verdict'])}</b>; Δ = {A['delta']:.1f} pp (mean swarm share R {A['mean_M1_R']:.1f} %,
N {A['mean_M1_N']:.1f} %), one-sided p = {A['p_one']:.2f} over {A['n_valid']} valid configurations, two-level bootstrap
95 % interval {A['boot2_lo']:.1f} to {A['boot2_hi']:.1f} pp, power at 10 pp {A['POW']:g}. Conditions not met: {html.escape(fails)}.
Option b (reported): {html.escape(B['verdict'])}, Δ = {B['delta']:.1f} pp. Wording rules: "releasing geometry / clamping"
allowed: {'yes' if w['clamping_wording_allowed'] else 'no'}; "closer to random magnitude ordering" allowed:
{'yes' if w['magnitude_ordering_wording_allowed'] else 'no'}.<br><span class='meta'>Under the binding rule the Blanco gate
does not pass, so this storyline does not carry the Nature Geoscience move on this test. The figures show the result
as it is; the captions carry no claim beyond the numbers in the gate tables.</span></div>"""


def make(cfg):
    out = Path(cfg["out"])
    man = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    head = _git(D.ROOT, "rev-parse", "--short", "HEAD")
    branch = _git(D.ROOT, "rev-parse", "--abbrev-ref", "HEAD")
    built = datetime.now().astimezone().strftime("%a %d %b %Y %H:%M %Z")
    toc, body = [], []
    for sec, names in PLAN:
        body.append(f"<h2 id='{sec.split()[0].lower()}'>{sec}</h2>")
        for n in names:
            e = man.get(n)
            if e is None:
                body.append(f"<div class='fig'><h3>{html.escape(n)}</h3><p class='meta'>not built</p></div>")
                continue
            lab = ("Fig. " if e.get("kind") == "main" else "Extended Data Fig. ") + str(e.get("number", ""))
            toc.append(f"<a href='#{n}'>{html.escape(lab)}</a>")
            status = e.get("status", "")
            cls = "complete" if status == "complete" else "awaiting"
            w, h = e.get("size_mm", ("?", "?"))
            gs = f" · gate output {html.escape(e['gate_status'])}" if e.get("gate_status") else ""
            miss = f" · missing: {html.escape(', '.join(e['missing']))}" if e.get("missing") else ""
            body.append(
                f"<div class='fig' id='{n}'><h3>{html.escape(lab)} · {html.escape(e.get('title', ''))}"
                f"<span class='tag {cls}'>{html.escape(status)}</span></h3>"
                f"<div class='meta'>{w} × {h} mm · built {html.escape(str(e.get('built', '')))}{gs}{miss}<br>"
                f"PDF and 300 dpi PNG: <code>{html.escape(str(out / (n + '.pdf')))}</code></div>"
                f"<img loading='lazy' src='{_img(out, n)}' alt='{html.escape(lab)}'>"
                f"<div class='cap'><b>{html.escape(lab)} |</b> {html.escape(e.get('caption', ''))}</div>"
                f"<div class='meta'>Inputs (config keys): {html.escape(', '.join(e.get('inputs', [])))}</div></div>")
    # gate outputs table
    rows = []
    for k, p in cfg["gate_outputs"].items():
        rows.append(f"<tr><td>{html.escape(k)}</td><td><code>{html.escape(str(p))}</code></td><td>"
                    f"{html.escape(D.gate_status(cfg, p))}</td></tr>")
    gate_tab = ("<table><tr><th>key</th><th>planned path (ngeo_blanco_test.py --real)</th><th>status</th></tr>"
                + "".join(rows) + "</table>")
    pal = json.loads((out / "palette_check.json").read_text()) if (out / "palette_check.json").exists() else {}
    prow = []
    for name, d in pal.items():
        sw = " ".join(f"<span class='sw' style='background:{c}'></span>{html.escape(k)}" for k, c in d["colours"].items())
        prow.append(f"<tr><td>{html.escape(name)}</td><td>{sw}</td><td>{d['cvd']} ({html.escape(d['cvd_pair'])})</td>"
                    f"<td>{d['tritan']} ({html.escape(d['tritan_pair'])})</td><td>{d['normal']} "
                    f"({html.escape(d['normal_pair'])})</td><td>{html.escape(d['verdict'])}</td></tr>")
    pal_tab = ("<table><tr><th>palette</th><th>colours</th><th>worst ΔE protan/deutan</th><th>worst ΔE tritan</th>"
               "<th>worst ΔE normal</th><th>verdict</th></tr>" + "".join(prow) + "</table>")
    changes = "".join(f"<li>{html.escape(c)}</li>" for c in CHANGES)
    page = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'><title>Blanco figures review</title>
<style>{CSS}</style></head><body><main>
<h1>Nature Geoscience figures, storyline Blanco (draft)</h1>
<div class='meta'>"Clamping sets how an oceanic transform slips." Gate test D-B118 test 2 (Blanco bends), rules on
science/ngeo-blanco-bends {html.escape(cfg['gate_rules_commit'])}. Catalog {html.escape(cfg.get('label', ''))}. Built
{built}; branch {html.escape(branch)} at {html.escape(head)}. Private working page.</div>
{gate_box(cfg)}
<p class='toc'>{''.join(toc)} <a href='#gate'>Gate outputs</a> <a href='#style'>Style</a> <a href='#rerun'>Rerun</a></p>
<h2 id='plan'>Figure plan and changes from the draft plan</h2><ul>{changes}</ul>
{''.join(body)}
<h2 id='gate'>Gate outputs read by the test panels</h2>{gate_tab}
<p class='meta'>Post-hoc table posthoc_zone_windows.csv (swarm share per zone and OBS window, RULES section 17) is not
drawn: it was written after the results and does not enter the verdict.</p>
<h2 id='style'>Style</h2>
<ul><li>Nature Geoscience final sizes: 183 mm wide (double column), at most 247 mm tall; fonts Helvetica metrics (Nimbus
Sans), 6 pt ticks and notes, 7 pt labels, 8 pt bold lowercase panel letters; vector PDF with TrueType fonts embedded
(dense layers rasterised at 300 dpi) and 300 dpi PNG.</li>
<li>Colour maps: Crameri oslo (bathymetry), lipari (station counts). Categories: Okabe-Ito (geometry classes R, N, X;
Frohlich classes), each with its own marker; symbol size law of paper_style (diameter 0.8 pt × 10^(0.2 M)).</li>
<li>Maps carry a scale bar and a north arrow (the strip map's arrow follows the local meridian in the transform frame).
No dual y axes. Units on every axis.</li></ul>
{pal_tab}
<p class='meta'>OKLab ΔE × 100 under simulated dichromacy (Machado et al. 2009); pass at ≥ 8 (CVD) and ≥ 15 (normal).
The mechanism palette sits at the floor (normal/thrust 7.6), so every mechanism symbol also has its own marker.</p>
<h2 id='rerun'>Rerun</h2>
<pre>bash workflow/08_figures/ngeo_blanco/run_ngeo_blanco_figs.sh workflow/08_figures/ngeo_blanco/ngeo_blanco.yaml</pre>
<p class='meta'>Configuration: {html.escape(cfg['config_path'])}. The test panels read the paths under gate_outputs; a
missing table draws an "awaiting gate result" placeholder and tags the figure.</p>
</main></body></html>"""
    (out / "review.html").write_text(page)
    print(f"wrote {out / 'review.html'} ({(out / 'review.html').stat().st_size / 1e6:.1f} MB)")
