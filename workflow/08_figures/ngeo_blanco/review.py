"""Self-contained review page of the Blanco figure set (Nature Geoscience format): <out>/review.html.

Every figure is embedded as a web JPEG (data URI), with its size, status tag (complete / partial / awaiting gate
result), caption draft and inputs; the gate outputs are listed with their git status in the gate worktree; the
changes made after the critique, the colour checks and the rerun recipe close the page. Numbers come from
manifest.json and the gate tables.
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
    ("Main-text candidate", ["main_segment_swarm_share"]),
    ("Extended Data: the Blanco test as Methods material", [
        "ed1_blanco_geometry", "ed2_class_maps", "ed3_coverage", "ed4_test", "ed5_checks_variants", "ed6_power",
        "ed7_posthoc_structure", "ed8_sequences", "ed9_mechanisms", "ed10_secondaries"]),
]
OLD_NEW = [
    ("Fig. 1 geometry", "Extended Data Fig. 1 (panels a-e of the old figure without f; coding matrix fixed)"),
    ("Fig. 1f mechanisms along strike", "Extended Data Fig. 9c"),
    ("Fig. 2a-c test", "Extended Data Fig. 4a-c"),
    ("Fig. 2b burstiness", "Extended Data Fig. 7d (descriptive, defined)"),
    ("Fig. 2d rate fit", "Extended Data Fig. 4d"),
    ("Fig. 2e checks", "Extended Data Fig. 5 (labelled forest plot)"),
    ("Fig. 3 sequences", "Extended Data Fig. 8"),
    ("Fig. 4a,b Frohlich triangles", "Extended Data Fig. 9a,b"),
    ("Fig. 4c segments", "main-text candidate, with intervals, plain names and a map"),
    ("Fig. 4d magnitude shuffle by class", "Extended Data Fig. 10f"),
    ("ED1 class maps", "Extended Data Fig. 2"), ("ED2 coverage", "Extended Data Fig. 3"),
    ("ED3 power", "Extended Data Fig. 6 (with the post-hoc empirical power)"),
    ("ED4 controls", "Extended Data Fig. 5"), ("ED5 secondaries", "Extended Data Fig. 10 and 9d"),
    ("(new)", "Extended Data Fig. 7, post hoc: deployments and east-west structure"),
]
CHANGES = [
    "Gate commit: every figure was rebuilt against the gate's verification commit 9ea7fc2f (07:29:14 PST). The verdict "
    "tables are byte-identical to 7a070cf3 (RULES 17 item 7); the captions now follow the revised report: "
    "\"no detectable difference\", \"neither PASS nor FAIL was reachable\" and the post-hoc zone-block interval. "
    "result.json, verification.json and report.html were re-read before the build; the new outputs "
    "(verification.json, verification_power.csv, verification_trend.csv, posthoc_zone_windows.csv) are wired in.",
    "Storyline removed: the page and the figure titles no longer carry \"Clamping sets how an oceanic transform "
    "slips\". The binding verdict is INCONCLUSIVE, low power, the wording rules forbid clamping / releasing-geometry "
    "and random-magnitude-ordering wording, and the gate report places the Blanco material in the Science Advances "
    "paper as Methods and Extended Data. The set is now one main-text candidate (segment-scale swarm share, "
    "outcome-independent) plus ten Extended Data figures. The sequence figure no longer frames the Cascadia swarm as "
    "\"swarm in a releasing zone\" evidence, and the magnitude-shuffle panels carry numbers only.",
    "Coding matrix (data error): the parser required \"20\" in the source name, so \"E&W 1992\" never matched. It now "
    "matches the four source names exactly and asserts three counted sources per depression (data.coding_table). "
    "E&W codes GD, CAS, SUR and EBD as yes and WBD as no, as in RULES 4.2. ED2 (class maps) does not use this parser.",
    "Uncertainty in the test: both intervals are drawn in their own strip next to the 10 pp line (registered "
    "two-level bootstrap -15.8 to +4.0 pp; post-hoc zone-block bootstrap -20.1 to +13.3 pp, marked post hoc), with "
    "the null's 95th percentile (18.4 pp) marked as the contrast needed for p <= 0.05. The caption states that "
    "neither PASS nor FAIL was reachable under the committed power model.",
    "Power: ED6 explains the 2.9 pp ceiling (releasing bins hold 18.0 % of their events in families of 5 or more, so a "
    "PASS needed a non-releasing mean <= 8.0 % against a base rate of 23.9 %) and adds the post-hoc empirical power "
    "on the real field (0.05 at 0 pp, 0.20 at 10 pp, 0.87 at 30 pp). The sentence \"FAIL is therefore not reachable "
    "and the gate is PASS against not PASS\" is gone.",
    "East-west confound: the along-strike panel (ED4a) shows the post-hoc means of the eligible bins in the four "
    "ranges (1.1, 17.1, 11.1 and 31.8 %; Spearman rho 0.60 over 54 bins), and the caption gives the Gorda-excluded "
    "Delta (+2.2 pp). ED7 adds the post-hoc deployment split, window slices and detrended / local contrasts.",
    "Along-strike panel keys: a size key, the number of swarm families per eligible bin (counted from the clustering "
    "labels after asserting that the per-bin swarm counts equal n_swarm of bins_primary.csv in all 70 bins), and the "
    "grey line is described as the mean of 100 time-shuffled catalogs, not a null band. Per-bin family-bootstrap "
    "whiskers are not written by the gate: a stamped AWAITING GATE RESULT note marks their place "
    "(planned file bins_primary_boot.csv).",
    "Checks and variants: ED5 is a labelled forest plot. The six class variants come first with plain names, eligible "
    "bins and p; then the 12 necessary checks and 25 counted controls with plain names, both class choices.",
    "Segment panel (main-text candidate): the Cascade-arc group is spelled out (it is no longer \"CAS\", which now only "
    "means the Cascadia Depression); every unit has its plain name and its type group; observed swarm shares carry "
    "their 95 % family-bootstrap intervals (segments_main_external.csv); the inclusion rule is every unit with at "
    "least 100 events (all 18, including the two non-boundary groups that the draft left out).",
    "Captions: declarative title sentences; numbers only, from the files; no \"closer to random magnitude ordering\".",
    "Internal codes removed from figures and captions (M1, v2, v6.1, primary set, option a/b, gate, D-B118, RULES "
    "and its sections, commit hashes, Q1, S1-S8, E1, N2-N12, depth_good, X9/Z5, family numbers, MAPRIDGES v2602). "
    "The pre-registration is cited as an archived, time-stamped analysis plan. Codes remain on this page only.",
    "Should-fix items taken: Fig. 1 layout (coding matrix and counts kept in ED1, mechanisms moved to ED9, regional "
    "swarm-share map now opens the set); tensor offset stated (median, 16-84 %); label collisions fixed by a placement "
    "search; events coloured by swarm-family membership with a magnitude key; elevation instead of negative depth; "
    "band half-width (6 km) stated; source abbreviations defined and Journeau 2026's status explained; mechanisms "
    "have their own glyphs (v, P, ^, X) and a palette that passes the CVD check; zone labels coloured by class; "
    "sequences plotted against time from the largest event (symmetric log axis), swarm criteria and the deployment "
    "change and early incompleteness stated; Frohlich panels without the transtension/transpression framing, "
    "semi-transparent, counts only, time span stated; burstiness defined; rate-fit covariate caveat stated; "
    "secondary text #4a4a4a; ED10 as points with intervals where the outputs have them, exact strand p (0.12).",
    "Not done: kinematic obliquity along strike (no Pacific-Gorda pole in the style module; the framing was dropped "
    "instead). Per-bin time-shuffle 5/95 % band: not written by the gate (bins_primary.csv has only the mean), so the "
    "grey line is labelled as a mean.",
]
CSS = """
:root { --ink:#1b1b1b; --ink2:#4a4a4a; --rule:#e4e4e4; --bg:#ffffff; --panel:#f7f7f5; --accent:#2B6CB0;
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
li { margin-bottom: 6px; }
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
    ver = D.gate(cfg, "verification")
    st = D.gate_status(cfg, D.gate_path(cfg, "result"))
    head = _git(cfg["gate_worktree"], "log", "-1", "--format=%h %ad", "--date=format:%H:%M:%S")
    if res is None:
        return ("<div class='box'><b>Gate result:</b> not written yet. The test panels show placeholders; rerun this "
                "page after the verdict commit.</div>")
    A, B, w = res["option_a"], res["option_b"], res["wording"]
    zb = ver["zone_block_bootstrap"] if ver else None
    pc = ver["pass_ceiling"] if ver else None
    vtxt = (f" Post hoc (verification): the null's 95th percentile is {ver['null']['p95']:.1f} pp; the zone-block "
            f"bootstrap gives {zb['lo']:.1f} to {zb['hi']:+.1f} pp, so a +10 pp effect is not excluded; a PASS needed "
            f"the non-releasing mean at or below {pc['N_mean_needed_for_delta_star']:.1f} % against a base rate of "
            f"{pc['s0_pct']:.1f} %, so neither PASS nor FAIL was reachable under the committed power model.") if ver else ""
    return f"""<div class='box'><b>Gate result read at build</b> (result.json {html.escape(st)}; gate worktree HEAD
{html.escape(head)}). Binding verdict: <b>{html.escape(A['verdict'])}</b>; the gate does not pass. Releasing step-overs
show no detectable difference in swarm share from the rest of the Blanco: Δ = {A['delta']:.1f} pp (releasing
{A['mean_M1_R']:.1f} %, non-releasing {A['mean_M1_N']:.1f} %), one-sided p = {A['p_one']:.2f}, two-sided
p = {A['p_two']:.2f} over {A['n_valid']} valid configurations. The sign is set by the Gorda Depression in a swarm-poor
east.{vtxt} Reported choice: {html.escape(B['verdict'])}, Δ = {B['delta']:+.1f} pp. Wording rules: clamping /
releasing-geometry wording allowed: {'yes' if w['clamping_wording_allowed'] else 'no'}; magnitude-ordering wording
allowed: {'yes' if w['magnitude_ordering_wording_allowed'] else 'no'}.<br><span class='meta'>The gate report's Nature
Geoscience assessment: no; the Blanco material belongs in the Science Advances paper as Methods and Extended Data.
This page therefore presents the set as a Methods and Extended Data package, plus one main-text candidate (the
segment-scale swarm-share contrast, which does not depend on this test).</span></div>"""


def make(cfg):
    out = Path(cfg["out"])
    man = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    head = _git(D.ROOT, "rev-parse", "--short", "HEAD")
    branch = _git(D.ROOT, "rev-parse", "--abbrev-ref", "HEAD")
    built = datetime.now().astimezone().strftime("%a %d %b %Y %H:%M %Z")
    toc, body, awaiting = [], [], []
    for sec, names in PLAN:
        body.append(f"<h2 id='{sec.split()[0].lower()}'>{html.escape(sec)}</h2>")
        for n in names:
            e = man.get(n)
            if e is None:
                body.append(f"<div class='fig'><h3>{html.escape(n)}</h3><p class='meta'>not built</p></div>")
                continue
            lab = ("Main-text candidate" if e.get("kind") == "main" else
                   "Extended Data Fig. " + str(e.get("number", "")))
            toc.append(f"<a href='#{n}'>{html.escape(lab.replace('Extended Data Fig. ', 'ED '))}</a>")
            status = e.get("status", "")
            cls = "complete" if status == "complete" else "awaiting"
            w, h = e.get("size_mm", ("?", "?"))
            gs = f" · gate output {html.escape(e['gate_status'])}" if e.get("gate_status") else ""
            miss = f" · awaiting: {html.escape(', '.join(e['missing']))}" if e.get("missing") else ""
            if e.get("missing"):
                awaiting += [f"{n}: {m} ({cfg['gate_outputs'].get(m, '')})" for m in e["missing"]]
            body.append(
                f"<div class='fig' id='{n}'><h3>{html.escape(lab)} · {html.escape(e.get('title', ''))}"
                f"<span class='tag {cls}'>{html.escape(status)}</span></h3>"
                f"<div class='meta'>{w} × {h} mm · built {html.escape(str(e.get('built', '')))}{gs}{miss}<br>"
                f"PDF and 300 dpi PNG: <code>{html.escape(str(out / (n + '.pdf')))}</code></div>"
                f"<img loading='lazy' src='{_img(out, n)}' alt='{html.escape(lab)}'>"
                f"<div class='cap'><b>{html.escape(lab)} |</b> {html.escape(e.get('caption', ''))}</div>"
                f"<div class='meta'>Inputs (config keys): {html.escape(', '.join(e.get('inputs', [])))}</div></div>")
    rows = []
    for k, p in cfg["gate_outputs"].items():
        rows.append(f"<tr><td>{html.escape(k)}</td><td><code>{html.escape(str(p))}</code></td><td>"
                    f"{html.escape(D.gate_status(cfg, p))}</td></tr>")
    gate_tab = ("<table><tr><th>key</th><th>path</th><th>status in the gate worktree</th></tr>"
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
    oldnew = "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>" for a, b in OLD_NEW)
    aw = ("<ul>" + "".join(f"<li><code>{html.escape(a)}</code></li>" for a in awaiting) + "</ul>") if awaiting else \
        "<p>Nothing.</p>"
    page = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'><title>Blanco figures review</title>
<style>{CSS}</style></head><body><main>
<h1>Blanco figure set: Methods and Extended Data package</h1>
<div class='meta'>Nature Geoscience format (183 mm). Revised after critique. Gate test D-B118 test 2 (Blanco bends),
rules on science/ngeo-blanco-bends {html.escape(cfg['gate_rules_commit'])}, verification commit
{html.escape(str(cfg.get('gate_result_commit', '')))}. Built {built}; branch {html.escape(branch)} at {html.escape(head)}.
Private working page.</div>
{gate_box(cfg)}
<p class='toc'>{''.join(toc)} <a href='#changes'>Changes</a> <a href='#gate'>Gate outputs</a> <a href='#style'>Style</a>
<a href='#rerun'>Rerun</a></p>
<h2 id='changes'>What changed after critique</h2><ol>{changes}</ol>
<h3>Old to new numbering</h3><table><tr><th>draft</th><th>revised</th></tr>{oldnew}</table>
<h3>Awaiting gate outputs</h3>{aw}
{''.join(body)}
<h2 id='gate'>Gate outputs read by the panels</h2>{gate_tab}
<h2 id='style'>Style</h2>
<ul><li>Nature Geoscience final sizes: 183 mm wide, at most 247 mm tall; fonts Helvetica metrics (Nimbus Sans),
5-6 pt ticks and notes, 7 pt labels, 8 pt bold lowercase panel letters; vector PDF with TrueType fonts embedded
(dense layers rasterised at 300 dpi) and 300 dpi PNG.</li>
<li>Colour maps: Crameri batlow (swarm share), oslo (bathymetry), lipari (station counts). Categories: Okabe-Ito
geometry classes (releasing, non-releasing, excluded: o, s, D); mechanisms with their own glyphs (v, P, ^, X) and
colours; segment types from paper_style with their markers. Post-hoc overlays in one purple. Symbol size law of
paper_style (diameter 0.8 pt × 10^(0.2 M)).</li>
<li>Maps carry a scale bar and a north arrow (the strip map's arrow follows the local meridian). No dual y axes.
Units on every axis. Secondary text #4a4a4a.</li></ul>
{pal_tab}
<p class='meta'>OKLab ΔE × 100 under simulated dichromacy (Machado et al. 2009); pass at ≥ 8 (CVD) and ≥ 15 (normal).
The main-text candidate fills its markers with the swarm share (Crameri batlow, perceptually uniform and readable
under colour-vision deficiency); segment type is carried by marker shape and group headers, not by colour.</p>
<h2 id='rerun'>Rerun</h2>
<pre>bash workflow/08_figures/ngeo_blanco/run_ngeo_blanco_figs.sh workflow/08_figures/ngeo_blanco/ngeo_blanco.yaml all</pre>
<p class='meta'>Configuration: {html.escape(cfg['config_path'])}. A missing gate table draws an "awaiting gate
result" placeholder and tags the figure.</p>
</main></body></html>"""
    (out / "review.html").write_text(page)
    print(f"wrote {out / 'review.html'} ({(out / 'review.html').stat().st_size / 1e6:.1f} MB)")
