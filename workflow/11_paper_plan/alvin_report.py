"""D-B119 (3) step 5: self-contained scoping page BIG/scoping.html (images embedded as base64 JPEG).

Reads only the scoping outputs (inventory.json, power.json, frozen geometry, figures). Run: python -I alvin_report.py
"""
from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd                     # noqa: E402

import alvin_common as A                # noqa: E402

B = A.BIG


def img(name, alt):
    b = base64.b64encode((B / name).read_bytes()).decode()
    return f'<figure><img alt="{html.escape(alt)}" src="data:image/jpeg;base64,{b}"><figcaption>{alt}</figcaption></figure>'


def table(rows, head):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def f1(x, d=1):
    try:
        return f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return "-"


def main():
    inv = json.loads((B / "inventory.json").read_text())
    pw = json.loads((B / "power.json").read_text())
    g = A.geometry()
    S = {r["zone"]: r for r in inv["summary"]}
    when = pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y-%m-%d %H:%M %Z")
    iface = g["interface_depth"]
    fetch = pd.read_csv(A.EXT / "alvin_fetch_log.tsv", sep="\t")

    yrs = [str(y) for y in range(2010, 2017)]
    rows_year = [[k] + [inv["year"][k].get(y, 0) for y in yrs] + [inv["tier"][k]["all"]] for k in "SNW"]
    rows_tier = [[k, inv["tier"][k]["A"], inv["tier"][k]["B"], inv["tier"][k]["C"], inv["tier"][k]["D"],
                  inv["tier"][k]["all"]] for k in "SNW"]
    q = []
    for k in ("S", "N", "W", "TIP"):
        r = S[k]
        q.append([k, r["n"], f1(r["near_any_km_med"]), f1(r["near_land_km_med"]), f1(r["nearest_S_km_med"]),
                  f"{100 * r['frac_S_within_25km']:.0f} %", f1(r["sig_z_med"]),
                  f"{100 * r['frac_sig_z_le2']:.0f} %", f1(r["h_max_med"]), f1(r["gap_med"], 0),
                  f"{r['n_floor_limited']} / {r['n_five_phase']}",
                  f"{f1(r['shift_z_v4_med'])} ({f1(r['shift_z_v4_q10'])} to {f1(r['shift_z_v4_q90'])})"])
    cnt = pw["counts"]
    rows_q = [[k, cnt[k]["all"], cnt[k]["Q1: tier A-C, not floor/5-phase"], cnt[k]["Q2: Q1 + sig_z <= 3 km"],
               cnt[k]["Q3: Q1 + sig_z <= 2 km"], cnt[k]["Q4: Q3 + S pick within 25 km"],
               ", ".join(f"{a}: {b}" for a, b in cnt[k]["Q3 by calendar year"].items())] for k in "SNW"]
    ind = inv["independent"]
    rows_ind = []
    for r in ind:
        rows_ind.append([html.escape(r["catalog"]), html.escape(str(r["zone"])), int(r.get("n_all_years") or 0),
                         "-" if pd.isna(r.get("n_pre2010")) else int(r["n_pre2010"]), int(r.get("n_2010_2016") or 0),
                         int(r.get("n_2010_2016_matched_v61") or 0)])
    rev = inv["reverse_match"]
    rows_if = [[k, f1(v["slab2_km"]), f1(v["mccrory2012_km"]),
                f'{f1(v.get("trehu2023_pb_km"))} &plusmn; {f1(v.get("trehu2023_pb_unc_km"))}']
               for k, v in iface.items()]
    p = pw["power"]

    def t1row(k, qn):
        out = []
        for b in ("bias +0 km", "bias +3 km", "bias +5 km"):
            x = p[k][qn][b]
            out.append([k, qn.split(":")[0], b] + [f'{100 * x[h][h]:.0f} %' for h in ("upper", "interface", "slab")]
                       + [f'{100 * x["interface"]["slab"]:.0f} %'])
        return out
    rows_t1 = t1row("S", "Q3: Q1 + sig_z <= 2 km") + t1row("S", "Q4: Q3 + S pick within 25 km") + \
        t1row("N", "Q3: Q1 + sig_z <= 2 km")
    rows_t3 = []
    for k in ("S", "N"):
        for lab in ("T3 absolute locations (Q1)", "T3 relative relocation (errors 0.3 km)"):
            x = p[k][lab]
            rows_t3.append([k, lab.replace("T3 ", ""), x["n"], f'{100 * x["line L=10 km"]["aligned"]:.0f} %',
                            f'{100 * x["line L=20 km"]["aligned"]:.0f} %', f'{100 * x["disc r=5 km"]["isotropic"]:.0f} %'])
    rows_t2 = [[r["n"], r["true_share"], r["k_needed"], f'{100 * r["power"]:.0f} %', f'{100 * r["false_call"]:.0f} %']
               for r in pw["t2_mechanisms"] if r["n"] in (6, 10, 15)]
    rows_fetch = [[html.escape(r.dataset), f'<code>{html.escape(r.file)}</code>', r.md5[:12], r.downloaded_local]
                  for r in fetch.itertuples()]

    css = """
:root{--bg:#fbfbf8;--fg:#1d2329;--muted:#5d6670;--line:#d9dde1;--accent:#b03a2e;--card:#ffffff;--code:#f1f2ee}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#15181b;--fg:#e6e8ea;--muted:#a4abb2;
--line:#32383e;--accent:#e57366;--card:#1c2024;--code:#23282d}}
:root[data-theme="dark"]{--bg:#15181b;--fg:#e6e8ea;--muted:#a4abb2;--line:#32383e;--accent:#e57366;--card:#1c2024;
--code:#23282d}
body{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
margin:0;padding:0 16px}
main{max-width:980px;margin:0 auto;padding:24px 0 64px}
h1{font-size:1.6em;margin:.2em 0 .1em}h2{font-size:1.25em;margin:2em 0 .5em;border-bottom:1px solid var(--line);
padding-bottom:.2em}h3{font-size:1.05em;margin:1.4em 0 .4em}
p,li{max-width:76ch}.meta{color:var(--muted);font-size:.9em}
.box{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);padding:10px 14px;
margin:14px 0;border-radius:4px}
.tw{overflow-x:auto;margin:10px 0}table{border-collapse:collapse;font-size:.86em;min-width:100%}
th,td{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}
th{background:var(--code)}code{background:var(--code);padding:0 3px;border-radius:3px;font-size:.88em;
word-break:break-all}
figure{margin:12px 0}img{max-width:100%;height:auto;border:1px solid var(--line);background:#fff}
figcaption{color:var(--muted);font-size:.85em;margin-top:4px}
"""
    H = []
    H.append(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Alvin Canyon scoping</title>
<style>{css}</style></head><body><main>
<h1>Alvin Canyon fault and the central Oregon cluster: scoping</h1>
<p class="meta">D-B119 study (3). Built {when}. Branch <code>science/alvin-canyon</code>. Scoping only: no
discriminating statistic was computed. Draft rules: <code>RULES_draft.md</code> (not registered).</p>
<div class="box"><b>Short answer.</b> The idea can be tested, but not with the catalog as it is. Depth relative to the
plate interface is the cleanest discriminant. We have enough well-constrained events at S (44 with depth error 2 km or
less), but a deep bias of 3 km would wreck the test, and the Gorda gate says such biases exist. Orientation needs
waveform relative relocation. Mechanisms need new work: today no mechanism exists for a 2010-2016 event in the zones.
Recommendation: a staged study. First bound the depth bias at S (about 1-2 days). Then register and run the depth test.
Then relative relocation and mechanisms (about 1.5-2 weeks). The group near 44.5 N, 125.2 W is not part of this
question: it is seen only by the OOI Hydrate Ridge stations, 2-5 km away, from late 2014.</div>

<h2>1. The question</h2>
<p>The PI asked (2026-11-30 09:32) how the Alvin Canyon fault ends on the cluster that has long been read as a
subducted seamount. The Alvin Canyon fault is a WNW-striking left-lateral fault of the central Oregon margin (USGS
Qfault 797: 71 km, N68W, offsets Holocene abyssal-plain sediment). It was "fault C" in Goldfinger et al. (1992) and was
renamed in Goldfinger (1994). The cluster sits near 44.35 N, 124.45 W, under Heceta Bank.</p>
<p>The coincidence itself is not a test. The PI saw it on the map before any rule was written. In our frozen geometry
the centre of the cluster (zone S) lies 12.5 km beyond the mapped SE end of the fault, on bearing 111 degrees. The
fault strikes 292 degrees, so its SE extension points along 112 degrees. That is striking, but it is post hoc. A test
must use properties nobody has looked at: depth relative to the interface, mechanisms and internal geometry.</p>

<h2>2. The geometry</h2>
<p>All external geometry was frozen before any cluster statistic (<code>alvin_geometry_frozen.json</code>, md5
<code>{A.md5(A.GEOM)}</code>; first commit f6ed2ffd). Zones are circles, so they carry no orientation. S and N are
centred on the medians of the two clusters in an independent catalog (Morton et al. 2018). W is the PI's coarse-grid
group. All have radius 12 km. TIP is a 15 km circle around the SE end of the fault.</p>
{img("fig_map.jpg", "v6.1 epicentres 2010-2016 by tier (blue A-B, orange C, grey D). Orange line: Alvin Canyon fault "
     "(Qfault 797); brown: Daisy Bank and Heceta Bank (Qfault); thin brown: other Qfault and Watt et al. (2026) "
     "traces. Black line: deformation front (Watt et al. 2026 frontal thrust); dashed black: PB2002. Blue: Slab2 "
     "(solid) and McCrory et al. 2012 (dashed) interface depth. Purple circles: magnetic anomalies M1-M4 of Trehu et "
     "al. (2012), digitised (M2 dotted ring = position uncertainty); G2 gravity low. Green: possible buried seamounts "
     "CB1, CB2 (Carbotte et al. 2024). Star outline: apex of the slab Moho deflection (Trehu et al. 2023). Triangles: "
     "OBS (open) and land stations that ran in 2010-2016. Yellow stars: ComCat M 3 or more, 1970-2026.")}
<h3>Key distances and interface depths (external geometry only)</h3>
<p>Fault SE end to S centre: {g["distances_km"]["AC_tip_SE-S"]} km. Fault SE end to M2: {g["distances_km"]["AC_tip_SE-M2"]}
km. M2 to S centre: {g["distances_km"]["M2-S"]} km. S to N: {g["distances_km"]["S-N"]} km. The fault's SE end is
{g["tips_to_frontal_thrust_km"]["se"]} km landward of the frontal thrust. N lies 24.6 km east of the SE end of the
Daisy Bank fault, on bearing 90 degrees: the same pattern one fault to the north.</p>
{table(rows_if, ["point", "Slab2 (km)", "McCrory 2012 (km)", "Trehu 2023 plate boundary (km, digitised)"])}
<p>At S the three interface models agree within 1 km (17.2-18.0 km). The Trehu et al. (2023) surface is not released;
we digitised it from their Fig. 5 (plate boundary 6 km above their PmP Moho).</p>
<p>The M2 outline is the weak point. M2 is a magnetic anomaly only. EMAG2v3 cannot resolve it (one broad 190 nT high near
44.30 N 124.38 W, nothing discrete at M2). We digitised M2 from Trehu et al. (2012) Figs. 1 and 3B: 44.335 N,
124.69 W, radius 5 km, position uncertainty about 4 km. Their text says the cluster is "immediately west of M2", but
both figures draw M2 10-15 km west of the cluster. We use the figures and flag the conflict.</p>

<h2>3. What our catalog and others cover</h2>
<p>The box 43.6-45.4 N, 126.0-123.6 W holds {inv["n_box"]} of 172,342 v6.1 events (tiers:
{", ".join(f"{k} {v}" for k, v in sorted(inv["n_box_tier"].items()))}).</p>
<h3>Counts per zone and calendar year (v6.1)</h3>
{table(rows_year, ["zone"] + yrs + ["total"])}
{table(rows_tier, ["zone", "tier A", "tier B", "tier C", "tier D", "all"])}
<p>S has no tier A event and only 11 tier B. W appears only from November 2014: it starts when the OOI cabled stations
at Hydrate Ridge (HYS11-HYS14) come on line, 2-5 km away. Its events have median 6 phases, median azimuthal gap 297
degrees, M 1.0 or less, and 51 of 143 are floor-limited. W cannot be compared with the rest of the record. We treat it
as a separate Hydrate Ridge question, not part of this test.</p>
<h3>Location quality</h3>
{table(q, ["zone", "n", "nearest station (km)", "nearest land (km)", "nearest S pick (km)", "S pick within 25 km",
           "sig_z median (km)", "sig_z &le; 2 km", "h_max median (km)", "gap (deg)", "floor-limited / 5-phase",
           "v4 to v6.1 depth change, median (10-90 %)"])}
<p>Medians over the events of each zone. Station distances use stations operating at the event time
(<code>data/station_coverage_review_2026-09-30.csv</code>). The nearest OBS to S is J25 (A, C, D): 17-18 km, in
deployment years 2011, 2013 and 2014. J25B (2012-13) contributed one pick. Before late October 2011, from July 2012 to August 2013, and after September 2015,
the nearest stations that picked S events were 55-120 km away on land, plus the OOI stations 60 km west from late
2014.</p>
{img("fig_coverage.jpg", "Coverage of zones S, N and W: events per year; nearest operating station; nearest station "
     "with an S pick; depth standard error; depth change from catalog v4 to v6.1; magnitude counts. No absolute depth "
     "is shown.")}
<h3>Other catalogs (time and epicentre matching only: 5 s, 20 km)</h3>
{table(rows_ind, ["catalog", "zone", "events", "before 2010", "2010-2016", "matched to v6.1"])}
<p>Seen from our side: of the S events, {rev["S"]["in_comcat"]} have a ComCat match, {rev["S"]["in_morton"]} a Morton et
al. (2018) match and {rev["S"]["in_nz"]} a Niksejel and Zhang (2026) match. Each of these catalogs gives depths. We did
not compare them with ours: that comparison is part of the registered bias control.</p>
<h3>Mechanisms that exist</h3>
<p>ComCat holds two moment tensors in the zones, both from 2004 (M4.9 in S, M4.7 in N), before our window. No 2010-2016
event in S, N or W has a ComCat or v6.1 moment tensor. The literature adds regional moment tensors for a 2012 and a 2017
event in S (Trehu et al. 2015, 2018) and first-motion solutions in Morton et al. (2018, Fig. DR6; count not
established). Our own polarity pipeline is paused. Candidates for new mechanisms in S: 15 events with M 2 or more, 4
with M 3 or more (2010-2016). ComCat adds M3.9 (2017) and M3.1 (2023) near the fault tip, outside our window.</p>

<h2>4. Prior work: what is shown and what is assumed</h2>
{table([
        ["Goldfinger et al. 1992, 1997; Qfault 797 (Personius 2002)",
         "The fault offsets Holocene abyssal-plain sediment and the oceanic basement west of the front. 71 km, N68W, "
         "left-lateral, 6.2-6.6 mm/yr (Goldfinger 1994).",
         "That it dies out eastward near the western edge of Siletzia. 1997: faults 'probably originate in the Juan de "
         "Fuca plate'. The 1991 USGS report favoured an upper-plate origin. Trace location class 'Poor' (1:500,000); the "
         "SE end is where seafloor expression fades at the shelf break."],
        ["Trehu, Braunmiller and Nabelek 2008",
         "2004 events: low-angle thrust moment tensors; pP depths 9-11 km (M4.9, S) and 15-17 km (M4.7, N).",
         "That both lie on the plate boundary (from a 2-D velocity model)."],
        ["Williams, Trehu and Braunmiller 2011",
         "30 relocated events (2003-2010) in two clusters about 30 km apart.", "PNSN depths too deep."],
        ["Trehu, Blakely and Williams 2012",
         "Circular magnetic anomalies M1-M4. A cone model fits M1 (non-unique). Seafloor bulge over M1.",
         "That M2 is a subducted seamount: magnetic only, no seafloor or seismic image. Its position relative to the S "
         "cluster differs between text and figures."],
        ["Morton, Bilek and Rowe 2018",
         "222 events in two clusters from Cascadia Initiative data (149 S, 73 N).",
         "That the seamount subducts without seismic slip and fractures the upper plate. Depths later called "
         "unreliable by Trehu et al. (2023)."],
        ["Trehu et al. 2023",
         "Slab Moho deflected 2-4 km below the coast, apex near 44.35 N 124.6 W; elastic thickness under 6 km.",
         "That the load is the Yachats dike complex in the upper plate, not a seamount. M2 is not resolved. S seismicity "
         "'primarily within the upper plate'; N 'on or near the plate boundary'."],
        ["Carbotte et al. 2024 (CASIE21)",
         "Possible buried seamounts at 44.45 N 124.93 W and 44.44 N 124.77 W. The Alvin Canyon fault is a crustal "
         "tear with 1.5 km relief in the subducting crust; offsets of the downgoing plate where it meets an E-W fault "
         "on the shelf.", "A rupture boundary at the Alvin Canyon - Daisy Bank system."],
    ], ["study", "shown", "assumed or inferred"])}
<p>So the "seamount under the cluster" rests on one magnetic anomaly, M2, never imaged in seismic data. Later work moved
the cluster into the upper plate and replaced the seamount load by an upper-plate load. The known mechanisms in S are
thrusts. These priors lean against H1 (interface patch) and against pure WNW strike-slip. They are logged in the draft
rules and are not counted in any test.</p>

<h2>5. Hypotheses and predictions</h2>
<p>dz is depth minus interface depth (km, positive below). The interface band is |dz| &le; 3 km.</p>
{table([
        ["H0 artefact", "follows station geometry", "none", "elongated toward one station", "none",
         "comes and goes with stations"],
        ["H1 seamount megathrust patch", "interface band", "low-angle thrust, plane dipping 5-30 E, slip near plate "
         "motion", "plane parallel to the interface", "over M2 or its landward flank", "mainshock-aftershock; "
         "repeaters"],
        ["H1b seamount-driven upper-plate fracturing", "upper plate (dz &lt; -3)", "mixed: steep thrust, normal, "
         "strike-slip", "diffuse cloud", "over or landward of M2", "swarms"],
        ["H2 fault termination (upper plate)", "upper plate", "strike-slip, plane within 20 deg of 292, left-lateral; "
         "thrusts SW and normal NE of the fault line at the tip", "subvertical WNW plane", "on the strike extension "
         "beyond the SE end", "swarms; persistent"],
        ["H3 slab tear", "slab (dz &gt; +3)", "strike-slip on a WNW subvertical plane, or normal", "subvertical WNW "
         "plane at slab depth", "on the landward projection of the trace", "persistent"],
        ["H4 fault ends against the seamount flank", "two layers, 30 % or more in each", "strike-slip near the tip, "
         "thrust near M2", "two populations", "between the SE end and M2", "mixed"],
        ["H5 upper-plate load, Siletzia edge", "upper plate", "reverse or variable", "NNW to N-S trend",
         "follows the dike complex, not the trace", "persistent"],
    ], ["hypothesis", "depth vs interface", "mechanism", "internal geometry", "relation to trace and M2", "timing"])}
<p>b-value: none of the hypotheses makes a sharp prediction. It will be reported, never used for a verdict. Depth alone
splits the set into three groups: H1; H1b, H2, H5 (upper plate); H3. Geometry and mechanisms are needed to tell H2 from
H1b and H5.</p>

<h2>6. Depth reliability for this cluster</h2>
<ul>
<li>Station geometry: nearest station at S has median {f1(S["S"]["near_any_km"+"_med"])} km, but only in the three
Cascadia Initiative years with J25 on the seafloor. Only {100 * S["S"]["frac_S_within_25km"]:.0f} % of S events have an
S pick within 25 km; the median nearest S pick is {f1(S["S"]["nearest_S_km_med"])} km. N has no S pick within 25 km at
all.</li>
<li>Formal depth errors: sig_z median {f1(S["S"]["sig_z_med"])} km at S; {100 * S["S"]["frac_sig_z_le2"]:.0f} % of events
(44 in the strict subset Q3) have sig_z of 2 km or less. Q3 is dominated by deployment year 2014 (26 of 44).</li>
<li>Stability: from catalog v4 to v6.1 the S depths moved by a median of +3.6 km (deeper; 10-90 %: -5.4 to +8.5 km). The
median absolute change is 4.9 km, larger than the 3 km interface band. From v5.1 to v6.1 the median change is +0.3 km.</li>
<li>The Gorda gate found depths biased deep far from stations, and our M 4 or larger depths 20-23 km deeper than
moment-tensor centroids there. S is better covered than Gorda, but only part of the time.</li>
<li>Independent depths exist but none is truth: Morton et al. (2018) (94 matched S events; called unreliable by Trehu et
al. 2023), Niksejel and Zhang (2026) (51), PNSN/ComCat (22; PNSN depths called too deep by Williams et al. 2011 and
Trehu et al. 2023), and pP depths for the two 2004 events (outside our window). Trehu et al. (2018) note that OBS J25D
allows only 8-13 km for one event.</li>
<li>No event in the zones is located above the seafloor. 5 S events are floor-limited and 17 were located with five
phases.</li>
</ul>
<p>Verdict on depth: usable only after a bias bound. The draft rules ask for three blind checks before registration: the
S-P depth at the nearest OBS (J25), relocation in 20 members of the v0.4.2 model ensemble, and a synthetic recovery test
with the real station set.</p>

<h2>7. Feasibility and power from counts</h2>
<h3>Quality subsets</h3>
{table(rows_q, ["zone", "all", "Q1 tier A-C, not floor/5-phase", "Q2 sig_z &le; 3", "Q3 sig_z &le; 2",
                "Q4 Q3 + S pick within 25 km", "Q3 by year"])}
<h3>T1 depth class: share of synthetic clusters classed correctly</h3>
<p>Synthetic truths in each layer, our sig_z values, 1.5 km interface-model error and a common deep bias of 0, 3 or 5 km.
Rule: the 90 % bootstrap interval of the median dz must fall inside one layer.</p>
{table(rows_t1, ["zone", "subset", "bias", "upper recovered", "interface recovered", "slab recovered",
                 "interface misread as slab"])}
<p>Counts are not the problem: with no bias the test is right 90 % of the time or more. A 3 km deep bias sends 40 % of
interface truths into "slab" and halves the upper-plate recovery. An upper-plate result survives a deep bias; a slab
result does not. The draft rules therefore guard a slab verdict.</p>
<h3>T3 orientation: share of synthetic clusters classed correctly</h3>
{table(rows_t3, ["zone", "locations", "n", "10 km WNW line called aligned", "20 km line called aligned",
                 "5 km disc called isotropic"])}
<p>With absolute locations (median h_max 3.3 km at S) a 10 km fault would look round. Relative relocation fixes this.</p>
<h3>T2 mechanisms: binomial power of a two-thirds majority rule</h3>
{table(rows_t2, ["n mechanisms", "true share", "needed", "power", "false call"])}
<p>Six new mechanisms give useful power if the true share is 75 % or more. Today we have none.</p>
<p>b-value: S has 76 events with M 1.5 or more (sigma_b about 0.12), enough to separate b = 0.8 from 1.2 at 2.5 sigma.
Descriptive only.</p>

<h2>8. Recommendation and cost</h2>
<div class="box"><b>Go, in stages, with a stop after stage 1 if the depth bias cannot be bounded.</b></div>
<ol>
<li><b>Stage 1, depth (about 1-2 days, light compute).</b> Run the three bias checks on the 44 Q3 events of S. If the
bias is bounded to a 90 % interval narrower than 3 km, register the rules and run T1. Expected value: modest. The
literature already puts S in the upper plate, so "upper plate" would confirm it; "interface" or "slab" would be new.</li>
<li><b>Stage 2, structure (about 1.5-2 weeks).</b> Download waveforms (7D, OO, UW, TA, PB) for about 400 events, cross-
correlate, relocate with GrowClust3D (Trugman and Shearer 2017) for T3. Hand-pick first motions for the 15 M 2+ events
(HASH; Hardebeck and Shearer 2002) and invert regional moment tensors for M 3+ events without a published one, for T2.
This stage holds the new science: only geometry and mechanisms can tell a fault termination (H2) from upper-plate
deformation unrelated to the fault (H1b, H5).</li>
<li><b>Replication.</b> Apply the same rules to N and the Daisy Bank fault. N's depths are weaker (no S pick within
25 km), so expect a weaker result there.</li>
<li><b>Optional.</b> Obtain the high-resolution USGS aeromagnetic data used by Trehu et al. (2012) to redraw M2; EMAG2v3
cannot.</li>
</ol>
<h3>Main risks</h3>
<ul>
<li>Depth bias of 3 km or more at S (Gorda warning; v4 to v6.1 changes of 5 km).</li>
<li>Too few new mechanisms (fewer than 6) for T2; polarity pipeline paused.</li>
<li>The mapped SE end of the fault is uncertain (location class "Poor"). The fault may continue under the shelf
sediment, as the CASIE21 offsets suggest. The "end" itself cannot be tested; only the cluster's structure can.</li>
<li>M2 is uncertain in position and existence.</li>
<li>Time sampling: the depth-quality subset comes mostly from one deployment year.</li>
<li>Priors (thrust mechanisms, upper-plate depths) are already public, so a confirmatory result has limited novelty.</li>
</ul>

<h2>9. Data downloaded for this study</h2>
<p>Each in its own directory under <code>/wd1/mdenolle_data/external_geo/</code>; log
<code>alvin_fetch_log.tsv</code>; script <code>workflow/11_paper_plan/alvin_fetch.sh</code>. Reused (already local):
USGS Qfaults GIS (public domain), Watt (2026) offshore faults (CC0), Niksejel and Zhang (2026) catalog (CC BY 4.0),
Slab2 (public domain), GMT earth_relief 15 s for the map.</p>
{table(rows_fetch, ["dataset", "file", "md5", "downloaded"])}
<p>Licences: McCrory DS 633, ComCat and EMAG2v3: US Government works (public domain; cite). Sandwell gravity V33.1:
licence not stated by the server (cite Sandwell et al. 2014; Garcia et al. 2014). GSA Data Repository supplements
(Morton 2018; Trehu 2008, 2012): CC BY-NC 4.0 (figshare). Trehu et al. (2023): CC BY 4.0.</p>

<h2>10. References (DOIs checked against Crossref or DataCite on 2026-11-30)</h2>
<ul class="meta">
<li>Blair, J.L., McCrory, P.A., Oppenheimer, D.H., Waldhauser, F. (2011, v1.2 2013). A geo-referenced 3D model of the Juan
de Fuca slab and associated seismicity. USGS Data Series 633. doi:10.3133/ds633</li>
<li>Carbotte, S.M., et al. (2024). Subducting plate structure and megathrust morphology from deep seismic imaging linked
to earthquake rupture segmentation at Cascadia. Science Advances 10(23), eadl3198. doi:10.1126/sciadv.adl3198</li>
<li>Fleming, S.W., Trehu, A.M. (1999). JGR 104(B9), 20431-20447. doi:10.1029/1999JB900159</li>
<li>Frohlich, C. (1992). Triangle diagrams. PEPI 75, 193-198. doi:10.1016/0031-9201(92)90130-N</li>
<li>Goldfinger, C., et al. (1991). Active strike-slip faulting and folding of the Cascadia plate boundary and forearc in
central and northern Oregon. USGS OFR 91-441-S. doi:10.3133/ofr91441S</li>
<li>Goldfinger, C., Kulm, L.D., Yeats, R.S., Appelgate, B., MacKay, M.E., Moore, G.F. (1992). Transverse structural trends
along the Oregon convergent margin. Geology 20(2), 141-144. doi:10.1130/0091-7613(1992)020&lt;0141:TSTATO&gt;2.3.CO;2</li>
<li>Goldfinger, C. (1994). Active deformation of the Cascadia forearc. PhD thesis, Oregon State University.
hdl:1957/36664 (handle resolved; repository page not readable by script)</li>
<li>Goldfinger, C., Kulm, L.D., Yeats, R.S., McNeill, L., Hummon, C. (1997). Oblique strike-slip faulting of the central
Cascadia submarine forearc. JGR 102(B4), 8217-8243. doi:10.1029/96JB02655 (abstract read only)</li>
<li>Hardebeck, J.L., Shearer, P.M. (2002). BSSA 92(6), 2264-2276. doi:10.1785/0120010200</li>
<li>Hayes, G.P., et al. (2018). Slab2. Science 362, 58-61. doi:10.1126/science.aat4723</li>
<li>McCrory, P.A., Blair, J.L., Waldhauser, F., Oppenheimer, D.H. (2012). JGR 117(B9). doi:10.1029/2012JB009407</li>
<li>Meyer, B., Saltus, R., Chulliat, A. (2017). EMAG2v3. NOAA NCEI. doi:10.7289/V5H70CVX</li>
<li>Morton, E.A., Bilek, S.L., Rowe, C.A. (2018). Geology 46(11), 943-946. doi:10.1130/G45354.1; supplement GSA DR
2018361</li>
<li>Niksejel, A., Zhang, M. (2026). A deep learning-driven earthquake catalog for offshore Cascadia. Zenodo.
doi:10.5281/zenodo.19003903</li>
<li>Personius, S.F. (2002). Alvin Canyon fault (Qfault 797). USGS Quaternary fault and fold database.
https://earthquake.usgs.gov/static/lfs/nshm/qfaults/Reports/797.pdf (798 = Daisy Bank)</li>
<li>Sandwell, D.T., Muller, R.D., Smith, W.H.F., Garcia, E., Francis, R. (2014). Science 346(6205), 65-67.
doi:10.1126/science.1258213</li>
<li>Stone, I., et al. (2018). JGR 123(1), 641-652. doi:10.1002/2017JB014966 (DOI checked by the literature pass; content
not read)</li>
<li>Trehu, A.M., Braunmiller, J., Nabelek, J.L. (2008). Geology 36(2), 127-130. doi:10.1130/G24145A.1</li>
<li>Trehu, A.M., Blakely, R.J., Williams, M.C. (2012). Subducted seamounts and recent earthquakes beneath the central
Cascadia forearc. Geology 40(2), 103-106. doi:10.1130/G32460.1</li>
<li>Trehu, A.M., Braunmiller, J., Davis, E. (2015). SRL 86(3), 819-829. doi:10.1785/0220140207 (paywalled; content not
read)</li>
<li>Trehu, A.M., et al. (2018). Oceanography 31(1), 104-113. doi:10.5670/oceanog.2018.116</li>
<li>Trehu, A.M., Davenport, K., Kenyon, C.B., Carbotte, S.M., Nabelek, J.L., Toomey, D.R., Wilcock, W.S.D. (2023).
Deformation of the Juan de Fuca plate beneath the central Cascadia continental margin (44-45 N) in response to an upper
plate load. Earth Science, Systems and Society 3, 10085. doi:10.3389/esss.2023.10085</li>
<li>Trugman, D.T., Shearer, P.M. (2017). GrowClust. SRL 88(2A), 379-391. doi:10.1785/0220160188</li>
<li>Watt, J.T. (2026). Quaternary fault traces of the U.S. Cascadia subduction zone offshore. USGS data release.
doi:10.5066/P14HJMM9</li>
<li>Williams, M.C., Trehu, A.M., Braunmiller, J. (2011). BSSA 101(3), 940-950. doi:10.1785/0120100198</li>
<li>Not verified: Aki (1965, Bull. Earthq. Res. Inst. 43, 237-239; no DOI) for the b-value error.</li>
</ul>
</main></body></html>""")
    (B / "scoping.html").write_text("\n".join(H))
    A.log("wrote", B / "scoping.html", round((B / "scoping.html").stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
