"""Plate ends scoping (D-B119 study 1): the self-contained HTML report (images as base64 JPEG).

Reads the inventory tables (data/paper_plan/plate_ends/inv_*.csv) and the figures; writes
/wd1/mdenolle_data/paper_plan/plate_ends/scoping.html. Counts only; see plate_ends_common for what is not computed.

Usage: python -I plate_ends_report.py
"""
from __future__ import annotations

import base64
import html
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plate_ends_common as C     # noqa: E402

GO, OUT = C.GIT_OUT, C.OUT
FIG = OUT / "figures"


def rd(name):
    return pd.read_csv(GO / name)


def img(name, cap, width="100%"):
    from PIL import Image
    im = Image.open(FIG / name).convert("RGB")
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=85, optimize=True)
    s = base64.b64encode(b.getvalue()).decode()
    return (f"<figure><img style='width:{width}' src='data:image/jpeg;base64,{s}' alt='{html.escape(cap)}'>"
            f"<figcaption>{cap}</figcaption></figure>")


def tbl(df, fmt=None, cls=""):
    fmt = fmt or {}
    h = f"<div class='tw'><table class='{cls}'><thead><tr>" + "".join(
        f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr></thead><tbody>"
    for _, r in df.iterrows():
        cells = []
        for c, v in zip(df.columns, r.values):
            if isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    s = ""
                else:
                    s = fmt.get(c, "{:.1f}").format(v)
            else:
                s = str(v)
            cells.append(f"<td>{html.escape(s)}</td>")
        h += "<tr>" + "".join(cells) + "</tr>"
    return h + "</tbody></table></div>"


def n(x):
    return f"{int(x):,}"


CSS = """
:root{--fg:#1b1b1b;--bg:#ffffff;--mut:#5b5b5b;--line:#d8d8d8;--box:#f4f6f8;--acc:#0072B2;--warn:#D55E00;--ok:#009E73}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--fg:#e8e8e8;--bg:#16181b;--mut:#a8a8a8;
--line:#3a3d42;--box:#202328;--acc:#56B4E9;--warn:#E69F00;--ok:#5fd3a8}}
:root[data-theme="dark"]{--fg:#e8e8e8;--bg:#16181b;--mut:#a8a8a8;--line:#3a3d42;--box:#202328;--acc:#56B4E9;
--warn:#E69F00;--ok:#5fd3a8}
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--fg);background:var(--bg);
max-width:980px;margin:0 auto;padding:16px;line-height:1.5;font-size:15px}
h1{font-size:1.5em;margin-bottom:.2em}h2{font-size:1.2em;margin-top:1.8em;border-bottom:1px solid var(--line)}
h3{font-size:1.02em;margin-top:1.2em}
.meta{color:var(--mut);font-size:.88em}.box{background:var(--box);border-left:4px solid var(--acc);padding:10px 14px;
margin:12px 0}.box.warn{border-left-color:var(--warn)}.box.ok{border-left-color:var(--ok)}
.tw{overflow-x:auto;margin:8px 0}table{border-collapse:collapse;font-size:.82em}
th,td{border:1px solid var(--line);padding:3px 6px;text-align:right;white-space:nowrap}
th{background:var(--box)}td:first-child,th:first-child{text-align:left}
table.wrap td{white-space:normal;text-align:left;vertical-align:top}
figure{margin:12px 0}figure img{max-width:100%;height:auto;background:#fff}figcaption{font-size:.86em;color:var(--mut)}
code{font-size:.88em}li{margin:.2em 0}
"""


def main():
    U = rd("inv_units.csv").set_index("unit")
    COV = rd("inv_external_coverage.csv")
    MAT = rd("inv_external_matches.csv")
    MT = rd("inv_moment_tensors.csv").set_index("unit")
    TH = rd("inv_thermal_inputs.csv").set_index("unit")
    HF = rd("inv_heat_flow.csv").set_index("unit")
    NV = rd("inv_neptune_picks.csv")
    EP = rd("inv_endeavour_pick_share.csv").set_index("unit")
    KE = rd("inv_kemf_overlap.csv").set_index("unit")
    BINS = rd("inv_bins.csv").set_index("unit")
    XM = rd("inv_mt_cross_method.csv")
    CAL = rd("inv_mt_calibration_counts.csv")
    SG = rd("inv_station_geometry.csv")
    stamp = C.now()
    head = C.git_head()
    north = ["N-JP", "N-EXP", "N-EN", "N-JR", "N-EXR", "N-SOV"]
    south = ["S-GP", "S-MFZ", "S-GR", "S-MTJ"]
    order = north + south + ["C-JP"]

    def u(unit, col):
        return U.loc[unit, col]

    nN = int(U.loc[north, "n"].sum())
    abN = int(U.loc[north, "tier_AB"].sum())
    eN = int(U.loc[north, "set_E"].sum())
    uncN = int(U.loc[north, "dq_unconstrained"].sum())

    # ------------------------------------------------------------------ tables
    t_units = pd.DataFrame({
        "unit": order, "name": [C.UNITS[k][0] for k in order],
        "events": [n(u(k, "n")) for k in order], "tier A-B": [n(u(k, "tier_AB")) for k in order],
        "depth 'unconstrained'": [n(u(k, "dq_unconstrained")) for k in order],
        "set E (Q2 depth-reliable)": [n(u(k, "set_E")) for k in order],
        "km to nearest station used (median)": [u(k, "dist_min_p50") for k in order],
        "km to nearest operating OBS (median)": [u(k, "d_obs_op_p50") for k in order],
        "sig_z tier A-B (median, km)": [u(k, "sig_z_AB_p50") for k in order],
        "M >= 2.5": [n(u(k, "M_ge_2.5")) for k in order], "M >= 4": [n(u(k, "M_ge_4.0")) for k in order],
        "in M>=5 sequence windows": [n(u(k, "in_GK_window")) for k in order],
    })
    cov = COV.copy()
    cov = cov[~cov.catalog.str.startswith("Krauss v1")]
    cov["share_fixed_depth"] = (100 * cov.share_fixed_depth).round(0).astype(int).astype(str) + " %"
    cov = cov.rename(columns={"n": "events", "n_2010_2016": "events 2010-2016",
                              "share_fixed_depth": "fixed or default depth"})
    mat = MAT[MAT.matched > 0].rename(columns={"matched": "v6.1 events matched", "matched_AB": "of them tier A-B",
                                               "matched_setE": "of them set E",
                                               "matched_setE_free_ext_depth": "set E with a free external depth",
                                               "ours_in_unit": "v6.1 events in unit"})
    mt = MT.loc[order].reset_index()[["unit", "comcat_mt_events", "us_mt_events", "us_events_with_a_nondefault_depth",
                                      "nc_mt_events", "gcmt_events", "gcmt_2010_2016", "gcmt_mw_max"]]
    mt = mt.rename(columns={"comcat_mt_events": "ComCat MT events", "us_mt_events": "agency us",
                            "us_events_with_a_nondefault_depth": "us with a non-default depth",
                            "nc_mt_events": "agency nc", "gcmt_events": "GCMT events 1976-2026",
                            "gcmt_2010_2016": "GCMT 2010-2016", "gcmt_mw_max": "GCMT Mw max"})
    th = TH.loc[order].reset_index()[["unit", "age_p10", "age_p50", "age_p90", "share_age_nan",
                                      "z800_HSC_at_age_p10_p50_p90", "z800_GDH1_at_age_p10_p50_p90"]]
    th["share_age_nan"] = (100 * th.share_age_nan).round(0).astype(int).astype(str) + " %"
    th = th.rename(columns={"age_p10": "age p10 (Myr)", "age_p50": "age p50", "age_p90": "age p90",
                            "share_age_nan": "events without age",
                            "z800_HSC_at_age_p10_p50_p90": "800 C HSC depth bsf at p10/p50/p90 age (km)",
                            "z800_GDH1_at_age_p10_p50_p90": "800 C GDH1 (km)"})
    hf = HF.loc[order].reset_index()[["unit", "hf_sites_within_25km"]].rename(
        columns={"hf_sites_within_25km": "GHFDB sites within 25 km of the unit's events"})
    nv = NV[["station", "lat", "lon", "elev_m", "n_picks", "n_events", "first", "last"]].copy()
    nv["first"] = nv["first"].str[:10]
    nv["last"] = nv["last"].str[:10]
    ep = EP.loc[order].reset_index()[["unit", "n", "with_endeavour_pick", "with_nc27_pick", "within_15km_kemf",
                                      "within_30km_kemf", "within_15km_nc27", "within_30km_nc27",
                                      "AB_within_30km_kemf_or_nc27"]]
    ke = KE.reset_index()
    sg = SG[SG.unit.isin(["N-JP", "N-EXP", "N-EN", "S-GP", "S-MFZ"])].copy()
    sg = sg[["unit", "period", "n", "n_AB", "obs_within_50km_of_centre", "d_obs_op_p50", "share_obs15"]]
    sg["share_obs15"] = (100 * sg.share_obs15).round(0)

    obs_rows = [
        ("Depth extent against isotherms, microseismicity (v6.1)",
         f"0 set-E events in the north (Gorda GP {n(u('S-GP','set_E'))}, MFZ {n(u('S-MFZ','set_E'))})",
         "Nothing in the north. All northern v6.1 depths are flagged 'unconstrained'.",
         "Any northern depth claim from our catalog."),
        ("Depth extent, waveform centroids (ComCat us MT, GCMT, ISC-EHB free depths)",
         f"us MT with a non-default depth: GP {n(MT.loc['S-GP','us_events_with_a_nondefault_depth'])}, "
         f"MFZ {n(MT.loc['S-MFZ','us_events_with_a_nondefault_depth'])}, "
         f"Explorer/Nootka {n(MT.loc['N-EXP','us_events_with_a_nondefault_depth'])}, "
         f"N-JP {n(MT.loc['N-JP','us_events_with_a_nondefault_depth'])}",
         "Whether M >= 4 centroids sit above or below the 800 C isotherm at both deforming ends, with depths that "
         "do not depend on our OBS.",
         "Microseismic depth extent; centroid depths have errors of several km; nothing for the JdF interior "
         "near Endeavour (5 events)."),
        ("Deformation style (mechanisms, P/T axes against the ridge fabric)",
         f"ComCat MT: GP {n(MT.loc['S-GP','comcat_mt_events'])}, MFZ {n(MT.loc['S-MFZ','comcat_mt_events'])}, "
         f"Explorer/Nootka {n(MT.loc['N-EXP','comcat_mt_events'])}, N-JP {n(MT.loc['N-JP','comcat_mt_events'])}; "
         f"GCMT GP {n(MT.loc['S-GP','gcmt_events'])}, Explorer/Nootka {n(MT.loc['N-EXP','gcmt_events'])}",
         "Strike-slip on inherited fabric at both ends, or not; stress orientation.",
         "Little that is new: Wilson (1989), Chaytor et al. (2004), Braunmiller & Nabelek (2002) and Littel et al. "
         "(2023) describe both ends."),
        ("Deformation rates (moment rate per area)",
         "GCMT 1976-2026 and NRCan 1985-2026 at both ends (north) / ComCat-NCSN (south)",
         "Long-term seismic moment rate per unit area and per plate age.",
         "Aseismic deformation; the rigid JdF plate gives almost no events (2 GCMT in N-JP)."),
        ("b-values (v6.1 Route A ML, one method at both ends)",
         f"M >= 2.5: GP {n(u('S-GP','M_ge_2.5'))}, MFZ {n(u('S-MFZ','M_ge_2.5'))}, "
         f"Explorer/Nootka {n(u('N-EXP','M_ge_2.5'))}, N-JP {n(u('N-JP','M_ge_2.5'))}",
         "A b contrast of 0.3 between GP and Explorer/Nootka, if completeness in the north reaches M 2.5.",
         "Anything for N-JP or the Endeavour axis (too few events); completeness 70-100 km from stations is "
         "unknown."),
        ("Relation to the ridge and fracture zones / pseudofaults",
         "epicentres only; v6.1 tier A-B: N-JP 13, N-EXP 20; NRCan N-EXP 9,959 (epicentres 10-30 km uncertain)",
         "Alignment of Explorer lineations with Sovanco/Nootka (as Littel et al. 2023).",
         "Fine structure in the north: epicentre errors of 5-30 km."),
    ]
    t_obs = pd.DataFrame(obs_rows, columns=["observable", "usable events", "can show", "cannot show"])

    ext_rows = [
        ("Krauss et al. 2023 Endeavour catalog (v1 and v2 files)", str(C.D_KRAUSS),
         "MGDS data set 30498, doi:10.26022/IEDA/330498", "CC BY-NC-SA 3.0 US",
         "MD5 of both .txt.gz identical to the ridge-styles session's copy (ridge_krauss2023_endeavour)"),
        ("NRCan / Earthquakes Canada bulletin, north box, 1985-2026", str(C.D_NRCAN),
         "earthquakescanada.nrcan.gc.ca FDSN event service",
         "GSC End-User Agreement for Digital Data (search page); open.canada.ca copies under the Open Government "
         "Licence - Canada", "text format has no uncertainties"),
        ("ISC Bulletin, north and south boxes, 2000-2026", str(C.D_ISC), "isc.ac.uk FDSN event service",
         "citation required (doi:10.31905/D808B830); no licence stated", "recent years not yet reviewed by the ISC"),
        ("ISC-EHB Bulletin, both boxes, 1964-2022", str(C.D_EHB), "isc.ac.uk catalogue search (CATCSV)",
         "citation required (doi:10.31905/PY08W6S3); no licence stated", "DEPFIX and DEPQUAL flags"),
        ("USGS ComCat events, both boxes, 2000-2026", str(C.D_COMCAT), "earthquake.usgs.gov FDSN event service",
         "US public domain", "doi:10.5066/F7MS3QZH"),
        ("Global CMT centroids, both boxes, 1976-2026", str(C.D_GCMT), "globalcmt.org CMT5 search (psmeca output)",
         "no licence stated; cite Dziewonski et al. 1981 and Ekstrom et al. 2012",
         "psmeca output has no depth-type flag; the NDK files are needed for a test"),
    ]
    t_ext = pd.DataFrame(ext_rows, columns=["data", "path", "source", "licence", "note"])

    # ------------------------------------------------------------------ html
    gpE, mfzE = int(u("S-GP", "set_E")), int(u("S-MFZ", "set_E"))
    H = []
    H.append(f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'><title>Plate ends scoping</title>
<style>{CSS}</style></head><body>
<h1>Plate ends: can we compare Gorda with the Endeavour side of the Juan de Fuca plate?</h1>
<p class='meta'>Scoping study (1) of D-B119. Written {stamp} (clock). Branch science/plate-ends, code at
{head[:10]} (this page is written by that code; the page itself is not in git). Scoping only: counts, coverage, location quality, station geometry, time
windows, catalog overlap, literature and thermal-model inputs. No test statistic was computed for the north or for the
comparison. Draft rules: <code>RULES_draft.md</code> (not registered).</p>

<div class='box warn'><b>Answer.</b>
<p><b>Not as posed.</b> The Juan de Fuca (JdF) plate interior next to Endeavour has almost no earthquakes, and none
with a usable depth.</p>
<ul>
<li>Our catalog v6.1 has {n(u('N-JP','n'))} events there in 2010-2016. {n(u('N-JP','tier_AB'))} are tier A-B and
0 are depth-reliable.</li>
<li>Every northern event, {n(nN)} in all, is flagged with depth 'unconstrained', apart from 18.</li>
<li>Q2's depth-reliable set E has 0 northern events; the Gorda plate has {gpE} and the Mendocino fault zone
{mfzE}.</li>
<li>Over 50 years, GCMT has {n(MT.loc['N-JP','gcmt_events'])} events of M 4.6 or more there, against
{n(MT.loc['S-GP','gcmt_events'])} in the Gorda plate.</li>
<li>No external catalog has independent depths there. Niksejel & Zhang list 50 events with depths in that unit.
They use the same OBS data as we do, document no velocity model, and only 1 of the 50 lies within 15 km of an
operating OBS.</li>
</ul>
<p><b>Go, with conditions, for a reframed and smaller comparison.</b> The northern fragment that deforms like Gorda is the
Explorer plate with the Nootka fault zone, not the JdF plate near Endeavour. It has
{n(MT.loc['N-EXP','us_events_with_a_nondefault_depth'])} USGS moment tensors with a non-default centroid depth. The
Gorda plate has {n(MT.loc['S-GP','us_events_with_a_nondefault_depth'])} and the Mendocino fault zone
{n(MT.loc['S-MFZ','us_events_with_a_nondefault_depth'])}.</p>
<p>A test that compares waveform centroid depths with the 800 C isotherm at both deforming ends is feasible. It answers
the gate verifiers' points (a) and (c) in a weaker form. Point (b), a thermal constraint that does not come from plate
age, exists only in the north: the ODP Leg 168 heat-flow transect east of Endeavour, where there are almost no
earthquakes.</p>
<p>Cost: about 2 days. Expected yield: a caveated Science Advances section, not a Nature Geoscience headline.</p>
</div>

<h2>1. The question and why it matters</h2>
<p>The Gorda depths gate (D-B118) came out INCONCLUSIVE. Its verifiers said that a claim that young-plate seismicity
reaches below the 800 C conductive isotherm needs three things:</p>
<ol>
<li>depths that do not rest on one aftershock sequence;</li>
<li>a thermal constraint that does not come from plate age;</li>
<li>a second young plate.</li>
</ol>
<p>The PI asked whether the young JdF plate on the Endeavour side can be that second plate.</p>
<p>The JdF system fragments at both ends. In the south, the Gorda plate deforms internally under Pacific compression. In
the north, the Explorer plate broke away about 4 Ma, and the Nootka fault zone separates it from the JdF plate. The
question is whether the two ends break in the same way, at the same depth relative to temperature, and at similar
rates.</p>
<p>A shared answer would make the Gorda result general. A different answer would make it specific to Gorda.</p>

<h2>2. What each catalog covers</h2>
<h3>2.1 Our catalog v6.1, by unit</h3>
<p>Units follow the v2 segment rule of the paper (PB_AXES v2, segment table md5 cc5e6918). The north is split at
46.5 N:</p>
<ul>
<li>N-JP: JdF plate interior on the Endeavour side.</li>
<li>N-EXP: Explorer plate and Nootka fault zone.</li>
<li>N-EN: Endeavour axis box.</li>
<li>N-JR: JdF ridge north of 46.5 N.</li>
<li>N-EXR: Explorer ridge.</li>
<li>N-SOV: Sovanco transform.</li>
<li>C-JP: the JdF plate interior at 43-46.5 N, a rigid-plate control.</li>
</ul>
{tbl(t_units, {"km to nearest station used (median)": "{:.0f}", "km to nearest operating OBS (median)": "{:.0f}",
               "sig_z tier A-B (median, km)": "{:.1f}"})}
<ul>
<li><b>Why the northern depths are unusable.</b> The catalog's own rule flags ridge-region depths as
'unconstrained', and the Endeavour, JdF and Explorer boxes are ridge regions. In the north, {n(abN)} events are
tier A-B and {eN} are in set E.</li>
<li><b>Distance to the stations.</b> The median distance to the nearest station used is
{u('N-JP','dist_min_p50'):.0f} km in N-JP, {u('N-EXP','dist_min_p50'):.0f} km in Explorer/Nootka and
{u('S-GP','dist_min_p50'):.0f} km in the Gorda plate. The Gorda gate found that the depth excess grows with this
distance.</li>
<li><b>Q2 decision units.</b> No northern 0.5-degree bin has the 20 set-E events Q2 needs. Gorda GP has
{int(BINS.loc['S-GP','bins_ge20'])} such bins and MFZ {int(BINS.loc['S-MFZ','bins_ge20'])}.</li>
<li><b>Sequences.</b> Explorer/Nootka seismicity is also dominated by sequences:
{n(u('N-EXP','in_GK_window'))} of {n(u('N-EXP','n'))} events lie in Gardner-Knopoff windows of ComCat M &ge; 5
mainshocks. There are 17 such mainshocks in that unit in 2009-2016.</li>
</ul>
{img("map_north.png", "Figure 1. North end. (a) v6.1 epicentres (tier C-D grey; tier A-B coloured by unit), stations "
     "that have picks in v6.1 (OBS by Cascadia Initiative year; NEPTUNE stars; land), adopted plate boundaries v2 "
     "(ridges thick, transforms thin, deformation zones shaded), PB2002 trench (dashed), isochrons of Seton et al. "
     "(2020) in Myr (grey dashed), Nootka fault zone drawn schematically. (b) Other catalogs: NRCan 2010-2016, Krauss "
     "et al. v2 2016-2023, Niksejel & Zhang, GCMT centroids, the KEMF single-station catalog site, GHFDB heat-flow "
     "sites. Epicentres only; no depth is shown.")}
{img("map_south.png", "Figure 2. South end, same scale and symbols. (d) ComCat 2010-2016, Gong & Lee GrowClust, "
     "Niksejel & Zhang, GCMT, heat flow.")}
<h3>2.2 Stations</h3>
<p>Two Cascadia Initiative years covered the north: year 1 (Nov 2011 - May 2012) and year 3 (Aug 2013 - May 2014). In
both, a J-line grid ran across the young JdF plate with OBS about 70 km apart, including stations west of the ridge.</p>
<p>NEPTUNE (network NV) adds five stations with picks in v6.1:</p>
<ul>
<li>KEMF and NCHR at Endeavour. They are 2.6 km apart, so they act as one site. The brief said KEMF was the only
Endeavour station; NCHR also has {n(NV.set_index('station').loc['NCHR.NV','n_picks'])} picks.</li>
<li>NC27 in the Cascadia Basin, in the JdF plate interior on 3.2 Myr crust (Seton et al. 2020 grid).</li>
<li>NC89 and NCBC on the margin.</li>
</ul>
<p>No OBS was near the Explorer plate. The nearest stations there are on Vancouver Island, 70-100 km away.</p>
{tbl(nv, {"lat": "{:.3f}", "lon": "{:.3f}", "elev_m": "{:.0f}"})}
{tbl(sg, {"d_obs_op_p50": "{:.0f}", "share_obs15": "{:.0f}"})}
<p class='meta'>Per unit and Cascadia Initiative year:</p>
<ul class='meta'>
<li>n: events in the unit and year;</li>
<li>obs_within_50km_of_centre: OBS operating within 50 km of the unit's median epicentre;</li>
<li>d_obs_op_p50: median km to the nearest operating OBS;</li>
<li>share_obs15: % of events within 15 km of an operating OBS.</li>
</ul>
{img("quality.png", "Figure 3. Location quality by unit. (a) Distance to the nearest operating OBS (NEPTUNE "
     "included), all tiers. (b) Distance to the nearest station used in the location, all tiers. (c) Depth "
     "uncertainty sig_z of tier A-B events (counts in the legend). Dotted lines: 15 km and the 3 km set-E cut. "
     "No depth is shown.")}
<h3>2.3 Other catalogs</h3>
{tbl(cov.drop(columns=[]), {})}
<p class='meta'>A depth counts as fixed or default as follows:</p>
<ul class='meta'>
<li>Krauss: the dtype flag.</li>
<li>ISC-EHB: DEPFIX.</li>
<li>NRCan: 0, 1, 5, 10, 15, 20 or 33 km.</li>
<li>ISC: 0, 10, 33 or 35 km.</li>
<li>ComCat: 0, 5, 10 or 33 km.</li>
<li>GCMT: 10, 12, 15 or 33 km. This over-counts, because 15 km can be a free GCMT depth.</li>
</ul>
<p class='meta'>Krauss v1 rows are in inv_external_coverage.csv. Krauss v2 epicentres outside the Endeavour box have
5-30 km errors, so its 'N-JP' rows are mostly mislocated axis events.</p>
<ul>
<li><b>Krauss et al. (2023)</b> is a ridge-axis catalog.
<ul>
<li>It is built from 3-4 NEPTUNE stations about 2 km apart.</li>
<li>Its v2 file starts on 2016-07-01, so it overlaps v6.1 for six months only.</li>
<li>Outside the Endeavour box every depth is fixed. Inside it, {COV.set_index(['catalog','unit']).loc[('Krauss v2 (NV, 2016-07 to 2023-12)','N-EN'),'share_fixed_depth']*100:.0f} % are fixed.</li>
</ul></li>
<li><b>The KEMF single-station catalog</b> of Krauss et al. (2025) overlaps v6.1 from 2011-09 to 2016-12, except
June 2012 - June 2013. It gives the origin time and the S-P range, which is a hypocentral distance, not a depth.</li>
<li><b>NRCan, ISC and ComCat</b> cover the north for decades. Most of their offshore depths are fixed.</li>
<li><b>Niksejel & Zhang (2026)</b> is the only external catalog with depths in N-JP: 50 events, mostly 2013-2014.
<ul>
<li>It also has 38 events in Explorer/Nootka, near the margin.</li>
<li>Within 15 km of an operating OBS: 1 of the N-JP events and 5 of the Explorer/Nootka events.</li>
<li>It uses the same Cascadia Initiative data, has no documented velocity model or datum, and showed depth pile-ups
and a geometry-dependent offset in the Gorda gate.</li>
<li>It can serve as a descriptive check, not as an independent control.</li>
</ul></li>
<li><b>ISC-EHB</b> has 177 northern events since 1964, 75 % with fixed depth.</li>
</ul>

<h2>3. What overlaps in time and space</h2>
{img("timeline.png", "Figure 4. (a) Time coverage of the catalogs and of the stations that matter for depth. (b) "
     "Monthly v6.1 event counts in three northern and two southern units (all tiers; raw counts, not corrected for "
     "completeness); shaded: the two northern Cascadia Initiative years.")}
<p>The table below counts v6.1 events that pair with each external catalog within 5 s and 25 km, using the one-to-one
greedy matcher of the Gorda gate. No paired depth difference was computed.</p>
{tbl(mat, {})}
<ul>
<li><b>No northern pair has a usable depth on both sides.</b> No northern v6.1 event is in set E. The external
catalogs fix most northern depths, and the 11 N-JP pairs with Niksejel & Zhang share our OBS geometry.</li>
<li><b>Krauss et al.</b> pairs with 2 v6.1 events. In July to December 2016, v6.1 has very few Endeavour events,
because no OBS was deployed.</li>
<li><b>KEMF single-station catalog.</b> It is the only near-field catalog that overlaps v6.1 for years. Matched by
origin time within 5 s, it pairs with {n(KE.loc['N-EN','matched'])} Endeavour-axis events,
{n(KE.loc['N-JR','matched'])} JdF-ridge events and {n(KE.loc['N-JP','matched'])} N-JP events. Of these,
{int(KE.matched_AB.sum())} are tier A-B.</li>
</ul>
{tbl(ke, {"d_kemf_p50": "{:.0f}"})}

<h2>4. Prior work: what is already known</h2>
<h3>JdF plate on the Endeavour side</h3>
<ul>
<li><b>Near-field catalogs are axis catalogs.</b> Wilcock et al. (2002), Weekly et al. (2013) and Krauss et al. (2023)
used small networks with stations a few km apart. Many depths are fixed at 2-3 km, and off-axis events reach only
5-15 km from the axis.</li>
<li><b>Off-axis flank swarms (Wilcock et al. 2002).</b> The 1995 network extended about 15 km onto the west (Pacific)
flank. Swarms there are mid-crustal and strike-slip under N-S compression.</li>
<li><b>The plate interior is nearly aseismic.</b> Stone et al. (2018) find sparse seismicity at 46-49 N in four years
of Cascadia Initiative data. Obana et al. (2015) find extremely low activity off Vancouver Island outside the Nootka
fault zone.</li>
<li><b>Rigid plate.</b> Wilson (1993) finds only slight deformation of the northern JdF plate next to the Nootka zone.
Dziak (2006) proposes a shear zone south of the Sovanco fracture zone, through the Heck and Heckle seamounts,
possibly reaching the Cobb offset.</li>
<li><b>No published depth distribution</b> exists for the plate interior east of Endeavour.</li>
</ul>
<h3>Explorer and Nootka</h3>
<ul>
<li><b>Explorer microplate.</b> The Explorer plate is independent (Riddihough 1984; Braunmiller & Nabelek 2002, 84
regional moment tensors) and short-lived (Rohr & Furlong 1995).</li>
<li><b>Nootka fault zone.</b> It is about 20 km wide and left-lateral, with about 3 cm/yr of slip from magnetic
anomalies (Hyndman et al. 1979). Its seismic strain rate is low (Kreemer et al. 1998).</li>
<li><b>OBS depths at Nootka (Hutchinson et al. 2019, 2023).</b> Depths are 15-20 km on the main faults and 6-15 km
on conjugate faults. The oceanic Moho is 10-12 km below the seafloor, so many Nootka events are in the mantle.
Mechanisms are normal in the Explorer plate, left-lateral on the Nootka zone and reverse in the upper plate.</li>
<li><b>Land-network catalogs.</b> Merrill et al. (2022) and Littel et al. (2023) relocate 32,121 and 18,441
events.
<ul>
<li>Explorer seismicity forms NE-trending lineations parallel to the Nootka zone, read as inherited spreading
fabric.</li>
<li>Strike-slip dominates.</li>
<li>Neither catalog is on a public server that we found, and we do not contact authors.</li>
</ul></li>
</ul>
<h3>Gorda</h3>
<ul>
<li><b>Distributed internal deformation.</b>
<ul>
<li>Left-lateral slip on NE-trending faults (Wilson 1989; Smith et al. 1993).</li>
<li>Flexural-slip buckling, with ridge faults reactivated (Chaytor et al. 2004).</li>
<li>Fault strikes fanning from N20E to N75E (Gulick et al. 2001).</li>
</ul></li>
<li><b>Stress.</b> The maximum compression is N-S, and differential stress is higher than further north (Wang et al.
1997).</li>
<li><b>Hydrophone record.</b> SOSUS hydrophones saw an intraplate swarm band that land networks missed (Fox & Dziak
1999).</li>
<li><b>Mantle events.</b> Gorda strike-slip events at 7-29 km in the mantle have high apparent stress (Choy & McGarr
2002). The 2010 Mw 6.5 had an ordinary stress drop on a fault deep in the strength envelope (Wei & McGuire 2014).</li>
<li><b>Hydration and faulting.</b> The JdF plate is relatively dry. Outside propagator wakes its faulting stays
mostly in the crust. The Gorda and Explorer plates are seismically active through much of their interiors (Nedimovic
et al. 2009; Han et al. 2016; Horning et al. 2016; Canales et al. 2017).</li>
</ul>
<h3>The oceanic depth-age limit</h3>
<ul>
<li><b>Classic results.</b> Intraplate oceanic earthquakes stop near 600-800 C (Wiens & Stein 1983; Chen & Molnar
1983; Bergman & Solomon 1984).</li>
<li><b>Revised thermal models.</b> McKenzie et al. (2005) put the limit near 600 C, with outer rises as the
exception.</li>
<li><b>Transforms.</b>
<ul>
<li>The limit is near 600 C (Abercrombie & Ekstrom 2001).</li>
<li>Laboratory olivine friction changes behaviour near 1000 C (Boettcher et al. 2007).</li>
<li>Seawater access allows brittle deformation at 300-1000 C (Kohli & Warren 2020; Kohli et al. 2021).</li>
</ul></li>
</ul>
<h3>Thermal constraints that do not come from plate age</h3>
<ul>
<li><b>North: heat flow.</b> On the JdF eastern flank, 1-3.6 Ma crust east of Endeavour (ODP Leg 168), heat flow
matches boundary-layer cooling once you are more than about 20 km past the sediment onlap (Davis et al. 1999).</li>
<li><b>North: seismic velocities.</b> Shear velocity under the eastern flank at 25-65 km is higher than plate cooling
predicts, so the lithosphere is colder than expected (Bell et al. 2016; Ruan et al. 2018).</li>
<li><b>South.</b> Gorda Pn velocities match conductive cooling (VanderBeek & Toomey 2019). The GHFDB has
{n(HF.loc['S-GP','hf_sites_within_25km'])} sites within 25 km of Gorda plate events. In the Gorda plate box
(40.5-42.8 N, 127.3-124.9 W) it has 7, against 1,412 in a box around the ODP Leg 168 transect.</li>
</ul>
<h3>Scoop risk</h3>
<ul>
<li><b>Ren, Lange & Grevemeyer (EGU25-17345).</b> Same Cascadia Initiative OBS data and PickBlue picks, about 14,000
events. Dense Gorda intraplate seismicity that deepens towards the deformation front, and clusters to 40 km along the
Mendocino. No journal paper had appeared on Crossref.</li>
<li><b>Niksejel & Zhang.</b> They have a competing OBS catalog.</li>
<li><b>PACSAFE (EGU26-15321).</b> 26 OBS at the Queen Charlotte triple junction and Explorer ridge in 2023-2024.
Later deployments may cover Explorer and Nootka.</li>
<li><b>Not found.</b> No paper or abstract that compares Gorda with northern JdF or Explorer depths against
isotherms.</li>
</ul>

<h2>5. Feasible observables</h2>
{tbl(t_obs, cls="wrap")}
<h3>Moment tensors by unit</h3>
{tbl(mt, {"GCMT Mw max": "{:.1f}"})}
<p class='meta'>'Non-default depth': the us product depth is not 10, 11.5, 12, 15 or 33 km. These counts were taken
before the spike rule that the draft fixes.</p>
<p>The ComCat MT table holds one row per event and lists a single agency per event.</p>
<ul>
<li>The north has only USGS (us) products.</li>
<li>The south mixes us and NC products, so a fair comparison uses us at both ends.</li>
<li>A near-field calibration of us centroid depths is not available. 0 us events match Lange et al. (2026) at Blanco,
and 0 match Niksejel & Zhang events within 15 km of an OBS.</li>
<li>A cross-method check is possible: us centroids against ISC-EHB free depths (depth phases), on
{int(XM[XM.mt_agency=='us'].with_ehb_free_depth.sum())} events in total.</li>
</ul>
{tbl(XM, {})}

<h2>6. The depth-bias question for the north</h2>
<p>Can the north serve as a near-field depth control? Barely, and not for the plate interior.</p>
<ul>
<li><b>Few events near NEPTUNE.</b> In 2010-2016, v6.1 has
<ul>
<li>{int(EP.loc['N-JP','within_15km_nc27'])} N-JP events within 15 km of NC27 (any tier);</li>
<li>{int(EP.loc['N-EN','within_15km_kemf'])} Endeavour-axis events within 15 km of KEMF;</li>
<li>{int(EP.loc['N-JP','AB_within_30km_kemf_or_nc27'])} tier A-B N-JP events and
{int(EP.loc['N-EN','AB_within_30km_kemf_or_nc27'])} tier A-B Endeavour events within 30 km of either site.</li>
</ul></li>
<li><b>One station per site.</b> Each NEPTUNE site is a single station, so S-P constrains only the hypocentral
distance.</li>
<li><b>The KEMF range check is the one usable control.</b> The single-station catalog lets us compare our
hypocentral distance to KEMF with its S-P range for {n(KE.matched.sum())} v6.1 events.
<ul>
<li>These events lie at 0-100 km from KEMF.</li>
<li>Their nearest-OBS distances are like those of the Gorda Ridge, where Q2 found an impossible axis D90 of
10-28 km.</li>
<li>So the check tests how our depth error grows with station distance, at a ridge axis, independent of plate age.</li>
<li>It belongs with study 2 (ridge styles). That session has already downloaded the KEMF catalog.</li>
</ul></li>
</ul>
<p>Any northern comparison must survive the same attacks as the Gorda gate:</p>
<ul>
<li><b>Distance to stations.</b> Our depths deepen with station distance. Waveform centroids do not depend on our
OBS, but USGS regional moment tensors use land stations. For the v6.1 epicentres, the median distance to the nearest
land station is 131 km in Explorer/Nootka, 99 km in the Gorda plate and 172 km in the Mendocino fault zone (draft
control D1).</li>
<li><b>Our M &ge; 4 depths.</b> They are 20-23 km deeper than the centroids. The draft uses centroids, not our
depths, for decisions.</li>
<li><b>Shared OBS geometry.</b> Independent OBS catalogs share our geometry. Centroids avoid this but have errors of
several km (kill condition K2).</li>
<li><b>One aftershock sequence.</b> The moment tensors span 1990-2026 and many sequences. Sequence blocks and a
one-event-per-sequence control are fixed in the draft.</li>
</ul>

<h2>7. Candidate hypotheses and discriminating predictions</h2>
<ul>
<li><b>H1, common conductive limit.</b> Centroids sit at or above the 800 C isotherm in both Gorda and Explorer.
The Q2 Gorda excess would then be a depth artefact. Predicted outcome: SHARED-WITHIN.</li>
<li><b>H2, Gorda-specific deep failure.</b> High N-S compression and stress make Gorda centroids lie below the
isotherm, but not Explorer's. Predicted outcome: GORDA-ONLY.</li>
<li><b>H3, young-fragment rule.</b> Both ends lie below the isotherm. Predicted outcome: SHARED-DEEP. The claim
generalises beyond one plate and one sequence.</li>
<li><b>H4, station-geometry artefact.</b> Our microseismic depths deepen with station distance at both ends,
centroids show no excess, and the KEMF ranges show the same trend at the Endeavour axis.</li>
<li><b>H5, wrong thermal model.</b> Deep events occur where the plate is colder than its age implies.
<ul>
<li>The north's heat flow is conductive (Davis et al. 1999), so H5 cannot explain deep events there.</li>
<li>Gorda heat flow is too sparse to test.</li>
</ul></li>
</ul>
<p>Only the north can separate H3 from H5, and only if the Explorer interior shares the conductive thermal state of the
JdF flank. That is not measured there.</p>

<h2>8. Recommendation and cost</h2>
<div class='box'>
<p><b>NO-GO</b> for the question as posed (Gorda against the JdF plate interior on the Endeavour side):</p>
<ul>
<li>there are no depth-reliable events;</li>
<li>the plate is nearly aseismic;</li>
<li>the only external depths there (50 Niksejel & Zhang events) share our OBS geometry.</li>
</ul>
<p><b>GO WITH CONDITIONS</b> for a reframed test: Gorda (GP, MFZ) against Explorer/Nootka, with USGS moment-tensor
centroid depths against the 800 C isotherm. ISC-EHB free depths and GCMT are secondary. The JdF interior is a
descriptive control. The conditions:</p>
<ol>
<li>The PI accepts that this replaces the Endeavour-side comparison.</li>
<li>The Nootka fault zone trace and the Explorer sub-units are digitised and committed before any count by
sub-unit.</li>
<li>Kill condition K2 is checked first: us centroid depths against ISC-EHB depth-phase depths, on about 29
events.</li>
<li>The KEMF range control (D3/D4) is shared with study 2 (ridge styles).</li>
<li>The result is framed as a caveated Science Advances section. Centroid depth errors of several km, the
two-sided-geotherm issue at Nootka and MFZ, and prior work (Choy & McGarr 2002; Hutchinson et al. 2019; Braunmiller
& Nabelek 2002) limit its weight.</li>
</ol>
<p><b>Cost.</b></p>
<ul>
<li>About 0.5 day to register: digitise the NFZ, fetch the GCMT NDK files and the refetched ComCat MT products,
and fix the spike rule.</li>
<li>About 1 day to compute, verify and report.</li>
<li>About 0.5 day for the KEMF control, which can be shared.</li>
</ul>
<p><b>Not recommended:</b> a new northern microseismic catalog from NEPTUNE plus the two OBS years. It would take
weeks, and in 2010-2016 only {int(EP.loc['N-JP','within_15km_nc27'])} N-JP events lie within 15 km of NC27.</p>
</div>
<p>The draft rules are in <code>RULES_draft.md</code>:</p>
<ul>
<li><b>Primary test:</b> b_MT = median of (centroid depth - 800 C isotherm depth) per unit, read below sea level and
below the seafloor.</li>
<li><b>Categories</b> as in the Gorda gate: BELOW, WITHIN, MARGINAL.</li>
<li><b>Two-end outcomes:</b> SHARED-DEEP, GORDA-ONLY, SHARED-WITHIN, NORTH-ONLY, INCONCLUSIVE.</li>
<li><b>Kill conditions:</b>
<ul>
<li>K1: fewer than 25 us events with a non-default depth per primary unit;</li>
<li>K2: the cross-method depth check;</li>
<li>K3: more than 20 % of a unit's events without an age;</li>
<li>K4: a single sequence holds most of a unit's events.</li>
</ul></li>
<li><b>Controls:</b> C1-C8 and the depth-bias checks D1-D4.</li>
</ul>

<h2>9. What was seen during scoping (logged)</h2>
<ul>
<li><b>Raw counts per unit.</b> v6.1 events, magnitude thresholds and moment tensors show far fewer events in N-JP
than in GP: v6.1 {n(u('N-JP','n'))} against {n(u('S-GP','n'))}; GCMT {n(MT.loc['N-JP','gcmt_events'])}
against {n(MT.loc['S-GP','gcmt_events'])}. Figure 4b shows monthly counts. These are not normalised by area,
completeness or time, and no rate statistic was computed. A rate comparison would start from this known contrast.</li>
<li><b>Thermal inputs.</b> Heat-flow site counts and their percentiles per unit were computed but not compared with
a model. Isotherm depths at the unit ages were also computed.</li>
<li><b>Format and endpoint checks.</b> These printed some rows with depths, none assigned to a unit or compared with
an isotherm:
<ul>
<li>Krauss v1/v2 header rows (axis events);</li>
<li>the first NRCan and ISC rows of January 2012;</li>
<li>the GCMT 2012 rows of the north box;</li>
<li>the first 22 ISC-EHB north rows (1964-1978).</li>
</ul></li>
<li><b>Literature.</b> Hutchinson et al. (2019) give Nootka depths of 15-20 km and a Moho 10-12 km below the
seafloor. This is prior knowledge that a reader will bring to the test.</li>
<li><b>A location problem in ComCat.</b> The ComCat epicentre of the 2012-08-19 M 5.6 lies in N-JP, while its GCMT
centroids lie near the ridge axis at 47.4-47.6 N. Northern long-term catalogs carry epicentre errors of tens of km,
so their events can fall in the wrong unit.</li>
</ul>

<h2>10. External data downloaded</h2>
{tbl(t_ext, cls="wrap")}
<p>Every file is logged in its directory's fetch_log.tsv and in external_geo/PROVENANCE.csv. Readers run with
python -I. Read-only use of other sessions' downloads: the KEMF single-station catalog
(ridge_krauss2025_endeavour_kemf, MGDS 31527, CC BY-NC-SA 3.0 US), Niksejel & Zhang 2026 (CC-BY-4.0), Gong & Lee
2025 (CC-BY-4.0), GHFDB R2024 (CC BY 4.0) and the Seton et al. 2020 age grid (CC BY 4.0). Searches found no public
server for the catalogs of Merrill et al. (2022), Littel et al. (2023) or Hutchinson et al. (2019, 2023). They were
not used, and no author was contacted.</p>

<h2>11. References (checked on Crossref or the publisher page, 2026-11-30)</h2>
<ul class='meta'>
<li>Abercrombie & Ekstrom (2001) Nature 410, 74-77, doi:10.1038/35065064.</li>
<li>Bell, Ruan & Forsyth (2016) JGR 121, 7298-7321, doi:10.1002/2016JB012990.</li>
<li>Bergman & Solomon (1984) JGR 89, 11415-11441, doi:10.1029/JB089iB13p11415.</li>
<li>Boettcher, Hirth & Evans (2007) JGR 112, B01205, doi:10.1029/2006JB004301.</li>
<li>Bohnenstiehl et al. (2004) G-cubed 5, doi:10.1029/2004GC000735.</li>
<li>Braunmiller & Nabelek (2002) JGR 107(B10), doi:10.1029/2001JB000220.</li>
<li>Canales et al. (2017) Nat. Geosci. 10, 864-870, doi:10.1038/ngeo3050.</li>
<li>Chaytor et al. (2004) Geology 32, 353, doi:10.1130/G20178.2.</li>
<li>Chen & Molnar (1983) JGR 88, 4183-4214, doi:10.1029/JB088iB05p04183.</li>
<li>Choy & McGarr (2002) GJI 150, 506-523, doi:10.1046/j.1365-246X.2002.01720.x.</li>
<li>Davis et al. (1999) JGR 104, 17675-17688, doi:10.1029/1999JB900124.</li>
<li>Dziak (2006) Geology 34, 213, doi:10.1130/G22164.1.</li>
<li>Dziewonski, Chou & Woodhouse (1981) JGR 86, 2825-2852, doi:10.1029/JB086iB04p02825.</li>
<li>Ekstrom, Nettles & Dziewonski (2012) PEPI 200-201, 1-9, doi:10.1016/j.pepi.2012.04.002.</li>
<li>Engdahl et al. (2020) Earth Space Sci. 7, e2019EA000897, doi:10.1029/2019EA000897.</li>
<li>Fox & Dziak (1999) JGR 104, 17603-17615, doi:10.1029/1999JB900104.</li>
<li>Gulick et al. (2001) Geology 29, 691.</li>
<li>Han et al. (2016) JGR 121, 1849-1872, doi:10.1002/2015JB012416.</li>
<li>Hooft et al. (2010) G-cubed 11, doi:10.1029/2010GC003264.</li>
<li>Horning et al. (2016) JGR 121, 5859-5879, doi:10.1002/2016JB013228.</li>
<li>Hutchinson et al. (2019) BSSA 109, 2252-2276, doi:10.1785/0120190008.</li>
<li>Hutchinson et al. (2023) Sci. Rep. 13, 7873, doi:10.1038/s41598-023-33310-z.</li>
<li>Hyndman, Riddihough & Herzer (1979) GJRAS 58, 667-683, doi:10.1111/j.1365-246X.1979.tb04801.x.</li>
<li>Kohli & Warren (2020) JGR 125, e2019JB017751, doi:10.1029/2019JB017751.</li>
<li>Kohli et al. (2021) Nat. Geosci. 14, 606-611, doi:10.1038/s41561-021-00778-1.</li>
<li>Krauss et al. (2023) JGR 128, e2022JB025662, doi:10.1029/2022JB025662; data doi:10.26022/IEDA/330498.</li>
<li>Krauss et al. (2025) SRL 97, 369-382, doi:10.1785/0220240427.</li>
<li>Kreemer et al. (1998) Tectonophysics 293, 225-238, doi:10.1016/S0040-1951(98)00089-4.</li>
<li>Lange, Ren & Grevemeyer (2026) JGR 131, doi:10.1029/2025JB031584.</li>
<li>Littel et al. (2023) Tectonics 42, e2022TC007494, doi:10.1029/2022TC007494.</li>
<li>McKenzie, Jackson & Priestley (2005) EPSL 233, 337-349, doi:10.1016/j.epsl.2005.02.005.</li>
<li>Merrill et al. (2022) G-cubed 23, e2021GC010205, doi:10.1029/2021GC010205.</li>
<li>Nedimovic et al. (2009) EPSL 284, 94-102, doi:10.1016/j.epsl.2009.04.013.</li>
<li>Obana et al. (2015) BSSA 105, 489-495, doi:10.1785/0120140095.</li>
<li>Ren, Lange & Grevemeyer (2025) EGU25-17345, doi:10.5194/egusphere-egu25-17345.</li>
<li>Riddihough (1984) JGR 89, 6980-6994, doi:10.1029/JB089iB08p06980.</li>
<li>Rohr & Furlong (1995) Geology 23, 1035.</li>
<li>Ruan, Forsyth & Bell (2018) EPSL 496, 189-197, doi:10.1016/j.epsl.2018.05.035.</li>
<li>Schaeffer, Bostock et al. (2026) EGU26-15321, doi:10.5194/egusphere-egu26-15321.</li>
<li>Seton et al. (2020) G-cubed 21, e2020GC009214.</li>
<li>Smith, Knapp & McPherson (1993) JGR 98, 8153-8171, doi:10.1029/93JB00026.</li>
<li>Stone et al. (2018) JGR 123, 641-652, doi:10.1002/2017JB014966.</li>
<li>VanderBeek & Toomey (2019) JGR 124, 8565-8583, doi:10.1029/2019JB017707.</li>
<li>Wang, He & Davis (1997) JGR 102, 661-674, doi:10.1029/96JB03114.</li>
<li>Weekly et al. (2013) G-cubed 14, 1375-1398, doi:10.1002/ggge.20105.</li>
<li>Wei & McGuire (2014) GRL 41, 6367-6373, doi:10.1002/2014GL061043.</li>
<li>Weston et al. (2018) GJI 214, 474-484, doi:10.1093/gji/ggy155.</li>
<li>Wiens & Stein (1983) JGR 88, 6455-6468, doi:10.1029/JB088iB08p06455.</li>
<li>Wilcock, Archer & Purdy (2002) JGR 107(B12), doi:10.1029/2001JB000505.</li>
<li>Wilson (1989) JGR 94, 3065-3075, doi:10.1029/JB094iB03p03065.</li>
<li>Wilson (1993) JGR 98, 16053-16071, doi:10.1029/93JB01227.</li>
</ul>
<p class='meta'>Not verified or only partly verified:</p>
<ul class='meta'>
<li>The article number 2208 of Braunmiller & Nabelek (2002) is not in the Crossref record and is left out.</li>
<li>The latitude of the ODP Leg 168 transect (about 47.7-47.8 N) is not in the Davis et al. abstract; the GHFDB box
count uses 47.55-47.95 N.</li>
<li>The Niksejel & Zhang SSA 2025 poster has no DOI.</li>
<li>For Riddihough (1980), Wilcock et al. (2009) and Hasterok (2013a), only the title was checked; they are not
cited for any finding.</li>
</ul>

<h2>12. Reproduction</h2>
<p><code>cd /home/mdenolle/wt_plates</code>, then, with the pixi python and LD_LIBRARY_PATH set:</p>
<ol>
<li><code>python -I workflow/11_paper_plan/plate_ends_fetch.py all</code></li>
<li><code>plate_ends_inventory.py</code></li>
<li><code>plate_ends_figures.py</code></li>
<li><code>plate_ends_report.py</code></li>
</ol>
<p>Tables are in data/paper_plan/plate_ends/. Figures and this page are in /wd1/mdenolle_data/paper_plan/plate_ends/.</p>
</body></html>""")
    page = "\n".join(H)
    (OUT / "scoping.html").write_text(page)
    C.log(f"wrote {OUT / 'scoping.html'} ({len(page) / 1e6:.2f} MB) {stamp}")


if __name__ == "__main__":
    main()
