"""Build scoping.html of the along-ridge style study (D-B119 study 2): self-contained, figures as base64 JPEG.

Reads the tables written by ridge_coverage.py, ridge_power_counts.py and ridge_depth_diag.py and the figures of
ridge_figures.py. Scoping only: counts, coverage, location quality, literature, and the depth root-cause diagnosis.
"""
from __future__ import annotations

import base64
import html
import io
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from PIL import Image

import ridge_common as R

T = R.OUT / "tables"
F = R.OUT / "figures"
HERE = Path(__file__).resolve().parent


def now():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M %Z"], capture_output=True, text=True).stdout.strip()


def commit():
    try:
        return subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return "?"


def img(name, caption, width="100%"):
    im = Image.open(F / name).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    b = base64.b64encode(buf.getvalue()).decode()
    return (f'<figure><img src="data:image/jpeg;base64,{b}" style="width:{width}" alt="{html.escape(caption[:80])}">'
            f"<figcaption>{caption}</figcaption></figure>")


def table(df, cols=None, rename=None, fmt=None, max_rows=60):
    d = df.copy()
    if cols:
        d = d[cols]
    if rename:
        d = d.rename(columns=rename)
    fmt = fmt or {}
    h = ["<div class='tw'><table><thead><tr>"] + [f"<th>{html.escape(str(c))}</th>" for c in d.columns] + \
        ["</tr></thead><tbody>"]
    for _, r in d.head(max_rows).iterrows():
        h.append("<tr>")
        for c in d.columns:
            v = r[c]
            if c in fmt and pd.notna(v):
                s = fmt[c].format(v)
            elif isinstance(v, float):
                s = "" if np.isnan(v) else (f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}")
            elif isinstance(v, (int, np.integer)):
                s = f"{v:,}"
            else:
                s = html.escape(str(v))
            h.append(f"<td>{s}</td>")
        h.append("</tr>")
    h.append("</tbody></table></div>")
    return "".join(h)


CSS = """
:root{--bg:#ffffff;--fg:#1d1d1f;--mut:#5f6368;--line:#d9d9de;--acc:#0b5cad;--box:#f4f6fa;--warn:#9a4b00;--warnbg:#fff4e5}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#16181c;--fg:#e8e8ea;--mut:#a5a8ad;--line:#33363c;--acc:#7fb3ff;--box:#1f232a;--warn:#ffb86b;--warnbg:#2a2117}}
:root[data-theme="dark"]{--bg:#16181c;--fg:#e8e8ea;--mut:#a5a8ad;--line:#33363c;--acc:#7fb3ff;--box:#1f232a;--warn:#ffb86b;--warnbg:#2a2117}
body{background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;padding:0 16px}
main{max-width:980px;margin:0 auto;padding:24px 0 80px}
h1{font-size:1.55em;margin:.2em 0 .3em}h2{font-size:1.22em;margin:1.8em 0 .5em;border-bottom:1px solid var(--line);padding-bottom:.2em}
h3{font-size:1.04em;margin:1.3em 0 .4em}
p,li{max-width:80ch}.meta{color:var(--mut);font-size:.9em}
.box{background:var(--box);border-left:4px solid var(--acc);padding:10px 14px;margin:14px 0}
.warn{background:var(--warnbg);border-left:4px solid var(--warn);padding:10px 14px;margin:14px 0}
.tw{overflow-x:auto;margin:8px 0 14px}table{border-collapse:collapse;font-size:.82em}
th,td{border-bottom:1px solid var(--line);padding:3px 7px;text-align:left;vertical-align:top}th{background:var(--box)}
figure{margin:14px 0}figure img{max-width:100%;background:#fff;border:1px solid var(--line)}
figcaption{color:var(--mut);font-size:.88em;margin-top:4px;max-width:90ch}
code{font-size:.9em}a{color:var(--acc)}
"""


def main():
    cov = pd.read_csv(T / "coverage_v61_segments.csv")
    ext = pd.read_csv(T / "coverage_external_segments.csv")
    pw = pd.read_csv(T / "power_counts.csv")
    zs = pd.read_csv(T / "depth_grE_zscan_summary.csv")
    jk = pd.read_csv(T / "depth_grE_jackknife_by_rank.csv")
    one = pd.read_csv(T / "depth_grE_1d_models.csv")
    gp = pd.read_csv(T / "depth_gpE_1d_models_flag.csv")
    mod = pd.read_csv(T / "depth_model_v042_gorda_box.csv")
    segs = pd.read_csv(T / "depth_ridge_depth_vs_nearest_station.csv")
    axf = pd.read_csv(T / "depth_axial_by_far_picks.csv")
    passes = pd.read_csv(T / "depth_grE_passes.csv")
    sp = pd.read_csv(T / "depth_grE_sp_near.csv")
    stz = pd.read_csv(T / "depth_station_depths_nll_vs_list.csv")
    res = pd.read_csv(T / "depth_grE_residual_vs_distance.csv")
    indep = pd.read_csv(T / "depth_independent_on_gr_axis.csv")
    cal = pd.read_csv(T / "power_calibration_overlap.csv")

    zsv = zs.set_index("variant")
    o = one.set_index(["cluster", "model"])
    g = gp.set_index("model")
    m = mod.set_index("depth_km")
    n_e = len(passes)
    med = lambda c: float(passes[c].median())
    sfmed = -float(passes.surface_km.median())
    rP = res[(res.case == "forced 3 km bsf")].set_index(["pha", "dist_bin"])["median"]
    rr = lambda pha, b: float(rP.loc[(pha, b)])
    ax_far = axf.set_index("far_bin")
    stamp = now()

    S = []
    S.append(f"""<h1>Along-ridge seismicity style: scoping, and why the Gorda Ridge axis events locate deep</h1>
<p class="meta">D-B119, study (2). Branch science/ridge-styles, code commit {commit()}. Page built {stamp} (from
<code>date</code>). Catalog v6.1, plate boundaries v2 (D-B117). Scoping only: no swarm share, migration speed, b-value,
tidal or moment statistic was computed for the comparison. The depth diagnosis is not a test and computes what it needs.
No event was edited, moved, dropped or clamped.</p>""")

    S.append(f"""<div class="box"><b>In short.</b>
<ul>
<li><b>Depth root cause (Gorda Ridge axis).</b> The deep axis depths come from the velocity model, not from the data.
Each axis event has one OBS within about 5 km; the next is about 40 km away and the rest 50-150 km. Depth then trades with the travel
time along the long paths. Under the Gorda region model v0.4.2 is essentially its starting model (the tomography left
these nodes at, or within 0.2 km/s of, their starting values), and that model has no oceanic Moho: Vp is {m.loc[12,'Vp']:.2f} km/s at 12 km and {m.loc[18,'Vp']:.2f} km/s
at 18 km below sea level, against about 7.85 km/s below a Moho near 9.6 km in CRUST1.0. The far arrivals come early
for a shallow source, and the locator absorbs this by putting the source deeper. With the same picks and a 7.9 km/s
mantle, the events move from {o.loc[('S','v042col'),'zbest_bsf_median']:.1f} to
{o.loc[('S','v042col_mantle79'),'zbest_bsf_median']:.1f} km below the seafloor (south cluster) at the same misfit.
The fix is in the model (an oceanic crust and mantle where the tomography has no resolution), then new travel-time
grids and a relocation. Section 7.</li>
<li><b>Same signature elsewhere.</b> Endeavour and Explorer events with the nearest station 15-80 km away sit at
medians of 12-44 km below the seafloor; the other Juan de Fuca segments split between the seafloor floor and a deep tail
(90th percentiles of 30-36 km). At Axial, events whose solutions use more than
two picks beyond 20 km sit at about 11 km, against 1.9 km for the events located by the caldera array alone.</li>
<li><b>Flag for Q2 and the Gorda gate.</b> The same 1-D test moves the Gorda plate interior depth-reliable events from
{g.loc['v042col','zbest_bsl_median']:.1f} to {g.loc['v042col_mantle79','zbest_bsl_median']:.1f} km below sea level
(medians) at the same misfit. Their depth is not constrained better than the mantle velocity. This was not asked; it
should be checked before the Q2 depth claim is used again.</li>
<li><b>Coverage.</b> Only Axial is well covered in v6.1 (26,757 events, 12,582 tier A-B, nearest station 1 km).
Endeavour has 701 events within 15 km of the axis, none tier A and 19 tier B. CoAxial, Northern Symmetric, Vance and
Cleft hold 164-848 events each, nearly all tier C-D with depth errors of 7-15 km. The Gorda Ridge has 5,367 events, but
Mc near 2 and depths that are not usable (above).</li>
<li><b>External data.</b> Two cabled-network catalogs cover Axial (Wang et al. 2024 MLDD, 144,329 events, 2014-11 to
2021-12, plus a real-time catalog to 2026-11) and Endeavour (Krauss et al. 2023, 146,104 events, 2016-07 to 2023-12),
with 66 common months (2016-07 to 2021-12) and 23 more with the real-time Axial catalog. Nothing comparable exists for
Gorda, CoAxial, Vance, Cleft or Northern Symmetric.</li>
<li><b>Recommendation.</b> The comparison that the data support is Axial against Endeavour on the two external
catalogs over the same years, with one method and one magnitude scale. Gorda can only be a descriptive third point
until the model is fixed, and its Q1 numbers are already known. A draft test is in RULES_draft.md (not registered).
The depth fix comes first: it affects every offshore depth far from stations, including the Q2 claim.</li>
</ul></div>""")

    # 1. question
    S.append("""<h2>1. The question</h2>
<p>PI, 2026-11-30 09:32: "there should still be interesting new science to come out of analyzing along-ridge
seismicity, especially when a hotspot hits, when endeavour is mostly dike-style instead of caldera styles".</p>
<p>The Juan de Fuca and Gorda ridges spread at intermediate rates. The Cobb hotspot sits under Axial Seamount, where a
large shallow reservoir inflates and deflates and the seismicity concentrates on caldera ring faults. Endeavour, 200 km
north, has a thin axial magma lens and released its last spreading event as dike swarms (1999-2005). The Gorda Ridge,
south of the Blanco transform, has no hotspot and a lower, southward-falling magma supply. The question is what changes
in the way the ridge breaks where the hotspot meets it.</p>
<p>"Style" here means the observables the PI listed: the share of swarms against mainshock-aftershock sequences,
swarm migration speed and direction, depth relative to the magma lens and the brittle layer, b-value, tidal
sensitivity, moment release, interevent structure, and the link with inflation.</p>""")

    # 2. coverage
    cv = cov.copy()
    cv["tiers A/B/C/D"] = cv.apply(lambda r: f"{r.tier_A:,}/{r.tier_B:,}/{r.tier_C:,}/{r.tier_D:,}", axis=1)
    S.append("<h2>2. Coverage per segment</h2>")
    S.append("""<p>Segments are latitude bands along the adopted v2 spreading axes; an event counts when it lies within
15 km of an axis and closer to it than to a transform. The bands are approximate and serve counting only; a registered
test would fix them from bathymetry first. Explorer uses the PB2002 axes kept in v2.</p>""")
    S.append(img("f1_map.png", "Figure 1. Catalog v6.1 events within 15 km of a v2 spreading axis, coloured by tier, with "
                 "all seafloor stations (any epoch), the v2 axes (solid) and transforms (dashed), the counting bands and "
                 "the footprints of the two external cabled-network catalogs. Grey: other v6.1 events.", "78%"))
    S.append("<h3>2.1 Catalog v6.1</h3>")
    S.append(table(cv, ["segment", "name", "n", "tiers A/B/C/D", "first", "last", "dist_min_median_km", "frac_dist_min_le15",
                        "sig_z_median_km", "frac_sig_z_le2", "n_with_M", "Mc_maxc", "n_abc_ge_Mc", "n_ge_M2", "n_ge_M3"],
                   rename={"dist_min_median_km": "nearest station, median (km)", "frac_dist_min_le15": "share <= 15 km",
                           "sig_z_median_km": "sig_z median (km)", "frac_sig_z_le2": "share sig_z <= 2 km",
                           "n_with_M": "with M", "Mc_maxc": "Mc (max. curvature + 0.2)",
                           "n_abc_ge_Mc": "tier A-C >= Mc", "n_ge_M2": "M >= 2", "n_ge_M3": "M >= 3"}))
    S.append("""<p>Mc comes from counts only: the mode of the 0.1-unit magnitude histogram plus 0.2. Events per year and
depth-quality labels are in coverage_v61_segments.csv. Only Axial has depths that v6.1 calls usable at scale; the
Juan de Fuca segments north and south of Axial, Endeavour and Explorer are labelled "unconstrained" by the catalog,
and most Gorda Ridge events "biased_deep".</p>""")
    S.append("<h3>2.2 External catalogs</h3>")
    S.append(table(ext, ["catalog", "segment", "n", "first", "last", "mag_type", "Mc_maxc", "n_ge_Mc", "n_ge_M2",
                         "depth_median", "frac_depth_fixed", "erh_median"],
                   rename={"Mc_maxc": "Mc (counts)", "n_ge_Mc": ">= Mc", "n_ge_M2": "M >= 2",
                           "depth_median": "depth median (km, datum as given)", "frac_depth_fixed": "share fixed depth",
                           "erh_median": "erh median (km)"}))
    S.append("""<p>Downloaded for this study (provenance in Section 10): Krauss et al. (2023) v1 and v2, Krauss et al.
(2025) single-station KEMF catalog (times, ranges and Mw, no epicentres), the Axial MLDD and MLDD-RT catalogs of the
LDEO system (Wang et al. 2024; Waldhauser et al. 2020), the Wilcock et al. (2016) Axial 2015 catalogs, and the Weekly
et al. (2013) Keck-network catalog of 2003-2006. Niksejel &amp; Zhang (2026) was already on disk; it holds 6 events in
the Gorda Ridge bands. No catalog of the Gorda Ridge axis with local data was found. None of the external catalogs has a
swarm label or moment tensors. Depth datums are not documented in any of them.</p>""")
    S.append(img("f2_timeline.png", "Figure 2. Time coverage. Blue: months with at least one OBS within 30 km of the axis "
                 "(stations that carry v6.1 picks); grey bars: v6.1 events per month (log scale); pink: years with at "
                 "least 20 events in an external catalog that holds at least 1,000 events in the band. Shaded: the only "
                 "months with both the Axial cabled array and the Gorda OBS (2014-11 to 2015-09)."))

    # 3. contemporaneity
    S.append("""<h2>3. Which comparisons are contemporaneous</h2>
<div class="tw"><table><thead><tr><th>pair</th><th>common window</th><th>data</th><th>usable for</th><th>limits</th></tr></thead><tbody>
<tr><td>Axial - Endeavour</td><td>2016-07 to 2021-12 (66 months); 2022-01 to 2023-11 (23 more, real-time Axial)</td>
<td>MLDD / MLDD-RT against Krauss v2; both cabled networks on the segment</td><td>swarm/MA share, migration (Endeavour
at km scale), b, tides, moment, rates</td><td>two pickers, two magnitude scales (ML against Mw from moment); Axial
re-inflating after 2015, Endeavour late in its cycle; no geodesy at Endeavour</td></tr>
<tr><td>Axial - Gorda Ridge</td><td>2014-11 to 2015-09 (11 months)</td><td>v6.1 only</td><td>rates and magnitudes above
a common Mc near 2.1</td><td>Axial's eruption year; 369 Axial and 165 Gorda events at M &ge; 2.15; Gorda depths
unusable</td></tr>
<tr><td>Gorda Ridge - Endeavour</td><td>2012-08 to 2015-09, minus the KEMF gap 2012-07 to 2013-05</td><td>v6.1 Gorda
against KEMF single-station times and Mw</td><td>rates, interevent times, magnitudes</td><td>no Endeavour
epicentres; different magnitude scales</td></tr>
<tr><td>Gorda - CoAxial / Northern Symmetric / Vance / Cleft</td><td>CI years 2011-12 to 2014-05 (17-23 months near
each JdF segment)</td><td>v6.1 only</td><td>counts, rates</td><td>100s of events, tier C-D, depth errors 7-15 km</td></tr>
<tr><td>Endeavour 2003-2006 - anything else</td><td>none</td><td>Weekly 2013 / Krauss v1</td><td>the 2005 swarm as a
dike-style reference</td><td>not contemporaneous with any other segment catalog</td></tr>
</tbody></table></div>
<p>So the hotspot-against-dike contrast can be made on the same years only for Axial and Endeavour, and only with the
external catalogs. Any Gorda or southern Juan de Fuca point comes from other years and from catalog v6.1.</p>""")

    # 4. prior work
    S.append("""<h2>4. Prior work, what is known, what would be new</h2>
<p>All references below were checked on Crossref on 2026-11-30 (DOIs in Section 11). "New" means not found in that
search, not proven absent.</p>
<h3>Axial Seamount (hotspot, caldera)</h3>
<ul><li>Known: the 1998, 2011 and 2015 eruptions were short intense swarms with a rift dike; the 1998 swarm migrated
about 50 km down the south rift at 0.2-0.9 m/s (Dziak &amp; Fox 1999; Wilcock et al. 2016).</li>
<li>Known: between eruptions the seismicity rate rises with inflation and eruptions come at a critical inflation level
(Dziak et al. 2012; Nooner &amp; Chadwick 2016; Chadwick et al. 2022).</li>
<li>Known: events sit on outward-dipping ring faults above the reservoir, reverse slip during deflation, peak at low
tide, and b falls as tidal stress rises (Tolstoy et al. 2002; Wilcock et al. 2016; Levy et al. 2018; Tan et al. 2019;
Scholz et al. 2019; Waldhauser et al. 2020).</li>
<li>New: no paper puts Axial's style on the same method and magnitude scale as Endeavour or Gorda.</li></ul>
<h3>Endeavour (dike-style, magma lens, hydrothermal fields)</h3>
<ul><li>Known: 1999-2005 was a multi-year diking sequence of swarms without dominant mainshocks; the 1999 swarm
migrated south at 0.3 m/s (Bohnenstiehl et al. 2004; Weekly et al. 2013). Much of the 2005 moment came from
strike-slip events triggered by a largely aseismic intrusion (Hooft et al. 2010).</li>
<li>Known: axial events lie at 1.5-3.5 km, just above the 2.1-3.3 km magma lens, and favour low tides (Wilcock et al.
2002; Van Ark et al. 2007; Wilcock 2001, 2009).</li>
<li>Known: after 2016 rates rose from late 2018 and events deepened in 2020 (Krauss et al. 2023); 2011-2016 was quiet
(Krauss et al. 2025).</li>
<li>New: the same late-cycle period measured with Axial's method and magnitude scale.</li></ul>
<h3>CoAxial, Northern Symmetric, Vance, Cleft</h3>
<ul><li>Known: CoAxial 1993 was the first dike swarm detected from the ocean (0.3 m/s, M &le; 4), fed by a local
chamber not connected to Axial (Dziak et al. 1995; Fox et al. 1995; Menke et al. 2002). Cleft's 1980s episode is known
from megaplumes and lava, not seismic records (Baker et al. 1987; Chadwick et al. 1991). Magma lenses lie at 2.0-2.7 km
(Canales et al. 2005). In SOSUS the southern Juan de Fuca is nearly aseismic between eruptions (Dziak et al. 2011).</li>
<li>New: no local OBS study of their background microseismicity was found. v6.1 holds 100s of events per segment, but
with depth errors of 7-15 km.</li></ul>
<h3>Gorda Ridge</h3>
<ul><li>Known: the 1996 northern Gorda swarm was a dike with an eruption (Fox &amp; Dziak 1998; Chadwick et al. 1998).
In SOSUS the Gorda Ridge is continuously seismic (Dziak et al. 2011). Supply falls southward and northern Gorda trends
toward ultraslow character (Davis et al. 2008). The only verified axis OBS depths are about 4-12 km for 4 events on the
slow southern Gorda Rise (Sverdrup et al. 1985).</li>
<li>New: a modern Gorda axis catalog that keeps axis and plate-interior events apart. v6.1 could become one after the
model fix.</li></ul>
<h3>Explorer</h3>
<ul><li>Known: distributed conjugate faulting around Sovanco and a sharp Nootka zone (Braunmiller &amp; Nabelek 2002;
Dziak 2006). New: the style of the Explorer axis itself from local data. v6.1 has 154 events there, 78 km from the
nearest station.</li></ul>
<h3>Where the hotspot meets the ridge</h3>
<ul><li>Known: Cobb supply is focused under Axial (an 11 km crustal root, 5-60 km<sup>3</sup> of melt) and returns to
ridge-type magmatism away from it (West et al. 2001, 2003; Arnulf et al. 2018). Supply decreases northward along the
Juan de Fuca, with thicker crust at Endeavour and Cleft (Carbotte et al. 2008).</li>
<li>Known from other ridges: swarms cluster at magmatic centres on ultraslow ridges (Schlindwein 2012); most
teleseismic swarms on the Mid-Atlantic Ridge look tectonic (Bergman &amp; Solomon 1990).</li>
<li>New: a quantitative test of whether style follows the magma-supply gradient along one ridge system with one
method. The SOSUS 20-year summary is qualitative, with a floor near M 2.4 (Dziak et al. 2011).</li></ul>""")

    # 5. observables
    pwi = pw.set_index(["catalog", "segment", "window"])
    gv = lambda cat, seg, w, col: int(pwi.loc[(cat, seg, w), col]) if (cat, seg, w) in pwi.index else 0
    S.append(f"""<h2>5. Feasible observables and usable counts</h2>
<p>Counts above candidate magnitudes in the common windows (power_counts.csv). W1 = 2016-07 to 2021-12;
W2 = 2014-11 to 2015-09. Magnitudes are each catalog's own: Axial MLDD gives ML, Krauss gives Mw from the moment,
v6.1 gives its Route A M. They are not on one scale yet: at M &ge; 1.0 in W1, Axial holds
{gv('axial_mldd','AXIAL','W1','n_M_ge_1.0'):,} events and Endeavour {gv('krauss2023_v2','ENDV','W1','n_M_ge_1.0'):,},
although their total counts are similar ({gv('axial_mldd','AXIAL','W1','n'):,} and
{gv('krauss2023_v2','ENDV','W1','n'):,}). A calibration of Axial ML against Mw is possible: {int(cal.mldd_with_wilcock_within_2s.iloc[0]):,}
MLDD events of 2015 have a Wilcock et al. (2016) event (Mw) within 2 s.</p>
<div class="tw"><table><thead><tr><th>observable</th><th>Axial</th><th>Endeavour</th><th>Gorda Ridge</th><th>other JdF</th><th>note</th></tr></thead><tbody>
<tr><td>swarm / mainshock-aftershock share</td><td>yes (MLDD; v6.1)</td><td>yes (Krauss v2)</td><td>v6.1, Mc ~2: about
500 events/half-ridge &ge; M 2</td><td>counts too small</td><td>Q1 already reported v6.1 shares for Axial, Gorda Ridge and
the JdF ridge: not blind there</td></tr>
<tr><td>swarm migration speed and direction</td><td>yes (relative errors tens of m)</td><td>km-scale only (erh 0.8
km)</td><td>only > 10 km migrations (h errors 3-5 km)</td><td>no</td><td>needs a precision-matched control; few
intrusions expected in W1</td></tr>
<tr><td>depth vs magma lens / brittle layer</td><td>yes (datum to check)</td><td>free-depth half only (54 % fixed)</td>
<td>no, until the model fix</td><td>no</td><td>v6.1 Axial depths have a known shallow-S trade-off (README)</td></tr>
<tr><td>b-value</td><td>yes</td><td>yes</td><td>v6.1 only</td><td>no</td><td>needs one magnitude scale</td></tr>
<tr><td>tidal sensitivity</td><td>yes (known)</td><td>yes (known for 1990s-2000s)</td><td>weak (3 years, ~10<sup>3</sup>
events)</td><td>no</td><td>D-B115 dropped the tidal stress meter</td></tr>
<tr><td>moment release per km and year</td><td>yes</td><td>yes</td><td>v6.1, M &ge; 2</td><td>v6.1, M &ge; 2</td><td>needs
one scale; large events dominate</td></tr>
<tr><td>interevent structure</td><td>yes</td><td>yes (also KEMF 2011-2017)</td><td>v6.1</td><td>weak</td><td>completeness
changes with rate</td></tr>
<tr><td>relation to inflation</td><td>yes (geodesy public, not downloaded)</td><td>no geodesy</td><td>no</td><td>no</td>
<td>Axial only: known (Chadwick et al. 2022)</td></tr>
</tbody></table></div>""")
    S.append(table(pw[pw.window.isin(["W1", "W2"]) & (pw.n > 0)],
                   ["catalog", "segment", "window", "n", "n_M_ge_0.5", "n_M_ge_1.0", "n_M_ge_1.5", "n_M_ge_2.0",
                    "n_M_ge_2.15"]))

    # 6? hypotheses
    S.append("""<h2>6. Candidate hypotheses and what would tell them apart</h2>
<div class="tw"><table><thead><tr><th>observable</th><th>hotspot-fed caldera (Axial)</th><th>dike-fed segment
(Endeavour)</th><th>magma-starved ridge (Gorda)</th></tr></thead><tbody>
<tr><td>swarm share above a rate-matched null</td><td>high: stationary bursts on ring faults, no dominant event</td>
<td>lower between intrusions (faulting with mainshocks); high during intrusions</td><td>lowest; more
mainshock-aftershock</td></tr>
<tr><td>migration</td><td>little outside eruptions; radial or ring-confined</td><td>along-axis migration at 0.3-1 m/s
during intrusions</td><td>rare dikes (1996); mostly stationary faulting</td></tr>
<tr><td>depth</td><td>above the reservoir roof (about 1-2 km)</td><td>above the lens (2.1-3.3 km) plus flank swarms</td>
<td>deeper brittle layer (slower spreading)</td></tr>
<tr><td>b-value</td><td>high, falling with stress (tides)</td><td>intermediate</td><td>lower</td></tr>
<tr><td>tidal sensitivity</td><td>strong (compliant chamber)</td><td>moderate</td><td>weak</td></tr>
<tr><td>rate vs loading</td><td>tracks inflation rate</td><td>episodic, cycle-dependent</td><td>steadier, tectonic</td></tr>
</tbody></table></div>
<p>These are predictions from the literature above, not results. Two cautions. A two-segment contrast cannot separate
the hotspot from other differences between Axial and Endeavour (lens depth, hydrothermal activity, network, cycle
phase). And the Gorda column is already partly seen: Q1 reported Gorda Ridge swarm share 20.3 % and b 1.41 against
Axial 29.2 % and 0.80 in v6.1, so a v6.1 Axial-Gorda contrast is not a test.</p>""")

    # 7. depth diagnosis
    S.append("<h2>7. Gorda Ridge axis depths: diagnosis</h2>")
    S.append(f"""<p>The Gorda gate (ED7) found Gorda Ridge axis bins (plate age 0.05-0.13 Myr) with D90 of 9.9, 10.1,
13.6 and 28.0 km below the seafloor, against 2.0-2.3 km at Axial. A ridge axis cannot have its base of seismicity
there. The bins hold the {n_e} Gorda Ridge events of Q2's depth-reliable set E (tier A-B, sig_z &le; 3 km, depth
quality ok, not floor-limited, not far-only). By the usual indicators they look well located: median
{med('nphs'):.0f} phases, gap {med('gap'):.0f} degrees, nearest station {med('dist_min'):.1f} km, sig_z
{med('sig_z'):.1f} km. Their median depth is {med('z_catalog'):.1f} km below sea level, about
{med('z_catalog') - sfmed:.1f} km below the seafloor.</p>""")
    S.append("<h3>7.1 What it is not</h3><ul>")
    S.append(f"""<li><b>Not a datum or station-elevation error.</b> The station depths NonLinLoc used match the station
list (median difference {stz.diff_km.median()*1000:.0f} m, largest {stz.diff_km.abs().max():.2f} km over {len(stz)}
stations). Depths are below sea level, as documented, and Axial events with the same treatment sit 1.8 km below the
seafloor.</li>
<li><b>Not the station terms.</b> The first pass without any station term (it0) already puts them at
{med('z_it0_no_terms'):.1f} km; the final SSST pass gives {med('z_it2_ssst'):.1f} km and the catalog
{med('z_catalog'):.1f} km. The static terms of the nearest OBS are small (G36D.7D P +0.04 s, S +0.14 s).</li>
<li><b>Not the S picks.</b> On the v6.1 travel-time grids, a fixed-depth scan with P picks only gives
{zsv.loc['Ponly','zbest_bsl_median']:.0f} km; without the S pick of the nearest station
{zsv.loc['noS_near','zbest_bsl_median']:.0f} km; with a common S delay of 0.6 s added to every S pick
{zsv.loc['dS0.6','zbest_bsl_median']:.0f} km. The S-P time at the nearest OBS (median {sp.sp_s.median():.2f} s at
{sp.epi.median():.1f} km) fits the deep position in this model.</li>
<li><b>Not the coherence stage or an old version.</b> {int((passes.loc_pass=='coherence').sum())} of the {n_e} come from
the coherence relocation, the rest from the SSST pass; both are deep. The v4 depths are not an independent check
(D-B057: v4 depths not publishable).</li></ul>""")
    S.append("<h3>7.2 What it is</h3>")
    S.append(f"""<p><b>One near station, every other station far.</b> Each event has one OBS within about 5 km (G36D.7D
for the northern cluster, G21B.7D or G21D.7D for the southern one); the next station is {jk.d_km_median.iloc[1]:.0f}
km away on median, the rest 50-150 km. Removing the nearest station moves the median best depth from
{zsv.loc['all','zbest_bsl_median']:.0f} to {jk.zbest_median.iloc[0]:.0f} km; removing any other single station
changes it by 1-2 km. With the far stations alone (beyond 30 km) the best depth is
{zsv.loc['far30','zbest_bsl_median']:.0f} km and the misfit curve is flat (+{zsv.loc['far30','dmisfit_plus5km']:.2f} s
over 5 km): depth trades with origin time. With only the stations within 30 km (the 8 events that have enough of
them) it is {zsv.loc['near30','zbest_bsf_median']:.1f} km below the seafloor. The near and far data disagree. A truly deep
source would satisfy both; an error in the model along the long paths produces exactly this split.</p>
<p><b>The far arrivals come early.</b> Forcing the events to 3 km below the seafloor, the median residuals (observed
minus predicted) are late at the near stations (P {rr('P','(0, 10]'):+.2f} s, S {rr('S','(0, 10]'):+.2f} s within 10
km) and early far away (P {rr('P','(70, 100]'):+.2f} s, S {rr('S','(70, 100]'):+.2f} s at 70-100 km; S
{rr('S','(100, 150]'):+.2f} s at 100-150 km). A source at depth removes that trend.</p>
<p><b>The model is slow below 9 km.</b> Under the Gorda region (40.3-43.5 N, 128.6-124.8 W) the v0.4.2 velocities at
9-34 km are those of the starting model: the median of Vp minus Vp_start is {m.loc[12,'Vp_minus_start']:.3f} km/s at
every depth; about two-thirds of the nodes changed by less than 0.05 km/s and the 90th percentile of the change is
0.16-0.23 km/s, far less than the 0.5-0.8 km/s gap to an oceanic mantle (ray coverage is low there: median DWS 0.2-13). That starting model (D-B005) converts the CRESCENT Gen0 shear
velocity to Vp with the crustal relation of Brocher (2005), and the smooth Vs has no oceanic Moho. Median Vp is
{m.loc[9,'Vp']:.2f} km/s at 9 km, {m.loc[12,'Vp']:.2f} at 12, {m.loc[15,'Vp']:.2f} at 15, {m.loc[18,'Vp']:.2f} at 18
and {m.loc[21,'Vp']:.2f} km/s at 21 km below sea level; Brocher's relation applied to the starting Vs reproduces these
values within 0.15 km/s. CRUST1.0 (Laske et al. 2013) puts the Gorda plate Moho at 9.6 km below sea level with
7.85 km/s beneath it. Rays to the far stations travel mostly in that layer.</p>
<p><b>Swapping the mantle alone moves the events up.</b> The same OBS picks were relocated in 1-D models (a
fixed-depth scan with the epicentre free, ridge_depth_1d.py). The 1-D column of v0.4.2 at the southern cluster puts it
{o.loc[('S','v042col'),'zbest_bsf_median']:.1f} km below the seafloor (catalog {o.loc[('S','v042col'),'zcat_bsf_median']:.1f}
km). Replacing only the velocities below 6.5 km under the seafloor by 7.9 km/s (Vs 4.45 km/s) gives
{o.loc[('S','v042col_mantle79'),'zbest_bsf_median']:.1f} km. A generic oceanic profile (low-velocity layer 2A, 6 km
crust, 7.9 km/s mantle) gives {o.loc[('S','ocean'),'zbest_bsf_median']:.1f} km, and the same profile with a 7.4 km/s
mantle {o.loc[('S','ocean_slowmantle'),'zbest_bsf_median']:.1f} km. The median misfit hardly changes
({o.loc[('S','v042col'),'misfit_median_s']:.2f} s against {o.loc[('S','v042col_mantle79'),'misfit_median_s']:.2f} s).
The northern cluster behaves the same way ({o.loc[('N','v042col'),'zbest_bsf_median']:.1f},
{o.loc[('N','v042col_mantle79'),'zbest_bsf_median']:.1f}, {o.loc[('N','ocean'),'zbest_bsf_median']:.1f} and
{o.loc[('N','ocean_slowmantle'),'zbest_bsf_median']:.1f} km), although its 1-D column does not reproduce the catalog
depth ({o.loc[('N','v042col'),'zcat_bsf_median']:.1f} km): the 3-D paths matter there. The data cannot choose between
these depths; the assumed mantle velocity does.</p>""")
    S.append(img("f4_depth_scans.png", "Figure 3. Gorda Ridge axis events of Q2 set E, relocated on the v6.1 NonLinLoc "
                 "travel-time grids (no station terms). a, median misfit above each event's minimum against fixed depth, "
                 "for pick-set variants (all picks, P only, picks beyond 30 km, within 30 km, without the nearest S). "
                 "b, median residual against distance at the best depth (blue) and forced to 3 km below the seafloor "
                 "(orange); solid P, dashed S. c, best depth when one station is removed, by distance rank (0 = nearest); "
                 "median and 10-90 %."))
    S.append(img("f5_model_1d.png", "Figure 4. a, model v0.4.2 under the Gorda region (median of the nodes): Vp, the "
                 "starting Vp, Brocher (2005) Vp computed from the starting Vs, and the CRUST1.0 Gorda plate cell. "
                 "b, best depth of the same OBS picks in five 1-D models (median and 10-90 %), northern and southern "
                 "clusters; dotted lines: catalog medians."))
    seg_tab = segs.copy()
    S.append("""<h3>7.3 The same signature far from stations</h3>
<p>On every ridge segment the v6.1 depth grows with the distance to the nearest station (Figure 5). Ridge-axis
seismicity lies within about 4 km of the seafloor in every verified local study (Section 4); the deep values appear
only where the nearest station is far.</p>""")
    S.append(img("f3_depth_vs_station.png", "Figure 5. v6.1 ridge-axis events (segments of the v6.1 segment rule; all "
                 "tiers): median and 10-90 % of the depth below the seafloor by distance to the nearest station with a "
                 "pick. Grey band: the range of published ridge-axis depths."))
    S.append(table(seg_tab, rename={"seg": "segment", "dmin_bin": "nearest station (km)"}))
    S.append(f"""<p>At Axial the test can be made within one segment: events with no pick beyond 20 km sit at
{ax_far.depth_bsf_median.iloc[0]:.1f} km below the seafloor (median, {int(ax_far.n.iloc[0]):,} events); events whose
solution uses more than two picks beyond 20 km sit at {ax_far.depth_bsf_median.iloc[2]:.1f} and
{ax_far.depth_bsf_median.iloc[3]:.1f} km ({int(ax_far.n.iloc[2])} and {int(ax_far.n.iloc[3])} events). Those are
mostly the larger and poorer (tier D) events, so this is a correlation, not a controlled test.</p>""")
    S.append("<h3>7.4 Independent depths</h3>")
    S.append(table(indep) + """<p>Niksejel &amp; Zhang (2026) and Gong (2025) hold almost no events on the Gorda Ridge
axis, so no paired check is possible there. The only published OBS axis depths for Gorda are the 4 events of Sverdrup
et al. (1985), at about 4-12 km on the slow southern Gorda Rise.</p>""")
    S.append(f"""<div class="warn"><b>Flag: the Gorda plate interior (Q2, Gorda gate).</b> The same mantle swap was run
on the {int(g.loc['v042col','n'])} Gorda plate events of Q2 set E. The v0.4.2 column puts them at
{g.loc['v042col','zbest_bsl_median']:.1f} km below sea level (catalog {g.loc['v042col','zcat_bsl_median']:.1f} km);
with a 7.9 km/s mantle at {g.loc['v042col_mantle79','zbest_bsl_median']:.1f} km; with the oceanic profile at
{g.loc['ocean','zbest_bsl_median']:.1f} km; with a 7.4 km/s mantle at {g.loc['ocean_slowmantle','zbest_bsl_median']:.1f}
km. The misfit is the same ({g.loc['v042col','misfit_median_s']:.3f} s against
{g.loc['v042col_mantle79','misfit_median_s']:.3f} s). So the v6.1 depths of these events are set by the mantle
velocity as much as by the data. One fact points the other way and keeps this open: Niksejel &amp; Zhang's depths agree
with ours in the Gorda plate (paired offset +0.1 km in the gate), with a velocity model that is not documented. One
points the same way: the gate's ComCat centroid depths are about 23 km shallower than ours for M &ge; 4. This is a 1-D sensitivity test, not a
relocation; it should be repeated in a corrected 3-D model before the Q2 depth claim is used.</div>""")
    S.append(f"""<h3>7.5 Root cause, fix, and what is still open</h3>
<p><b>Root cause.</b> The depths of the Gorda Ridge axis events are determined by the velocity model, not by the picks.
Their station geometry (one OBS within about 5 km, the others 35-150 km away) leaves depth free to trade with the
travel time along the long paths and with origin time. Model v0.4.2 keeps its starting model under the Gorda region, a
crustal Vp(Vs) conversion of a smooth shear-velocity model with no oceanic Moho and a mantle 0.5-0.8 km/s too slow at
9-20 km. Far arrivals therefore come earlier than predicted for a shallow source, and the locator moves the source down
to fit them. The formal sig_z (about 2 km) does not include this model error, so the events pass the set-E cuts.</p>
<p><b>Fix.</b> (1) In the model: where the tomography does not resolve the oceanic plates, replace the starting model by
an oceanic crust and uppermost mantle (Moho about 6-7 km below the seafloor, Vp near 7.8-8.0 km/s and a mantle
Vp/Vs near 1.75-1.8 below it, from CRUST1.0 or published refraction lines), and do not apply Brocher's crustal relation
below the Moho; under the ridge axes, add a low-velocity upper crust. Then rebuild the travel-time grids and relocate
(a v6.2 item; the chain is the v6.1 one). (2) In the depth-quality rules: add a station-jackknife criterion (depth range
when the nearest station is dropped) and a near/far consistency check, so that events whose depth hangs on one station
leave the depth-reliable sets. (3) Re-run the gate's depth units, Q2 and ED7 on the relocated catalog. No event is
moved by hand at any step.</p>
<p><b>Still open.</b> How far up the axis events go in a corrected 3-D model: the 1-D swaps put them at about 1.4-4.3
km below the seafloor, which matches the published range, but 1-D models do not reproduce the northern cluster's 3-D
depth. What would settle it: the relocation in the corrected model with the same scans and jackknife, a check that
the corrected model fits the far arrivals better (residual trend with distance gone), and a known-answer test at
Axial or Endeavour with the near stations removed.</p>""")

    # 8. recommendation
    S.append(f"""<h2>8. Recommendation and cost</h2>
<ol><li><b>Fix the depths first</b> (PI decision, v6.2 backlog). Cost: model edit and checks about half a day; grid
rebuild and relocation about 6-8 h of compute on the v6.1 chain; acceptance and the re-run of Q2 / gate depth units about
a day. Benefit: every offshore depth far from stations, including the Gorda plate claim.</li>
<li><b>Style comparison: Axial against Endeavour on the external catalogs</b>, 2016-07 to 2021-12, one method (Q1's
clustering, frozen), one magnitude scale (Axial ML calibrated to Mw on the 2015 overlap), with a rate-matched null.
Draft rules: RULES_draft.md (not registered). Cost: about 2-3 days (calibration half a day, clustering and nulls a day,
controls and report a day). Expected yield: a quantitative, same-years contrast of a hotspot caldera and a dike-fed
segment, which the literature does not have; power is modest at Axial (hundreds to a few thousand events above a common
Mw near 1), so differences under about 8 percentage points in swarm share may stay unresolved.</li>
<li><b>Gorda Ridge and the other Juan de Fuca segments</b> as descriptive points only, from v6.1, labelled as already
seen (Q1). They become a real third member only with the corrected depths and a common Mc near 2.</li>
<li><b>Journal.</b> On its own this is a Science Advances or JGR-type comparison. A Nature Geoscience claim would need a
mechanism-level result that survives the controls, which the scoping gives no reason to expect.</li></ol>""")

    # 9. logged
    S.append("""<h2>9. Style outcomes seen during scoping (log)</h2>
<ul><li>Read in the Q1 report, as instructed: swarm shares (Axial 29.2 %, JdF ridge 18.3 %, Gorda Ridge 20.3 %), b
(Axial 0.80, Gorda Ridge and JdF ridge 1.41), the magnitude-shuffle and time-shuffle results per segment.</li>
<li>Seen while diagnosing depths (allowed, not a style test): median depths below the seafloor per ridge segment and
per nearest-station distance (Section 7.3).</li>
<li>Not computed: clustering, family typing, migration, b, tides or moment on any catalog for this study. The external
catalogs were read for counts, time spans, magnitude ranges, Mc from counts, depth medians and fixed-depth shares
only.</li></ul>""")

    # 10. provenance
    prov = pd.read_csv(R.EXT / "PROVENANCE.csv")
    prov = prov[prov.citation.astype(str).str.contains("ridge-styles", na=False)]
    S.append("<h2>10. External data downloaded for this study</h2>")
    S.append(table(prov, ["dataset", "doi", "url", "licence", "download_date", "file", "md5"], max_rows=60))
    S.append("""<p>MGDS datasets are CC BY-NC-SA 3.0 US (non-commercial, share-alike); derived products inherit that
licence. The LDEO Axial catalogs state no licence. Files are untrusted data: read as text by ridge_external.py under
python -I, nothing executed.</p>""")

    # 11. references
    S.append("""<h2>11. References (Crossref checked 2026-11-30)</h2><ul>
<li>Arnulf et al. 2014, Geology 42, 655-658, doi:10.1130/G35629.1</li>
<li>Arnulf et al. 2018, JGR 123, 4618, doi:10.1029/2017JB015131</li>
<li>Baker et al. 1987, Nature 329, 149, doi:10.1038/329149a0</li>
<li>Barclay &amp; Wilcock 2004, G3 5(1), doi:10.1029/2003GC000604</li>
<li>Bergman &amp; Solomon 1990, JGR 95, 4943, doi:10.1029/JB095iB04p04943</li>
<li>Bohnenstiehl et al. 2004, G3 5(9), doi:10.1029/2004GC000735</li>
<li>Braunmiller &amp; Nabelek 2002, JGR 107(B10), doi:10.1029/2001JB000220</li>
<li>Brocher 2005, BSSA 95(6), 2081-2092, doi:10.1785/0120050077</li>
<li>Canales et al. 2005, JGR 110(B12), doi:10.1029/2005JB003630</li>
<li>Carbotte et al. 2006, Geology 34, 209, doi:10.1130/G21969.1; Carbotte et al. 2008, G3 9(8), doi:10.1029/2007GC001922</li>
<li>Chadwick et al. 1991, Nature 350, 416, doi:10.1038/350416a0; Chadwick et al. 1998, DSR II 45, 2547, doi:10.1016/S0967-0645(98)00083-6</li>
<li>Chadwick et al. 2012, Nat. Geosci. 5, 474, doi:10.1038/ngeo1464; Chadwick et al. 2022, G3 23, e2021GC010153, doi:10.1029/2021GC010153</li>
<li>Davis et al. 2008, G3 9(4), doi:10.1029/2007GC001775</li>
<li>Dziak, Fox &amp; Schreiner 1995, GRL 22, 135, doi:10.1029/94GL01857; Dziak &amp; Fox 1999, GRL 26, 3429, doi:10.1029/1999GL002332</li>
<li>Dziak 2006, Geology 34, 213, doi:10.1130/G22164.1; Dziak, Hammond &amp; Fox 2011, Oceanography 24(3), 280, doi:10.5670/oceanog.2011.79</li>
<li>Dziak et al. 2012, Nat. Geosci. 5, 478, doi:10.1038/ngeo1490</li>
<li>Fox et al. 1995, GRL 22, 131, doi:10.1029/94GL02059; Fox &amp; Dziak 1998, DSR II 45, 2513, doi:10.1016/S0967-0645(98)00081-2</li>
<li>Hooft et al. 2010, G3 11(12), doi:10.1029/2010GC003264</li>
<li>Krauss et al. 2023, JGR 128, e2022JB025662, doi:10.1029/2022JB025662; data doi:10.26022/IEDA/330498</li>
<li>Krauss et al. 2025, SRL 97(1), 369-382, doi:10.1785/0220240427; data doi:10.60521/331527</li>
<li>Levy et al. 2018, Geology 46, 447, doi:10.1130/G39978.1</li>
<li>Menke, West &amp; Tolstoy 2002, Geology 30, 359, doi:10.1130/0091-7613(2002)030&lt;0359:SCMCBT&gt;2.0.CO;2</li>
<li>Nooner &amp; Chadwick 2016, Science 354, 1399, doi:10.1126/science.aah4666</li>
<li>Schlindwein 2012, GJI 190, 442, doi:10.1111/j.1365-246X.2012.05502.x</li>
<li>Scholz, Tan &amp; Albino 2019, Nat. Commun. 10, 2526, doi:10.1038/s41467-019-10605-2</li>
<li>Sverdrup, Macdonald &amp; Prothero 1985, Mar. Geophys. Res. 7, 439, doi:10.1007/BF00368949</li>
<li>Tan et al. 2019, EPSL 512, 39, doi:10.1016/j.epsl.2019.01.047</li>
<li>Tolstoy et al. 2002, Geology 30, 503, doi:10.1130/0091-7613(2002)030&lt;0503:BOTSTC&gt;2.0.CO;2</li>
<li>Van Ark et al. 2007, JGR 112(B2), doi:10.1029/2005JB004210</li>
<li>Waldhauser et al. 2020, JGR 125, e2019JB018796, doi:10.1029/2019JB018796</li>
<li>Wang et al. 2024, SRL 95, 2651-2662, doi:10.1785/0220240086</li>
<li>Weekly et al. 2013, G3 14, 1375, doi:10.1002/ggge.20105; data doi:10.1594/IEDA/321736</li>
<li>West et al. 2001, Nature 413, 833, doi:10.1038/35101581; West, Menke &amp; Tolstoy 2003, GRL 30(14), doi:10.1029/2003GL017104</li>
<li>Wilcock 2001, GRL 28, 3999, doi:10.1029/2001GL013370; Wilcock 2009, GJI 179, 1055, doi:10.1111/j.1365-246X.2009.04319.x</li>
<li>Wilcock, Archer &amp; Purdy 2002, JGR 107(B12), doi:10.1029/2001JB000505</li>
<li>Wilcock et al. 2016, Science 354, 1395, doi:10.1126/science.aah5563; data doi:10.1594/IEDA/323843</li>
</ul>
<p>Not verified (not used for any statement): CRESCENT Gen0 (named from D-B005 only); CRUST1.0 has no journal paper
(Laske et al. 2013, EGU abstract); spreading rates of about 55 mm/yr; the ESSOAr preprints of the 2026-11-21 note.</p>""")

    S.append(f"""<h2>12. Files</h2><ul>
<li>Code: workflow/11_paper_plan/ridge_common.py, ridge_external.py, ridge_coverage.py, ridge_power_counts.py,
ridge_depth_diag.py, ridge_depth_parse.py, ridge_depth_zscan.py, ridge_depth_1d.py, ridge_tt1d.py, ridge_figures.py,
ridge_report.py.</li>
<li>Tables: {html.escape(str(T))} (coverage_*, power_*, depth_*).</li>
<li>Draft rules: {html.escape(str(R.OUT / 'RULES_draft.md'))} and data/paper_plan/ridge_styles/RULES_draft.md on the
branch.</li></ul>""")

    body = "\n".join(S)
    out = R.OUT / "scoping.html"
    out.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Ridge style scoping</title>
<style>{CSS}</style></head><body><main>{body}</main></body></html>""")
    print("wrote", out, out.stat().st_size)


if __name__ == "__main__":
    main()
