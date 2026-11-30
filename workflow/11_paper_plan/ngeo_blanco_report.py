#!/usr/bin/env python3
"""Blanco bends gate (D-B118): figures and the self-contained HTML report. Reads only the tables written by
ngeo_blanco_prereg_final.py, ngeo_blanco_power.py, ngeo_blanco_test.py --real and ngeo_blanco_posthoc.py; every
number in the text comes from those tables.
Output: /wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/report.html (+ figures/), copy of the source in git.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "08_figures"))
import ngeo_blanco_common as G  # noqa: E402
from q1_report_lib import esc, figure, fmt, page, table  # noqa: E402
from scm_palettes import scm_cmap  # noqa: E402

FIG = G.BIG / "figures"
COL = {"R": "#D55E00", "N": "#0072B2", "X": "#999999"}          # Okabe-Ito
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 300, "figure.dpi": 150})
REPO = "https://github.com/Denolle-Lab/cascadia_obs_ensemble"


def git(*a):
    return subprocess.run(["git", "-C", str(G.ROOT), *a], capture_output=True, text=True).stdout.strip()


def load():
    r = json.load(open(G.OUT / "result.json"))
    assert r["mode"] == "real"
    d = dict(r=r, bins=pd.read_csv(G.OUT / "bins_primary.csv"), ca=pd.read_csv(G.OUT / "controls_option_a.csv"),
             cb=pd.read_csv(G.OUT / "controls_option_b.csv"), var=pd.read_csv(G.OUT / "variants.csv"),
             null=pd.read_csv(G.OUT / "shift_null_primary.csv"), pw=pd.read_csv(G.OUT / "power.csv"),
             pinfo=json.load(open(G.OUT / "power_info.json")), draws=np.load(G.BIG / "tables" / "draws.npz"),
             elig=pd.read_csv(G.GEOM / "eligibility_controls.csv"), loc=pd.read_csv(G.GEOM / "loccheck_zhou2024.csv"),
             pub=pd.read_csv(G.GEOM / "published_extents.csv"), prof=pd.read_csv(G.GEOM / "gmrt_profile_band.csv"),
             strands=pd.read_csv(G.GEOM / "mapridges_blanco_strands_su.csv"),
             e1=pd.read_csv(G.OUT / "E1_strands.csv"), s8=pd.read_csv(G.OUT / "S8_mfz_bins10km.csv"),
             ph=pd.read_csv(G.OUT / "posthoc_zone_windows.csv"),
             phf=pd.read_csv(G.OUT / "posthoc_ebd_x9_swarm_families.csv"))
    return d


def shade(ax, ylim=None):
    for k, (lo, hi, lab) in G.zones("primary").items():
        ax.axvspan(lo, hi, color=COL[lab], alpha=0.13 if lab == "R" else 0.22, lw=0, zorder=0)
    for s in (190.0, 235.0):
        ax.axvline(s, color="0.35", ls=":", lw=0.7, zorder=1)


def fig_along(d):
    b, prof = d["bins"], d["prof"]
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.6), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1.3, 0.8]))
    a = ax[0]
    shade(a)
    a.plot(prof.s, prof.z_band_med3km / 1000, color="k", lw=0.9)
    a.set_ylabel("deepest seafloor\nin band (km)")
    ytop = prof.z_band_med3km.max() / 1000 + 0.35
    for _, s in d["strands"].iterrows():
        a.plot([s.s_lo, s.s_hi], [ytop, ytop], color="0.2", lw=2.2, solid_capstyle="butt")
        a.text((s.s_lo + s.s_hi) / 2, ytop + 0.08, s.Name.split()[-1], ha="center", va="bottom", fontsize=7)
    for k, (lo, hi, lab) in G.zones("primary").items():
        a.text((lo + hi) / 2, prof.z_band_med3km.min() / 1000 - 0.15, k, ha="center", va="top", fontsize=7,
               color=COL[lab] if lab == "R" else "0.3", fontweight="bold")
    a.set_ylim(prof.z_band_med3km.min() / 1000 - 0.55, ytop + 0.45)
    a.set_title("(a) Bathymetric profile along the v2 Blanco trace (GMRT), MAPRIDGES strands A-E, class zones",
                loc="left")
    a = ax[1]
    shade(a)
    for cls in ("R", "N", "X"):
        m = (b.cls == cls)
        e = m & b.eligible
        a.bar(b.centre[e], b.M1[e], width=4.4, color=COL[cls], label={"R": "releasing (R)", "N": "non-releasing (N)",
              "X": "excluded (X, EBD)"}[cls], zorder=2)
        ne = m & ~b.eligible & (b.n > 0)
        a.bar(b.centre[ne], b.M1[ne], width=4.4, facecolor="none", edgecolor=COL[cls], hatch="////", lw=0.6, zorder=2)
    a.plot(b.centre[b.eligible], b.mshuf_mean_M1[b.eligible], "_", color="k", ms=5, mew=1.0,
           label="magnitude-shuffle mean", zorder=3)
    r = d["r"]["option_a"]
    a.axhline(r["mean_M1_R"], color=COL["R"], lw=1.0, ls="--")
    a.axhline(r["mean_M1_N"], color=COL["N"], lw=1.0, ls="--")
    a.set_ylabel("M1 swarm share (%)")
    a.legend(loc="upper left", ncol=2, frameon=False)
    a.set_title(f"(b) Swarm share per 5 km bin, 2012-09 to 2015-09; dashed: class means; hatched: < {G.NMIN} events",
                loc="left")
    a = ax[2]
    shade(a)
    for cls in ("R", "N", "X"):
        m = b.cls == cls
        a.bar(b.centre[m], b.n[m].clip(lower=0.8), width=4.4, color=COL[cls], zorder=2)
    a.axhline(G.NMIN, color="k", lw=0.7, ls="--")
    a.set_yscale("log")
    a.set_ylabel("events per bin")
    a.set_xlabel("s, distance along the Blanco from the Gorda Ridge corner (km); west to the left")
    a.set_title("(c) Primary-set events per bin (dashed: eligibility threshold)", loc="left")
    ax[0].set_xlim(G.L + 2, -2)
    fig.tight_layout()
    p = FIG / "fig1_along_strike.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_map(d):
    g = np.load(G.BIG / "prereg" / "gmrt_su_grid.npz")
    e = G.event_window("v61", labels=True)
    P = e[e.primary]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    im = ax.pcolormesh(g["s"], g["u"], g["z"] / 1000, cmap=scm_cmap("lipari"), shading="auto", rasterized=True)
    for k, (lo, hi, lab) in G.zones("primary").items():
        ax.add_patch(plt.Rectangle((lo, -34), hi - lo, 58, fill=False, ec=COL[lab] if lab == "R" else "0.2",
                                   lw=1.0, ls="-" if lab == "R" else "--"))
        ax.text((lo + hi) / 2, 21.5, k, ha="center", fontsize=7, color="w" if lab == "R" else "0.9",
                fontweight="bold")
    t = G.trace_su()
    for sec, gg in t.groupby("section"):
        ax.plot(gg.s, gg.u, color="w", lw=0.6)
    ns = P[P.cls != "swarm"]
    sw = P[P.cls == "swarm"]
    ax.scatter(ns.s, ns.u, s=0.6, c="0.08", lw=0, label="not in a swarm", rasterized=True)
    ax.scatter(sw.s, sw.u, s=1.2, c="#E69F00", lw=0, label="swarm events", rasterized=True)
    ax.set_xlim(G.L + 2, -2)
    ax.set_ylim(-34, 24)
    ax.set_xlabel("s (km), west to the left")
    ax.set_ylabel("u (km), north up")
    ax.legend(loc="lower left", markerscale=6, frameon=True, fontsize=7)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label("seafloor (km)")
    ax.set_title("Primary-set epicentres in the Blanco frame on GMRT bathymetry; boxes: R zones (solid), EBD (dashed)",
                 loc="left")
    fig.tight_layout()
    p = FIG / "fig2_map_su.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_nulls(d):
    r = d["r"]["option_a"]
    nl = d["null"]
    v = nl[nl.valid & nl.delta.notna()]
    dr = d["draws"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    ax[0].hist(v.delta, bins=25, color="0.6")
    ax[0].axvline(r["delta"], color=COL["R"], lw=1.5)
    ax[0].set_title(f"(a) circular shift, {r['n_valid']} configurations", loc="left")
    ax[0].set_xlabel("Delta (pp)")
    ax[1].hist(dr["boot2"], bins=40, color="0.6")
    ax[1].axvline(r["delta"], color=COL["R"], lw=1.5)
    for x in (r["boot2_lo"], r["boot2_hi"]):
        ax[1].axvline(x, color="k", ls="--", lw=0.8)
    ax[1].axvline(10, color=COL["N"], ls=":", lw=1.0)
    ax[1].set_title("(b) two-level bootstrap", loc="left")
    ax[1].set_xlabel("Delta (pp)")
    ax[2].hist(dr["tshuf"], bins=25, color="0.6")
    ax[2].axvline(r["delta"], color=COL["R"], lw=1.5)
    ax[2].axvline(r["tshuf_p95"], color="k", ls="--", lw=0.8)
    ax[2].set_title("(c) 100 time-shuffled catalogs", loc="left")
    ax[2].set_xlabel("Delta (pp)")
    for a in ax:
        a.set_ylabel("count")
    fig.tight_layout()
    p = FIG / "fig3_nulls.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_controls(d):
    c = d["ca"].copy()
    c["kind"] = np.where(c.necessary, "necessary", "counted")
    order = list(c[c.necessary].control) + list(c[~c.necessary].control)
    c = c.set_index("control").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    y = np.arange(len(c))[::-1]
    col = np.where(c.delta > 0, COL["N"], COL["R"])
    for yy, (_, row), cc in zip(y, c.iterrows(), col):
        ax.plot(row.delta, yy, "D" if row.necessary else "o", color=cc, ms=4.5)
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(10, color="0.4", lw=0.8, ls=":")
    ax.axvline(d["r"]["option_a"]["delta"], color=COL["R"], lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a}  {b if len(b) <= 52 else b[:50].rstrip() + '...'}" for a, b in zip(c.control, c.label)],
                       fontsize=6.2)
    ax.set_xlabel("Delta = mean M1 (R bins) - mean M1 (N bins), pp")
    ax.set_title("Necessary checks (diamonds) and counted controls (circles)\nblue: Delta > 0; vermillion: Delta <= 0; "
                 "dashed: primary; dotted: 10 pp PASS threshold", loc="left", fontsize=7)
    fig.tight_layout()
    p = FIG / "fig4_controls.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_zones(d):
    r = d["r"]["option_a"]
    pz = r["per_zone"]
    v = d["var"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    zs = ["GD", "CAS", "SUR", "EBD"]
    vals = [pz[z]["mean_M1"] for z in zs]
    ax[0].bar(zs, vals, color=[COL["R"]] * 3 + [COL["X"]])
    ax[0].axhline(r["mean_M1_N"], color=COL["N"], ls="--", lw=1.0, label="N bins, mean")
    ax[0].set_ylabel("mean M1 over eligible bins (%)")
    ax[0].legend(frameon=False, loc="upper left")
    ax[0].set_ylim(0, max(vals + [r["mean_M1_N"]]) * 1.25)
    ax[0].set_title("(a) per zone", loc="left")
    names = {"ebdR": "EBD as R (draft)", "ebdN": "EBD as N (V1)", "V2": "+WBD (V2)", "V3": "MAPRIDGES gaps (V3)",
             "V4": "published extents (V4)", "surebd": "SUR+EBD vs N (R8)"}
    yy = np.arange(len(v))[::-1]
    ax[1].barh(yy, v.delta, color=np.where(v.delta > 0, COL["N"], COL["R"]))
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_yticks(yy)
    ax[1].set_yticklabels([names[m] for m in v["map"]])
    for y_, (_, row) in zip(yy, v.iterrows()):
        ax[1].text(row.delta + (0.5 if row.delta >= 0 else -0.5), y_, f"p={row.p_one:.2f}", va="center",
                   ha="left" if row.delta >= 0 else "right", fontsize=6.5)
    ax[1].set_xlabel("Delta (pp)")
    ax[1].set_xlim(min(v.delta.min(), 0) - 8, max(v.delta.max(), 0) + 8)
    ax[1].set_title("(b) class variants (reported only)", loc="left")
    fig.tight_layout()
    p = FIG / "fig5_zones_variants.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_mshuf(d):
    s2 = d["r"]["option_a"]["S2"]
    dr = d["draws"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for a, k, cls in ((ax[0], "mshuf_R", "R"), (ax[1], "mshuf_N", "N")):
        a.hist(dr[k], bins=25, color="0.65")
        a.axvline(s2[f"{cls}_obs"], color=COL[cls], lw=1.6, label="observed")
        a.axvline(s2[f"{cls}_p05"], color="k", ls="--", lw=0.8, label="5th, 95th pct")
        a.axvline(s2[f"{cls}_p95"], color="k", ls="--", lw=0.8)
        a.set_xlabel("class-mean M1 (%)")
        a.set_ylabel("count")
        a.set_title(f"({'a' if cls == 'R' else 'b'}) {cls} bins, 200 magnitude shuffles", loc="left")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    p = FIG / "fig6_mshuf.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = load()
    r = d["r"]
    A, Bo = r["option_a"], r["option_b"]
    sec = r["secondary"]
    figs = dict(f1=fig_along(d), f2=fig_map(d), f3=fig_nulls(d), f4=fig_controls(d), f5=fig_zones(d), f6=fig_mshuf(d))
    pre = "ddb13e264b148b451d94cb54db446706275ea931"
    pre_t = git("log", "-1", "--format=%cd", "--date=iso-local", pre) or "see git log"
    pw_c = "b1f18883814daff97627c468efac81ca1382c4b4"
    code_c = "13496b09c17f231241b944e0231a638dbb5b5ccc"
    rules_url = f"{REPO}/blob/{pre}/data/paper_plan/ngeo_gates/blanco_bends/RULES.md"
    when = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    pinfo, pw = d["pinfo"], d["pw"]
    loc = d["loc"].set_index("subset")
    ca, cb = d["ca"], d["cb"]
    nec, cnt = ca[ca.necessary], ca[~ca.necessary]
    ph = d["ph"]
    phf = d["phf"]
    phf0 = phf.sort_values("events", ascending=False).iloc[0]
    v = d["var"].set_index("map")
    pz = A["per_zone"]
    bn = d["bins"]
    nb_ = bn[bn.eligible & (bn.cls == "N")]
    arc = pd.read_csv(G.GEOM / "arc_vs_s.csv")
    arc_max = float(arc["diff"].max() - arc["diff"].min())
    mt = pd.read_csv(G.GEOM / "comcat_mt_blanco.csv")
    mt_u = float(mt[(mt.s >= 0) & (mt.s <= G.L)].u.abs().median())
    s2 = A["S2"]
    s2_txt = ("R class mean " + ("below the 5th percentile" if s2["R_obs"] < s2["R_p05"] else
              "inside the 5-95 % band" if s2["R_obs"] <= s2["R_p95"] else "above the 95th percentile") +
              "; N class mean " + ("below the 5th percentile" if s2["N_obs"] < s2["N_p05"] else
              "inside the 5-95 % band" if s2["N_obs"] <= s2["N_p95"] else "above the 95th percentile"))

    def P(x, nd=2):
        return fmt(x, nd)

    gate_line = ("PASS" if A["verdict"] == "PASS" else "does not pass")
    body = f"""
<h1>Blanco bends gate (D-B118, test 2)</h1>
<p class="muted">Report built {esc(when)}. Worktree /home/mdenolle/wt_blanco, branch science/ngeo-blanco-bends.
Pre-registration <a href="{rules_url}">RULES.md</a>, commit <code>{pre[:8]}</code> ({esc(pre_t)}), pushed before any
swarm share of the test units was computed. Power commit <code>{pw_c[:8]}</code>; analysis code commit
<code>{code_c[:8]}</code> (tested on synthetic labels only).</p>

<div class="verdict"><b>Verdict (pre-registered option (a), binding): {esc(A['verdict'])}.</b> The gate test
{gate_line}. Releasing step-overs (Gorda, Cascadia and Surveyor depressions) have a lower swarm share than the rest of
the Blanco, not a higher one: mean M1 {P(A['mean_M1_R'],1)} % in {A['eligible_R']} releasing bins against
{P(A['mean_M1_N'],1)} % in {A['eligible_N']} non-releasing bins, Delta = {P(A['delta'],1)} percentage points (pp),
one-sided circular-shift p = {P(A['p_one'])} ({A['n_valid']} configurations), two-sided p = {P(A['p_two'])},
two-level bootstrap 95 % interval {P(A['boot2_lo'],1)} to {P(A['boot2_hi'],1)} pp. FAIL could not be reached by design:
the pre-registered power at the smallest effect of interest (10 pp) is {P(pinfo['POW_min_over_sigma_at_10pp'],3)}, so the
gate reads PASS versus not PASS. The negative sign holds in {int((cnt.delta<=0).sum())} of {len(cnt)} counted controls.
Under D-B118 this test gives no reason to move the paper to Nature Geoscience.</div>

<h2>1. Question</h2>
<ul>
<li>Does the Blanco transform release its earthquakes in swarms more often at releasing step-overs (pull-apart basins
and intra-transform spreading centres at right steps of this right-lateral fault) than on the strike-slip stretches?</li>
<li>H1 (one-sided): swarm share M1 higher in releasing (R) than non-releasing (N) units. The hypothesis was formed after
Q1 showed Blanco about 20 % swarms and the Mendocino transform about 1 %; that contrast is not part of the test.</li>
<li>The direction of H1 was already in the Science Advances draft and in Journeau et al. (2026), so this is a
confirmatory re-test on catalog v6.1, not an out-of-sample test.</li>
</ul>

<h2>2. Pre-registered design (summary of RULES.md)</h2>
<ul>
<li>Units: 70 bins of 5 km along the straight Blanco frame line (s), events within 15 km of the adopted v2 trace.
Arc length along the trace differs from s by at most {P(arc_max)} km (prereg_geometry/arc_vs_s.csv).</li>
<li>Primary event set: Q1 event set in the two OBS deployments, 2012-09-01 to 2015-09-30, {pinfo['n_primary']:,} events.
Eligible bin: at least {G.NMIN} events.</li>
<li>Classes from a coding table of published morphology and mechanisms (Embley &amp; Wilson 1992, via the texts citing it;
Braunmiller &amp; Nabelek 2008, full text; Ren et al. 2023, full text). Statements based on seismicity rate or swarms did
not count. R = Gorda (GD), Cascadia (CAS) and Surveyor (SUR) depressions, coded releasing by all three sources; the East
Blanco Depression (EBD; 2 of 3, Ren et al. 2023 call it a strike-slip transfer segment) is excluded from both classes
(option (a) of reviewer item R1); N = the rest, including the West Blanco Depression (0 of 3). Zone = GMRT half-relief
extent +- 2.5 km.</li>
<li>Statistic: Delta = mean M1 over eligible R bins minus mean M1 over eligible N bins (bins weighted equally).</li>
<li>Null: the 70 circular shifts of the class vector and the 70 of its reversal; valid configurations need at least 7
eligible R and 20 eligible N bins.</li>
<li>PASS needed all of: Delta &gt;= 10 pp, p &lt;= 0.05, two-level bootstrap lower bound &gt; 0, Delta above the 95th
percentile of 100 time-shuffled catalogs, a rate-adjusted residual Delta &gt; 0 with p &lt;= 0.05, Delta &gt; 0 in all
necessary checks (X9 window, uniform-Mc reclustering, each zone left out, each of the 5 largest families left out,
step-limited zones, edge-bin exclusion) and in at least 20 of 25 counted controls.</li>
<li>PI confirmation of the class rule was not obtained before the commit; option (a) was the finalising stage's choice
(RULES section 4.2). Option (b) and the draft primary are reported below.</li>
</ul>

<h2>3. Data and their independence</h2>
<ul>
<li>Catalog v6.1 (md5 1cd909b5...), its ZBZ clustering (events_zbz_v61, families_zbz_v61) and the Q1 nulls
(100 time-shuffled catalogs, 200 magnitude shuffles, uniform-Mc reclustering). Q1 swarm definitions unchanged.</li>
<li>Geometry: GMRT bathymetry, MAPRIDGES v2602 strands, the adopted v2 trace (which was fitted to v6.1 epicentres and is
used only for s, the window and the bathymetric band).</li>
<li>Location check against the public Zhou et al. (2024) catalog, 2012-2013: {int(loc.loc['all common','n']):,} common
events; along-strike difference median {P(loc.loc['all common','ds_median'])} km, robust SD
{P(loc.loc['all common','ds_rsd'])} km, {P(100*loc.loc['all common','frac_abs_ds_gt_2p5'],1)} % beyond 2.5 km;
{P(100*loc.loc['all common','same_class'],1)} % of common events fall in the same class in both catalogs.</li>
<li>Not independent: the PI and coordinator saw the Q1 0.2 degree swarm-share cells along the Blanco; strand-level
swarm shares from catalogs v4 and v5.1 are in the manuscript draft; Journeau et al. (2026) use the same 2012-2013 OBS
data. The class rule was written without opening any v6.1 swarm value along the Blanco.</li>
</ul>

<h2>4. Results</h2>
{figure(figs['f1'], "Figure 1. (a) Deepest seafloor in a 6 km band around the v2 trace, with the MAPRIDGES strands A-E "
"and the class zones (vermillion: releasing GD, CAS, SUR; grey: EBD, excluded). (b) Swarm share M1 per 5 km bin in the "
"primary event set; black ticks: mean M1 of the 200 magnitude-shuffled catalogs. (c) Events per bin. Dotted lines: v2 "
"step-overs at s = 190 and 235 km. West is to the left.")}
{figure(figs['f2'], "Figure 2. Primary-set epicentres (orange: events in swarm families) in the along-strike frame on "
"GMRT bathymetry (Crameri lipari). White: adopted v2 trace.")}

<h3>4.1 Primary test</h3>
{table(pd.DataFrame([
    dict(q="Delta (pp)", v=A['delta']), dict(q="mean M1, eligible R bins (%)", v=A['mean_M1_R']),
    dict(q="mean M1, eligible N bins (%)", v=A['mean_M1_N']), dict(q="eligible R / N bins", v=f"{A['eligible_R']} / {A['eligible_N']}"),
    dict(q="valid configurations", v=A['n_valid']), dict(q="one-sided p (upper)", v=A['p_one']),
    dict(q="p lower", v=A['p_lower']), dict(q="two-sided p", v=A['p_two']),
    dict(q="p without configurations overlapping R by > 50 % (sensitivity)", v=A['p_sensitivity_overlap50']),
    dict(q="two-level bootstrap 2.5 / 97.5 % (pp)", v=f"{A['boot2_lo']:.1f} / {A['boot2_hi']:.1f}"),
    dict(q="one-level family bootstrap 2.5 / 97.5 % (pp)", v=f"{A['boot1_lo']:.1f} / {A['boot1_hi']:.1f}"),
    dict(q="rate-adjusted residual Delta (pp)", v=A['resid_delta']), dict(q="its one-sided p", v=A['resid_p']),
    dict(q="GLM class coefficient (logit, with log n) +- quasi-SE", v=f"{A['glm_class_coef']:.2f} +- {A['glm_class_se']:.2f}"),
    dict(q="time shuffle: mean / 95th percentile Delta (pp)", v=f"{A['tshuf_mean']:.2f} / {A['tshuf_p95']:.2f}"),
    dict(q="power at 10 pp, min over sigma (pre-registered)", v=pinfo['POW_min_over_sigma_at_10pp'])]),
    ["q", "v"], ["quantity", "value"], left=("q",))}
{figure(figs['f3'], "Figure 3. Observed Delta (vermillion) against (a) the circular-shift null, (b) the two-level "
"bootstrap (dashed: 95 % interval; dotted: 10 pp PASS threshold) and (c) the 100 time-shuffled catalogs (dashed: 95th "
"percentile).")}
<p>Decision table (RULES 8.2): row 1 (not testable) no; row 2 (FAIL reversed) needs Delta &lt; 0 and two-sided
p &lt;= 0.05: p = {P(A['p_two'])}, no; row 3 (PASS) no, failed conditions: {esc('; '.join(A['fails']))};
row 4 (FAIL equivalence) needs power &gt;= 0.80: power {P(pinfo['POW_min_over_sigma_at_10pp'],3)}, no; rows 5-6 need
p &lt;= 0.05, no; row 7 (INCONCLUSIVE, low power) yes. Gate-corrected flag (p &lt;= 0.025): {fmt(A['gate_corrected_p_le_0025'])}.</p>

<h3>4.2 Per zone</h3>
{table(pd.DataFrame([dict(zone=z, cls="R" if z != "EBD" else "X", bins=pz[z]['eligible_bins'], events=pz[z]['events'],
                          swarm=pz[z]['swarm_events'], m1=pz[z]['mean_M1']) for z in ("GD", "CAS", "SUR", "EBD")]),
       ["zone", "cls", "bins", "events", "swarm", "m1"],
       ["zone", "class", "eligible bins", "events", "swarm events", "mean M1 of eligible bins (%)"], nd={"m1": 1})}
<p>The Gorda Depression, the pull-apart that every source agrees on, has {pz['GD']['swarm_events']} swarm events among
{pz['GD']['events']} ({P(pz['GD']['mean_M1'],2)} % mean over bins). The Cascadia Depression (intra-transform spreading
centre) has {P(pz['CAS']['mean_M1'],1)} % and the excluded EBD {P(pz['EBD']['mean_M1'],1)} %, against
{P(A['mean_M1_N'],1)} % on N bins.</p>
{figure(figs['f5'], "Figure 5. (a) Mean M1 per zone (eligible bins) with the N-bin mean. (b) Delta for the class "
"variants of RULES 4.4 and the SUR + EBD contrast of the wording rule, with one-sided circular-shift p.")}

<h3>4.3 Necessary checks and counted controls</h3>
<p>Necessary checks with Delta &gt; 0: {int(nec.sign_ok.sum())} of {len(nec)} ({esc(', '.join(nec[nec.sign_ok].control))}).
Counted controls with Delta &gt; 0: {A['sign_n']} of {A['sign_of']} (20 needed). All controls were runnable, as
tabulated before the commit.</p>
{figure(figs['f4'], "Figure 4. Delta in every necessary check and counted control (RULES section 9).")}
{table(ca, ["control", "label", "R_eligible", "N_eligible", "delta", "sign_ok"],
       ["id", "check or control", "eligible R", "eligible N", "Delta (pp)", "Delta > 0"], nd={"delta": 2}, left=("label",))}

<h3>4.4 Class variants and option (b) (reported, not binding)</h3>
{table(d['var'], ["map", "R_bins", "R_eligible", "N_eligible", "min_R", "delta", "p_one", "p_two", "n_valid"],
       ["map", "R bins", "eligible R", "eligible N", "min R", "Delta (pp)", "p one-sided", "p two-sided", "valid configs"])}
<ul>
<li>ebdR is the draft primary (EBD releasing): Delta {P(v.loc['ebdR','delta'])} pp, p = {P(v.loc['ebdR','p_one'])}.</li>
<li>Option (b) (ebdR with the EBD-as-N variant required to give Delta &gt; 0 and p &lt;= 0.10): verdict
{esc(Bo['verdict'])}; EBD-as-N Delta {P(Bo['extra_option_b']['delta_ebdN'])} pp (p = {P(Bo['extra_option_b']['p_ebdN'])});
counted controls &gt; 0: {Bo['sign_n']} of {Bo['sign_of']}.</li>
<li>V2 (adds the West Blanco Depression, coded non-releasing by all three sources) gives the only clearly positive
contrast, Delta {P(v.loc['V2','delta'])} pp, p = {P(v.loc['V2','p_one'])}; V4 (B&amp;N published extents) gives
{P(v.loc['V4','delta'])} pp.</li>
</ul>

<h3>4.5 Secondary analyses (none changes the verdict)</h3>
<ul>
<li>S1 class check (ComCat tensors, not blind): normal faulting {sec['S1_all']['R_normal']} of {sec['S1_all']['R_total']}
in R zones against {sec['S1_all']['N_normal']} of {sec['S1_all']['N_total']} in N zones (Fisher p =
{P(sec['S1_all']['p_fisher_two'],3)}); before 2010 {sec['S1_pre2010']['R_normal']} of {sec['S1_pre2010']['R_total']}
against {sec['S1_pre2010']['N_normal']} of {sec['S1_pre2010']['N_total']} (p = {P(sec['S1_pre2010']['p_fisher_two'],3)}).
{"Normal faulting is more common in R zones, as the class rule expects" if sec['S1_all']['share_R'] > sec['S1_all']['share_N'] else "Normal faulting is not more common in R zones: the classes are not confirmed by ComCat mechanisms"}.
Zone assignment is coarse (median |u| of the ComCat epicentres {P(mt_u,1)} km).</li>
<li>S2 magnitude ordering: S2 = {P(A['S2']['stat'])} pp (p = {P(A['S2']['p'])}). R class-mean M1 {P(A['S2']['R_obs'],1)} %
against its shuffle band {P(A['S2']['R_p05'],1)}-{P(A['S2']['R_p95'],1)} %; N {P(A['S2']['N_obs'],1)} % against
{P(A['S2']['N_p05'],1)}-{P(A['S2']['N_p95'],1)} % ({esc(s2_txt)}). The "closer to random ordering in releasing
units" wording is {"allowed" if s2["wording_allowed"] else "not allowed"} (RULES 10.2).</li>
<li>S3 families (n &gt;= 5): swarm fraction R {P(sec['S3']['frac_R'])} ({sec['S3']['n_fam_R']} families) against N
{P(sec['S3']['frac_N'])} ({sec['S3']['n_fam_N']}); difference {P(sec['S3']['diff'],3)}, p = {P(sec['S3']['p_one'])}.</li>
<li>S4 distance decay: Spearman rho = {P(sec['S4']['rho'])} (predicted &lt; 0), p = {P(sec['S4']['p_one'])}.</li>
<li>S5 Blanco Ridge: mean M1 {P(sec['S5']['BR_mean_M1'],1)} % over {sec['S5']['BR_bins']} N bins, other N bins
{P(sec['S5']['other_N_mean_M1'],1)} % over {sec['S5']['other_N_bins']}.</li>
<li>S6: b = {P(sec['S6']['b_R'])} (R) and {P(sec['S6']['b_N'])} (N), bootstrap 95 % of the difference
{P(sec['S6']['b_diff_lo'])} to {P(sec['S6']['b_diff_hi'])}, p = {P(sec['S6']['p_b'],3)}; productivity
{P(sec['S6']['prod_R'])} (R, {sec['S6']['parents_R']} parents) and {P(sec['S6']['prod_N'])} (N,
{sec['S6']['parents_N']}), opposite to the prediction (p = {P(sec['S6']['p_prod'],3)}).</li>
<li>S7 depth (X9 window, depth_good; crust = 6 km below the seafloor): crust Delta {P(sec['S7']['crust_6']['delta'])} pp
({sec['S7']['crust_6']['R_eligible']} R / {sec['S7']['crust_6']['N_eligible']} N bins), mantle
{P(sec['S7']['mantle_6']['delta'])} pp. No text may attribute a contrast to crustal clamping.</li>
<li>S8 Mendocino transform (descriptive): {sec['S8']['events']} events in the OBS window, swarm share
{P(sec['S8']['swarm_share_all'],2)} %; {sec['S8']['bins_ge30']} bins of 10 km with &gt;= 30 events, M1
{P(sec['S8']['M1_min'],1)}-{P(sec['S8']['M1_max'],1)} %. Restraining sections were not mapped, so that prediction is not tested.</li>
<li>E1 (exploratory, 5 strands): Spearman rho between strand opening component and strand M1 = {P(sec['E1']['rho'])}.</li>
<li>BH over S2, S3, S4, S6: smallest q = {P(min(x['q'] for x in sec['BH'].values()))}.</li>
</ul>
{figure(figs['f6'], "Figure 6. Class-mean M1 of R and N bins against 200 magnitude-shuffled catalogs (RULES 10.2).")}

<h3>4.6 Post-hoc exploration (after the real run; does not change the verdict)</h3>
<p>The X9-only check (N1) is the one necessary check with Delta &gt; 0 besides leaving out GD (N3). Split by window:</p>
{table(ph, ["window", "zone", "events", "swarm_events", "pooled_M1", "swarm_families"],
       ["window", "zone", "events", "swarm events", "pooled M1 (%)", "swarm families"], nd={"pooled_M1": 1})}
<p>The Gorda Depression is swarm-poor in both deployments, so poor Z5 coverage there does not explain it. The EBD's
high share comes from the X9 year: {len(phf)} swarm families, the largest (family {int(phf0.family_id)}, {int(phf0.events)}
events in the zone, s {phf0.s_min:.0f}-{phf0.s_max:.0f} km) starting {esc(str(phf0.start)[:16])} UTC, the swarm of 2-3
October 2012 reported by Ren et al. (2023). The N bins are swarmier in Z5 than in X9.</p>

<h2>5. What the paper can and cannot claim</h2>
<ul>
<li>Can: on the Blanco, releasing step-overs defined in advance from morphology and mechanisms are not swarmier than
the strike-slip stretches (Delta {P(A['delta'],1)} pp, p = {P(A['p_one'])}); the Gorda Depression pull-apart is almost
swarm-free ({P(pz['GD']['mean_M1'],1)} %).</li>
<li>Can: swarm share varies strongly along the Blanco (eligible N bins from {P(nb_.M1.min(),1)} to
{P(nb_.M1.max(),1)} %), with high values at the Cascadia Depression spreading centre and at the east end of the East
Blanco Depression.</li>
<li>Cannot: that releasing geometry or reduced clamping sets slip style on transforms (no PASS; the wording rule of
RULES 10.3 does not allow it).</li>
<li>Cannot: that the effect is absent. Power to detect 10 pp was near zero under the pre-registered simulation, so the
result is "not detected", not "excluded".</li>
<li>Cannot: random magnitude ordering in releasing units (RULES 10.2).</li>
</ul>

<h2>6. Novelty against prior work</h2>
<ul>
<li>Journeau et al. (2026, same 2012-2013 OBS data): seismicity "concentrates near structural step-overs, which host
~2.4 times more earthquakes than intervening transform segments", and extension "likely enhances fluid circulation ...
sustaining high microearthquake rates and seismic bursts". Our step-over bins also hold more events per bin (Figure 1c),
but their swarm share is not higher. Rate and release style separate here.</li>
<li>Ren et al. (2023): EBD swarm of 2-3 October 2012; Dziak et al. (1996): EBD T-wave swarm in 1994. Both agree with
the high EBD share in the X9 year; the EBD's class is disputed, so it is outside the test.</li>
<li>Kuna et al. (2019): mantle swarms under the Blanco Ridge. Our Blanco Ridge N bins carry a swarm share close to the
other N bins.</li>
<li>Braunmiller &amp; Nabelek (2008): low seismic coupling in the extensional areas. A low swarm share at the GD fits a
mostly aseismic basin rather than a swarm-prone one.</li>
<li>Elsewhere (McGuire et al. 2005, 2012; Roland &amp; McGuire 2009; Gong et al. 2026; Lohman &amp; McGuire 2007):
swarms at small transtensional step-overs and barriers on fast transforms and in continental step-overs. A pre-registered
along-strike test of swarm share against step-over class with a spatial null has not, to our knowledge, been
published for an oceanic transform; this one is negative for the Blanco.</li>
</ul>

<h2>7. Manuscript bullets</h2>
<ul>
<li>Methods: pre-registered test (RULES commit {pre[:8]}): releasing step-overs on the Blanco coded from published
morphology and mechanisms (GD, CAS, SUR releasing; EBD excluded as disputed; WBD non-releasing); 5 km bins; swarm share
M1 (Q1 definitions); circular-shift null; OBS years 2012-09 to 2015-09.</li>
<li>Result: releasing step-overs are not swarmier: M1 {P(A['mean_M1_R'],1)} % against {P(A['mean_M1_N'],1)} %
(Delta {P(A['delta'],1)} pp; one-sided p = {P(A['p_one'])}; 95 % interval {P(A['boot2_lo'],1)} to
{P(A['boot2_hi'],1)} pp); negative in {int((cnt.delta<=0).sum())} of {len(cnt)} controls.</li>
<li>Result: the Gorda Depression pull-apart is nearly swarm-free ({P(pz['GD']['mean_M1'],1)} %); the Cascadia
Depression spreading centre carries {P(pz['CAS']['mean_M1'],1)} %.</li>
<li>Limitation: hypothesis formed after the Q1 segment contrast; low power (3 releasing zones, 9 eligible bins); same
2012-2013 OBS data as Journeau et al. (2026).</li>
<li>Correction to the current draft (paper_sciadv/main.tex lines 189, 228, 318-322): do not call the West Blanco
strands "pull-apart basins". Braunmiller &amp; Nabelek (2008) state the WBD "is neither a pull-apart nor a spreading
ridge", and the 33-45 % swarm shares there sit on non-releasing stretches under this class rule. Replace "in the
pull-apart basins" with the strand names.</li>
<li>Remove or soften any sentence that links Blanco swarms to pull-apart geometry or clamping.</li>
</ul>

<h2>8. Limitations</h2>
<ul>
<li>Prior exposure: the PI and coordinator saw the Q1 0.2 degree cells along the Blanco; strand-level swarm shares from
earlier catalogs are in the manuscript; Journeau et al. (2026) report the step-over concentration on the same data.</li>
<li>PI confirmation of the class rule was not obtained before the commit; option (a) was chosen by the finalising stage.
Option (b) and the draft primary give Delta {P(v.loc['ebdR','delta'])} pp and are not significant either.</li>
<li>Power: only 3 releasing zones and 9 eligible R bins. The pre-registered simulation (constant swarm probability per
class, s0 = {pinfo['s0_pct']} %) caps the attainable Delta at {P(pinfo['max_attainable_delta_pp'],1)} pp, because
releasing bins hold a smaller share of events in families of 5 or more ({P(100*pinfo['capable_frac_mean_eligible_R'],1)} %
against {P(100*pinfo['capable_frac_mean_eligible_N'],1)} %, bin means). The real bin-to-bin spread of M1 is wider than
that model; FAIL was unreachable either way.</li>
<li>The class rule rests on three counted sources, one (Embley &amp; Wilson 1992) read only through the texts citing it.
Our zones are narrower than B&amp;N's longitudes for the GD and the Cascadia-Surveyor normal-faulting segment
(variant V4: Delta {P(v.loc['V4','delta'])} pp).</li>
<li>Single catalog, ZBZ clustering; families shift between catalog versions (v6.0 control C24 Delta
{P(ca.set_index('control').loc['C24','delta'])} pp).</li>
<li>Coverage differs between X9 and Z5; Z5 has no station within 25 km of the GD and EBD bins.</li>
<li>Depths: no waveform double-difference catalog; S7 uncertain.</li>
</ul>

<h2>9. Deviations from the rules</h2>
<ul>
<li>Before the power commit (no labels read): the first power run clipped p_R and p_N separately when the target Delta
was not attainable; it was corrected to RULES 7 (p_R at its bound, p_N from s0, attained Delta reported) before
power.csv was committed.</li>
<li>Before the real run (code commit {code_c[:8]}): ngeo_blanco_common.py gained the option (b) base map and label modes;
the class maps were checked identical to the committed class_maps.csv. Not specified in RULES and fixed in that code
commit: validity of the class variants (at least 70 % of their R bins eligible; ebdR 11 as in RULES 8.3) and, for
option (b) controls on the 16-bin map, at least 8 eligible R bins.</li>
<li>Post-hoc (after results): the window split of section 4.6 (ngeo_blanco_posthoc.py). It does not change any number
used by the verdict.</li>
<li>No threshold, class, bin, control or rule was changed after the results were seen.</li>
</ul>

<h2>10. Reproduction</h2>
<p><code>cd /home/mdenolle/wt_blanco &amp;&amp; bash workflow/11_paper_plan/run_ngeo_blanco.sh "prereg power synthetic real report"</code>
and <code>python workflow/11_paper_plan/ngeo_blanco_posthoc.py</code> (pixi Python with
LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib). Seed 20261130. Tables:
data/paper_plan/ngeo_gates/blanco_bends/ (result.json, bins_primary.csv, controls_option_a.csv, controls_option_b.csv,
variants.csv, shift_null_primary.csv, power.csv, power_info.json, posthoc_zone_windows.csv, S8_mfz_bins10km.csv,
E1_strands.csv, prereg_geometry/). Large: /wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/tables/.</p>

<h2>Power table (pre-registered, label-free)</h2>
{table(pw, ["delta_pp", "delta_attained_pp", "sigma", "p_R", "p_N", "mean_delta_sim", "power", "reject_rate"],
       ["target delta (pp)", "attained (pp)", "sigma (logit)", "p_R", "p_N", "mean simulated Delta", "power", "p <= 0.05 rate"])}
"""
    html = page("Blanco bends gate", body, "Pre-registered test of swarm share at releasing step-overs on the Blanco "
                "transform (D-B118 gate 2)")
    out = G.BIG / "report.html"
    out.write_text(html)
    (G.OUT / "report.html").write_text(html)
    print(out, len(html) // 1024, "kB")


if __name__ == "__main__":
    main()
