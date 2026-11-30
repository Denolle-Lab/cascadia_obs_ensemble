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
             phf=pd.read_csv(G.OUT / "posthoc_ebd_x9_swarm_families.csv"),
             # verification stage (post-hoc; ngeo_blanco_verify.py)
             V=json.load(open(G.OUT / "verification.json")), ep=pd.read_csv(G.OUT / "verification_power.csv"),
             trend=pd.read_csv(G.OUT / "verification_trend.csv"))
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


def fig_verify(d):
    """Verification stage (post-hoc): east-west structure with a label-free running mean, and power on the real field."""
    t, V, ep, pw = d["trend"], d["V"], d["ep"], d["pw"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.75, 1]))
    a = ax[0]
    shade(a)
    for cls in ("R", "N", "X"):
        m = t.eligible & (t.cls == cls)
        a.bar(t.centre[m], t.M1[m], width=4.4, color=COL[cls], zorder=2,
              label={"R": "releasing (R)", "N": "non-releasing (N)", "X": "excluded (EBD)"}[cls])
    a.plot(t.centre, t.running_mean_50km, color="k", lw=1.1, zorder=3, label="50 km running mean (label-free)")
    for k, v in V["east_west"]["ranges"].items():
        lo, hi = (float(x) for x in k.split("-"))
        a.plot([lo, min(hi, G.L)], [v["mean_M1"]] * 2, color="0.35", lw=2.0, ls=(0, (1, 1)), zorder=3)
    a.set_xlim(G.L + 2, -2)
    a.set_xlabel("s (km from the Gorda Ridge corner); west to the left")
    a.set_ylabel("M1 swarm share (%)")
    a.set_ylim(0, max(t.M1[t.eligible].max() * 1.45, 10))
    a.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.2)
    a.set_title("(a) Eligible bins; dotted: mean per s range", loc="left")
    a = ax[1]
    a.plot(ep.added_pp, ep.power_p05, "o-", color=COL["N"], ms=3.5, lw=1.1, label="real field, placements")
    pm = pw.groupby("delta_pp").power.max().reset_index()
    a.plot(pm.delta_pp, pm.power, "s--", color=COL["R"], ms=3.5, lw=1.0,
           label=f"pre-registered model, target\n(attained <= {d['pinfo']['max_attainable_delta_pp']:.1f} pp)")
    a.axhline(0.8, color="0.4", lw=0.7, ls=":")
    a.axvline(10, color="0.4", lw=0.7, ls=":")
    a.axvline(V["null"]["p95"], color="k", lw=0.7, ls="-.")
    a.text(V["null"]["p95"] + 0.4, 0.05, "null 95th pct", fontsize=6, va="bottom")
    a.set_xlabel("true contrast added to R bins (pp)")
    a.set_ylabel("power (p <= 0.05)")
    a.set_ylim(-0.03, 1.0)
    a.legend(loc="upper left", frameon=False, fontsize=6)
    a.set_title("(b) Power of the primary test", loc="left")
    fig.tight_layout()
    p = FIG / "fig7_verification.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = load()
    r = d["r"]
    A, Bo = r["option_a"], r["option_b"]
    sec = r["secondary"]
    figs = dict(f1=fig_along(d), f2=fig_map(d), f3=fig_nulls(d), f4=fig_controls(d), f5=fig_zones(d), f6=fig_mshuf(d),
                f7=fig_verify(d))
    V = d["V"]
    ep = d["ep"].set_index("added_pp")
    zb, nul, pc, ew = V["zone_block_bootstrap"], V["null"], V["pass_ceiling"], V["east_west"]
    ewr = ew["ranges"]
    lz = V["local_per_zone_W20"]
    fj = V["frame_jitter"]
    fj_d = [fj["great_circle"]["delta"]] + [x["delta"] for x in fj["shifts"].values()]
    fj_p = [fj["great_circle"]["p_one"]] + [x["p_one"] for x in fj["shifts"].values()]
    dec = V["decomposition"]
    zp = {r_["zone"]: r_ for r_ in V["zone_profile"]}
    zw = {(r_["win"], r_["zone"]): r_ for r_ in V["zone_window"]}
    gq = pd.DataFrame(V["gd_location_quality"])
    gq1 = gq[(gq.hq == "<=1")].set_index("inGD")
    fz = {r_["zone"]: r_ for r_ in V["family_zone"]}
    ws = pd.DataFrame(V["window_slices"])
    ws_x9r = ws[(ws["events"] == "X9") & (ws["map"] == "ebdR")].iloc[0]
    ws_x9r435 = ws[(ws["events"] == "X9 minus family 435") & (ws["map"] == "ebdR")].iloc[0]
    e1v = V["E1"]
    pm0 = V["power_model"]
    bseed = V["boot2_seeds"]
    cai = d["ca"].set_index("control")
    n3, n1, c21 = cai.loc["N3", "delta"], cai.loc["N1", "delta"], cai.loc["C21", "delta"]
    s8 = r["secondary"]["S8"]
    vv = d["var"].set_index("map")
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

    def S(x, nd=1):
        return f"{x:+.{nd}f}"

    epw = ", ".join(f"{P(row.power_p05)} at {int(k)}" for k, row in ep.iterrows())
    ln = V["local"]
    dt = V["detrended"]
    vrows = pd.DataFrame([
        # data lens
        dict(lens="data", issue="PASS was out of practical reach by design (label-free ceiling); the report said only that "
             "FAIL was unreachable.",
             done=f"Accepted. Verdict box, summary and limitations now state it: R-bin clustered share "
             f"{P(pc['capable_share_R_mean'],1)} %, N mean needed {P(pc['N_mean_needed_for_delta_star'],1)} %, null 95th "
             f"percentile {P(nul['p95'],1)} pp. Recommendation for future gates recorded."),
        dict(lens="data", issue="Verdict overstated the direction ('lower, not higher'); '25 of 25 controls' hides that the "
             "sign depends on GD.",
             done=f"Accepted. Reworded to 'no detectable difference' with two-sided p {P(A['p_two'])}; N3 ({S(n3,2)} pp) "
             f"and C21 ({P(c21,2)} pp) placed next to the control count (section 4.3)."),
        dict(lens="data", issue="'Not excluded' conflicts with the registered interval (UB 4.0 pp < 10 pp).",
             done=f"Partly accepted: both are stated (section 4.1). Judgement: the registered interval treats correlated "
             f"bins as independent; the zone-block interval ({P(zb['lo'],1)} to {S(zb['hi'],1)} pp) includes +10 pp, so "
             f"'not excluded' stays. The registered verdict uses neither."),
        dict(lens="data", issue="Delta moves with sub-km frame and bin-edge choices.",
             done=f"Accepted as a robustness line (section 4.7): {P(min(fj_d),1)} to {P(max(fj_d),1)} pp, p "
             f"{P(min(fj_p))}-{P(max(fj_p))}."),
        dict(lens="data", issue="lon_to_s called np.interp on a trace that is not monotonic in longitude (no effect on "
             "results).",
             done="Fixed at the root: explicit crossing search that raises on an ambiguous longitude. Same s to < 1e-9 km "
             "at all 8 longitudes used; class maps identical; real run repeated at 07:19 PST, every table byte-identical "
             "and the stored draws identical (RULES 17 item 7)."),
        # statistics lens
        dict(lens="statistics", issue="Two-level bootstrap too narrow (bins not independent; 5 of 9 R bins are GD).",
             done=f"Accepted. Zone-block bootstrap recomputed here ({zb['draws']:,} draws, 3 R zones, {zb['N_blocks']} N "
             f"stretches): {P(zb['lo'],1)} to {S(zb['hi'],1)} pp. The registered interval is removed from the manuscript "
             f"bullets."),
        dict(lens="statistics", issue="Pre-registered power model does not match the data (null SD about one third of "
             "the real one).",
             done=f"Accepted. Empirical power on the real field recomputed here: {epw} pp. Both estimates shown "
             f"(Figure 7b). 'Low power' stands, for a broader reason than the 2.9 pp cap."),
        dict(lens="statistics", issue="Wording implied a significant reversal; the GLM z-value and 25-of-25 count are not "
             "evidence.",
             done=f"Accepted. Zone-weighted Delta {P(V['zone_weighted']['obs'],1)} pp (p "
             f"{P(V['zone_weighted']['p_upper'])}) reported; GLM marked as reported-only (limitations)."),
        dict(lens="statistics", issue="Negative Delta reflects how clustered events are, not family type.",
             done=f"Accepted. Decomposition added (section 4.7): clustered share {P(dec['capfrac_R'],1)} vs "
             f"{P(dec['capfrac_N'],1)} %; family swarm fraction {P(r['secondary']['S3']['frac_R'])} vs "
             f"{P(r['secondary']['S3']['frac_N'])}; GD {P(zp['GD']['singles_frac'],1)} % single events."),
        dict(lens="statistics", issue="EBD class is a forking path chosen by the finalising stage with knowledge of swarmy "
             "EBD/WBD.",
             done="Accepted. Summary leads with invariance across class rules, windows and frames; the choice and its "
             "direction are disclosed in 4.4 and limitations."),
        dict(lens="statistics", issue="Report script and driver were first committed with the results, against RULES 14.",
             done="Accepted. RULES 17 item 6 and section 9 record it; no verdict number depends on either file."),
        # novelty lens
        dict(lens="novelty", issue="The negative sign is GD's position in a swarm-poor east, not step-over geometry; the "
             "25 controls repeat the confound.",
             done=f"Accepted. Recomputed here: local contrast (20 km) {S(ln['W20']['obs'],1)} pp, p "
             f"{P(ln['W20']['p_upper'])}; after a 50 km running mean {S(dt['W50']['obs'],1)} pp, p "
             f"{P(dt['W50']['p_upper'])}; east-west table and Figure 7a; 'rises east to west' added as a claim."),
        dict(lens="novelty", issue="Novelty was anticipated on the same data (Journeau 2026 mantle bursts; Kuna 2019).",
             done="Accepted. Journeau mantle-burst sentence (Crossref abstract) and EGU25-14331 swarm list (meeting page) "
             "cited; novelty restated as a method contribution."),
        dict(lens="novelty", issue="Creep and repeaters at GD explain the low swarm share better; creeping MFZ is also "
             "swarm-poor.",
             done=f"Accepted. Lange et al. 2026 JGR and Materna et al. 2018 GRL checked on Crossref and cited; MFZ swarm "
             f"share {P(s8['swarm_share_all'],2)} %. Judgement: the lens found only the EGU26 abstract and arXiv preprint "
             f"for Lange et al.; the JGR record exists (doi 10.1029/2025JB031584) and is already in RULES 18. Liu, Liu "
             f"& Tan (EGU26-3364) cited for few OTF foreshocks."),
        dict(lens="novelty", issue="Scale mismatch with Gong et al. 2026 (100-400 m step-overs).",
             done="Accepted. Limitation and 'cannot' claim added; sub-km step-overs listed as a next step."),
        dict(lens="novelty", issue="Neither PASS nor FAIL reachable under the committed model; model offset at the null.",
             done=f"Accepted. Sentence in the verdict box; limitation gives the mean simulated Delta at zero effect "
             f"({P(min(pm0['mean_delta_at_0']),1)} to {P(max(pm0['mean_delta_at_0']),1)} pp) and the time-shuffle mean "
             f"({P(pm0['tshuf_mean'],2)} pp)."),
        dict(lens="novelty", issue="Two-level bootstrap treats GD bins as exchangeable (3 independent zones).",
             done="Same as the statistics item; zone-block interval reported next to the registered one."),
        dict(lens="novelty", issue="E1 (rho 0.70, 5 strands) could be read as support for clamping.",
             done=f"Accepted. Exact p {P(e1v['p_one'],3)} one-sided, {P(e1v['p_two'],3)} two-sided; collinearity stated "
             f"(4.5). Judgement on a detail: the lens JSON gives rho(opening, westward position) = -0.7 while its text says "
             f"+0.7; recomputed here as {S(e1v['rho_opening_vs_s_westward'],2)} with s increasing westward."),
    ])

    gate_line = ("PASS" if A["verdict"] == "PASS" else "does not pass")
    body = f"""
<h1>Blanco bends gate (D-B118, test 2)</h1>
<p class="muted">Report built {esc(when)}. Worktree /home/mdenolle/wt_blanco, branch science/ngeo-blanco-bends.
Pre-registration <a href="{rules_url}">RULES.md</a>, commit <code>{pre[:8]}</code> ({esc(pre_t)}), pushed before any
swarm share of the test units was computed. Power commit <code>{pw_c[:8]}</code>; analysis code commit
<code>{code_c[:8]}</code> (tested on synthetic labels only). Results commit <code>7a070cf3</code>. Verification
stage (three adversarial lenses, then this revision): section 11; post-hoc additions are labelled.</p>

<div class="verdict"><b>Verdict under the registered rule (option (a), binding): {esc(A['verdict'])}.</b> The gate
test {gate_line}. Releasing step-overs (Gorda, Cascadia and Surveyor depressions) show no detectable difference in swarm
share from the rest of the Blanco: mean M1 {P(A['mean_M1_R'],1)} % in {A['eligible_R']} releasing bins against
{P(A['mean_M1_N'],1)} % in {A['eligible_N']} non-releasing bins, Delta = {P(A['delta'],1)} percentage points (pp),
one-sided circular-shift p = {P(A['p_one'])} ({A['n_valid']} configurations), two-sided p = {P(A['p_two'])}. The
negative sign is set by the Gorda Depression (GD), which lies in a swarm-poor eastern stretch; leaving GD out gives
{S(n3,1)} pp. Under the committed power model neither PASS nor FAIL was reachable, so INCONCLUSIVE reflects the design as
well as the data. The adversarial verification (three lenses) found no computational error and changed no verdict. Under
D-B118 this test gives no reason to move the paper to Nature Geoscience; the journal decision rests on the Gorda depth
test.</div>

<h2>Summary after verification</h2>
<ul>
<li>Registered result: Delta {P(A['delta'],1)} pp, p = {P(A['p_one'])} (one-sided), {P(A['p_two'])} (two-sided); verdict
{esc(A['verdict'])} (truth-table row 7). It is not a reversal: the two-sided p is far above 0.05.</li>
<li>Where the sign comes from: GD holds {pz['GD']['eligible_bins']} of the {A['eligible_R']} eligible releasing bins and
has {pz['GD']['swarm_events']} swarm events among {pz['GD']['events']:,} (mean M1 {P(pz['GD']['mean_M1'],2)} %). All
eligible bins at s = 0-90 km, R and N alike, average {P(ewr['0-90']['mean_M1'],1)} % ({ewr['0-90']['swarm']} swarm events
among {ewr['0-90']['events']:,}). Swarm share rises from east to west (Spearman rho {P(ew['spearman_s_M1'])} with
along-strike distance over {ew['bins']} bins). Against N bins within 20 km of each zone (post-hoc), GD differs by
{P(lz['GD'],1)} pp, the Cascadia Depression by {S(lz['CAS'],1)} pp and the Surveyor Depression by {S(lz['SUR'],1)} pp;
their mean, {S(V['local']['W20']['obs'],1)} pp, has p = {P(V['local']['W20']['p_upper'])}.</li>
<li>Why neither verdict could be reached: every swarm event sits in a family of 5 or more, and releasing bins hold
on average only {P(pc['capable_share_R_mean'],1)} % of their events in such families (label-free, committed before
labels were read). A PASS (Delta &gt;= 10 pp) therefore needed the N-bin mean at or below
{P(pc['N_mean_needed_for_delta_star'],1)} %, against a Blanco base rate of {P(pc['s0_pct'],1)} %. FAIL needed power
&gt;= 0.80; the committed model gave {P(pinfo['POW_min_over_sigma_at_10pp'],3)}. On the real along-strike field a contrast
needs about {P(nul['p95'],0)} pp to reach p &lt;= 0.05 (95th percentile of the circular-shift null), and power at 10 pp
is {P(ep.loc[10,'power_p05'])} (post-hoc, Figure 7).</li>
<li>Uncertainty: the pre-registered two-level bootstrap ({P(A['boot2_lo'],1)} to {P(A['boot2_hi'],1)} pp) treats bins as
independent; adjacent bins correlate at {P(pinfo['rho_adjacent'])} and there are only 3 releasing zones. Resampling
zones and N stretches as blocks gives {P(zb['lo'],1)} to {S(zb['hi'],1)} pp, so a +10 pp effect is not excluded.</li>
<li>Robust to choices: no class rule, window or frame reaches PASS. EBD counted as releasing {S(vv.loc['ebdR','delta'],1)}
pp (p = {P(vv.loc['ebdR','p_one'])}); adding the West Blanco Depression as releasing {S(vv.loc['V2','delta'],1)} pp (p =
{P(vv.loc['V2','p_one'])}); X9 year with EBD as releasing {S(ws_x9r['delta'],1)} pp (p = {P(ws_x9r['p_one'])}), falling
to {S(ws_x9r435['delta'],1)} pp without family 435; frame and bin-edge jitter {P(min(fj_d),1)} to {P(max(fj_d),1)} pp
(p {P(min(fj_p))}-{P(max(fj_p))}).</li>
<li>What the contrast measures: the low R mean comes from how clustered the events are, not from family type. Among
families of 5 or more, the swarm fraction is {P(r['secondary']['S3']['frac_R'])} (R) against
{P(r['secondary']['S3']['frac_N'])} (N). GD is {P(zp['GD']['singles_frac'],1)} % single events; it is unclustered in both OBS
deployments and among the best-located events.</li>
<li>Nature Geoscience: no. One fault, 3 releasing zones, 3 years, a hypothesis formed after Q1, an inconclusive design,
and prior work on the same OBS data (section 12).</li>
</ul>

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
    dict(q="power at 10 pp, min over sigma (pre-registered)", v=pinfo['POW_min_over_sigma_at_10pp']),
    dict(q="circular-shift null: SD / 5th / 95th percentile (pp)",
         v=f"{nul['sd']:.1f} / {nul['p05']:.1f} / {nul['p95']:.1f}"),
    dict(q="post-hoc: zone-block bootstrap 2.5 / 97.5 % (pp)", v=f"{zb['lo']:.1f} / {zb['hi']:.1f}"),
    dict(q="post-hoc: power at 10 pp on the real field (placements)", v=ep.loc[10, 'power_p05']),
    dict(q="post-hoc: zone-weighted Delta (pp) and its one-sided p",
         v=f"{V['zone_weighted']['obs']:.2f} (p = {V['zone_weighted']['p_upper']:.2f})")]),
    ["q", "v"], ["quantity", "value"], left=("q",))}
{figure(figs['f3'], "Figure 3. Observed Delta (vermillion) against (a) the circular-shift null, (b) the two-level "
"bootstrap (dashed: 95 % interval; dotted: 10 pp PASS threshold) and (c) the 100 time-shuffled catalogs (dashed: 95th "
"percentile).")}
<p>Decision table (RULES 8.2): row 1 (not testable) no; row 2 (FAIL reversed) needs Delta &lt; 0 and two-sided
p &lt;= 0.05: p = {P(A['p_two'])}, no; row 3 (PASS) no, failed conditions: {esc('; '.join(A['fails']))};
row 4 (FAIL equivalence) needs power &gt;= 0.80 and UB &lt; 10: UB = {P(A['boot2_hi'],1)} pp meets the second
condition, but power is {P(pinfo['POW_min_over_sigma_at_10pp'],3)}, so no; rows 5-6 need p &lt;= 0.05, no; row 7
(INCONCLUSIVE, low power) yes. Gate-corrected flag (p &lt;= 0.025): {fmt(A['gate_corrected_p_le_0025'])}.</p>
<p>Reading the intervals: the registered UB of {P(A['boot2_hi'],1)} pp is below 10 pp only because the two-level
bootstrap resamples the 9 R bins as if independent, while 5 of them are GD bins with near-zero M1 and adjacent bins
correlate at {P(pinfo['rho_adjacent'])}. With the 3 R zones and the {zb['N_blocks']} contiguous N stretches as resampling
units (post-hoc), the interval is {P(zb['lo'],1)} to {S(zb['hi'],1)} pp and {P(100*zb['frac_ge_10'],1)} % of draws
reach 10 pp. The registered verdict does not use this interval; the reading "not detected, not excluded" does.</p>

<h3>4.2 Per zone</h3>
{table(pd.DataFrame([dict(zone=z, cls="R" if z != "EBD" else "X", bins=pz[z]['eligible_bins'], events=pz[z]['events'],
                          swarm=pz[z]['swarm_events'], m1=pz[z]['mean_M1']) for z in ("GD", "CAS", "SUR", "EBD")]),
       ["zone", "cls", "bins", "events", "swarm", "m1"],
       ["zone", "class", "eligible bins", "events", "swarm events", "mean M1 of eligible bins (%)"], nd={"m1": 1})}
<p>The Gorda Depression, the pull-apart that every source agrees on, has {pz['GD']['swarm_events']} swarm events among
{pz['GD']['events']} ({P(pz['GD']['mean_M1'],2)} % mean over bins). The Cascadia Depression (intra-transform spreading
centre) has {P(pz['CAS']['mean_M1'],1)} % and the excluded EBD {P(pz['EBD']['mean_M1'],1)} %, against
{P(A['mean_M1_N'],1)} % on N bins. The zone means span {P(min(pz[z]['mean_M1'] for z in ('GD','CAS','SUR')),1)} to
{P(max(pz[z]['mean_M1'] for z in ('GD','CAS','SUR')),1)} %, and one of the three (CAS) is above the N mean. With each
zone weighted equally, Delta = {P(V['zone_weighted']['obs'],1)} pp (p = {P(V['zone_weighted']['p_upper'])}; post-hoc).
GD sits in the swarm-poor eastern 90 km: its contrast with N bins within 20 km is {P(lz['GD'],1)} pp (section 4.7).</p>
{figure(figs['f5'], "Figure 5. (a) Mean M1 per zone (eligible bins) with the N-bin mean. (b) Delta for the class "
"variants of RULES 4.4 and the SUR + EBD contrast of the wording rule, with one-sided circular-shift p.")}

<h3>4.3 Necessary checks and counted controls</h3>
<p>Necessary checks with Delta &gt; 0: {int(nec.sign_ok.sum())} of {len(nec)} ({esc(', '.join(nec[nec.sign_ok].control))}).
Counted controls with Delta &gt; 0: {A['sign_n']} of {A['sign_of']} (20 needed). All controls were runnable, as
tabulated before the commit. The counted controls reuse the same events and keep GD's 5 releasing bins, so the
negative sign across them is one confound repeated, not independent replication: leaving GD out (N3) gives
{S(n3,2)} pp, and pooling events instead of averaging bins (C21) gives {P(c21,2)} pp, because GD supplies 5 of the 9
eligible R bins but {pz['GD']['events']} of the {sum(pz[z]['events'] for z in ('GD', 'CAS', 'SUR')):,} R events.</p>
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
<li>V2 (adds the West Blanco Depression, coded non-releasing by all three sources) gives the largest positive
contrast, Delta {P(v.loc['V2','delta'])} pp, p = {P(v.loc['V2','p_one'])} (not significant); V4 (B&amp;N published
extents) gives {P(v.loc['V4','delta'])} pp.</li>
<li>The EBD class moves the headline number from {S(v.loc['ebdR','delta'],1)} pp (EBD releasing) to
{P(A['delta'],1)} pp (excluded) and {P(v.loc['ebdN','delta'],1)} pp (non-releasing). Option (a) was chosen by the
finalising stage, not the PI, by people who knew from Q1 maps and the manuscript that the EBD and WBD are swarmy. The
choice works against H1 and was declared before the run; no option reaches PASS.</li>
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
<li>E1 (exploratory, 5 strands): Spearman rho between strand opening component and strand M1 = {P(sec['E1']['rho'])};
exact permutation p = {P(e1v['p_one'],3)} one-sided, {P(e1v['p_two'],3)} two-sided ({e1v['n_perm']} orderings;
verification stage). Strand M1 rises monotonically from east to west (rho with westward position
{P(e1v['rho_M1_vs_s_westward'])}), and opening correlates with westward position at rho {P(e1v['rho_opening_vs_s_westward'])}.
Opening comes from strand azimuth deviations of {P(e1v['az_dev_min'],1)} to {P(e1v['az_dev_max'],1)} degrees from the
length-weighted mean strand azimuth, not from a plate-motion model. E1 cannot support clamping wording.</li>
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

<h3>4.7 Verification-stage analyses (post-hoc: after the results and the three verification lenses; none changes the
verdict)</h3>
<p>Computed by ngeo_blanco_verify.py from the committed bin and null tables (verification.json,
verification_power.csv, verification_trend.csv). Event-level numbers are copied from the lens outputs, with each file's
md5 in verification.json ("sources"). This stage's bin-level values agree with the lenses' independent code
(zone-weighted, local and detrended contrasts to 0.01 pp; empirical power at 10 pp exactly; zone-block bootstrap with
the same seed).</p>
{table(pd.DataFrame([
    dict(s="Delta, registered (equal bin weights)", v=A['delta'], p=A['p_one'], n=A['n_valid']),
    dict(s="zone-weighted Delta (each R zone counts once)", v=V['zone_weighted']['obs'], p=V['zone_weighted']['p_upper'], n=V['zone_weighted']['n_valid']),
    *[dict(s=f"local contrast: each R zone against eligible N bins within {w} km", v=V['local'][f'W{w}']['obs'],
           p=V['local'][f'W{w}']['p_upper'], n=V['local'][f'W{w}']['n_valid']) for w in (15, 20, 30)],
    *[dict(s=f"Delta after removing a label-free {w} km running mean of M1", v=V['detrended'][f'W{w}']['obs'],
           p=V['detrended'][f'W{w}']['p_upper'], n=V['detrended'][f'W{w}']['n_valid']) for w in (30, 50, 80)]]),
    ["s", "v", "p", "n"], ["statistic", "value (pp)", "one-sided p (upper)", "valid configurations"], left=("s",))}
<ul>
<li>Local contrast per zone (N bins within 20 km): GD {P(lz['GD'],2)} pp, CAS {S(lz['CAS'],2)} pp, SUR
{S(lz['SUR'],2)} pp. CAS and SUR are swarmier than their neighbours and GD is not; the mean of the three (row
"within 20 km" above) is not significant.</li>
<li>Clustering decomposition (bin means over eligible bins): share of events in families of 5 or more, R
{P(dec['capfrac_R'],1)} % against N {P(dec['capfrac_N'],1)} %; share of those events that are in swarms, R
{P(dec['swarm_among_capable_R'],1)} % against N {P(dec['swarm_among_capable_N'],1)} %. Spearman rho between M1 and the
clustered share: {P(dec['rank_corr_M1_capfrac'])}. Family-level swarm fraction (families of 5 or more): GD
{P(fz['GD']['swarm_frac'])} ({fz['GD']['families']} families), CAS {P(fz['CAS']['swarm_frac'])} ({fz['CAS']['families']}),
SUR {P(fz['SUR']['swarm_frac'])} ({fz['SUR']['families']}), N {P(fz['N']['swarm_frac'])} ({fz['N']['families']}).</li>
<li>GD is unclustered, not mislocated or undersampled: {P(zp['GD']['singles_frac'],1)} % single events and
{P(zp['GD']['capable_frac'],1)} % in families of 5 or more (N stretches: {P(zp['N']['singles_frac'],1)} % and
{P(zp['N']['capable_frac'],1)} %). Among events with h_max &lt;= 1 km: {P(gq1.loc[True,'capable_pct'],1)} % clustered in GD
({int(gq1.loc[True,'events'])} events) against {P(gq1.loc[False,'capable_pct'],1)} % elsewhere. Swarm share at GD:
{P(zw[('X9','GD')]['swarm'],1)} % of {int(zw[('X9','GD')]['events'])} events in X9, {P(zw[('Z5','GD')]['swarm'],1)} % of
{int(zw[('Z5','GD')]['events'])} in Z5. This fits the low seismic coupling of B&amp;N (2008) and the repeaters of Lange
et al. (2026).</li>
<li>Frame and bin edges (data lens): great-circle along-track s instead of the straight frame line moves
{fj['events_changing_bin']} events to another bin and gives Delta {P(fj['great_circle']['delta'],2)} pp (p =
{P(fj['great_circle']['p_one'])}); shifting all s by -1, -0.5, +0.5 and +1 km gives
{', '.join(P(x['delta'],2) for x in fj['shifts'].values())} pp. The sign and the p value hold; the size of Delta moves by
about 2 pp.</li>
<li>Two-level bootstrap over 5 seeds (data lens): lower bound {P(min(bseed['lo']),1)} to {P(max(bseed['lo']),1)} pp,
upper bound {P(min(bseed['hi']),1)} to {P(max(bseed['hi']),1)} pp.</li>
</ul>
{table(pd.DataFrame([dict(r=k + " km", b=v['bins'], e=v['events'], w=v['swarm'], m=v['mean_M1']) for k, v in ewr.items()]),
       ["r", "b", "e", "w", "m"], ["s range (east to west)", "eligible bins (R, N, X)", "events", "swarm events",
       "mean M1 (%)"], nd={"m": 1})}
{figure(figs['f7'], "Figure 7 (verification stage, post-hoc). (a) M1 of eligible bins along the Blanco with a 50 km "
"running mean that ignores the class labels (black) and the mean per s range (dotted); shading as in Figure 1. (b) Power "
"of the primary test: the R/N/X pattern placed at each of the valid circular-shift positions on the real M1 field with "
"a contrast added to its R bins (blue), against the pre-registered simulation (vermillion, plotted at the target; the "
"attained contrast is capped). Dotted: 10 pp and power 0.80; dash-dot: 95th percentile of the circular-shift null.")}
{table(d['ep'], ["added_pp", "placements", "power_p05", "mean_delta"],
       ["contrast added (pp)", "placements", "power (p <= 0.05, Delta > 0)", "mean Delta at the placements (pp)"],
       nd={"added_pp": 0, "placements": 0})}

<h2>5. What the paper can and cannot claim</h2>
<ul>
<li>Can: on the Blanco, releasing step-overs defined in advance from morphology and mechanisms (GD, CAS, SUR) show no
detectable difference in swarm share from the rest of the fault (Delta {P(A['delta'],1)} pp, two-sided p =
{P(A['p_two'])}).</li>
<li>Can: swarm share rises from east to west along the Blanco, from {P(ewr['0-90']['mean_M1'],1)} % at s = 0-90 km to
{P(ewr['255-352']['mean_M1'],1)} % at s = 255-352 km (descriptive; Spearman rho {P(ew['spearman_s_M1'])}, p not
corrected for along-strike correlation).</li>
<li>Can: the Gorda Depression is nearly swarm-free ({P(pz['GD']['mean_M1'],1)} %) because its seismicity is mostly
single events ({P(zp['GD']['singles_frac'],1)} %), in both OBS deployments and among the best-located events.</li>
<li>Can: among families of 5 or more events, the swarm fraction is the same at releasing step-overs and elsewhere
({P(r['secondary']['S3']['frac_R'])} against {P(r['secondary']['S3']['frac_N'])}).</li>
<li>Cannot: that pull-aparts are less swarmy. The sign comes from GD (leave GD out: {S(n3,1)} pp), the reversal is not
significant, and against their neighbours CAS and SUR are higher (section 4.7).</li>
<li>Cannot: that releasing geometry or reduced clamping sets slip style on transforms (no PASS; RULES 10.3).</li>
<li>Cannot: that the effect is absent. The zone-block interval ({P(zb['lo'],1)} to {S(zb['hi'],1)} pp) includes
+10 pp, and power at 10 pp on the real field is {P(ep.loc[10,'power_p05'])}.</li>
<li>Cannot: random magnitude ordering in releasing units (RULES 10.2), or clamping from E1 (5 strands, exact
p = {P(e1v['p_two'],2)}, collinear with position).</li>
<li>Cannot: anything about step-overs below about 1 km (Gong et al. 2026 scale): zones here are 5-24 km basins, bins are
5 km and the location scatter against Zhou et al. (2024) is {P(loc.loc['all common','ds_rsd'])} km (robust SD).</li>
</ul>

<h2>6. Novelty against prior work</h2>
<ul>
<li>Journeau et al. (2026, same 2012-2013 OBS data): "Seismicity concentrates near structural step-overs, which host
~2.4 times more earthquakes than intervening transform segments"; extension at step-overs "likely enhances fluid
circulation ... sustaining high microearthquake rates and seismic bursts"; and "active seismic bursts in the mantle are
concentrated beneath locked M6 patches and one rupture barrier" (abstract, Crossref record read Mon Nov 30 2026).
Their EGU25 abstract (EGU25-14331) lists migrating swarms at the East Blanco, West Blanco and Cascadia depressions and
on the Blanco Ridge Transform, and prominent western swarms associated with Mw 5 earthquakes in 2008, 2015 and 2021.
Bursts at step-overs and on the Blanco Ridge were therefore already known on these data. Our result agrees with
theirs using another metric (swarm share rather than rate); it is not a new separation of rate and release style.</li>
<li>Kuna et al. (2019): mantle swarms under the Blanco Ridge, a non-releasing stretch here.</li>
<li>Lange, Ren &amp; Grevemeyer (2026, JGR, same 2012-2013 deployment): "Repeaters are predominantly found in the west of
the BTFS and along the Gorda Depression", and "fault coupling varies between fully locked and creeping" (abstract,
Crossref record read Mon Nov 30 2026). The GD is a repeater-hosting, partly creeping section and it is swarm-poor
here.</li>
<li>Materna, Taira &amp; Burgmann (2018): "the easternmost segment of the MFZ displays creep during this period at about
65% of the long-term slip rate" (repeaters, 2008-2017). Our MFZ swarm share in the OBS window is
{P(s8['swarm_share_all'],2)} % ({s8['events']} events; S8). Two creeping, repeater-hosting oceanic transform sections
(GD, eastern MFZ) are swarm-poor, so aseismic slip alone does not predict swarm share. This weakens the chain
"unclamped, so creeping, so swarmy" behind H1.</li>
<li>Liu, Liu &amp; Tan (EGU26-3364): few foreshocks before large Mendocino transform earthquakes, including the 2024 Mw 7.0
event; "enhanced foreshock activity is not a general characteristic of OTFs despite prevalent aseismic slip".</li>
<li>Gong et al. (2026, Science): Gofar rupture barriers "comprise multistrand faults and transtensional stepovers with
100- to 400-m lateral offset" and hosted intense microseismicity before the mainshocks. That is a scale this test cannot
resolve.</li>
<li>Ren et al. (2023): EBD swarm of 2-3 October 2012; Dziak et al. (1996): EBD T-wave swarm in 1994. Braunmiller &amp;
Nabelek (2008): low seismic coupling in the extensional areas. McGuire et al. (2005, 2012), Roland &amp; McGuire
(2009), Lohman &amp; McGuire (2007): swarms at barriers and step-overs on fast transforms and in continental step-overs.</li>
<li>What is new: a pre-registered along-strike test of swarm share against step-over class with a spatial null, on an
oceanic transform. This is a method contribution with an inconclusive outcome, not a geoscience finding.</li>
<li>References added at verification (checked against Crossref or the meeting page, Mon Nov 30 2026): Lange, D., Ren, Y.,
&amp; Grevemeyer, I. (2026), JGR Solid Earth 131, e2025JB031584, doi:10.1029/2025JB031584; Materna, K., Taira, T., &amp;
Burgmann, R. (2018), Aseismic transform fault slip at the Mendocino Triple Junction from characteristically repeating
earthquakes, GRL 45, 699-707, doi:10.1002/2017GL075899; Journeau, C., et al. (2025), EGU General Assembly, EGU25-14331;
Liu, M., Liu, H., &amp; Tan, Y. J. (2026), EGU General Assembly, EGU26-3364. Gong et al. (2026) and Journeau et al. (2026)
as in RULES 18.</li>
</ul>

<h2>7. Manuscript bullets</h2>
<ul>
<li>Methods: pre-registered test (RULES commit {pre[:8]}): releasing step-overs on the Blanco coded from published
morphology and mechanisms (GD, CAS, SUR releasing; EBD excluded as disputed; WBD non-releasing); 5 km bins; swarm share
M1 (Q1 definitions); circular-shift null; OBS years 2012-09 to 2015-09.</li>
<li>Result: no detectable difference in swarm share between releasing step-overs and the rest of the Blanco: M1
{P(A['mean_M1_R'],1)} % against {P(A['mean_M1_N'],1)} % (Delta {P(A['delta'],1)} pp; two-sided circular-shift p =
{P(A['p_two'])}; zone-block bootstrap 95 % interval {P(zb['lo'],0)} to {S(zb['hi'],0)} pp).</li>
<li>Result: the negative point estimate comes from the Gorda Depression, nearly swarm-free ({P(pz['GD']['mean_M1'],1)} %)
and mostly single events ({P(zp['GD']['singles_frac'],0)} %), like the eastern 90 km of the Blanco around it
({P(ewr['0-90']['mean_M1'],1)} %).</li>
<li>Result: swarm share rises from east to west along the Blanco ({P(ewr['0-90']['mean_M1'],1)} % at s = 0-90 km to
{P(ewr['255-352']['mean_M1'],1)} % at s = 255-352 km).</li>
<li>Result: among families of 5 or more events, the swarm fraction is the same at releasing step-overs and elsewhere
({P(r['secondary']['S3']['frac_R'])} against {P(r['secondary']['S3']['frac_N'])}).</li>
<li>Discussion: creeping, repeater-hosting sections (Gorda Depression, Lange et al. 2026; eastern MFZ, Materna et al.
2018) are swarm-poor; aseismic slip alone does not predict swarm share.</li>
<li>Limitation: hypothesis formed after the Q1 segment contrast; 3 releasing zones; power at 10 pp on the real field
{P(ep.loc[10,'power_p05'])}; km-scale basins only; same 2012-2013 OBS data as Journeau et al. (2026) and Lange et al.
(2026).</li>
<li>Correction to the current draft (paper_sciadv/main.tex lines 189, 228, 318-322): do not call the West Blanco
strands "pull-apart basins". Braunmiller &amp; Nabelek (2008) state the WBD "is neither a pull-apart nor a spreading
ridge", and the 33-45 % swarm shares there sit on non-releasing stretches under this class rule. Replace "in the
pull-apart basins" with the strand names.</li>
<li>Remove or soften any sentence that links Blanco swarms to pull-apart geometry or clamping.</li>
<li>Do not quote the registered two-level interval ({P(A['boot2_lo'],1)} to {P(A['boot2_hi'],1)} pp) or the
"{int((cnt.delta<=0).sum())} of {len(cnt)} controls negative" count as evidence: the first treats correlated bins as
independent, the second repeats the GD confound.</li>
</ul>

<h2>8. Limitations</h2>
<ul>
<li>Prior exposure: the PI and coordinator saw the Q1 segment-level results and the Q1 0.2 degree cells along the
Blanco; strand-level swarm shares from earlier catalogs are in the manuscript; Journeau et al. (2026) report the
step-over concentration on the same data.</li>
<li>PI confirmation of the class rule was not obtained before the commit; option (a) was chosen by the finalising stage,
which knew the EBD and WBD are swarmy. Option (b) and the draft primary give Delta {P(v.loc['ebdR','delta'])} pp and are
not significant either.</li>
<li>Design: under the committed power model neither verdict was reachable. FAIL needed power &gt;= 0.80 (model:
{P(pinfo['POW_min_over_sigma_at_10pp'],3)}). PASS needed the N-bin mean at or below
{P(pc['N_mean_needed_for_delta_star'],1)} % (label-free ceiling from the clustered share of R bins,
{P(pc['capable_share_R_mean'],1)} %), against a base rate of {P(pc['s0_pct'],1)} %. Both facts were in power_info.json
before the real labels were read. A future gate should stop at the power commit when the label-free attainable effect
is below delta*, and decide then.</li>
<li>Power model: the committed simulation has a null spread of {P(min(pm0['sd_delta_at_0']),1)}-{P(max(pm0['sd_delta_at_0']),1)}
pp against {P(nul['sd'],1)} pp for the real circular-shift null, and a mean Delta at zero effect of
{P(min(pm0['mean_delta_at_0']),1)} to {P(max(pm0['mean_delta_at_0']),1)} pp (time-shuffle mean {P(pm0['tshuf_mean'],2)}
pp). The bin-mean metric has a structural negative offset for R bins, which hold fewer clustered events. The random-effect
SD should be set from the observed along-strike variance.</li>
<li>Bootstrap: the registered two-level interval treats bins as independent; with 3 R zones the zone-block interval
({P(zb['lo'],1)} to {S(zb['hi'],1)} pp) is the better guide. Future gates should register a block bootstrap by zone.</li>
<li>Spatial confound: swarm share has an east-west trend and GD sits in the swarm-poor east. The counted controls all
keep GD and do not test this. The local and detrended contrasts are post-hoc.</li>
<li>The GLM class coefficient ({P(A['glm_class_coef'])} +- {P(A['glm_class_se'])} logit) ignores along-strike correlation
and is not a valid significance test; it is reported only.</li>
<li>Scale: km-scale basins only; sub-km step-overs and rupture barriers (Gong et al. 2026) need waveform double-difference
relocation (D-B048 path).</li>
<li>The class rule rests on three counted sources, one (Embley &amp; Wilson 1992) read only through the texts citing it.
Our zones are narrower than B&amp;N's longitudes for the GD and the Cascadia-Surveyor normal-faulting segment
(variant V4: Delta {P(v.loc['V4','delta'])} pp). The ComCat class check (S1) is marginal (Fisher p =
{P(sec['S1_all']['p_fisher_two'],3)}).</li>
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
<li>RULES 14 step 3 asked for the report script to be committed with the code before the real run. ngeo_blanco_report.py
and the driver run_ngeo_blanco.sh were first committed with the results (7a070cf3). The report reads only committed
tables and the test and common code did not change between {code_c[:8]} and 7a070cf3, so no verdict number depends on
them (RULES 17 item 6).</li>
<li>Post-hoc (after results): the window split of section 4.6 (ngeo_blanco_posthoc.py).</li>
<li>Post-hoc (verification stage): lon_to_s replaced by an explicit crossing search (RULES 17 item 7); the real run was
repeated and every table is byte-identical. The analyses of section 4.7 and the rewording of the verdict, summary,
claims, novelty and bullets (RULES 17 items 8-9).</li>
<li>No threshold, class, bin, control or rule was changed after the results were seen.</li>
</ul>

<h2>10. Reproduction</h2>
<p><code>cd /home/mdenolle/wt_blanco &amp;&amp; bash workflow/11_paper_plan/run_ngeo_blanco.sh "prereg power synthetic real verify report"</code>
and <code>python workflow/11_paper_plan/ngeo_blanco_posthoc.py</code> (pixi Python with
LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib). Seed 20261130. Tables:
data/paper_plan/ngeo_gates/blanco_bends/ (result.json, bins_primary.csv, controls_option_a.csv, controls_option_b.csv,
variants.csv, shift_null_primary.csv, power.csv, power_info.json, posthoc_zone_windows.csv, S8_mfz_bins10km.csv,
E1_strands.csv, verification.json, verification_power.csv, verification_trend.csv, prereg_geometry/,
verification_lenses/). Lens scripts: workflow/11_paper_plan/ngeo_blanco_verify_lenses/. Large:
/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/tables/ and verify_*/.</p>

<h2>11. Verification</h2>
<p>Three adversarial lenses (data, statistics, novelty and hostile referee) ran Mon Nov 30 07:08-07:15 PST 2026 with
their own code; none touched the repository, RULES or report. None refuted the result; each rated its issues minor. The
data and statistics lenses rebuilt the primary numbers from raw files with their own frame, distance, binning, class
map, null, bootstrap and GLM code and matched every headline value. Differences found: the one-level family bootstrap
gave {esc('-14.6 to +1.7')} pp against the report's {P(A['boot1_lo'],1)} to {P(A['boot1_hi'],1)} pp (other random draws,
not an error); the report's family 435 count ({int(phf0.events)}) is the count inside the EBD zone, out of 631 primary
members. No computational error affecting any number was found. One latent code fragility (lon_to_s) was fixed at the
root with identical outputs.</p>
{table(vrows, ["lens", "issue", "done"], ["lens", "issue", "what was done (and judgement)"], left=("lens", "issue", "done"))}

<h2>12. Nature Geoscience assessment</h2>
<ul>
<li>Headline-level: no. The result is a non-detection, and the one sharp observation (a nearly swarm-free Gorda
Depression in a swarm-poor eastern Blanco) is descriptive and post-hoc in its framing.</li>
<li>General: no. One fault, 3 releasing zones, 3 years of OBS data, a hypothesis formed after Q1, and no out-of-sample
transform.</li>
<li>Decisive: no. Under the committed design neither PASS nor FAIL was reachable; the zone-block interval
({P(zb['lo'],0)} to {S(zb['hi'],0)} pp) spans the effect of interest.</li>
<li>What a referee would attack: (1) power and design, in the numbers above; (2) the GD confound and the east-west
trend; (3) the EBD and WBD class choices, made by people who had seen swarm maps; (4) prior work on the same deployment
(Journeau et al. 2026; Lange et al. 2026; Kuna et al. 2019); (5) scale, against the 100-400 m step-overs of Gong et al.
(2026); (6) a metric that tracks how clustered the catalog is (ZBZ parameters, catalog version) more than release style;
(7) mechanism: clamping, fluids and magmatism cannot be separated even with a PASS.</li>
<li>Decision: test 2 does not pass. Under D-B118 the journal choice rests on the Gorda depth test. The Blanco material
belongs in the Science Advances paper as Methods and Extended Data (pre-registered negative test, east-west structure,
WBD wording correction).</li>
<li>Next steps that could make a general claim: out-of-sample transforms with OBS catalogs (Gofar, Discovery,
Siqueiros); a family-level metric (S3) whose ceiling is not set by the clustered share; waveform double-difference
relocation of Blanco families; a catalog-independence run on the Zhou et al. (2024) or Journeau et al. (2026) catalogs
with its own pre-registration.</li>
</ul>

<h2>Power table (pre-registered, label-free)</h2>
{table(pw, ["delta_pp", "delta_attained_pp", "sigma", "p_R", "p_N", "mean_delta_sim", "power", "reject_rate"],
       ["target delta (pp)", "attained (pp)", "sigma (logit)", "p_R", "p_N", "mean simulated Delta", "power", "p <= 0.05 rate"],
       nd={"power": 3, "reject_rate": 3})}
"""
    html = page("Blanco bends gate", body, "Pre-registered test of swarm share at releasing step-overs on the Blanco "
                "transform (D-B118 gate 2)")
    out = G.BIG / "report.html"
    out.write_text(html)
    (G.OUT / "report.html").write_text(html)
    print(out, len(html) // 1024, "kB")


if __name__ == "__main__":
    main()
