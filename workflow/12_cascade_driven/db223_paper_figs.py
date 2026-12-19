#!/usr/bin/env python3
"""D-B223: the figures of the paper draft (HTML), one style, big fonts (21 pt or more on figures 14 in wide).

Reads tables and labels that already exist (FINAL_DB223 labels and shares, D-B212/D-B213/D-B218 tables) and the Blanco /
Gorda Ridge axes with perpendicular step-overs (db223_axes.py). Epicentres only, no offshore depth (D-B211). Writes PNGs to
/wd1 (private); code only in git.   python db223_paper_figs.py [--figs F1,F3]"""
import argparse
import runpy
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "11_paper_plan")]
import db212_science_figs as G                      # basemap, pb2002 and trace helpers
import db223_axes as AX
from db228_faults import faults, FC                  # D-B228: mapped faults on the maps
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

R = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/"
OUT = Path("/wd1/mdenolle_data/paper_plan/paper_draft_1218/figs")
OL = Path("/wd1/mdenolle_data/paper_plan/paper_outline_1218")
FS = 21
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 4, "axes.labelsize": FS + 1, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "legend.fontsize": FS - 1, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 120,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
BLUE, VERM, GREEN, PURP, GOLD, INK = "#0072B2", "#D55E00", "#009E73", "#8C6BB1", "#E69F00", "#222222"
PBRED = "#c00000"
AXC = "#FFD400"                                     # the new boundary, drawn over a black casing
BOX = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(name)


def labels(arm="v4B_v4BM"):
    e = pd.read_parquet(R + f"minimal/FINAL_DB223/{arm}/events_labels.parquet")
    e = e[e.set == "L"].copy()
    e["day"] = pd.Timestamp("2010-01-01") + pd.to_timedelta(e.tday, unit="D")
    return e


def epic():
    e = pd.read_parquet(R + "ingest/v4B_events.parquet", columns=["lon", "lat", "is_earthquake_v4b", "spatial_sigma_km"])
    return e[e.is_earthquake_v4b.astype(bool)]


def mfz_xy():
    a = pd.read_csv(R + "FINAL_DB212/plate_boundaries/plate_axes_v4B.csv")
    a = a[(a.selection == "v4B p80") & (a.section == "MFZ0")]
    return a[["lon", "lat"]].to_numpy()


def meet(p, q, a, b):
    """Point where the line through p, q meets the line through a, b (lon, lat; short distances)."""
    t = np.linalg.solve(np.c_[q - p, a - b], a - p)
    return p + t[0] * (q - p)


def boundary(ax, code, lw=5):
    sec, ends, steps, _ = AX.build(code)
    pts = [p for pair in ends for p in pair]
    lo, la = sec.lonlat(*np.array(pts).T)
    if code == "GR":                                # corners: the ridge line ends on the two transforms (drawing only)
        P, m = np.c_[lo, la], mfz_xy()
        bs, be, _, _ = AX.build("BL")
        e0, e1 = [np.array(bs.lonlat(*z)) for z in be[0]]
        P[0], P[-1] = meet(P[0], P[1], m[0], m[-1]), meet(P[-2], P[-1], e0, e1)
        print("GR corners", P[0].round(3), P[-1].round(3), "from", np.round([lo[0], la[0], lo[-1], la[-1]], 3))
        lo, la = P.T
    ax.plot(lo, la, color="k", lw=lw + 2.6, solid_joinstyle="miter", solid_capstyle="butt", zorder=8)
    ax.plot(lo, la, color=AXC, lw=lw, solid_joinstyle="miter", solid_capstyle="butt", zorder=9)
    return sec, ends, steps


def mfz_line(ax, lw=5):
    m = mfz_xy()
    ax.plot(*m.T, color="k", lw=lw + 2.6, zorder=8)
    ax.plot(*m.T, color=AXC, lw=lw, zorder=9)


def newlines(ax, lw=5):
    """D-B225: the new boundary lines, read from the product plate_boundaries_v4B_1218."""
    d = pd.read_csv("/wd1/mdenolle_data/paper_plan/plate_boundaries_v4B_1218/plate_boundaries_v4B_vertices.csv")
    for _, q in d.groupby("line_id", sort=False):
        ax.plot(q.lon, q.lat, color="k", lw=lw + 2.4, zorder=8, solid_capstyle="butt")
        ax.plot(q.lon, q.lat, color=AXC, lw=lw, zorder=9, solid_capstyle="butt")


def degfmt(ax):
    ax.xaxis.set_major_formatter(lambda x, p: f"{abs(x):g}°W")
    ax.yaxis.set_major_formatter(lambda y, p: f"{y:g}°N")
    ax.set_xlabel("")
    ax.set_ylabel("")


# ------------------------------------------------------------------ Fig. 1
def fig1():
    import s1_common as C
    e = C.load_events(R + "s1_v4b/input_v4BM/v4B_s1_input.csv")
    shot = pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv")                  # D-B224: airgun shots are not earthquakes
    isshot = pd.Series(list(zip(e.lat.round(4), e.lon.round(4))), index=e.index).isin(set(zip(shot.lat.round(4), shot.lon.round(4)))) & e.tday.between(914, 918)
    print("airgun shots taken out", int(isshot.sum()))
    e = e[~isshot]
    T = [("ridges", ["AX", "JR", "EN", "EXR", "GR"], VERM), ("transforms", ["BL", "MFZ", "SOV"], BLUE),
         ("plate interiors", ["GP", "JP", "EXP"], GREEN), ("triple junction", ["MTJ"], PURP),
         ("subducting slab and forearc", ["GS", "IS", "SIF", "FA"], "#B8860B"), ("arc and inland crust", ["CAS", "MSH", "PU", "OC", "NAPA"], "#6b6b6b")]
    st = pd.read_csv("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv")
    st = st[(st.in_ver5.astype(str) == "True") | (st.in_v6.astype(str) == "True")].drop_duplicates(["network", "station"])
    bb = (-131.6, -120.8, 39.3, 51.0)
    fig, ax = plt.subplots(figsize=(14, 19.5))
    G.basemap(ax, bb, step=4)
    for n, s, c in T[::-1]:
        q = e[e.seg.isin(s)]
        ax.scatter(q.lon, q.lat, s=2.2, color=c, lw=0, alpha=0.6, rasterized=True, zorder=3)
    G.pb2002(ax, bb, color=PBRED, lw=2.2, zorder=4)
    newlines(ax, 4)
    sea = st.seafloor.astype(str) == "True"
    inb = st.lon.between(*bb[:2]) & st.lat.between(*bb[2:])
    ax.scatter(st.lon[inb & ~sea], st.lat[inb & ~sea], marker="^", s=34, fc="white", ec="k", lw=0.8, zorder=5)
    ax.scatter(st.lon[inb & sea], st.lat[inb & sea], marker="o", s=52, fc="k", ec="white", lw=1.0, zorder=6)
    for t, x, y in [("Explorer\nplate", -129.15, 49.75), ("Juan de\nFuca Ridge", -130.45, 47.1), ("Axial", -130.95, 46.0), ("Blanco transform", -129.75, 43.1),
                    ("Gorda\nRidge", -128.5, 41.85), ("Gorda plate", -126.2, 41.6), ("Mendocino transform", -128.0, 39.95),
                    ("Triple\njunction", -125.15, 39.68), ("Juan de Fuca\nplate", -127.4, 46.0), ("Cascade\narc", -121.72, 43.4)]:
        ax.text(x, y, t, fontsize=FS + 1, weight="bold", ha="center", va="center", zorder=12, bbox=BOX)
    h = [Line2D([], [], marker="o", lw=0, ms=14, color=c, label=n) for n, _, c in T]
    h += [Line2D([], [], marker="o", lw=0, ms=10, mfc="k", mec="white", label=f"seafloor station ({int((inb & sea).sum())})"),
          Line2D([], [], marker="^", lw=0, ms=10, mfc="white", mec="k", label=f"land station ({int((inb & ~sea).sum())})"),
          Line2D([], [], color=PBRED, lw=3, label="plate model PB2002"), Line2D([], [], color=AXC, lw=6, label="boundary from the earthquakes")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.035), ncol=2, frameon=False, fontsize=FS + 1)
    degfmt(ax)
    ax.set_title("Earthquakes 2010-2016 by plate setting")
    print("F1 events drawn", {n: int(e.seg.isin(s).sum()) for n, s, _ in T}, "all", len(e))
    save(fig, "F1_map")


# ------------------------------------------------------------------ Fig. 2
def fig2():
    bb = (-130.9, -124.2, 39.9, 44.95)
    e = epic()
    fig = plt.figure(figsize=(14, 22))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.15, 1], hspace=0.42)
    ax = fig.add_subplot(gs[0])
    G.basemap(ax, bb, step=3)
    q = e[e.lon.between(*bb[:2]) & e.lat.between(*bb[2:]) & (e.spatial_sigma_km <= G.P80_KM)]
    ax.scatter(q.lon, q.lat, s=1.6, color="k", alpha=0.25, lw=0, rasterized=True, zorder=2)
    faults(ax, bb, 1.3)                                                             # mapped faults
    G.pb2002(ax, bb, color=PBRED, lw=3.2, zorder=7)
    boundary(ax, "BL")
    boundary(ax, "GR")
    mfz_line(ax)
    for t, x, y in [("Blanco transform", -128.2, 44.35), ("Gorda Ridge", -128.45, 41.5), ("Mendocino transform", -126.4, 40.12), ("Gorda plate", -125.95, 41.6),
                    ("Cascadia\nDepression", -127.75, 43.98), ("Escanaba\nTrough", -128.4, 40.95)]:
        ax.text(x, y, t, fontsize=FS + 2 if "\n" not in t else FS, weight="bold" if "\n" not in t else "normal", ha="center", va="center", zorder=12, bbox=BOX)
    ax.annotate("", (-128.6, 43.79), (-128.05, 43.94), arrowprops=dict(arrowstyle="-|>", lw=2.5, color="k"), zorder=11)
    ax.legend(handles=[Line2D([], [], color=AXC, lw=6, label="boundary from the earthquakes (this catalog)"), Line2D([], [], color=PBRED, lw=3.5, label="plate model PB2002"),
                       Line2D([], [], color=FC, lw=2.5, label="mapped fault (USGS)"), Line2D([], [], marker="o", lw=0, color="k", ms=6, label="earthquake")], loc="upper center", bbox_to_anchor=(0.45, -0.045), ncol=1, frameon=False, labelspacing=0.25)
    degfmt(ax)
    ax.set_title("a  Plate boundaries drawn from the earthquakes")
    o = pd.read_csv(R + "FINAL_DB212/plate_boundaries/offsets_v61_vs_v4B.csv")
    o = o[(o.selection == "v4B p80")].set_index(["section", "span"])
    K = [("BL", "section", "Blanco, whole\n(north +)"), ("BL", "segment 1", "Blanco Ridge\nstrand"), ("MFZ", "section", "Mendocino, whole\n(north +)"),
         ("GR", "segment 0", "Gorda Ridge, south\nend (east +)"), ("GR", "segment 1", "Gorda Ridge,\nEscanaba Trough"), ("GR", "segment 2", "Gorda Ridge,\nfarther north")]
    a = fig.add_subplot(gs[1])
    for i, (s, sp, n) in enumerate(K):
        r = o.loc[(s, sp)]
        for pre, c, mk, d in (("v4B", BLUE, "o", -0.13), ("v61", "#777777", "s", 0.17)):
            v, lo, hi = r[f"{pre}_O_km"], r[f"{pre}_lo"], r[f"{pre}_hi"]
            a.errorbar(v, i + d, xerr=[[v - lo], [hi - v]], fmt=mk, ms=13 if pre == "v4B" else 10, color=c, lw=3.5, capsize=0,
                       label=("this catalog" if pre == "v4B" else "comparison catalog (NonLinLoc)") if i == 0 else None)
    a.axvline(0, color=PBRED, lw=3)
    a.text(0.35, -0.82, "PB2002", color=PBRED, fontsize=FS, va="center")
    a.set_yticks(range(len(K)), [k[2] for k in K])
    a.set_ylim(len(K) - 0.45, -1.15)
    a.set_xlabel("distance from PB2002 (km), 95 % interval")
    a.grid(axis="x", color="0.9")
    a.set_axisbelow(True)
    a.legend(loc="upper right", frameon=False)
    a.set_title("b  How far the plate model is from the earthquakes")
    save(fig, "F2_boundaries")


# ------------------------------------------------------------------ Fig. 3
def strand_frame():
    """Rotation of the Blanco (s, u) frame onto the mean strike of the four strands."""
    sec, ends, steps, az = AX.build("BL")
    w = np.array([np.hypot(*(q - p)) for p, q in ends])
    th = np.average([np.arctan2(*(q - p)[::-1]) for p, q in ends], weights=w)
    c, s = np.cos(th), np.sin(th)
    y0 = ends[0][0] @ [-s, c]

    def rot(p):
        p = np.asarray(p, float)
        return p[..., 0] * c + p[..., 1] * s, -p[..., 0] * s + p[..., 1] * c - y0
    return sec, ends, steps, rot


def fig3():
    sec, ends, steps, rot = strand_frame()
    bb = (-130.75, -126.35, 42.72, 44.82)
    fig = plt.figure(figsize=(14, 23))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.75, 1.05, 1.0], hspace=0.27)
    ax = fig.add_subplot(gs[0])
    G.basemap(ax, bb, step=1)
    e = epic()
    q = e[e.lon.between(*bb[:2]) & e.lat.between(*bb[2:]) & (e.spatial_sigma_km <= G.P80_KM)]
    ax.scatter(q.lon, q.lat, s=2, color="k", alpha=0.3, lw=0, rasterized=True, zorder=2)
    G.pb2002(ax, bb, color=PBRED, lw=3.2, zorder=7)
    boundary(ax, "BL", lw=5)
    for t, xy, tx in [("Cascadia Depression", (steps[1]["p0"] + steps[1]["p1"]) / 2, (-127.75, 44.22)), ("western step-over", (steps[2]["p0"] + steps[2]["p1"]) / 2, (-128.85, 44.6)),
                      ("Gorda Depression\n(tentative)", (steps[0]["p0"] + steps[0]["p1"]) / 2, (-126.97, 43.62))]:
        lo, la = sec.lonlat(*xy)
        ax.annotate(t, (float(lo), float(la)), tx, fontsize=FS, ha="center", va="center", bbox=BOX, zorder=13, arrowprops=dict(arrowstyle="-|>", lw=2.5, color="k", shrinkB=4))
    ax.text(-127.95, 43.13, "Blanco Ridge", fontsize=FS + 1, weight="bold", rotation=-22, ha="center", va="center", bbox=BOX, zorder=12)
    ax.text(-130.27, 44.1, "Juan de Fuca\nRidge", fontsize=FS, ha="center", va="center", bbox=BOX, zorder=12)
    ax.text(-127.25, 42.83, "Gorda Ridge", fontsize=FS, ha="center", va="center", bbox=BOX, zorder=12)
    ax.legend(handles=[Line2D([], [], color=AXC, lw=6, label="boundary from the earthquakes"), Line2D([], [], color=PBRED, lw=3.5, label="plate model PB2002")], loc="lower left", framealpha=0.92)
    ax.set_xticks(range(-130, -126))
    ax.set_yticks([43, 43.5, 44, 44.5])
    degfmt(ax)
    ax.set_title("a  Blanco transform: strands and perpendicular step-overs")
    # b: picks in the frame of the strands
    a = fig.add_subplot(gs[1])
    p = pd.read_csv(R + "FINAL_DB212/plate_boundaries/picks_v4B.csv")
    p = p[(p.section == "BL") & (p.catalog == "v4B p80") & (p.used.astype(str) == "True")]
    x, y = rot(np.c_[p.s_km, p.pick_u_km])
    a.errorbar(x, y, yerr=p.sig_boot_km, fmt="o", ms=9, color=INK, lw=2, zorder=5, label="earthquake axis, every 5 km")
    X, Y = rot(np.array([z for pair in ends for z in pair]))
    a.plot(X, Y, color="k", lw=7.6, solid_joinstyle="miter", zorder=3)
    a.plot(X, Y, color=AXC, lw=5, solid_joinstyle="miter", zorder=4, label="strands and step-overs")
    sp, up = G.pb2002_in_frame("BL")
    sp = np.where(sp > 3, sp, np.nan)
    a.plot(*rot(np.c_[sp, up]), color=PBRED, lw=3.2, label="PB2002")
    for k, y_ in ((0, -3.2), (1, 4.5), (2, 15.5)):
        m, _ = rot((steps[k]["p0"] + steps[k]["p1"]) / 2)
        a.text(m + 5, y_, f"{steps[k]['length_km']:.0f} km", ha="left", va="center", fontsize=FS + 2, weight="bold", zorder=7)
    a.set_ylabel("km across the strands\n(north +)")
    a.set_ylim(-9, 45)
    a.legend(loc="upper left", frameon=False, fontsize=FS - 1)
    a.grid(axis="y", color="0.92")
    a.set_title("b  Seen along the strands: flat strands, upright step-overs")
    # c: swarm share, 10 km bins in the same frame
    d = fig.add_subplot(gs[2], sharex=a)
    L = labels()
    L = L[L.seg == "BL"]
    s, u = sec.su(L.lon.values, L.lat.values)
    L["x"], yy = rot(np.c_[s, u])
    near = np.interp(L.x, X, Y)
    L = L[np.abs(yy - near) <= 15]
    L["b"] = (L.x // 10) * 10 + 5
    h = L.groupby("b").agg(n=("ID", "size"), r1=("label", lambda v: 100 * (v == "swarm").mean()), r2=("label_r2", lambda v: 100 * (v == "swarm").mean()))
    h = h[h.index > 0]
    ok = h.n >= 20
    d.bar(h.index[ok], h.r1[ok], width=9, color=VERM, label="swarm share, rule 1")
    d.plot(h.index[ok], h.r2[ok], "_", color="k", ms=19, mew=4, label="rule 2")
    d.plot(h.index[~ok], np.full((~ok).sum(), -5), "x", color="0.5", ms=11, mew=2.5, label="under 20 events")
    for k in range(3):
        m, _ = rot((steps[k]["p0"] + steps[k]["p1"]) / 2)
        d.axvline(m, ymax=0.8, color="0.35", lw=2, ls=(0, (4, 3)), zorder=0)
    d.set_ylim(-10, 100)
    d.set_xlim(-6, 358)
    d.set_ylabel("swarm share (%)")
    d.set_xlabel("distance along the strands from the east end (km)")
    h_, l_ = d.get_legend_handles_labels()
    o_ = sorted(range(len(l_)), key=lambda i: ("rule 1" not in l_[i], "rule 2" not in l_[i]))
    d.legend([h_[i] for i in o_], [l_[i] for i in o_], loc="upper left", frameon=False, ncol=3, columnspacing=1.0, handletextpad=0.5)
    d.set_title("c  Where the swarms are")
    print("F3 events within 15 km of the strands", len(L), "bins", len(h))
    save(fig, "F3_blanco")


# ------------------------------------------------------------------ Fig. 4
def fig4():
    F = pd.read_csv(R + "minimal/FINAL_DB223/final_shares.csv")
    groups = [("ridges", [("GR", "Gorda Ridge"), ("AX", "Axial Seamount"), ("JR", "Juan de Fuca Ridge *")]), ("transforms", [("BL", "Blanco"), ("MFZ", "Mendocino")]),
              ("plate interiors", [("GP", "Gorda plate"), ("EXP", "Explorer plate *")]), ("subduction", [("GS", "Gorda slab"), ("MTJ", "Triple junction")])]
    arms = [("v4B_v4BM", BLUE, "o", 15, 5, "this catalog, its magnitudes (main)"), ("v4B", "#56B4E9", "s", 9, 2.6, "this catalog, our local magnitudes"),
            ("v6.3", "#999999", "^", 10, 2.6, "comparison catalog 1 (NonLinLoc)"), ("v6.1", "#555555", "v", 10, 2.6, "comparison catalog 2 (NonLinLoc)")]
    fig, axs = plt.subplots(1, 2, figsize=(15, 15.5), sharey=True, gridspec_kw=dict(wspace=0.07))
    for ax, rule in zip(axs, (1, 2)):
        y, yt, yl = 0.0, [], []
        for g, segs in groups:
            ax.axhspan(y - 0.95, y - 0.42, color="0.92", lw=0)
            if rule == 1:
                ax.text(1, y - 0.68, g, weight="bold", va="center", fontsize=FS + 1)
            for s, n in segs:
                for k, (arm, c, mk, ms, lw, lab) in enumerate(arms):
                    r = F[(F.arm == arm) & (F.seg == s) & (F.rule == rule)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    yy = y - 0.21 + 0.17 * k
                    v = 100 * r.swarm
                    ax.errorbar(v, yy, xerr=[[v - 100 * r.swarm_lo], [100 * r.swarm_hi - v]], fmt=mk, ms=ms, color=c, lw=lw, zorder=5, label=lab if (s == "GR" and rule == 1) else None)
                    if k == 0:
                        ax.plot([100 * r.shuf_swarm_median] * 2, [y - 0.36, y + 0.42], color=VERM, lw=4, zorder=3, label="main catalog, times shuffled" if (s == "GR" and rule == 1) else None)
                yt.append(y)
                yl.append(n)
                y += 1
            y += 0.62
        ax.set_yticks(yt, yl)
        ax.set_ylim(y - 1.05, -1.05)
        ax.set_xlim(-2, 62)
        ax.set_xticks([0, 20, 40, 60])
        ax.grid(axis="x", color="0.88")
        ax.set_axisbelow(True)
        ax.set_xlabel("swarm share (%)")
        ax.set_title(f"rule {rule}")
        ax.tick_params(axis="y", length=0)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.45, 0.055), ncol=2, frameon=False, fontsize=FS)
    save(fig, "F4_swarm_share")


# ------------------------------------------------------------------ Fig. 5
def fig5():
    L = labels()
    ns = {}
    src = (OL / "along_strike_shares.py").read_text().split("rows, bins = [], []")[0]
    exec(src, ns)
    P = [("BL", "Blanco transform", "km from east", True), ("GR", "Gorda Ridge", "km from south", True), ("MFZ", "Mendocino transform", "km from west", True),
         ("GP", "Gorda plate", "latitude (°N)", False), ("GS", "Gorda slab", "latitude (°N)", False)]
    C_ = [("background", "single event", "0.62", 5), ("multiplet", "2-4 events", "#56B4E9", 14), ("mainshock-aftershock", "mainshock-aftershock", GOLD, 24),
          ("swarm", "swarm", "#B2182B", 24), ("persistent source", "persistent source", PURP, 24)]
    fig, axs = plt.subplots(5, 1, figsize=(14, 23), sharex=True, gridspec_kw=dict(height_ratios=[1.35, 1.1, 1, 1, 1], hspace=0.28))
    for ax, (s, n, yl, along) in zip(axs, P):
        e = L[L.seg == s].copy()
        if along:
            y, d, _ = ns["project"](e, s)
            e["y"] = y
            e = e[d <= 15]
        else:
            e["y"] = e.lat
        for k, _, c, z in C_:
            q = e[e.label == k]
            ax.scatter(q.day, q.y, s=z, color=c, lw=0, alpha=0.9 if z > 6 else 0.7, rasterized=True, zorder=3 if z > 20 else 2)
        sh = 100 * (L[L.seg == s].label == "swarm").mean()
        ax.set_title(f"{n}: {sh:.0f} % in swarms")
        ax.set_ylabel(yl)
        ax.grid(axis="x", color="0.9")
        ax.set_axisbelow(True)
    axs[-1].set_xlim(pd.Timestamp("2012-08-01"), pd.Timestamp("2015-09-15"))
    axs[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.legend(handles=[Line2D([], [], marker="o", lw=0, ms=13, color=c, label=l) for _, l, c, _ in C_], loc="upper center", bbox_to_anchor=(0.5, 0.085), ncol=3, frameon=False, fontsize=FS)
    save(fig, "F5_time")


# ------------------------------------------------------------------ Fig. 6
def fig6():
    W = Path("/wd1/mdenolle_data/paper_plan/relocation_experiments_1218")
    g = runpy.run_path(str(W / "check_bl2012_expansion.py"))
    a, w, same, gc, t0 = g["a"], g["w"], g["same"], g["gc"], g["t0"]
    sets = [("Cross-correlation\nrelocation", gc.lat.values, gc.lon.values), ("Comparison catalog\n(NonLinLoc)", a.lat[same].values, a.lon[same].values),
            ("This catalog\n", w.latitude[same].values, w.longitude[same].values)]
    t = a.t[same]
    k = ((t >= t0) & (t <= t0 + pd.Timedelta("24h"))).values
    h = ((t - t0).dt.total_seconds().values / 3600)[k]
    fig, ax = plt.subplots(2, 3, figsize=(16, 13.5), constrained_layout=True, sharey="row")
    for j, (name, la, lo) in enumerate(sets):
        X = g["local_xyz"](la[k], lo[k], np.zeros(k.sum()), g["lat0"], g["lon0"])[:, :2]
        o = np.argsort(h)
        X = X - np.median(X[o[:5]], axis=0)
        r = np.hypot(*X.T)
        sc = ax[0, j].scatter(*X.T, c=h, cmap="viridis", s=60, vmin=0, vmax=24, edgecolor="white", linewidth=0.5)
        ax[0, j].plot(0, 0, marker="*", ms=30, mfc="white", mec="black", mew=2)
        ax[0, j].set(xlim=(-7, 7), ylim=(-7, 7), aspect="equal", xlabel="km east", title=name)
        tb, rb = g["envelope"](h * 3600, r * 1000)
        ax[1, j].scatter(h, r, s=36, color="0.65", lw=0, label="event")
        ax[1, j].plot(tb / 3600, rb / 1000, "D", color="black", ms=12, label="front: 90th percentile")
        ax[1, j].set(xlim=(0, 24), ylim=(0, 8), xlabel="hours since the start", xticks=[0, 6, 12, 18, 24])
        n = int((np.abs(X) > 7).any(axis=1).sum()), int((r > 8).sum())
        if any(n):
            print("F6", name.replace("\n", " "), "outside map, above axis:", n)
    ax[0, 0].set_ylabel("km north")
    ax[1, 0].set_ylabel("km from the start point")
    ax[1, 0].legend(loc="upper left", frameon=False, borderpad=0, handletextpad=0.3)
    fig.colorbar(sc, ax=ax[0, :], label="hours since the start", shrink=0.8, ticks=[0, 6, 12, 18, 24])
    print("F6 events", int(k.sum()), "start", t0)
    save(fig, "F6_swarm_2012")


# ------------------------------------------------------------------ Fig. 7
def fig7():
    bb = (-125.95, -123.72, 39.98, 41.25)
    e, L, t = epic(), labels(), G.traces()
    fig, ax = plt.subplots(figsize=(14, 14.5))
    G.basemap(ax, bb, step=1)
    q = e[e.lon.between(*bb[:2]) & e.lat.between(*bb[2:]) & (e.spatial_sigma_km <= G.P80_KM)]
    ax.scatter(q.lon, q.lat, s=2, color="k", alpha=0.25, lw=0, rasterized=True, zorder=2)
    col = {"mainshock-aftershock": (GOLD, "mainshock-aftershock"), "swarm": ("#B2182B", "swarm"), "persistent source": (PURP, "persistent source near Fortuna")}
    for k, (c, _) in col.items():
        z = L[(L.label == k) & L.lon.between(*bb[:2]) & L.lat.between(*bb[2:])]
        ax.scatter(z.lon, z.lat, s=20, color=c, lw=0, alpha=0.9, zorder=4, rasterized=True)
    faults(ax, bb, 1.9)
    G.pb2002(ax, bb, color=PBRED, lw=3.2, zorder=5)
    tc = {"known fault": BLUE, "new candidate": GREEN, "artefact": "#7f7f7f"}
    z = t[t.mid_lon.between(*bb[:2]) & t.mid_lat.between(*bb[2:])]
    for _, r in z.iterrows():
        ax.plot([r.lon1, r.lon2], [r.lat1, r.lat2], color="white", lw=9, zorder=7, solid_capstyle="round")
        ax.plot([r.lon1, r.lon2], [r.lat1, r.lat2], color=tc[r.lit_class], lw=6, zorder=8, solid_capstyle="round")
    for n, x, y, ha in [("Mendocino transform", -125.55, 40.27, "center"), ("Cape\nMendocino", -123.98, 40.33, "center"), ("Gorda plate", -125.65, 41.16, "center"), ("Fortuna", -123.88, 40.67, "center")]:
        ax.text(x, y, n, fontsize=FS + 1, weight="bold", ha=ha, va="center", zorder=12, bbox=BOX)
    h = [Line2D([], [], color=tc[k], lw=7, label=v) for k, v in (("known fault", "line near a published boundary or fault"), ("new candidate", "line, nothing published near it"), ("artefact", "line, location artefact"))]
    h += [Line2D([], [], color=FC, lw=2.5, label="mapped fault (USGS)"), Line2D([], [], color=PBRED, lw=3.5, label="PB2002")] + [Line2D([], [], marker="o", lw=0, ms=14, color=c, label=v) for c, v in col.values()]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.045), ncol=2, frameon=False, fontsize=FS)
    ax.set_xticks([-125.5, -125, -124.5, -124])
    degfmt(ax)
    ax.set_title("Triple junction and southern forearc")
    print("F7 traces", z.lit_class.value_counts().to_dict())
    save(fig, "F7_triple_junction")


# ------------------------------------------------------------------ supplement
def figs1():
    p = pd.read_csv(R + "FINAL_DB212/plate_boundaries/picks_v4B.csv")
    p = p[(p.catalog == "v4B p80") & (p.used.astype(str) == "True")]
    sys.path.insert(0, str(OL))
    import os
    os.chdir(OL)
    from pb2002_offset import offset
    b = pd.read_csv(OL / "db223/along_strike_bins.csv")
    b = b[b.arm == "v4B_v4BM"]
    fig, axs = plt.subplots(2, 2, figsize=(15, 13.5), sharex="col", gridspec_kw=dict(width_ratios=[1.35, 1], hspace=0.12, wspace=0.3))
    for j, (s, t, xl, pos) in enumerate([("GR", "Gorda Ridge", "km from the south end", "east"), ("MFZ", "Mendocino transform", "km from the west end", "north")]):
        q = p[(p.section == s) & p.pick_u_km.notna()]
        o = [offset(x, y, s == "GR") for x, y in zip(q.lon, q.lat)]
        a = axs[0, j]
        a.axhline(0, color=PBRED, lw=3)
        a.errorbar(q.s_km, o, yerr=q.sig_boot_km.clip(upper=5), fmt="o", ms=10, color=BLUE, lw=2)
        a.set_ylim(-10, 27)
        a.set_ylabel(f"km {pos} of PB2002")
        a.set_title(t)
        a = axs[1, j]
        h = b[b.sec == s]
        ok = h.n >= 20
        a.bar(h.b[ok], h.r1[ok], width=9, color=VERM, label="swarm share, rule 1")
        a.plot(h.b[ok], h.r2[ok], "_", color="k", ms=17, mew=4, label="rule 2")
        a.plot(h.b[~ok], np.full((~ok).sum(), -5), "x", color="0.5", ms=11, mew=2.5, label="under 20 events")
        a.set_ylim(-10, 100)
        a.set_ylabel("swarm share (%)" if j == 0 else "")
        a.set_xlabel(xl)
        if j == 0:
            a.legend(loc="upper left", frameon=False, fontsize=FS - 1)
        for z in axs[:, j]:
            z.grid(axis="y", color="0.92")
            z.set_axisbelow(True)
    save(fig, "S1_along_strike")


def figs2():
    c = pd.read_csv("/wd1/mdenolle_data/paper_plan/v6.1/tables/circularity_contrasts.csv")
    c = c[c["var"] == "VpVs"]
    N = [("BL", "Blanco"), ("MFZ", "Mendocino transform"), ("GP", "Gorda plate"), ("MTJ", "Triple junction"), ("GS", "Gorda slab"), ("PU", "Puget"), ("CAS", "Cascade arc")]
    fig, a = plt.subplots(figsize=(14, 11.5))
    for k, l, col, mk, o in [("near-far", "near minus far from the boundary", BLUE, "o", -0.24), ("across", "one side minus the other", GOLD, "s", 0), ("along", "along strike, last third minus first", GREEN, "D", 0.24)]:
        for i, (s, _) in enumerate(N):
            r = c[(c.seg == s) & (c.contrast == k)].iloc[0]
            a.errorbar(r.D_real, i + o, xerr=2 * r.sigma_ens, fmt=mk, color=col, ms=13, lw=4, label=l if i == 0 else None)
    a.axvline(0, color="k", lw=2)
    a.axhline(4.5, color="0.5", ls=":", lw=2.5)
    a.text(0.0, 4.42, "  oceanic", transform=a.get_yaxis_transform(), ha="left", va="bottom", color="0.35")
    a.text(0.0, 4.58, "  on land", transform=a.get_yaxis_transform(), ha="left", va="top", color="0.35")
    a.set_yticks(range(len(N)), [n for _, n in N])
    a.set_ylim(len(N) - 0.45, -0.6)
    a.set_xlabel("difference in Vp/Vs (bars: 2 standard deviations)")
    a.grid(axis="x", color="0.9")
    a.set_axisbelow(True)
    a.legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=1, frameon=False)
    save(fig, "S2_vpvs")


def figs3():
    m = pd.read_csv(R + "FINAL_DB213/mfz_offset/mfz_offsets_by_catalog.csv")
    m = m[m.section_offset_km.notna() & m.section_n_bins.ge(2)]
    nm = {"v4B p80": "this catalog", "v6.1 S0": "comparison catalog (NonLinLoc)", "ComCat/ANSS": "ANSS ComCat", "NCAeqDD v201112.1": "Northern California\ndouble difference", "Niksejel 2026": "Niksejel & Zhang 2026",
          "Liu 2026 (2024 seq.)": "Liu et al. 2026, 2024 sequence", "Liu 2026 (2016 seq.)": "Liu et al. 2026, 2016 sequence"}
    print("S3", m.catalog.tolist())
    fig, a = plt.subplots(figsize=(14, 9.5))
    for i, r in enumerate(m.itertuples()):
        a.errorbar(r.section_offset_km, i, xerr=[[r.section_offset_km - r.section_lo], [r.section_hi - r.section_offset_km]], fmt="o", ms=15, lw=4.5, color=BLUE if i == 0 else "#666666")
    a.axvline(0, color=PBRED, lw=3)
    a.text(0.15, -0.72, "PB2002", color=PBRED, va="center")
    a.set_yticks(range(len(m)), [nm[c] for c in m.catalog])
    a.set_ylim(len(m) - 0.5, -1.05)
    a.set_xlim(-0.4, 12.4)
    a.set_xlabel("km north of PB2002 (95 % interval)")
    a.grid(axis="x", color="0.9")
    a.set_axisbelow(True)
    a.set_title("Mendocino transform in seven catalogs")
    save(fig, "S3_mendocino_catalogs")


FIGS = dict(F1=fig1, F2=fig2, F3=fig3, F4=fig4, F5=fig5, F6=fig6, F7=fig7, S1=figs1, S2=figs2, S3=figs3)
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", default=",".join(FIGS))
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ap.parse_args().figs.split(","):
        FIGS[f]()
