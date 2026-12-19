#!/usr/bin/env python3
"""D-B224 figures of the paper draft: northern boundaries (N1), fault end at Alvin Canyon (A1), airgun shots (S4). Style of db223_paper_figs."""
import sys
WANT = sys.argv[1].split(",") if len(sys.argv) > 1 else ["N1", "A1", "S4"]
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import db223_paper_figs as F
from db223_paper_figs import plt, Line2D, G, FS, BOX, PBRED, AXC, BLUE, VERM, GREEN, PURP, INK, save, degfmt, epic
import db224_north_boundaries as NB, db224_north_lines as NL
from db228_faults import faults, FC
from db224_alvin_labels import R as AR, G as GEO, zone
from db224_alvin_reloc import xy, KX
C = NB.C
CY = "#00D5E0"
SHOT = "/wd1/mdenolle_data/paper_plan/airgun_1218/"


def n1():
    bb = (-131.15, -127.15, 44.35, 49.75)
    fig = plt.figure(figsize=(16, 18.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.1)
    ax = fig.add_subplot(gs[0])
    G.basemap(ax, bb, step=3)
    e = epic()
    q = e[e.lon.between(*bb[:2]) & e.lat.between(*bb[2:]) & (e.spatial_sigma_km <= NB.P80)]
    ax.scatter(q.lon, q.lat, s=5, color="k", alpha=0.45, lw=0, rasterized=True, zorder=3)
    G.pb2002(ax, bb, color=PBRED, lw=3.2, zorder=5)
    for m in C.mapridges():
        p = np.array(m["xy"])
        if p[:, 1].max() > 44.45 and p[:, 1].min() < 50.5 and m["name"] != "Blanco A":
            ax.plot(*p.T, color="k", lw=4.2, zorder=6)
            ax.plot(*p.T, color=CY, lw=2.6, zorder=6.1)
    d = pd.read_csv(NB.OUT + "picks_north.csv")
    d = d[(d.catalog == "v4B p80") & (d.bin_km == 5) & d.used]
    for code in ("JRS", "JRN", "SOV"):
        sec, ends, steps, az, L, _ = NL.build(code)
        u = d[(d.section == code) & ~d.axial & (d.sig_km <= 5)]
        for k, (p, r) in enumerate(ends):
            if ((u.s_km > L[k]["s0"] - 3) & (u.s_km < L[k]["s1"] + 3)).sum() < 2 or (code == "JRN" and k == 0):
                continue
            lo, la = sec.lonlat(*np.array([p, r]).T)
            ax.plot(lo, la, color="k", lw=8.6, zorder=8, solid_capstyle="butt")
            ax.plot(lo, la, color=AXC, lw=6, zorder=9, solid_capstyle="butt")
        for x in steps:
            if x:
                lo, la = sec.lonlat(*np.array([x["p0"], x["p1"]]).T)
                ax.plot(lo, la, color="k", lw=8.6, zorder=8)
                ax.plot(lo, la, color=AXC, lw=6, zorder=9)
    u = d[d.section == "EN"]
    ax.scatter(u.lon, u.lat, s=150, marker="o", fc=AXC, ec="k", lw=2, zorder=10)
    for t, x, y in [("Cleft", -130.75, 44.72), ("Vance", -129.55, 45.35), ("Axial", -130.55, 45.95), ("Northern\nSymmetric", -128.72, 46.75), ("Endeavour", -128.35, 48.05), ("Sovanco\ntransform", -130.3, 48.62),
                    ("Explorer\nRidge", -130.75, 49.55), ("Nootka\nfault zone", -127.65, 48.5)]:
        ax.text(x, y, t, fontsize=FS + 1, weight="bold", ha="center", va="center", zorder=12, bbox=BOX)
    ax.legend(handles=[Line2D([], [], color=AXC, lw=7, label="boundary from the earthquakes"), Line2D([], [], color=AXC, marker="o", mec="k", mew=2, ms=13, lw=0, label="earthquake axis, too short for a line"),
                       Line2D([], [], color=PBRED, lw=3.5, label="plate model PB2002"), Line2D([], [], color=CY, lw=4, label="axis mapped on the seafloor"), Line2D([], [], marker="o", lw=0, color="k", ms=7, label="earthquake")],
              loc="upper center", bbox_to_anchor=(0.5, -0.035), ncol=1, frameon=False, labelspacing=0.3)
    degfmt(ax)
    ax.set_xticks(range(-131, -127))
    ax.set_title("a  Northern boundaries")
    o = pd.read_csv(NB.OUT + "offsets_north.csv")
    o = o[o.bin_km == 5].set_index(["section", "catalog"])
    K = [("JRS", "v4B p80", "Juan de Fuca Ridge,\nsouth of Axial"), ("JRN", "v4B p80", "Juan de Fuca Ridge,\nAxial to 47.5° N"), ("EN", "v4B p80", "Endeavour, south end"), ("EN", "Weekly 2013 (2003-2006)", "Endeavour, local array\n(Weekly et al. 2013)"), ("SOV", "v4B p80", "Sovanco transform\n(north +)")]
    a = fig.add_subplot(gs[1])
    for i, (s, c, n) in enumerate(K):
        r = o.loc[(s, c)]
        for pre, col, mk, dy in (("pb2002", BLUE, "o", -0.02), ("axis", GREEN, "s", 0.17)):
            v, lo, hi = r[f"off_{pre}"], r[f"off_{pre}_lo"], r[f"off_{pre}_hi"]
            a.errorbar(v, i + dy, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt=mk, ms=14, color=col, lw=4, label=("from PB2002" if pre == "pb2002" else "from the seafloor axis") if i == 0 else None)
        a.text(-25, i - 0.2, n, fontsize=FS, weight="bold", va="bottom", ha="left", bbox=dict(fc="white", ec="none", pad=2), zorder=5)
    a.axvline(0, color="0.35", lw=2.5)
    a.set_ylim(len(K) - 0.55, -0.75)
    a.set_xlim(-26, 12)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xlabel("distance (km, east +), 95 %")
    a.grid(axis="x", color="0.9")
    a.set_axisbelow(True)
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.075), frameon=False)
    a.set_title("b  Distance to each line")
    save(fig, "N1_north")


def a1():
    bb = (-125.5, -123.85, 44.12, 44.92)
    q = pd.read_parquet(AR + "results/labels_all.parquet")
    c = pd.read_parquet(AR + "results/relocated.parquet")
    fig = plt.figure(figsize=(14, 27))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.28, 1.0, 0.62, 0.34], hspace=0.3)
    ax = fig.add_subplot(gs[0])
    G.basemap(ax, bb, step=1)
    z = q[q.lon.between(*bb[:2]) & q.lat.between(*bb[2:])]
    w = z[(z.lon < -124.9)]
    z = z[z.lon >= -124.9]
    ax.scatter(w.lon, w.lat, s=14, color="0.45", lw=0, alpha=0.6, zorder=3)
    ax.scatter(z.lon, z.lat, s=26, color="k", lw=0, alpha=0.65, zorder=4)
    faults(ax, bb, 1.6, z=2.5)
    for k, col in (("797", VERM), ("798", PURP)):
        for L in GEO["faults"][k]["lines"]:
            ax.plot(*np.array(L).T, color="white", lw=7, zorder=5)
            ax.plot(*np.array(L).T, color=col, lw=4.5, zorder=6)
    tip = np.array(GEO["alvin_canyon"]["se_tip"])
    az = np.radians(112)
    far = tip + 22 * np.array([np.sin(az) / KX, np.cos(az) / 111.2])
    ax.plot([tip[0], far[0]], [tip[1], far[1]], color=VERM, lw=3.5, ls=(0, (2, 1.5)), zorder=6)
    T = pd.read_csv(AR + "results/orientation.csv").set_index("cid")
    for k, col, t, off in ((1, BLUE, "fault-end cluster", (-124.2, 44.2)), (2, GREEN, "northern cluster", (-124.15, 44.75)), (3, "#E69F00", "25 Jan 2013", (-124.93, 44.36))):
        ax.scatter(T.lon[k], T.lat[k], s=620, fc="none", ec="white", lw=7, zorder=7)
        ax.scatter(T.lon[k], T.lat[k], s=620, fc="none", ec=col, lw=4.5, zorder=8)
        ax.annotate(t, (T.lon[k], T.lat[k]), off, fontsize=FS, ha="center", va="center", bbox=BOX, zorder=12, arrowprops=dict(arrowstyle="-", lw=2.2, color="k", shrinkB=15))
    ax.scatter([-124.489, -124.300], [44.334, 44.664], marker="*", s=620, fc="#FFD400", ec="k", lw=1.6, zorder=9)
    ax.legend(handles=[Line2D([], [], marker="*", lw=0, ms=24, mfc="#FFD400", mec="k", label="M 4.9 and 4.7, 2004"), Line2D([], [], color=VERM, lw=3.5, ls=(0, (2, 1.5)), label="fault strike continued"), Line2D([], [], color=FC, lw=2, label="other mapped fault")], loc="lower left", framealpha=0.92, bbox_to_anchor=(0.1, 0.0))
    for t, x, y, r, col in [("Alvin Canyon fault", -125.02, 44.585, -20, VERM), ("Daisy Bank fault", -124.97, 44.815, -25, PURP), ("Stonewall", -124.465, 44.775, -80, FC)]:
        ax.text(x, y, t, fontsize=FS + 1, weight="bold", color=col, rotation=r, ha="center", va="center", zorder=12, bbox=BOX)
    ax.text(-123.955, 44.5, "coast", fontsize=FS, rotation=90, ha="center", va="center", color="0.25")
    degfmt(ax)
    ax.set_xticks([-125.5, -125, -124.5, -124])
    ax.set_yticks([44.2, 44.4, 44.6, 44.8])
    ax.set_title("a  Earthquakes 2010-2016 off central Oregon")
    sub = gs[1].subgridspec(1, 2, wspace=0.22)
    for j, (k, ttl) in enumerate(((1, "b  Fault-end cluster"), (2, "c  Northern cluster"))):
        a = fig.add_subplot(sub[j])
        g = c[(c.cid == k) & c.time.dt.year.isin([2012, 2015])]
        p = xy(g.lon, g.lat)
        yr = g.time.dt.year
        for v in (2012, 2015):                                  # RULES deviation 2: each year centred on its own median
            p[(yr == v).values] -= np.median(p[(yr == v).values], 0)
        m = np.zeros(2)
        for lab, sel, col in (("2012", yr == 2012, BLUE), ("2015", yr == 2015, VERM)):
            s = sel.values
            if s.any():
                a.errorbar(*(p[s] - m).T, xerr=g.madH[s], yerr=g.madH[s], fmt="none", ecolor=col, alpha=0.4, lw=1.8, zorder=2)
                a.scatter(*(p[s] - m).T, s=70 * 2.2 ** (g.mag[s] - 1), fc=col, ec="white", lw=1.2, alpha=0.9, zorder=3, label=f"{lab} ({s.sum()})")
        st = np.radians(112 if k == 1 else 117)
        h = 1.45 if k == 1 else 2.1
        o = np.array([0, -0.78 * h])
        v = 0.45 * h * np.array([np.sin(st), np.cos(st)])
        a.plot(*np.array([o - v, o + v]).T, color=VERM if k == 1 else PURP, lw=5)
        a.text(o[0] - v[0] - 0.02 * h, o[1] - 0.02 * h, "strike of\nthe fault", fontsize=FS - 1, ha="right", va="center", color=VERM if k == 1 else PURP)
        a.set_xlim(-h, h)
        a.set_ylim(-h, h)
        a.set_aspect("equal")
        a.grid(color="0.92")
        a.set_axisbelow(True)
        a.set_xlabel("km east of the centre")
        if j == 0:
            a.set_ylabel("km north of the centre")
        a.legend(loc="upper left" if k == 1 else "upper right", frameon=False, handletextpad=0.1, borderpad=0.1, fontsize=FS - 1)
        a.set_title(ttl)
    a = fig.add_subplot(gs[2])
    s = q[q.zone == "S"]
    for ty, col, n in (("background", "0.55", "background"), ("multiplet", "#56B4E9", "cluster of 2 to 4"), ("mainshock-aftershock", GREEN, "mainshock-aftershock"), ("swarm", VERM, "swarm (rule 1)")):
        g = s[s.type1 == ty]
        a.scatter(g.t, g.M, s=85, color=col, ec="white", lw=0.8, label=n, zorder=3)
    f = pd.read_csv(SHOT + "airgun_flags_v4B.csv")
    f["zone"] = zone(f)
    f = f[f.zone == "S"]
    a.scatter(pd.to_datetime(f.time, utc=True), f.magnitude, s=60, marker="x", color="k", lw=2, label=f"airgun shots, removed ({len(f)})", zorder=2)
    a.set_ylabel("magnitude")
    a.set_ylim(0.2, 5.6)
    a.legend(loc="upper left", ncol=2, frameon=False, fontsize=FS - 2, handletextpad=0.1, columnspacing=0.8, borderpad=0)
    t0, t1 = pd.Timestamp("2010-01-01", tz="UTC"), pd.Timestamp("2017-01-01", tz="UTC")
    a.set_xlim(t0, t1)
    a.grid(axis="y", color="0.92")
    a.set_axisbelow(True)
    a.set_title(f"d  Within 12 km of the fault-end cluster ({len(s)} earthquakes)")
    b = fig.add_subplot(gs[3], sharex=a)
    st = pd.read_csv("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv")
    st = st[(st.seafloor.astype(str) == "True") & (np.hypot((st.lon + 124.467) * KX, (st.lat - 44.352) * 111.2) <= 100)]
    s0, s1 = [pd.to_datetime(st[x], utc=True, errors="coerce") for x in ("epoch_start", "epoch_end")]
    mo = pd.date_range(t0, t1, freq="MS")
    n = [len(st[(s0 <= m + pd.Timedelta(days=15)) & (s1.fillna(t1) >= m + pd.Timedelta(days=15))].drop_duplicates(["network", "station"])) for m in mo]
    b.fill_between(mo, n, step="post", color="0.7")
    b.set_ylabel("stations")
    b.set_title("e  Seafloor stations within 100 km")
    print("stations by month", dict(zip([str(m)[:7] for m in mo], n)))
    save(fig, "A1_alvin")


def s4():
    f = pd.read_csv(SHOT + "airgun_flags_v4B.csv")
    f["t"] = pd.to_datetime(f.time, utc=True)
    import db224_airgun as AG
    n = AG.nav("MGL1211")
    n["t"] = pd.Timestamp("2012-01-01", tz="UTC") + pd.to_timedelta(n.h, unit="h")
    n = n[n.t.between("2012-07-03T21:04", "2012-07-06T08:00")]
    fig = plt.figure(figsize=(14, 17))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1], hspace=0.24)
    ax = fig.add_subplot(gs[0])
    bb = (-125.25, -123.95, 44.0, 44.78)
    G.basemap(ax, bb, step=1)
    ax.plot(n.ship_longitude, n.ship_latitude, color="white", lw=5, zorder=3)
    ax.plot(n.ship_longitude, n.ship_latitude, color=BLUE, lw=2.8, zorder=4, label="ship track, 3-6 July 2012")
    g, p = f[f.shot == "airgun shot"], f[f.shot != "airgun shot"]
    for r in g.itertuples():
        ax.plot([r.lon, r.ship_lon], [r.lat, r.ship_lat], color="k", lw=1.2, zorder=5)
    ax.scatter(g.lon, g.lat, s=70, fc=VERM, ec="white", lw=1, zorder=6, label=f"catalog event at a shot time ({len(g)})")
    ax.scatter(p.lon, p.lat, s=90, fc="none", ec=VERM, lw=2.5, zorder=6, label=f"probable shot ({len(p)})")
    ax.legend(loc="upper left", framealpha=0.92)
    degfmt(ax)
    ax.set_xticks([-125, -124.5, -124])
    ax.set_yticks([44, 44.2, 44.4, 44.6])
    ax.set_title("a  Airgun shots in the catalog")
    a = fig.add_subplot(gs[1])
    x = np.sort(g.ship_km)
    a.step(np.r_[0, x], 100 * np.arange(len(x) + 1) / len(x), where="post", color=VERM, lw=4.5)
    for v in (50, 90):
        k = np.percentile(x, v)
        a.plot([0, k, k], [v, v, 0], color="0.4", lw=2, ls="--")
        a.annotate(f"{v} % within {k:.0f} km", (k, v), (8, v - 8), fontsize=FS, va="center", arrowprops=dict(arrowstyle="-", lw=1.8, color="0.3"))
    a.set_xlim(0, 15)
    a.set_ylim(0, 102)
    a.set_xlabel("distance from the catalog epicentre to the ship (km)")
    a.set_ylabel("% of shots")
    a.grid(color="0.92")
    a.set_title("b  How accurate the epicentres are on the shelf")
    save(fig, "S4_airgun")


for k in WANT:
    dict(N1=n1, A1=a1, S4=s4)[k]()
