#!/usr/bin/env python3
"""D-B224 figure FM1: first motions of the Alvin Canyon earthquakes (maps, records, lower-hemisphere plots). Inputs: alvin_canyon_1218/fm."""
import numpy as np, pandas as pd
import db223_paper_figs as F
from db223_paper_figs import plt, Line2D, G as GMAP, FS, BOX, BLUE, VERM, save, degfmt
from matplotlib.patches import Polygon
R = "/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/fm/"
src = open(R + "code/f7_score.py").read()
exec(src[:src.index("K={k:")])
m = pd.read_parquet(R + "traces_meta.parquet"); Z = np.load(R + "traces.npz")["hp"]
t = (np.arange(Z.shape[1]) - 400) / 100
KX = np.cos(np.radians(44.4)) * 111.19
fig = plt.figure(figsize=(16, 25.5))
gs = fig.add_gridspec(3, 2, height_ratios=[1.12, 1, .92], hspace=.36, wspace=.12)
GRP = [("S", "a  Fault-end cluster (7 events)", -124.478, 44.362), ("T", "b  On the mapped trace (4 events)", -124.640, 44.425)]
for c, (z, ti, lo, la) in enumerate(GRP):
    ax = fig.add_subplot(gs[0, c]); bb = (-125.75, -121.95, 43.0, 46.0); GMAP.basemap(ax, bb, step=3)
    for a0, col in ((112, VERM), (292, VERM), (22, BLUE), (202, BLUE)):
        a = np.radians(np.linspace(a0, a0 + 90, 40)); r = 600
        ax.add_patch(Polygon(np.c_[np.r_[lo, lo + r * np.sin(a) / KX], np.r_[la, la + r * np.cos(a) / 111.19]], fc=col, alpha=.16, lw=0, zorder=2.5))
    q = p[p.zone == z].groupby("station").agg(pol=("pol", "mean"), n=("pol", "size"), lon=("lon", "first"), lat=("lat", "first"))
    for s, mk, col in ((1, "^", VERM), (-1, "v", BLUE)):
        u = q[np.sign(q.pol) == s]; ax.scatter(u.lon, u.lat, s=300, marker=mk, fc=col, ec="k", lw=1.6, zorder=6)
    u = q[q.pol == 0]; ax.scatter(u.lon, u.lat, s=200, marker="D", fc="w", ec="k", lw=2, zorder=6)
    ax.scatter([lo], [la], s=620, marker="*", fc="#FFD400", ec="k", lw=1.8, zorder=8)
    ax.set_xlim(bb[:2]); ax.set_ylim(bb[2:]); degfmt(ax); ax.set_xticks([-125, -124, -123, -122]); ax.set_title(ti)
    if c: ax.set_yticklabels([])
fig.legend(handles=[Line2D([], [], marker="^", lw=0, mfc=VERM, mec="k", ms=17, label="first motion up"), Line2D([], [], marker="v", lw=0, mfc=BLUE, mec="k", ms=17, label="first motion down"), Line2D([], [], marker="D", lw=0, mfc="w", mec="k", ms=13, label="both"),
                    plt.Rectangle((0, 0), 1, 1, fc=VERM, alpha=.25, label="up, if the fault slipped"), plt.Rectangle((0, 0), 1, 1, fc=BLUE, alpha=.25, label="down, if the fault slipped")],
           loc="upper center", bbox_to_anchor=(.51, .642), ncol=3, frameon=False, columnspacing=1.2)
ax = fig.add_subplot(gs[1, :])
pair = [("BABR.UW", "62 km, 63°"), ("I02D.TA", "59 km, 120°"), ("H04D.TA", "139 km, 86°"), ("B028.PB", "121 km, 83°"), ("BUCK.UO", "124 km, 101°")]
for j, (ID, col, lab) in enumerate([(26705, "k", "fault-end cluster, 20 March 2012, M 2.9"), (47156, "#7A3E9D", "on the mapped trace, 25 January 2013, M 3.1")]):
    for k, (st, tx) in enumerate(pair):
        i = m[(m.ID == ID) & (m.station == st)].index
        if not len(i): continue
        v = Z[i[0]]; w = (t > -.5) & (t < .38); y = v[w]; e = np.abs(v[(t > -.05) & (t < .3)]).max(); x0 = k * 1.0
        ax.plot(x0 + (t[w] + .5), np.clip(y / e * 1.1, -.8, .8) - 2.1 * j, color=col, lw=2.4)
        if j == 0: ax.text(x0 + .42, 1.02, f"{st.split('.')[0]}\n{tx}", ha="center", fontsize=FS - 1)
    ax.text(0, -2.1 * j - 1.16, lab, color=col, weight="bold", fontsize=FS)
ax.plot([4.55, 4.75], [-3.45, -3.45], "k", lw=3); ax.text(4.65, -3.40, "0.2 s", ha="center", va="bottom", fontsize=FS - 2)
ax.set_xlim(-.05, 4.95); ax.set_ylim(-3.6, 1.85); ax.axis("off"); ax.set_title("c  Same stations, opposite first motions", loc="left", pad=10)
def proj(n, e, d):
    f = np.where(d < 0, -1, 1); n, e, d = n * f, e * f, d * f; r = np.sqrt(np.maximum(1 - d, 0)); h = np.hypot(n, e) + 1e-12
    return e / h * r, n / h * r
def plane(ax, s, d, **k):
    s, d = np.radians(s), np.radians(d); a = np.linspace(0, np.pi, 200); st = np.array([np.cos(s), np.sin(s), 0]); dp = np.array([-np.sin(s) * np.cos(d), np.cos(s) * np.cos(d), np.sin(d)])
    v = np.outer(np.cos(a), st) + np.outer(np.sin(a), dp); ax.plot(*proj(*v.T), **k)
for c, (z, ti) in enumerate([("S", "d  Fault-end cluster"), ("T", "e  On the mapped trace")]):
    ax = fig.add_subplot(gs[2, c]); q = p[p.zone == z]; i, a = np.radians(takeoff(OR3, 12, q.dist.values)), np.radians(q.az.values)
    x, y = proj(np.sin(i) * np.cos(a), np.sin(i) * np.sin(a), np.cos(i)); g = np.linspace(0, 2 * np.pi, 300); ax.plot(np.cos(g), np.sin(g), "k", lw=2.5)
    for s, d in ((5, 45), (185, 45)) if z == "S" else ((23, 27), (178, 65)): plane(ax, s, d, color="k", lw=3.5)
    for s, d in ((112, 90), (22, 90)): plane(ax, s, d, color="#117733", lw=3, ls=(0, (4, 2)))
    for s, mk, col in ((1, "^", VERM), (-1, "v", BLUE)): u = q.pol.values == s; ax.scatter(x[u], y[u], s=190, marker=mk, fc=col, ec="k", lw=1.2, zorder=5, alpha=.9)
    ax.text(0, 1.04, "N", ha="center", fontsize=FS); ax.text(1.04, 0, "E", va="center", fontsize=FS); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.08, 1.15); ax.set_title(ti)
fig.legend(handles=[Line2D([], [], color="k", lw=3.5, label="published thrust (d: 2012 and 2017 type; e: July 2004)"), Line2D([], [], color="#117733", lw=3, ls=(0, (4, 2)), label="vertical slip plane on the fault strike, 112°")], loc="lower center", bbox_to_anchor=(.51, .075), ncol=1, frameon=False)
save(fig, "FM1_first_motions")
