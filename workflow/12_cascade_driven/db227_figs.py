#!/usr/bin/env python3
"""D-B227 figures of the paper draft: the tiled velocity models and their earthquake depths (S8), marine sediment against S delays (S9).
Style of db223_paper_figs.   python db227_figs.py S8,S9"""
import sys
WANT = sys.argv[1].split(",") if len(sys.argv) > 1 else ["S8"]
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import db223_paper_figs as F
from db223_paper_figs import plt, Line2D, G, FS, BOX, BLUE, VERM, GREEN, PURP, GOLD, INK, save, degfmt, newlines
from matplotlib.patches import Rectangle
SM = "/wd1/mdenolle_data/paper_plan/sediment_models_1219/"
TILES = [("Ridges, north", -131.0, -126.6, 44.4, 50.0, "0.45", "left out of the merge"), ("Washington", -126.4, -121.0, 45.8, 49.8, GREEN, ""), ("Oregon", -126.2, -121.0, 42.6, 46.4, GOLD, ""),
         ("Blanco", -130.6, -125.6, 42.6, 45.2, VERM, ""), ("Mendocino-Gorda", -127.5, -122.5, 39.5, 43.1, PURP, "")]


def s8():
    d = pd.read_csv(SM + "code/t4_depth_by_model.csv"); bb = (-131.6, -120.4, 39.2, 50.6)
    fig = plt.figure(figsize=(17, 23)); gs = fig.add_gridspec(2, 1, height_ratios=[1.7, 1], hspace=.14); ax = fig.add_subplot(gs[0]); G.basemap(ax, bb, step=4); newlines(ax, 4)
    for n, x0, x1, y0, y1, c, s in TILES: ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=c, lw=5, ls="--" if s else "-", zorder=7))
    for n, x, y, c, ha, va in (("Ridges, north\n(left out)", -130.85, 48.5, "0.25", "left", "top"), ("Washington", -121.15, 49.65, GREEN, "right", "top"), ("Oregon", -121.15, 45.65, "#9a6500", "right", "top"), ("Blanco", -130.45, 42.75, VERM, "left", "bottom"), ("Mendocino-Gorda", -122.65, 39.65, PURP, "right", "bottom")):
        ax.text(x, y, n, color=c, ha=ha, va=va, fontsize=FS + 1, weight="bold", bbox=BOX, zorder=9)
    for n, x, y in (("Nootka check", -127.9, 49.15), ("Blanco check", -128.2, 43.75)): ax.plot(x, y, "*", ms=30, mfc="#FFD400", mec="k", mew=1.5, zorder=9); ax.text(x + .3, y, n, fontsize=FS - 1, va="center", bbox=BOX, zorder=9)
    degfmt(ax); ax.set_xlim(*bb[:2]); ax.set_ylim(*bb[2:]); ax.set_title("a  Tiles of the velocity model")
    sub = gs[1].subgridspec(1, 3, wspace=.1)
    for k, (c, t) in enumerate((("nootka_km", "b  Nootka"), ("blanco_km", "c  Blanco"), ("mt_km", "d  Moment tensors"))):
        ax = fig.add_subplot(sub[k]); y = np.arange(len(d))[::-1]; col = [BLUE if q == "catalog" else GREEN if "ocean" in q else VERM for q in d.type]
        ax.axvline(0, color=".4", lw=2); ax.hlines(y, 0, d[c], color=col, lw=5, alpha=.45); ax.scatter(d[c], y, s=230, c=col, ec="k", zorder=5)
        for a, b in zip(d[c], y): ax.text(a + (2.2 if c != "blanco_km" else .55), b, f"{a:+.1f}", va="center", fontsize=FS - 1)
        ax.set_yticks(y); ax.set_yticklabels(d.run if k == 0 else []); ax.set_title(t); ax.set_xlim(*dict(nootka_km=(-3, 47), blanco_km=(-.8, 7.4), mt_km=(-2, 26))[c]); ax.set_ylim(-.6, len(d) - .4); ax.set_xlabel("km too deep")
    save(fig, "S8_tiles_depth")


def s9():
    import os
    from matplotlib.colors import ListedColormap, BoundaryNorm
    sys.path.insert(0, SM + "code"); import t5_usgs_grid as U
    g = pd.read_csv(SM + "sites_regions_usgs.csv", index_col=0); h = pd.read_csv(SM + "sites_rychert_usgs.csv", index_col=0); bb = (-131.2, -123.4, 39.6, 48.6)
    fig = plt.figure(figsize=(18, 21)); gs = fig.add_gridspec(2, 2, hspace=.2, wspace=.24, width_ratios=[1.06, 1]); ax = fig.add_subplot(gs[0, 0]); G.basemap(ax, bb, step=4)
    X, Y = np.meshgrid(np.linspace(*bb[:2], 620), np.linspace(*bb[2:], 900)); Z = U.grid(X.ravel(), Y.ravel()).reshape(X.shape); lev = [100, 250, 500, 1000, 1500, 2400]
    cm = ListedColormap(["#fff3c9", "#fdd27f", "#f29b4b", "#cf5a2b", "#7f2a12"]); q = ax.contourf(X, Y, Z, levels=lev, cmap=cm, norm=BoundaryNorm(lev, 5), alpha=.8, zorder=2); newlines(ax, 3)
    sv = "/wd4/mdenolle_sediment_surveys/survey_points.csv"
    p = pd.read_csv(sv); v = p[p.thickness_m.notna() | p.thickness_km.notna()]; v = v[v.key != "p138bzra"]; m = v.thickness_km.fillna(v.thickness_m / 1000) * 1000; u = p[p.key == "nedimovic2008"]
    ax.plot(u.lon, u.lat, ".", ms=5, c="0.15", zorder=6); ax.scatter(v.lon, v.lat, marker="D", s=95, c=np.clip(m, 101, 2399), cmap=cm, norm=BoundaryNorm(lev, 5), ec="k", lw=1, zorder=7)
    ax.plot(h.lon, h.lat, "o", ms=11, mfc="w", mec="k", mew=2, zorder=8); ax.set_xticks([-130, -127, -124]); degfmt(ax); ax.set_xlim(*bb[:2]); ax.set_ylim(*bb[2:]); ax.set_title("a  Sediment thickness")
    c = fig.colorbar(q, ax=ax, orientation="horizontal", pad=.07, shrink=.95); c.set_label("sediment thickness (m)")
    def fit(ax, x, y, col, mk="o", lab=None, ms=13): ax.plot(x, y, mk, ms=ms, mfc=col, mec="k", mew=1, alpha=.85, label=lab)
    ax = fig.add_subplot(gs[0, 1]); fit(ax, h.usgs_m / 1000, h.lit_rychert_dT_s, BLUE, lab="stations, USGS grid"); z = pd.read_csv(SM + "zhu_delay_thickness.csv"); fit(ax, z.H, z.v, PURP, "D", "Zhu et al. 2020", 11); ax.legend(loc="lower right", frameon=False, handletextpad=.2); ax.set_xlabel("sediment thickness (km)"); ax.set_ylabel("measured S delay (s)"); ax.set_title("b  Delay and thickness"); ax.set_ylim(0, 2.75)
    ax = fig.add_subplot(gs[1, 0]); k = np.median((h.lit_rychert_dT_s - h["v0.5.3-B|SP5"]).dropna()); ax.plot([0, 3.4], [k, 3.4 + k], "--", c=".4", lw=2.5); fit(ax, h["v0.4.2|SP5"], h.lit_rychert_dT_s, VERM, "s", "tiles 3 (v0.4.2)"); fit(ax, h["v0.5.3-B|SP5"], h.lit_rychert_dT_s, GREEN, "o", "sediment added (v0.5.3)")
    ax.set_xlabel("S minus P time in the model (s)"); ax.set_ylabel("measured S delay (s)"); ax.set_title("c  Delay and velocity models"); ax.set_xlim(.5, 3.0); ax.set_ylim(0, 2.9); ax.legend(loc="upper left", frameon=False, handletextpad=.2)
    ax = fig.add_subplot(gs[1, 1]); sh = g.reg.str.startswith("shelf"); xa = g.reg == "Axial"; dw = ~sh & ~xa; t = g["v0.5.3-B|SP5"]; fit(ax, t[dw], g.C[dw], "0.72", "o", "deep water", 11); fit(ax, t[xa], g.C[xa], GOLD, "^", "Axial", 14); fit(ax, t[sh], g.C[sh], PURP, "D", "shelf and slope")
    k = np.median((g.C - t)[sh].dropna()); ax.plot([0, 3.4], [k, 3.4 + k], "--", c=".4", lw=2.5); ax.set_xlabel("S minus P time in the model (s)"); ax.set_ylabel("station correction, S minus P (s)"); ax.set_title("d  Station corrections"); ax.set_xlim(.5, 3.0); ax.legend(loc="upper left", frameon=False, handletextpad=.2); ax.set_ylim(-1.2, 3.2)
    save(fig, "S9_sediment")


if __name__ == "__main__":
    for k in WANT: globals()[k.lower()]()
