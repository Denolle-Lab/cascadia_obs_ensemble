#!/usr/bin/env python3
"""Figure 1 on a pale relief with mapped faults and a station inset, and the regional maps S10 (offshore) and S11 (margin and land).
Faults: db228_faults.py. Epicentres only.   python db228_maps.py F1|S10|S11 [...]"""
import sys
WANT = sys.argv[1:] or ["F1"]
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd, geopandas as gp
from matplotlib.colors import LightSource
from db228_faults import faults, FC, GC
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
import db223_paper_figs as F
from db223_paper_figs import plt, Line2D, G, FS, BOX, PBRED, AXC, R, save, degfmt, newlines
T = [("ridges", ["AX", "JR", "EN", "EXR", "GR"], "#E3440B"), ("transforms", ["BL", "MFZ", "SOV"], "#1F6FEB"), ("plate interiors", ["GP", "JP", "EXP"], "#00957A"), ("triple junction", ["MTJ"], "#6A1B9A"),
     ("subducting slab and forearc", ["GS", "IS", "SIF", "FA"], "#D4A200"), ("arc and inland crust", ["CAS", "MSH", "PU", "OC", "NAPA"], "#E85DA8")]
SEA = "#007C80"                         # boundary mapped on the seafloor


def relief(ax, bb, step, strength=0.16):
    """Pale grey relief: the sharp hillshade stays, the colour goes."""
    lon, lat, z = G.gebco(bb, step)
    dx = 111e3 * np.cos(np.deg2rad(np.mean(bb[2:]))) * (lon[1] - lon[0]); dy = 111e3 * abs(lat[1] - lat[0])
    h = LightSource(azdeg=315, altdeg=45).hillshade(np.nan_to_num(z), vert_exag=8, dx=dx, dy=dy); land = z >= 0
    v = (0.955 - strength * (1 - h) - 0.05 * np.clip(-z / 4500, 0, 1))[..., None] * np.array([0.972, 0.988, 1.0])
    v = np.where(land[..., None], (0.975 - 0.75 * strength * (1 - h))[..., None] * np.array([1.0, 0.985, 0.955]), v)
    ax.imshow(np.clip(v, 0, 1), extent=[lon[0], lon[-1], lat[-1], lat[0]], origin="upper", aspect="auto", zorder=0, interpolation="none" if step == 1 else "antialiased")
    ax.contour(lon, lat, z, levels=[0], colors="#7d8a94", linewidths=1.1, zorder=1)
    ax.set_xlim(*bb[:2]); ax.set_ylim(*bb[2:]); ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(bb[2:]))))


def events():
    import s1_common as C
    e = C.load_events(R + "s1_v4b/input_v4BM/v4B_s1_input.csv"); shot = pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv")
    return e[~(pd.Series(list(zip(e.lat.round(4), e.lon.round(4))), index=e.index).isin(set(zip(shot.lat.round(4), shot.lon.round(4)))) & e.tday.between(914, 918))]


def dots(ax, e, bb, s, a):
    q = e[e.lon.between(*bb[:2]) & e.lat.between(*bb[2:])].sample(frac=1, random_state=1); c = {k: col for _, seg, col in T for k in seg}
    q = q[q.seg.isin(c)]; ax.scatter(q.lon, q.lat, s=s, c=q.seg.map(c), lw=0, alpha=a, rasterized=True, zorder=3); return len(q)


def halo(ax, x, y, t, **k):
    k = {**dict(fontsize=FS, ha="center", va="center", zorder=12, linespacing=.95), **k}; ax.text(x, y, t, path_effects=[pe.withStroke(linewidth=6, foreground="white", alpha=.92)], **k)


KEYS = lambda ms=14: [Line2D([], [], marker="o", lw=0, ms=ms, color=c, label=n) for n, _, c in T]
LINES = lambda: [Line2D([], [], color=AXC, lw=6, label="boundary from the earthquakes", path_effects=[pe.withStroke(linewidth=8.4, foreground="k")]), Line2D([], [], color=PBRED, lw=3, label="plate model PB2002"), Line2D([], [], color=FC, lw=2.2, label="mapped fault, Quaternary"), Line2D([], [], color=GC, lw=2, label="mapped fault, age uncertain")]
ZOOM = {"S10": [("a", "Explorer plate and Nootka", (-128.75, 49.3)), ("b", "Juan de Fuca Ridge", (-129.25, 46.5)), ("c", "Blanco transform", (-128.55, 43.8)), ("d", "Gorda Ridge and Gorda plate", (-126.45, 41.5))],
        "S11": [("e", "Vancouver Island and Puget Sound", (-123.75, 48.3)), ("f", "Southern Washington Cascades", (-122.4, 46.3)), ("g", "Central Oregon margin", (-124.75, 44.55)), ("h", "Triple junction", (-124.2, 40.45))]}
HALF = dict(a=1.35, b=1.45, c=1.3, d=1.65, e=1.25, f=1.0, g=1.05, h=0.95)     # half height in degrees of latitude
SIZE = dict(a=26, b=9, c=8, d=8, e=9, f=7, g=26, h=6)
WH = 1.08                                                                      # width / height of every box, in km


def box(k, c): h = HALF[k]; w = h * WH / np.cos(np.deg2rad(c[1])); return (c[0] - w, c[0] + w, c[1] - h, c[1] + h)


def f1():
    e = events(); bb = (-131.6, -120.8, 39.3, 51.0); st = pd.read_csv("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv")
    st = st[(st.in_ver5.astype(str) == "True") | (st.in_v6.astype(str) == "True")].drop_duplicates(["network", "station"]); sea = st.seafloor.astype(str) == "True"; inb = st.lon.between(*bb[:2]) & st.lat.between(*bb[2:])
    fig, ax = plt.subplots(figsize=(14, 19.5)); relief(ax, bb, 2); faults(ax, bb, .95); n = dots(ax, e, bb, 3.2, .7); G.pb2002(ax, bb, color=PBRED, lw=2, zorder=4); newlines(ax, 3.4)
    for k in "abcdefgh":
        c = dict((i, q) for v in ZOOM.values() for i, _, q in v)[k]; b = box(k, c); ax.add_patch(Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fc="none", ec="#444444", lw=1.8, ls=(0, (5, 3)), zorder=10)); ax.text(b[0] + .07, b[3] - .06, k, fontsize=FS, weight="bold", va="top", ha="left", zorder=13, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#444444", lw=1.2))
    for t, x, y in [("Explorer\nplate", -129.55, 49.95), ("Juan de\nFuca Ridge", -130.4, 47.4), ("Axial", -130.75, 45.95), ("Blanco transform", -129.5, 43.35), ("Gorda\nRidge", -128.2, 41.95), ("Gorda\nplate", -126.35, 41.05), ("Mendocino transform", -126.45, 39.95),
                    ("Juan de Fuca\nplate", -127.5, 46.1), ("Cascade\narc", -121.6, 44.75), ("Vancouver\nIsland", -126.1, 50.3)]: halo(ax, x, y, t, weight="bold", fontsize=FS + 1)
    degfmt(ax); ax.set_title("Earthquakes 2010-2016 and mapped faults")
    a = ax.inset_axes([0.008, 0.008, 0.25, 0.262], zorder=15); relief(a, bb, 8, .08); a.scatter(st.lon[inb & ~sea], st.lat[inb & ~sea], marker="^", s=13, fc="white", ec="k", lw=.6, zorder=5); a.scatter(st.lon[inb & sea], st.lat[inb & sea], s=11, c="k", lw=0, zorder=6); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True); s.set_lw(1.6)
    halo(a, .05, .965, "stations", ha="left", va="top", transform=a.transAxes, zorder=20)
    h = KEYS() + [Line2D([], [], marker="o", lw=0, ms=8, color="k", label=f"seafloor station ({int((inb & sea).sum())}), inset"), Line2D([], [], marker="^", lw=0, ms=10, mfc="w", mec="k", label=f"land station ({int((inb & ~sea).sum())}), inset")] + LINES()
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, frameon=False, fontsize=FS); print("F1 events", n); save(fig, "F1_map")


def named(f, bb, pats):
    """Midpoint of the longest strand inside the panel for each fault name asked for."""
    o = {}
    for p in pats:
        g = f[f.name.fillna("").str.contains(p, case=False)].clip(bb_poly(bb))
        if len(g): s = g.explode(index_parts=False); s = s.loc[[s.length.idxmax()]] if s.index.is_unique else s.iloc[[int(np.argmax(s.length.values))]]; q = s.geometry.iloc[0].interpolate(.5, normalized=True); o[p] = (q.x, q.y)
        else: print("   no strand here:", p)
    return o


def bb_poly(bb):
    from shapely.geometry import box as B
    return gp.GeoSeries([B(bb[0], bb[2], bb[1], bb[3])], crs=4326)


# fault label: pattern in the fault file, text, place of the text (thin leader to the middle of the longest strand)
NAMES = dict(a=[], b=[], c=[], d=[],
             e=[("Darrington-Devils", "Devils Mountain", -122.45, 48.78), ("southern Whidbey", "S. Whidbey\nIsland", -122.2, 48.14), ("Seattle fault", "Seattle", -122.05, 47.42), ("Calawah", "Calawah", -124.55, 47.72), ("Saddle Mountain faults", "Saddle Mountain", -123.75, 47.28)],
             f=[("Olympia structure", "Olympia", -123.35, 46.85), ("Portland Hills", "Portland Hills", -122.0, 45.6), ("Gales Creek", "Gales Creek", -123.45, 45.45), ("Hood River", "Hood River", -121.25, 45.75)],
             g=[("Alvin Canyon", "Alvin Canyon", -125.75, 44.12), ("Daisy Bank", "Daisy Bank", -125.8, 44.98), ("Stonewall", "Stonewall", -124.55, 45.12), ("Corvallis", "Corvallis", -123.5, 44.3)],
             h=[("Little Salmon", "Little Salmon", -123.22, 40.72), ("Mad River", "Mad River", -123.2, 41.2), ("Garberville", "Garberville", -124.6, 39.95), ("Bartlett Springs", "Bartlett\nSprings", -123.1, 40.12), ("Maacama", "Maacama", -124.45, 39.65), ("Russ fault", "Russ", -124.55, 41.05)])
PLACES = dict(a=[("Explorer\nRidge", -129.65, 50.2), ("Sovanco\ntransform", -130.2, 48.6), ("Nootka\nfault zone", -128.0, 48.3), ("Vancouver\nIsland", -127.05, 50.2)], b=[("Axial", -130.75, 45.95), ("Endeavour", -128.35, 47.6), ("Northern\nSymmetric", -128.3, 46.85), ("Vance", -129.35, 45.3)],
              c=[("Cascadia\nDepression", -127.95, 44.25), ("Blanco Ridge", -128.15, 43.1), ("Juan de Fuca\nRidge", -129.55, 44.85)], d=[("Escanaba\nTrough", -128.2, 41.1), ("Gorda plate", -126.6, 41.1), ("Mendocino transform", -126.6, 40.05)],
              e=[("Vancouver\nIsland", -124.6, 49.2), ("Olympic\nMountains", -123.6, 47.85)], f=[], g=[], h=[("Gorda plate", -125.1, 41.28), ("Cape\nMendocino", -124.85, 40.13)])
PEAKS = [("Mount Rainier", -121.76, 46.85, .08, .06), ("Mount St. Helens", -122.19, 46.20, -.62, -.12), ("Mount Adams", -121.49, 46.20, -.2, .09), ("Mount Hood", -121.70, 45.37, .08, .06)]


def zooms(name):
    import db224_north_boundaries as NB
    sea = [np.array(m["xy"]) for m in NB.C.mapridges()]; e = events(); fig = plt.figure(figsize=(21, 22.4)); gs = fig.add_gridspec(2, 2, hspace=.12, wspace=.2, bottom=.135, top=.97, left=.05, right=.98)
    for j, (k, ttl, c) in enumerate(ZOOM[name]):
        ax = fig.add_subplot(gs[j // 2, j % 2]); bb = box(k, c); relief(ax, bb, 1, .2); f = faults(ax, bb, 1.8); n = dots(ax, e, bb, SIZE[k], .75); G.pb2002(ax, bb, color=PBRED, lw=2.6, zorder=4); newlines(ax, 4.4); P = named(f, bb, [p for p, *_ in NAMES[k]])
        if name == "S10": [ax.plot(*p.T, color=SEA, lw=3, zorder=5) for p in sea]
        for p, t, x, y in NAMES[k]:
            if p in P: ax.plot([x, P[p][0]], [y, P[p][1]], color="k", lw=1.6, zorder=11); halo(ax, x, y, t, fontsize=FS, style="italic")
        for t, x, y in PLACES[k]: halo(ax, x, y, t, weight="bold")
        if k == "g": ax.plot([-125.75, -125.15], [44.6, 44.58], color="k", lw=1.6, zorder=11); halo(ax, -125.9, 44.6, "Hydrate\nRidge", weight="bold")
        for t, x, y, dx, dy in PEAKS:
            if k == "f": ax.plot(x, y, "^", ms=19, mfc="w", mec="k", mew=2.2, zorder=11); halo(ax, x + dx, y + dy, t, weight="bold", ha="left")
        W, Hh = bb[1] - bb[0], bb[3] - bb[2]; ax.xaxis.set_major_locator(plt.MultipleLocator(1)); ax.yaxis.set_major_locator(plt.MultipleLocator(1 if Hh > 2.8 else .5)); degfmt(ax); ax.set_title(f"{k}  {ttl}", fontsize=FS + 3); print(name, k, np.round(bb, 2), "events", n, "strands", len(f), "Quaternary", int(f.sure.sum()))
    L = LINES(); L.insert(2, Line2D([], [], color=SEA, lw=3, label="boundary mapped on the seafloor")) if name == "S10" else None
    used = KEYS(16) if name == "S10" else KEYS(16)[1:]
    fig.legend(handles=used + L, loc="upper center", bbox_to_anchor=(.5, .115), ncol=3, frameon=False, fontsize=FS + 1); save(fig, {"S10": "S10_zoom_offshore", "S11": "S11_zoom_margin"}[name])


if __name__ == "__main__":
    for w in WANT: f1() if w == "F1" else zooms(w)
