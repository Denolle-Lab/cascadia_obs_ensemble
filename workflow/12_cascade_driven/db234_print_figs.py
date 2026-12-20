#!/usr/bin/env python3
"""The 15 tall figures of the paper draft, redrawn at print size: 7.2 in wide, at most 6.8 in tall, text of 9 pt or more.

The canvas is twice the print size (14.4 in), so the sizes given here are twice the printed ones: FS = 20 prints at 10 pt.
Same data, same numbers and same panel letters as before (db223_paper_figs, db224_figs, db224_fm_fig, db225_figs, db227_figs, db228_maps);
only the arrangement and the text change. Saved at 300 dpi of the print size.
python db234_print_figs.py F1 F2 ...   (OUT folder: figs_print; each figure is checked for small, cut or overlapping text)"""
import json, os, pickle, re, sys
WANT = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import matplotlib.dates as mdates, matplotlib.patheffects as pe, matplotlib.text as mtext
from matplotlib.patches import Rectangle, Polygon
import db223_paper_figs as F
from db223_paper_figs import plt, Line2D, G, PBRED, AXC, BLUE, VERM, GREEN, PURP, GOLD, INK, R, OL, degfmt, epic, boundary, mfz_line, newlines
from db228_faults import faults, FC, GC
OUT = "/wd1/mdenolle_data/paper_plan/paper_draft_1218/figs_print/"; os.makedirs(OUT, exist_ok=True)
W, FS, SM = 14.4, 20, 18                              # canvas width, base text, smallest text (9 pt in print)
BOX = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 2, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.titlepad": 9,
                     "legend.handletextpad": .4, "legend.labelspacing": .35, "legend.borderaxespad": .3, "figure.constrained_layout.use": False})
P0 = "/wd1/mdenolle_data/paper_plan/"; AL = P0 + "alvin_canyon_1218/"; SHOT = P0 + "airgun_1218/"; BV = P0 + "bvalue_1218/"; SC = P0 + "station_corrections_1218/"; SMD = P0 + "sediment_models_1219/"
CY = "#007C80"


def new(h):
    f = plt.figure(figsize=(W, h), layout="constrained"); f.get_layout_engine().set(w_pad=.06, h_pad=.06, wspace=.02, hspace=.02); return f


def halo(ax, x, y, t, **k):
    k = {**dict(fontsize=FS, ha="center", va="center", zorder=12, linespacing=.95), **k}; return ax.text(x, y, t, path_effects=[pe.withStroke(linewidth=5, foreground="white", alpha=.92)], **k)


def save(fig, name):
    for a in fig.findobj(plt.Axes):                    # labels and legends inside a panel do not change its size
        for x in a.texts + ([a.get_legend()] if a.get_legend() else []): x.set_in_layout(False)
    fig.canvas.draw(); r = fig.canvas.get_renderer(); fb = fig.bbox; T = []
    skip = set()                                       # tick labels that are not drawn: outside the axis range, or on an axis that is switched off
    for a in fig.findobj(plt.Axes):
        for x in (a.xaxis, a.yaxis):
            lo, hi = sorted(x.get_view_interval()); e = 1e-6 * (hi - lo)
            for q in x.get_major_ticks() + x.get_minor_ticks():
                if not a.axison or not lo - e <= q.get_loc() <= hi + e: skip |= {q.label1, q.label2}
    for t in fig.findobj(mtext.Text):
        if t in skip or not t.get_visible() or not t.get_text().strip(): continue
        a = t.axes
        if a is not None and (not a.get_visible() or not a.axison and t in (a.xaxis.label, a.yaxis.label)): continue
        T.append((t, t.get_window_extent(r)))
    s = min(t.get_fontsize() for t, _ in T); msg = [f"{name}: print {W / 2:.1f} x {fig.get_figheight() / 2:.1f} in, smallest text {s / 2:.1f} pt"]
    for t, b in T:
        if b.x0 < -1 or b.y0 < -1 or b.x1 > fb.x1 + 1 or b.y1 > fb.y1 + 1: msg.append(f"   CUT {t.get_text()[:40]!r}")
    for i, (t, b) in enumerate(T):
        for u, c in T[i + 1:]:
            w, h = min(b.x1, c.x1) - max(b.x0, c.x0), min(b.y1, c.y1) - max(b.y0, c.y0)
            if w > 3 and h > 3 and not (t.get_rotation() % 90 or u.get_rotation() % 90): msg.append(f"   OVERLAP {t.get_text()[:30]!r} / {u.get_text()[:30]!r} {w:.0f}x{h:.0f}")
    fig.savefig(OUT + name + ".png", dpi=150, pil_kwargs=dict(dpi=(300, 300))); plt.close(fig); print("\n".join(msg), flush=True)


def F1():
    import db228_maps as M
    e = M.events(); bb = (-131.6, -120.8, 39.3, 51.0); st = pd.read_csv("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv")
    st = st[(st.in_ver5.astype(str) == "True") | (st.in_v6.astype(str) == "True")].drop_duplicates(["network", "station"]); sea = st.seafloor.astype(str) == "True"; inb = st.lon.between(*bb[:2]) & st.lat.between(*bb[2:])
    fig = new(13.2); gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], height_ratios=[1.12, 1]); ax = fig.add_subplot(gs[:, 0])
    G.pale(ax, bb, 2); faults(ax, bb, .7); n = M.dots(ax, e, bb, 1.5, .7); G.pb2002(ax, bb, color=PBRED, lw=1.8, zorder=4); newlines(ax, 2.6)
    for k in "abcdefgh":
        c = dict((i, q) for v in M.ZOOM.values() for i, _, q in v)[k]; b = M.box(k, c); ax.add_patch(Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fc="none", ec="#444444", lw=1.5, ls=(0, (5, 3)), zorder=10))
        ax.text(b[0] + .06, b[3] - .05, k, fontsize=SM, weight="bold", va="top", ha="left", zorder=13, bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="#444444", lw=1))
    for t, x, y in [("Explorer\nplate", -129.4, 49.75), ("Juan de\nFuca Ridge", -130.35, 47.35), ("Axial", -130.85, 45.95), ("Blanco\ntransform", -129.75, 43.38), ("Gorda\nRidge", -128.55, 41.75), ("Gorda\nplate", -126.35, 41.15),
                    ("Mendocino transform", -126.6, 39.6), ("Juan de Fuca\nplate", -127.3, 45.95), ("Cascade\narc", -121.75, 44.65), ("Vancouver\nIsland", -126.0, 50.35)]: halo(ax, x, y, t, weight="bold")
    degfmt(ax); ax.set_xticks([-130, -128, -126, -124, -122]); ax.set_title("Earthquakes 2010-2016 and mapped faults"); ax.set_anchor("N")
    a = fig.add_subplot(gs[0, 1]); G.pale(a, bb, 6, .08); a.scatter(st.lon[inb & ~sea], st.lat[inb & ~sea], marker="^", s=34, fc="white", ec="k", lw=.9, zorder=5); a.scatter(st.lon[inb & sea], st.lat[inb & sea], s=26, c="k", lw=0, zorder=6)
    degfmt(a); a.set_xticks([-130, -126, -122]); a.set_yticks([40, 44, 48]); a.set_title("Stations"); a.set_anchor("NW")
    k = fig.add_subplot(gs[1, 1]); k.axis("off")
    h = M.KEYS(14) + [Line2D([], [], marker="o", lw=0, ms=8, color="k", label=f"seafloor station ({int((inb & sea).sum())})"), Line2D([], [], marker="^", lw=0, ms=11, mfc="w", mec="k", label=f"land station ({int((inb & ~sea).sum())})")] + M.LINES()
    h[-4].set_label("boundary from\nthe earthquakes"); k.legend(handles=h, loc="center left", frameon=False, borderpad=0, handlelength=1.6, labelspacing=.45, bbox_to_anchor=(-.02, .5)); print("F1 events", n); save(fig, "F1_map")


def F2():
    bb = (-130.9, -124.2, 39.9, 44.95); e = epic(); fig = new(11.2); gs = fig.add_gridspec(1, 2, width_ratios=[1.62, 1]); ax = fig.add_subplot(gs[0]); G.pale(ax, bb, step=3)
    q = e[e.lon.between(*bb[:2]) & e.lat.between(*bb[2:]) & (e.spatial_sigma_km <= G.P80_KM)]; ax.scatter(q.lon, q.lat, s=1.6, color="k", alpha=.4, lw=0, rasterized=True, zorder=2); faults(ax, bb, 1.0)
    G.pb2002(ax, bb, color=PBRED, lw=2.6, zorder=7); boundary(ax, "BL", 4); boundary(ax, "GR", 4); mfz_line(ax, 4)
    for t, x, y, b in [("Blanco transform", -127.75, 44.5, 1), ("Gorda Ridge", -128.95, 41.75, 1), ("Mendocino transform", -126.9, 40.1, 1), ("Gorda plate", -126.15, 41.85, 1), ("Cascadia\nDepression", -129.35, 43.2, 0), ("Escanaba\nTrough", -128.6, 40.95, 0)]:
        ax.text(x, y, t, fontsize=FS, weight="bold" if b else "normal", ha="center", va="center", zorder=12, bbox=BOX)
    ax.annotate("", (-128.7, 43.72), (-129.0, 43.4), arrowprops=dict(arrowstyle="-|>", lw=2.2, color="k"), zorder=11)
    degfmt(ax); ax.set_xticks([-130, -128, -126]); ax.set_title("a  Boundaries from the earthquakes"); ax.set_anchor("N")
    o = pd.read_csv(R + "FINAL_DB212/plate_boundaries/offsets_v61_vs_v4B.csv"); o = o[(o.selection == "v4B p80")].set_index(["section", "span"])
    K = [("BL", "section", "Blanco, whole (north +)"), ("BL", "segment 1", "Blanco Ridge strand"), ("MFZ", "section", "Mendocino, whole (north +)"), ("GR", "segment 0", "Gorda Ridge, south end (east +)"), ("GR", "segment 1", "Gorda Ridge, Escanaba Trough"), ("GR", "segment 2", "Gorda Ridge, farther north")]
    a = fig.add_subplot(gs[1])
    for i, (s, sp, n) in enumerate(K):
        r = o.loc[(s, sp)]
        for pre, c, mk, d in (("v4B", BLUE, "o", -.02), ("v61", "#777777", "s", .2)):
            v, lo, hi = r[f"{pre}_O_km"], r[f"{pre}_lo"], r[f"{pre}_hi"]; a.errorbar(v, i + d, xerr=[[v - lo], [hi - v]], fmt=mk, ms=13 if pre == "v4B" else 10, color=c, lw=3.5, capsize=0)
        a.text(-9.5, i - .2, n, fontsize=SM, weight="bold", va="bottom", ha="left", bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    a.axvline(0, color=PBRED, lw=3, zorder=1); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_ylim(len(K) - .55, -.7); a.set_xlim(-10, 25); a.set_xlabel("distance from PB2002 (km), 95 %"); a.grid(axis="x", color="0.9"); a.set_axisbelow(True); a.set_title("b  Distance from PB2002")
    fig.legend(handles=[Line2D([], [], color=AXC, lw=6, label="boundary from the earthquakes", path_effects=[pe.withStroke(linewidth=8.4, foreground="k")]), Line2D([], [], color=PBRED, lw=3.5, label="plate model PB2002"), Line2D([], [], color=FC, lw=2.5, label="mapped fault (USGS)"), Line2D([], [], marker="o", lw=0, color="k", ms=6, label="earthquake"),
                        Line2D([], [], marker="o", color=BLUE, ms=13, lw=3.5, label="b: this catalog"), Line2D([], [], marker="s", color="#777777", ms=10, lw=3.5, label="b: comparison catalog")], loc="outside lower center", ncol=3, frameon=False, columnspacing=1.4)
    save(fig, "F2_boundaries")


def N1():
    import db224_north_boundaries as NB, db224_north_lines as NL
    bb = (-131.15, -127.15, 44.35, 49.75); fig = new(13.0); gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1], height_ratios=[2.9, 1]); ax = fig.add_subplot(gs[:, 0]); G.pale(ax, bb, step=3); e = epic()
    q = e[e.lon.between(*bb[:2]) & e.lat.between(*bb[2:]) & (e.spatial_sigma_km <= NB.P80)]; ax.scatter(q.lon, q.lat, s=2.6, color="k", alpha=.45, lw=0, rasterized=True, zorder=3); G.pb2002(ax, bb, color=PBRED, lw=2.6, zorder=5)
    for m in NB.C.mapridges():
        p = np.array(m["xy"])
        if p[:, 1].max() > 44.45 and p[:, 1].min() < 50.5 and m["name"] != "Blanco A": ax.plot(*p.T, color=CY, lw=2.9, zorder=6)
    d = pd.read_csv(NB.OUT + "picks_north.csv"); d = d[(d.catalog == "v4B p80") & (d.bin_km == 5) & d.used]
    def line(lo, la): ax.plot(lo, la, color="k", lw=7, zorder=8, solid_capstyle="butt"); ax.plot(lo, la, color=AXC, lw=4.6, zorder=9, solid_capstyle="butt")
    for code in ("JRS", "JRN", "SOV"):
        sec, ends, steps, az, L, _ = NL.build(code); u = d[(d.section == code) & ~d.axial & (d.sig_km <= 5)]
        for k, (p, r) in enumerate(ends):
            if ((u.s_km > L[k]["s0"] - 3) & (u.s_km < L[k]["s1"] + 3)).sum() < 2 or (code == "JRN" and k == 0): continue
            line(*sec.lonlat(*np.array([p, r]).T))
        for x in steps:
            if x: line(*sec.lonlat(*np.array([x["p0"], x["p1"]]).T))
    u = d[d.section == "EN"]; ax.scatter(u.lon, u.lat, s=105, marker="o", fc=AXC, ec="k", lw=1.6, zorder=10)
    for t, x, y in [("Cleft", -130.75, 44.72), ("Vance", -129.5, 45.35), ("Axial", -130.65, 45.95), ("Northern\nSymmetric", -128.55, 46.75), ("Endeavour", -128.2, 48.02), ("Sovanco\ntransform", -130.25, 48.6), ("Explorer\nRidge", -130.7, 49.52), ("Nootka\nfault zone", -127.72, 48.55)]:
        ax.text(x, y, t, fontsize=FS, weight="bold", ha="center", va="center", zorder=12, bbox=BOX)
    degfmt(ax); ax.set_xticks(range(-131, -127)); ax.set_title("a  Northern boundaries"); o = pd.read_csv(NB.OUT + "offsets_north.csv"); o = o[o.bin_km == 5].set_index(["section", "catalog"])
    K = [("JRS", "v4B p80", "Juan de Fuca Ridge, south of Axial"), ("JRN", "v4B p80", "Juan de Fuca Ridge, Axial to 47.5° N"), ("EN", "v4B p80", "Endeavour, south end"), ("EN", "Weekly 2013 (2003-2006)", "Endeavour, local array\n(Weekly et al. 2013)"), ("SOV", "v4B p80", "Sovanco transform (north +)")]; a = fig.add_subplot(gs[0, 1])
    for i, (s, c, n) in enumerate(K):
        r = o.loc[(s, c)]
        for pre, col, mk, dy in (("pb2002", BLUE, "o", -.02), ("axis", GREEN, "s", .17)):
            v, lo, hi = r[f"off_{pre}"], r[f"off_{pre}_lo"], r[f"off_{pre}_hi"]; a.errorbar(v, i + dy, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt=mk, ms=14, color=col, lw=4)
        a.text(-25.5, i - .17, n, fontsize=FS, weight="bold", va="bottom", ha="left", bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    a.axvline(0, color="0.35", lw=2.5, zorder=1); a.set_ylim(len(K) - .6, -.7); a.set_xlim(-26, 12); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("distance (km, east +), 95 %"); a.grid(axis="x", color="0.9"); a.set_axisbelow(True); a.set_title("b  Distance to each line")
    k = fig.add_subplot(gs[1, 1]); k.axis("off")
    k.legend(handles=[Line2D([], [], marker="o", lw=4, ms=14, color=BLUE, label="b: from PB2002"), Line2D([], [], marker="s", lw=4, ms=14, color=GREEN, label="b: from the seafloor axis"), Line2D([], [], color=AXC, lw=6, label="boundary from the earthquakes", path_effects=[pe.withStroke(linewidth=8.4, foreground="k")]), Line2D([], [], color=AXC, marker="o", mec="k", mew=1.6, ms=12, lw=0, label="earthquake axis, too short for a line"),
                       Line2D([], [], color=PBRED, lw=3.5, label="plate model PB2002"), Line2D([], [], color=CY, lw=4, label="axis mapped on the seafloor"), Line2D([], [], marker="o", lw=0, color="k", ms=7, label="earthquake")], loc="center left", bbox_to_anchor=(-.01, .5), frameon=False, borderpad=0)
    save(fig, "N1_north")


def F3():
    sec, ends, steps, rot = F.strand_frame(); bb = (-130.75, -126.35, 42.72, 44.82); fig = new(13.4); gs = fig.add_gridspec(3, 1, height_ratios=[2.05, 1, 1]); top = gs[0].subgridspec(1, 2, width_ratios=[2.35, 1]); ax = fig.add_subplot(top[0]); G.pale(ax, bb, step=1); e = epic()
    q = e[e.lon.between(*bb[:2]) & e.lat.between(*bb[2:]) & (e.spatial_sigma_km <= G.P80_KM)]; ax.scatter(q.lon, q.lat, s=2, color="k", alpha=.4, lw=0, rasterized=True, zorder=2); G.pb2002(ax, bb, color=PBRED, lw=2.6, zorder=7); boundary(ax, "BL", lw=4)
    for t, xy, tx in [("Cascadia\nDepression", (steps[1]["p0"] + steps[1]["p1"]) / 2, (-127.25, 44.3)), ("western step-over", (steps[2]["p0"] + steps[2]["p1"]) / 2, (-128.75, 44.64)), ("Gorda\nDepression\n(tentative)", (steps[0]["p0"] + steps[0]["p1"]) / 2, (-126.85, 43.6))]:
        lo, la = sec.lonlat(*xy); ax.annotate(t, (float(lo), float(la)), tx, fontsize=FS, ha="center", va="center", bbox=BOX, zorder=13, arrowprops=dict(arrowstyle="-|>", lw=2.2, color="k", shrinkB=4))
    ax.text(-128.45, 43.2, "Blanco Ridge", fontsize=FS, weight="bold", rotation=-22, ha="center", va="center", bbox=BOX, zorder=12); ax.text(-130.15, 43.95, "Juan de Fuca\nRidge", fontsize=FS, ha="center", va="center", bbox=BOX, zorder=12); ax.text(-127.35, 42.83, "Gorda Ridge", fontsize=FS, ha="center", va="center", bbox=BOX, zorder=12)
    ax.set_xticks(range(-130, -126)); ax.set_yticks([43, 43.5, 44, 44.5]); degfmt(ax); ax.set_title("a  Blanco transform and its step-overs"); k_ = fig.add_subplot(top[1]); k_.axis("off")
    a = fig.add_subplot(gs[1]); p = pd.read_csv(R + "FINAL_DB212/plate_boundaries/picks_v4B.csv"); p = p[(p.section == "BL") & (p.catalog == "v4B p80") & (p.used.astype(str) == "True")]; x, y = rot(np.c_[p.s_km, p.pick_u_km]); a.errorbar(x, y, yerr=p.sig_boot_km, fmt="o", ms=8, color=INK, lw=2, zorder=5)
    X, Y = rot(np.array([z for pair in ends for z in pair])); a.plot(X, Y, color="k", lw=7, solid_joinstyle="miter", zorder=3); a.plot(X, Y, color=AXC, lw=4.6, solid_joinstyle="miter", zorder=4); sp, up = G.pb2002_in_frame("BL"); sp = np.where(sp > 3, sp, np.nan); a.plot(*rot(np.c_[sp, up]), color=PBRED, lw=3)
    for k, y_ in ((0, -4.5), (1, 3.6), (2, 15)): m, _ = rot((steps[k]["p0"] + steps[k]["p1"]) / 2); a.text(m + 5, y_, f"{steps[k]['length_km']:.0f} km", ha="left", va="center", fontsize=FS + 1, weight="bold", zorder=7)
    a.set_ylabel("km across\n(north +)"); a.set_ylim(-10, 42); a.grid(axis="y", color="0.92"); a.set_title("b  Seen along the strands: flat strands, upright step-overs"); a.tick_params(labelbottom=False)
    d = fig.add_subplot(gs[2], sharex=a); L = F.labels(); L = L[L.seg == "BL"]; s, u = sec.su(L.lon.values, L.lat.values); L["x"], yy = rot(np.c_[s, u]); near = np.interp(L.x, X, Y); L = L[np.abs(yy - near) <= 15]; L["b"] = (L.x // 10) * 10 + 5
    h = L.groupby("b").agg(n=("ID", "size"), r1=("label", lambda v: 100 * (v == "swarm").mean()), r2=("label_r2", lambda v: 100 * (v == "swarm").mean())); h = h[h.index > 0]; ok = h.n >= 20
    d.bar(h.index[ok], h.r1[ok], width=9, color=VERM); d.plot(h.index[ok], h.r2[ok], "_", color="k", ms=20, mew=4); d.plot(h.index[~ok], np.full((~ok).sum(), -6), "x", color="0.5", ms=11, mew=2.5)
    for k in range(3): m, _ = rot((steps[k]["p0"] + steps[k]["p1"]) / 2); d.axvline(m, color="0.35", lw=2, ls=(0, (4, 3)), zorder=0)
    d.set_ylim(-12, 90); d.set_xlim(-6, 358); d.set_ylabel("swarm share (%)"); d.set_xlabel("distance along the strands from the east end (km)"); d.set_title("c  Where the swarms are"); print("F3 events within 15 km of the strands", len(L), "bins", len(h))
    H = [("a, b", [Line2D([], [], color=AXC, lw=6, label="boundary from\nthe earthquakes", path_effects=[pe.withStroke(linewidth=8.4, foreground="k")]), Line2D([], [], color=PBRED, lw=3.5, label="plate model PB2002")]), ("b", [Line2D([], [], marker="o", ms=8, lw=2, color=INK, label="earthquake axis,\nevery 5 km")]),
         ("c", [plt.Rectangle((0, 0), 1, 1, fc=VERM, label="swarm share, rule 1"), Line2D([], [], marker="_", lw=0, ms=20, mew=4, color="k", label="swarm share, rule 2"), Line2D([], [], marker="x", lw=0, ms=11, mew=2.5, color="0.5", label="under 20 events"), Line2D([], [], color="0.35", lw=2, ls=(0, (4, 3)), label="step-over")])]
    hs = []
    for t, v in H: hs += [Line2D([], [], lw=0, label=f"$\\bf{{panels\\ {t.replace(', ', chr(92) + ' and' + chr(92) + ' ')}}}$" if "," in t else f"$\\bf{{panel\\ {t}}}$")] + v
    k_.legend(handles=hs, loc="center left", bbox_to_anchor=(-.02, .5), frameon=False, borderpad=0, handlelength=1.6); save(fig, "F3_blanco")


def F5():
    L = F.labels(); ns = {}; exec((OL / "along_strike_shares.py").read_text().split("rows, bins = [], []")[0], ns)
    P = [("BL", "Blanco transform", "km from\neast", True), ("GR", "Gorda Ridge", "km from\nsouth", True), ("MFZ", "Mendocino transform", "km from\nwest", True), ("GP", "Gorda plate", "latitude\n(°N)", False), ("GS", "Gorda slab", "latitude\n(°N)", False)]
    C_ = [("background", "single event", "0.62", 5), ("multiplet", "2-4 events", "#56B4E9", 14), ("mainshock-aftershock", "mainshock-aftershock", GOLD, 24), ("swarm", "swarm", "#B2182B", 24), ("persistent source", "persistent source", PURP, 24)]
    fig = new(13.4); axs = fig.subplots(5, 1, sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1.05, 1, 1, 1]))
    for ax, (s, n, yl, along) in zip(axs, P):
        e = L[L.seg == s].copy()
        if along: y, d, _ = ns["project"](e, s); e["y"] = y; e = e[d <= 15]
        else: e["y"] = e.lat
        for k, _, c, z in C_: q = e[e.label == k]; ax.scatter(q.day, q.y, s=z, color=c, lw=0, alpha=.9 if z > 6 else .7, rasterized=True, zorder=3 if z > 20 else 2)
        ax.set_title(f"{n}: {100 * (L[L.seg == s].label == 'swarm').mean():.0f} % in swarms"); ax.set_ylabel(yl); ax.grid(axis="x", color="0.9"); ax.set_axisbelow(True)
    fig.align_ylabels(axs); x = axs[-1]; x.set_xlim(pd.Timestamp("2012-08-01"), pd.Timestamp("2015-09-15")); x.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); x.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.legend(handles=[Line2D([], [], marker="o", lw=0, ms=13, color=c, label=l) for _, l, c, _ in C_], loc="outside lower center", ncol=5, frameon=False, columnspacing=1.2, handletextpad=.1); save(fig, "F5_time")


def B1():
    import db225_figs as D
    g = pd.read_csv(BV + "b_map.csv"); s = pd.read_csv(BV + "b_by_segment.csv").set_index("seg"); bb = (-131.2, -122.6, 39.6, 50.2); fig = new(13.0); gs = fig.add_gridspec(2, 2, width_ratios=[1.36, 1.3], height_ratios=[1.5, 1]); ax = fig.add_subplot(gs[:, 0]); G.pale(ax, bb, step=4)
    q = g[(g.cat_hi - g.cat_lo < .5)]; h = ax.scatter(q.lon, q.lat, c=q.cat_b, cmap="RdYlBu_r", vmin=.6, vmax=1.8, s=98, marker="s", lw=0, zorder=4); newlines(ax, 2.4); degfmt(ax); ax.set_xticks([-130, -127, -124]); ax.set_title("a  b-value map"); cb = fig.colorbar(h, cax=ax.inset_axes([0, -.085, 1, .022]), orientation="horizontal", extend="both", ticks=[.6, 1, 1.4, 1.8]); cb.set_label("b-value"); ax.set_anchor("N")
    ax = fig.add_subplot(gs[0, 1]); k = 0; last = None; yt, yl = [], []
    for c, n, t in D.SEGN:
        k += .45 if last not in (None, t) else 0; last = t; r = s.loc[c]
        for p, dy, mk, ms, a in (("cat", -.16, "o", 13, 1), ("ours", .2, "D", 9, .6)): ax.errorbar(r[p + "_bpos"], k + dy, xerr=[[r[p + "_bpos"] - r[p + "_lo"]], [r[p + "_hi"] - r[p + "_bpos"]]], fmt=mk, ms=ms, color=D.TC[t], alpha=a, lw=3.5, mfc=D.TC[t] if p == "cat" else "w", mew=2.5)
        yt.append(k); yl.append(n); k += 1
    ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_ylim(k - .4, -.6); ax.axvline(1, color="0.5", lw=2, ls="--"); ax.grid(axis="x", color=".92"); ax.set_axisbelow(True); ax.set_xlabel("b-value, 95 %"); ax.set_title("b  By boundary"); ax.legend(handles=[Line2D([], [], marker="o", lw=0, ms=13, color="0.3", label="catalog\nmagnitude"), Line2D([], [], marker="D", lw=0, ms=10, mfc="w", mew=2.5, color="0.3", label="our local\nmagnitude")], loc="lower right", framealpha=.95, borderpad=.2)
    sys.path.insert(0, BV + "code"); import b1_segments as B; e, _ = B.load(); sub = gs[1, 1].subgridspec(1, 2); a0 = None
    for c, (nm, L) in enumerate([("c  Two transforms", [("BL", "Blanco", BLUE), ("MFZ", "Mendocino", INK)]), ("d  Ridge and margin", [("GR", "Gorda Ridge", VERM), ("MTJ", "triple junction", PURP), ("SIF", "interface zone", "#8a6500")])]):
        ax = fig.add_subplot(sub[c], sharey=a0); a0 = a0 or ax
        for j, (sg, n, col) in enumerate(L):
            m = np.round(e.magnitude[e.seg == sg].dropna().values.astype(float), 1); x = np.arange(0, 7, .1); N = np.array([(m >= v - 1e-6).sum() for v in x]); w = N > 0; ax.semilogy(x[w], N[w], color=col, lw=4); ax.text(.98, .98 - .095 * j, f"{n}, {s.loc[sg, 'cat_bpos']:.2f}", color=col, weight="bold", fontsize=SM, ha="right", va="top", transform=ax.transAxes)
        ax.set_xlim(.4, 6.8); ax.set_ylim(.8, 3e6); ax.set_xlabel("magnitude M"); ax.set_title(nm, fontsize=FS); ax.grid(color=".92")
        if c == 0: ax.set_ylabel("events of M or larger")
        else: ax.tick_params(labelleft=False)
    save(fig, "B1_bvalue")


def A1():
    from db224_alvin_labels import R as AR, G as GEO, zone
    from db224_alvin_reloc import xy, KX
    bb = (-125.5, -123.85, 44.12, 44.92); q = pd.read_parquet(AR + "results/labels_all.parquet"); c = pd.read_parquet(AR + "results/relocated.parquet"); fig = new(13.4); gs = fig.add_gridspec(1, 2, width_ratios=[1.72, 1]); lf = gs[0].subgridspec(3, 1, height_ratios=[1.62, 1, .5]); rt = gs[1].subgridspec(2, 1)
    ax = fig.add_subplot(lf[0]); G.pale(ax, bb, step=1); z = q[q.lon.between(*bb[:2]) & q.lat.between(*bb[2:])]; w = z[(z.lon < -124.9)]; z = z[z.lon >= -124.9]; ax.scatter(w.lon, w.lat, s=9, color="0.45", lw=0, alpha=.6, zorder=3); ax.scatter(z.lon, z.lat, s=16, color="k", lw=0, alpha=.65, zorder=4); faults(ax, bb, 1.2, z=2.5)
    for k, col in (("797", VERM), ("798", PURP)):
        for L in GEO["faults"][k]["lines"]: ax.plot(*np.array(L).T, color="white", lw=6, zorder=5); ax.plot(*np.array(L).T, color=col, lw=3.8, zorder=6)
    tip = np.array(GEO["alvin_canyon"]["se_tip"]); az = np.radians(112); far = tip + 22 * np.array([np.sin(az) / KX, np.cos(az) / 111.2]); ax.plot([tip[0], far[0]], [tip[1], far[1]], color=VERM, lw=3, ls=(0, (2, 1.5)), zorder=6); T = pd.read_csv(AR + "results/orientation.csv").set_index("cid")
    for k, col, t, off in ((1, BLUE, "b", (-124.28, 44.27)), (2, GREEN, "c", (-124.17, 44.72)), (3, "#E69F00", "25 Jan 2013", (-124.98, 44.36))):
        ax.scatter(T.lon[k], T.lat[k], s=430, fc="none", ec="white", lw=6, zorder=7); ax.scatter(T.lon[k], T.lat[k], s=430, fc="none", ec=col, lw=4, zorder=8); ax.annotate(t, (T.lon[k], T.lat[k]), off, fontsize=FS, weight="bold" if len(t) == 1 else "normal", ha="center", va="center", bbox=BOX, zorder=12, arrowprops=dict(arrowstyle="-", lw=2, color="k", shrinkB=12))
    ax.scatter([-124.489, -124.300], [44.334, 44.664], marker="*", s=430, fc="#FFD400", ec="k", lw=1.5, zorder=9)
    for t, x, y, r, col in [("Alvin Canyon fault", -125.02, 44.6, -20, VERM), ("Daisy Bank fault", -124.83, 44.765, -25, PURP), ("Stonewall", -124.49, 44.78, -66, FC)]: ax.text(x, y, t, fontsize=FS, weight="bold", color=col, rotation=r, ha="center", va="center", zorder=12, bbox=BOX)
    ax.text(-123.95, 44.5, "coast", fontsize=FS, rotation=90, ha="center", va="center", color="0.25"); degfmt(ax); ax.set_xticks([-125, -124.5, -124]); ax.set_yticks([44.2, 44.4, 44.6, 44.8]); ax.set_title("a  Earthquakes 2010-2016 off central Oregon"); ax.set_anchor("N")
    for j, (k, ttl) in enumerate(((1, "b  Fault-end cluster"), (2, "c  Northern cluster"))):
        a = fig.add_subplot(rt[j]); g = c[(c.cid == k) & c.time.dt.year.isin([2012, 2015])]; p = xy(g.lon, g.lat); yr = g.time.dt.year
        for v in (2012, 2015): p[(yr == v).values] -= np.median(p[(yr == v).values], 0)
        for lab, sel, col in (("2012", yr == 2012, BLUE), ("2015", yr == 2015, VERM)):
            s = sel.values
            if s.any(): a.errorbar(*p[s].T, xerr=g.madH[s], yerr=g.madH[s], fmt="none", ecolor=col, alpha=.4, lw=1.6, zorder=2); a.scatter(*p[s].T, s=60 * 2.2 ** (g.mag[s] - 1), fc=col, ec="white", lw=1.2, alpha=.9, zorder=3, label=f"{lab} ({s.sum()})")
        st = np.radians(112 if k == 1 else 117); h = 1.45 if k == 1 else 2.1; o = np.array([.2 * h, -.78 * h]); v = .45 * h * np.array([np.sin(st), np.cos(st)]); fc = VERM if k == 1 else PURP; a.plot(*np.array([o - v, o + v]).T, color=fc, lw=5); a.text(o[0] - v[0] - .05 * h, o[1] - .02 * h, "strike of\nthe fault", fontsize=FS, ha="right", va="center", color=fc)
        a.set_xlim(-h, h); a.set_ylim(-h, h); a.set_aspect("equal"); a.grid(color="0.92"); a.set_axisbelow(True); a.set_xlabel("km east of the centre"); a.set_ylabel("km north"); a.set_title(ttl)
        l = a.legend(loc="upper left" if k == 1 else "upper right", frameon=False, handletextpad=.1, borderpad=.1); [x.set_sizes([150]) for x in l.legend_handles]
    a = fig.add_subplot(lf[1]); s = q[q.zone == "S"]
    for ty, col, n in (("background", "0.55", "single event"), ("multiplet", "#56B4E9", "cluster of 2 to 4"), ("mainshock-aftershock", GREEN, "mainshock-aftershock"), ("swarm", VERM, "swarm (rule 1)")): g = s[s.type1 == ty]; a.scatter(g.t, g.M, s=70, color=col, ec="white", lw=.8, label=n, zorder=3)
    f = pd.read_csv(SHOT + "airgun_flags_v4B.csv"); f["zone"] = zone(f); f = f[f.zone == "S"]; a.scatter(pd.to_datetime(f.time, utc=True), f.magnitude, s=55, marker="x", color="k", lw=2, label=f"airgun shots, removed ({len(f)})", zorder=2)
    a.set_ylabel("magnitude"); a.set_ylim(.2, 6.2); a.set_yticks([1, 2, 3, 4]); a.legend(loc="upper left", ncol=2, frameon=False, handletextpad=0, columnspacing=.6, borderpad=0, fontsize=SM); t0, t1 = pd.Timestamp("2010-01-01", tz="UTC"), pd.Timestamp("2017-01-01", tz="UTC"); a.set_xlim(t0, t1); a.grid(axis="y", color="0.92"); a.set_axisbelow(True); a.tick_params(labelbottom=False); a.set_title(f"d  Within 12 km of cluster b ({len(s)} earthquakes)")
    b = fig.add_subplot(lf[2], sharex=a); st = pd.read_csv("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv"); st = st[(st.seafloor.astype(str) == "True") & (np.hypot((st.lon + 124.467) * KX, (st.lat - 44.352) * 111.2) <= 100)]; s0, s1 = [pd.to_datetime(st[x], utc=True, errors="coerce") for x in ("epoch_start", "epoch_end")]; mo = pd.date_range(t0, t1, freq="MS")
    n = [len(st[(s0 <= m + pd.Timedelta(days=15)) & (s1.fillna(t1) >= m + pd.Timedelta(days=15))].drop_duplicates(["network", "station"])) for m in mo]; b.fill_between(mo, n, step="post", color="0.7"); b.set_ylabel("stations"); b.set_title("e  Seafloor stations within 100 km"); b.xaxis.set_major_locator(mdates.YearLocator()); b.xaxis.set_major_formatter(mdates.DateFormatter("%Y")); fig.align_ylabels([a, b]); save(fig, "A1_alvin")


def S4():
    import db224_airgun as AG
    f = pd.read_csv(SHOT + "airgun_flags_v4B.csv"); n = AG.nav("MGL1211"); n["t"] = pd.Timestamp("2012-01-01", tz="UTC") + pd.to_timedelta(n.h, unit="h"); n = n[n.t.between("2012-07-03T21:04", "2012-07-06T08:00")]; fig = new(8.6); gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1]); ax = fig.add_subplot(gs[0]); bb = (-125.25, -123.95, 44.0, 44.78); G.pale(ax, bb, step=1)
    ax.plot(n.ship_longitude, n.ship_latitude, color="white", lw=4, zorder=3); ax.plot(n.ship_longitude, n.ship_latitude, color=BLUE, lw=2.4, zorder=4, label="ship track, 3-6 July 2012"); g, p = f[f.shot == "airgun shot"], f[f.shot != "airgun shot"]
    for r in g.itertuples(): ax.plot([r.lon, r.ship_lon], [r.lat, r.ship_lat], color="k", lw=1, zorder=5)
    ax.scatter(g.lon, g.lat, s=55, fc=VERM, ec="white", lw=1, zorder=6, label=f"catalog event at a shot time ({len(g)})"); ax.scatter(p.lon, p.lat, s=75, fc="none", ec=VERM, lw=2.5, zorder=6, label=f"probable shot ({len(p)})"); fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    degfmt(ax); ax.set_xticks([-125, -124.5, -124]); ax.set_yticks([44, 44.2, 44.4, 44.6]); ax.set_title("a  Airgun shots in the catalog"); ax.set_anchor("N"); a = fig.add_subplot(gs[1]); x = np.sort(g.ship_km); a.step(np.r_[0, x], 100 * np.arange(len(x) + 1) / len(x), where="post", color=VERM, lw=4.5)
    for v in (50, 90): k = np.percentile(x, v); a.plot([0, k, k], [v, v, 0], color="0.4", lw=2, ls="--"); a.annotate(f"{v} % within\n{k:.0f} km", (k, v), (8.3, v - 13), fontsize=FS, va="center", arrowprops=dict(arrowstyle="-", lw=1.8, color="0.3"))
    a.set_xlim(0, 15); a.set_ylim(0, 102); a.set_xlabel("epicentre to ship (km)"); a.set_ylabel("% of shots"); a.grid(color="0.92"); a.set_title("b  Accuracy on the shelf"); save(fig, "S4_airgun")


def S5():
    D = pickle.load(open(AL + "shots/records.pkl", "rb")); t0, g = D["t0"], D["shots"]; fig = new(13.4); gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.6]); ax = fig.add_subplot(gs[0])
    for j, (s, n) in enumerate([("I02D.TA", "I02D"), ("JEDS.UW", "JEDS"), ("BABR.UW", "BABR")]): _, t, y = D["long", s][0]; w = (t > t0) & (t < t0 + 780); y = y[w] / np.percentile(np.abs(y[w]), 99.7); ax.plot((t[w] - t0) / 60, np.clip(y, -1.1, 1.1) * .45 - j, color=INK, lw=.8)
    for x in g.t[(g.t > t0) & (g.t < t0 + 780)]: ax.axvline((x - t0) / 60, color=VERM, lw=3, alpha=.75, zorder=1)
    ax.set_yticks([0, -1, -2], ["I02D", "JEDS", "BABR"], weight="bold"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_xlim(0, 13); ax.set_ylim(-2.6, .65); ax.set_xlabel(f"minutes after {pd.Timestamp(t0, unit='s'):%H:%M:%S} UTC, 4 July 2012"); ax.set_title("a  Thirteen minutes of shooting"); ax.legend(handles=[Line2D([], [], color=VERM, lw=4, label="origin time of a removed event")], loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False, borderaxespad=0)
    sub = gs[1].subgridspec(1, 2); ks = sorted({k[1] for k in D if k[0] == "shot"})
    for c, (s, nm) in enumerate([("I02D.TA", "b  Station I02D"), ("BABR.UW", "c  Station BABR")]):
        ax = fig.add_subplot(sub[c]); Q = []
        for k in ks:
            ot, r = D["shot", k, s]
            if r and len(r) == 3: _, t, y = r[0]; n = np.abs(y[(t < ot)]).std() + 1e-9; Q.append((np.abs(y[(t > ot) & (t < ot + 40)]).max() / n, ot, r, f"shot, {pd.Timestamp(ot, unit='s'):%-d %B %H:%M}, M {g.magnitude[k]:.1f}", VERM))
        Q = sorted(Q, key=lambda x: -x[0])[:4]
        for i, lab in ((152737, "earthquake, August 2015, M 2.3"), (26478, "earthquake, March 2012, M 3.0")):
            ot, r = D["eq", i, s]
            if r: Q.append((0, ot, r, lab, INK))
        for j, (_, ot, r, lab, col) in enumerate(Q):
            for q, (_, t, y) in enumerate((r[0], r[1])): w = (t > ot - 5) & (t < ot + 45); m = max(np.abs(yy[(tt > ot) & (tt < ot + 45)]).max() for _, tt, yy in r[:2]); ax.plot(t[w] - ot, np.clip(y[w] / m, -1, 1) * .15 - j - .08 - .32 * q, color=col, lw=1.1, alpha=1 if q == 0 else .6)
            ax.text(-5, -j + .25, lab, fontsize=FS, color=col, weight="bold", va="center")
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-5, 45); ax.set_ylim(-5.6, .45); ax.set_xlabel("seconds after origin"); ax.set_title(nm)
    save(fig, "S5_airgun_records")


def S7():
    c = pd.read_csv(SC + "corrections_table.csv"); c = c[(c.nP >= 50) & (c.nS >= 50) & c.lat.notna()].copy(); c["SP"] = c.S - c.P; bb = (-131.2, -120.8, 39.4, 50.6); T = open(SC + "code/a3_land.py").read(); B = eval(re.search(r"^B=(\{.*?\})$", T, re.S | re.M).group(1)); l = c[~c.obs]; rng = np.random.default_rng(3)
    fig = new(12.8); gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1]); rt = gs[1].subgridspec(2, 1, height_ratios=[1.15, 1]); ax = fig.add_subplot(gs[0]); G.pale(ax, bb, step=4)
    for o, mk in ((False, "^"), (True, "o")): q = c[c.obs == o]; h = ax.scatter(q.lon, q.lat, c=q.SP, cmap="PuOr_r", vmin=-1.5, vmax=2.4, s=85, marker=mk, ec="k", lw=.7, zorder=5)
    degfmt(ax); ax.set_xlim(*bb[:2]); ax.set_ylim(*bb[2:]); ax.set_xticks([-130, -127, -124, -121]); cb = fig.colorbar(h, ax=ax, orientation="horizontal", fraction=.035, pad=.02, extend="both"); cb.set_label("S minus P correction (s); positive: S late"); ax.set_title("a  Station corrections, S minus P"); ax.set_anchor("N"); ax.legend(handles=[Line2D([], [], marker="o", lw=0, ms=12, mfc="w", mec="k", label="seafloor"), Line2D([], [], marker="^", lw=0, ms=12, mfc="w", mec="k", label="land")], loc="lower left", handletextpad=.1)
    ax = fig.add_subplot(rt[0]); Q = []
    for n, (a, b, x, y) in B.items(): q = l[l.lat.between(a, b) & l.lon.between(x, y)].SP.values; z = np.percentile([np.median(rng.choice(q, len(q))) for _ in range(2000)], [2.5, 97.5]); Q.append((np.median(q), *z, n, len(q)))
    Q = sorted(Q); lab = []
    for k, (m, lo, hi, n, N) in enumerate(Q): print(n, N, round(m, 2), np.round([lo, hi], 2)); ax.errorbar(m, k, xerr=[[m - lo], [hi - m]], fmt="o", ms=14, lw=4, color=VERM if m > .3 else "0.35" if m > 0 else BLUE); lab.append(f"{n.replace(' (Siletzia)', '').replace('Franciscan, ', '').replace(' and Grays Harbor', '').replace(' and Portland', '').replace('Seattle and Tacoma', 'Seattle')} ({N})")
    [ax.text(-.62, k + .2, t, fontsize=FS, va="bottom", bbox=dict(fc="w", ec="none", pad=1), zorder=1) for k, t in enumerate(lab)]; ax.set_yticks([]); ax.set_xlim(-.65, 1.3); ax.set_ylim(-.5, len(lab) - .1); ax.spines["left"].set_visible(False); ax.axvline(0, color=".5", lw=2, ls="--"); ax.set_xlabel("S minus P correction (s), 95 %"); ax.set_xticks([-.5, 0, .5, 1]); ax.set_title("b  Land, by geology", loc="left", x=0)
    ax = fig.add_subplot(rt[1]); q = c[c.station.str.endswith(".7D")].copy(); q["site"] = [s.split(".")[0][:-1] for s in q.station]; q["yr"] = [s.split(".")[0][-1] for s in q.station]; P = []
    for _, g in q.groupby("site"): g = g.sort_values("yr").SP.values; P += [(g[i], g[k]) for i in range(len(g)) for k in range(i + 1, len(g))]
    P = np.array(P); print("seafloor pairs", len(P), np.median(np.abs(P[:, 0] - P[:, 1])).round(2)); ax.scatter(*P.T, s=110, color=BLUE, ec="k", lw=.8, label="same seafloor site"); xy = np.c_[l.lon * 78.6, l.lat * 111.2]; D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]); i, k = np.where(np.triu(D < 1, 1)); v = l.SP.values; print("land pairs", len(i), np.median(np.abs(v[i] - v[k])).round(2))
    ax.scatter(v[i], v[k], s=95, marker="^", color=GOLD, ec="k", lw=.8, label="land, within 1 km"); a, b = -1.6, 4.2; ax.plot([a, b], [a, b], color=".4", lw=2); ax.set_xlim(a, b); ax.set_ylim(a, b); ax.set_xticks([-1, 0, 1, 2, 3, 4]); ax.set_yticks([-1, 0, 1, 2, 3, 4]); ax.set_aspect("equal"); ax.set_xlabel("first station or year (s)"); ax.set_ylabel("second (s)"); ax.set_title("c  Repeatability"); ax.legend(loc="upper left", frameon=False, borderpad=0, handletextpad=.1); save(fig, "S7_station_corrections")


def S8():
    import db227_figs as D
    d = pd.read_csv(SMD + "code/t4_depth_by_model.csv"); bb = (-131.6, -120.4, 39.2, 50.6); fig = new(12.6); gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1]); ax = fig.add_subplot(gs[0]); G.pale(ax, bb, step=4); newlines(ax, 3)
    for n, x0, x1, y0, y1, c, s in D.TILES: ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=c, lw=4.4, ls="--" if s else "-", zorder=7))
    for n, x, y, c, ha, va in (("Ridges, north\n(left out)", -130.8, 48.4, "0.25", "left", "top"), ("Washington", -121.2, 49.6, GREEN, "right", "top"), ("Oregon", -121.2, 45.6, "#9a6500", "right", "top"), ("Blanco", -130.4, 42.8, VERM, "left", "bottom"), ("Mendocino-Gorda", -122.7, 39.7, PURP, "right", "bottom")): ax.text(x, y, n, color=c, ha=ha, va=va, fontsize=FS, weight="bold", bbox=BOX, zorder=9)
    for n, x, y in (("Nootka check", -127.9, 49.15), ("Blanco check", -128.2, 43.75)): ax.plot(x, y, "*", ms=26, mfc="#FFD400", mec="k", mew=1.5, zorder=9); ax.text(*((-128.5, 49.66) if n[0] == "N" else (-129.15, 43.33)), n, fontsize=FS, va="center", ha="center", bbox=BOX, zorder=9)
    degfmt(ax); ax.set_xlim(*bb[:2]); ax.set_ylim(*bb[2:]); ax.set_xticks([-130, -127, -124, -121]); ax.set_title("a  Tiles of the velocity model"); ax.set_anchor("N"); sub = gs[1].subgridspec(3, 1); d["nm"] = d.run.str.replace("Catalog used here", "This catalog")
    for k, (c, t) in enumerate((("nootka_km", "b  Nootka"), ("blanco_km", "c  Blanco"), ("mt_km", "d  Moment tensors"))):
        ax = fig.add_subplot(sub[k]); y = np.arange(len(d))[::-1]; col = [BLUE if q == "catalog" else GREEN if "ocean" in q else VERM for q in d.type]; ax.axvline(0, color=".4", lw=2); ax.hlines(y, 0, d[c], color=col, lw=5, alpha=.45); ax.scatter(d[c], y, s=180, c=col, ec="k", zorder=5); lim = dict(nootka_km=(-3, 53), blanco_km=(-.8, 8.6), mt_km=(-2, 29))[c]
        for a, b in zip(d[c], y):
            if np.isfinite(a): ax.text(max(a, 0) + .04 * (lim[1] - lim[0]), b, f"{a:+.1f}", va="center", fontsize=FS)
        ax.set_yticks(y); ax.set_yticklabels(d.nm); ax.set_title(t); ax.set_xlim(*lim); ax.set_ylim(-.6, len(d) - .4); ax.set_xlabel("km too deep")
    save(fig, "S8_tiles_depth")


def S9():
    from matplotlib.colors import ListedColormap, BoundaryNorm
    sys.path.insert(0, SMD + "code"); import t5_usgs_grid as U
    g = pd.read_csv(SMD + "sites_regions_usgs.csv", index_col=0); h = pd.read_csv(SMD + "sites_rychert_usgs.csv", index_col=0); bb = (-131.2, -123.4, 39.6, 48.6); fig = new(13.4); gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1]); rt = gs[1].subgridspec(3, 1); ax = fig.add_subplot(gs[0]); G.pale(ax, bb, step=4)
    X, Y = np.meshgrid(np.linspace(*bb[:2], 620), np.linspace(*bb[2:], 900)); Z = U.grid(X.ravel(), Y.ravel()).reshape(X.shape); lev = [100, 250, 500, 1000, 1500, 2400]; cm = ListedColormap(["#fff3c9", "#fdd27f", "#f29b4b", "#cf5a2b", "#7f2a12"]); q = ax.contourf(X, Y, Z, levels=lev, cmap=cm, norm=BoundaryNorm(lev, 5), alpha=.8, zorder=2); newlines(ax, 3)
    p = pd.read_csv("/wd4/mdenolle_sediment_surveys/survey_points.csv"); v = p[p.thickness_m.notna() | p.thickness_km.notna()]; v = v[v.key != "p138bzra"]; m = v.thickness_km.fillna(v.thickness_m / 1000) * 1000; u = p[p.key == "nedimovic2008"]
    ax.plot(u.lon, u.lat, ".", ms=5, c="0.15", zorder=6); ax.scatter(v.lon, v.lat, marker="D", s=95, c=np.clip(m, 101, 2399), cmap=cm, norm=BoundaryNorm(lev, 5), ec="k", lw=1, zorder=7); ax.plot(h.lon, h.lat, "o", ms=11, mfc="w", mec="k", mew=2, zorder=8); ax.set_xticks([-130, -128, -126, -124]); degfmt(ax); ax.set_xlim(*bb[:2]); ax.set_ylim(*bb[2:]); ax.set_title("a  Sediment thickness"); ax.set_anchor("N")
    c = fig.colorbar(q, ax=ax, orientation="horizontal", pad=.02, fraction=.04); c.set_label("sediment thickness (m)")
    def fit(ax, x, y, col, mk="o", lab=None, ms=12): ax.plot(x, y, mk, ms=ms, mfc=col, mec="k", mew=1, alpha=.85, label=lab)
    L = dict(frameon=False, handletextpad=0, borderpad=0)
    ax = fig.add_subplot(rt[0]); fit(ax, h.usgs_m / 1000, h.lit_rychert_dT_s, BLUE, lab="stations in a"); z = pd.read_csv(SMD + "zhu_delay_thickness.csv"); fit(ax, z.H, z.v, PURP, "D", "Zhu et al. 2020", 10); ax.legend(loc="lower right", **L); ax.set_xlabel("sediment thickness (km)"); ax.set_ylabel("S delay (s)"); ax.set_title("b  Delay and thickness"); ax.set_ylim(0, 2.75)
    ax = fig.add_subplot(rt[1]); k = np.median((h.lit_rychert_dT_s - h["v0.5.3-B|SP5"]).dropna()); ax.plot([0, 3.4], [k, 3.4 + k], "--", c=".4", lw=2.5); fit(ax, h["v0.4.2|SP5"], h.lit_rychert_dT_s, VERM, "s", "tiles 3 (v0.4.2)"); fit(ax, h["v0.5.3-B|SP5"], h.lit_rychert_dT_s, GREEN, "o", "sediment added (v0.5.3)")
    ax.set_xlabel("S minus P time in the model (s)"); ax.set_ylabel("S delay (s)"); ax.set_title("c  Delay and velocity models"); ax.set_xlim(.5, 3.0); ax.set_xticks([1, 1.5, 2, 2.5, 3]); ax.set_ylim(0, 3.7); ax.legend(loc="upper left", **L)
    ax = fig.add_subplot(rt[2]); sh = g.reg.str.startswith("shelf"); xa = g.reg == "Axial"; dw = ~sh & ~xa; t = g["v0.5.3-B|SP5"]; fit(ax, t[dw], g.C[dw], "0.72", "o", "deep water", 10); fit(ax, t[xa], g.C[xa], GOLD, "^", "Axial", 13); fit(ax, t[sh], g.C[sh], PURP, "D", "shelf and slope", 11)
    k = np.median((g.C - t)[sh].dropna()); ax.plot([0, 3.4], [k, 3.4 + k], "--", c=".4", lw=2.5); ax.set_xlabel("S minus P time in the model (s)"); ax.set_ylabel("S minus P (s)"); ax.set_title("d  Station corrections"); ax.set_xlim(.5, 3.0); ax.set_xticks([1, 1.5, 2, 2.5, 3]); ax.legend(loc="upper left", ncol=2, columnspacing=.6, **L); ax.set_ylim(-1.2, 4.6); save(fig, "S9_sediment")


def FM1():
    Rf = AL + "fm/"; src = open(Rf + "code/f7_score.py").read(); ns = dict(np=np, pd=pd, R=Rf); exec(src[:src.index("K={k:")], ns); p, takeoff, OR3 = ns["p"], ns["takeoff"], ns["OR3"]
    m = pd.read_parquet(Rf + "traces_meta.parquet"); Z = np.load(Rf + "traces.npz")["hp"]; t = (np.arange(Z.shape[1]) - 400) / 100; KX = np.cos(np.radians(44.4)) * 111.19; fig = new(13.6); gs = fig.add_gridspec(3, 1, height_ratios=[1.32, 1, 1]); r0 = gs[0].subgridspec(1, 3, width_ratios=[1, .9, .8]); r2 = gs[2].subgridspec(1, 3, width_ratios=[1, 1, 1.25])
    for c, (z, ti, lo, la) in enumerate([("S", "a  Fault-end cluster (7 events)", -124.478, 44.362), ("T", "b  Mapped trace (4 events)", -124.640, 44.425)]):
        ax = fig.add_subplot(r0[c]); bb = (-125.75, -121.95, 43.0, 46.0); G.pale(ax, bb, step=3)
        for a0, col in ((112, VERM), (292, VERM), (22, BLUE), (202, BLUE)): a = np.radians(np.linspace(a0, a0 + 90, 40)); r = 600; ax.add_patch(Polygon(np.c_[np.r_[lo, lo + r * np.sin(a) / KX], np.r_[la, la + r * np.cos(a) / 111.19]], fc=col, alpha=.16, lw=0, zorder=2.5))
        q = p[p.zone == z].groupby("station").agg(pol=("pol", "mean"), n=("pol", "size"), lon=("lon", "first"), lat=("lat", "first"))
        for s, mk, col in ((1, "^", VERM), (-1, "v", BLUE)): u = q[np.sign(q.pol) == s]; ax.scatter(u.lon, u.lat, s=170, marker=mk, fc=col, ec="k", lw=1.3, zorder=6)
        u = q[q.pol == 0]; ax.scatter(u.lon, u.lat, s=120, marker="D", fc="w", ec="k", lw=1.8, zorder=6); ax.scatter([lo], [la], s=430, marker="*", fc="#FFD400", ec="k", lw=1.6, zorder=8); ax.set_xlim(bb[:2]); ax.set_ylim(bb[2:]); degfmt(ax); ax.set_xticks([-125, -124, -123, -122]); ax.set_xticks([-125, -123.5, -122]); ax.set_yticks([43, 44, 45, 46]); ax.set_title(ti, fontsize=FS)
        if c: ax.set_yticklabels([])
    k = fig.add_subplot(r0[2]); k.axis("off"); k.legend(handles=[Line2D([], [], marker="^", lw=0, mfc=VERM, mec="k", ms=15, label="first motion up"), Line2D([], [], marker="v", lw=0, mfc=BLUE, mec="k", ms=15, label="first motion down"), Line2D([], [], marker="D", lw=0, mfc="w", mec="k", ms=12, label="both"), plt.Rectangle((0, 0), 1, 1, fc=VERM, alpha=.25, label="up, if the fault\nslipped"), plt.Rectangle((0, 0), 1, 1, fc=BLUE, alpha=.25, label="down, if the fault\nslipped")], loc="center left", bbox_to_anchor=(0, .5), frameon=False, borderpad=0, handlelength=1.4, labelspacing=.6)
    ax = fig.add_subplot(gs[1]); pair = [("BABR.UW", "62 km, 63°"), ("I02D.TA", "59 km, 120°"), ("H04D.TA", "139 km, 86°"), ("B028.PB", "121 km, 83°"), ("BUCK.UO", "124 km, 101°")]
    for j, (ID, col, lab) in enumerate([(26705, "k", "fault-end cluster, 20 March 2012, M 2.9"), (47156, "#7A3E9D", "on the mapped trace, 25 January 2013, M 3.1")]):
        for k, (st, tx) in enumerate(pair):
            i = m[(m.ID == ID) & (m.station == st)].index
            if not len(i): continue
            v = Z[i[0]]; w = (t > -.5) & (t < .38); y = v[w]; e = np.abs(v[(t > -.05) & (t < .3)]).max(); ax.plot(k + (t[w] + .5), np.clip(y / e * 1.1, -.8, .8) - 2.5 * j, color=col, lw=2.4)
            if j == 0: ax.text(k + .42, 1.0, f"{st.split('.')[0]}\n{tx}", ha="center", va="bottom", fontsize=FS)
        ax.text(0, -2.5 * j - 1.2, lab, color=col, weight="bold", fontsize=FS, va="center")
    ax.plot([4.55, 4.75], [-3.95, -3.95], "k", lw=3); ax.text(4.65, -3.85, "0.2 s", ha="center", va="bottom", fontsize=FS); ax.set_xlim(-.05, 4.95); ax.set_ylim(-4.1, 2.35); ax.axis("off"); ax.set_title("c  Same stations, opposite first motions", loc="left")
    def proj(n, e, d): f = np.where(d < 0, -1, 1); n, e, d = n * f, e * f, d * f; r = np.sqrt(np.maximum(1 - d, 0)); h = np.hypot(n, e) + 1e-12; return e / h * r, n / h * r
    def plane(ax, s, d, **k): s, d = np.radians(s), np.radians(d); a = np.linspace(0, np.pi, 200); st = np.array([np.cos(s), np.sin(s), 0]); dp = np.array([-np.sin(s) * np.cos(d), np.cos(s) * np.cos(d), np.sin(d)]); v = np.outer(np.cos(a), st) + np.outer(np.sin(a), dp); ax.plot(*proj(*v.T), **k)
    for c, (z, ti) in enumerate([("S", "d  Fault-end cluster"), ("T", "e  On the mapped trace")]):
        ax = fig.add_subplot(r2[c]); q = p[p.zone == z]; i, a = np.radians(takeoff(OR3, 12, q.dist.values)), np.radians(q.az.values); x, y = proj(np.sin(i) * np.cos(a), np.sin(i) * np.sin(a), np.cos(i)); g = np.linspace(0, 2 * np.pi, 300); ax.plot(np.cos(g), np.sin(g), "k", lw=2.2)
        for s, d in ((5, 45), (185, 45)) if z == "S" else ((23, 27), (178, 65)): plane(ax, s, d, color="k", lw=3)
        for s, d in ((112, 90), (22, 90)): plane(ax, s, d, color="#117733", lw=2.6, ls=(0, (4, 2)))
        for s, mk, col in ((1, "^", VERM), (-1, "v", BLUE)): u = q.pol.values == s; ax.scatter(x[u], y[u], s=125, marker=mk, fc=col, ec="k", lw=1, zorder=5, alpha=.9)
        ax.text(0, 1.04, "N", ha="center", va="bottom", fontsize=FS); ax.text(1.06, 0, "E", va="center", fontsize=FS); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.05, 1.25); ax.set_ylim(-1.05, 1.28); ax.set_title(ti)
    k = fig.add_subplot(r2[2]); k.axis("off"); k.legend(handles=[Line2D([], [], color="k", lw=3, label="published thrust\n(d: 2012 and 2017 type;\ne: July 2004)"), Line2D([], [], color="#117733", lw=2.6, ls=(0, (4, 2)), label="vertical slip plane on\nthe fault strike, 112°")], loc="center left", bbox_to_anchor=(0, .45), frameon=False, borderpad=0, labelspacing=.8); save(fig, "FM1_first_motions")


def SP1():
    r = pd.read_parquet(AL + "sp/ratios.parquet"); V_ = pickle.load(open(AL + "sp/traces.pkl", "rb")); ref = pd.read_parquet(AL + "sp/reference.parquet"); ref = ref[ref.ok]; pol = pd.read_parquet(AL + "fm/polarities_used.parquet").set_index(["ID", "station"]).pol
    fig = new(13.6); gs = fig.add_gridspec(2, 1, height_ratios=[1.45, 1]); sub = gs[0].subgridspec(4, 2); ST = [("I02D.TA", "I02D"), ("B030.PB", "B030"), ("I03D.TA", "I03D"), ("JEDS.UW", "JEDS")]
    for c, (ID, ti, col) in enumerate([(26478, "a  Fault end, March 2012, M 3.0", INK), (47156, "b  Mapped trace, January 2013, M 3.1", "#7A3E9D")]):
        for k, (s, n) in enumerate(ST):
            ax = fig.add_subplot(sub[k, c]); q = r[(r.ID == ID) & (r.station == s)]
            if not len(q) or q.i.iloc[0] < 0: ax.axis("off"); ax.text(.5, .5, f"{n}: no record", transform=ax.transAxes, ha="center"); continue
            q = q.iloc[0]; V = V_[int(q.i)]; t = np.arange(V.shape[1]) * .01 - 12; e = np.sqrt((V ** 2).sum(0)); m = e[(t > -3) & (t < q.sp + 5)].max(); w = (t > -2) & (t < 23); ax.axvspan(-.2, min(2, .8 * q.sp), color=BLUE, alpha=.2, lw=0); ax.axvspan(q.sp - .2, q.sp + 3, color=VERM, alpha=.2, lw=0)
            for a in range(3): ax.plot(t[w], V[a][w] / m * .55 - a * .8, color=col, lw=1)
            p = pol.get((ID, s), None); p = p if np.isscalar(p) or p is None else p.iloc[0]; ax.text(1, .03, f"{n}   S/P {10 ** q.lr:.1f}" + ("" if p is None else "   first motion " + ("up" if p > 0 else "down")), transform=ax.transAxes, ha="right", va="bottom", fontsize=FS, weight="bold", bbox=dict(fc="w", ec="none", pad=1, alpha=.85))
            ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-2, 23); ax.set_ylim(-3.2, .65)
            if k == 0: ax.set_title(ti)
            if k < 3: ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
            else: ax.set_xlabel("seconds after the P wave")
    sub = gs[1].subgridspec(1, 2, width_ratios=[1.1, 1]); ax = fig.add_subplot(sub[0]); j = pd.read_csv(AL + "sp/shared_stations.csv").sort_values("obs"); u = ref.groupby("station").lr.agg(["median", "size"]); u = u[u["size"] >= 10]["median"]
    for k, q in enumerate(j.itertuples()):
        ax.plot([q.lr_T, q.lr_S], [k, k], color="0.6", lw=3, zorder=1); ax.scatter(q.lr_S, k, s=150, color=INK, zorder=3); ax.scatter(q.lr_T, k, s=150, color="#B58AD0", marker="s", ec="#7A3E9D", lw=2, zorder=3)
        if q.station in u.index: ax.scatter(u[q.station], k, s=260, marker="|", color=GREEN, lw=5, zorder=4)
    ax.set_yticks(range(len(j))); ax.set_yticklabels([s.split(".")[0] for s in j.station], fontsize=SM); ax.set_xticks(np.log10([1, 2, 4])); ax.set_xticklabels(["1", "2", "4"]); ax.set_xlabel("S/P amplitude ratio"); ax.grid(axis="x", color="0.9"); ax.set_axisbelow(True); ax.set_title("c  Ratio at the 13 shared stations")
    fig.legend(handles=[Line2D([], [], marker="o", lw=0, ms=13, color=INK, label="fault-end cluster"), Line2D([], [], marker="s", lw=0, ms=13, mfc="#B58AD0", mec="#7A3E9D", mew=2, label="on the mapped trace"), Line2D([], [], marker="|", lw=0, ms=18, mew=5, color=GREEN, label="usual ratio of the station")], title="", loc="outside lower left", frameon=False, ncol=3, columnspacing=1.4, handletextpad=.1)
    ax = fig.add_subplot(sub[1]); T = [("both groups", "as measured", .17, .64, INK), ("both groups", "offset left free", -.03, .27, "0.5"), ("fault end only", "as measured", -.08, .20, INK), ("fault end only", "offset left free", -.06, .17, "0.5")]
    for k, (a, b, lo, hi, col) in enumerate(T): ax.plot([lo, hi], [k, k], color=col, lw=9, solid_capstyle="butt"); ax.text(-.24, k - .16, f"{a}, {b}", fontsize=FS, va="bottom", bbox=dict(fc="w", ec="none", pad=1.5), zorder=5)
    ax.axvline(0, color=VERM, lw=3); ax.set_ylim(4.0, -.8); ax.set_xlim(-.25, .7); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("misfit, fault slip minus thrust (95 %)"); ax.set_title("d  Which type fits better"); ax.text(.02, 3.9, "thrust fits better →", color=VERM, fontsize=FS, va="bottom"); save(fig, "SP1_sp_ratios")


def W1():
    from obspy.imaging.beachball import beach
    sys.path.insert(0, AL + "wf/code"); import w4_invert as I
    ev, band = "2012-03-20b", "12-20 s"; res, o, d, X, win, use, b = I.invert(ev, band, 250, nboot=20); g = I.g; MODS = I.MOD; best = o.loc[o.vr_thrust.idxmax()]; bf = o.loc[o.vr_fault.idxmax()]
    def syn(mod, z, sdr):
        Gz = g.green(MODS[mod], int(z), d.dist.values, I.DT, I.NT, sg=I.SG, t0=I.T0); M = g.sdr2m(*[np.array([float(v)]) for v in sdr])[0]; Y = I.bp(np.stack([sum(M[j] * g.combine(Gz[s], np.eye(6)[j] * 1e15, d.az[s]) for j in range(6)) for s in range(len(d))]), band); T = win[:, None] * use[:, :, None]; wt = d.dist.values / 100; num = den = 0; out = np.zeros_like(Y)
        for s in range(len(d)): c = [(np.roll(Y[s], q, -1) * X[s] * T[s]).sum() for q in range(-8, 9)]; q = int(np.argmax(c)) - 8; out[s] = np.roll(Y[s], q, -1); num += wt[s] * max(c); den += wt[s] * (Y[s] ** 2 * T[s]).sum()
        return out * num / den, num ** 2 / den / (wt[:, None, None] * X ** 2 * T).sum()
    YT, vt = syn(best.model, best.z, best.sdr_thrust); YF, vf = syn(bf.model, bf.z, bf.sdr_fault); print("check fits", round(float(vt), 3), round(float(best.vr_thrust), 3), round(float(vf), 3), round(float(bf.vr_fault), 3))
    t = np.arange(X.shape[-1]) * I.DT - I.T0; fig = new(13.6); gs = fig.add_gridspec(3, 1, height_ratios=[1.42, .06, 1]); sub = gs[0].subgridspec(1, 3); k3 = np.flatnonzero(use.sum(1) == 3); near = k3[np.argsort(d.az.values[k3])]; near = near[np.linspace(0, len(near) - 1, min(9, len(near))).round().astype(int)]
    for c, n in enumerate(["vertical", "radial", "transverse"]):
        ax = fig.add_subplot(sub[c])
        for j, s in enumerate(near):
            m = np.abs(X[s][:, win[s]]).max(); r = d.dist[s]; w = (t > 0) & (t < 135)
            for Y, col, lw, zz in ((X, "k", 3.2, 2), (YT, VERM, 2.4, 4), (YF, BLUE, 2, 3)): ax.plot(t[w], Y[s][c][w] / m * .46 - j, color=col, lw=lw, zorder=zz)
        if c == 0: ax.set_yticks(-np.arange(len(near))); ax.set_yticklabels([f"{d.sta[s].split('.')[-1]}\n{d.dist[s]:.0f} km, {d.az[s]:.0f}°" for s in near], fontsize=SM, linespacing=.95); ax.tick_params(axis="y", length=0)
        else: ax.set_yticks([])
        ax.set_ylim(-len(near) + .45, .55); ax.spines["left"].set_visible(False); ax.set_xlim(0, 135); ax.set_title(n if c else "a  vertical"); ax.set_xlabel("seconds after origin")
    k = fig.add_subplot(gs[1]); k.axis("off"); k.legend(handles=[Line2D([], [], color="k", lw=4, label="record, 12-20 s"), Line2D([], [], color=VERM, lw=4, label=f"best thrust (fit {best.vr_thrust:.2f})"), Line2D([], [], color=BLUE, lw=4, label=f"best slip on the fault (fit {bf.vr_fault:.2f})")], loc="center", ncol=3, frameon=False, borderpad=0)
    sub = gs[2].subgridspec(1, 2, width_ratios=[.5, 1]); ax = fig.add_subplot(sub[0]); q = o[o.model == best.model]; ax.plot(q.vr_thrust, q.z, "-o", color=VERM, lw=3.6, ms=10); ax.plot(q.vr_fault, q.z, "-o", color=BLUE, lw=3.6, ms=10); ax.plot(q.vr, q.z, "--", color="k", lw=3); ax.invert_yaxis(); ax.set_xlabel("fit (1 = perfect)"); ax.set_ylabel("source depth tried (km)"); ax.set_xlim(0, .62); ax.set_ylim(46, 1); ax.set_title("b  Fit against depth")
    ax.text(.61, 2, "any\nmechanism", va="top", ha="right", fontsize=FS)
    ax = fig.add_subplot(sub[1]); E = [("2004-07-12", "15-40 s", "12 July 2004, M 4.9", 1), ("2004-08-19", "15-40 s", "19 Aug. 2004, M 4.7", 1), ("2017-04-15", "12-20 s", "15 April 2017, M 3.9", 1), ("2012-03-20b", "12-20 s", "20 March 2012, M 3.7", 0), ("2023-11-10", "12-20 s", "10 Nov. 2023", 0), ("2018-07-11", "12-20 s", "11 July 2018", 0), ("2012-03-20a", "12-20 s", "20 March 2012, M 3.1", 0), ("2012-03-12", "12-20 s", "12 March 2012", 0)]; lab = []
    for k, (e, bd, n, cal) in enumerate(E):
        z = json.load(open(AL + f"wf/inv_{e}_{bd[:5]}.json")); lo, hi = z["thrust_minus_fault"]; col = GREEN if cal else ("k" if e == ev else "0.45"); lab.append((n, col, e == ev)); ax.plot([lo, hi], [k, k], color=col, lw=8, solid_capstyle="butt"); B = beach(z["sdr"], xy=(-.42, k), width=52, facecolor=col, linewidth=1.5, axes=ax); ax.add_collection(B); ax.text(.46, k, f"fit {float(z['vr']):.2f}, {z['stations']} st.", fontsize=SM, va="center")
    ax.axvline(0, color=VERM, lw=3); ax.set_ylim(len(E) - .5, -.6); ax.set_xlim(-.5, .95); ax.set_xticks([-.2, 0, .2, .4]); ax.set_yticks(range(len(E)), [n for n, *_ in lab]); ax.tick_params(axis="y", length=0); [(T.set_color(c), T.set_fontweight("bold" if b_ else "normal"), T.set_fontsize(SM)) for T, (_, c, b_) in zip(ax.get_yticklabels(), lab)]
    ax.spines["left"].set_visible(False); ax.set_xlabel("fit of thrust minus fit of fault slip (95 %)"); ax.set_title("c  All events"); ax.axhline(2.5, color="0.7", lw=2, ls=":"); save(fig, "W1_waveforms")


if __name__ == "__main__":
    for k in WANT: globals()[k]()
