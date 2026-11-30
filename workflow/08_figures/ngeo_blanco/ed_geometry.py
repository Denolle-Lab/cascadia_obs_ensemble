"""Extended Data (183 mm): Blanco transform geometry and the pre-registered geometry classes.

  a  location: offshore Cascadia plate boundaries, the Blanco transform, Pacific-Juan de Fuca motion (NNR-MORVEL56),
     outline of panel c
  b  class rule: coding of the five named depressions by the three counted sources (and one listed source), and the
     class that follows (coding table of the pre-registration, asserted three counted sources per depression)
  c  strip map in the Blanco frame (s along the transform, u across, west on the left): GMRT relief, the adopted trace
     with its two step-overs, MAPRIDGES transform strands, earthquakes of the 2012-2015 OBS deployments coloured by
     swarm-family membership (the labels the test used), ComCat moment tensors M >= 5.5 at their ComCat epicentres,
     the OBS stations of the two deployments
  d  class map: 5 km bins (releasing, non-releasing, excluded) with the zones (extent at half relief +- 2.5 km)
  e  deepest seafloor within 6 km of the trace (3 km running median) and the half-relief extents
  f  earthquakes per 5 km bin and the eligibility threshold of 30

Panels b, d, e and f were fixed before any swarm label was read; c shows the labels after the test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

SR = (-14.0, 366.0)          # s range of the strip (km); west (large s) on the left
UR = (-45.0, 40.0)
ABBR = {"GD": "GD", "CAS": "CAS", "SUR": "SUR", "EBD": "EBD", "WBD": "WBD"}
SRC = ["E&W 1992", "B&N 2008", "Ren 2023", "Journeau 2026"]
SRC_LAB = ["E&W\n1992", "B&N\n2008", "Ren\n2023", "Jou.\n2026"]


def bathy(cfg, sec, srange, urange, step, name):
    tiles = sorted(D.Path(cfg["gmrt_tiles"]).glob("gmrt_*_med.nc"))
    mosaic = S.Relief(cfg["relief_cache"])
    return N.su_grid(sec, srange, urange, step, tiles, mosaic, cache=D.Path(cfg["cache"]) / f"{name}.npz")


def trace_u_at(cfg, s):
    """u of the adopted trace (non-step sections) at along-strike positions s."""
    pts = np.vstack([np.c_[s0, u0] for n, s0, u0 in D.trace_su(cfg, "BL") if "step" not in n])
    o = np.argsort(pts[:, 0])
    return np.interp(s, pts[o, 0], pts[o, 1])


def free_spot(cands, obstacles, rmin):
    """First candidate (s, u) farther than rmin km from every obstacle."""
    ob = np.asarray(obstacles, float)
    for c in cands:
        if not len(ob) or np.min(np.hypot(ob[:, 0] - c[0], ob[:, 1] - c[1])) > rmin:
            return c
    return cands[0]


def free_box(width, height, obstacles, boxes, rows, s_range=(355.0, 20.0), pad=3.0):
    """Left (west, large s) edge and bottom of a width x height km box along the given rows of u that holds no obstacle
    point (padded by pad km) and overlaps no reserved box; scans from west to east. Reserved boxes are
    (s_lo, s_hi, u_lo, u_hi); the chosen box is appended to them."""
    ob = np.asarray(obstacles, float).reshape(-1, 2)
    for u0 in rows:
        for s0 in np.arange(s_range[0], s_range[1], -2.0):
            lo, hi = s0 - width, s0
            inside = ((ob[:, 0] > lo - pad) & (ob[:, 0] < hi + pad) & (ob[:, 1] > u0 - pad) &
                      (ob[:, 1] < u0 + height + pad))
            clash = any(not (hi < b[0] or lo > b[1] or u0 + height < b[2] or u0 > b[3]) for b in boxes)
            if not inside.any() and not clash:
                boxes.append((lo, hi, u0, u0 + height))
                return s0, u0
    return s_range[0], rows[0]


def make(cfg):
    N.use()
    out = cfg["out"]
    W = N.COL2
    xl, xr = 1.25, 0.45
    wS = W - xl - xr
    hS = wS * (UR[1] - UR[0]) / (SR[1] - SR[0])
    hA = 5.0
    hcls, hprof, hcnt = 0.42, 2.0, 1.45
    gap = 0.22
    H = round(0.35 + hA + 0.55 + hS + 0.40 + hcls + gap + hprof + gap + hcnt + 0.85, 2)
    fig = N.fig_cm(W, H)
    facts = {}

    # ---------------- a: location map
    reg = [-131.6, -123.7, 40.0, 45.7]
    wA = 4.55
    hA_map = S.map_height(reg, wA)
    yA = H - 0.35 - hA_map
    axA = N.axes_cm(fig, 0.95, yA, wA, hA_map)
    m = S.MapAx(axA, reg, ticks=(2.0, 2.0), labels="WS")
    rel = S.Relief(cfg["relief_cache"])
    rel.draw(m, px=700)
    coast = S.gmt_lines(cfg["relief_cache"], "coast_h", "-Dh -W")
    S.draw_coast(m, coast)
    pb = S.pb2002_lines(cfg.path("pb2002"), axes=cfg.path("plate_axes"))
    S.draw_plates(m, pb, scale=0.8)
    trB = D.trace_lonlat(cfg, "BL")
    S.cased(axA, trB[:, 0], S.merc(trB[:, 1]), color=INK, lw=1.6, zorder=8)
    ss = np.r_[np.linspace(SR[0], SR[1], 40), np.full(10, SR[1]), np.linspace(SR[1], SR[0], 40), np.full(10, SR[0])]
    uu = np.r_[np.full(40, UR[0]), np.linspace(UR[0], UR[1], 10), np.full(40, UR[1]), np.linspace(UR[1], UR[0], 10)]
    lo, la = D.BL.lonlat(ss, uu)
    axA.add_patch(Polygon(np.c_[lo, S.merc(la)], closed=True, fill=False, ec=INK, lw=0.6, ls=(0, (2, 1.2)), zorder=9))
    S.text_halo(axA, -128.75, S.merc(44.78), "c", fs=FS["small"], fontweight="bold", ha="center", va="bottom", zorder=12)
    for txt, lon, lat, kw in (("Blanco\ntransform", -128.2, 43.10, dict(ha="center", va="top")),
                               ("Mendocino\ntransform", -126.6, 40.62, dict(ha="center", va="bottom")),
                               ("Pacific\nplate", -130.75, 41.22, dict(ha="center", va="center", color=INK2)),
                               ("Juan de Fuca\nplate", -127.4, 45.05, dict(ha="center", va="center", color=INK2)),
                               ("Gorda", -126.0, 42.0, dict(ha="center", va="center", color=INK2)),
                               ("North\nAmerica", -124.35, 44.6, dict(ha="center", va="center", color=INK2))):
        S.text_halo(axA, lon, S.merc(lat), txt, zorder=12, **kw)
    rate, az = S.draw_plate_motion(m, "PA", "JF", 42.35, -129.6, km_per_mm=1.6, label=False)
    S.text_halo(axA, -129.6, S.merc(42.2), f"Pacific-Juan de Fuca\n{rate:.0f} mm yr$^{{-1}}$", ha="center",
                va="top", zorder=26)
    m.scalebar(-131.35, 40.22, 100)
    m.north(-124.25, 40.35)
    N.letter(axA, "a", dx=-0.85, dy=0.08)
    facts["a"] = dict(pa_jf_rate_mm_yr=round(rate, 1), pa_jf_az=round(az, 1))

    # ---------------- b: class rule (coding table)
    ct = D.coding_table(cfg)
    basins = ["WBD", "EBD", "SUR", "CAS", "GD"]                       # west to east, as in panel c
    zp = D.zones_primary(cfg)
    xb, wb = 8.75, 3.35
    yb = H - 0.35 - 3.05 - 0.55
    axB = N.axes_cm(fig, xb, yb, wb, 3.05)
    axB.set_xlim(-0.55, len(SRC) + 0.85)
    axB.set_ylim(len(basins) - 0.5, -0.5)
    for i, b in enumerate(basins):
        for j, s_ in enumerate(SRC):
            r = ct[(ct.basin == b) & (ct.source == s_)]
            if not len(r):
                continue
            r = r.iloc[0]
            if r.kind == "listed":
                axB.plot(j, i, marker="o", ms=5.0, mfc="#cfcfcf" if r.val == "yes" else "white", mec="#8a8a8a",
                         mew=0.6, ls="")
            else:
                axB.plot(j, i, marker="o", ms=5.6, mfc=INK if r.val == "yes" else "white", mec=INK, mew=0.7, ls="")
        lab = zp[b][2]
        axB.plot(len(SRC) + 0.45, i, marker=N.CLS_MK[lab], ms=6.0, mfc=N.CLS_COL[lab], mec="white", mew=0.5,
                 ls="", clip_on=False)
    axB.set_yticks(range(len(basins)))
    axB.set_yticklabels([f"{N.ZONE_NAME[b]} ({b})" for b in basins], fontsize=FS["small"])
    for tl, b in zip(axB.get_yticklabels(), basins):
        tl.set_color(N.CLS_COL[zp[b][2]] if zp[b][2] != "X" else INK2)
    axB.set_xticks(list(range(len(SRC))) + [len(SRC) + 0.45])
    axB.set_xticklabels(SRC_LAB + ["class"], fontsize=FS["small"])
    axB.xaxis.tick_top()
    axB.tick_params(axis="both", length=0, pad=2)
    for sp in axB.spines.values():
        sp.set_visible(False)
    axB.axvline(len(SRC) - 0.5, color=S.GRID, lw=0.5)
    axB.axvline(len(SRC) - 1.5, color=S.GRID, lw=0.5, ls=":")
    fig.text(6.35 / W, (yb - 0.25) / H,
             "filled: the source calls it a pull-apart basin or spreading centre\n"
             "(morphology or mechanisms); open: it does not; grey: listed,\n"
             "not counted. Releasing needs all three counted sources.",
             fontsize=FS["small"], color=INK2, va="top", ha="left")
    N.letter(axB, "b", dx=-3.55, dy=0.62)
    facts["b"] = {b: dict(yes=int(((ct.basin == b) & (ct.kind == "yes")).sum()),
                          counted=int(((ct.basin == b) & (ct.kind.isin(["yes", "no"]))).sum()), cls=zp[b][2])
                  for b in basins}
    assert all(v["counted"] == 3 for v in facts["b"].values())

    # ---------------- c: strip map
    yC = H - 0.35 - hA - 0.55 - hS
    axC = N.axes_cm(fig, xl, yC, wS, hS)
    sm = N.StripMap(axC, D.BL, SR, UR, invert=True)
    s_, u_, z_ = bathy(cfg, D.BL, SR, UR, 0.25, "bathy_bl_su_0p25")
    cmap = S.scm.scm_cmap("oslo", lo=0.30, hi=0.97)
    zmin, zmax = -4900.0, -1700.0
    sm.relief(s_, u_, z_, cmap, zmin, zmax, ve=5.0, strength=0.5)
    st_ = D.strands(cfg)
    for r in st_.itertuples():
        axC.plot([r.s1, r.s2], [r.u1, r.u2], color="#f2f2f2", lw=0.8, ls=(0, (3, 1.5)), zorder=5)
    for name, s0, u0 in D.trace_su(cfg, "BL"):
        if "step" in name:
            axC.plot(s0, u0, color=INK, lw=0.9, ls=(0, (1.5, 1.2)), zorder=7)
        else:
            S.cased(axC, s0, u0, color=INK, lw=1.0, zorder=7)
    ev = D.events_labelled(cfg)
    oth = ev[~ev.swarm].sort_values("M")
    sw = ev[ev.swarm].sort_values("M")
    axC.scatter(oth.s, oth.u, s=S.msize(oth.M, 0.55), c=N.OTHER_COL, edgecolors="none", alpha=0.45, zorder=6,
                rasterized=True)
    axC.scatter(sw.s, sw.u, s=S.msize(sw.M, 0.55), c=N.SWARM_COL, edgecolors="#3a3a3a", linewidths=0.08,
                alpha=0.9, zorder=6.2, rasterized=True)
    stn = D.stations_near(cfg)
    stn_c = stn[stn.network.isin(["X9", "Z5"]) & stn.u.between(*UR) & stn.s.between(*SR)]
    for k in ("X9", "Z5"):
        g = stn_c[stn_c.network == k]
        st = N.NET_STYLE[k]
        axC.plot(g.s, g.u, ls="", marker=st["marker"], ms=3.6, mfc=st["mfc"], mec=st["mec"], mew=0.5, zorder=10)
    mt = D.mechanisms(cfg, "BL")
    big = mt[mt.mag >= 5.5].sort_values("mag")
    nbb, bb_pts = 0, []
    for r in big.itertuples():
        if UR[0] < r.u < UR[1]:
            if sm.beachball([r.mrr, r.mtt, r.mpp, r.mrt, r.mrp, r.mtp], r.lon, r.lat, r.s, r.u, 6.2,
                            "#1b1b1b", zorder=11, lw=0.3) is not None:
                nbb += 1
                bb_pts.append((r.s, r.u))
    du_bb = big.u.to_numpy() - trace_u_at(cfg, big.s.to_numpy())
    bk = D.breaks(cfg, "BL")
    pts = np.vstack([np.c_[s0, u0] for n, s0, u0 in D.trace_su(cfg, "BL") if "step" not in n])
    for r in bk.itertuples():
        near = pts[np.abs(pts[:, 0] - r.s_break) <= 4.0]
        umin = float(near[:, 1].min()) if len(near) else 0.0
        S.text_halo(axC, r.s_break, umin - 4.0, f"{r.offset_km:.1f} km\nstep-over", ha="center", va="top",
                    zorder=14, fs=FS["small"])
    obstacles = np.r_[stn_c[["s", "u"]].to_numpy(), np.asarray(bb_pts).reshape(-1, 2)]
    for txt, s0, u0, kw in (("Gorda\nRidge", -6.0, -20.0, dict(ha="center", va="center")),
                            ("Juan de Fuca\nRidge (Cleft)", 362.0, 30.0, dict(ha="left", va="center")),
                            ("Juan de Fuca plate", 85.0, 33.0, dict(ha="center", va="center", color=INK2))):
        S.text_halo(axC, s0, u0, txt, zorder=14, **kw)
    ubr = float(trace_u_at(cfg, np.array([137.0]))[0])
    S.text_halo(axC, 137.0, ubr - 7.0, "Blanco Ridge", ha="center", va="top", zorder=14)
    # reserved boxes (s_lo, s_hi, u_lo, u_hi): colour bar (lower right) and the labels above
    kmcm = (SR[1] - SR[0]) / wS
    boxes = [(SR[0], SR[0] + 3.6 * kmcm, UR[0], UR[0] + 0.75 * kmcm), (-14, 6, -26, -14), (300, 366, 22, 38),
             (60, 110, 29, 37), (115, 160, ubr - 12, ubr - 6)]
    s_sb, u_sb = free_box(64.0, 7.0, obstacles, boxes, rows=(-43.0, -40.0, 30.0))
    sm.scalebar(s_sb - 5.0, u_sb, 50)
    s_pp, u_pp = free_box(34.0, 5.0, obstacles, boxes, rows=(-42.0, -38.0), s_range=(300.0, 40.0))
    S.text_halo(axC, s_pp - 17.0, u_pp + 2.5, "Pacific plate", ha="center", va="center", color=INK2, zorder=14)
    s_mg, u_mg = free_box(64.0, 9.0, obstacles, boxes, rows=(-43.0, -39.0, 28.0), s_range=(330.0, 40.0))
    S.mag_legend(axC, (SR[1] - (s_mg - 14.0)) / (SR[1] - SR[0]), (u_mg + 6.0 - UR[0]) / (UR[1] - UR[0]),
                 mags=(1, 2, 3, 4, 5), scale=0.55, color="#7a7a7a", title="M")
    na = free_spot([(18.0, 22.0), (40.0, 24.0), (10.0, 10.0), (60.0, 30.0), (30.0, 5.0)], obstacles, 10.0)
    lon_n, lat_n = D.BL.lonlat(np.array([na[0]]), np.array([na[1]]))
    sm.north(na[0], na[1], (float(lon_n[0]), float(lat_n[0])), size_cm=0.5)
    axC.set_ylabel("across strike, u (km)")
    axC.tick_params(labelbottom=False)
    axC.yaxis.set_major_locator(S.plt.MultipleLocator(20))
    axC.xaxis.set_major_locator(S.plt.MultipleLocator(50))
    cax = N.axes_cm(fig, xl + wS - 3.0, yC + 0.22, 2.4, 0.09)
    import matplotlib as mpl
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=mpl.colors.Normalize(zmin / 1000, zmax / 1000),
                                   orientation="horizontal", ticks=[-4.5, -3.5, -2.5])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(length=1.8, pad=1, labelsize=FS["small"])
    cax.xaxis.set_ticks_position("top")
    S.text_halo(cax, -0.05, 0.5, "elevation (km)", transform=cax.transAxes, ha="right", va="center")
    N.letter(axC, "c", dx=-1.0, dy=0.06)
    facts["c"] = dict(events=int(len(ev)), swarm_events=int(ev.swarm.sum()),
                      stations_2012_13=int((stn_c.network == "X9").sum()),
                      stations_2013_15=int((stn_c.network == "Z5").sum()), beachballs=nbb,
                      tensor_offset_u_median_km=round(float(np.median(du_bb)), 1),
                      tensor_offset_u_range_km=[round(float(np.percentile(du_bb, 16)), 1),
                                                round(float(np.percentile(du_bb, 84)), 1)],
                      stepovers={f"{r.s_break:g}": round(r.offset_km, 1) for r in bk.itertuples()})

    # legend block (right of b)
    xL = 13.35
    yL = H - 0.55
    hd = [Line2D([], [], color=INK, lw=1.0, label="plate boundary (adopted trace)"),
          Line2D([], [], color=INK, lw=0.8, ls=(0, (1.5, 1.2)), label="step-over connector"),
          Line2D([], [], color="#a8a8a8", lw=0.8, ls=(0, (3, 1.5)), label="transform strand (MAPRIDGES)"),
          Line2D([], [], ls="", marker="o", ms=2.8, mfc=N.SWARM_COL, mec="#3a3a3a", mew=0.2,
                 label="earthquake in a swarm family"),
          Line2D([], [], ls="", marker="o", ms=2.8, mfc=N.OTHER_COL, mec="none", alpha=0.6, label="other earthquake")]
    for k in ("X9", "Z5"):
        st = N.NET_STYLE[k]
        hd.append(Line2D([], [], ls="", marker=st["marker"], ms=4.0, mfc=st["mfc"], mec=st["mec"], mew=0.5,
                         label=st["label"]))
    fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(xL / W, yL / H), frameon=False, fontsize=FS["small"],
               handlelength=1.8, labelspacing=0.35)
    yL2 = yL - 2.75
    fig.text(xL / W, yL2 / H, "geometry class (b, d)", fontsize=FS["small"], fontweight="bold", va="top")
    fig.legend(handles=N.cls_handles(), loc="upper left", bbox_to_anchor=(xL / W, (yL2 - 0.12) / H),
               frameon=False, fontsize=FS["small"], ncol=1, labelspacing=0.3)

    # ---------------- d: class map (5 km bins)
    yD = yC - 0.40 - hcls
    axD = N.axes_cm(fig, xl, yD, wS, hcls, sharex=axC)
    cm_ = D.class_maps(cfg)
    for r in cm_.itertuples():
        axD.add_patch(S.plt.Rectangle((r.bin_lo, 0), r.bin_hi - r.bin_lo, 1,
                                      facecolor=N.CLS_COL.get(r.primary, "white"), edgecolor="white", lw=0.3))
    for b, (lo, hi, lab) in zp.items():
        col = N.CLS_COL[lab] if lab != "X" else INK2
        axD.plot([lo, hi], [1.12, 1.12], color=col, lw=0.8, clip_on=False, solid_capstyle="butt")
        S.text_halo(axD, 0.5 * (lo + hi), 1.25, ABBR[b], ha="center", va="bottom", fs=FS["small"], clip_on=False,
                    color=col, fontweight="bold")
    axD.set_ylim(0, 1)
    axD.set_yticks([])
    axD.tick_params(labelbottom=False, bottom=False)
    for sp in ("left", "right", "top", "bottom"):
        axD.spines[sp].set_visible(False)
    axD.text(-0.012, 0.5, "class", transform=axD.transAxes, ha="right", va="center", fontsize=FS["small"])
    N.letter(axD, "d", dx=-1.0, dy=-0.1)
    facts["d"] = cm_.primary.value_counts().to_dict()

    # ---------------- e: bathymetric profile
    yE = yD - gap - hprof
    axE = N.axes_cm(fig, xl, yE, wS, hprof, sharex=axC)
    gp = pd.read_csv(cfg.path("gmrt_profile"))
    ex = D.extents(cfg)
    for b, r in ex.iterrows():
        lab = zp[b][2]
        col = N.CLS_COL[lab] if lab != "X" else "#8f8f8f"
        axE.axvspan(r.s_lo, r.s_hi, color=col, alpha=0.16, lw=0, zorder=0)
        half = r.z_deepest_m + 0.5 * (min(r.z_sill_east_m, r.z_sill_west_m) - r.z_deepest_m)
        axE.plot([r.s_lo, r.s_hi], [half / 1000] * 2, color=col, lw=0.8, zorder=3)
        S.text_halo(axE, r.s_deepest, r.z_deepest_m / 1000 - 0.08, ABBR[b], ha="center", va="top", zorder=5,
                    color=col if lab != "X" else INK2)
    axE.plot(gp.s, gp.z_band_med3km / 1000, color=INK, lw=0.8, zorder=4)
    for r in bk.itertuples():
        axE.axvline(r.s_break, color=INK2, lw=0.5, ls=(0, (2, 1.5)), zorder=1)
    axE.set_ylim(-5.55, -2.3)
    axE.set_ylabel("elevation (km)")
    S.clean(axE, grid_axis="y")
    axE.tick_params(labelbottom=False)
    N.letter(axE, "e", dx=-1.0, dy=0.04)

    # ---------------- f: counts per 5 km bin (label-free)
    yG = yE - gap - hcnt
    axG = N.axes_cm(fig, xl, yG, wS, hcnt, sharex=axC)
    cnt = pd.read_csv(cfg.path("counts_controls"))[["bin", "n_primary"]].rename(columns={"n_primary": "n"})
    cnt = cnt.merge(cm_[["bin", "bin_lo", "bin_hi", "centre", "primary"]], on="bin")
    for r in cnt.itertuples():
        axG.bar(r.centre, max(r.n, 0.8), width=(r.bin_hi - r.bin_lo) * 0.86, bottom=0.8,
                color=N.CLS_COL.get(r.primary, "#cccccc"), lw=0, zorder=3)
    axG.set_yscale("log")
    axG.set_ylim(0.8, 2000)
    axG.axhline(30, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=4)
    S.text_halo(axG, -4.0, 30, "30", ha="left", va="center", zorder=5)
    axG.yaxis.set_major_formatter(S.plt.FuncFormatter(lambda v, p: f"{v:g}"))
    axG.set_yticks([1, 10, 100, 1000])
    axG.set_ylabel("earthquakes\nper 5 km bin")
    axG.set_xlabel("distance along the transform from the Gorda Ridge, s (km)")
    S.clean(axG, grid_axis="y")
    axG.set_xlim(SR[1], SR[0])
    N.letter(axG, "f", dx=-1.0, dy=0.04)
    facts["f"] = dict(events=int(cnt.n.sum()), bins=int(len(cnt)), eligible=int((cnt.n >= 30).sum()))
    assert facts["f"]["events"] == facts["c"]["events"]

    name = "ed1_blanco_geometry"
    size = N.save(fig, out, name)
    fc = facts["c"]
    cap = (
        "Geometry of the Blanco transform and the pre-registered geometry classes. "
        "a, Plate boundaries offshore Cascadia, the Blanco transform (black) and the outline of panel c; arrow: "
        f"Pacific plate motion relative to the Juan de Fuca plate (NNR-MORVEL56, {facts['a']['pa_jf_rate_mm_yr']:.0f} "
        "mm yr⁻¹). "
        "b, How the three counted sources code each named depression: Embley & Wilson (1992; E&W, closed access, coded "
        "from the texts that quote it), Braunmiller & Nábělek (2008; B&N) and Ren et al. (2023; Ren). Journeau et al. "
        "(2026; Jou.) is listed but not counted: its step-over result is a seismicity result, and the basis of its "
        "step-over list is not stated in the text available to us. A depression is releasing when all three counted sources call it a pull-apart basin "
        "or spreading centre and excluded when they disagree; every other stretch is non-releasing. "
        f"c, Strip map in the transform frame (west on the left): GMRT relief, the adopted trace with its step-overs of "
        f"{bk.offset_km.iloc[0]:.1f} km (Cascadia Depression) and {bk.offset_km.iloc[1]:.1f} km (near the Surveyor "
        f"Depression), MAPRIDGES transform strands (dashed), {fc['events']:,} earthquakes recorded during the 2012-2013 "
        f"and 2013-2015 ocean-bottom seismometer (OBS) deployments (1 September 2012 to 30 September 2015; yellow: "
        f"{fc['swarm_events']:,} in swarm families; size by magnitude), the OBS stations, and {nbb} ComCat moment "
        f"tensors of M ≥ 5.5 at their ComCat epicentres, which lie a median {fc['tensor_offset_u_median_km']:.0f} km "
        f"north of the trace (16-84 %: {fc['tensor_offset_u_range_km'][0]:.0f} to "
        f"{fc['tensor_offset_u_range_km'][1]:.0f} km), as expected from the known northeastward bias of routine "
        "teleseismic locations. "
        "d, Class of each 5-km bin and the zones (basin extent at half relief ± 2.5 km). "
        "e, Deepest seafloor within 6 km of the trace (3-km running median); shading and lines: basin extents and "
        "half-relief levels. Dotted lines: step-overs. "
        f"f, Earthquakes per 5-km bin ({facts['f']['events']:,}); dashed: the eligibility threshold of 30 earthquakes "
        f"({facts['f']['eligible']} of {facts['f']['bins']} bins eligible). "
        "Panels b, d, e and f were fixed before any swarm label was read (pre-registered analysis plan, archived "
        f"and time-stamped {cfg['gate_rules_time'][:10]}).")
    return [dict(name=name, size_mm=size, caption=cap, status="complete", panels=facts, kind="ed", number="1",
                 title="Blanco geometry and the pre-registered classes",
                 inputs=["class_maps", "basin_extents", "gmrt_profile", "strands", "comcat_blanco", "events_geom",
                         "clusters", "stations_near", "breaks", "plate_axes", "gmrt_tiles"])]
