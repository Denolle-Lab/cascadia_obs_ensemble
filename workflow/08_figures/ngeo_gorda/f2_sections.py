"""Fig. 2 (Gorda storyline): depth sections with the conductive isotherms.

a  Map of the three sections over relief: A-A' across the Gorda plate (ridge to trench, along the age gradient),
   B-B' along the Mendocino transform trace (plate boundaries v2, MFZ0-MFZ1), C-C' across the Mendocino fault zone
b  A-A': tier A-C events of GP within the half-width (grey), Q2 depth-reliable set E (black, size = magnitude), Q2 D90
   per unit (0.5 deg bins, 95 % interval), 600 and 800 C isotherms of the half-space (solid) and GDH1 plate (dashed)
   models at the local plate age, below the local seafloor (D-B068 surface); the independent depths (Niksejel & Zhang
   2026) of the same events, joined to ours, from the gate's primary pair set (gate output pairs_primary.parquet)
c  B-B': the same for MFZ; isotherms of the mean of the two geotherms 20 km either side of the trace (Q2's
   transform rule, q2_common.transform_side_ages), shaded between the young-side and old-side 800 C isotherms
d  C-C': across the fault zone; one-sided isotherms at the local age north (Gorda) and south (Pacific) of the trace

One horizontal scale for b, c and d; vertical exaggeration VE. Isotherms are computed with Q2's code (q2_analysis
z_below_top, nominal parameters), loaded by blob hash.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common as C
import ngeo_style as S

NAME = "fig2_sections"
KM_PER_CM = 22.0
VE = 2.0
MAP_REGION = [-128.0, -124.15, 39.85, 42.05]
ISO_T = (600.0, 800.0)


def isotherms_line(cfg, lon, lat):
    """One-sided isotherms (bsl, km) at the local age for each model and T; plus the seafloor (bsl)."""
    age = C.AgeGrid(cfg)(lon, lat)
    srf = C.surface_km(lon, lat)
    out = {"seafloor": -srf, "age": age}
    for mod in ("HSC", "GDH1"):
        for T in ISO_T:
            z = np.full(len(lon), np.nan)
            ok = np.isfinite(age)
            z[ok] = C.z_iso(cfg, mod, T, age[ok]) - srf[ok]
            out[(mod, T)] = z
    return out


def band_line(cfg, line, s, hw, T=800.0, n_off=7, K=300):
    """95 % band of the half-space isotherm (bsl) along a straight section: Q2 thermal draws at every point of a
    +-hw swath across the line, then the lowest 2.5 % and highest 97.5 % across the swath at each along-distance."""
    offs = np.linspace(-hw, hw, n_off)
    lo_all, hi_all = [], []
    for o in offs:
        lo, la = line.points(s)
        x, y = C.local_xy(lo, la, line.lon0, line.lat0)
        x2, y2 = x + o * line.n[0], y + o * line.n[1]
        lo2 = line.lon0 + x2 / (C.KM * np.cos(np.radians(line.lat0)))
        la2 = line.lat0 + y2 / C.KM
        age = C.AgeGrid(cfg)(lo2, la2)
        srf = C.surface_km(lo2, la2)
        a, b = C.iso_band(cfg, "HSC", T, age, K=K)
        lo_all.append(a - srf)
        hi_all.append(b - srf)
    return np.nanmin(lo_all, axis=0), np.nanmax(hi_all, axis=0)


def isotherms_transform(cfg, lon, lat):
    """Q2 transform isotherms along the trace: mean of the two geotherms, and the young / old side ones."""
    Q, A = C.q2(cfg)
    import pb_common as P
    pts, _, _ = P.pb2002()
    grid = Q.Grid(Q.AGE_GRID)
    young, old, _, _, _ = Q.transform_side_ages(grid, pts["OTF"], lon, lat)
    srf = C.surface_km(lon, lat)
    out = {"seafloor": -srf, "young": young, "old": old}
    for mod in ("HSC", "GDH1"):
        for T in ISO_T:
            out[(mod, T)] = C.z_iso(cfg, mod, T, young, old) - srf
            out[(mod, T, "young")] = C.z_iso(cfg, mod, T, young) - srf
            out[(mod, T, "old")] = C.z_iso(cfg, mod, T, old) - srf
    lo, hi = C.iso_band(cfg, "HSC", 800.0, young, old, K=300)
    out["band800"] = (lo - srf, hi - srf)
    return out


def draw_section_base(ax, L, iso, s, zr, side_band=False, label_x=None):
    z0, z1 = zr
    sf = iso["seafloor"]
    ax.fill_between(s, z0, sf, color=S.WATER, lw=0, zorder=0.5)
    ax.plot(s, sf, color="#6d6d6d", lw=0.5, zorder=1)
    if "band800" in iso:
        lo, hi = iso["band800"]
        ax.fill_between(s, lo, hi, color=S.ISO_COL[800.0], alpha=0.16, lw=0, zorder=1.2)
    if side_band:
        for side, ls in (("young", (0, (1, 1.2))), ("old", (0, (1, 1.2)))):
            ax.plot(s, iso[("HSC", 800.0, side)], color=S.ISO_COL[800.0], lw=0.7, ls=ls, zorder=5.5)
    for mod in ("HSC", "GDH1"):
        for T in ISO_T:
            S.cased(ax, s, iso[(mod, T)], color=S.ISO_COL[T], lw=0.9, ls=S.ISO_LS[mod], casing=0.8, zorder=6)
    ax.set_xlim(0, L)
    ax.set_ylim(z1, z0)
    S.clean(ax)
    ax.spines["right"].set_visible(False)
    if label_x is not None and label_x < 0:
        return
    iso_labels(ax, iso, s, label_x if label_x is not None else s[-1])


def iso_labels(ax, iso, s, lx):
    """In-line labels of the half-space isotherms at along-distance lx."""
    k = int(np.argmin(np.abs(s - lx)))
    for T in ISO_T:
        y = iso[("HSC", T)][k]
        if np.isfinite(y):
            S.text_halo(ax, s[k] - 1.5, y - 0.6, f"{T:.0f} °C", ha="right", va="bottom", color=S.ISO_COL[T],
                        fs=S.FS["small"], zorder=12, fontweight="bold")


def ve_label(ax):
    S.text_halo(ax, 0.99, 0.03, f"VE {VE:g}×", transform=ax.transAxes, ha="right", va="bottom", fs=S.FS["small"],
                zorder=12, color=S.INK2)


def draw_events(ax, along, z, M, big=True, **kw):
    if big:
        o = np.argsort(np.nan_to_num(M, nan=-9))
        ax.scatter(along[o], z[o], s=S.msize(M[o], 0.9) + 0.8, c=S.INK, edgecolors="white", linewidths=0.2,
                   zorder=8, rasterized=True, **kw)
    else:
        ax.scatter(along, z, s=0.6, c="#a5a5a5", edgecolors="none", alpha=0.6, zorder=3, rasterized=True, **kw)


def draw_pairs(ax, along, z_ours, z_r1, z_r2):
    """Independent depth of the same event as a short vertical bar from its sea-level reading (z_r1) to its seafloor
    reading (z_r2), open diamonds at both ends, joined to our depth by a 0.3 pt stem."""
    col = S.SRC_COL["ind"]
    for a, zo, z1, z2 in zip(along, z_ours, z_r1, z_r2):
        zn = z1 if abs(zo - z1) < abs(zo - z2) else z2
        ax.plot([a, a], [zo, zn], color=col, lw=0.3, alpha=0.6, zorder=8.5)
        ax.plot([a, a], [z1, z2], color=col, lw=1.0, zorder=8.7, solid_capstyle="butt")
    ax.scatter(np.r_[along, along], np.r_[z_r1, z_r2], s=3.2, marker="D", facecolors="white", edgecolors=col,
               linewidths=0.45, zorder=9)


def draw_units(ax, along, U, half_km=3.5):
    """D90 of each 0.5 deg bin at the bin centre projected on the section: white bar with black casing and its 95 %
    interval (vertical)."""
    for a, r in zip(along, U.itertuples()):
        ax.plot([a, a], [r.D_lo95, r.D_hi95], color=S.INK, lw=0.7, zorder=10)
        ax.plot([a - half_km, a + half_km], [r.D, r.D], color=S.INK, lw=2.4, solid_capstyle="butt", zorder=10.2)
        ax.plot([a - half_km * 0.8, a + half_km * 0.8], [r.D, r.D], color="white", lw=1.1, solid_capstyle="butt",
                zorder=10.3)


def end_labels(ax, a_lab, b_lab, z0):
    ax.text(0, z0, a_lab, ha="left", va="bottom", fontsize=S.FS["base"], fontweight="bold", clip_on=False)
    ax.text(ax.get_xlim()[1], z0, b_lab, ha="right", va="bottom", fontsize=S.FS["base"], fontweight="bold",
            clip_on=False)


def gate_pairs(cfg):
    """Primary pair set per segment (gate tables: offset_meta.json 'primary'; pairs_primary.parquet). None if absent."""
    g = C.Gate(cfg)
    p = g.big_parquet("pairs_primary")
    meta_f = g.big / "offset_meta.json"
    if p is None or not meta_f.exists():
        return None, None
    prim = json.loads(meta_f.read_text()).get("primary", {})
    keep = []
    for seg, st in prim.items():
        col = {"P_abc": "in_abc", "P_E": "in_E", "P_all": "P_all"}.get(st)
        if col is None or col not in p.columns:
            continue
        q = p[p.seg.eq(seg) & p[col].astype(bool) & ~p.spike.astype(bool)]
        if "P_all" in p.columns:
            q = q[q.P_all.astype(bool)]
        keep.append(q.assign(pair_set=st))
    return (pd.concat(keep) if keep else None), prim


def make(cfg):
    S.use()
    from paper_v2 import data as D
    ctx = D.context(cfg)
    secs = cfg["sections"]
    gate = C.Gate(cfg)
    words = C.verdict_words(gate)
    zr = tuple(cfg.get("depth_km", [-4, 44]))
    dz = zr[1] - zr[0]
    hsec = dz * VE / KM_PER_CM                              # cm
    lineA = C.Line(secs["GP"]["a"], secs["GP"]["b"])
    ax_tab = C.plate_axes(cfg)
    mfz = ax_tab[(ax_tab.kind == "OTF") & ax_tab.section.isin(["MFZ0", "MFZ1"])]
    poly = C.Polyline(mfz[["lon", "lat"]].to_numpy(float)[np.argsort(mfz.lon.to_numpy())])
    lineC = C.Line(secs["MFZx"]["a"], secs["MFZx"]["b"])
    wA, wB, wC = lineA.L / KM_PER_CM, poly.L / KM_PER_CM, lineC.L / KM_PER_CM
    W = S.COL2
    left, gapx, top, xlab, gapy, bottom = 0.95, 0.85, 0.35, 0.75, 0.35, 0.95
    map_w = W - left - gapx - wA - 0.25
    map_h = float(S.map_height(MAP_REGION, map_w))
    row1 = max(map_h, hsec)
    H = top + row1 + xlab + gapy + hsec + xlab + bottom
    fig = S.fig_cm(W, H)
    y2 = bottom + xlab
    y1 = y2 + hsec + xlab + gapy
    axM = S.axes_cm(fig, left, y1 + row1 - map_h, map_w, map_h)
    axA = S.axes_cm(fig, left + map_w + gapx, y1 + row1 - hsec, wA, hsec)
    axB = S.axes_cm(fig, left, y2, wB, hsec)
    axC = S.axes_cm(fig, left + wB + gapx, y2, wC, hsec)
    names = {"A": ("1", "1′"), "B": ("2", "2′"), "C": ("3", "3′")}

    # ---------------- a: map of the sections (a zoom of Fig. 1a)
    m = S.MapAx(axM, MAP_REGION, ticks=(1.0, 1.0), labels="WS")
    ctx["relief"].draw(m, px=900)
    S.draw_coast(m, ctx["coast"], ctx["borders"])
    S.draw_plates(m, ctx["pb"], scale=0.7, zorder=6)
    E = C.events_abc(cfg)
    Ev = C.events_E(cfg)
    gm = E[E.seg.isin(C.GP_MFZ)]
    m.scatter(gm.lon, gm.lat, s=0.5, c="#8a8a8a", edgecolors="none", alpha=0.5, zorder=3, rasterized=True)
    ge = Ev[Ev.seg.isin(C.GP_MFZ)]
    m.scatter(ge.lon, ge.lat, s=1.2, c=S.INK, edgecolors="none", zorder=4, rasterized=True)
    # the Mendocino age step of the age grid (10 Myr isochron south of 41 N: Gorda < 6 Myr, Pacific > 13 Myr)
    ag = C.AgeGrid(cfg)
    gx = np.linspace(MAP_REGION[0], MAP_REGION[1], 400)
    gy = np.linspace(39.9, 41.0, 260)
    GX, GY = np.meshgrid(gx, gy)
    GA = ag(GX.ravel(), GY.ravel()).reshape(GX.shape)
    axM.contour(gx, S.merc(gy), GA, levels=[10.0], colors=S.INK2, linewidths=0.6, linestyles=[(0, (3, 1.5))],
                zorder=5)
    S.text_halo(axM, -127.95, float(S.merc(40.22)), "age step", ha="left", va="center", fs=S.FS["small"] - 0.5,
                color=S.INK2, zorder=20, style="italic")

    def offset_lines(obj, hw, kind):
        if kind == "line":
            s = np.linspace(0, obj.L, 50)
            lo, la = obj.points(s)
            x, y = C.local_xy(lo, la, obj.lon0, obj.lat0)
            for sign in (-1, 1):
                x2, y2 = x + sign * hw * obj.n[0], y + sign * hw * obj.n[1]
                m.plot(obj.lon0 + x2 / (C.KM * np.cos(np.radians(obj.lat0))), obj.lat0 + y2 / C.KM, color=S.INK,
                       lw=0.5, ls=(0, (2, 1.5)), zorder=8)
        else:
            s = np.linspace(0, obj.L, 300)
            x, y = np.interp(s, obj.s, obj.x), np.interp(s, obj.s, obj.y)
            dx, dy = np.interp(s, obj.s, obj.dx), np.interp(s, obj.s, obj.dy)
            for sign in (-1, 1):
                x2, y2 = x - sign * hw * dy, y + sign * hw * dx
                m.plot(obj.lon0 + x2 / (C.KM * np.cos(np.radians(obj.lat0))), obj.lat0 + y2 / C.KM, color=S.INK,
                       lw=0.5, ls=(0, (2, 1.5)), zorder=8)
        s = np.linspace(0, obj.L, 200)
        lo, la = obj.points(s)
        S.cased(axM, lo, S.merc(la), color=S.INK, lw=1.1, casing=0.8, zorder=9)
        return lo, la

    for key, (obj, kind, hw) in {"A": (lineA, "line", secs["GP"]["half_width_km"]),
                                 "B": (poly, "poly", secs["MFZ"]["half_width_km"]),
                                 "C": (lineC, "line", secs["MFZx"]["half_width_km"])}.items():
        lo, la = offset_lines(obj, hw, kind)
        for (x, y, t, ha) in ((lo[0], la[0], names[key][0], "right"), (lo[-1], la[-1], names[key][1], "left")):
            dx = -0.04 if ha == "right" else 0.04
            S.text_halo(axM, x + dx, float(S.merc(y)), t, ha=ha, va="center", fs=S.FS["base"], fontweight="bold",
                        color=S.INK, zorder=20)
    m.scalebar(-127.9, 39.93, 50)
    m.north(-124.45, 41.55)
    for sg, (lo, la) in {"GP": (-126.55, 41.75), "MFZ": (-126.9, 40.05), "GR": (-127.75, 41.85)}.items():
        S.text_halo(axM, lo, float(S.merc(la)), sg, ha="center", va="center", fs=S.FS["small"], fontweight="bold",
                    zorder=20)

    U = C.q2_table(cfg, "units_main")
    U = U[U.grouping.eq("seg")]
    pairs, prim = gate_pairs(cfg)
    facts = {}

    # ---------------- b: 1-1' across the Gorda plate
    s = np.linspace(0, lineA.L, 400)
    lo, la = lineA.points(s)
    iso = isotherms_line(cfg, lo, la)
    hw = secs["GP"]["half_width_km"]
    iso["band800"] = band_line(cfg, lineA, s, hw)
    draw_section_base(axA, lineA.L, iso, s, zr, label_x=np.nanmax(s[np.isfinite(iso[("HSC", 800.0)])]))
    al, nr = lineA.coords(E.lon.values, E.lat.values)
    sel = E.seg.eq("GP").values & (np.abs(nr) <= hw) & (al >= 0) & (al <= lineA.L)
    draw_events(axA, al[sel], E.depth.values[sel], E.M.values[sel], big=False)
    al, nr = lineA.coords(Ev.lon.values, Ev.lat.values)
    selE = Ev.seg.eq("GP").values & (np.abs(nr) <= hw) & (al >= 0) & (al <= lineA.L)
    draw_events(axA, al[selE], Ev.depth.values[selE], Ev.M.values[selE])
    uu = U[U.key.eq("GP")]
    ua, un = lineA.coords(uu.lon.values, uu.lat.values)
    draw_units(axA, ua, uu)
    nA_pairs, n_water = 0, 0
    if pairs is not None:
        pp = pairs[pairs.seg.eq("GP")]
        pa, pn = lineA.coords(pp.lon.values, pp.lat.values)
        k = (np.abs(pn) <= hw) & (pa >= 0) & (pa <= lineA.L)
        draw_pairs(axA, pa[k], pp.z_ours.values[k], pp.zn_R1.values[k], pp.zn_R2.values[k])
        nA_pairs = int(k.sum())
        n_water = int((pp.zn_R1.values[k] < -pp.srf_ours.values[k]).sum())
    axA.set_ylabel("depth below sea level (km)")
    axA.set_xlabel(f"distance from {names['A'][0]} (km)")
    end_labels(axA, names["A"][0], names["A"][1], zr[0] - 0.6)
    S.text_halo(axA, 0.01, 0.03, f"Gorda plate interior, ±{hw:g} km", transform=axA.transAxes, ha="left",
                va="bottom", fs=S.FS["small"], zorder=12)
    import pb_common as P
    _, sub, _ = P.pb2002()
    tl = P.trench_lon(la, sub)
    kt = int(np.argmax(lo >= tl)) if (lo >= tl).any() else None
    axA.annotate("Gorda Ridge", xy=(0, iso["seafloor"][0]), xytext=(4, zr[0] + 0.3), fontsize=S.FS["small"],
                 color=S.INK2, style="italic", ha="left", va="top", zorder=12)
    if kt is not None:
        axA.plot([s[kt]], [iso["seafloor"][kt]], marker="v", ms=3.2, color=S.INK, zorder=12, clip_on=False)
        axA.text(s[kt], zr[0] + 0.3, "deformation front", fontsize=S.FS["small"], color=S.INK2, style="italic",
                 ha="center", va="top", zorder=12)
    if pairs is not None:
        S.text_halo(axA, 0.99, 0.12, "blue bars: independent depth of the same event,\nfrom its sea-level to its "
                    "seafloor reading", transform=axA.transAxes, ha="right", va="bottom", fs=S.FS["small"] - 0.5,
                    color=S.SRC_COL["ind"], zorder=12, linespacing=1.05)
    ve_label(axA)
    facts["A"] = dict(length_km=round(lineA.L, 1), azimuth=round(lineA.azimuth, 1), n_abc=int(sel.sum()),
                      n_E=int(selE.sum()), n_pairs=nA_pairs, n_ind_R1_above_seafloor=n_water, units=len(uu),
                      unit_along_km=[round(float(v), 1) for v in ua],
                      iso_end_km=round(float(np.nanmax(s[np.isfinite(iso[("HSC", 800.0)])])), 1))

    # ---------------- c: 2-2' along the Mendocino transform
    s = np.linspace(0, poly.L, 400)
    lo, la = poly.points(s)
    isoT = isotherms_transform(cfg, lo, la)
    draw_section_base(axB, poly.L, isoT, s, zr, side_band=True, label_x=-1)
    hw = secs["MFZ"]["half_width_km"]
    al, nr = poly.coords(E.lon.values, E.lat.values)
    sel = E.seg.eq("MFZ").values & (np.abs(nr) <= hw) & (al >= 0) & (al <= poly.L)
    draw_events(axB, al[sel], E.depth.values[sel], E.M.values[sel], big=False)
    al, nr = poly.coords(Ev.lon.values, Ev.lat.values)
    selE = Ev.seg.eq("MFZ").values & (np.abs(nr) <= hw) & (al >= 0) & (al <= poly.L)
    draw_events(axB, al[selE], Ev.depth.values[selE], Ev.M.values[selE])
    uu = U[U.key.eq("MFZ")]
    ua, un = poly.coords(uu.lon.values, uu.lat.values)
    draw_units(axB, ua, uu)
    nB_pairs = 0
    if pairs is not None:
        pp = pairs[pairs.seg.eq("MFZ")]
        pa, pn = poly.coords(pp.lon.values, pp.lat.values)
        k = (np.abs(pn) <= hw) & (pa >= 0) & (pa <= poly.L)
        draw_pairs(axB, pa[k], pp.z_ours.values[k], pp.zn_R1.values[k], pp.zn_R2.values[k])
        nB_pairs = int(k.sum())
    xmaxB = float(np.ceil((np.percentile(al[selE], 99.5) + 2) / 5) * 5)
    axB.set_xlim(0, min(poly.L, xmaxB))
    iso_labels(axB, isoT, s, 47.0)
    ky, ko = int(np.argmin(np.abs(s - 112))), int(np.argmin(np.abs(s - 30)))
    S.text_halo(axB, s[ky], isoT[("HSC", 800.0, "young")][ky] - 0.4, "800 °C, Gorda side", ha="center",
                va="bottom", fs=S.FS["small"] - 0.5, color=S.ISO_COL[800.0], zorder=12)
    S.text_halo(axB, s[ko], isoT[("HSC", 800.0, "old")][ko] + 0.4, "800 °C, Pacific side", ha="center",
                va="top", fs=S.FS["small"] - 0.5, color=S.ISO_COL[800.0], zorder=12)
    axB.set_ylabel("depth below sea level (km)")
    axB.set_xlabel(f"distance along the Mendocino transform from {names['B'][0]} (km)")
    end_labels(axB, names["B"][0], names["B"][1], zr[0] - 0.6)
    mres = words.get("MFZ")
    S.text_halo(axB, 0.01, 0.03, f"Mendocino fault zone, ±{hw:g} km of the trace"
                + (f" · independent test: {mres}" if mres else ""), transform=axB.transAxes,
                ha="left", va="bottom", fs=S.FS["small"], zorder=12)
    ve_label(axB)
    facts["B"] = dict(length_km=round(poly.L, 1), n_abc=int(sel.sum()), n_E=int(selE.sum()), n_pairs=nB_pairs,
                      units=len(uu), young_age_range=[round(float(np.nanmin(isoT["young"])), 2),
                                                      round(float(np.nanmax(isoT["young"])), 2)],
                      old_age_range=[round(float(np.nanmin(isoT["old"])), 2), round(float(np.nanmax(isoT["old"])), 2)],
                      old_side_800_max_km=round(float(np.nanmax(isoT[("HSC", 800.0, "old")])), 1))

    # ---------------- d: 3-3' across the fault zone
    s = np.linspace(0, lineC.L, 300)
    lo, la = lineC.points(s)
    isoC = isotherms_line(cfg, lo, la)
    agec = C.AgeGrid(cfg)(lo, la)
    blo, bhi = C.iso_band(cfg, "HSC", 800.0, agec, K=300)
    isoC["band800"] = (blo + isoC["seafloor"], bhi + isoC["seafloor"])
    draw_section_base(axC, lineC.L, isoC, s, zr, label_x=s[-1])
    hw = secs["MFZx"]["half_width_km"]
    al, nr = lineC.coords(E.lon.values, E.lat.values)
    sel = E.seg.isin(C.GP_MFZ).values & (np.abs(nr) <= hw) & (al >= 0) & (al <= lineC.L)
    draw_events(axC, al[sel], E.depth.values[sel], E.M.values[sel], big=False)
    al, nr = lineC.coords(Ev.lon.values, Ev.lat.values)
    selE = Ev.seg.isin(C.GP_MFZ).values & (np.abs(nr) <= hw) & (al >= 0) & (al <= lineC.L)
    draw_events(axC, al[selE], Ev.depth.values[selE], Ev.M.values[selE])
    tl_s = np.linspace(0, poly.L, 2000)
    ta, tn = lineC.coords(*poly.points(tl_s))
    j = int(np.argmin(np.abs(tn)))
    axC.axvline(ta[j], color=S.INK2, lw=0.5, ls=(0, (1, 1.5)), zorder=2)
    S.text_halo(axC, ta[j] - 1, zr[1] - 1.0, "seismic trace", ha="right", va="bottom", fs=S.FS["small"] - 0.5,
                color=S.INK2, zorder=12)
    # the age step of the grid on this section: the steepest along-section age increase
    ga = np.gradient(np.nan_to_num(agec, nan=np.nanmedian(agec)), s)
    ks = int(np.argmax(ga))
    lo_step = s[max(np.searchsorted(agec, 6.0), 0)] if np.all(np.diff(agec[np.isfinite(agec)]) >= -1e-6) else s[ks]
    i6 = np.where(agec >= 6.0)[0]
    i12 = np.where(agec >= 12.0)[0]
    step = (float(s[i6[0]]) if len(i6) else float(s[ks]), float(s[i12[0]]) if len(i12) else float(s[ks]))
    axC.axvspan(step[0], step[1], color="#dcdcdc", alpha=0.6, lw=0, zorder=0.6)
    S.text_halo(axC, 0.5 * (step[0] + step[1]) + 1, zr[1] - 1.0, "age step", ha="left", va="bottom",
                fs=S.FS["small"] - 0.5, color=S.INK2, zorder=12)
    S.text_halo(axC, 0.03, 0.97, "Gorda\n(young)", transform=axC.transAxes, ha="left", va="top", fs=S.FS["small"],
                color=S.INK2, zorder=12, style="italic", linespacing=1.0)
    S.text_halo(axC, 0.97, 0.97, "Pacific\n(old)", transform=axC.transAxes, ha="right", va="top", fs=S.FS["small"],
                color=S.INK2, zorder=12, style="italic", linespacing=1.0)
    axC.set_xlabel(f"distance from {names['C'][0]} (km)")
    end_labels(axC, names["C"][0], names["C"][1], zr[0] - 0.6)
    ve_label(axC)
    facts["C"] = dict(length_km=round(lineC.L, 1), n_abc=int(sel.sum()), n_E=int(selE.sum()),
                      trace_km=round(float(ta[j]), 1), age_step_km=[round(step[0], 1), round(step[1], 1)])

    # ---------------- legend
    axL = S.axes_cm(fig, left - 0.2, 0.05, W - left, 0.62)
    axL.axis("off")
    hs = [Line2D([], [], ls="", marker="o", ms=2.4, mfc="#a5a5a5", mec="none", label="located earthquakes"),
          Line2D([], [], ls="", marker="o", ms=3.2, mfc=S.INK, mec="white", mew=0.2, label="well-constrained depths"),
          Line2D([], [], color=S.INK, lw=2.4, marker="", label="base of seismicity (D90), 0.5° bin"),
          Line2D([], [], ls="-", marker="D", ms=2.6, mfc="white", mec=S.SRC_COL["ind"], color=S.SRC_COL["ind"],
                 lw=1.0, label="same event, independent catalog"),
          Line2D([], [], color=S.ISO_COL[800.0], lw=0.9, label="800 °C"),
          Line2D([], [], color=S.ISO_COL[600.0], lw=0.9, label="600 °C"),
          Patch(facecolor=S.ISO_COL[800.0], alpha=0.25, lw=0, label="800 °C, 95% range"),
          Line2D([], [], color=S.INK2, lw=0.9, ls="-", label="half-space"),
          Line2D([], [], color=S.INK2, lw=0.9, ls=S.ISO_LS["GDH1"], label="plate (GDH1)")]
    axL.legend(handles=hs, loc="center left", frameon=False, borderaxespad=0, handlelength=1.6, ncol=5,
               columnspacing=1.1, labelspacing=0.3)
    for ax, s_, dx in ((axM, "a", -0.85), (axA, "b", -0.75), (axB, "c", -0.75), (axC, "d", -0.45)):
        S.letter(ax, s_, dx=dx, dy=0.12)
    status = "complete"
    pairs_note = ""
    if pairs is None:
        status = "awaiting gate result"
    else:
        if not gate.final:
            status = "provisional (gate pair table, verdict not final)"
            if S.CODED:
                S.provisional_tag(axB, "gate verdict not committed: pairs provisional", y=0.97)
        pairs_note = (" Blue: the same earthquakes in the independent ocean-bottom catalog of Niksejel & Zhang "
                      "(2026), whose depth datum is not stated, drawn as a bar from the depth read below sea level to "
                      "the depth read below the seafloor and joined to our depth "
                      f"({nA_pairs} events in 1–1′, {nB_pairs} in 2–2′)"
                      + (f"; read below sea level, {n_water} of them in 1–1′ would lie in the water column"
                         if n_water else "") + ".")
    size = S.save(fig, cfg["out"], NAME)
    fb = facts["B"]
    gp_w = words.get("GP")
    title = ("Earthquakes of the Gorda plate interior extend below the 600 and 800 °C isotherms"
             + (f"; in the Mendocino fault zone the independent test is {mres}." if mres and mres != "below" else
                " and in the Mendocino fault zone." if mres == "below" else "."))
    cap = (f"**{title}** "
           "**a**, Section lines (zoom of Fig. 1a) with their half-widths (dashed); grey: located GP and MFZ "
           "earthquakes; black: well-constrained depths; dashed grey line: the 10 Myr isochron of the age grid, "
           "i.e. its Mendocino age step. **b**, 1–1′ across the Gorda plate from the Gorda Ridge to the deformation "
           f"front ({facts['A']['length_km']:.0f} km, azimuth {facts['A']['azimuth']:.0f}°; events within "
           f"±{secs['GP']['half_width_km']:g} km). **c**, 2–2′ along the Mendocino transform trace "
           f"({fb['length_km']:.0f} km; events within ±{secs['MFZ']['half_width_km']:g} km): isotherms of the mean "
           "of the two geotherms 20 km either side of the trace (Gorda side "
           f"{fb['young_age_range'][0]:.1f}–{fb['young_age_range'][1]:.1f} Myr, Pacific side "
           f"{fb['old_age_range'][0]:.1f}–{fb['old_age_range'][1]:.1f} Myr); dotted: the 800 °C isotherm of each "
           f"side alone (the Pacific-side one reaches {fb['old_side_800_max_km']:.0f} km). **d**, 3–3′ across the "
           "fault zone with one-sided isotherms at the local age; the age step of the grid (shaded, "
           f"{facts['C']['age_step_km'][0]:.0f}–{facts['C']['age_step_km'][1]:.0f} km) lies south of the seismic "
           f"trace ({facts['C']['trace_km']:.0f} km), so the earthquakes between them sit on the young-side "
           "geotherm. Isotherms: half-space cooling (solid) and plate model GDH1 (dashed), below the local "
           "seafloor; pink band: 2.5–97.5% of the half-space 800 °C isotherm over the thermal-parameter draws "
           "(and, in b, over the ±45 km swath). White bars: D90 of each 0.5° bin with ≥ 20 well-constrained events, "
           "at the bin centre, with its 95% interval." + pairs_note +
           f" Depths below sea level; vertical exaggeration {VE:g}.")
    return [dict(name=NAME, title="Fig. 2 · Depth sections and isotherms", files=[f"{NAME}.pdf", f"{NAME}.png"],
                 size_cm=size, caption=cap, status=status,
                 gate_inputs=["pairs_primary.parquet", "offset_meta.json", "verdict.csv"],
                 inputs=["events_segments", "q2_events", "units_main (Q2)", "age_grid", "plate_axes",
                         "merged solid surface"], facts=facts)]
