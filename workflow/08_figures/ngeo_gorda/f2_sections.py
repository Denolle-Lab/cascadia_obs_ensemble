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
    return out


def draw_section_base(ax, L, iso, s, zr, side_band=False, label_x=None):
    z0, z1 = zr
    sf = iso["seafloor"]
    ax.fill_between(s, z0, sf, color=S.WATER, lw=0, zorder=0.5)
    ax.plot(s, sf, color="#6d6d6d", lw=0.5, zorder=1)
    if side_band:
        ax.fill_between(s, iso[("HSC", 800.0, "young")], iso[("HSC", 800.0, "old")], color=S.ISO_COL[800.0],
                        alpha=0.08, lw=0, zorder=1.2)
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


def draw_events(ax, along, z, M, big=True, **kw):
    if big:
        o = np.argsort(np.nan_to_num(M, nan=-9))
        ax.scatter(along[o], z[o], s=S.msize(M[o], 0.9) + 0.8, c=S.INK, edgecolors="white", linewidths=0.2,
                   zorder=8, rasterized=True, **kw)
    else:
        ax.scatter(along, z, s=0.6, c="#a5a5a5", edgecolors="none", alpha=0.6, zorder=3, rasterized=True, **kw)


def draw_pairs(ax, along, z_ours, z_ind):
    for a, zo, zi in zip(along, z_ours, z_ind):
        ax.plot([a, a], [zo, zi], color=S.SRC_COL["niksejel"], lw=0.35, alpha=0.7, zorder=8.5)
    ax.scatter(along, z_ind, s=5.5, marker=S.SRC_MK["niksejel"], facecolors="white",
               edgecolors=S.SRC_COL["niksejel"], linewidths=0.55, zorder=9)


def draw_units(ax, along, U, half_km=20.0):
    for a, r in zip(along, U.itertuples()):
        ax.plot([a - half_km, a + half_km], [r.D, r.D], color=S.INK, lw=1.6, solid_capstyle="butt", zorder=10)
        ax.plot([a - half_km, a + half_km], [r.D, r.D], color="#2fb5a8", lw=0.8, solid_capstyle="butt", zorder=10.1)
        ax.plot([a, a], [r.D_lo95, r.D_hi95], color=S.INK, lw=0.6, zorder=10)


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
    zr = tuple(cfg.get("depth_km", [-4, 44]))
    dz = zr[1] - zr[0]
    hsec = dz * VE / KM_PER_CM                              # cm
    lineA = C.Line(secs["GP"]["a"], secs["GP"]["b"])
    tr = C.mfz_trace(cfg)
    ax_tab = C.plate_axes(cfg)
    mfz = ax_tab[(ax_tab.kind == "OTF") & ax_tab.section.isin(["MFZ0", "MFZ1"])]
    poly = C.Polyline(mfz[["lon", "lat"]].to_numpy(float)[np.argsort(mfz.lon.to_numpy())])
    lineC = C.Line(secs["MFZx"]["a"], secs["MFZx"]["b"])
    wA, wB, wC = lineA.L / KM_PER_CM, poly.L / KM_PER_CM, lineC.L / KM_PER_CM
    W = S.COL2
    left, gapx, top, xlab, gapy, bottom = 0.95, 0.85, 0.35, 0.75, 0.35, 0.75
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

    # ---------------- a: map of the sections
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

    def band(line_or_poly, hw, kind):
        if kind == "line":
            s = np.linspace(0, line_or_poly.L, 50)
            lo, la = line_or_poly.points(s)
            n = line_or_poly.n
            for sign in (-1, 1):
                x, y = C.local_xy(lo, la, line_or_poly.lon0, line_or_poly.lat0)
                x2, y2 = x + sign * hw * n[0], y + sign * hw * n[1]
                m.plot(line_or_poly.lon0 + x2 / (C.KM * np.cos(np.radians(line_or_poly.lat0))),
                       line_or_poly.lat0 + y2 / C.KM, color=S.INK, lw=0.4, ls=(0, (2, 1.5)), zorder=8)
            m.plot(lo, la, color=S.ACCENT, lw=1.1, zorder=9)
            return lo, la
        s = np.linspace(0, line_or_poly.L, 200)
        lo, la = line_or_poly.points(s)
        m.plot(lo, la, color=S.ACCENT, lw=1.1, zorder=9)
        return lo, la

    for (obj, kind, hw, a_l, b_l) in ((lineA, "line", secs["GP"]["half_width_km"], "A", "A′"),
                                      (poly, "poly", secs["MFZ"]["half_width_km"], "B", "B′"),
                                      (lineC, "line", secs["MFZx"]["half_width_km"], "C", "C′")):
        lo, la = band(obj, hw, kind)
        for (x, y, t, ha) in ((lo[0], la[0], a_l, "right"), (lo[-1], la[-1], b_l, "left")):
            dx = -0.04 if ha == "right" else 0.04
            S.text_halo(axM, x + dx, float(S.merc(y)), t, ha=ha, va="center", fs=S.FS["base"],
                        fontweight="bold", color=S.ACCENT, zorder=20)
    m.scalebar(-127.9, 39.93, 50)
    m.north(-124.45, 41.6)
    for sg, (lo, la) in {"GP": (-126.55, 41.75), "MFZ": (-127.1, 40.22), "GR": (-127.75, 41.85)}.items():
        S.text_halo(axM, lo, float(S.merc(la)), sg, ha="center", va="center", fs=S.FS["small"], fontweight="bold",
                    zorder=20)

    U = C.q2_table(cfg, "units_main")
    U = U[U.grouping.eq("seg")]
    pairs, prim = gate_pairs(cfg)
    facts = {}

    # ---------------- b: A-A' across the Gorda plate
    s = np.linspace(0, lineA.L, 500)
    lo, la = lineA.points(s)
    iso = isotherms_line(cfg, lo, la)
    draw_section_base(axA, lineA.L, iso, s, zr, label_x=np.nanmax(s[np.isfinite(iso[("HSC", 800.0)])]))
    hw = secs["GP"]["half_width_km"]
    al, nr = lineA.coords(E.lon.values, E.lat.values)
    sel = E.seg.eq("GP").values & (np.abs(nr) <= hw) & (al >= 0) & (al <= lineA.L)
    draw_events(axA, al[sel], E.depth.values[sel], E.M.values[sel], big=False)
    al, nr = lineA.coords(Ev.lon.values, Ev.lat.values)
    selE = Ev.seg.eq("GP").values & (np.abs(nr) <= hw) & (al >= 0) & (al <= lineA.L)
    draw_events(axA, al[selE], Ev.depth.values[selE], Ev.M.values[selE])
    uu = U[U.key.eq("GP")]
    ua, un = lineA.coords(uu.lon.values, uu.lat.values)
    draw_units(axA, ua, uu)
    nA_pairs = 0
    if pairs is not None:
        pp = pairs[pairs.seg.eq("GP")]
        pa, pn = lineA.coords(pp.lon.values, pp.lat.values)
        k = (np.abs(pn) <= hw) & (pa >= 0) & (pa <= lineA.L)
        draw_pairs(axA, pa[k], pp.z_ours.values[k], pp.zn_R1.values[k])
        nA_pairs = int(k.sum())
    axA.set_ylabel("depth below sea level (km)")
    axA.set_xlabel("distance from A (km)")
    end_labels(axA, "A", "A′", zr[0] - 0.6)
    S.text_halo(axA, 0.01, 0.03, f"Gorda plate interior (GP), ±{hw:g} km", transform=axA.transAxes, ha="left",
                va="bottom", fs=S.FS["small"], zorder=12)
    import pb_common as P
    _, sub, _ = P.pb2002()
    tl = P.trench_lon(la, sub)
    kt = int(np.argmax(lo >= tl)) if (lo >= tl).any() else None
    axA.annotate("Gorda Ridge", xy=(0, iso["seafloor"][0]), xytext=(4, zr[0] + 0.3), fontsize=S.FS["small"],
                 color=S.INK2, style="italic", ha="left", va="top", zorder=12)
    if kt is not None:
        axA.plot([s[kt]], [iso["seafloor"][kt]], marker="v", ms=3.2, color=S.INK, zorder=12, clip_on=False)
        axA.text(s[kt], zr[0] + 0.3, "trench", fontsize=S.FS["small"], color=S.INK2, style="italic",
                 ha="center", va="top", zorder=12)
    facts["A"] = dict(length_km=round(lineA.L, 1), azimuth=round(lineA.azimuth, 1), n_abc=int(sel.sum()),
                      n_E=int(selE.sum()), n_pairs=nA_pairs, units=len(uu))

    # ---------------- c: B-B' along the Mendocino transform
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
        draw_pairs(axB, pa[k], pp.z_ours.values[k], pp.zn_R1.values[k])
        nB_pairs = int(k.sum())
    xmaxB = float(np.ceil((np.percentile(al[selE], 99.5) + 2) / 5) * 5)
    axB.set_xlim(0, min(poly.L, xmaxB))
    iso_labels(axB, isoT, s, 47.0)
    axB.set_ylabel("depth below sea level (km)")
    axB.set_xlabel("distance along the Mendocino transform from B (km)")
    end_labels(axB, "B", "B′", zr[0] - 0.6)
    S.text_halo(axB, 0.01, 0.03, f"Mendocino fault zone (MFZ), ±{hw:g} km of the trace", transform=axB.transAxes,
                ha="left", va="bottom", fs=S.FS["small"], zorder=12)
    facts["B"] = dict(length_km=round(poly.L, 1), n_abc=int(sel.sum()), n_E=int(selE.sum()), n_pairs=nB_pairs,
                      units=len(uu), young_age_range=[round(float(np.nanmin(isoT["young"])), 2),
                                                      round(float(np.nanmax(isoT["young"])), 2)],
                      old_age_range=[round(float(np.nanmin(isoT["old"])), 2), round(float(np.nanmax(isoT["old"])), 2)])

    # ---------------- d: C-C' across the fault zone
    s = np.linspace(0, lineC.L, 300)
    lo, la = lineC.points(s)
    isoC = isotherms_line(cfg, lo, la)
    draw_section_base(axC, lineC.L, isoC, s, zr, label_x=s[-1])
    hw = secs["MFZx"]["half_width_km"]
    al, nr = lineC.coords(E.lon.values, E.lat.values)
    sel = E.seg.isin(C.GP_MFZ).values & (np.abs(nr) <= hw) & (al >= 0) & (al <= lineC.L)
    draw_events(axC, al[sel], E.depth.values[sel], E.M.values[sel], big=False)
    al, nr = lineC.coords(Ev.lon.values, Ev.lat.values)
    selE = Ev.seg.isin(C.GP_MFZ).values & (np.abs(nr) <= hw) & (al >= 0) & (al <= lineC.L)
    draw_events(axC, al[selE], Ev.depth.values[selE], Ev.M.values[selE])
    # where the section crosses the trace
    ta, tn = lineC.coords(poly.points(np.linspace(0, poly.L, 2000))[0], poly.points(np.linspace(0, poly.L, 2000))[1])
    j = int(np.argmin(np.abs(tn)))
    axC.axvline(ta[j], color=S.INK2, lw=0.5, ls=(0, (1, 1.5)), zorder=2)
    S.text_halo(axC, ta[j], zr[1] - 1.0, "trace", ha="center", va="bottom", fs=S.FS["small"], color=S.INK2,
                zorder=12)
    S.text_halo(axC, 0.03, 0.97, "Gorda\n(young)", transform=axC.transAxes, ha="left", va="top", fs=S.FS["small"],
                color=S.INK2, zorder=12, style="italic", linespacing=1.0)
    S.text_halo(axC, 0.97, 0.97, "Pacific\n(old)", transform=axC.transAxes, ha="right", va="top", fs=S.FS["small"],
                color=S.INK2, zorder=12, style="italic", linespacing=1.0)
    axC.set_xlabel("distance from C (km)")
    end_labels(axC, "C", "C′", zr[0] - 0.6)
    facts["C"] = dict(length_km=round(lineC.L, 1), n_abc=int(sel.sum()), n_E=int(selE.sum()))

    # ---------------- legend (right of d)
    axL = S.axes_cm(fig, left - 0.2, 0.05, W - left, 0.55)
    axL.axis("off")
    hs = [Line2D([], [], ls="", marker="o", ms=2.4, mfc="#a5a5a5", mec="none", label="tier A–C"),
          Line2D([], [], ls="", marker="o", ms=3.2, mfc=S.INK, mec="white", mew=0.2, label="depth-reliable (Q2)"),
          Line2D([], [], color="#2fb5a8", lw=1.6, label="D90 per 0.5° bin"),
          Line2D([], [], ls="-", marker=S.SRC_MK["niksejel"], ms=3.0, mfc="white", mec=S.SRC_COL["niksejel"],
                 color=S.SRC_COL["niksejel"], lw=0.5, label="same event, Niksejel & Zhang (2026)"),
          Line2D([], [], color=S.ISO_COL[800.0], lw=0.9, label="800 °C"),
          Line2D([], [], color=S.ISO_COL[600.0], lw=0.9, label="600 °C"),
          Line2D([], [], color=S.INK2, lw=0.9, ls="-", label="half-space"),
          Line2D([], [], color=S.INK2, lw=0.9, ls=S.ISO_LS["GDH1"], label="plate (GDH1)")]
    axL.legend(handles=hs, loc="center left", frameon=False, borderaxespad=0, handlelength=1.6, ncol=4,
               columnspacing=1.2, labelspacing=0.3)
    for ax, s_, dx in ((axM, "a", -0.85), (axA, "b", -0.75), (axB, "c", -0.75), (axC, "d", -0.45)):
        S.letter(ax, s_, dx=dx, dy=0.12)
    S.text_halo(axA, 0.99, 0.03, f"VE {VE:g}×", transform=axA.transAxes, ha="right", va="bottom", fs=S.FS["small"],
                zorder=12, color=S.INK2)
    pairs_note = ""
    status = "complete"
    if pairs is None:
        S.provisional_tag(axB, "independent depths: awaiting gate pair table")
        status = "awaiting gate result"
    else:
        g = C.Gate(cfg)
        if not g.final:
            S.provisional_tag(axB, "gate verdict not committed: pairs provisional", y=0.97)
            status = "provisional (gate pair table, verdict not final)"
        pairs_note = (f" Orange diamonds joined to our depth: the same earthquakes in the independent ocean-bottom "
                      f"catalog of Niksejel & Zhang (2026), depths as published (datum read as below sea level; "
                      f"read as below the seafloor they are about 3 km deeper), the gate test's primary pair set "
                      f"({', '.join(f'{k} {v}' for k, v in prim.items())}; {nA_pairs} pairs in A–A′, "
                      f"{nB_pairs} in B–B′).")
    size = S.save(fig, cfg["out"], NAME)
    cap = ("**Earthquakes of the Gorda plate and the Mendocino fault zone extend below the 600 and 800 °C "
           "isotherms.** **a**, Section lines (red) with their half-widths (dashed); grey: tier A–C events of GP and "
           "MFZ; black: depth-reliable events (Q2). **b**, A–A′ across the Gorda plate from the Gorda Ridge to the "
           f"trench ({facts['A']['length_km']:.0f} km, azimuth {facts['A']['azimuth']:.0f}°): GP events within "
           f"±{secs['GP']['half_width_km']:g} km ({facts['A']['n_abc']} tier A–C, {facts['A']['n_E']} depth-reliable). "
           f"**c**, B–B′ along the Mendocino transform trace ({facts['B']['length_km']:.0f} km): MFZ events within "
           f"±{secs['MFZ']['half_width_km']:g} km ({facts['B']['n_abc']} and {facts['B']['n_E']}); isotherms of the "
           "mean of the two geotherms 20 km either side of the trace (Gorda side "
           f"{facts['B']['young_age_range'][0]:.1f}–{facts['B']['young_age_range'][1]:.1f} Myr, Pacific side "
           f"{facts['B']['old_age_range'][0]:.1f}–{facts['B']['old_age_range'][1]:.1f} Myr), shading between the "
           "young-side and old-side 800 °C isotherms. **d**, C–C′ across the fault zone: one-sided isotherms at the "
           "local plate age. Isotherms: half-space cooling (solid; 1,350 °C, κ = 10⁻⁶ m² s⁻¹) and plate model "
           "GDH1 (dashed; 95 km, 1,450 °C), computed below the local seafloor with the code of the Q2 analysis. "
           "Bars: D90 (90th percentile of the depth-reliable depths) of each 0.5° bin with ≥ 20 events, vertical "
           "line its 95% interval (bootstrap with location Monte Carlo)." + pairs_note +
           f" Depths below sea level; vertical exaggeration {VE:g}; pale blue: water.")
    return [dict(name=NAME, title="Fig. 2 · Depth sections and isotherms", files=[f"{NAME}.pdf", f"{NAME}.png"],
                 size_cm=size, caption=cap, status=status,
                 gate_inputs=["pairs_primary.parquet", "offset_meta.json"],
                 inputs=["events_segments", "q2_events", "units_main (Q2)", "age_grid", "plate_axes",
                         "b4_surface (D-B068)"], facts=facts)]
