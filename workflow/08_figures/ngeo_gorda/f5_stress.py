"""Fig. 5 (Gorda storyline): why a young plate breaks deep - north-south compression of the Gorda plate, against its
thermal structure.

a  Map: depth of the 800 C isotherm below the seafloor (half-space, Seton et al. 2020 ages; Q2 code), ComCat moment
   tensors (preferred solutions, data/focal/comcat_mt.csv) in GP, MFZ, GR and MTJ: P-axis bars for every tensor
   (colour = faulting style, Frohlich 1992 plunge classes), beach balls for Mw >= 5.5; NNR-MORVEL56 PA-NA
b, c  P-axis trends (axial rose, 15 deg bins) in the Gorda plate interior (GP) and the Mendocino fault zone (MFZ),
   with the PA-NA and JdF-NA plate-motion azimuths
d  Centroid depth below the seafloor against plate age with the 600 and 800 C isotherms (half-space solid, GDH1
   dashed), symbols by faulting style; MFZ tensors at Q2's equivalent transform age

Descriptive: the moment-tensor centroid comparison of the gate test (mt_offsets.csv) is in Fig. 3a.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "fig5_stress"
REGION = [-128.1, -123.75, 39.85, 42.85]
STYLE_COL = {"strike-slip": S.OKABE["blue"], "thrust": S.OKABE["vermillion"], "normal": S.OKABE["green"],
             "oblique": "#8c8c8c"}
STYLE_MK = {"strike-slip": "o", "thrust": "^", "normal": "v", "oblique": "D"}
SEGS = ("GP", "MFZ", "GR")


def tensors(cfg):
    m = C.moment_tensors(cfg)
    W, E, Sth, N = REGION
    m = m[m.lon.between(W, E) & m.lat.between(Sth, N)].copy()
    comp = m[["mrr", "mtt", "mpp", "mrt", "mrp", "mtp"]].to_numpy(float)
    m0 = np.sqrt((comp[:, :3] ** 2).sum(1) / 2 + (comp[:, 3:] ** 2).sum(1))
    m["Mw_t"] = 2 / 3 * (np.log10(m0) - 9.1)
    ax = [C.mt_axes(*r) for r in comp]
    m["P_tr"] = [a["P"][0] for a in ax]
    m["P_pl"] = [a["P"][1] for a in ax]
    m["T_pl"] = [a["T"][1] for a in ax]
    m["B_pl"] = [a["B"][1] for a in ax]
    m["style"] = [C.faulting_style(p, t, b) for p, t, b in zip(m.P_pl, m.T_pl, m.B_pl)]
    m["seg"] = C.segments_epicentre(m.lon.values, m.lat.values)
    return m[m.seg.isin(SEGS)].copy()


def iso_map(cfg, region, n=260):
    W, E, Sth, N = region
    lon = np.linspace(W, E, n)
    lat = S.imerc(np.linspace(S.merc(Sth), S.merc(N), int(n * 0.85)))
    LO, LA = np.meshgrid(lon, lat)
    age = C.AgeGrid(cfg)(LO.ravel(), LA.ravel())
    z = np.full(age.shape, np.nan)
    ok = np.isfinite(age)
    z[ok] = C.z_iso(cfg, "HSC", 800.0, age[ok])
    return lon, lat, z.reshape(LO.shape)


def axial_mean(trends):
    a = np.radians(2 * np.asarray(trends, float))
    c, s = np.cos(a).mean(), np.sin(a).mean()
    return float(np.degrees(np.arctan2(s, c)) / 2 % 180), float(np.hypot(c, s))


def rose(ax, trends, styles, title, motions):
    bins = np.radians(np.arange(0, 361, 15))
    t = np.r_[trends, (np.asarray(trends) + 180) % 360]
    st = np.r_[styles, styles]
    bottom = np.zeros(len(bins) - 1)
    for sty in ("strike-slip", "thrust", "normal", "oblique"):
        h, _ = np.histogram(np.radians(t[st == sty]), bins=bins)
        ax.bar(bins[:-1] + np.radians(7.5), h, width=np.radians(15), bottom=bottom, color=STYLE_COL[sty],
               edgecolor="white", linewidth=0.3, zorder=3)
        bottom += h
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetagrids([0, 90, 180, 270], ["N", "E", "S", "W"], fontsize=S.FS["small"])
    rmax = max(bottom.max(), 1)
    ax.set_rlim(0, rmax * 1.08)
    ax.set_rticks([])
    ax.grid(color=S.GRID, lw=0.35)
    ax.spines["polar"].set_linewidth(0.4)
    for lab, az, ls in motions:
        for a in (az, az + 180):
            ax.plot([np.radians(a)] * 2, [0, rmax * 1.08], color=S.INK, lw=0.7, ls=ls, zorder=4)
        ax.text(np.radians(az), rmax * 1.32, lab, fontsize=S.FS["small"] - 0.5, ha="center", va="center",
                color=S.INK)
    mean, R = axial_mean(trends) if len(trends) else (np.nan, np.nan)
    ax.text(0.5, -0.2, f"{title} (n = {len(trends)})", transform=ax.transAxes, ha="center", va="top",
            fontsize=S.FS["small"])
    return mean, R


def make(cfg):
    S.use()
    from paper_v2 import data as D
    ctx = D.context(cfg)
    Q, _ = C.q2(cfg)
    m = tensors(cfg)
    W = S.COL2
    mw = 8.6
    mh = float(S.map_height(REGION, mw))
    left, bottom, top = 0.95, 1.25, 0.35
    H = bottom + mh + top
    fig = S.fig_cm(W, H)
    axA = S.axes_cm(fig, left, bottom, mw, mh)
    xr = left + mw + 1.25
    wr = W - xr - 0.25
    rs = 2.45
    yr0 = bottom + mh - rs - 0.45
    axB = S.axes_cm(fig, xr + 0.35, yr0, rs, rs, projection="polar")
    axC = S.axes_cm(fig, xr + wr - rs - 0.35, yr0, rs, rs, projection="polar")
    yleg = yr0 - 1.35
    hD = yleg - 0.25 - bottom
    axD = S.axes_cm(fig, xr, bottom, wr, hD)
    axLg = S.axes_cm(fig, xr - 1.0, yleg, wr + 1.0, 0.5)
    axLg.axis("off")

    # ---------------- a: map
    mp = S.MapAx(axA, REGION, ticks=(1.0, 1.0), labels="WS")
    ctx["relief"].draw(mp, px=1200)
    lon, lat, z = iso_map(cfg, REGION)
    cm = S.scm.scm_cmap("lajolla", reverse=True, lo=0.0, hi=0.75)
    lev = np.arange(4, 26.1, 2)
    norm = BoundaryNorm(lev, cm.N, extend="both")
    Y = S.merc(lat)
    axA.contourf(lon, Y, z, levels=lev, cmap=cm, norm=norm, alpha=0.45, zorder=1, extend="both")
    cs = axA.contour(lon, Y, z, levels=[10, 15, 20], colors=S.INK2, linewidths=0.4, zorder=1.5)
    axA.clabel(cs, fmt="%d km", fontsize=S.FS["small"] - 0.5, inline=True, inline_spacing=2)
    S.draw_coast(mp, ctx["coast"], ctx["borders"])
    S.draw_plates(mp, ctx["pb"], scale=0.8, zorder=7)
    L = 14.0                                                           # km, half-length of a P-axis bar
    for _, r in m.sort_values("Mw_t").iterrows():
        dx = L * np.sin(np.radians(r.P_tr)) / (C.KM * np.cos(np.radians(r.lat)))
        dy = L * np.cos(np.radians(r.P_tr)) / C.KM
        lw = 0.5 + 0.25 * max(r.Mw_t - 4, 0)
        S.cased(axA, [r.lon - dx, r.lon + dx], S.merc([r.lat - dy, r.lat + dy]), color=STYLE_COL[r.style], lw=lw,
                casing=0.6, zorder=9)
    nbb = 0
    try:
        from obspy.imaging.beachball import beach
        for _, r in m[m.Mw_t >= 5.5].sort_values("Mw_t").iterrows():
            w = 0.07 + 0.03 * (r.Mw_t - 5.5)
            bb = beach([r.mrr, r.mtt, r.mpp, r.mrt, r.mrp, r.mtp], xy=(r.lon, float(S.merc(r.lat))), width=w,
                       linewidth=0.35, facecolor=STYLE_COL[r.style], edgecolor=S.INK, zorder=12)
            axA.add_collection(bb)
            nbb += 1
    except Exception as ex:  # noqa: BLE001
        print("beach balls skipped:", ex)
    rate, az_pa = S.draw_plate_motion(mp, "PA", "NA", 40.05, -126.9, km_per_mm=1.2, label=False)
    S.text_halo(axA, -126.82, float(S.merc(40.05)), f"PA–NA {rate:.0f} mm yr$^{{-1}}$", ha="left", va="center",
                fs=S.FS["small"], zorder=26)
    _, az_jf = S.plate_velocity("JF", "NA", 42.5, -126.0)
    for sg, (lo_, la_) in {"GP": (-126.6, 42.15), "MFZ": (-127.6, 40.25), "GR": (-127.75, 41.65),
                           }.items():
        S.text_halo(axA, lo_, float(S.merc(la_)), sg, ha="center", va="center", fs=S.FS["base"], fontweight="bold",
                    zorder=27)
    mp.scalebar(-127.95, 42.55, 50)
    mp.north(-124.05, 42.3)
    Wf, Hf = fig.get_size_inches() / S.CM
    b = axA.get_position()
    cax = fig.add_axes([b.x0 + 0.6 / Wf, b.y0 - 0.95 / Hf, 4.6 / Wf, 0.1 / Hf])
    from matplotlib.cm import ScalarMappable
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal", ticks=lev[::2],
                      extend="both", extendfrac=0.05)
    cb.outline.set_linewidth(0.4)
    cax.tick_params(length=1.5, pad=1, labelsize=S.FS["small"])
    cax.set_title("800 °C isotherm below the seafloor, half-space (km)", fontsize=S.FS["small"], pad=1.5)

    # ---------------- b, c: roses
    mot = [("PA–NA", az_pa, "-"), ("JdF–NA", az_jf, (0, (2, 1.5)))]
    stats = {}
    for ax, sg, t in ((axB, "GP", "Gorda plate interior"), (axC, "MFZ", "Mendocino fault zone")):
        g = m[m.seg.eq(sg)]
        stats[sg] = rose(ax, g.P_tr.to_numpy(float), g["style"].to_numpy(), t, mot)

    # ---------------- d: centroid depth against age
    for mod, ls in (("HSC", "-"), ("GDH1", (0, (3.2, 1.6)))):
        ages = np.geomspace(0.05, 40, 300)
        for T in (600.0, 800.0):
            S.cased(axD, ages, C.z_iso(cfg, mod, T, ages), color=S.ISO_COL[T], lw=0.9, ls=ls, casing=0.6, zorder=3)
    k = 260
    ages = np.geomspace(0.05, 40, 300)
    for T in (600.0, 800.0):
        S.text_halo(axD, ages[k], C.z_iso(cfg, "HSC", T, ages)[k] - 0.5, f"{T:.0f} °C", ha="center", va="bottom",
                    color=S.ISO_COL[T], fs=S.FS["small"], fontweight="bold", zorder=12)
    srf = C.surface_km(m.lon.values, m.lat.values)
    m["bsf"] = m.mt_depth.to_numpy(float) + srf
    age = C.AgeGrid(cfg)(m.lon.values, m.lat.values)
    tr = m.seg.eq("MFZ").to_numpy()
    if tr.any():
        import pb_common as P
        pts, _, _ = P.pb2002()
        y, o, _, _, _ = Q.transform_side_ages(Q.Grid(Q.AGE_GRID), pts["OTF"], m.lon.values[tr], m.lat.values[tr])
        ok = np.isfinite(y) & np.isfinite(o)
        e = np.full(tr.sum(), np.nan)
        e[ok] = C.equiv_age(cfg, "HSC", y[ok], o[ok])
        age[tr] = e
    m["age_x"] = age
    dd = m[m.seg.isin(("GP", "MFZ")) & np.isfinite(m.age_x) & np.isfinite(m.bsf)]
    for sty in STYLE_COL:
        g = dd[dd["style"].eq(sty)]
        for sg, fill in (("GP", True), ("MFZ", False)):
            h = g[g.seg.eq(sg)]
            axD.scatter(h.age_x, h.bsf, s=S.msize(h.Mw_t, 0.6) + 5, marker=STYLE_MK[sty],
                        c=STYLE_COL[sty] if fill else "white", edgecolors=STYLE_COL[sty], linewidths=0.7, zorder=6)
    axD.set_xscale("log")
    axD.set_xlim(0.5, 30)
    axD.set_ylim(35, 0)
    axD.set_xticks([1, 10])
    axD.set_xticklabels(["1", "10"])
    axD.set_xlabel("plate age (Myr)")
    axD.set_ylabel("centroid depth below\nthe seafloor (km)")
    S.clean(axD)
    hs = [Line2D([], [], ls="", marker=STYLE_MK[s_], ms=3.6, mfc=STYLE_COL[s_], mec=STYLE_COL[s_], label=s_)
          for s_ in STYLE_COL]
    hs += [Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=S.INK2, mew=0.7, label="open: MFZ")]
    axLg.legend(handles=hs, loc="center left", frameon=False, ncol=5, borderaxespad=0, columnspacing=0.8,
                handletextpad=0.2)
    S.letter(axA, "a", dx=-0.85, dy=0.08)
    S.letter(axB, "b", dx=-0.75, dy=0.1)
    S.letter(axC, "c", dx=-0.65, dy=0.1)
    S.letter(axD, "d", dx=-1.15, dy=0.1)
    size = S.save(fig, cfg["out"], NAME)
    cnt = m.groupby(["seg", "style"]).size().unstack(fill_value=0)
    yrs = (int(m.time.dt.year.min()), int(m.time.dt.year.max())) if len(m) else (0, 0)
    gp_txt = (f"GP P axes: axial mean trend {stats['GP'][0]:.0f}° (mean resultant length {stats['GP'][1]:.2f}); "
              f"MFZ: {stats['MFZ'][0]:.0f}° ({stats['MFZ'][1]:.2f}). ") if np.isfinite(stats["GP"][0]) else ""
    cap = ("**North–south compression of a young plate.** "
           f"**a**, Depth of the 800 °C isotherm of half-space cooling below the seafloor (colour, contours at 10, 15 "
           f"and 20 km) and the {len(m)} ComCat preferred moment tensors of {yrs[0]}–{yrs[1]} in GP, MFZ and GR "
           "(segment of the epicentre, plate boundaries of this study): bars, P-axis trends (thicker for larger "
           f"Mw); beach balls, the {nbb} tensors with Mw ≥ 5.5; colour, faulting style from the axis plunges "
           "(Frohlich 1992: thrust T ≥ 50°, normal P ≥ 60°, strike-slip B ≥ 60°, otherwise oblique). Arrow: "
           "NNR-MORVEL56 Pacific–North America motion. **b**, **c**, P-axis trends (axial, 15° bins, stacked by "
           "faulting style) in GP and MFZ; lines: Pacific–North America (solid) and Juan de Fuca–North America "
           "(dashed) motion azimuths. " + gp_txt +
           "**d**, Centroid depth below the seafloor (ComCat depth read as below sea level, plus the local water "
           "depth) against plate age (GP: age at the epicentre; MFZ, open: the equivalent single-side age of the "
           "two-sided transform geotherm), with the 600 and 800 °C isotherms (half-space solid, GDH1 dashed). "
           "Centroid depths of regional and teleseismic tensors are coarse (fixed or gridded depths)." )
    return [dict(name=NAME, title="Fig. 5 · North–south compression and the thermal structure",
                 files=[f"{NAME}.pdf", f"{NAME}.png"], size_cm=size, caption=cap, status="complete", gate_inputs=[],
                 inputs=["focal (ComCat moment tensors)", "age_grid", "plate_axes", "q2 code (blob)"],
                 facts=dict(n=len(m), by_seg_style=cnt.to_dict(), years=yrs, beachballs=nbb,
                            pa_na_az=round(az_pa, 1), jf_na_az=round(az_jf, 1),
                            axial_mean={k: [round(v[0], 1), round(v[1], 3)] for k, v in stats.items()}))]
