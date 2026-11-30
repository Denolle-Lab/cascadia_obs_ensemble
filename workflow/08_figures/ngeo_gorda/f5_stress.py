"""Fig. 5 (Gorda storyline): north-south compression of the Gorda plate interior, transform shear on the Mendocino fault
zone, and why failure below 800 C is unexpected.

a  Map (same extent as Fig. 1a): plain relief, depth of the half-space 800 C isotherm below the seafloor (contours 10,
   15, 20 km; Q2 code), ComCat moment tensors (data/focal/comcat_mt.csv) in GP, MFZ and GR: SHmax bars (Lund & Townend
   2007, shape ratio R = 0.5) drawn by faulting style (Frohlich 1992 plunge classes; greys), beach balls for
   Mw >= 5.5, PA-NA relative motion (MORVEL, DeMets et al. 2010)
b, c  SHmax roses (axial, 15 deg bins, counts) in GP and MFZ without the normal-faulting tensors (their SHmax follows
   the intermediate axis), axial mean with its 95 % bootstrap interval (wedge), PA-NA and JdF-NA azimuths
d  Strength of 3 and 5 Myr half-space lithosphere: frictional strength (Byerlee, strike-slip, hydrostatic pore pressure)
   and dry-olivine dislocation creep (Hirth & Kohlstedt 2003) at 1e-15 and 1e-14 1/s; the brittle-ductile transition
   (depth, temperature) against the observed base of seismicity (Q2 units, D90 below the seafloor) and the temperature
   it implies (Q2 Tbase_HSC)

The descriptive numbers (axial means, bootstrap intervals, transition depths and temperatures) are computed here and
written to the manifest; none is a gate statistic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge

import common as C
import ngeo_style as S

NAME = "fig5_stress"
STYLE_LS = {"strike-slip": dict(color="#1b1b1b", casing=0.6), "oblique": dict(color="#8c8c8c", casing=0.6),
            "thrust": dict(color="#5c5c5c", casing=0.6), "normal": dict(color="#ffffff", casing=0.9)}
SEGS = ("GP", "MFZ", "GR")
R_SHAPE = 0.5
# yield-strength envelope parameters (stated in the caption)
MU_BETA = 1.2               # strike-slip, Byerlee friction (Kohlstedt, Evans & Mackwell 1995)
RHO_R, RHO_W, G = 3300.0, 1000.0, 9.81
HK03 = dict(A=1.1e5, n=3.5, E=530e3)   # dry olivine dislocation creep, MPa^-n s^-1, J/mol (Hirth & Kohlstedt 2003)
RGAS = 8.314
RATES = (1e-15, 1e-14)
AGES_YSE = (3.0, 5.0)


def unit(tr, pl):
    t, p = np.radians(tr), np.radians(pl)
    return np.array([np.cos(p) * np.cos(t), np.cos(p) * np.sin(t), np.sin(p)])


def shmax(P, B, T, R=R_SHAPE):
    """SHmax azimuth (deg, 0-180) of a mechanism (Lund & Townend 2007): the horizontal direction of the largest normal
    stress for sigma1 = P, sigma2 = B, sigma3 = T with shape ratio R = (s1 - s2) / (s1 - s3)."""
    s1, s2, s3 = unit(*P), unit(*B), unit(*T)
    a = np.radians(np.arange(0, 180, 0.5))
    h = np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
    sig = 1.0 * (h @ s1) ** 2 + (1 - R) * (h @ s2) ** 2 + 0.0 * (h @ s3) ** 2
    return float(np.degrees(a[np.argmax(sig)]))


def tensors(cfg):
    m = C.moment_tensors(cfg)
    W, E, Sth, N = cfg["region"]
    m = m[m.lon.between(W, E) & m.lat.between(Sth, N)].copy()
    comp = m[["mrr", "mtt", "mpp", "mrt", "mrp", "mtp"]].to_numpy(float)
    m0 = np.sqrt((comp[:, :3] ** 2).sum(1) / 2 + (comp[:, 3:] ** 2).sum(1))
    m["Mw_t"] = 2 / 3 * (np.log10(m0) - 9.1)
    ax = [C.mt_axes(*r) for r in comp]
    m["P_tr"] = [a["P"][0] for a in ax]
    m["P_pl"] = [a["P"][1] for a in ax]
    m["T_pl"] = [a["T"][1] for a in ax]
    m["B_pl"] = [a["B"][1] for a in ax]
    m["SH"] = [shmax(a["P"], a["B"], a["T"]) for a in ax]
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


def axial_ci(trends, nboot=2000, seed=20261130):
    t = np.asarray(trends, float)
    if len(t) < 3:
        return np.nan, np.nan
    mu, _ = axial_mean(t)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(nboot):
        mb, _ = axial_mean(t[rng.integers(0, len(t), len(t))])
        d.append((mb - mu + 90) % 180 - 90)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def rose(ax, trends, styles, title, motions):
    bins = np.radians(np.arange(0, 361, 15))
    t = np.r_[trends, (np.asarray(trends) + 180) % 360]
    st = np.r_[styles, styles]
    bottom = np.zeros(len(bins) - 1)
    for sty, fc in (("strike-slip", "#3a3a3a"), ("thrust", "#6b6b6b"), ("oblique", "#b0b0b0")):
        h, _ = np.histogram(np.radians(t[st == sty]), bins=bins)
        ax.bar(bins[:-1] + np.radians(7.5), h, width=np.radians(15), bottom=bottom, color=fc,
               edgecolor="white", linewidth=0.3, zorder=3)
        bottom += h
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetagrids([0, 90, 180, 270], ["N", "E", "S", "W"], fontsize=S.FS["small"])
    rmax = max(bottom.max(), 1)
    step = 5 if rmax <= 25 else 10
    ticks = np.arange(step, rmax + 0.1, step)
    ax.set_rlim(0, rmax * 1.08)
    ax.set_rticks(ticks)
    ax.set_yticklabels([f"{int(v)}" for v in ticks], fontsize=S.FS["small"] - 1)
    ax.set_rlabel_position(112)
    ax.grid(color=S.GRID, lw=0.35)
    ax.spines["polar"].set_linewidth(0.4)
    for lab, az, ls in motions:
        for a in (az, az + 180):
            ax.plot([np.radians(a)] * 2, [0, rmax * 1.08], color=S.INK, lw=0.7, ls=ls, zorder=4)
        ax.text(np.radians(az), rmax * 1.34, lab, fontsize=S.FS["small"] - 0.5, ha="center", va="center",
                color=S.INK)
    mean, R = axial_mean(trends) if len(trends) else (np.nan, np.nan)
    lo, hi = axial_ci(trends)
    if np.isfinite(mean):
        for base in (mean, mean + 180):
            th1, th2 = base + lo, base + hi
            ax.bar(np.radians(0.5 * (th1 + th2)), rmax * 1.08, width=np.radians(th2 - th1), bottom=0,
                   color=S.SRC_COL["lit"] if False else "#000000", alpha=0.12, zorder=2, edgecolor="none")
            ax.plot([np.radians(base)] * 2, [0, rmax * 1.08], color="#000000", lw=1.2, zorder=5)
    ax.text(0.5, -0.24, f"SHmax, {title} (n = {len(trends)})", transform=ax.transAxes, ha="center", va="top",
            fontsize=S.FS["small"])
    ax.text(0.5, -0.36, f"axial mean {mean:.0f}° ({mean + lo:.0f}–{mean + hi:.0f}°)", transform=ax.transAxes,
            ha="center", va="top", fontsize=S.FS["small"] - 0.5, color=S.INK2)
    return mean, R, lo, hi


def yse(cfg, age, rate, z):
    """Differential stress (MPa) of the frictional and creep laws at depth z below the seafloor (km), half-space
    geotherm of `age` (Q2 temperature_at); returns brittle, ductile, temperature (C)."""
    Q, _ = C.q2(cfg)
    T = Q.temperature_at(z, "HSC", age)
    brittle = MU_BETA * (RHO_R - RHO_W) * G * z * 1e3 / 1e6
    TK = T + 273.15
    duct = (rate / HK03["A"]) ** (1 / HK03["n"]) * np.exp(HK03["E"] / (HK03["n"] * RGAS * TK))
    return brittle, duct, T


def panel_yse(ax, cfg, U):
    z = np.linspace(0.05, 45, 900)
    facts = {}
    xmax = 900
    for age, col in zip(AGES_YSE, ("#7a7a7a", "#1b1b1b")):
        for rate, lw in zip(RATES, (0.7, 1.3)):
            b, d, T = yse(cfg, age, rate, z)
            env = np.minimum(b, d)
            ax.plot(env, z, color=col, lw=lw, zorder=4)
            k = int(np.argmax(d < b)) if (d < b).any() else None
            if k:
                ax.plot(env[k], z[k], "o", ms=2.6, mfc="white", mec=col, mew=0.8, zorder=6)
                facts[f"{age:g}Myr_{rate:.0e}"] = dict(z_bdt_km=round(float(z[k]), 1), T_bdt_C=round(float(T[k])),
                                                       sigma_bdt_MPa=round(float(env[k])))
    ax.plot(MU_BETA * (RHO_R - RHO_W) * G * z * 1e3 / 1e6, z, color=S.INK2, lw=0.5, ls=(0, (2, 1.5)), zorder=3)
    # observed base of seismicity (Q2 bins, below the seafloor) and the temperature it implies
    for seg, hatch, x0 in (("GP", None, 0.62), ("MFZ", "////", 0.62)):
        u = U[U.key.eq(seg)]
        if not len(u):
            continue
        lo, hi = float(u.D_bsf.min()), float(u.D_bsf.max())
        ax.axhspan(lo, hi, color="#000000", alpha=0.10 if seg == "GP" else 0.0, lw=0, zorder=1,
                   hatch=hatch)
        if hatch:
            ax.axhspan(lo, hi, facecolor="none", edgecolor="#9a9a9a", hatch=hatch, lw=0, zorder=1)
        t0, t1 = float(u.Tbase_HSC.min()), float(u.Tbase_HSC.max())
        S.text_halo(ax, xmax * 0.98, 0.5 * (lo + hi), f"D90, {'Gorda plate' if seg == 'GP' else 'Mendocino FZ'}"
                    f"\n{t0:,.0f}–{t1:,.0f} °C", ha="right", va="center", fs=S.FS["small"] - 0.5, zorder=8,
                    linespacing=1.0)
        facts[f"D90_{seg}_bsf"] = [round(lo, 1), round(hi, 1)]
        facts[f"T_{seg}"] = [round(t0), round(t1)]
    # 800 C depth at the two ages
    for age in AGES_YSE:
        z8 = float(C.z_iso(cfg, "HSC", 800.0, np.array([age]))[0])
        ax.plot([xmax * 0.94, xmax], [z8, z8], color=S.ISO_COL[800.0], lw=1.2, zorder=5, clip_on=False)
        S.text_halo(ax, xmax * 0.93, z8, f"800 °C, {age:g} Myr", ha="right", va="center", fs=S.FS["small"] - 0.5,
                    color=S.ISO_COL[800.0], zorder=8)
        facts[f"z800_{age:g}Myr_km"] = round(z8, 1)
    ax.set_xlim(0, xmax)
    ax.set_ylim(40, 0)
    ax.set_xlabel("differential stress (MPa)")
    ax.set_ylabel("depth below the seafloor (km)")
    S.clean(ax)
    return facts


def make(cfg):
    S.use()
    from paper_v2 import data as D
    ctx = D.context(cfg)
    Q, _ = C.q2(cfg)
    m = tensors(cfg)
    region = cfg["region"]
    W = S.COL2
    mw = 8.2
    mh = float(S.map_height(region, mw))
    left, bottom, top = 0.95, 1.05, 0.35
    H = bottom + mh + top
    fig = S.fig_cm(W, H)
    axA = S.axes_cm(fig, left, bottom, mw, mh)
    xr = left + mw + 1.35
    wr = W - xr - 0.2
    rs = 2.25
    yr0 = bottom + mh - rs - 0.45
    axB = S.axes_cm(fig, xr + 0.25, yr0, rs, rs, projection="polar")
    axC = S.axes_cm(fig, xr + wr - rs - 0.35, yr0, rs, rs, projection="polar")
    hD = yr0 - 1.6 - bottom
    axD = S.axes_cm(fig, xr, bottom, wr - 0.1, hD)

    # ---------------- a: map
    mp = S.MapAx(axA, region, ticks=(1.0, 1.0), labels="WS")
    ctx["relief"].draw(mp, px=1200)
    lon, lat, z = iso_map(cfg, region)
    Y = S.merc(lat)
    cs = axA.contour(lon, Y, z, levels=[10, 15, 20], colors="#3a3a3a", linewidths=0.5, zorder=1.5,
                     linestyles=[(0, (4, 1.5))])
    lab = axA.clabel(cs, fmt=lambda v: f"{v:.0f} km", fontsize=S.FS["small"], inline=True, inline_spacing=3)
    for t in lab:
        t.set_path_effects(S.halo(1.4))
        t.set_color("#1b1b1b")
    S.draw_coast(mp, ctx["coast"], ctx["borders"])
    S.draw_plates(mp, ctx["pb"], scale=0.8, zorder=7)
    L = 14.0
    for _, r in m.sort_values("Mw_t").iterrows():
        dx = L * np.sin(np.radians(r.SH)) / (C.KM * np.cos(np.radians(r.lat)))
        dy = L * np.cos(np.radians(r.SH)) / C.KM
        lw = 0.55 + 0.25 * max(r.Mw_t - 4, 0)
        st = STYLE_LS[r.style]
        S.cased(axA, [r.lon - dx, r.lon + dx], S.merc([r.lat - dy, r.lat + dy]), color=st["color"], lw=lw,
                casing=st["casing"] if r.style != "normal" else 0.9, zorder=9)
        if r.style == "normal":
            axA.plot([r.lon - dx, r.lon + dx], S.merc([r.lat - dy, r.lat + dy]), color="#1b1b1b", lw=lw + 0.9,
                     zorder=8.9, solid_capstyle="butt")
    nbb = 0
    try:
        from obspy.imaging.beachball import beach
        for _, r in m[m.Mw_t >= 5.5].sort_values("Mw_t").iterrows():
            w = 0.07 + 0.03 * (r.Mw_t - 5.5)
            bb = beach([r.mrr, r.mtt, r.mpp, r.mrt, r.mrp, r.mtp], xy=(r.lon, float(S.merc(r.lat))), width=w,
                       linewidth=0.35, facecolor="#1b1b1b", edgecolor=S.INK, zorder=12)
            axA.add_collection(bb)
            nbb += 1
    except Exception as ex:  # noqa: BLE001
        print("beach balls skipped:", ex)
    rate, az_pa = S.draw_plate_motion(mp, "PA", "NA", 39.95, -127.4, km_per_mm=1.2, label=False)
    S.text_halo(axA, -127.3, float(S.merc(39.92)), f"PA–NA {rate:.0f} mm yr$^{{-1}}$", ha="left", va="center",
                fs=S.FS["small"], zorder=26)
    _, az_jf = S.plate_velocity("JF", "NA", 42.5, -126.0)
    for sg, (lo_, la_) in {"GP": (-126.05, 41.95), "MFZ": (-127.25, 40.22), "GR": (-127.6, 42.35)}.items():
        S.text_halo(axA, lo_, float(S.merc(la_)), sg, ha="center", va="center", fs=S.FS["base"], fontweight="bold",
                    zorder=27)
    mp.scalebar(-128.3, 39.86, 50)
    mp.north(-123.85, 42.55)
    # legend under the map
    axLg = S.axes_cm(fig, left - 0.1, 0.05, mw + 0.2, 0.5)
    axLg.axis("off")
    cnt = m["style"].value_counts().to_dict()
    hs = []
    for sty in ("strike-slip", "oblique", "normal", "thrust"):
        n = cnt.get(sty, 0)
        if not n:
            continue
        st = STYLE_LS[sty]
        hs.append(Line2D([], [], color=st["color"], lw=1.3, label=f"SHmax, {sty} ({n})",
                         path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(
                             linewidth=2.4, foreground="#1b1b1b" if sty == "normal" else "white")]))
    hs.append(Line2D([], [], color="#3a3a3a", lw=0.5, ls=(0, (4, 1.5)), label="800 °C isotherm depth"))
    axLg.legend(handles=hs, loc="center left", frameon=False, ncol=len(hs), borderaxespad=0, columnspacing=0.9,
                handletextpad=0.3, handlelength=1.6)

    # ---------------- b, c: roses (normal faulting left out)
    mot = [("PA–NA", az_pa, "-"), ("JdF–NA", az_jf, (0, (2, 1.5)))]
    stats = {}
    for ax, sg, t in ((axB, "GP", "Gorda plate interior"), (axC, "MFZ", "Mendocino fault zone")):
        g = m[m.seg.eq(sg) & ~m["style"].eq("normal")]
        stats[sg] = rose(ax, g.SH.to_numpy(float), g["style"].to_numpy(), t, mot)
        stats[sg + "_n_normal_out"] = int((m.seg.eq(sg) & m["style"].eq("normal")).sum())

    # ---------------- d: strength
    U = C.q2_table(cfg, "units_main")
    U = U[U.grouping.eq("seg")]
    fy = panel_yse(axD, cfg, U)
    S.letter(axA, "a", dx=-0.85, dy=0.08)
    S.letter(axB, "b", dx=-0.65, dy=0.12)
    S.letter(axC, "c", dx=-0.55, dy=0.12)
    S.letter(axD, "d", dx=-1.1, dy=0.12)
    size = S.save(fig, cfg["out"], NAME)
    yrs = (int(m.time.dt.year.min()), int(m.time.dt.year.max())) if len(m) else (0, 0)
    gp, mf = stats["GP"], stats["MFZ"]
    k3, k5 = fy.get("3Myr_1e-15", {}), fy.get("5Myr_1e-14", {})
    tb = [v["T_bdt_C"] for k, v in fy.items() if isinstance(v, dict) and "T_bdt_C" in v]
    zb = [v["z_bdt_km"] for k, v in fy.items() if isinstance(v, dict) and "z_bdt_km" in v]
    title = ("The Gorda plate interior is compressed north–south and the Mendocino fault zone slips in right-lateral "
             "shear; earthquakes occur well below the depth where steady-state creep should relax the stress.")
    cap = (f"**{title}** "
           f"**a**, Plain relief with the depth of the half-space 800 °C isotherm below the seafloor (dashed contours) "
           f"and the {len(m)} ComCat moment tensors of {yrs[0]}–{yrs[1]} in GP, MFZ and GR (segment of the epicentre): "
           "bars, maximum horizontal stress direction SHmax from the P, B and T axes (Lund & Townend 2007, shape "
           "ratio 0.5), drawn by faulting style from the axis plunges (Frohlich 1992); longer-lived thicker bars for "
           f"larger Mw; beach balls, the {nbb} tensors with Mw ≥ 5.5 (compressional quadrants black). Arrow: "
           "Pacific–North America motion (MORVEL; DeMets et al. 2010). **b**, **c**, SHmax (axial, 15° bins, radial "
           "axis = number of tensors) in GP and MFZ without the normal-faulting tensors "
           f"({stats['GP_n_normal_out']} and {stats['MFZ_n_normal_out']} left out); black line and grey wedge: "
           f"axial mean and its 95% bootstrap interval (GP {gp[0]:.0f}°, {gp[0] + gp[2]:.0f}–{gp[0] + gp[3]:.0f}°; "
           f"MFZ {mf[0]:.0f}°, {mf[0] + mf[2]:.0f}–{mf[0] + mf[3]:.0f}°); lines: Pacific–North America (solid) and "
           "Juan de Fuca–North America (dashed; MORVEL has no separate Gorda plate). **d**, Strength of half-space "
           "lithosphere 3 Myr (grey) and 5 Myr (black) old: frictional sliding on strike-slip faults (Byerlee "
           f"friction, β = {MU_BETA:g}, hydrostatic pore pressure; dashed) and dry-olivine dislocation creep (Hirth "
           "& Kohlstedt 2003; activation volume neglected) at assumed strain rates of 10⁻¹⁵ s⁻¹ (thin) and "
           f"10⁻¹⁴ s⁻¹ (thick). The brittle–ductile transition (open circles) lies at {min(zb):.0f}–{max(zb):.0f} km "
           f"and {min(tb):,.0f}–{max(tb):,.0f} °C; the base of seismicity (shaded: Gorda plate interior; hatched: "
           f"Mendocino fault zone, where the independent depth test is marginal; D90 of the 0.5° bins) lies at "
           f"{fy['T_GP'][0]:,}–{fy['T_GP'][1]:,} °C and "
           f"{fy['T_MFZ'][0]:,}–{fy['T_MFZ'][1]:,} °C under the same geotherm. Low-temperature plasticity, not "
           "included, would weaken the creep branch further.")
    return [dict(name=NAME, title="Fig. 5 · Stress and strength", files=[f"{NAME}.pdf", f"{NAME}.png"],
                 size_cm=size, caption=cap, status="complete", gate_inputs=[],
                 inputs=["focal (ComCat moment tensors)", "age_grid", "plate_axes", "units_main (Q2)",
                         "Q2 code (blob)"],
                 facts=dict(n=len(m), styles=cnt, years=yrs, beachballs=nbb, pa_na_az=round(az_pa, 1),
                            jf_na_az=round(az_jf, 1),
                            shmax={k: [round(float(x), 1) for x in v] for k, v in stats.items()
                                   if isinstance(v, tuple)},
                            yse=fy, yse_params=dict(beta=MU_BETA, rho_r=RHO_R, rho_w=RHO_W, HK03=HK03, rates=RATES,
                                                    ages=AGES_YSE)))]
