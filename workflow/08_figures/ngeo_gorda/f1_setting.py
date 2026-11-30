"""Fig. 1 (Nature Geoscience, Gorda storyline): the setting of a young plate that breaks deep.

a  Plate age (Seton et al. 2020) over GMRT relief, plate boundaries v2 (D-B117), tier A-C seismicity of catalog v6.1
   (Gorda plate interior GP and Mendocino fault zone MFZ dark, other segments grey), ocean-bottom and land stations,
   ComCat M >= 5 earthquakes 2009-2015, NNR-MORVEL56 relative plate motions, locator inset
b  Depth of each depth-reliable event (Q2 set E) of the oceanic segments relative to the 800 C isotherm of the
   half-space model at its epicentre (Q2's per-event isotherm, two-sided geotherm on the Mendocino transform):
   positive = below the isotherm. Outcome-independent (our depths; the gate test checks them, Fig. 3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, PowerNorm
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "fig1_setting"
OCEANIC = ["GR", "GP", "MFZ", "BL"]           # oceanic-frame segments drawn in b (Q2 ttype_seg oceanic / transform)
LABELS = {"GP": (-126.05, 41.95), "MFZ": (-127.25, 40.12), "GR": (-127.55, 42.35), "MTJ": (-124.75, 39.98),
          "GS": (-123.95, 41.55), "BL": (-127.95, 43.02)}
SEG_COL = {"GP": S.INK, "MFZ": S.INK}


def age_image(cfg, ctx, region, px=1400, alpha=0.5):
    """Relief image with the plate age (batlow) blended over the sea floor where the age grid is defined."""
    rgb, ext = ctx["relief"].rgb(region, px=px)
    ny, nx = rgb.shape[:2]
    W, E, Sth, N = region
    x = np.linspace(W, E, nx)
    lat = S.imerc(np.linspace(S.merc(Sth), S.merc(N), ny))
    LO, LA = np.meshgrid(x, lat)
    age = C.AgeGrid(cfg)(LO.ravel(), LA.ravel()).reshape(LO.shape)
    cm = S.scm.scm_cmap("batlow", lo=0.30, hi=1.0)
    norm = PowerNorm(0.5, 0, 30)
    col = cm(norm(np.nan_to_num(age, nan=0.0)))[..., :3]
    lum = rgb.mean(axis=2, keepdims=True)
    shade = lum / np.percentile(lum, 70)
    blend = np.clip((1 - alpha) * rgb + alpha * col * np.clip(shade, 0.75, 1.15), 0, 1)
    ok = np.isfinite(age)[..., None]
    img = np.where(ok, blend, rgb)
    return img, ext, x, lat, age, cm, norm


def base_map(ax, cfg, ctx, region, labels="WS"):
    m = S.MapAx(ax, region, ticks=(1.0, 1.0), labels=labels)
    return m


def draw_context(m, ctx):
    S.draw_coast(m, ctx["coast"], ctx["borders"])
    S.draw_plates(m, ctx["pb"], scale=0.85, zorder=7)


def panel_a(fig, ax, cfg, ctx, region):
    m = base_map(ax, cfg, ctx, region)
    img, ext, x, lat, age, cm, norm = age_image(cfg, ctx, region)
    ax.imshow(img, extent=ext, origin="lower", interpolation="bilinear", zorder=0.2, aspect="auto", rasterized=True)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    # isochrons
    Y = S.merc(lat)
    cs = ax.contour(x, Y, np.where(np.isfinite(age), age, np.nan), levels=[2, 4, 6, 8, 10, 15, 20, 25],
                    colors="white", linewidths=0.35, alpha=0.8, zorder=1)
    draw_context(m, ctx)
    E = C.events_abc(cfg)
    W, Ea, Sth, N = region
    E = E[E.lon.between(W, Ea) & E.lat.between(Sth, N)].sort_values("M", na_position="first")
    oth = E[~E.seg.isin(C.GP_MFZ)]
    gm = E[E.seg.isin(C.GP_MFZ)]
    m.scatter(oth.lon, oth.lat, s=S.msize(oth.M, 0.7), c="#9a9a9a", edgecolors="none", alpha=0.55, zorder=3,
              rasterized=True)
    m.scatter(gm.lon, gm.lat, s=S.msize(gm.M, 0.7), c=S.INK, edgecolors="none", alpha=0.75, zorder=4,
              rasterized=True)
    # stations used by the catalog
    st = C.stations(cfg)
    st = st[st.used & st.lon.between(W, Ea) & st.lat.between(Sth, N)]
    g = st.groupby(["network", "station"]).agg(sea=("sea", "first"), lat=("lat", "first"),
                                              lon=("lon", "first")).reset_index()
    sea, land = g[g.sea], g[~g.sea]
    m.scatter(land.lon, land.lat, s=7, marker="^", facecolors="white", edgecolors="#3a3a3a", linewidths=0.35,
              zorder=9)
    m.scatter(sea.lon, sea.lat, s=9, marker="v", facecolors="white", edgecolors=S.INK, linewidths=0.45, zorder=9)
    # ComCat M >= 5 (2009-09 to 2015-10) of the gate's fixed list
    ms = C.mainshocks(cfg)
    nms = 0
    if ms is not None:
        ms = ms[ms.longitude.between(W, Ea) & ms.latitude.between(Sth, N)].sort_values("mag")
        m.scatter(ms.longitude, ms.latitude, s=S.msize(ms.mag, 0.7) * 1.1, marker="*", c=S.ACCENT,
                  edgecolors="white", linewidths=0.35, zorder=11)
        nms = len(ms)
        for _, r in ms[ms.mag >= 6.4].iterrows():
            S.text_halo(ax, r.longitude + 0.07, float(S.merc(r.latitude)) + 0.05,
                        f"M{r.mag:.1f} {r.time:%Y}", ha="left", va="bottom", zorder=12, fs=S.FS["small"])
    # plate motions (NNR-MORVEL56; MORVEL has no separate Gorda plate: JdF-NA drawn on the Juan de Fuca plate)
    for mov, fix, la, lo, lab, dx, dy in (("PA", "NA", 39.98, -126.6, "PA–NA", 0.12, 0.0),
                                          ("JF", "NA", 42.75, -125.9, "JdF–NA", 0.10, 0.0)):
        rate, az = S.draw_plate_motion(m, mov, fix, la, lo, km_per_mm=1.6, label=False)
        S.text_halo(ax, lo + dx, float(S.merc(la)) + dy, f"{lab}\n{rate:.0f} mm yr$^{{-1}}$", ha="left",
                    va="center", zorder=26, fs=S.FS["small"], linespacing=1.0)
    for sg, (lo, la) in LABELS.items():
        S.text_halo(ax, lo, float(S.merc(la)), sg, ha="center", va="center", fs=S.FS["base"], zorder=27,
                    fontweight="bold")
    S.text_halo(ax, -124.1, float(S.merc(42.6)), "North\nAmerica", ha="center", va="center", fs=S.FS["small"],
                color=S.INK2, zorder=27, style="italic")
    S.text_halo(ax, -127.75, float(S.merc(40.17)), "Pacific", ha="center", va="center", fs=S.FS["small"],
                color=S.INK2, zorder=27, style="italic")
    m.scalebar(-128.3, 39.86, 50)
    m.north(-128.22, 42.5)
    # colour bar (plate age), below the map
    W_, H_ = fig.get_size_inches() / S.CM
    b = ax.get_position()
    cax = fig.add_axes([b.x0 + 0.5 / W_, b.y0 - 1.02 / H_, 5.0 / W_, 0.1 / H_])
    from matplotlib.cm import ScalarMappable
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal", ticks=[0, 1, 2, 5, 10, 20, 30])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(length=1.5, pad=1, labelsize=S.FS["small"])
    cax.set_title("plate age (Myr)", fontsize=S.FS["small"], pad=1.5)
    cax.patch.set_alpha(0)
    return dict(n_events=len(E), n_gp_mfz=len(gm), n_sea=len(sea), n_land=len(land), n_mainshocks=nms)


def inset_locator(fig, ax_parent, cfg, ctx, region, w_cm=1.35):
    W_, H_ = fig.get_size_inches() / S.CM
    b = ax_parent.get_position()
    big = [-132.0, -116.5, 33.5, 50.0]
    h_cm = float(S.map_height(big, w_cm))
    ax = fig.add_axes([b.x1 - (w_cm + 0.06) / W_, b.y1 - (h_cm + 0.06) / H_, w_cm / W_, h_cm / H_])
    m = S.MapAx(ax, big, ticks=(100, 100), labels="")
    ax.set_facecolor(S.WATER)
    ax.tick_params(length=0)
    coast = S.gmt_lines(cfg["cache"], "coast_h", "-Dh -W")
    m.lines(coast, colors="#6a6a6a", linewidths=0.3)
    W, E, Sth, N = region
    m.plot([W, E, E, W, W], [Sth, Sth, N, N, Sth], color=S.ACCENT, lw=0.8, zorder=5)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
    ax.set_zorder(30)
    return ax


def panel_b(fig, ax, cfg, ctx, region):
    m = base_map(ax, cfg, ctx, region, labels="ES")
    ctx["relief"].draw(m, px=1400)
    draw_context(m, ctx)
    Ev = C.events_E(cfg)
    W, Ea, Sth, N = region
    e = Ev[Ev.seg.isin(OCEANIC) & Ev.lon.between(W, Ea) & Ev.lat.between(Sth, N) &
           np.isfinite(Ev.HSC_800_seg)].copy()
    e["dz"] = e.depth - e.HSC_800_seg
    e = e.sort_values("dz")
    cm = S.scm.scm_cmap("vik")
    bounds = np.arange(-15, 15.1, 3.0)
    norm = BoundaryNorm(bounds, cm.N, extend="both")
    sc = m.scatter(e.lon, e.lat, s=S.msize(e.M, 0.9) + 1.2, c=e.dz, cmap=cm, norm=norm, edgecolors=S.INK,
                   linewidths=0.12, zorder=8, rasterized=True)
    for sg in ("GR", "GP", "MFZ"):
        lo, la = LABELS[sg]
        S.text_halo(ax, lo, float(S.merc(la)), sg, ha="center", va="center", fs=S.FS["base"], zorder=27,
                    fontweight="bold")
    m.scalebar(-128.3, 39.86, 50)
    m.north(-128.22, 42.5)
    W_, H_ = fig.get_size_inches() / S.CM
    b = ax.get_position()
    cax = fig.add_axes([b.x0 + 0.5 / W_, b.y0 - 1.02 / H_, 5.0 / W_, 0.1 / H_])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[-15, -9, -3, 0, 3, 9, 15], extend="both",
                      extendfrac=0.06)
    cb.outline.set_linewidth(0.4)
    cax.tick_params(length=1.5, pad=1, labelsize=S.FS["small"])
    cax.set_title("event depth minus 800 °C isotherm depth (km; positive = below)", fontsize=S.FS["small"],
                  pad=1.5)
    # counts per segment (from the drawn events)
    facts = {}
    for sg in ("GP", "MFZ", "GR", "BL"):
        g = e[e.seg.eq(sg)]
        if len(g):
            facts[sg] = dict(n=int(len(g)), share_below_800=round(float((g.dz > 0).mean()), 3),
                             median_dz=round(float(g.dz.median()), 2))
    lines = [f"{sg}: {facts[sg]['share_below_800'] * 100:.0f}% of {facts[sg]['n']} below" for sg in ("GP", "MFZ")
             if sg in facts]
    S.text_halo(ax, 0.985, 0.015, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom",
                fs=S.FS["small"], zorder=30, linespacing=1.15)
    return dict(n=int(len(e)), by_seg=facts)


def legend_row(fig, x_cm, y_cm, w_cm):
    ax = S.axes_cm(fig, x_cm, y_cm, w_cm, 0.35)
    ax.axis("off")
    hs = [Line2D([], [], ls="", marker="o", ms=2.6, mfc=S.INK, mec="none", label="GP and MFZ events"),
          Line2D([], [], ls="", marker="o", ms=2.6, mfc="#9a9a9a", mec="none", label="other events (tier A–C)"),
          Line2D([], [], ls="", marker="v", ms=3.4, mfc="white", mec=S.INK, mew=0.45, label="ocean-bottom station"),
          Line2D([], [], ls="", marker="^", ms=3.0, mfc="white", mec="#3a3a3a", mew=0.35, label="land station"),
          Line2D([], [], ls="", marker="*", ms=5.0, mfc=S.ACCENT, mec="white", mew=0.3, label="M ≥ 5, 2009–2015"),
          Line2D([], [], color=S.INK, lw=1.0, label="plate boundary"),
          Line2D([], [], color="white", lw=0.6, label="isochron (Myr)")]
    leg = ax.legend(handles=hs, loc="center left", ncol=len(hs), frameon=True, handletextpad=0.3,
                    columnspacing=0.9, borderaxespad=0, bbox_to_anchor=(0.0, 0.5))
    leg.get_frame().set_facecolor("#8a8a8a")
    leg.get_frame().set_alpha(0.0)
    leg.legend_handles[-1].set_color("#cfcfcf")
    return ax


def make(cfg):
    S.use()
    from paper_v2 import data as D
    ctx = D.context(cfg)
    region = cfg["region"]
    W = S.COL2
    mw = 8.2
    mh = float(S.map_height(region, mw))
    left, gap, bottom, top = 0.95, 0.15, 1.72, 0.3
    H = bottom + mh + top
    fig = S.fig_cm(W, H)
    axA = S.axes_cm(fig, left, bottom, mw, mh)
    axB = S.axes_cm(fig, left + mw + gap, bottom, mw, mh)
    fa = panel_a(fig, axA, cfg, ctx, region)
    inset_locator(fig, axA, cfg, ctx, region)
    fb = panel_b(fig, axB, cfg, ctx, region)
    legend_row(fig, left - 0.1, 0.05, W - left)
    S.letter(axA, "a", dx=-0.85, dy=0.08)
    S.letter(axB, "b", dx=-0.02, dy=0.08)
    size = S.save(fig, cfg["out"], NAME)
    by = fb["by_seg"]
    cap = ("**A young plate that breaks deep: setting.** "
           f"**a**, Plate age (Seton et al. 2020; white isochrons at 2, 4, 6, 8, 10, 15, 20 and 25 Myr) over GMRT "
           f"relief, with the plate boundaries adopted for this study (ridges and transforms refitted to the "
           f"bathymetry and the relocated seismicity; subduction trace from PB2002, teeth on the upper plate). Dots: "
           f"{fa['n_events']:,} tier A–C earthquakes of catalog {cfg['label']} in the map (2010–2016), black in the "
           f"Gorda plate interior (GP) and the Mendocino fault zone (MFZ) ({fa['n_gp_mfz']:,} events), grey "
           f"elsewhere; symbol area scales with magnitude. Inverted triangles: {fa['n_sea']} ocean-bottom stations; "
           f"triangles: {fa['n_land']} land stations that contributed picks. Stars: the {fa['n_mainshocks']} ComCat "
           f"M ≥ 5 earthquakes of September 2009 to October 2015 in the map. Arrows: NNR-MORVEL56 relative plate "
           f"motions (MORVEL has no separate Gorda plate). Inset: location. "
           f"**b**, Depth of each depth-reliable earthquake (tiers A–B, depth uncertainty ≤ 3 km, nearest-station and "
           f"flag criteria of the Q2 analysis; {fb['n']:,} events in GR, GP, MFZ and BL in the map) relative to the "
           f"800 °C isotherm of a half-space cooling model (mantle temperature 1,350 °C, κ = 10⁻⁶ m² s⁻¹) at its "
           f"epicentre; on the Mendocino transform the isotherm of the mean of the two geotherms 20 km either side of "
           f"the trace. Red: below the isotherm. "
           + (f"In GP {by['GP']['share_below_800'] * 100:.0f}% of {by['GP']['n']} and in MFZ "
              f"{by['MFZ']['share_below_800'] * 100:.0f}% of {by['MFZ']['n']} events lie below it. "
              if "GP" in by and "MFZ" in by else "")
           + "Segment codes: GR Gorda Ridge, GP Gorda plate interior, MFZ Mendocino fault zone, MTJ Mendocino triple "
             "junction, GS Gorda slab, BL Blanco transform.")
    return [dict(name=NAME, title="Fig. 1 · Setting", files=[f"{NAME}.pdf", f"{NAME}.png"], size_cm=size,
                 caption=cap, status="complete", gate_inputs=[],
                 inputs=["events_segments", "q2_events", "age_grid", "stations", "plate_axes", "pb2002",
                         "mainshocks", "cache (GMRT, coast)"], facts=dict(a=fa, b=fb))]
