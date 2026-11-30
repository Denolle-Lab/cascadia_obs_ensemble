"""Fig. 4 (Gorda storyline, single column): base of seismicity against plate age for every offshore unit, with the
conductive isotherms of the half-space (a) and GDH1 plate (b) models.

Units: Q2 main configuration (units_main.csv, science/q2-depth-limit): segment x 0.5 deg bin with >= 20 depth-reliable
events, oceanic and transform thermal types (slab units are not on an age axis). y: D90 below the seafloor with the
95 % interval of the draws. x: plate age at the unit (Seton et al. 2020); transform units at the single-side age whose
600 C isotherm lies at the depth of the mean of the two geotherms (Q2's equivalent age, per cooling model). Grey dots:
the depth-reliable events of the same segments (age at the epicentre; transform events at their equivalent age).

A published machine-readable global compilation of oceanic intraplate earthquake depths against plate age was
searched for on 2026-11-30 (EarthRef ERR/35166, Wiens & Stein 1983: abstract only; Craig, Copley & Jackson 2014 GJI
outer-rise tables: not found as a data file). None found, so the panels show the isotherm curves only and the caption
cites the 700-800 C bound of Wiens & Stein (1983) and Chen & Molnar (1983) in words.
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "fig4_age_depth"
TYPES = {"ridge": "ridge", "transform": "transform", "intraplate": "intraplate", "triple junction": "triple junction"}
AGES = np.geomspace(0.01, 40, 400)


def unit_table(cfg):
    Q, _ = C.q2(cfg)
    U = C.q2_table(cfg, "units_main")
    U = U[U.grouping.eq("seg") & U.ttype.isin(["oceanic", "transform"]) & U.key.isin(list(Q.OFFSHORE))].copy()
    U["type"] = U.key.map(Q.OFFSHORE)
    return U


def x_age(cfg, mod, df, age_col="age", ttype_col="ttype"):
    x = df[age_col].to_numpy(float).copy()
    tr = (df[ttype_col].to_numpy() == "transform") & np.isfinite(df.age_young.to_numpy(float)) & \
        np.isfinite(df.age_old.to_numpy(float))
    if tr.any():
        x[tr] = C.equiv_age(cfg, mod, df.age_young.to_numpy(float)[tr], df.age_old.to_numpy(float)[tr])
    return x


def panel(ax, cfg, mod, U, Ev, show_legend):
    # events
    for T, lw in ((350.0, 0.6), (600.0, 1.0), (800.0, 1.2)):
        z = C.z_iso(cfg, mod, T, AGES)
        col = S.ISO_COL[T]
        S.cased(ax, AGES, z, color=col, lw=lw, ls=S.ISO_LS[mod], casing=0.7, zorder=3)
        k = np.searchsorted(AGES, 22.0)
        S.text_halo(ax, AGES[k], z[k] - 0.6, f"{T:.0f} °C", ha="center", va="bottom", color=col, fs=S.FS["small"],
                    zorder=12, fontweight="bold")
    xe = x_age(cfg, mod, Ev, ttype_col="ttype_seg")
    ax.scatter(xe, Ev.bsf, s=0.6, c="#b4b4b4", edgecolors="none", alpha=0.6, zorder=1, rasterized=True)
    xu = x_age(cfg, mod, U)
    for ty in ("ridge", "transform", "intraplate", "triple junction"):
        g = U.type.eq(ty).to_numpy()
        if not g.any():
            continue
        col, mk = S.TYPE_COL[ty], S.TYPE_MK[ty]
        hi = U.key.isin(C.GP_MFZ).to_numpy()
        for sel, ms, mec, mew, z in ((g & ~hi, 3.4, "white", 0.4, 5), (g & hi, 4.6, S.INK, 0.7, 6)):
            if not sel.any():
                continue
            ax.vlines(xu[sel], U.Dbsf_lo95.to_numpy()[sel], U.Dbsf_hi95.to_numpy()[sel], color=col, lw=0.7,
                      zorder=z - 0.5)
            ax.plot(xu[sel], U.D_bsf.to_numpy()[sel], mk, ls="", ms=ms * S.TYPE_MS[mk], mfc=col, mec=mec, mew=mew,
                    zorder=z)
    # labels: GP at its deepest unit (left of it), MFZ right of its old-side units
    sel = U.key.eq("GP").to_numpy()
    if sel.any():
        i = np.where(sel)[0][np.argmax(U.D_bsf.to_numpy()[sel])]
        S.text_halo(ax, xu[i] / 1.18, U.D_bsf.to_numpy()[i], "GP", ha="right", va="center", fs=S.FS["small"],
                    fontweight="bold", zorder=12)
    sel = U.key.eq("MFZ").to_numpy()
    if sel.any():
        i = np.where(sel)[0][np.argmax(xu[sel])]
        S.text_halo(ax, xu[i] * 1.2, U.D_bsf.to_numpy()[i] + 0.5, "MFZ", ha="left", va="center", fs=S.FS["small"],
                    fontweight="bold", zorder=12)
    ax.set_xscale("log")
    ax.set_xlim(0.02, 40)
    ax.set_ylim(40, 0)
    ax.set_xticks([0.1, 1, 10])
    ax.set_xticklabels(["0.1", "1", "10"])
    ax.set_ylabel("depth below the seafloor (km)")
    S.clean(ax)
    ax.text(0.98, 0.98, "half-space cooling" if mod == "HSC" else "GDH1 plate model",
            transform=ax.transAxes, ha="right", va="top", fontsize=S.FS["base"], fontweight="bold")
    if show_legend:
        hs = [Line2D([], [], ls="", marker=S.TYPE_MK[t], ms=3.4 * S.TYPE_MS[S.TYPE_MK[t]], mfc=S.TYPE_COL[t],
                     mec="white", mew=0.4, label=f"D90, {t}") for t in ("ridge", "transform", "intraplate",
                                                                       "triple junction")]
        hs += [Line2D([], [], ls="", marker="o", ms=4.0, mfc="white", mec=S.INK, mew=0.7, label="GP, MFZ units"),
               Line2D([], [], ls="", marker="o", ms=1.6, mfc="#b4b4b4", mec="none", label="depth-reliable events")]
        ax.legend(handles=hs, loc="lower left", frameon=False, ncol=3, borderaxespad=0.0, columnspacing=0.7,
                  handletextpad=0.2, bbox_to_anchor=(0.0, 1.03))


def make(cfg):
    S.use()
    Q, _ = C.q2(cfg)
    U = unit_table(cfg)
    Ev = C.events_E(cfg)
    Ev = Ev[Ev.seg.isin(list(Q.OFFSHORE)) & Ev.ttype_seg.isin(["oceanic", "transform"]) & Ev.frame.eq("oceanic")]
    W = S.COL1
    left, right, top, gap, bottom = 1.05, 0.2, 0.75, 0.35, 0.85
    w = W - left - right
    h = 5.0
    H = top + h + gap + h + bottom
    fig = S.fig_cm(W, H)
    axA = S.axes_cm(fig, left, bottom + h + gap, w, h)
    axB = S.axes_cm(fig, left, bottom, w, h)
    panel(axA, cfg, "HSC", U, Ev, True)
    panel(axB, cfg, "GDH1", U, Ev, False)
    axA.tick_params(labelbottom=False)
    axB.set_xlabel("plate age (Myr)")
    S.letter(axA, "a", dx=-0.95, dy=0.5)
    S.letter(axB, "b", dx=-0.95, dy=0.08)
    size = S.save(fig, cfg["out"], NAME)
    n_by = U.groupby("type").size().to_dict()
    gp, mfz = U[U.key.eq("GP")], U[U.key.eq("MFZ")]
    cap = ("**The base of seismicity lies below the 600–800 °C isotherms across the young offshore plates.** "
           f"D90 below the seafloor of each unit (segment × 0.5° bin with ≥ 20 depth-reliable events; "
           + ", ".join(f"{n} {t}" for t, n in n_by.items()) +
           " units) against plate age (Seton et al. 2020), with the 350, 600 and 800 °C isotherms of **a**, "
           "half-space cooling (1,350 °C, κ = 10⁻⁶ m² s⁻¹) and **b**, the GDH1 plate model (95 km, 1,450 °C, "
           "κ = 8.04 × 10⁻⁷ m² s⁻¹). Bars: 95% of 1,000 draws (bootstrap with location Monte Carlo). Transform units "
           "(and their events) are placed at the single-side age whose 600 °C isotherm lies at the depth of the mean "
           "of the two geotherms 20 km either side of the trace. Outlined symbols: the Gorda plate interior "
           f"(GP, {len(gp)} units, {int(gp.n.sum())} events) and the Mendocino fault zone (MFZ, {len(mfz)} units, "
           f"{int(mfz.n.sum())} events). Grey: depth-reliable events of the same segments. Oceanic intraplate "
           "earthquakes worldwide are bounded by about the 700–800 °C isotherm (Wiens & Stein 1983; Chen & Molnar "
           "1983); no machine-readable global compilation was found to plot here (searched 2026-11-30). "
           "Same units and draws as the Q2 analysis.")
    return [dict(name=NAME, title="Fig. 4 · Base of seismicity against plate age", files=[f"{NAME}.pdf", f"{NAME}.png"],
                 size_cm=size, caption=cap, status="complete", gate_inputs=[],
                 inputs=["units_main (Q2)", "q2_events", "q2_common / q2_analysis (blob)"],
                 facts=dict(units=n_by, GP=gp[["lon", "lat", "n", "D_bsf", "age"]].round(2).to_dict("records"),
                            MFZ=mfz[["lon", "lat", "n", "D_bsf", "age_young", "age_old"]].round(2).to_dict("records"),
                            literature_search="no machine-readable global oceanic intraplate depth-age compilation "
                                              "found 2026-11-30 (EarthRef ERR/35166 Wiens & Stein 1983 abstract only; "
                                              "Craig et al. 2014 GJI outer-rise tables not found as data)"))]
