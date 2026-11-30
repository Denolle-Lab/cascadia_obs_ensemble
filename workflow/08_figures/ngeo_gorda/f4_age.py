"""Fig. 4 (Gorda storyline, single column): the base of seismicity against plate age, and the temperature it implies.

a  D90 below the seafloor of every Q2 oceanic and transform unit with plate age >= 0.3 Myr (where conductive cooling is
   meaningful; younger ridge-axis units are in Extended Data Fig. 7, shown in full), with the 350, 600 and 800 C
   isotherms of half-space cooling (solid; 95 % band of the 800 C isotherm over Q2's thermal draws) and the GDH1 plate
   (dashed). Transform units at Q2's equivalent single-side age (half-space). Gorda plate interior (GP) and Mendocino
   fault zone (MFZ) filled black; the Blanco transform (BL), located with the same catalog and method, outlined as the
   reference; published depth ranges in green (literature_depth_age.csv, every value with its source).
b  Temperature at D90 of the same units (Q2 units_main Tbase_HSC, half-space, with its 95 % interval), against the
   same age axis; lines at 600 and 800 C and the half-space mantle temperature.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "fig4_age_depth"
HERE = Path(__file__).resolve().parent
AGE_MIN = 0.3
XL = (0.3, 40)
AGES = np.geomspace(0.25, 45, 300)
SEG_STYLE = {"GP": dict(mk="o", mfc=S.INK, mec=S.INK, ms=4.2), "MFZ": dict(mk="s", mfc=S.INK, mec=S.INK, ms=3.8),
             "BL": dict(mk="s", mfc="white", mec="#4d4d4d", ms=3.6), "MTJ": dict(mk="^", mfc="#9a9a9a",
                                                                                 mec="#9a9a9a", ms=3.8)}
OTHER = dict(mk="o", mfc="#bdbdbd", mec="#bdbdbd", ms=3.0)
SEG_NAME = {"GP": "Gorda plate interior", "MFZ": "Mendocino fault zone", "BL": "Blanco transform",
            "MTJ": "Mendocino triple junction"}


def unit_table(cfg):
    Q, _ = C.q2(cfg)
    U = C.q2_table(cfg, "units_main")
    U = U[U.grouping.eq("seg") & U.ttype.isin(["oceanic", "transform"]) & U.key.isin(list(Q.OFFSHORE))].copy()
    return U


def x_age(cfg, df, ttype_col="ttype", mod="HSC"):
    x = df["age"].to_numpy(float).copy()
    tr = (df[ttype_col].to_numpy() == "transform") & np.isfinite(df.age_young.to_numpy(float)) & \
        np.isfinite(df.age_old.to_numpy(float))
    if tr.any():
        x[tr] = C.equiv_age(cfg, mod, df.age_young.to_numpy(float)[tr], df.age_old.to_numpy(float)[tr])
    return x


def literature(cfg, xu, U, Ev_gp_age):
    lit = pd.read_csv(HERE / "literature_depth_age.csv")
    out = []
    bl = xu[U.key.eq("BL").to_numpy()]
    for r in lit.itertuples():
        if r.key.startswith("choy"):
            x0, x1 = np.nanpercentile(Ev_gp_age, [10, 90])
        else:
            x0, x1 = np.nanmin(bl), np.nanmax(bl)
        out.append(dict(key=r.key, x0=float(x0), x1=float(x1), lo=float(r.depth_lo_km), hi=float(r.depth_hi_km),
                        label=r.source.split(" (")[0].replace(", Nabelek & Braunmiller", " et al.")
                        .replace(", Lange & Grevemeyer", " et al.") + " " + r.source.split("(")[1][:4],
                        source=r.source, doi=r.doi))
    return out


def make(cfg):
    S.use()
    Q, _ = C.q2(cfg)
    U = unit_table(cfg)
    xu = x_age(cfg, U)
    keep = xu >= AGE_MIN
    U, xu = U[keep].copy(), xu[keep]
    Ev = C.events_E(cfg)
    Ev = Ev[Ev.seg.isin(list(Q.OFFSHORE)) & Ev.ttype_seg.isin(["oceanic", "transform"]) & Ev.frame.eq("oceanic")]
    xe = x_age(cfg, Ev, ttype_col="ttype_seg")
    gate = C.Gate(cfg)
    words = C.verdict_words(gate)
    W = S.COL1
    left, right, top, gap, bottom = 1.15, 0.2, 1.05, 0.3, 0.85
    w = W - left - right
    ha, hb = 6.0, 3.0
    H = top + ha + gap + hb + bottom
    fig = S.fig_cm(W, H)
    axA = S.axes_cm(fig, left, bottom + hb + gap, w, ha)
    axB = S.axes_cm(fig, left, bottom, w, hb, sharex=axA)
    # ---------------- a
    lo, hi = C.iso_band(cfg, "HSC", 800.0, AGES, K=500)
    axA.fill_between(AGES, lo, hi, color=S.ISO_COL[800.0], alpha=0.16, lw=0, zorder=1)
    for mod in ("HSC", "GDH1"):
        for T, lw in ((350.0, 0.6), (600.0, 0.9), (800.0, 1.1)):
            z = C.z_iso(cfg, mod, T, AGES)
            S.cased(axA, AGES, z, color=S.ISO_COL[T], lw=lw if mod == "HSC" else lw * 0.8, ls=S.ISO_LS[mod],
                    casing=0.6, zorder=3)
            if mod == "HSC":
                k = np.searchsorted(AGES, 26.0)
                S.text_halo(axA, AGES[k], z[k] - 0.5, f"{T:.0f} °C", ha="center", va="bottom", color=S.ISO_COL[T],
                            fs=S.FS["small"], zorder=12, fontweight="bold")
    ok = xe >= AGE_MIN * 0.9
    axA.scatter(xe[ok], Ev.bsf.to_numpy()[ok], s=0.5, c="#c4c4c4", edgecolors="none", alpha=0.6, zorder=1.5,
                rasterized=True)
    lit = literature(cfg, xu, U, Ev[Ev.seg.eq("GP")].age.to_numpy(float))
    for j, L in enumerate(lit):
        xm = np.sqrt(L["x0"] * L["x1"]) * (1.0 + 0.12 * (j - 1))
        axA.fill_between([L["x0"], L["x1"]], L["lo"], L["hi"], color=S.SRC_COL["lit"], alpha=0.10, lw=0, zorder=2)
        axA.plot([xm, xm], [L["lo"], L["hi"]], color=S.SRC_COL["lit"], lw=1.6, solid_capstyle="butt", zorder=2.5)
    # Choy & McGarr label left of its bar, Blanco labels left of theirs
    for L in lit:
        xl = L["x0"] / 1.06
        yl = L["hi"] - 0.3 if L["key"].startswith("choy") else (L["lo"] - 0.3 if L["key"].startswith("ren")
                                                                  else L["hi"] + 0.4)
        S.text_halo(axA, xl, yl, L["label"], ha="right", va="bottom" if L["key"].startswith("ren") else "top",
                    fs=S.FS["small"] - 0.5, color=S.SRC_COL["lit"], zorder=12)
    segs = U.key.to_numpy()
    for key in ["other", "MTJ", "BL", "MFZ", "GP"]:
        sel = (~np.isin(segs, list(SEG_STYLE))) if key == "other" else (segs == key)
        if not sel.any():
            continue
        st = OTHER if key == "other" else SEG_STYLE[key]
        axA.vlines(xu[sel], U.Dbsf_lo95.to_numpy()[sel], U.Dbsf_hi95.to_numpy()[sel], color=st["mec"], lw=0.7,
                   zorder=5)
        axA.plot(xu[sel], U.D_bsf.to_numpy()[sel], st["mk"], ls="", ms=st["ms"], mfc=st["mfc"], mec=st["mec"],
                 mew=0.8, zorder=6)
    lab_at = {"GP": (0.82, 0.0, "right", "center"), "MFZ": (1.15, 0.0, "left", "center"),
              "BL": (0.85, 0.0, "right", "center"), "MTJ": (1.12, 0.0, "left", "center")}
    for key, (fx, dy, ha_, va_) in lab_at.items():
        sel = segs == key
        if not sel.any():
            continue
        i = np.where(sel)[0][np.argmax(U.D_bsf.to_numpy()[sel])] if key != "BL" else \
            np.where(sel)[0][np.argmin(xu[sel])]
        xx = (xu[sel].min() if fx < 1 else xu[sel].max()) * fx
        res = words.get(key) if key in ("GP", "MFZ") else None
        txt = key + ("\n(reference)" if key == "BL" else "") + (f"\ntest: {res}" if res else "")
        S.text_halo(axA, xx, U.D_bsf.to_numpy()[i] + dy, txt, ha=ha_, va=va_, fs=S.FS["small"], fontweight="bold",
                    zorder=12, linespacing=1.0)
    axA.set_xscale("log")
    axA.set_xlim(*XL)
    axA.set_ylim(40, 0)
    axA.set_ylabel("depth below the seafloor (km)")
    S.clean(axA)
    axA.tick_params(labelbottom=False)
    hs = [Line2D([], [], ls="", marker="o", ms=3.6, mfc=S.INK, mec=S.INK, label="D90, Gorda plate interior"),
          Line2D([], [], ls="", marker="s", ms=3.4, mfc=S.INK, mec=S.INK, label="D90, Mendocino fault zone"),
          Line2D([], [], ls="", marker="s", ms=3.4, mfc="white", mec="#4d4d4d", mew=0.8, label="D90, Blanco transform"),
          Line2D([], [], ls="", marker="^", ms=3.4, mfc="#9a9a9a", mec="#9a9a9a", label="D90, triple junction"),
          Line2D([], [], color=S.SRC_COL["lit"], lw=1.6, label="published depth range"),
          Line2D([], [], color=S.INK2, lw=0.9, label="half-space"),
          Line2D([], [], color=S.INK2, lw=0.9, ls=S.ISO_LS["GDH1"], label="plate (GDH1)")]
    if (~np.isin(segs, list(SEG_STYLE))).any():
        hs.insert(4, Line2D([], [], ls="", marker="o", ms=3.0, mfc="#bdbdbd", mec="#bdbdbd", label="D90, other bins"))
    axA.legend(handles=hs, loc="lower left", frameon=False, ncol=2, borderaxespad=0.0, columnspacing=0.6,
               handletextpad=0.3, bbox_to_anchor=(-0.02, 1.01), labelspacing=0.2, handlelength=1.4)
    # ---------------- b: temperature at D90
    for T in (600.0, 800.0):
        axB.axhline(T, color=S.ISO_COL[T], lw=0.9, zorder=1)
        S.text_halo(axB, XL[1] / 1.05, T + 15, f"{T:.0f} °C", ha="right", va="bottom", color=S.ISO_COL[T],
                    fs=S.FS["small"], fontweight="bold", zorder=12)
    Tm = Q.THERMAL["HSC"]["Tm"]
    axB.axhline(Tm, color=S.INK2, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    S.text_halo(axB, XL[1] / 1.05, Tm - 20, f"mantle {Tm:,.0f} °C", ha="right", va="top", color=S.INK2,
                fs=S.FS["small"] - 0.5, zorder=12)
    for key in ["other", "MTJ", "BL", "MFZ", "GP"]:
        sel = (~np.isin(segs, list(SEG_STYLE))) if key == "other" else (segs == key)
        if not sel.any():
            continue
        st = OTHER if key == "other" else SEG_STYLE[key]
        axB.vlines(xu[sel], U.Tbase_HSC_lo95.to_numpy()[sel], U.Tbase_HSC_hi95.to_numpy()[sel], color=st["mec"],
                   lw=0.7, zorder=5)
        axB.plot(xu[sel], U.Tbase_HSC.to_numpy()[sel], st["mk"], ls="", ms=st["ms"], mfc=st["mfc"], mec=st["mec"],
                 mew=0.8, zorder=6)
    axB.set_ylim(300, 1450)
    axB.set_yticks([400, 600, 800, 1000, 1200, 1400])
    axB.set_ylabel("temperature at D90,\nhalf-space (°C)")
    axB.set_xscale("log")
    axB.set_xlim(*XL)
    axB.set_xticks([0.3, 1, 3, 10, 30])
    axB.set_xticklabels(["0.3", "1", "3", "10", "30"])
    axB.set_xlabel("plate age (Myr)")
    S.clean(axB)
    S.letter(axA, "a", dx=-1.05, dy=0.88)
    S.letter(axB, "b", dx=-1.05, dy=0.1)
    size = S.save(fig, cfg["out"], NAME)
    G = C.q2_table(cfg, "groups_main").set_index(["group", "level"])
    gp_b = G.loc[("seg:GP", "HSC_800")]
    mfz_b = G.loc[("seg:MFZ", "HSC_800")]
    bl_b = G.loc[("seg:BL", "HSC_800")]
    tgp = U[U.key.eq("GP")].Tbase_HSC
    tmfz = U[U.key.eq("MFZ")].Tbase_HSC
    tbl = U[U.key.eq("BL")].Tbase_HSC
    mres = words.get("MFZ")
    title = (f"In the Gorda plate interior the base of seismicity lies {gp_b.bias:.0f} km below the half-space "
             f"800 °C isotherm, where conduction predicts {tgp.min():,.0f}–{tgp.max():,.0f} °C; at the Blanco "
             f"transform, located with the same catalog, it lies at the isotherm.")
    cap = (f"**{title}** "
           f"**a**, Base of seismicity (D90, 90th percentile of the well-constrained depths) below the seafloor of "
           f"each 0.5° bin with ≥ 20 events and plate age ≥ {AGE_MIN:g} Myr ({len(U)} bins; younger ridge-axis bins in "
           "Extended Data Fig. 7), with the 350, 600 and 800 °C isotherms of half-space cooling (solid; band: "
           "2.5–97.5% of the 800 °C isotherm over the thermal-parameter draws) and of the GDH1 plate model (dashed). "
           "Bars: 95% of 1,000 draws. Transform bins (and their events, grey) are placed at the single-side age "
           "whose 600 °C isotherm lies at the depth of the mean of the two geotherms 20 km either side of the trace. "
           f"Median of D90 minus the 800 °C isotherm: Gorda plate interior {gp_b.bias:+.1f} km ({gp_b.bias_lo95:+.1f} "
           f"to {gp_b.bias_hi95:+.1f}; {int(gp_b.n_units)} bins), Mendocino fault zone {mfz_b.bias:+.1f} km "
           f"({mfz_b.bias_lo95:+.1f} to {mfz_b.bias_hi95:+.1f}; {int(mfz_b.n_units)} bins"
           + (f"; independent depth test {mres}" if mres else "") + f"), Blanco transform {bl_b.bias:+.1f} km "
           f"({bl_b.bias_lo95:+.1f} to {bl_b.bias_hi95:+.1f}; {int(bl_b.n_units)} bins). Green: published depth "
           "ranges below the seafloor (Choy & McGarr 2002, broadband depths of large Gorda-plate earthquakes, drawn "
           "over the plate ages of our Gorda events; Kuna et al. 2019 and Ren et al. 2023, Blanco transform, drawn "
           "over the equivalent ages of our Blanco bins). Oceanic intraplate earthquakes worldwide stop near the "
           "700–800 °C isotherm (Wiens & Stein 1983; Chen & Molnar 1983; McKenzie et al. 2005); their tables are "
           "not plotted. **b**, Temperature at D90 under half-space cooling for the same bins, with its 95% "
           f"interval: Gorda plate interior {tgp.min():,.0f}–{tgp.max():,.0f} °C, Mendocino fault zone "
           f"{tmfz.min():,.0f}–{tmfz.max():,.0f} °C, Blanco transform {tbl.min():,.0f}–{tbl.max():,.0f} °C. Dotted: "
           f"the half-space mantle temperature ({Tm:,.0f} °C).")
    return [dict(name=NAME, title="Fig. 4 · Base of seismicity and its temperature against plate age",
                 files=[f"{NAME}.pdf", f"{NAME}.png"], size_cm=size, caption=cap, status="complete",
                 gate_inputs=["verdict.csv (words only)"],
                 inputs=["units_main (Q2)", "groups_main (Q2)", "q2_events", "Q2 code (blob)",
                         "literature_depth_age.csv"],
                 facts=dict(n_units=int(len(U)), GP_T=[float(v) for v in tgp], MFZ_T=[float(v) for v in tmfz],
                            BL_T=[float(v) for v in tbl], literature=lit,
                            not_plotted="Wiens & Stein 1983, Chen & Molnar 1983, McKenzie et al. 2005 tables "
                                        "(not transcribed in this session); Wei & McGuire 2014 (depth not verified)"))]
