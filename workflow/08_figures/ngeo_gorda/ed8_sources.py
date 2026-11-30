"""Extended Data Fig. 8: other depth sources, the transform geotherm and station distance.

a  Secondary and distributional depth sources of the pre-registered test (gate table secondary.csv): base of
   seismicity minus the 800 C isotherm (median of the draws, half-space dot and GDH1 tick) for Gong & Lee (2025) and
   Liu et al. (2026) data sets S1-S3, each datum reading; rows the rules could not compute are written, not drawn
b  Mendocino fault zone: every decisive depth source against the 800 C isotherm of the two-sided transform geotherm
   (the decisive one), of the young (Gorda) side alone and of the old (Pacific) side alone (decisive_runs.csv with
   the 10,000-draw rows where they decide)
c  D90 minus the half-space 800 C isotherm of each 0.5 deg bin (Q2 units_main) against the median distance from its
   events to the nearest station, Gorda plate interior, Mendocino fault zone and Blanco transform
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "ed8_sources"
RUN_LAB = {"a": "this study shifted by the paired offset", "a_cal": "shifted, calibrated at Blanco",
           "b": "independent, same events", "b_cal": "independent, same events, calibrated",
           "c_pop": "independent, all events", "geom": "independent, all events ≤ 15 km from an OBS",
           "b_decl": "independent, same events, no sequences", "c_pop_decl": "independent, all events, no sequences"}
GEO = [("HSC_800", "two-sided (decisive)", "o", S.INK), ("HSC_800_young", "Gorda side only", "^", "#6b6b6b"),
       ("HSC_800_old", "Pacific side only", "v", "#a8a8a8")]


def make(cfg):
    S.use()
    gate = C.Gate(cfg)
    W, H = S.COL2, 9.6
    fig = S.fig_cm(W, H)
    axA = S.axes_cm(fig, 4.3, 5.35, 4.1, 3.6)
    axB = S.axes_cm(fig, 13.4, 5.35, 4.65, 3.6)
    axC = S.axes_cm(fig, 1.2, 0.85, 7.7, 3.4)
    facts = {}
    # ---------------- a
    sec = gate.table("secondary")
    axA.axvspan(-15, 3, color="#ececec", lw=0, zorder=0)
    axA.axvline(0, color=S.INK2, lw=0.5)
    if sec is None:
        S.stamp(axA, sub="secondary.csv")
    else:
        rows = sec[sec.item.astype(str).str.contains(r"R[12]$") & ~sec.item.astype(str).str.startswith("median")]
        yt, yl = [], []
        for i, r in enumerate(rows.itertuples()):
            src = r.source.replace("Dataset_", "data set ")
            it = str(r.item).replace("(b)-type run ", "").replace(" R1", ", below sea level").replace(
                " R2", ", below the seafloor")
            lab = f"{src}: {it}"
            if str(r.value) == "NOT COMPUTABLE":
                axA.text(-14, i, "no events in the segment", fontsize=S.FS["small"] - 0.5, va="center",
                         color=S.INK2)
            else:
                axA.plot(float(r.HSC_800_med), i, "o", ms=3.0, mfc=S.INK, mec=S.INK)
                axA.plot(float(r.GDH1_800_med), i, "|", ms=4.2, mew=0.9, color=S.INK2)
                axA.text(41.5, i, str(r.value).lower(), fontsize=S.FS["small"] - 0.5, va="center", ha="left",
                         color=S.INK2, clip_on=False)
            facts[lab] = dict(value=str(r.value), n_events=r.n_events, HSC=r.HSC_800_med, GDH1=r.GDH1_800_med)
            yt.append(i)
            yl.append(lab)
        axA.set_yticks(yt)
        axA.set_yticklabels(yl, fontsize=S.FS["small"] - 1.0)
        axA.set_ylim(len(yt) - 0.4, -0.6)
        axA.tick_params(axis="y", length=0, pad=2)
        g = sec[sec.item.astype(str).str.startswith("median(ours - Gong)")]
        if len(g):
            facts["ours_minus_gong_GP_R1_km"] = float(g.value.iloc[0])
    axA.set_xlim(-15, 40)
    axA.set_xlabel("D90 − 800 °C isotherm depth (km)")
    S.clean(axA, left=False, grid_axis="x")
    # ---------------- b: transform geotherm
    dr = gate.decisive()
    axB.axvspan(-15, 3, color="#ececec", lw=0, zorder=0)
    axB.axvline(0, color=S.INK2, lw=0.5)
    if dr is None:
        S.stamp(axB, sub="decisive_runs.csv")
    else:
        q = dr[dr.seg.eq("MFZ")]
        yt, yl = [], []
        for i, run in enumerate([r for r in RUN_LAB if r in set(q.run)]):
            rr = q[q.run.eq(run)].set_index("reading")
            for j, (k, lab, mk, col) in enumerate(GEO):
                y = i + (j - 1) * 0.22
                c = [float(rr.loc[rd, f"{k}:bias_central"]) for rd in ("R1", "R2") if rd in rr.index]
                if not c:
                    continue
                axB.plot([min(c), max(c)], [y, y], color=col, lw=2.0, alpha=0.7, solid_capstyle="butt")
                axB.plot(c[0], y, mk, ms=3.0, mfc=col, mec=col)
                if len(c) > 1:
                    axB.plot(c[1], y, mk, ms=3.0, mfc="white", mec=col, mew=0.7)
                facts[f"MFZ {run} {k}"] = c
            yt.append(i)
            yl.append(RUN_LAB[run])
        axB.set_yticks(yt)
        axB.set_yticklabels(yl, fontsize=S.FS["small"] - 1.0)
        axB.set_ylim(len(yt) - 0.5, -0.6)
        axB.tick_params(axis="y", length=0, pad=2)
        hs = [Line2D([], [], ls="", marker=mk, ms=3.0, mfc=col, mec=col, label=lab) for _, lab, mk, col in GEO]
        axB.legend(handles=hs, loc="upper left", frameon=False, borderaxespad=0.0, handletextpad=0.3,
                   bbox_to_anchor=(0.0, -0.32), title="800 °C isotherm of the transform geotherm",
                   title_fontsize=S.FS["small"], ncol=1)
    axB.set_xlim(-15, 30)
    axB.set_xlabel("D90 − 800 °C isotherm depth (km)")
    axB.set_title("Mendocino fault zone: which side's geotherm", fontsize=S.FS["small"], loc="left", pad=2)
    S.clean(axB, left=False, grid_axis="x")
    # ---------------- c: station distance
    U = C.q2_table(cfg, "units_main")
    U = U[U.grouping.eq("seg") & U.key.isin(["GP", "MFZ", "BL"])]
    axC.axhspan(-15, 3, color="#ececec", lw=0, zorder=0)
    axC.axhline(0, color=S.INK2, lw=0.5)
    for key, mk, mfc in (("GP", "o", S.INK), ("MFZ", "s", S.INK), ("BL", "s", "white")):
        u = U[U.key.eq(key)]
        dz = u.D - u.HSC_800
        axC.plot(u.dist_min_med, dz, mk, ls="", ms=3.6, mfc=mfc, mec=S.INK if key != "BL" else "#4d4d4d", mew=0.8,
                 label={"GP": "Gorda plate interior", "MFZ": "Mendocino fault zone",
                        "BL": "Blanco transform"}[key])
        facts[f"dist_{key}"] = [[round(float(a), 1), round(float(b), 1)] for a, b in zip(u.dist_min_med, dz)]
    axC.set_xlabel("median distance to the nearest station (km)")
    axC.set_ylabel("D90 − 800 °C\nisotherm depth (km)")
    axC.set_ylim(-6, 25)
    axC.set_xlim(0, 35)
    axC.legend(loc="upper left", frameon=False, borderaxespad=0.2, handletextpad=0.2, ncol=3)
    S.clean(axC)
    for ax, s_, dx in ((axA, "a", -4.2), (axB, "b", -4.3), (axC, "c", -1.1)):
        S.letter(ax, s_, dx=dx, dy=0.2)
    size = S.save(fig, cfg["out"], NAME)
    cap = ("**Secondary depth sources, the transform geotherm and station distance.** **a**, Base of seismicity "
           "(D90, median over 0.5° bins) minus the 800 °C isotherm depth for the land-network relocation of Gong & "
           "Lee (2025) and the Mendocino catalogs of Liu et al. (2026; other years, data sets S1–S3), with their "
           "depths read below sea level or below the seafloor; dot: half-space cooling, tick: GDH1. These sources "
           "can only weaken the primary result under the pre-registered rules"
           + (f"; our depths minus Gong & Lee on the same Gorda-plate events: median "
              f"{facts['ours_minus_gong_GP_R1_km']:+.1f} km" if "ours_minus_gong_GP_R1_km" in facts else "") + ". "
           "**b**, Mendocino fault zone: each decisive depth source against the 800 °C isotherm of the mean of the "
           "two geotherms (decisive), of the young Gorda side alone and of the old Pacific side alone; bar: the "
           "range between the two datum readings of the independent depths (filled: below sea level; open: below "
           "the seafloor). **c**, D90 minus the half-space 800 °C isotherm of each bin against the median distance "
           "from its earthquakes to the nearest station. Grey: within 3 km of the isotherm or above it.")
    return [dict(name=NAME, title="Extended Data Fig. 8 · Other sources, transform geotherm, station distance",
                 files=[f"{NAME}.pdf", f"{NAME}.png"], size_cm=size, caption=cap,
                 status="complete" if gate.final else "awaiting gate result",
                 gate_inputs=["secondary.csv", "decisive_runs.csv", "decisive_runs_K10000.csv"],
                 inputs=["units_main (Q2)"], facts=facts)]
