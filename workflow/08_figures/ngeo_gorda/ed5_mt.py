"""Extended Data Fig. 5: moment-tensor centroid depths - why they sit ~20 km above our depths.

a  ComCat moment-tensor centroid depths (data/focal/comcat_mt.csv, every tensor in the box 40-43.2 N, 128-124.3 W, all
   years) in 1 km bins, stacked by source and method: the depths sit on a few fixed values (the depth grid of each
   source, gate table mt_steps.csv); the most common values are labelled
b  Our depth minus the centroid depth of the same earthquake (gate table mt_offsets.csv): per segment and subset (all
   located events, quality A-C), Mw < 5.5 and < 5.0, centroid read below sea level (filled) or below the seafloor
   (open); and the independent catalog minus the centroid (pooled, both datum readings)
c  Centroid depth below the seafloor (ComCat depth read below sea level minus the local water depth) against plate age
   in GP (filled) and MFZ (open; equivalent transform age) with the 600 and 800 C isotherms; centroids shallower than
   the seafloor are counted at the top edge
d  Centroid depth minus the 800 C isotherm at its own epicentre (gate table mt_offsets.csv): median per segment, model
   and reading, with the share more than 3 km below the isotherm
Every number of b and d is read from the gate tables.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "ed5_mt_centroids"
BOX = (-128.0, -124.3, 40.0, 43.2)
SRC = [("nc", "TMTS", "#3a3a3a", "Berkeley TMTS (nc)"), ("nc", "TDMT", "#7a7a7a", "Berkeley TDMT (nc)"),
       ("us", "Mww", S.SRC_COL["mt"], "NEIC W-phase (us)"), ("us", "Mwr", "#e3b5cf", "NEIC regional (us)"),
       ("us", "Mwc", "#f3dcea", "NEIC body/surface wave (us)")]


def make(cfg):
    S.use()
    gate = C.Gate(cfg)
    Q, _ = C.q2(cfg)
    m = C.moment_tensors(cfg)
    b = m[m.lon.between(BOX[0], BOX[1]) & m.lat.between(BOX[2], BOX[3])].copy()
    b["meth"] = b.mt_type.astype(str).str.split("/").str[-1]
    W, H = S.COL2, 11.8
    fig = S.fig_cm(W, H)
    axA = S.axes_cm(fig, 1.1, 6.6, 7.6, 4.4)
    axB = S.axes_cm(fig, 12.3, 6.6, 5.8, 4.4)
    axC = S.axes_cm(fig, 1.1, 0.95, 7.6, 4.3)
    axD = S.axes_cm(fig, 12.3, 0.95, 5.8, 4.3)
    facts = {}
    # ---------------- a: quantised centroid depths
    bins = np.arange(-0.5, 41.5, 1.0)
    bottom = np.zeros(len(bins) - 1)
    for src, meth, col, lab in SRC:
        g = b[b.mt_source.eq(src) & b.meth.eq(meth)]
        if not len(g):
            continue
        h, _ = np.histogram(g.mt_depth, bins)
        axA.bar(bins[:-1] + 0.5, h, width=0.9, bottom=bottom, color=col, edgecolor="none", label=f"{lab}, {len(g)}",
                zorder=3)
        bottom += h
    top = b.mt_depth.round(1).value_counts().head(6)
    for d, n in top.items():
        k = int(np.floor(d + 0.5))
        axA.text(d, bottom[min(k, len(bottom) - 1)] + 0.8, f"{d:g}", ha="center", va="bottom",
                 fontsize=S.FS["small"] - 0.5, fontweight="bold")
    axA.set_ylim(0, bottom.max() * 1.45)
    facts["most_common_depths_km"] = {f"{d:g}": int(n) for d, n in top.items()}
    facts["n_tensors_box"] = int(len(b))
    st = gate.table("mt_steps")
    if st is not None:
        facts["depth_grid_step_km"] = dict(zip(st.source.astype(str), st.step_km.astype(float)))
    axA.set_xlim(0, 41)
    axA.set_xlabel("centroid depth below sea level, as given (km)")
    axA.set_ylabel("moment tensors per 1 km")
    axA.legend(loc="upper right", frameon=False, borderaxespad=0.2, handlelength=1.0, labelspacing=0.25)
    S.clean(axA, grid_axis="y")
    # ---------------- b: offsets (gate)
    mt = gate.table("mt_offsets")
    axB.axvline(0, color=S.INK2, lw=0.5)
    if mt is None:
        S.stamp(axB, sub="mt_offsets.csv")
    else:
        q = mt[mt.comparison.astype(str).str.startswith("ours")]
        rows = [("GP", "any located", 5.5, "GP, all located, Mw < 5.5"), ("GP", "any located", 5.0, "GP, all located, Mw < 5"),
                ("MFZ", "abc", 5.5, "MFZ, quality A–C, Mw < 5.5"), ("MFZ", "abc", 5.0, "MFZ, quality A–C, Mw < 5"),
                ("MFZ", "any located", 5.5, "MFZ, all located, Mw < 5.5"),
                ("MFZ", "any located", 5.0, "MFZ, all located, Mw < 5")]
        yt, yl = [], []
        for i, (seg, sub, mw, lab) in enumerate(rows):
            n = None
            for rd, fill, dy in (("bsl", True, -0.14), ("bsf", False, 0.14)):
                r = q[q.group.eq(seg) & q.subset.eq(sub) & (pd.to_numeric(q.mw_max) == mw) & q.mt_reading.eq(rd)]
                if not len(r) or not np.isfinite(r["median"].iloc[0]):
                    continue
                r = r.iloc[0]
                axB.plot([r.lo95, r.hi95], [i + dy] * 2, color=S.SRC_COL["mt"], lw=0.9)
                axB.plot(r["median"], i + dy, "*", ms=4.6, mfc=S.SRC_COL["mt"] if fill else "white",
                         mec=S.SRC_COL["mt"], mew=0.6)
                n = int(r.n)
                facts[f"ours-MT {lab} {rd}"] = [n, float(r["median"]), float(r.lo95), float(r.hi95)]
            yt.append(i)
            yl.append(f"{lab} ({n})" if n else lab)
        nk = mt[mt.comparison.astype(str).str.startswith("Niksejel") & (pd.to_numeric(mt.mw_max) == 5.5)]
        i = len(rows) + 0.4
        n = None
        for rd, fill, dy in (("R1", True, -0.14), ("R2", False, 0.14)):
            r = nk[nk.n_reading.astype(str).eq(rd)]
            if not len(r):
                continue
            r = r.iloc[0]
            axB.plot([r.lo95, r.hi95], [i + dy] * 2, color=S.SRC_COL["ind"], lw=0.9)
            axB.plot(r["median"], i + dy, "D", ms=3.0, mfc=S.SRC_COL["ind"] if fill else "white",
                     mec=S.SRC_COL["ind"], mew=0.6)
            n = int(r.n)
            facts[f"Niksejel-MT {rd}"] = [n, float(r["median"]), float(r.lo95), float(r.hi95)]
        yt.append(i)
        yl.append(f"independent − centroid, pooled ({n})")
        axB.set_yticks(yt)
        axB.set_yticklabels(yl, fontsize=S.FS["small"] - 0.5)
        axB.set_ylim(i + 0.6, -0.6)
        axB.tick_params(axis="y", length=0, pad=2)
    axB.set_xlim(-12, 35)
    axB.set_xlabel("depth − centroid depth (km)")
    S.clean(axB, left=False, grid_axis="x")
    # ---------------- c: centroid depth below the seafloor against plate age
    m2 = m.copy()
    W_, E_, S_, N_ = cfg["region"]
    m2 = m2[m2.lon.between(W_, E_) & m2.lat.between(S_, N_)].copy()
    m2["seg"] = C.segments_epicentre(m2.lon.values, m2.lat.values)
    m2 = m2[m2.seg.isin(C.GP_MFZ)].copy()
    srf = C.surface_km(m2.lon.values, m2.lat.values)
    m2["bsf"] = m2.mt_depth.to_numpy(float) + srf          # surface_km < 0 offshore: depth minus the water depth
    age = C.AgeGrid(cfg)(m2.lon.values, m2.lat.values)
    tr = m2.seg.eq("MFZ").to_numpy()
    if tr.any():
        import pb_common as P
        pts, _, _ = P.pb2002()
        y, o, _, _, _ = Q.transform_side_ages(Q.Grid(Q.AGE_GRID), pts["OTF"], m2.lon.values[tr], m2.lat.values[tr])
        ok = np.isfinite(y) & np.isfinite(o)
        e = np.full(tr.sum(), np.nan)
        e[ok] = C.equiv_age(cfg, "HSC", y[ok], o[ok])
        age[tr] = e
    m2["age_x"] = age
    ages = np.geomspace(0.3, 40, 300)
    lo, hi = C.iso_band(cfg, "HSC", 800.0, ages, K=300)
    axC.fill_between(ages, lo, hi, color=S.ISO_COL[800.0], alpha=0.16, lw=0, zorder=1)
    for mod in ("HSC", "GDH1"):
        for T in (600.0, 800.0):
            S.cased(axC, ages, C.z_iso(cfg, mod, T, ages), color=S.ISO_COL[T], lw=0.9, ls=S.ISO_LS[mod], casing=0.6,
                    zorder=3)
    for T in (600.0, 800.0):
        k = 255
        S.text_halo(axC, ages[k], C.z_iso(cfg, "HSC", T, ages)[k] - 0.4, f"{T:.0f} °C", ha="center", va="bottom",
                    color=S.ISO_COL[T], fs=S.FS["small"], fontweight="bold", zorder=12)
    dd = m2[np.isfinite(m2.age_x) & np.isfinite(m2.bsf)]
    above = {}
    for sg, fill in (("GP", True), ("MFZ", False)):
        h = dd[dd.seg.eq(sg)]
        vis = h[h.bsf >= 0]
        axC.scatter(vis.age_x, vis.bsf, s=S.msize(vis.mag, 0.35) + 3, marker="o",
                    c=S.SRC_COL["mt"] if fill else "white", edgecolors=S.SRC_COL["mt"], linewidths=0.7, zorder=6)
        up = h[h.bsf < 0]
        above[sg] = int(len(up))
        for x in up.age_x:
            axC.annotate("", xy=(x, 0.0), xytext=(x, 1.6), arrowprops=dict(arrowstyle="-|>,head_length=0.25,"
                         "head_width=0.12", lw=0.5, color=S.SRC_COL["mt"]), zorder=7)
    S.text_halo(axC, 0.02, 0.015, f"above the seafloor (arrows at the top): GP {above.get('GP', 0)}, "
                f"MFZ {above.get('MFZ', 0)}", transform=axC.transAxes, ha="left", va="bottom",
                fs=S.FS["small"] - 0.5, zorder=12)
    facts["centroids_above_seafloor"] = above
    facts["n_centroids_c"] = {sg: int(dd.seg.eq(sg).sum()) for sg in C.GP_MFZ}
    axC.set_xscale("log")
    axC.set_xlim(0.5, 30)
    axC.set_ylim(35, 0)
    axC.set_xticks([1, 3, 10, 30])
    axC.set_xticklabels(["1", "3", "10", "30"])
    axC.set_xlabel("plate age (Myr)")
    axC.set_ylabel("centroid depth below the seafloor (km)")
    S.clean(axC)
    axC.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.6, mfc=S.SRC_COL["mt"], mec=S.SRC_COL["mt"],
                               label="Gorda plate interior"),
                        Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=S.SRC_COL["mt"], mew=0.7,
                               label="Mendocino fault zone (equivalent age)")],
               loc="lower left", frameon=False, borderaxespad=0.2, bbox_to_anchor=(0.0, 0.06))
    # ---------------- d: centroid minus isotherm (gate)
    axD.axvline(0, color=S.INK2, lw=0.5)
    axD.axvspan(-15, 3, color="#ececec", lw=0, zorder=0)
    if mt is None:
        S.stamp(axD, sub="mt_offsets.csv")
    else:
        q = mt[mt.comparison.astype(str).str.startswith("MT centroid")]
        yt, yl, i = [], [], 0
        for seg in ("GP", "MFZ"):
            for mod, mk in (("HSC_800", "o"), ("GDH1_800", "s")):
                for rd, fill in (("bsl", True), ("bsf", False)):
                    r = q[q.group.eq(seg) & q.comparison.str.contains(mod) & q.mt_reading.eq(rd)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    axD.plot(r["median"], i, mk, ms=3.4, mfc=S.SRC_COL["mt"] if fill else "white",
                             mec=S.SRC_COL["mt"], mew=0.7)
                    axD.text(14.5, i, f"{float(r.share_below_3km) * 100:.0f}%", fontsize=S.FS["small"] - 0.5,
                             va="center", ha="right", color=S.INK2)
                    yt.append(i)
                    yl.append(f"{seg}, {'half-space' if mod.startswith('HSC') else 'GDH1'}, "
                              f"{'below sea level' if rd == 'bsl' else 'below seafloor'} ({int(r.n)})")
                    facts[f"MT-iso {seg} {mod} {rd}"] = [int(r.n), float(r["median"]), float(r.share_below_3km)]
                    i += 1
            i += 0.5
        axD.text(14.5, -0.9, "share > 3 km below", fontsize=S.FS["small"] - 0.5, ha="right", va="bottom",
                 color=S.INK2)
        axD.set_yticks(yt)
        axD.set_yticklabels(yl, fontsize=S.FS["small"] - 0.5)
        axD.set_ylim(i - 0.2, -1.0)
        axD.tick_params(axis="y", length=0, pad=2)
    axD.set_xlim(-15, 15)
    axD.set_xlabel("centroid depth − 800 °C isotherm depth (km)")
    S.clean(axD, left=False, grid_axis="x")
    for ax, s_, dx in ((axA, "a", -0.95), (axB, "b", -3.9), (axC, "c", -0.95), (axD, "d", -3.9)):
        S.letter(ax, s_, dx=dx, dy=0.15)
    size = S.save(fig, cfg["out"], NAME)
    md = ", ".join(f"{k} km ({v})" for k, v in facts["most_common_depths_km"].items())
    stp = facts.get("depth_grid_step_km", {})
    cap = ("**Moment-tensor centroid depths sit on fixed depth grids and above the 800 °C isotherm, about 20 km above "
           "our depths of the same earthquakes.** **a**, Centroid depths of the "
           f"{facts['n_tensors_box']} ComCat moment tensors in 40–43.2° N, 128–124.3° W (all years), stacked by "
           f"source and method. The most common values are {md}; the depth-grid step (most common difference between "
           "distinct depths) is "
           + ", ".join(f"{v:g} km for {k}" for k, v in stp.items()) +
           ". The tensors are computed with regional or global one-dimensional velocity models of land networks; "
           "the ComCat products do not name the model. **b**, Our depth minus the centroid depth of the same "
           "earthquake (matched within 5 s and 50 km), median and 95% event-bootstrap interval with a uniform "
           "jitter of half the depth-grid step; filled: centroid read below sea level; open: below the seafloor; "
           "blue: the independent ocean-bottom catalog minus the centroid (all segments of the box, filled: "
           "independent depths below sea level, open: below the seafloor). **c**, Centroid depth below the seafloor "
           "(ComCat depth read below sea level minus the local water depth) against plate age, with the 600 and "
           "800 °C isotherms (half-space solid with the 95% band of the 800 °C isotherm, GDH1 dashed); arrows: "
           "centroids that would lie above the seafloor. **d**, Centroid depth minus the 800 °C isotherm depth at "
           "the centroid epicentre, median per segment, cooling model and datum reading, and the share of centroids "
           "more than 3 km below the isotherm.")
    return [dict(name=NAME, title="Extended Data Fig. 5 · Moment-tensor centroid depths", files=[f"{NAME}.pdf",
                 f"{NAME}.png"], size_cm=size, caption=cap, status="complete" if gate.final else "awaiting gate result",
                 gate_inputs=["mt_offsets.csv", "mt_steps.csv"], inputs=["focal (ComCat moment tensors)", "age_grid"],
                 facts=facts)]
