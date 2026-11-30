"""Extended Data Fig. 2: the independent catalog - matching, calibration at Blanco and the paired depths (gate test
D-B118 tables, read only).

a  Our depth against the Niksejel & Zhang (2026) depth of the same events (primary pair set per segment,
   pairs_primary.parquet), R1 reading, 1:1 line
b  Matching: real pairs against pairs found with the independent origin times shifted by 60 s, 1 h and 1 day
   (false_match.csv), per segment and tolerance
c  Calibration at Blanco: beta = median(Niksejel - Lange et al. 2026 absolute) by distance to the nearest ocean-bottom
   station, Niksejel R1 / R2, Lange read as below sea level (calibration_blanco.csv)
"""
from __future__ import annotations

import json

import numpy as np
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "ed2_matching_calibration"


def make(cfg):
    S.use()
    gate = C.Gate(cfg)
    pairs = gate.big_parquet("pairs_primary")
    fm = gate.table("false_match")
    cal = gate.table("calibration_blanco")
    W = S.COL2
    H = 6.2
    fig = S.fig_cm(W, H)
    axA = S.axes_cm(fig, 1.05, 0.95, 4.4, 4.4)
    axB = S.axes_cm(fig, 7.75, 0.95, 3.75, 4.4)
    axC = S.axes_cm(fig, 13.75, 0.95, 4.3, 4.4)
    facts = {}
    # a
    meta_f = gate.big / "offset_meta.json"
    if pairs is None or not meta_f.exists():
        S.stamp(axA, sub="pairs_primary.parquet")
    else:
        prim = json.loads(meta_f.read_text()).get("primary", {})
        col = S.SRC_COL["ind"]
        lab = {"P_abc": "quality A–C", "P_E": "well-constrained"}
        for seg, mk, fill in (("GP", "D", True), ("MFZ", "o", False)):
            c = {"P_abc": "in_abc", "P_E": "in_E"}.get(prim.get(seg))
            q = pairs[pairs.seg.eq(seg) & pairs.P_all.astype(bool) & ~pairs.spike.astype(bool)]
            if c in q.columns:
                q = q[q[c].astype(bool)]
            axA.hlines(q.z_ours, q.zn_R1, q.zn_R2, color=col, lw=0.5, alpha=0.6, zorder=2)
            axA.scatter(np.r_[q.zn_R1, q.zn_R2], np.r_[q.z_ours, q.z_ours], s=4, marker=mk,
                        facecolors=col if fill else "white", edgecolors=col, linewidths=0.45, zorder=3,
                        label=f"{'Gorda plate interior' if seg == 'GP' else 'Mendocino FZ'}, "
                              f"{lab.get(prim.get(seg), '')} events (n = {len(q)})")
            facts[seg] = dict(n=int(len(q)), set=prim.get(seg))
        axA.plot([-5, 50], [-5, 50], color=S.INK, lw=0.6, zorder=2)
        axA.set_xlim(-2, 45)
        axA.set_ylim(45, -2)
        axA.set_aspect("equal")
        axA.legend(loc="upper right", frameon=False, borderaxespad=0.1, handletextpad=0.2, fontsize=S.FS["small"] - 0.5)
    axA.set_xlabel("independent depth, below sea level to below seafloor (km)")
    axA.set_ylabel("our depth below sea level (km)")
    S.clean(axA)
    # b
    if fm is None:
        S.stamp(axB, sub="false_match.csv")
    else:
        rows = list(fm.itertuples())
        y = np.arange(len(rows))
        for i, r in enumerate(rows):
            axB.barh(i - 0.2, r.n_real, height=0.36, color=S.INK, zorder=3)
            sh = np.mean([r.n_shift60, r.n_shift3600, r.n_shift86400])
            axB.barh(i + 0.2, sh, height=0.36, color="#a8a8a8", zorder=3)
            axB.text(r.n_real * 1.03 + 5, i - 0.2, f"{r.n_real}", va="center", fontsize=S.FS["small"] - 0.5)
            axB.text(sh * 1.03 + 5, i + 0.2, f"{sh:.1f} (rate {r.rate * 100:.2f}%)", va="center",
                     fontsize=S.FS["small"] - 0.5, color=S.INK2)
        axB.set_yticks(y)
        axB.set_yticklabels([f"{r.seg} · {r.tol_s} s, {r.tol_km} km" + ("*" if str(r.used).lower() == "true"
                                                                       else "") for r in rows])
        axB.set_ylim(len(rows) - 0.4, -0.6)
        axB.set_xlim(0, fm.n_real.max() * 1.45)
        axB.tick_params(axis="y", length=0)
        hs = [Line2D([], [], color=S.INK, lw=4, label="real pairs"),
              Line2D([], [], color="#a8a8a8", lw=4, label="mean of time-shifted catalogs")]
        axB.legend(handles=hs, loc="lower left", frameon=False, borderaxespad=0.0, bbox_to_anchor=(-0.05, 1.0),
                   ncol=1, handlelength=1.4, handletextpad=0.6)
        facts["false_match"] = fm.to_dict("records")
    axB.set_xlabel("number of one-to-one pairs")
    S.clean(axB, left=False, grid_axis="x")
    # c
    if cal is None:
        S.stamp(axC, sub="calibration_blanco.csv")
    else:
        q = cal[cal.item.astype(str).str.startswith("beta") & cal.reading_ref.eq("bsl")]
        classes = [c for c in ("all", "d_obs<=15", "d_obs 15-30") if c in set(q.cls)]
        refs = [r for r in ("Lange abs", "Lange rel") if r in set(q.ref)]
        ylab, yy = [], 0
        axC.axvline(0, color=S.INK, lw=0.5)
        for ref in refs:
            for cl in classes:
                for rd, fill, dy in (("R1", True, -0.15), ("R2", False, 0.15)):
                    r = q[q.ref.eq(ref) & q.cls.eq(cl) & q.reading_N.eq(rd)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    v, lo, hi = float(r.value), float(r.lo95), float(r.hi95)
                    axC.plot([lo, hi], [yy + dy, yy + dy], color=S.INK, lw=0.9)
                    axC.plot(v, yy + dy, "o", ms=3.2, mfc=S.INK if fill else "white", mec=S.INK, mew=0.7)
                    facts.setdefault("beta", []).append(dict(ref=ref, cls=cl, reading=rd, beta=round(v, 2),
                                                             lo95=round(lo, 2), hi95=round(hi, 2), n=int(r.n)))
                ylab.append((yy, {"Lange abs": "absolute", "Lange rel": "relative"}.get(ref, ref) + " catalog, " +
                             {"all": "all pairs", "d_obs<=15": "OBS ≤ 15 km", "d_obs 15-30": "OBS 15–30 km"}
                             .get(cl, cl)))
                yy += 1
        axC.set_yticks([y for y, _ in ylab])
        axC.set_yticklabels([l for _, l in ylab])
        axC.set_ylim(yy - 0.4, -0.6)
        axC.tick_params(axis="y", length=0)
        hs = [Line2D([], [], ls="", marker="o", ms=3.2, mfc=S.INK, mec=S.INK, label="below sea level"),
              Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=S.INK, label="below the seafloor")]
        axC.legend(handles=hs, loc="lower left", frameon=False, borderaxespad=0.0, bbox_to_anchor=(-0.05, 1.0),
                   ncol=2)
    axC.set_xlabel("independent − Lange et al. depth (km)")
    S.clean(axC, left=False, grid_axis="x")
    for ax, s_, dx in ((axA, "a", -0.95), (axB, "b", -1.9), (axC, "c", -1.6)):
        S.letter(ax, s_, dx=dx, dy=0.15)
    status = "complete" if gate.final else "awaiting gate result"
    if not gate.final and S.CODED:
        S.provisional_tag(axC, "verdict not committed: provisional", x=1.0, y=1.16)
    size = S.save(fig, cfg["out"], NAME)
    cap = ("**The independent ocean-bottom catalog: matching and calibration.** **a**, Our depth against the depth "
           "of the same earthquake in Niksejel & Zhang (2026), whose datum is not stated: each pair is drawn as a "
           "bar from the depth read below sea level to the depth read below the seafloor; the primary pair set of "
           "each segment; line: 1:1. **b**, One-to-one matches (origin times within 5 s, epicentres within 25 km, "
           "closest in time first; * the tolerance used) against matches with the independent origin times shifted "
           "by 60 s, 1 h and 1 day (their mean gives the false-match rate). **c**, Calibration of the independent "
           "catalog at the Blanco transform: median depth difference to the absolute and relative catalogs of Lange "
           "et al. (2026) (read below sea level) for all pairs and by distance from the independent epicentre to the "
           "nearest operating ocean-bottom station, with the wider of the day-block and cell-block bootstrap 95% "
           "intervals; filled: independent depths below sea level, open: below the seafloor.")
    return [dict(name=NAME, title="Extended Data Fig. 2 · Matching and calibration", files=[f"{NAME}.pdf",
                 f"{NAME}.png"], size_cm=size, caption=cap, status=status,
                 gate_inputs=["pairs_primary.parquet", "false_match.csv", "calibration_blanco.csv"], inputs=[],
                 facts=facts)]
