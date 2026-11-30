"""Fig. 3 (Gorda storyline): the test with independent depths (gate test D-B118, Gorda depths). Every number on this
figure is read from the gate tables (RULES.md section 15) or from Q2's committed tables; nothing is computed here.

a  Paired depth offsets, ours minus Niksejel & Zhang (2026), per segment and datum reading (R1: independent depths
   read as below sea level; R2: read as below the seafloor): individual pairs of the primary pair set
   (pairs_primary.parquet) and the point offset with its 95 % block-bootstrap interval (offsets.csv, primary rows);
   ours minus moment-tensor centroid depth (mt_offsets.csv) when written
b  GP, c MFZ: base of seismicity relative to the 800 C isotherms, b = D90 - z800 (median over the segment's units),
   for every depth source of the gate: ours (Q2 main, groups_main.csv), (a) ours corrected by the paired offset,
   (a-cal) with the Blanco calibration, (b) independent depths of the paired events, (b-cal), (c-pop) the independent
   catalog's own population, (geom) its events within 15 km of an ocean-bottom station, and the sequence-free runs
   (b-decl, c-pop-decl); half-space (circle) and GDH1 (square); central value and 2.5-97.5 % of the draws
   (decisive_runs.csv); the run's category on the right
Top strip: the gate verdict (verdict.csv) or a stamped placeholder.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "fig3_gate_test_coded"
RUNS = [("main", "ours (Q2)"), ("a", "(a) ours − paired offset"), ("a_cal", "(a-cal) + Blanco calibration"),
        ("b", "(b) independent, paired"), ("b_cal", "(b-cal) + calibration"),
        ("c_pop", "(c-pop) independent, all"), ("geom", "(geom) ≤ 15 km from OBS"),
        ("b_decl", "(b-decl) no sequences"), ("c_pop_decl", "(c-pop-decl) no sequences")]
RUN_COL = {"main": S.SRC_COL["ours"], "a": "#6b6b6b", "a_cal": "#6b6b6b", "b": S.SRC_COL["niksejel"],
           "b_cal": S.SRC_COL["niksejel_cal"], "c_pop": S.SRC_COL["pop"], "geom": S.SRC_COL["geom"],
           "b_decl": S.SRC_COL["niksejel"], "c_pop_decl": S.SRC_COL["pop"]}
KEYS = [("HSC_800", "o", "half-space"), ("GDH1_800", "s", "GDH1")]
DELTA = 3.0
XLIM_B = (-12, 30)


def rows_layout():
    """y positions: main alone, then each run with R1 and R2."""
    ys, labels, y = [], [], 0.0
    for run, lab in RUNS:
        if run == "main":
            ys.append((run, None, y))
            labels.append((y, lab))
            y += 1.3
            continue
        ys.append((run, "R1", y))
        ys.append((run, "R2", y + 0.75))
        labels.append((y + 0.375, lab))
        y += 2.05 if run not in ("geom",) else 2.6
    return ys, labels, y - 0.8


def q2_main_rows(cfg, seg):
    G = C.q2_table(cfg, "groups_main")
    g = G[G.group.eq(f"seg:{seg}")].set_index("level")
    out = {}
    for k, _, _ in KEYS:
        if k in g.index:
            r = g.loc[k]
            out[k] = (float(r.bias), float(r.bias_lo95), float(r.bias_hi95))
    return out


def panel_runs(ax, cfg, seg, dr, show_labels, axc=None):
    ys, labels, ymax = rows_layout()
    ax.axvspan(XLIM_B[0], DELTA, color="#f1e3e1", lw=0, zorder=0)
    ax.axvline(0, color=S.INK, lw=0.5, zorder=1)
    ax.axvline(DELTA, color=S.AWAIT, lw=0.6, ls=(0, (3, 2)), zorder=1)
    main = q2_main_rows(cfg, seg)
    drawn = 0
    cats = {}
    for run, rd, y in ys:
        col = RUN_COL[run]
        if run == "main":
            vals = {k: main.get(k) for k, _, _ in KEYS}
            cat = None
        else:
            if dr is None:
                continue
            r = dr[(dr.run == run) & (dr.reading == rd) & (dr.seg == seg)]
            if not len(r):
                continue
            r = r.iloc[0]
            vals = {}
            for k, _, _ in KEYS:
                c, lo, hi = (C.pick(dr, f"{k}:bias_central"), C.pick(dr, f"{k}:q2_5"), C.pick(dr, f"{k}:q97_5"))
                if c and lo and hi and np.isfinite(r[c]):
                    vals[k] = (float(r[c]), float(r[lo]), float(r[hi]))
            cat = str(r.get("category", ""))
            cats[(run, rd)] = cat
        faint = cat == "NOT COMPUTABLE"
        for j, (k, mk, _) in enumerate(KEYS):
            v = vals.get(k)
            if v is None:
                continue
            yy = y + (j - 0.5) * 0.28
            lo = max(v[1], XLIM_B[0])
            al = 0.3 if faint else 1.0
            ax.plot([lo, min(v[2], XLIM_B[1])], [yy, yy], color=col, lw=0.8, zorder=3, solid_capstyle="butt",
                    alpha=al)
            ax.plot(v[0], yy, mk, ms=3.2 if mk == "o" else 2.9, mfc=col if j == 0 else "white", mec=col, mew=0.7,
                    zorder=4, alpha=al)
            if v[1] < XLIM_B[0]:
                ax.annotate("", xy=(XLIM_B[0], yy), xytext=(XLIM_B[0] + 1.6, yy),
                            arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", lw=0.6, color=col))
            drawn += 1
        if rd is not None:
            ax.text(XLIM_B[0] + 0.4, y, rd, fontsize=S.FS["small"] - 0.5, va="center", ha="left", color=S.INK2,
                    zorder=5)
        if cat and axc is not None:
            short = {"NOT COMPUTABLE": "n.c."}.get(cat, cat.lower())
            axc.text(0.05, y, short, fontsize=S.FS["small"] - 0.5, va="center", ha="left",
                     color=S.AWAIT if cat in ("WITHIN", "MARGINAL") else S.INK2, zorder=5,
                     fontweight="bold" if cat in ("WITHIN", "MARGINAL") else "normal")
    ax.set_ylim(ymax + 0.4, -0.7)
    ax.set_xlim(*XLIM_B)
    ax.set_yticks([y for y, _ in labels])
    ax.set_yticklabels([lab for _, lab in labels] if show_labels else [])
    ax.tick_params(axis="y", length=0, pad=2)
    if axc is not None:
        axc.set_ylim(ax.get_ylim())
        axc.set_xlim(0, 1)
        axc.axis("off")
        axc.text(0.05, -0.75, "category", fontsize=S.FS["small"] - 0.5, va="bottom", ha="left", color=S.INK2,
                 style="italic")
    S.clean(ax, left=False)
    ax.set_xlabel("D90 − 800 °C isotherm depth (km)")
    return drawn, cats


def panel_offsets(ax, cfg, gate):
    off = gate.table("offsets")
    pairs = gate.big_parquet("pairs_primary")
    rows = [("GP", "R1"), ("GP", "R2"), ("MFZ", "R1"), ("MFZ", "R2")]
    ys = {r: i * 1.0 + (0.5 if r[0] == "MFZ" else 0) for i, r in enumerate(rows)}
    ax.axvline(0, color=S.INK, lw=0.5, zorder=1)
    facts = {}
    rng = np.random.default_rng(20261130)
    if off is None:
        S.stamp(ax, sub="offsets.csv")
    else:
        prim = off[off.primary.astype(str).str.lower().eq("true")]
        for (seg, rd), y in ys.items():
            r = prim[(prim.seg == seg) & (prim.reading == rd)]
            if not len(r):
                continue
            r = r.iloc[0]
            if pairs is not None:
                col = {"P_abc": "in_abc", "P_E": "in_E"}.get(r.set)
                pp = pairs[pairs.seg.eq(seg) & pairs.P_all.astype(bool) & ~pairs.spike.astype(bool)]
                if col in pp.columns:
                    pp = pp[pp[col].astype(bool)]
                d = pp[f"d_{rd}"].to_numpy(float)
                ax.scatter(d, y + rng.uniform(-0.28, 0.28, len(d)), s=1.6, c=S.SRC_COL["niksejel"], alpha=0.45,
                           edgecolors="none", zorder=2, rasterized=True)
            ax.plot([r.lo95, r.hi95], [y, y], color=S.INK, lw=1.0, zorder=4, solid_capstyle="butt")
            ax.plot(r.off, y, "D", ms=3.6, mfc="white", mec=S.INK, mew=0.8, zorder=5)
            facts[f"{seg}_{rd}"] = dict(set=r.set, n=int(r.n), off=float(r.off), lo95=float(r.lo95),
                                        hi95=float(r.hi95))
    mt = gate.table("mt_offsets")
    ymt = max(ys.values()) + 1.5
    if mt is None:
        ax.text(0.5, ymt, "ours − centroid depth:\nawaiting mt_offsets.csv", fontsize=S.FS["small"], ha="center",
                va="center", color=S.AWAIT, transform=ax.get_yaxis_transform(), zorder=6,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=S.AWAIT, lw=0.5))
        mt_rows = []
    else:
        # RULES 12: ours - MT, any located v6.1 event, Mw < 5.5; MT depth read as bsl (filled) and bsf (open)
        mt_rows = []
        need = {"comparison", "subset", "group", "mw_max", "mt_reading", "median", "lo95", "hi95", "n"}
        if need <= set(mt.columns):
            q = mt[mt.comparison.astype(str).str.startswith("ours") & mt.subset.eq("any located")
                   & (pd.to_numeric(mt.mw_max, errors="coerce") == 5.5)]
            for i, seg in enumerate(("GP", "MFZ")):
                y = ymt + i * 0.9
                lab = None
                for rd, fill, dy in (("bsl", True, -0.17), ("bsf", False, 0.17)):
                    r = q[q.group.eq(seg) & q.mt_reading.eq(rd)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    ax.plot([r.lo95, r.hi95], [y + dy, y + dy], color=S.SRC_COL["mt"], lw=0.9, zorder=4)
                    ax.plot(r["median"], y + dy, "*", ms=5.5, mfc=S.SRC_COL["mt"] if fill else "white",
                            mec=S.SRC_COL["mt"], mew=0.6, zorder=5)
                    facts[f"{seg}_MT_{rd}"] = dict(n=int(r.n), off=float(r["median"]), lo95=float(r.lo95),
                                                   hi95=float(r.hi95))
                    lab = f"{seg} · MT"
                if lab:
                    mt_rows.append((y, lab))
        else:
            ax.text(0.5, ymt, "mt_offsets.csv: columns not recognised", fontsize=S.FS["small"], ha="center",
                    color=S.AWAIT, transform=ax.get_yaxis_transform())
    yt = [ys[r] for r in rows] + [y for y, _ in mt_rows]
    yl = [f"{s} · {rd}" for s, rd in rows] + [lab for _, lab in mt_rows]
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(ymt + 1.5, -0.8)
    ax.set_xlim(-25, 30)
    S.clean(ax, left=False, grid_axis="x")
    ax.set_xlabel("ours − independent depth (km)")
    return facts


def verdict_text(gate):
    """One line from verdict.csv (rows level/seg/outcome/labels/gate/flagged_10000), or None if not written."""
    v = gate.verdict_rows()
    if v is None:
        return None
    parts, flag = [], ""
    if {"level", "seg", "outcome"} <= set(v.columns):
        for _, r in v[v.level.eq("segment")].iterrows():
            parts.append(f"{r.seg} {str(r.outcome).lower()}")
        ov = v[v.level.eq("overall")]
        if len(ov):
            r = ov.iloc[0]
            lab = f" ({str(r.labels).lower()})" if pd.notna(r.get("labels")) and str(r.labels) else ""
            parts.append(f"overall {str(r.outcome).lower()}{lab}")
            if pd.notna(r.get("gate")):
                parts.append(f"gate {str(r.gate).upper()}")
            if pd.notna(r.get("flagged_10000")) and str(r.flagged_10000):
                flag = f"10,000-draw precision reruns flagged for {str(r.flagged_10000).replace(',', ', ')}"
    else:
        parts = [f"{c} {x}" for c, x in v.iloc[0].items()][:6]
    return "; ".join(parts), flag


def verdict_strip(ax, gate):
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    vt = verdict_text(gate)
    ax.text(0.0, 0.62, "Gate verdict (D-B118): ", fontsize=S.FS["base"], fontweight="bold", va="center", ha="left")
    if vt is None:
        ax.text(0.2, 0.62, "AWAITING GATE RESULT (verdict.csv not written; the panels show the gate tables as they "
                "stand and are provisional)", fontsize=S.FS["base"], color=S.AWAIT, fontweight="bold",
                va="center", ha="left", bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=S.AWAIT, lw=0.8))
        return None
    txt, flag = vt
    final = gate.final
    ax.text(0.2, 0.62, txt, fontsize=S.FS["base"], va="center", ha="left", fontweight="bold",
            color=S.INK if final else S.AWAIT,
            bbox=None if final else dict(boxstyle="round,pad=0.3", fc="white", ec=S.AWAIT, lw=0.8))
    note = ("committed on the gate branch" if final else "verdict.csv written, not yet committed: provisional, "
            "rerun this figure after the commit") + (f"; {flag}" if flag else "")
    ax.text(0.2, 0.08, note, fontsize=S.FS["small"], va="center", ha="left", color=S.INK2 if final else S.AWAIT)
    return vt


def make(cfg):
    S.use()
    gate = C.Gate(cfg)
    dr = gate.table("decisive_runs")
    W = S.COL2
    ys, labels, ymax = rows_layout()
    h_runs = 0.27 * (ymax + 1.1)
    top, strip, gap, xlab, legend, bottom = 0.15, 0.75, 0.75, 0.65, 0.45, 0.1
    H = top + strip + gap + h_runs + xlab + legend + bottom
    fig = S.fig_cm(W, H)
    y0 = bottom + legend + xlab
    axS = S.axes_cm(fig, 0.25, H - top - strip, W - 0.5, strip)
    axA = S.axes_cm(fig, 1.3, y0, 3.9, h_runs)
    axB = S.axes_cm(fig, 7.95, y0, 3.85, h_runs)
    axBc = S.axes_cm(fig, 11.85, y0, 0.75, h_runs)
    axC = S.axes_cm(fig, 12.85, y0, 3.85, h_runs)
    axCc = S.axes_cm(fig, 16.75, y0, 0.75, h_runs)
    v = verdict_strip(axS, gate)
    fa = panel_offsets(axA, cfg, gate)
    nb, cb = panel_runs(axB, cfg, "GP", dr, True, axBc)
    nc, cc = panel_runs(axC, cfg, "MFZ", dr, False, axCc)
    for ax, t in ((axB, "Gorda plate interior (GP)"), (axC, "Mendocino fault zone (MFZ)")):
        ax.set_title(t, fontsize=S.FS["base"], fontweight="bold", loc="left", pad=3)
    axA.set_title("paired depth offsets", fontsize=S.FS["base"], fontweight="bold", loc="left", pad=3)
    for ax in (axB, axC):
        S.text_halo(ax, DELTA + 0.4, ax.get_ylim()[0] - 0.15, "δ = 3 km", ha="left", va="bottom",
                    fs=S.FS["small"] - 0.5, color=S.AWAIT, zorder=6)
    status = "complete" if (gate.final and dr is not None) else "awaiting gate result"
    if dr is None:
        for ax in (axB, axC):
            S.stamp(ax, sub="decisive_runs.csv")
    # legend
    axL = S.axes_cm(fig, 1.0, 0.05, W - 1.2, legend - 0.05)
    axL.axis("off")
    hs = [Line2D([], [], ls="", marker="o", ms=3.2, mfc=S.INK2, mec=S.INK2, label="half-space 800 °C"),
          Line2D([], [], ls="", marker="s", ms=2.9, mfc="white", mec=S.INK2, mew=0.7, label="GDH1 800 °C"),
          Line2D([], [], color=S.INK2, lw=0.8, label="2.5–97.5% of draws"),
          Line2D([], [], ls="", marker="D", ms=3.4, mfc="white", mec=S.INK, mew=0.8,
                 label="offset, 95% block bootstrap"),
          Line2D([], [], ls="", marker="o", ms=2.0, mfc=S.SRC_COL["niksejel"], mec="none", alpha=0.6,
                 label="pairs (primary set)"),
          Line2D([], [], ls="", marker="*", ms=5.0, mfc=S.SRC_COL["mt"], mec=S.SRC_COL["mt"],
                 label="ours − MT centroid (filled bsl, open bsf)")]
    axL.legend(handles=hs, loc="center left", ncol=len(hs), frameon=False, borderaxespad=0, columnspacing=1.0)
    for ax, s_, dx in ((axA, "a", -1.2), (axB, "b", -2.7), (axC, "c", -0.25)):
        S.letter(ax, s_, dx=dx, dy=0.32)
    size = S.save(fig, cfg["out"], NAME)
    # caption: numbers only from the gate tables (offsets) and the verdict file
    off_txt = ""
    if fa:
        parts = []
        for seg in ("GP", "MFZ"):
            a1, a2 = fa.get(f"{seg}_R1"), fa.get(f"{seg}_R2")
            if a1 and a2:
                parts.append(f"{seg} ({a1['set']}, n = {a1['n']}): {a1['off']:+.1f} km "
                             f"({a1['lo95']:+.1f} to {a1['hi95']:+.1f}) for R1 and {a2['off']:+.1f} km "
                             f"({a2['lo95']:+.1f} to {a2['hi95']:+.1f}) for R2")
        off_txt = " Point offsets and 95% intervals: " + "; ".join(parts) + "."
        mparts = []
        for seg in ("GP", "MFZ"):
            m1, m2 = fa.get(f"{seg}_MT_bsl"), fa.get(f"{seg}_MT_bsf")
            if m1 and m2:
                mparts.append(f"{seg} (n = {m1['n']}) {m1['off']:+.1f} km ({m1['lo95']:+.1f} to {m1['hi95']:+.1f}) "
                              f"with centroid depths read as below sea level, {m2['off']:+.1f} km as below the "
                              f"seafloor")
        if mparts:
            off_txt += (" Stars: our depth minus the ComCat moment-tensor centroid depth of the same earthquake "
                        "(Mw < 5.5, event bootstrap with the depth-grid jitter; filled: centroid read as below sea "
                        "level, open: below the seafloor): " + "; ".join(mparts) + ".")
    verdict_txt = (f"Gate verdict ({'committed' if gate.final else 'written, not yet committed'}): {v[0]}"
                   + (f" ({v[1]})" if v[1] else "") + "." if v else "Verdict: awaiting the gate result.")
    cap = ("**Independent depths test the deep base of seismicity.** "
           "**a**, Depth offset of the same earthquakes, our catalog minus the independent ocean-bottom catalog of "
           "Niksejel & Zhang (2026) (one-to-one matches within 5 s and 25 km; primary pair set: depth-reliable "
           "events in MFZ, tier A–C events in GP), with the independent depths read as below sea level (R1) or "
           "below the seafloor (R2, deeper by the local water depth). Dots: pairs; diamond and bar: median and the "
           "wider of the day-block and cell-block bootstrap 95% intervals." + off_txt +
           " **b**, **c**, Base of seismicity relative to the 800 °C isotherm (median over the 0.5° bins of the "
           "segment of D90 minus the isotherm depth) for each depth source of the pre-registered test (rules "
           f"committed {cfg.get('gate_rules_commit', '')} before any depth comparison): our depths (Q2), our depths "
           "corrected by the paired offset (a) and by the Blanco calibration of the independent catalog against "
           "Lange et al. (2026) (a-cal), the independent depths of the paired events (b, b-cal), the independent "
           "catalog's own events in the segment (c-pop) and those within 15 km of an ocean-bottom station (geom), "
           "and the runs without earthquake sequences (Gardner–Knopoff windows). Filled circles: half-space; open "
           "squares: GDH1; bars: 2.5–97.5% of 1,000 draws (bootstrap, location and thermal-parameter Monte Carlo). "
           "Shading: within δ = 3 km of the isotherm or above it. Right: category of each run (below, within, "
           "marginal, n.c. not computable). " + verdict_txt)
    return [dict(name=NAME, title="Fig. 3 · The test: independent depths", files=[f"{NAME}.pdf", f"{NAME}.png"],
                 size_cm=size, caption=cap, status=status,
                 gate_inputs=["offsets.csv", "pairs_primary.parquet", "decisive_runs.csv", "mt_offsets.csv",
                              "verdict.csv"],
                 inputs=["groups_main (Q2)"], facts=dict(offsets=fa, runs_drawn=dict(GP=nb, MFZ=nc),
                                                         categories={"GP": {f"{k[0]}:{k[1]}": v for k, v in cb.items()},
                                                                     "MFZ": {f"{k[0]}:{k[1]}": v for k, v in cc.items()}},
                                                         gate_tables=gate.status()))]
