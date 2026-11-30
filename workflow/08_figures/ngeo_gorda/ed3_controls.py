"""Extended Data Fig. 3 (publication build): every depth source and robustness control of the pre-registered depth
test, in plain words, grouped by kind (decisive_runs.csv and controls.csv of the gate, read only).

Per segment (GP, MFZ) and row: median over the 0.5 deg units of D90 minus the 800 C isotherm depth, half-space dot,
GDH1 tick, thin bar = 2.5-97.5 % of the draws over both datum readings, thick bar = the range between the sea-level and
seafloor readings of the independent depths. Rows the rules could not compute are not drawn: their event count and
"below the minimum" are written instead. The right-hand word is the category of the row (both readings, or
sea level | seafloor when they differ). The control numbers of the rules are kept in the manifest for Methods; the
coded build is ed3_controls_coded.py (NGEO_CODED=1).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import common as C
import ngeo_style as S

NAME = "ed3_controls"
XL = (-12, 32)
SHADE = "#ececec"
SEG_TITLE = {"GP": "Gorda plate interior", "MFZ": "Mendocino fault zone"}

# (group, run name in the gate tables, plain label)
ROWS = [
    ("Decisive depth sources", "a", "this study shifted by the paired offset"),
    ("Decisive depth sources", "a_cal", "shifted, independent catalog calibrated at Blanco"),
    ("Decisive depth sources", "b", "independent catalog, same events"),
    ("Decisive depth sources", "b_cal", "independent, same events, calibrated at Blanco"),
    ("Decisive depth sources", "c_pop", "independent catalog, all events"),
    ("Decisive depth sources", "geom", "independent, all events ≤ 15 km from an OBS"),
    ("Without aftershock sequences", "b_decl", "independent, same events (Gardner–Knopoff)"),
    ("Without aftershock sequences", "c_pop_decl", "independent, all events (Gardner–Knopoff)"),
    ("Without aftershock sequences", "9 (b-decl) Uhrhammer", "independent, same events (Uhrhammer)"),
    ("Without aftershock sequences", "9 (c-pop-decl) Uhrhammer", "independent, all events (Uhrhammer)"),
    ("Without aftershock sequences", "21 (a-decl)", "this study shifted, without sequences"),
    ("Event selection", "1 (b-E) Niksejel depths", "independent depths of our well-constrained events"),
    ("Event selection", "1 (b-E) our depths", "our depths of the same events"),
    ("Event selection", "7 (b) on P_abc", "independent, same events, our quality A–C only"),
    ("Event selection", "5 (b) our M>=1.5", "independent, same events, our M ≥ 1.5"),
    ("Event selection", "4 (c-pop) ML>=1.5", "independent, all events, ML ≥ 1.5"),
    ("Event selection", "6 (a) offset P_E tier A", "shifted by the offset of quality-A events"),
    ("Station geometry", "2 (b-geom) d_OBS<=15", "independent, same events ≤ 15 km from an OBS"),
    ("Station geometry", "3 (geom-any) d_sta<=15", "independent, all events ≤ 15 km from any station"),
    ("Deployment period", "8 (c-pop) 2012-13", "independent, all events, 2012–13"),
    ("Deployment period", "8 (c-pop) 2014-15", "independent, all events, 2014–15"),
    ("Statistic", "10 (b) D95", "independent, same events, D95"),
    ("Statistic", "10 (c-pop) D95", "independent, all events, D95"),
    ("Statistic", "17 block-D90 (b)", "independent, same events, day-block D90"),
    ("Statistic", "17 block-D90 (c_pop)", "independent, all events, day-block D90"),
    ("Statistic", "11 pooled P90 (b)", "independent, same events, pooled 90th percentile"),
    ("Statistic", "11 pooled P90 (c_pop)", "independent, all events, pooled 90th percentile"),
    ("Statistic", "18 (a-tail) q90 offset", "shifted by the 90th-percentile offset"),
    ("Matching", "12 (b) tol3_20", "matched within 3 s and 20 km"),
    ("Matching", "12 (b) tol8_40", "matched within 8 s and 40 km"),
    ("Matching", "12 (b) combined", "combined time-distance matching"),
    ("Matching", "12 (b) ambiguous removed", "ambiguous matches removed"),
    ("Depth uncertainty", "14 (b) Niksejel sig_z 2 km", "independent, same events, 2 km depth error"),
    ("Depth uncertainty", "14 (c-pop) Niksejel sig_z 2 km", "independent, all events, 2 km depth error"),
    ("Depth uncertainty", "15 (b-cal) Lange relative", "calibrated with the relative Blanco catalog"),
    ("Depth uncertainty", "16 (a) sig_z 0 in Q2 main", "shifted, our depth errors set to zero"),
]
CAT = {"BELOW": "below", "WITHIN": "within", "MARGINAL": "marginal", "NOT COMPUTABLE": "–", "ABOVE": "above"}


def plain(run):
    """Fallback plain label for a run not in ROWS: control number and gate codes removed."""
    s = re.sub(r"^\d+\s*", "", str(run))
    s = re.sub(r"\([^)]*\)", "", s)
    return s.replace("_", " ").strip() or str(run)


def table(gate):
    dr, ct = gate.decisive(), gate.table("controls")
    parts = [t for t in (dr, ct) if t is not None]
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def make(cfg):
    S.use()
    gate = C.Gate(cfg)
    T = table(gate)
    W = S.COL2
    if T is None:
        fig = S.fig_cm(W, 6.0)
        ax = S.axes_cm(fig, 1.0, 0.6, W - 1.5, 5.0)
        S.stamp(ax, sub="decisive_runs.csv, controls.csv")
        ax.axis("off")
        size = S.save(fig, cfg["out"], NAME)
        return [dict(name=NAME, title="Extended Data Fig. 3 · Every depth source and control", files=[f"{NAME}.pdf",
                     f"{NAME}.png"], size_cm=size, caption="**Robustness of the depth test.** Awaiting the tables.",
                     status="awaiting gate result", gate_inputs=["decisive_runs.csv", "controls.csv"], inputs=[],
                     facts={})]
    runs_present = list(dict.fromkeys(T.run.astype(str)))
    rows = [r for r in ROWS if r[1] in runs_present]
    known = {r[1] for r in ROWS}
    rows += [("Other controls", r, plain(r)) for r in runs_present if r not in known]
    ypos, heads, y, prev = {}, [], 0.0, None
    for g, run, lab in rows:
        if g != prev:
            y += 0.35 if prev is not None else 0.0
            heads.append((y, g))
            y += 0.9
            prev = g
        ypos[run] = y
        y += 1.0
    rh = 0.205
    top, bottom = 0.75, 0.95
    h = rh * (y + 0.5)
    H = top + h + bottom
    fig = S.fig_cm(W, H)
    labw = 5.35
    pw = (W - labw - 0.25 - 1.75 - 1.25) / 2
    axes = {"GP": S.axes_cm(fig, labw, bottom, pw, h), "MFZ": S.axes_cm(fig, labw + pw + 1.75, bottom, pw, h)}
    facts = {}
    for seg, ax in axes.items():
        ax.axvspan(XL[0], 3.0, color=SHADE, lw=0, zorder=0)
        ax.axvline(0, color=S.INK2, lw=0.5)
        for g, run, lab in rows:
            yy = ypos[run]
            q = T[T.run.astype(str).eq(run) & T.seg.eq(seg)].set_index("reading")
            if not len(q):
                continue
            rds = [r for r in ("R1", "R2", "ours") if r in q.index]
            cats = {rd: str(q.loc[rd, "category"]) if pd.notna(q.loc[rd, "category"]) else "" for rd in rds}
            cen, lo, hi, gd = {}, [], [], []
            for rd in rds:
                r = q.loc[rd]
                c = r.get("HSC_800:bias_central", np.nan)
                if not np.isfinite(c):
                    c = r.get("HSC_800:p90", np.nan)
                if cats[rd] == "NOT COMPUTABLE" or not np.isfinite(c):
                    continue
                cen[rd] = float(c)
                lo.append(float(r["HSC_800:q2_5"]))
                hi.append(float(r["HSC_800:q97_5"]))
                g8 = r.get("GDH1_800:bias_central", np.nan)
                if not np.isfinite(g8):
                    g8 = r.get("GDH1_800:p90", np.nan)
                if np.isfinite(g8):
                    gd.append(float(g8))
            if not cen:
                n = q.iloc[0].get("n_events", np.nan)
                msg = (f"n = {int(n)}, below the minimum" if np.isfinite(n) and n > 0 else
                       "too few matched events, below the minimum")
                ax.text(XL[0] + 0.6, yy, msg, fontsize=S.FS["small"] - 0.5, va="center", color=S.INK2)
                facts.setdefault(seg, {})[run] = "not computable"
                continue
            l, hh = max(min(lo), XL[0]), min(max(hi), XL[1])
            ax.plot([l, hh], [yy, yy], color=S.INK, lw=0.6, zorder=3)
            v = list(cen.values())
            if len(v) > 1:
                ax.plot([v[0], v[1]], [yy, yy], color=S.INK, lw=2.2, solid_capstyle="butt", alpha=0.55, zorder=4)
            for rd, c in cen.items():
                ax.plot(c, yy, "o", ms=2.6, mfc=S.INK if rd in ("R1", "ours") else "white", mec=S.INK, mew=0.6,
                        zorder=5)
            for g8 in gd:
                ax.plot(g8, yy, "|", ms=3.6, mew=0.8, color=S.INK2, zorder=4)
            cw = [CAT.get(cats[rd], cats[rd].lower()) for rd in cen]
            word = cw[0] if len(set(cw)) == 1 else " | ".join(cw)
            ax.text(XL[1] + 0.5, yy, word, fontsize=S.FS["small"] - 0.5, va="center", ha="left", clip_on=False,
                    color=S.INK2)
            facts.setdefault(seg, {})[run] = {rd: cats[rd] for rd in cen}
        ax.set_xlim(*XL)
        ax.set_ylim(y - 0.4, -0.7)
        ax.set_yticks(list(ypos.values()))
        ax.set_yticklabels([lab for _, _, lab in rows] if seg == "GP" else [])
        ax.tick_params(axis="y", length=0, labelsize=S.FS["small"] - 0.5, pad=2)
        if seg == "GP":
            for yy, g in heads:
                ax.text(-0.012, yy, g, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=S.FS["small"], fontweight="bold")
        S.clean(ax, left=False, grid_axis="x")
        ax.set_xlabel("D90 − 800 °C isotherm depth (km)")
        ax.set_title(SEG_TITLE[seg], fontsize=S.FS["base"], fontweight="bold", loc="left", pad=3)
    S.letter(axes["GP"], "a", dx=-5.2, dy=0.12)
    S.letter(axes["MFZ"], "b", dx=-0.3, dy=0.12)
    size = S.save(fig, cfg["out"], NAME)
    cap = ("**The depth test under every pre-registered depth source and control.** For **a**, the Gorda plate "
           "interior and **b**, the Mendocino fault zone: median over the 0.5° bins of the base of seismicity (D90) "
           "minus the 800 °C isotherm depth. Dots: half-space cooling (filled: independent depths below sea level; "
           "open: below the seafloor; our own depths filled); ticks: plate model GDH1; thick bar: the range between "
           "the two datum readings; thin bar: 2.5–97.5% of the draws. Grey: within 3 km of the isotherm or above it. "
           "Right: result of each row (sea-level | seafloor reading where they differ). Rows that the rules could not "
           "compute are not drawn; their event count is given. Shifted: our depths shifted by the paired offset to "
           "the independent catalog; calibrated: the independent depths corrected by their median offset to the "
           "absolute (or relative) catalog of Lange et al. (2026) at the Blanco transform. The pooled 90th "
           "percentile is taken over events, without 0.5° bins.")
    return [dict(name=NAME, title="Extended Data Fig. 3 · Every depth source and control", files=[f"{NAME}.pdf",
                 f"{NAME}.png"], size_cm=size, caption=cap, status="complete" if gate.final else
                 "awaiting gate result", gate_inputs=["decisive_runs.csv", "controls.csv"], inputs=[],
                 facts=dict(rows={run: lab for _, run, lab in rows}, results=facts))]
