"""Extended Data Fig. 3: robustness controls of the gate test (controls.csv, RULES.md section 13.2; read only).

Per segment (GP, MFZ) and control run: D90 - z800 (median over units) for the half-space (circle) and GDH1 (square)
800 C isotherms, central value and 2.5-97.5 % of the draws; one row per datum reading; the run's category on the
right. Controls label a result; they do not change a decisive category except where RULES section 10 says so.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "ed3_controls_coded"
KEYS = [("HSC_800", "o"), ("GDH1_800", "s")]
XL = (-12, 32)


def make(cfg):
    S.use()
    gate = C.Gate(cfg)
    ct = gate.table("controls")
    W = S.COL2
    if ct is None:
        fig = S.fig_cm(W, 6.0)
        ax = S.axes_cm(fig, 1.0, 0.6, W - 1.5, 5.0)
        S.stamp(ax, sub="controls.csv")
        ax.axis("off")
        size = S.save(fig, cfg["out"], NAME)
        return [dict(name=NAME, title="Extended Data Fig. 3 · Gate controls", files=[f"{NAME}.pdf", f"{NAME}.png"],
                     size_cm=size, caption="**Gate-test controls.** Awaiting controls.csv.",
                     status="awaiting gate result", gate_inputs=["controls.csv"], inputs=[], facts={})]
    runs = list(dict.fromkeys(ct.run.astype(str)))

    def num(r):
        t = r.split()[0]
        return (int(t), r) if t.isdigit() else (999, r)
    runs = sorted(runs, key=num)
    rows = []
    for r in runs:
        for rd in dict.fromkeys(ct[ct.run.astype(str).eq(r)].reading.astype(str)):
            rows.append((r, rd))
    rh = 0.205
    h = rh * (len(rows) + 1)
    top, bottom = 0.9, 0.95
    H = min(top + h + bottom, S.MAX_H)
    h = H - top - bottom
    fig = S.fig_cm(W, H)
    labw = 4.6
    pw = (W - labw - 0.3 - 2 * 1.2 - 0.4) / 2
    axes = {"GP": S.axes_cm(fig, labw, bottom, pw, h), "MFZ": S.axes_cm(fig, labw + pw + 1.4, bottom, pw, h)}
    facts = {}
    ypos = {}
    y = 0.0
    prev = None
    for r, rd in rows:
        if prev is not None and r != prev:
            y += 0.35
        ypos[(r, rd)] = y
        y += 1.0
        prev = r
    for seg, ax in axes.items():
        ax.axvspan(XL[0], 3.0, color="#f1e3e1", lw=0, zorder=0)
        ax.axvline(0, color=S.INK, lw=0.5)
        ax.axvline(3.0, color=S.AWAIT, lw=0.6, ls=(0, (3, 2)))
        for (r, rd), yy in ypos.items():
            q = ct[ct.run.astype(str).eq(r) & ct.reading.astype(str).eq(rd) & ct.seg.eq(seg)]
            if not len(q):
                continue
            q = q.iloc[0]
            cat = str(q.get("category", "")) if pd.notna(q.get("category", np.nan)) else ""
            faint = cat == "NOT COMPUTABLE"
            for j, (k, mk) in enumerate(KEYS):
                c, lo, hi = f"{k}:bias_central", f"{k}:q2_5", f"{k}:q97_5"
                if c not in ct.columns or not np.isfinite(q.get(c, np.nan)):
                    p90 = f"{k}:p90"
                    if p90 in ct.columns and np.isfinite(q.get(p90, np.nan)):
                        ax.plot(q[p90], yy + (j - 0.5) * 0.3, mk, ms=2.6, mfc="none", mec=S.INK2, mew=0.6)
                    continue
                al = 0.3 if faint else 1.0
                ax.plot([max(q[lo], XL[0]), min(q[hi], XL[1])], [yy + (j - 0.5) * 0.3] * 2, color=S.INK, lw=0.7,
                        alpha=al)
                ax.plot(q[c], yy + (j - 0.5) * 0.3, mk, ms=2.8, mfc=S.INK if j == 0 else "white", mec=S.INK,
                        mew=0.6, alpha=al)
            short = {"NOT COMPUTABLE": "n.c."}.get(cat, cat.lower())
            ax.text(XL[1] + 0.5, yy, short, fontsize=S.FS["small"] - 0.5, va="center", ha="left", clip_on=False,
                    color=S.AWAIT if cat in ("WITHIN", "MARGINAL") else S.INK2)
            facts.setdefault(seg, {})[f"{r} | {rd}"] = cat
        ax.set_xlim(*XL)
        ax.set_ylim(y - 0.4, -0.7)
        ax.set_yticks(list(ypos.values()))
        ax.set_yticklabels([f"{r} · {rd}" for r, rd in ypos] if seg == "GP" else [])
        ax.tick_params(axis="y", length=0, labelsize=S.FS["small"] - 0.5)
        S.clean(ax, left=False)
        ax.set_xlabel("D90 − 800 °C isotherm depth (km)")
        ax.set_title({"GP": "Gorda plate interior (GP)", "MFZ": "Mendocino fault zone (MFZ)"}[seg],
                      fontsize=S.FS["base"], fontweight="bold", loc="left", pad=3)
    S.letter(axes["GP"], "a", dx=-4.4, dy=0.15)
    S.letter(axes["MFZ"], "b", dx=-0.3, dy=0.15)
    if not gate.final:
        S.provisional_tag(axes["MFZ"], "verdict not committed: provisional", x=1.0, y=1.0 + 0.4 / h, va="bottom")
    size = S.save(fig, cfg["out"], NAME)
    cap = ("**Robustness controls of the depth test.** For each pre-registered control (numbered as in the rules, "
           "section 13.2) and datum reading: D90 minus the 800 °C isotherm depth, median over the segment's units, "
           "for the half-space (filled circle) and GDH1 (open square) models, with 2.5–97.5% of the draws; open "
           "grey symbols: pooled event-normalised P90 (control 11, no interval). Shading: within 3 km of the "
           "isotherm or above. Right: category (below, within, marginal, n.c. not computable). Controls can label "
           "a result but change a decisive category only where the rules say so. Gate test table controls.csv.")
    return [dict(name=NAME, title="Extended Data Fig. 3 · Gate controls", files=[f"{NAME}.pdf", f"{NAME}.png"],
                 size_cm=size, caption=cap, status="complete" if gate.final else "awaiting gate result",
                 gate_inputs=["controls.csv"], inputs=[], facts=facts)]
