"""Extended Data Fig. 1: base of seismicity against every isotherm and velocity variant of Q2, per segment.

Q2 main configuration (groups_main.csv, science/q2-depth-limit): bias = median over the segment's units of D90 minus
the predicted level, with the 95 % interval of the 1,000 draws; shaded |bias| <= 3 km (Q2's tolerance). Variants:
half-space and GDH1 at 350, 600 and 800 C; HSC 600 C below the sediment (basement); transform young-side and old-side
geotherms; the external-data half-space (Tm 1300 C); the 7.5 and 8.0 km/s levels of model v0.4.2.
"""
from __future__ import annotations

import numpy as np

import common as C
import ngeo_style as S

NAME = "ed1_isotherm_variants"
KEYS = [("HSC_350", "half-space 350 °C"), ("HSC_600", "half-space 600 °C"), ("HSC_800", "half-space 800 °C"),
        ("GDH1_350", "GDH1 350 °C"), ("GDH1_600", "GDH1 600 °C"), ("GDH1_800", "GDH1 800 °C"),
        ("HSC_600_basement", "half-space 600 °C, basement"), ("HSC_600_young", "600 °C, young side only"),
        ("HSC_600_old", "600 °C, old side only"), ("EXT_HSC1300_600", "half-space 600 °C, Tm 1,300 °C"),
        ("V7.5", "Vp 7.5 km/s level"), ("V8.0", "Vp 8.0 km/s level")]
SEGS = [("seg:GP", "Gorda plate interior (GP)"), ("seg:MFZ", "Mendocino fault zone (MFZ)"),
        ("seg:GR", "Gorda Ridge (GR)"), ("seg:BL", "Blanco transform (BL)")]


def key_col(k):
    if k.startswith("V"):
        return "#4d4d4d"
    if k.startswith("EXT"):
        return S.ISO_COL[600.0]
    T = float(k.split("_")[1])
    return S.ISO_COL[T]


def make(cfg):
    S.use()
    G = C.q2_table(cfg, "groups_main")
    W = S.COL2
    left, gap, top, bottom = 3.25, 0.25, 0.55, 0.85
    w = (W - left - 0.2 - 3 * gap) / 4
    h = 0.34 * len(KEYS) + 0.3
    H = top + h + bottom
    fig = S.fig_cm(W, H)
    facts = {}
    for i, (g, title) in enumerate(SEGS):
        ax = S.axes_cm(fig, left + i * (w + gap), bottom, w, h)
        sub = G[G.group.eq(g)].set_index("level")
        ax.axvspan(-3, 3, color="#ececec", lw=0, zorder=0)
        ax.axvline(0, color=S.INK, lw=0.5, zorder=1)
        for j, (k, lab) in enumerate(KEYS):
            if k not in sub.index or not np.isfinite(sub.loc[k, "bias"]):
                ax.text(0, j, "no units", fontsize=S.FS["small"] - 0.5, ha="center", va="center", color=S.INK2)
                continue
            r = sub.loc[k]
            col = key_col(k)
            mk = "s" if k.startswith("GDH1") else "D" if k.startswith("V") else "o"
            ax.plot([r.bias_lo95, r.bias_hi95], [j, j], color=col, lw=0.9, zorder=3)
            ax.plot(r.bias, j, mk, ms=3.2, mfc=col, mec="white", mew=0.3, zorder=4)
            facts.setdefault(g, {})[k] = [round(float(r.bias), 2), round(float(r.bias_lo95), 2),
                                          round(float(r.bias_hi95), 2), int(r.n_units)]
        ax.set_ylim(len(KEYS) - 0.4, -0.6)
        ax.set_yticks(range(len(KEYS)))
        ax.set_yticklabels([lab for _, lab in KEYS] if i == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(-15, 30)
        S.clean(ax, left=False, grid_axis="x")
        n_units = int(sub.n_units.max()) if len(sub) else 0
        ax.set_title(f"{title}\n{n_units} units", fontsize=S.FS["small"], loc="left", pad=2, linespacing=1.1)
        ax.set_xlabel("D90 − level (km)")
        S.letter(ax, "abcd"[i], dx=-0.25 if i else -3.1, dy=0.32)
    size = S.save(fig, cfg["out"], NAME)
    g = facts.get("seg:GP", {})
    v75 = g.get("V7.5")
    cap = ("**With our depths, the base of seismicity in the Gorda plate interior and the Mendocino fault zone lies "
           "below every conductive isotherm variant; at the Blanco transform it lies near the 800 °C isotherm.** For "
           "**a**, the "
           "Gorda plate interior, **b**, the Mendocino fault zone, **c**, the Gorda Ridge and **d**, the Blanco "
           "transform: median over the 0.5° bins of D90 minus the predicted depth of each level, with the 95% "
           "interval of 1,000 draws (bootstrap, location Monte Carlo, thermal parameters κ × U(0.8, 1.2), mantle "
           "temperature and plate age varied). Circles: half-space cooling; squares: GDH1; diamonds: the depths "
           "where the P-wave speed of our tomography model reaches 7.5 and 8.0 km s⁻¹"
           + (f" (in the Gorda plate interior the base lies {v75[0]:+.1f} km from the 7.5 km s⁻¹ level)" if v75 else "")
           + ". Grey band: ±3 km. Transform variants use the young-side or the old-side geotherm instead of their "
           "mean; basement: isotherm measured below the sediment; Tm 1,300 °C: the half-space model with a cooler "
           "mantle. The Gorda Ridge bins are discussed in Extended Data Fig. 7.")
    return [dict(name=NAME, title="Extended Data Fig. 1 · Isotherm and velocity variants", files=[f"{NAME}.pdf",
                 f"{NAME}.png"], size_cm=size, caption=cap, status="complete", gate_inputs=[],
                 inputs=["groups_main (Q2)"], facts=facts)]
