"""Extended Data (183 mm): ComCat moment tensors of the Blanco and Mendocino transforms.

  a, b  Frohlich (1992) triangle diagrams (Kaverina et al. 1996 projection) of the ComCat moment tensors within 25 km
        of each adopted trace, by Frohlich class (own glyphs), size by Mw, semi-transparent against overplotting
  c     the Blanco tensors along strike: magnitude against s, over the class map
  d     normal-faulting share of the tensors in releasing and non-releasing zones (gate secondary S1, result.json),
        all tensors and before 2010
The faulting mix is described with counts only; the tensors span 1994-2026 while the seismicity of the test spans
2012-2015.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

A35 = np.radians(35.26)
SR = (-14.0, 366.0)


def kaverina(plT, plB, plP):
    """Frohlich triangle coordinates (Kaverina et al. 1996) from the plunges (degrees) of T, B and P."""
    dT, dB, dP = (np.radians(np.asarray(x, float)) for x in (plT, plB, plP))
    z = np.arctan2(np.sin(dT), np.sin(dP)) - np.pi / 4
    den = np.sin(A35) * np.sin(dB) + np.cos(A35) * np.cos(dB) * np.cos(z)
    h = np.cos(dB) * np.sin(z) / den
    v = (np.cos(A35) * np.sin(dB) - np.sin(A35) * np.cos(dB) * np.cos(z)) / den
    return h, v


def triangle(ax):
    phi = np.linspace(0, np.pi / 2, 60)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        pl = np.zeros((3, len(phi)))
        pl[a] = np.degrees(np.arcsin(np.cos(phi)))
        pl[b] = np.degrees(np.arcsin(np.sin(phi)))
        h, v = kaverina(*pl)
        ax.plot(h, v, color=INK, lw=0.6, zorder=2)
    for idx, thr in ((2, 60), (0, 50), (1, 60)):
        r = np.sqrt(1 - np.sin(np.radians(thr)) ** 2)
        others = [k for k in range(3) if k != idx]
        pl = np.zeros((3, len(phi)))
        pl[idx] = thr
        pl[others[0]] = np.degrees(np.arcsin(r * np.cos(phi)))
        pl[others[1]] = np.degrees(np.arcsin(r * np.sin(phi)))
        h, v = kaverina(*pl)
        ax.plot(h, v, color="#8a8a8a", lw=0.5, ls=(0, (2, 1.5)), zorder=2)
    for txt, (x, y), kw in (("strike-slip", (0, 1.414), dict(ha="center", va="bottom")),
                            ("normal", (-1.2247, -0.707), dict(ha="center", va="top")),
                            ("thrust", (1.2247, -0.707), dict(ha="center", va="top"))):
        ax.text(x, y + (0.06 if kw["va"] == "bottom" else -0.07), txt, fontsize=FS["small"], color=INK2, **kw)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-0.98, 1.62)
    ax.set_aspect(1)
    ax.axis("off")


def ternary_panel(ax, m, title):
    triangle(ax)
    h, v = kaverina(m.plT, m.plB, m.plP)
    o = np.argsort(-m.Mw.to_numpy())
    for i in o:
        r = m.iloc[i]
        ax.scatter(h[i], v[i], s=S.msize(r.Mw, 0.62), marker=N.FRO_MK[r.frohlich], c=N.FRO_COL[r.frohlich],
                   edgecolors=N.FRO_EC[r.frohlich], linewidths=0.3, zorder=4, alpha=0.55)
    cnt = m.frohlich.value_counts()
    n = len(m)
    txt = ", ".join(f"{c} {cnt.get(c, 0)}" for c in N.FRO_ORDER)
    ax.text(0.5, 1.30, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=FS["base"],
            fontweight="bold")
    ax.text(0.5, 1.04, f"{n} tensors, {m.time.dt.year.min()}-{m.time.dt.year.max()}\n{txt}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=FS["small"], color=INK2)
    return {c: int(cnt.get(c, 0)) for c in N.FRO_ORDER} | {"n": n, "years": [int(m.time.dt.year.min()),
                                                                             int(m.time.dt.year.max())]}


def make(cfg):
    N.use()
    out = cfg["out"]
    W = N.COL2
    H = 10.2
    fig = N.fig_cm(W, H)
    facts = {}
    mb = D.mechanisms(cfg, "BL")
    mm = D.mechanisms(cfg, "MFZ")
    wt = 4.0
    yt = H - 1.45 - 3.5
    axa = N.axes_cm(fig, 0.35, yt, wt, 3.5)
    facts["a"] = ternary_panel(axa, mb, "Blanco transform")
    axb = N.axes_cm(fig, 0.35 + wt + 0.35, yt, wt, 3.5)
    facts["b"] = ternary_panel(axb, mm, "Mendocino transform")
    N.letter(axa, "a", dx=0.1, dy=1.15)
    N.letter(axb, "b", dx=0.1, dy=1.15)
    fig.legend(handles=N.fro_handles(ms=4.2), loc="upper left", bbox_to_anchor=(0.5 / W, (yt - 0.02) / H), ncol=4,
               frameon=False, fontsize=FS["small"], columnspacing=0.9, handletextpad=0.3)
    S.mag_legend(axb, 0.55, -0.27, mags=(4, 5, 6, 7), scale=0.62, color="#9a9a9a", title="Mw")

    # ---------------- d: normal faulting by class (S1)
    res = D.gate(cfg, "result")
    axd = N.axes_cm(fig, 10.9, yt + 0.4, W - 10.9 - 0.4, 3.9)
    missing = []
    if res is None:
        N.placeholder(axd, "normal faulting by class", D.gate_path(cfg, "result"))
        missing.append("result")
    else:
        sec = res["secondary"]
        for i, (k, lab) in enumerate((("S1_all", "all tensors"), ("S1_pre2010", "before 2010"))):
            d = sec[k]
            for j, c in enumerate(("R", "N")):
                v = 100 * d[f"share_{c}"]
                x = i * 2.6 + j
                axd.plot([x], [v], marker=N.CLS_MK[c], ms=5.5, color=N.CLS_COL[c], mec="white", mew=0.4, ls="")
                axd.text(x, v + 5, f"{d[f'{c}_normal']} of {d[f'{c}_total']}", ha="center", va="bottom",
                         fontsize=FS["small"])
            axd.text(i * 2.6 + 0.5, -4, f"{lab}\nFisher p = {d['p_fisher_two']:.3f}", ha="center", va="top",
                     fontsize=FS["small"], clip_on=False)
        axd.set_xticks([])
        axd.set_xlim(-0.7, 4.3)
        axd.set_ylim(0, 100)
        axd.set_ylabel("normal faulting\n(% of tensors in the class)")
        axd.legend(handles=N.cls_handles(("R", "N"), ms=4.5), loc="upper left", fontsize=FS["small"], frameon=False)
        S.clean(axd, grid_axis="y")
        facts["d"] = {k: sec[k] for k in ("S1_all", "S1_pre2010")}
    N.letter(axd, "d", dx=-1.3, dy=0.1)

    # ---------------- c: Blanco tensors along strike
    axc = N.axes_cm(fig, 1.25, 0.95, W - 1.25 - 0.4, 2.6)
    cm_ = D.class_maps(cfg)
    for r in cm_.itertuples():
        axc.add_patch(S.plt.Rectangle((r.bin_lo, 3.55), r.bin_hi - r.bin_lo, 0.18,
                                      facecolor=N.CLS_COL.get(r.primary, "white"), edgecolor="white", lw=0.3,
                                      clip_on=False))
    tb = pd.read_csv(cfg.path("comcat_blanco"))
    for fro in N.FRO_ORDER:
        g = tb[tb.frohlich == fro]
        axc.scatter(g.s, g.mag, s=16, marker=N.FRO_MK[fro], c=N.FRO_COL[fro], edgecolors=N.FRO_EC[fro],
                    linewidths=0.35, zorder=4 if fro != "strike-slip" else 3, alpha=0.85)
    axc.set_ylim(3.55, 6.6)
    axc.set_xlim(SR[1], SR[0])
    axc.set_ylabel("magnitude (ComCat)")
    axc.set_xlabel("distance along the Blanco transform from the Gorda Ridge, s (km)")
    S.clean(axc, grid_axis="y")
    for b, (lo, hi, lab) in D.zones_primary(cfg).items():
        axc.text(0.5 * (lo + hi), 6.62, b, ha="center", va="bottom", fontsize=FS["small"] - 0.5,
                 color=N.CLS_COL[lab] if lab != "X" else INK2)
    N.letter(axc, "c", dx=-1.0, dy=0.25)
    facts["c"] = dict(tensors=int(len(tb)), classes=tb.frohlich.value_counts().to_dict(),
                      years=[int(tb.year.min()), int(tb.year.max())])

    name = "ed9_mechanisms"
    size = N.save(fig, out, name)
    st = D.gate_status(cfg, D.gate_path(cfg, "result"))
    status = "awaiting gate result" if (missing or not st.startswith("committed")) else "complete"
    fa, fb = facts["a"], facts["b"]
    cap = (
        "Moment tensors of the Blanco and Mendocino transforms. "
        f"a, b, Frohlich triangle diagrams of the ComCat moment tensors within 25 km of the trace of the Blanco "
        f"({fa['n']} tensors, {fa['years'][0]}-{fa['years'][1]}: normal {fa['normal']}, strike-slip "
        f"{fa['strike-slip']}, thrust {fa['thrust']}, oblique {fa['oblique']}) and Mendocino ({fb['n']}, "
        f"{fb['years'][0]}-{fb['years'][1]}: {fb['normal']}, {fb['strike-slip']}, {fb['thrust']}, {fb['oblique']}) "
        "transforms; dashed: class limits (P plunge ≥ 60°, T ≥ 50°, B ≥ 60°); size by Mw; symbols are "
        "semi-transparent so overlapping tensors darken. The tensors span three decades, whereas the earthquakes of "
        "the test span 2012-2015. "
        f"c, The {facts['c']['tensors']} Blanco tensors along strike by Frohlich class, over the class map (top strip); "
        "ComCat epicentres lie north of the trace (Extended Data Fig. 1). "
        "d, Normal-faulting tensors in releasing and non-releasing zones"
        + (f" (all: {facts['d']['S1_all']['R_normal']} of {facts['d']['S1_all']['R_total']} against "
           f"{facts['d']['S1_all']['N_normal']} of {facts['d']['S1_all']['N_total']}, Fisher p = "
           f"{facts['d']['S1_all']['p_fisher_two']:.3f}; before 2010: {facts['d']['S1_pre2010']['R_normal']} of "
           f"{facts['d']['S1_pre2010']['R_total']} against {facts['d']['S1_pre2010']['N_normal']} of "
           f"{facts['d']['S1_pre2010']['N_total']}, p = {facts['d']['S1_pre2010']['p_fisher_two']:.3f})"
           if "d" in facts else "")
        + "; a check that the classes match the faulting, made with offset teleseismic epicentres.")
    return [dict(name=name, size_mm=size, caption=cap, status=status, gate_status=st, missing=missing, panels=facts,
                 kind="ed", number="9", title="Moment tensors of the Blanco and Mendocino transforms",
                 inputs=["focal", "plate_axes", "comcat_blanco", "class_maps", "result"])]
