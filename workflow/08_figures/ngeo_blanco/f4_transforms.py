"""Fig. 4 (183 mm): the Blanco against the Mendocino transform.

  a, b  Frohlich (1992) triangle diagrams (Kaverina et al. 1996 projection) of the ComCat moment tensors within 25 km
        of each v2 trace, coloured by Frohlich class, size by Mw: the faulting mix of each transform
  c     Q1 magnitude-ordering diagnostic per segment (Q1 tables, D-B115): observed swarm share against the
        5-95 % range of the magnitude-shuffle null (magnitudes permuted within each clustering region, family trees
        kept, families retyped; 200 draws) and the 95th percentile of the time-shuffle null (100 catalogs)
  d     the same diagnostic inside the Blanco by geometry class (gate secondary S2, result.json), and the swarm share
        of the Mendocino 10 km bins (gate secondary S8, descriptive)

Panels a-c are outcome-independent; d reads the gate outputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

A35 = np.radians(35.26)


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
    # edges: one axis horizontal (plunge 0)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        pl = np.zeros((3, len(phi)))
        pl[a] = np.degrees(np.arcsin(np.cos(phi)))
        pl[b] = np.degrees(np.arcsin(np.sin(phi)))
        h, v = kaverina(*pl)
        ax.plot(h, v, color=INK, lw=0.6, zorder=2)
    # class boundaries: P >= 60 (normal), T >= 50 (thrust), B >= 60 (strike-slip)
    for idx, thr in ((2, 60), (0, 50), (1, 60)):
        r = np.sqrt(1 - np.sin(np.radians(thr)) ** 2)
        others = [k for k in range(3) if k != idx]
        pl = np.zeros((3, len(phi)))
        pl[idx] = thr
        pl[others[0]] = np.degrees(np.arcsin(r * np.cos(phi)))
        pl[others[1]] = np.degrees(np.arcsin(r * np.sin(phi)))
        h, v = kaverina(*pl)
        ax.plot(h, v, color="#9a9a9a", lw=0.5, ls=(0, (2, 1.5)), zorder=2)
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
                   edgecolors="white", linewidths=0.35, zorder=4, alpha=0.9)
    cnt = m.frohlich.value_counts()
    n = len(m)
    txt = ", ".join(f"{c} {100 * cnt.get(c, 0) / n:.0f} %" for c in N.FRO_ORDER[:2]) + ",\n" + \
        ", ".join(f"{c} {100 * cnt.get(c, 0) / n:.0f} %" for c in N.FRO_ORDER[2:])
    ax.text(0.5, 1.40, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=FS["base"],
            fontweight="bold")
    ax.text(0.5, 1.03, f"{n} tensors, {m.time.dt.year.min()}-{m.time.dt.year.max()}\n{txt}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=FS["small"], color=INK2)
    return {c: int(cnt.get(c, 0)) for c in N.FRO_ORDER} | {"n": n}


def make(cfg):
    N.use()
    out = cfg["out"]
    W = N.COL2
    H = 9.2
    fig = N.fig_cm(W, H)
    facts = {}
    # ---------------- a, b: Frohlich triangles
    mb = D.mechanisms(cfg, "BL")
    mm = D.mechanisms(cfg, "MFZ")
    wt = 4.0
    yt = H - 1.85 - 3.5
    axa = N.axes_cm(fig, 0.35, yt, wt, 3.5)
    facts["a"] = ternary_panel(axa, mb, "Blanco transform")
    axb = N.axes_cm(fig, 0.35 + wt + 0.45, yt, wt, 3.5)
    facts["b"] = ternary_panel(axb, mm, "Mendocino transform")
    N.letter(axa, "a", dx=0.1, dy=1.45)
    N.letter(axb, "b", dx=0.1, dy=1.45)
    hd = N.fro_handles(ms=4.2)
    fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.45 / W, (yt - 0.12) / H),
               ncol=4, frameon=False, fontsize=FS["small"], columnspacing=0.9, handletextpad=0.3)
    S.mag_legend(axb, 0.42, -0.13, mags=(4, 5, 6, 7), scale=0.62, color="#b8b8b8", title="Mw")

    # ---------------- c: Q1 magnitude-ordering diagnostic per segment
    seg = D.q1_segments(cfg)
    nul = D.q1_nulls(cfg)
    ms = nul[nul.null == "mshuf"].set_index("unit_id")
    ts = nul[nul.null == "tshuf"].set_index("unit_id")
    keep = [k for k in seg.index if seg.loc[k, "n"] >= 100 and k in ms.index and seg.loc[k, "seg_type_major"] != "other"]
    order = sorted(keep, key=lambda k: seg.loc[k, "swarm_share"])
    xc, wc = 10.45, 3.55
    hc = H - 0.75 - 1.15
    axc = N.axes_cm(fig, xc, 1.15, wc, hc)
    for i, k in enumerate(order):
        hl = k in ("BL", "MFZ")
        tcol = INK if hl else "#6a6a6a"
        axc.plot([ms.loc[k, "null_p05"], ms.loc[k, "null_p95"]], [i, i], color="#cfcfcf", lw=3.2,
                 solid_capstyle="butt", zorder=2)
        axc.plot([ms.loc[k, "null_mean"]] * 2, [i - 0.28, i + 0.28], color="#8a8a8a", lw=0.8, zorder=3)
        if k in ts.index:
            axc.plot([ts.loc[k, "null_p95"]], [i], marker="|", ms=5, mew=0.9, color="#4f7894", zorder=3, ls="")
        axc.plot([seg.loc[k, "swarm_share"]], [i], marker="o", ms=4.6 if hl else 3.6, mfc=tcol, mec="white",
                 mew=0.4, ls="", zorder=5)
    axc.set_yticks(range(len(order)))
    axc.set_yticklabels(order, fontsize=FS["small"])
    for tl, k in zip(axc.get_yticklabels(), order):
        if k in ("BL", "MFZ"):
            tl.set_fontweight("bold")
    axc.set_xlim(-2, 66)
    axc.set_ylim(-0.7, len(order) - 0.3)
    axc.set_xlabel("swarm share (%)")
    S.clean(axc, grid_axis="x")
    axc.tick_params(axis="y", length=0)
    axc.set_title("segments (Q1)", fontsize=FS["base"], pad=4)
    N.letter(axc, "c", dx=-0.85, dy=0.3)
    facts["c"] = {k: dict(obs=float(seg.loc[k, "swarm_share"]), mshuf_p05=float(ms.loc[k, "null_p05"]),
                          mshuf_p95=float(ms.loc[k, "null_p95"]), below=bool(ms.loc[k, "below_p05"]))
                  for k in order}
    hd = [Line2D([], [], color="#cfcfcf", lw=3.2, label="magnitude shuffle, 5-95 %"),
          Line2D([], [], color="#8a8a8a", lw=0.8, label="magnitude shuffle, mean"),
          Line2D([], [], ls="", marker="|", ms=5, mew=0.9, color="#4f7894", label="time shuffle, 95th pct."),
          Line2D([], [], ls="", marker="o", ms=4, mfc=INK, mec="white", label="observed swarm share")]
    fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.45 / W, 1.55 / H), ncol=2, fontsize=FS["small"],
               frameon=False, handlelength=1.6, labelspacing=0.3, columnspacing=1.2,
               title="c, d: swarm share against two nulls", title_fontsize=FS["small"])

    # ---------------- d: the same diagnostic inside the Blanco (gate S2) and Mendocino bins (S8)
    xd = xc + wc + 1.45
    wd = W - xd - 0.3
    axd = N.axes_cm(fig, xd, 1.15, wd, hc)
    res = D.gate(cfg, "result")
    s8 = D.gate(cfg, "s8_mfz")
    missing = []
    if res is None:
        N.placeholder(axd, "magnitude ordering by class (S2)", D.gate_path(cfg, "result"))
        missing.append("result")
    else:
        s2 = res["option_a"]["S2"]
        rows = [("N", "Blanco N bins"), ("R", "Blanco R bins")]
        for i, (c, lab) in enumerate(rows):
            axd.plot([s2[f"{c}_p05"], s2[f"{c}_p95"]], [i, i], color="#cfcfcf", lw=3.2, solid_capstyle="butt",
                     zorder=2)
            axd.plot([s2[f"{c}_mean"]] * 2, [i - 0.28, i + 0.28], color="#8a8a8a", lw=0.8, zorder=3)
            axd.plot([s2[f"{c}_obs"]], [i], marker=N.CLS_MK[c], ms=5.0, mfc=N.CLS_COL[c], mec="white", mew=0.5,
                     ls="", zorder=5)
        labels = [r[1] for r in rows]
        if s8 is not None and len(s8):
            i = len(rows)
            axd.scatter(s8.M1, np.full(len(s8), i) + np.linspace(-0.15, 0.15, len(s8)), s=10, marker="o",
                        c="#6a6a6a", edgecolors="white", linewidths=0.35, zorder=5)
            labels.append("Mendocino\n10 km bins")
        else:
            missing.append("s8_mfz")
        axd.set_yticks(range(len(labels)))
        axd.set_yticklabels(labels, fontsize=FS["small"])
        axd.set_ylim(-0.7, len(labels) - 0.3)
        ok = s2["wording_allowed"]
        S.text_halo(axd, 0.98, 0.985, ("R in its band, N below\nits 5th pct.: " + ("yes" if ok else "no")),
                    transform=axd.transAxes, ha="right", va="top", color=INK2, zorder=6)
        facts["d"] = dict(S2=s2, s8_bins=int(len(s8)) if s8 is not None else 0)
    axd.set_xlim(-2, 66)
    axd.set_xlabel("swarm share (%)")
    S.clean(axd, grid_axis="x")
    axd.tick_params(axis="y", length=0)
    axd.set_title("by class and bin (gate)", fontsize=FS["base"], pad=4)
    N.letter(axd, "d", dx=-1.45, dy=0.3)

    name = "fig4_blanco_mendocino"
    size = N.save(fig, out, name)
    st = D.gate_status(cfg, D.gate_path(cfg, "result"))
    status = "awaiting gate result" if (missing or not st.startswith("committed")) else "complete"
    fa, fb = facts["a"], facts["b"]
    c = facts["c"]
    cap = (
        "The Blanco and Mendocino transforms: faulting mix and magnitude ordering. "
        f"a, b, Frohlich triangle diagrams of the ComCat moment tensors within 25 km of the v2 trace of the Blanco "
        f"({fa['n']} tensors; normal {fa['normal']}, strike-slip {fa['strike-slip']}, thrust {fa['thrust']}, "
        f"oblique {fa['oblique']}) and Mendocino ({fb['n']}; normal {fb['normal']}, strike-slip {fb['strike-slip']}, "
        f"thrust {fb['thrust']}, oblique {fb['oblique']}) transforms; dashed: class limits (P plunge ≥ 60°, T ≥ 50°, "
        "B ≥ 60°); symbol size by Mw. "
        "c, Swarm share of each plate-boundary segment with at least 100 events (Q1, catalog v6.1) against two "
        "nulls: grey bar, 5-95 % range of the swarm share when magnitudes are permuted within each clustering region "
        "and families are retyped (200 draws); blue tick, 95th percentile in 100 time-shuffled catalogs. "
        f"Blanco (BL) {c['BL']['obs']:.1f} % against {c['BL']['mshuf_p05']:.1f}-{c['BL']['mshuf_p95']:.1f} %; "
        f"Mendocino (MFZ) {c['MFZ']['obs']:.1f} % against {c['MFZ']['mshuf_p05']:.1f}-{c['MFZ']['mshuf_p95']:.1f} %. "
        "d, The same diagnostic inside the Blanco: class-mean swarm share of the eligible R and N bins against their "
        "magnitude-shuffle ranges (gate secondary S2), and the swarm share of the Mendocino 10-km bins with at least "
        "30 events (gate secondary S8, no null).")
    return [dict(name=name, size_mm=size, caption=cap, status=status, gate_status=st, missing=missing, panels=facts,
                 kind="main", number="4", title="Blanco against Mendocino",
                 inputs=["focal", "plate_axes", "q1_segments", "q1_nulls", "result", "s8_mfz"])]
