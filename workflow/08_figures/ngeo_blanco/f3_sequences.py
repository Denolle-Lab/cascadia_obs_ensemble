"""Fig. 3 (183 mm): contrasting earthquake sequences on the Blanco transform, on the same axes.

Three families of the v6.1 nearest-neighbour clustering, chosen by fixed rules (no hand picking):
  1  the West Blanco swarm of June 2015 (largest Blanco family starting in June 2015; Fig. 6B of the Science Advances
     draft); it lies in the West Blanco Depression, non-releasing (N) under the pre-registered rule
  2  the largest swarm family whose median along-strike position lies in a releasing zone (R), primary window
  3  the largest mainshock-aftershock family on the Blanco Ridge (MAPRIDGES strand D, s 89.8-185.5 km, class N),
     primary window
Rows: along-strike position relative to the family median against time; magnitude against time; cumulative share of
the family's events. Columns share every axis. Top: where the three families lie on the primary class map.
Outcome-independent (examples; no gate statistic).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

T0, T1 = (pd.Timestamp(x, tz="UTC") for x in D.T_OBS)
XLIM = (1e-3, 1e3)          # days since the first event (log); earlier events drawn at the left edge
SR = (-14.0, 366.0)


def class_at(cfg, s):
    for b, (lo, hi, lab) in D.zones_primary(cfg).items():
        if lo <= s <= hi:
            return lab, b
    return "N", ("Blanco Ridge" if 89.8 <= s <= 185.5 else "")


def pick(cfg):
    f = D.blanco_families(cfg)
    f["start_month"] = f.start.dt.strftime("%Y-%m")
    wb = f[f.start_month == "2015-06"].sort_values("n_all").iloc[-1]
    inwin = f.start.between(T0, T1)
    zr = [(lo, hi) for lo, hi, lab in D.zones_primary(cfg).values() if lab == "R"]
    in_r = np.zeros(len(f), bool)
    for lo, hi in zr:
        in_r |= f.s_med.between(lo, hi).values
    sr = f[in_r & inwin & (f.type == "swarm")].sort_values("n_all").iloc[-1]
    br = f[inwin & (f.type == "mainshock-aftershock") & f.s_med.between(89.8, 185.5)].sort_values("n_all").iloc[-1]
    return [("West Blanco swarm", wb), ("Swarm in a releasing zone", sr), ("Blanco Ridge sequence", br)]


def make(cfg):
    N.use()
    out = cfg["out"]
    W = N.COL2
    xl, gapx = 1.3, 0.55
    wc = (W - xl - 0.3 - 2 * gapx) / 3
    htop, h1, h2, h3 = 0.5, 3.0, 1.8, 1.5
    H = round(0.35 + 0.45 + htop + 1.55 + h1 + 0.18 + h2 + 0.18 + h3 + 0.85, 2)
    fig = N.fig_cm(W, H)
    fams = pick(cfg)
    facts = {}

    # ---------------- top: class map with the three families
    ytop = H - 0.35 - 0.45 - htop
    axt = N.axes_cm(fig, xl, ytop, W - xl - 0.3, htop)
    cm_ = D.class_maps(cfg)
    for r in cm_.itertuples():
        axt.add_patch(S.plt.Rectangle((r.bin_lo, 0), r.bin_hi - r.bin_lo, 1, facecolor=N.CLS_COL.get(r.primary, "w"),
                                      edgecolor="white", lw=0.3, alpha=0.85))
    for k, (lab, f) in enumerate(fams):
        axt.annotate(f"{'abc'[k]}", xy=(f.s_med, 1.0), xytext=(f.s_med, 1.9), ha="center", va="bottom",
                     fontsize=FS["small"], fontweight="bold",
                     arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=0.6, color=INK,
                                     shrinkA=0, shrinkB=0), annotation_clip=False)
    for b, (lo, hi, lab) in D.zones_primary(cfg).items():
        axt.text(0.5 * (lo + hi), -0.25, b, ha="center", va="top", fontsize=FS["small"] - 0.5,
                 color=N.CLS_COL[lab] if lab != "N" else INK2)
    axt.set_xlim(SR[1], SR[0])
    axt.set_ylim(0, 1)
    axt.set_yticks([])
    for sp in axt.spines.values():
        sp.set_visible(False)
    axt.tick_params(axis="x", length=2, labelsize=FS["small"], pad=1)
    axt.xaxis.set_ticks_position("top")
    axt.xaxis.set_label_position("top")
    axt.text(-0.005, 1.15, "s (km)", transform=axt.transAxes, ha="right", va="bottom", fontsize=FS["small"])
    axt.text(-0.005, 0.5, "class", transform=axt.transAxes, ha="right", va="center", fontsize=FS["small"])

    y1 = ytop - 1.55 - h1
    y2 = y1 - 0.18 - h2
    y3 = y2 - 0.18 - h3
    rows = []
    for k, (lab, f) in enumerate(fams):
        x0 = xl + k * (wc + gapx)
        e, fr = D.family_events(cfg, f.family_id)
        e = e[np.isfinite(e.M)]
        cls, zone = class_at(cfg, float(f.s_med))
        col = N.CLS_COL[cls]
        t = (e.time - e.time.iloc[0]).dt.total_seconds().to_numpy() / 86400
        ds = (e.s - np.median(e.s)).to_numpy()
        M = e.M.to_numpy()
        keep = t <= XLIM[1]
        t = np.maximum(t, XLIM[0])
        imax = int(np.nanargmax(M))
        before = float((t < t[imax]).mean())
        a1 = N.axes_cm(fig, x0, y1, wc, h1)
        a2 = N.axes_cm(fig, x0, y2, wc, h2, sharex=a1)
        a3 = N.axes_cm(fig, x0, y3, wc, h3, sharex=a1)
        o = np.argsort(M[keep])
        a1.scatter(t[keep][o], ds[keep][o], s=S.msize(M[keep][o], 0.8), c=col, edgecolors="white", linewidths=0.2,
                   alpha=0.9, zorder=3)
        a1.scatter([t[imax]], [ds[imax]], s=70, marker="*", c=S.ACCENT, edgecolors="white", linewidths=0.4, zorder=5)
        a1.set_ylim(-32, 32)
        a1.axhline(0, color=S.GRID, lw=0.4, zorder=0)
        # magnitude against time (stems)
        a2.vlines(t[keep], 0, M[keep], color=col, lw=0.4, alpha=0.8, zorder=2)
        a2.scatter(t[keep], M[keep], s=3, c=col, lw=0, zorder=3)
        a2.scatter([t[imax]], [M[imax]], s=70, marker="*", c=S.ACCENT, edgecolors="white", linewidths=0.4, zorder=5)
        a2.set_ylim(1.0, 6.4)
        # cumulative share
        a3.plot(np.r_[0, t], np.r_[0, np.arange(1, len(t) + 1) / len(t)], color=col, lw=1.0, drawstyle="steps-post")
        a3.axvline(t[imax], color=S.ACCENT, lw=0.6, ls=(0, (2, 1.5)))
        a3.set_ylim(0, 1.02)
        for a in (a1, a2, a3):
            a.set_xscale("log")
            a.set_xlim(XLIM[0] * 0.6, XLIM[1] * 1.6)
            a.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1000])
            a.xaxis.set_major_formatter(S.plt.FuncFormatter(lambda v, p: f"{v:g}"))
            S.clean(a, grid_axis="y")
        a1.tick_params(labelbottom=False)
        a2.tick_params(labelbottom=False)
        a3.set_xlabel("days since the first event")
        a3.minorticks_off()
        if k == 0:
            a1.set_ylabel("along strike from\nthe family median (km)")
            a2.set_ylabel("magnitude")
            a3.set_ylabel("cumulative\nshare of events")
        else:
            for a in (a1, a2, a3):
                a.tick_params(labelleft=False)
        S.mag_legend(a1, 0.62, 0.12, mags=(2, 3, 4, 5), scale=0.8, color="#b8b8b8", title="M") if k == 2 else None
        late = int((t > XLIM[1]).sum())
        typ = "swarm" if fr.type == "swarm" else "mainshock-aftershock"
        title = f"{lab}, {e.time.iloc[0]:%b %Y}"
        a1.text(0.0, 1.0 + 1.0 / h1, title, transform=a1.transAxes, fontsize=FS["base"], fontweight="bold",
                ha="left", va="bottom")
        where = f"{zone + ', ' if zone else ''}{N.CLS_LABEL[cls]}, s = {f.s_med:.0f} km"
        a1.text(0.0, 1.0 + 0.68 / h1, where, transform=a1.transAxes, fontsize=FS["small"], color=col, ha="left",
                va="bottom")
        a1.text(0.0, 1.0 + 0.15 / h1, f"{typ}, {len(e)} events, Mmax {M[imax]:.1f}, "
                f"{fr.duration_all_days:.0f} days;\n{100 * before:.0f} % of the plotted events before the largest",
                transform=a1.transAxes, fontsize=FS["small"], color=INK2, ha="left", va="bottom")
        N.letter(a1, "abc"[k], dx=-0.45 if k else -1.15, dy=1.02)
        rows.append(dict(panel="abc"[k], family_id=int(f.family_id), type=typ, start=str(e.time.iloc[0]),
                         events=int(len(e)), Mmax=round(float(M[imax]), 2), before_largest_pct=round(100 * before, 1),
                         after_day12=late, s_med=round(float(f.s_med), 1), cls=cls, zone=zone,
                         duration_days=round(float(fr.duration_all_days), 1)))
    name = "fig3_blanco_sequences"
    size = N.save(fig, out, name)
    r = rows
    cap = (
        "Contrasting earthquake sequences on the Blanco transform, on the same axes. "
        "Top: positions of the three families on the primary class map. "
        f"a, The West Blanco swarm (family {r[0]['family_id']}, from {r[0]['start'][:10]}; {r[0]['events']} events, "
        f"Mmax {r[0]['Mmax']:.1f}), in the West Blanco Depression, which the pre-registered rule classes "
        "non-releasing. "
        f"b, The largest swarm family centred in a releasing zone in 2012-2015 (family {r[1]['family_id']}, "
        f"{r[1]['zone']}, from {r[1]['start'][:10]}; {r[1]['events']} events). "
        f"c, The largest mainshock-aftershock family on the Blanco Ridge in 2012-2015 (family {r[2]['family_id']}, "
        f"from {r[2]['start'][:10]}; {r[2]['events']} events, Mmax {r[2]['Mmax']:.1f}). "
        "Rows: along-strike position relative to the family median, magnitude and cumulative share of the family's "
        "events against time since its first event (logarithmic; events in the first 1.4 minutes drawn at the left "
        "edge); star: the largest event; share of events before it: "
        f"{r[0]['before_largest_pct']:.0f} %, {r[1]['before_largest_pct']:.0f} % and {r[2]['before_largest_pct']:.0f} %. "
        "Families from the v6.1 nearest-neighbour clustering (all members with a magnitude); symbol size scales with "
        "magnitude; colour and marker by geometry class.")
    return [dict(name=name, size_mm=size, caption=cap, status="complete", panels=rows, kind="main", number="3",
                 title="Contrasting sequences", inputs=["clusters", "class_maps", "basin_extents"])]
