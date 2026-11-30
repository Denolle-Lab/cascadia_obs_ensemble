"""Extended Data (183 mm): example earthquake sequences on the Blanco transform, on the same axes. They show what the
clustering calls a swarm and a mainshock-aftershock sequence; they are not evidence for or against a geometry effect.

Three families of the v6.1 nearest-neighbour clustering, chosen by fixed rules (no hand picking):
  1  the West Blanco swarm of June 2015 (largest Blanco family starting in June 2015); West Blanco Depression,
     non-releasing under the pre-registered rule
  2  the largest swarm family whose median along-strike position lies in a releasing zone, OBS window
  3  the largest mainshock-aftershock family on the Blanco Ridge (MAPRIDGES strand D, s 89.8-185.5 km), OBS window
Rows: along-strike position relative to the family median; magnitude; cumulative share of the family's events; all
against time relative to the largest event on a symmetric logarithmic axis, so the events before the largest show.
Top: the along-strike extent (5-95 %) of each family over the class map.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

T0, T1 = (pd.Timestamp(x, tz="UTC") for x in D.T_OBS)
LINT = 0.01                  # days: linear range of the symmetric log axis
XLIM = (-150.0, 1000.0)
SR = (-14.0, 366.0)
TICKS = [-100, -10, -1, -0.1, 0, 0.1, 1, 10, 100]
TICKLAB = {-100: "-100", -1: "-1", 0: "0", 1: "1", 100: "100"}


def class_at(cfg, s):
    for b, (lo, hi, lab) in D.zones_primary(cfg).items():
        if lo <= s <= hi:
            return lab, N.ZONE_NAME[b]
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
    return [wb, sr, br]


def fmt_t(v, p):
    return TICKLAB.get(int(round(v)) if abs(v) >= 1 or v == 0 else None, "")


def make(cfg):
    N.use()
    out = cfg["out"]
    W = N.COL2
    xl, gapx = 1.3, 0.5
    wc = (W - xl - 0.3 - 2 * gapx) / 3
    htop, h1, h2, h3 = 0.5, 3.0, 1.8, 1.5
    H = round(0.25 + 0.35 + htop + 1.45 + h1 + 0.18 + h2 + 0.18 + h3 + 0.85, 2)
    fig = N.fig_cm(W, H)
    fams = pick(cfg)
    ez, famtab = D.clusters(cfg)

    # ---------------- top: class map with the extent of each family
    ytop = H - 0.25 - 0.35 - htop
    axt = N.axes_cm(fig, xl, ytop, W - xl - 0.3, htop)
    cm_ = D.class_maps(cfg)
    for r in cm_.itertuples():
        axt.add_patch(S.plt.Rectangle((r.bin_lo, 0), r.bin_hi - r.bin_lo, 1, facecolor=N.CLS_COL.get(r.primary, "w"),
                                      edgecolor="white", lw=0.3))
    rows = []
    for k, f in enumerate(fams):
        e, fr = D.family_events(cfg, f.family_id)
        lo, hi = np.percentile(e.s, [5, 95])
        y = -0.45 - 0.42 * k
        axt.plot([lo, hi], [y, y], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
        axt.text(hi + 2, y, "abc"[k], ha="right", va="center", fontsize=FS["small"], clip_on=False,
                 transform=axt.transData, color=INK)
        rows.append(dict(s05=round(float(lo), 1), s95=round(float(hi), 1)))
    for b, (lo, hi, lab) in D.zones_primary(cfg).items():
        axt.text(0.5 * (lo + hi), 0.5, b, ha="center", va="center", fontsize=5.0, fontweight="bold", color="white")
    axt.set_xlim(SR[1], SR[0])
    axt.set_ylim(0, 1)
    axt.set_yticks([])
    for sp in axt.spines.values():
        sp.set_visible(False)
    axt.xaxis.tick_top()
    axt.tick_params(axis="x", length=2, labelsize=FS["small"], pad=1)
    axt.text(-0.005, 0.5, "class", transform=axt.transAxes, ha="right", va="center", fontsize=FS["small"])
    axt.text(-0.005, 1.25, "s (km)", transform=axt.transAxes, ha="right", va="bottom", fontsize=FS["small"])
    axt.text(-0.005, -1.3, "extent\n(5-95 %)", transform=axt.transAxes, ha="right", va="center",
             fontsize=FS["small"] - 0.5, color=INK2)

    y1 = ytop - 1.45 - h1
    y2 = y1 - 0.18 - h2
    y3 = y2 - 0.18 - h3
    facts = []
    for k, f in enumerate(fams):
        x0 = xl + k * (wc + gapx)
        e, fr = D.family_events(cfg, f.family_id)
        e = e[np.isfinite(e.M)]
        cls, zone = class_at(cfg, float(f.s_med))
        col = N.CLS_COL[cls]
        M = e.M.to_numpy()
        imax = int(np.nanargmax(M))
        t = (e.time - e.time.iloc[imax]).dt.total_seconds().to_numpy() / 86400
        ds = (e.s - np.median(e.s)).to_numpy()
        before = float((t < 0).mean())
        a1 = N.axes_cm(fig, x0, y1, wc, h1)
        a2 = N.axes_cm(fig, x0, y2, wc, h2, sharex=a1)
        a3 = N.axes_cm(fig, x0, y3, wc, h3, sharex=a1)
        o = np.argsort(M)
        a1.scatter(t[o], ds[o], s=S.msize(M[o], 0.8), c=col, edgecolors="white", linewidths=0.2, alpha=0.9, zorder=3)
        a1.scatter([0], [ds[imax]], s=70, marker="*", c=S.ACCENT, edgecolors="white", linewidths=0.4, zorder=5)
        a1.set_ylim(-34, 34)
        a1.axhline(0, color=S.GRID, lw=0.4, zorder=0)
        a2.vlines(t, 0, M, color=col, lw=0.4, alpha=0.8, zorder=2)
        a2.scatter(t, M, s=3, c=col, lw=0, zorder=3)
        a2.scatter([0], [M[imax]], s=70, marker="*", c=S.ACCENT, edgecolors="white", linewidths=0.4, zorder=5)
        a2.set_ylim(1.0, 6.4)
        ts = np.sort(t)
        a3.plot(np.r_[XLIM[0], ts], np.r_[0, np.arange(1, len(ts) + 1) / len(ts)], color=col, lw=1.0,
                drawstyle="steps-post")
        a3.axhline(before, color=INK2, lw=0.5, ls=(0, (2, 1.5)))
        S.text_halo(a3, XLIM[0] * 0.9, before + 0.03, f"{100 * before:.0f} % before the largest", ha="left",
                    va="bottom", color=INK2)
        a3.set_ylim(0, 1.02)
        for a in (a1, a2, a3):
            a.axvline(0, color=S.ACCENT, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
            a.set_xscale("symlog", linthresh=LINT, linscale=0.5)
            a.set_xlim(*XLIM)
            a.set_xticks(TICKS)
            a.xaxis.set_major_formatter(S.plt.FuncFormatter(fmt_t))
            a.minorticks_off()
            S.clean(a, grid_axis="y")
        a1.tick_params(labelbottom=False)
        a2.tick_params(labelbottom=False)
        a3.set_xlabel("days from the largest earthquake")
        if k == 0:
            a1.set_ylabel("along strike from the\nfamily median (km)")
            a2.set_ylabel("magnitude, M")
            a3.set_ylabel("cumulative share\nof earthquakes")
        else:
            for a in (a1, a2, a3):
                a.tick_params(labelleft=False)
        if k == 2:
            S.mag_legend(a1, 0.52, 0.12, mags=(2, 3, 4, 5), scale=0.8, color="#9a9a9a", title="M")
        typ = "swarm" if fr.type == "swarm" else "mainshock-aftershock"
        title = f"{zone}: {typ}"
        a1.text(0.0, 1.0 + 0.18 / h1, title, transform=a1.transAxes, fontsize=FS["base"], fontweight="bold",
                ha="left", va="bottom")
        N.letter(a1, "abc"[k], dx=-0.45 if k else -1.15, dy=0.18)
        # first event after the largest (early incompleteness)
        after = np.sort(t[t > 0])
        crit = [c for c, flag in (("no dominant earthquake", fr.S1_no_dominant),
                                  ("at least 20 % of events before the largest", fr.S2_late_peak),
                                  ("deep, chain-like family tree", fr.S3_chain)) if bool(flag)]
        facts.append(dict(panel="abc"[k], family_id=int(f.family_id), type=typ, zone=zone, cls=cls,
                          start=str(e.time.iloc[0])[:10], end=str(e.time.iloc[-1])[:10], events=int(len(e)),
                          Mmax=round(float(M[imax]), 2), M_first=round(float(M[0]), 2),
                          t_largest_days=round(float((e.time.iloc[imax] - e.time.iloc[0]).total_seconds() / 86400), 2),
                          before_largest_pct=round(100 * before, 1),
                          first_after_days=round(float(after[0]), 4) if len(after) else None,
                          span_days=round(float((e.time.iloc[-1] - e.time.iloc[0]).total_seconds() / 86400), 1),
                          s_med=round(float(f.s_med), 1), criteria=crit, dM=round(float(fr.dM), 2),
                          frac_before=round(float(fr.frac_before_largest), 3), **rows[k]))
    name = "ed8_sequences"
    size = N.save(fig, out, name)
    r = facts
    cut = pd.Timestamp(D.T_X9[1])
    c_spans_change = pd.Timestamp(r[2]["start"]) < cut.tz_localize(None) < pd.Timestamp(r[2]["end"])
    cap = (
        "Example sequences on the Blanco transform: what the clustering calls a swarm and a mainshock-aftershock "
        "sequence. Families were chosen by fixed rules and illustrate the labels; they are not evidence for or "
        "against a geometry effect. Top: along-strike extent (5-95 %) of each family over the class map. "
        f"a, West Blanco Depression, from {r[0]['start']} ({r[0]['events']} earthquakes with a magnitude; largest "
        f"M {r[0]['Mmax']:.1f}). It begins with an M {r[0]['M_first']:.1f}, has its largest earthquake "
        f"{r[0]['t_largest_days']:.2f} days later and spans {r[0]['s95'] - r[0]['s05']:.0f} km along strike; the "
        f"clustering calls it a swarm because the two largest earthquakes differ by {r[0]['dM']:.2f} magnitude units "
        f"(no dominant earthquake), {100 * r[0]['frac_before']:.0f} % of its members above the completeness magnitude "
        "precede the largest, and its family tree is " + ("deep and chain-like" if len(r[0]["criteria"]) == 3 else
                                                           "not chain-like")
        + (" (all three criteria met; two make a swarm). " if len(r[0]["criteria"]) == 3 else
           f" ({len(r[0]['criteria'])} of the three criteria met; two make a swarm). ")
        + f"b, Cascadia Depression (releasing), from {r[1]['start']} ({r[1]['events']} earthquakes; largest "
        f"M {r[1]['Mmax']:.1f}): the largest swarm family centred in a releasing zone in 2012-2015. "
        f"c, Blanco Ridge, from {r[2]['start']} ({r[2]['events']} earthquakes; largest M {r[2]['Mmax']:.1f}): the "
        f"largest mainshock-aftershock family there in 2012-2015. It spans {r[2]['span_days']:.0f} days"
        + (", across the October 2013 change of OBS deployment," if c_spans_change else "")
        + f" and its first recorded aftershock follows the mainshock by {24 * 60 * r[2]['first_after_days']:.0f} "
        "minutes, so the earliest aftershocks are incomplete. "
        "Rows: along-strike position relative to the family median, magnitude M (the catalog's preferred magnitude: "
        "local magnitude, or moment magnitude where available) and cumulative share of the family's earthquakes, "
        f"against time from the largest earthquake (star; symmetric logarithmic axis, linear within ±{LINT:g} days). "
        f"Share of earthquakes before the largest: {r[0]['before_largest_pct']:.0f} %, {r[1]['before_largest_pct']:.0f} % "
        f"and {r[2]['before_largest_pct']:.0f} %. Symbol size scales with magnitude; colour by geometry class.")
    return [dict(name=name, size_mm=size, caption=cap, status="complete", panels=facts, kind="ed", number="8",
                 title="Example sequences", inputs=["clusters", "class_maps", "basin_extents"])]
