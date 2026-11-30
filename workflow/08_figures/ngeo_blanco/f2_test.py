"""Fig. 2 (183 mm): the pre-registered test of the Blanco bends gate (D-B118 test 2), read from its outputs.

  a  swarm share M1 per 5 km bin along the transform (bins_primary.csv): eligible bins (>= 30 events) by class, size by
     events; class means (result.json); mean of the 100 time-shuffled catalogs per bin
  b  burstiness of inter-event times per eligible bin, primary-set events (descriptive, computed here from event
     times; not part of the test)
  c  observed Delta against its circular-shift null (shift_null_primary.csv, valid configurations), the two-level
     bootstrap interval and the PASS threshold; below, Delta in the 100 time-shuffled catalogs (draws.npz)
  d  rate adjustment: M1 against events per bin with the class-free quasi-binomial fit (fitted = M1 - resid)
  e  Delta in the necessary checks, the counted controls and the class variants (controls_option_a.csv,
     variants.csv)

No statistic of the test is computed here. A missing output draws an "awaiting gate result" placeholder.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

SR = (-14.0, 366.0)


def zone_shading(ax, cfg, alpha=0.12):
    for b, (lo, hi, lab) in D.zones_primary(cfg).items():
        if lab != "N":
            ax.axvspan(lo, hi, color=N.CLS_COL[lab], alpha=alpha, lw=0, zorder=0)


def burst_bins(cfg):
    ev = D.events_e0(cfg, primary=True)
    edges = np.r_[np.arange(0, 350, 5.0), D.L_BL]
    b = np.clip(np.searchsorted(edges, ev.s.values, side="right") - 1, 0, len(edges) - 2)
    td = (ev.t - ev.t.min()).dt.total_seconds().values / 86400
    out = []
    for k in range(len(edges) - 1):
        t = td[b == k]
        out.append(dict(bin=k, centre=0.5 * (edges[k] + edges[k + 1]), n=len(t),
                        B=D.burstiness(t, nmin=30)))
    return pd.DataFrame(out)


def make(cfg):
    N.use()
    out = cfg["out"]
    W = N.COL2
    xl, wS = 1.25, N.COL2 - 1.25 - 0.45
    ha, hb, hrow = 3.1, 1.25, 4.3
    H = round(0.35 + ha + 0.22 + hb + 1.25 + hrow + 0.75, 2)
    fig = N.fig_cm(W, H)
    res = D.gate(cfg, "result")
    bins = D.gate(cfg, "bins")
    A = res["option_a"] if res else None
    zp = D.zones_primary(cfg)
    facts, missing = {}, []

    # ---------------- a: M1 per bin
    ya = H - 0.35 - ha
    axa = N.axes_cm(fig, xl, ya, wS, ha)
    if bins is None:
        N.placeholder(axa, "swarm share per 5 km bin", D.gate_path(cfg, "bins"))
        missing.append("bins")
    else:
        zone_shading(axa, cfg)
        axa.step(np.r_[bins.bin_lo, bins.bin_hi.iloc[-1]], np.r_[bins.tshuf_mean_M1, bins.tshuf_mean_M1.iloc[-1]],
                 where="post", color="#9a9a9a", lw=0.7, zorder=2)
        ne = bins[~bins.eligible.astype(bool)]
        axa.scatter(ne.centre, ne.M1, s=6, marker="o", facecolors="white", edgecolors="#a0a0a0", linewidths=0.5,
                    zorder=3)
        for c in N.CLS_ORDER:
            g = bins[bins.eligible.astype(bool) & (bins.cls == c)]
            axa.scatter(g.centre, g.M1, s=4 + 0.11 * g.n, marker=N.CLS_MK[c], c=N.CLS_COL[c], edgecolors="white",
                        linewidths=0.4, zorder=4)
        if A:
            hi_ = "R" if A["mean_M1_R"] >= A["mean_M1_N"] else "N"
            for c, key in (("R", "mean_M1_R"), ("N", "mean_M1_N")):
                axa.axhline(A[key], color=N.CLS_COL[c], lw=0.8, ls=(0, (4, 2)), zorder=1)
                up = c == hi_
                S.text_halo(axa, SR[0] + 1, A[key] + (1.0 if up else -1.0), f"mean {c} {A[key]:.1f} %", ha="right",
                            va="bottom" if up else "top", color=N.CLS_COL[c], zorder=6)
        for b, (lo, hi, lab) in zp.items():
            S.text_halo(axa, 0.5 * (lo + hi), 97, b, ha="center", va="top", fs=FS["small"], zorder=6,
                        color=N.CLS_COL[lab] if lab != "N" else INK2, fontweight="bold")
        axa.set_ylim(-3, 100)
        hd = N.cls_handles() + [
            Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec="#a0a0a0", mew=0.5, label="< 30 events (not eligible)"),
            Line2D([], [], color="#9a9a9a", lw=0.7, label="mean of 100 time-shuffled catalogs")]
        axa.legend(handles=hd, loc="upper right", bbox_to_anchor=(1.0, 0.90), ncol=1, fontsize=FS["small"],
                   frameon=False, labelspacing=0.25)
        facts["a"] = dict(eligible=int(bins.eligible.sum()), events=int(bins.n.sum()))
    axa.set_xlim(SR[1], SR[0])
    axa.set_ylabel("swarm share, M1 (%)")
    S.clean(axa, grid_axis="y")
    axa.tick_params(labelbottom=False)
    N.letter(axa, "a", dx=-1.0, dy=0.06)

    # ---------------- b: burstiness (descriptive)
    yb = ya - 0.22 - hb
    axb = N.axes_cm(fig, xl, yb, wS, hb, sharex=axa)
    bb = burst_bins(cfg)
    cls = D.class_maps(cfg).set_index("bin").primary
    zone_shading(axb, cfg)
    for c in N.CLS_ORDER:
        g = bb[np.isfinite(bb.B) & (bb.bin.map(cls) == c)]
        axb.scatter(g.centre, g.B, s=9, marker=N.CLS_MK[c], c=N.CLS_COL[c], edgecolors="white", linewidths=0.35,
                    zorder=4)
    axb.axhline(0, color=INK2, lw=0.5, zorder=1)
    S.text_halo(axb, SR[0] + 1, 0.03, "Poisson", ha="right", va="bottom", color=INK2)
    axb.set_ylim(-0.1, 1.0)
    axb.set_ylabel("burstiness")
    axb.set_xlabel("distance along the transform from the Gorda Ridge, s (km)")
    S.text_halo(axb, 0.005, 0.97, "descriptive, not part of the test", transform=axb.transAxes, ha="left",
                va="top", color=INK2)
    S.clean(axb, grid_axis="y")
    N.letter(axb, "b", dx=-1.0, dy=0.04)
    facts["b"] = dict(bins=int(np.isfinite(bb.B).sum()))

    # ---------------- c: Delta against the circular-shift null and the time shuffle
    yc = yb - 1.25 - hrow
    wc = 5.2
    h_top, h_bot = 2.65, 1.05
    axc = N.axes_cm(fig, xl, yc + h_bot + 0.6, wc, h_top)
    axc2 = N.axes_cm(fig, xl, yc, wc, h_bot, sharex=axc)
    sn = D.gate(cfg, "shift_null")
    draws = D.gate(cfg, "draws")
    xr = (-30, 22)
    if sn is None or A is None:
        N.placeholder(axc, "circular-shift null", D.gate_path(cfg, "shift_null"))
        missing.append("shift_null")
    else:
        v = sn[sn.valid.astype(bool)]
        axc.hist(v.delta.iloc[1:], bins=np.arange(-40, 30, 2.0), color="#c9c9c9", lw=0, zorder=2)
        ymax = axc.get_ylim()[1]
        axc.axvline(A["delta"], color=INK, lw=1.1, zorder=5)
        axc.axvline(10, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=4)
        S.text_halo(axc, 10.6, ymax * 0.95, "PASS needs\nΔ ≥ 10", ha="left", va="top", color=INK2, zorder=6)
        yb_ = ymax * 1.12
        axc.plot([A["boot2_lo"], A["boot2_hi"]], [yb_, yb_], color=INK, lw=1.4, solid_capstyle="butt", zorder=6,
                 clip_on=False)
        axc.plot([A["delta"]], [yb_], marker="o", ms=3.5, color=INK, zorder=7, clip_on=False)
        S.text_halo(axc, A["boot2_hi"] + 1.0, yb_, "bootstrap 95 %", ha="left", va="center", zorder=7)
        S.text_halo(axc, xr[0] + 0.5, ymax * 1.62,
                    f"observed Δ = {A['delta']:.1f} pp (line)\np = {A['p_one']:.2f}, {A['n_valid']} valid configurations",
                    ha="left", va="top", zorder=7)
        axc.set_ylim(0, ymax * 1.63)
        facts["c"] = dict(delta=A["delta"], p=A["p_one"], n_valid=A["n_valid"], LB=A["boot2_lo"], UB=A["boot2_hi"])
    axc.set_ylabel("configurations")
    axc.set_xlim(*xr)
    S.clean(axc)
    axc.tick_params(labelbottom=False)
    if draws is None or A is None:
        N.placeholder(axc2, "time-shuffle draws", D.gate_path(cfg, "draws"))
        missing.append("draws")
    else:
        ts = np.asarray(draws["tshuf"])
        axc2.hist(ts, bins=np.arange(-40, 30, 1.0), color="#9fb8cc", lw=0, zorder=2)
        axc2.axvline(A["delta"], color=INK, lw=1.1, zorder=5)
        axc2.axvline(A["tshuf_p95"], color="#4f7894", lw=0.8, ls=(0, (2, 1.2)), zorder=4)
        S.text_halo(axc2, A["tshuf_p95"] + 0.8, axc2.get_ylim()[1] * 0.95, "95th pct.", ha="left", va="top",
                    color="#4f7894", zorder=6)
        S.text_halo(axc2, xr[0] + 0.8, axc2.get_ylim()[1] * 0.95, f"{len(ts)} time-\nshuffled\ncatalogs",
                    ha="left", va="top", color=INK2, zorder=6)
    axc2.set_ylabel("draws")
    axc2.set_xlabel("Δ = mean M1(R) − mean M1(N) (pp)")
    S.clean(axc2)
    N.letter(axc, "c", dx=-1.0, dy=0.25)

    # ---------------- d: rate adjustment
    xd = xl + wc + 1.45
    wd = 4.6
    axd = N.axes_cm(fig, xd, yc, wd, hrow)
    if bins is None or A is None:
        N.placeholder(axd, "rate adjustment", D.gate_path(cfg, "bins"))
    else:
        el = bins[bins.eligible.astype(bool) & np.isfinite(bins.resid)].copy()
        el["fit"] = el.M1 - el.resid
        o = el.sort_values("n")
        axd.plot(o.n, o.fit, color=INK2, lw=0.9, zorder=3)
        for c in N.CLS_ORDER:
            g = el[el.cls == c]
            axd.scatter(g.n, g.M1, s=12, marker=N.CLS_MK[c], c=N.CLS_COL[c], edgecolors="white", linewidths=0.4,
                        zorder=4)
        axd.set_xscale("log")
        axd.set_xticks([30, 100, 300, 1000])
        axd.xaxis.set_major_formatter(S.plt.FuncFormatter(lambda v, p: f"{v:g}"))
        axd.set_ylim(-3, 100)
        S.text_halo(axd, 0.03, 0.97, f"class-free fit (quasi-binomial,\nlogit M1 ~ log n)\nresidual Δ = "
                    f"{A['resid_delta']:.1f} pp, p = {A['resid_p']:.2f}", transform=axd.transAxes, ha="left",
                    va="top", zorder=6)
        facts["d"] = dict(resid_delta=A["resid_delta"], resid_p=A["resid_p"])
    axd.set_xlabel("events per bin, n")
    axd.set_ylabel("swarm share, M1 (%)")
    S.clean(axd, grid_axis="y")
    N.letter(axd, "d", dx=-1.0, dy=0.25)

    # ---------------- e: controls and variants
    xe = xd + wd + 1.85
    we = W - xe - 0.35
    axe = N.axes_cm(fig, xe, yc, we, hrow)
    ctl = D.gate(cfg, "controls_a")
    var = D.gate(cfg, "variants")
    if ctl is None or A is None:
        N.placeholder(axe, "controls", D.gate_path(cfg, "controls_a"))
        missing.append("controls_a")
    else:
        rng = np.random.default_rng(1)
        groups = [("necessary\nchecks", ctl[ctl.necessary.astype(bool)], "^"),
                  ("counted\ncontrols", ctl[~ctl.necessary.astype(bool)], "o")]
        if var is not None:
            groups.append(("class\nvariants", var.rename(columns={"map": "control"}), "D"))
        for i, (lab, g, mk) in enumerate(groups):
            y = i + rng.uniform(-0.22, 0.22, len(g))
            pos = g.delta > 0
            axe.scatter(g.delta[pos], y[pos.values], s=12, marker=mk, c=INK, edgecolors="white", linewidths=0.3,
                        zorder=4)
            axe.scatter(g.delta[~pos], y[~pos.values], s=12, marker=mk, facecolors="white", edgecolors=INK,
                        linewidths=0.6, zorder=4)
        axe.set_yticks(range(len(groups)))
        axe.set_yticklabels([f"{g[0]}\n(Δ > 0: {int((g[1].delta > 0).sum())} of {len(g[1])})" for g in groups],
                            fontsize=FS["small"])
        axe.set_ylim(len(groups) - 0.5, -0.5)
        axe.axvline(0, color=INK2, lw=0.5)
        axe.axvline(A["delta"], color=INK, lw=1.0, zorder=3)
        axe.axvline(10, color=INK2, lw=0.7, ls=(0, (3, 2)))
        facts["e"] = dict(necessary_pos=int((ctl[ctl.necessary.astype(bool)].delta > 0).sum()),
                          necessary_n=int(ctl.necessary.astype(bool).sum()),
                          counted_pos=int(A["sign_n"]), counted_n=int(A["sign_of"]))
    axe.set_xlim(-22, 16)
    axe.set_xlabel("Δ (pp)")
    S.clean(axe, grid_axis="x")
    axe.tick_params(axis="y", length=0)
    N.letter(axe, "e", dx=-1.75, dy=0.25)

    name = "fig2_blanco_test"
    size = N.save(fig, out, name)
    st = D.gate_status(cfg, D.gate_path(cfg, "result"))
    status = "awaiting gate result" if (missing or not st.startswith("committed")) else "complete"
    if A:
        cap = (
            "Swarm share along the Blanco transform by pre-registered geometry class (gate test D-B118, Blanco bends). "
            f"a, Swarm share M1 (percentage of earthquakes in swarm families) per 5-km bin, primary set (two OBS "
            f"deployments, 2012-09-01 to 2015-09-30); filled symbols: bins with at least 30 events ({facts['a']['eligible']}), "
            "symbol area by number of events; dashed lines: class means over eligible bins "
            f"(R {A['mean_M1_R']:.1f} %, N {A['mean_M1_N']:.1f} %); grey line: mean M1 of 100 time-shuffled catalogs. "
            "b, Burstiness of inter-event times per bin with at least 30 events (descriptive; not part of the "
            "pre-registered test). "
            f"c, Observed Δ = {A['delta']:.1f} pp against the circular-shift null ({A['n_valid']} valid "
            f"configurations; one-sided p = {A['p_one']:.2f}); bar: two-level bootstrap 95 % interval "
            f"({A['boot2_lo']:.1f} to {A['boot2_hi']:.1f} pp); dashed: the PASS threshold of 10 pp. Below: Δ in "
            f"100 time-shuffled catalogs (95th percentile {A['tshuf_p95']:.1f} pp). "
            f"d, M1 against events per bin with the class-free quasi-binomial fit; residual Δ = "
            f"{A['resid_delta']:.1f} pp (p = {A['resid_p']:.2f}). "
            f"e, Δ in the necessary checks ({facts['e']['necessary_pos']} of {facts['e']['necessary_n']} positive), "
            f"the counted controls ({facts['e']['counted_pos']} of {facts['e']['counted_n']} positive) and the class "
            "variants (filled: Δ > 0); vertical line: observed Δ. "
            f"Verdict by the pre-registered truth table (result.json, option a): {A['verdict']}.")
    else:
        cap = ("Swarm share along the Blanco transform by pre-registered geometry class (gate test D-B118, Blanco "
               "bends). Awaiting the gate outputs.")
    return [dict(name=name, size_mm=size, caption=cap, status=status, gate_status=st, missing=missing,
                 panels=facts, kind="main", number="2", title="The pre-registered test",
                 inputs=["result", "bins", "shift_null", "draws", "controls_a", "variants", "events_geom"])]
