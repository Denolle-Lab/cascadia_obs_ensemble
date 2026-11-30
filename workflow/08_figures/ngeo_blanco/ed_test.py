"""Extended Data (183 mm): the pre-registered test of the Blanco bends gate (D-B118 test 2), read from its outputs.

  a  swarm share per 5 km bin along the transform (bins_primary.csv): eligible bins (>= 30 events) by class, area by
     events (size key); number of swarm families per bin (labels of the test, matched to n_swarm in every bin);
     class means (result.json); mean of the 100 time-shuffled catalogs per bin (not a null band); post hoc: mean of the
     eligible bins in four along-strike ranges (verification.json east_west). Per-bin family-bootstrap intervals are
     not written by the gate yet (bins_primary_boot.csv): a stamped note marks their place.
  b  observed Delta against the circular-shift null (shift_null_primary.csv, valid configurations); the null's 95th
     percentile (verification.json null.p95), the PASS threshold and, in their own strip, the registered two-level
     bootstrap interval (result.json) and the post-hoc zone-block bootstrap interval (verification.json)
  c  Delta in the 100 time-shuffled catalogs (draws.npz) against the observed Delta
  d  rate adjustment: swarm share against events per bin with the class-free quasi-binomial fit (fitted = M1 - resid)

No statistic of the test is computed here. A missing output draws an "awaiting gate result" placeholder.
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

SR = (-14.0, 366.0)
POSTHOC = "#7a4f9a"          # post-hoc overlays (one colour, never a class colour)


def area(n):
    return 4 + 0.11 * np.asarray(n, float)


def zone_shading(ax, cfg, alpha=0.12):
    for b, (lo, hi, lab) in D.zones_primary(cfg).items():
        if lab != "N":
            ax.axvspan(lo, hi, color=N.CLS_COL[lab], alpha=alpha, lw=0, zorder=0)


def make(cfg):
    N.use()
    out = cfg["out"]
    W = N.COL2
    xl, wS = 1.25, N.COL2 - 1.25 - 0.45
    ha, hrow = 4.1, 4.6
    hfam = 0.32
    H = round(0.25 + hfam + 0.12 + ha + 1.35 + hrow + 0.8, 2)
    fig = N.fig_cm(W, H)
    res = D.gate(cfg, "result")
    ver = D.gate(cfg, "verification")
    bins = D.gate(cfg, "bins")
    boot = D.gate(cfg, "bins_boot")
    A = res["option_a"] if res else None
    zp = D.zones_primary(cfg)
    facts, missing = {}, []

    # ---------------- a: swarm share per bin
    ya = H - 0.25 - hfam - 0.12 - ha
    axa = N.axes_cm(fig, xl, ya, wS, ha)
    axf = N.axes_cm(fig, xl, ya + ha + 0.12, wS, hfam, sharex=axa)
    if bins is None:
        N.placeholder(axa, "swarm share per 5 km bin", D.gate_path(cfg, "bins"))
        missing.append("bins")
    else:
        zone_shading(axa, cfg)
        axa.step(np.r_[bins.bin_lo, bins.bin_hi.iloc[-1]], np.r_[bins.tshuf_mean_M1, bins.tshuf_mean_M1.iloc[-1]],
                 where="post", color="#8a8a8a", lw=0.7, zorder=2)
        el = bins.eligible.astype(bool)
        ne = bins[~el]
        axa.scatter(ne.centre, ne.M1, s=6, marker="o", facecolors="white", edgecolors="#8a8a8a", linewidths=0.5,
                    zorder=3)
        for c in N.CLS_ORDER:
            g = bins[el & (bins.cls == c)]
            axa.scatter(g.centre, g.M1, s=area(g.n), marker=N.CLS_MK[c], c=N.CLS_COL[c], edgecolors="white",
                        linewidths=0.4, zorder=4)
        if boot is not None:
            g = boot.merge(bins[["bin", "centre"]], on="bin")
            axa.vlines(g.centre, g.M1_lo, g.M1_hi, color=INK, lw=0.5, zorder=3.5)
        else:
            missing.append("bins_boot")
            S.text_halo(axa, 0.995, 0.60, "per-bin family-bootstrap intervals:\nAWAITING GATE RESULT "
                        "(bins_primary_boot.csv)", transform=axa.transAxes, ha="right", va="top", color="#8a4b00",
                        fontweight="bold", zorder=7)
        # swarm families per bin (labels of the test; n_swarm matched in data.events_labelled)
        nfam = D.swarm_families_per_bin(cfg)
        for r in bins[el].itertuples():
            k = int(nfam.loc[r.bin])
            axf.text(r.centre, 0.5, f"{k}", ha="center", va="center", fontsize=5.0,
                     color=INK if k else "#8a8a8a")
        axf.set_ylim(0, 1)
        axf.set_yticks([])
        for sp in axf.spines.values():
            sp.set_visible(False)
        axf.tick_params(axis="x", bottom=False, labelbottom=False)
        axf.text(-0.006, 0.5, "swarm\nfamilies", transform=axf.transAxes, ha="right", va="center",
                 fontsize=5.0, color=INK2, linespacing=0.95)
        if A:
            for c, key, dy in (("R", "mean_M1_R", -1.0), ("N", "mean_M1_N", 1.0)):
                axa.axhline(A[key], color=N.CLS_COL[c], lw=0.8, ls=(0, (4, 2)), zorder=1)
                S.text_halo(axa, SR[0] + 1, A[key] + dy, f"mean, {N.CLS_SHORT[c]} {A[key]:.1f} %", ha="right",
                            va="bottom" if dy > 0 else "top", color=N.CLS_COL[c], zorder=6)
        if ver:
            ew = ver["east_west"]["ranges"]
            lab_s = {"0-90": 74.0, "90-180": 140.0, "180-255": 207.0, "255-352": 292.0}
            for k, v in ew.items():
                lo, hi = (float(x) for x in k.split("-"))
                hi = min(hi, D.L_BL)
                axa.plot([lo, hi], [v["mean_M1"]] * 2, color=POSTHOC, lw=1.6, solid_capstyle="butt", zorder=5,
                         alpha=0.9)
                S.text_halo(axa, lab_s.get(k, 0.5 * (lo + hi)), v["mean_M1"] + 1.5, f"{v['mean_M1']:.1f} %",
                            ha="center", va="bottom", color=POSTHOC, zorder=6, fontweight="bold")
            facts["east_west"] = {k: round(v["mean_M1"], 2) for k, v in ew.items()}
            facts["spearman"] = round(ver["east_west"]["spearman_s_M1"], 2)
        for b, (lo, hi, lab) in zp.items():
            S.text_halo(axa, 0.5 * (lo + hi), 96, b, ha="center", va="top", fs=FS["small"], zorder=6,
                        color=N.CLS_COL[lab] if lab != "X" else INK2, fontweight="bold")
        axa.set_ylim(-3, 100)
        hd = N.cls_handles() + [
            Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec="#8a8a8a", mew=0.5,
                   label="< 30 earthquakes (not eligible)"),
            Line2D([], [], color="#8a8a8a", lw=0.7, label="mean of 100 time-shuffled catalogs"),
            Line2D([], [], color=POSTHOC, lw=1.6, label="post hoc: mean of eligible bins in four ranges")]
        axa.legend(handles=hd, loc="upper right", bbox_to_anchor=(0.80, 0.90), ncol=2, fontsize=FS["small"],
                   frameon=True, framealpha=0.92, edgecolor="none", labelspacing=0.25, columnspacing=1.0)
        N.size_key(axa, 0.835, 0.83, ns=(30, 100, 300, 800), area=area, title="earthquakes per bin", dx=0.042)
        facts["a"] = dict(eligible=int(el.sum()), events=int(bins.n.sum()),
                          swarm_families_eligible=int(sum(int(nfam.loc[b]) for b in bins[el].bin)))
    axa.set_xlim(SR[1], SR[0])
    axa.set_ylabel("swarm share (% of earthquakes\nin swarm families)")
    axa.set_xlabel("distance along the transform from the Gorda Ridge, s (km)")
    S.clean(axa, grid_axis="y")
    N.letter(axa, "a", dx=-1.0, dy=0.12 + hfam)

    # ---------------- b: Delta against the circular-shift null, with both intervals
    yb = ya - 1.35 - hrow
    wb = 9.6
    h_hist, h_int, h_ts = 2.3, 1.05, 0.85
    axb = N.axes_cm(fig, xl, yb + h_ts + 0.25 + h_int + 0.1, wb, h_hist)
    axi = N.axes_cm(fig, xl, yb + h_ts + 0.25, wb, h_int, sharex=axb)
    axc = N.axes_cm(fig, xl, yb, wb, h_ts, sharex=axb)
    sn = D.gate(cfg, "shift_null")
    draws = D.gate(cfg, "draws")
    xr = (-32, 30)
    if sn is None or A is None or ver is None:
        N.placeholder(axb, "circular-shift null", D.gate_path(cfg, "shift_null"))
        missing.append("shift_null")
    else:
        v = sn[sn.valid.astype(bool)]
        axb.hist(v.delta, bins=np.arange(-40, 34, 2.0), color="#c9c9c9", lw=0, zorder=2)
        ymax = axb.get_ylim()[1] * 1.6
        p95 = ver["null"]["p95"]
        axb.axvline(A["delta"], color=INK, lw=1.1, zorder=5)
        axb.axvline(10, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=4)
        axb.axvline(p95, color="#1f5f99", lw=0.8, ls=(0, (1.2, 1.2)), zorder=4)
        S.text_halo(axb, A["delta"] - 0.8, ymax * 0.97, f"observed\nΔ = {A['delta']:.1f} pp\np = {A['p_one']:.2f}",
                    ha="right", va="top", zorder=7)
        S.text_halo(axb, 9.4, ymax * 0.97, "PASS needs\nΔ ≥ 10 pp", ha="right", va="top", color=INK2, zorder=6)
        S.text_halo(axb, p95 + 0.7, ymax * 0.97, f"95th pct.\n{p95:.1f} pp:\nneeded for\np ≤ 0.05", ha="left",
                    va="top", color="#1f5f99", zorder=6)
        axb.set_ylim(0, ymax)
        facts["b"] = dict(delta=A["delta"], p=A["p_one"], p_two=A["p_two"], n_valid=A["n_valid"],
                          null_p95=p95, boot2=[A["boot2_lo"], A["boot2_hi"]],
                          zone_block=[ver["zone_block_bootstrap"]["lo"], ver["zone_block_bootstrap"]["hi"]],
                          zone_block_frac_ge10=ver["zone_block_bootstrap"]["frac_ge_10"],
                          rho_adjacent=ver["prereg_bootstrap"]["rho_adjacent"])
        # interval strip
        zb = ver["zone_block_bootstrap"]
        rows = [(f"registered: two-level bootstrap 95 % (bins resampled as independent)", A["boot2_lo"], A["boot2_hi"],
                 INK, "-"),
                (f"post hoc: zone-block bootstrap 95 % (3 releasing zones, 9 non-releasing stretches)", zb["lo"], zb["hi"], POSTHOC,
                 "-")]
        for i, (lab, lo, hi, col, ls) in enumerate(rows):
            axi.plot([lo, hi], [i, i], color=col, lw=1.6, solid_capstyle="butt", zorder=4)
            axi.plot([A["delta"]], [i], marker="o", ms=3.4, color=col, zorder=5)
            S.text_halo(axi, hi + 1.0, i, f"{lo:.1f} to {hi:+.1f} pp", ha="left", va="center", color=col, zorder=6)
            S.text_halo(axi, xr[0] + 0.3, i - 0.22, lab.replace("\n", " "), ha="left", va="bottom", color=col,
                        zorder=6)
        axi.set_yticks([])
        axi.set_ylim(len(rows) - 0.45, -0.75)
        for x, c, ls in ((10, INK2, (0, (3, 2))), (A["delta"], INK, "-"), (0, "#b5b5b5", "-")):
            axi.axvline(x, color=c, lw=0.6, ls=ls, zorder=2)
    axb.set_ylabel("configurations")
    axb.set_xlim(*xr)
    S.clean(axb)
    axb.tick_params(labelbottom=False)
    S.clean(axi, left=False)
    axi.tick_params(axis="x", labelbottom=False)
    axi.tick_params(axis="y", length=0)
    if draws is None or A is None:
        N.placeholder(axc, "time-shuffle draws", D.gate_path(cfg, "draws"))
        missing.append("draws")
    else:
        ts = np.asarray(draws["tshuf"])
        axc.hist(ts, bins=np.arange(-40, 34, 1.0), color="#9fb8cc", lw=0, zorder=2)
        axc.axvline(A["delta"], color=INK, lw=1.1, zorder=5)
        axc.axvline(A["tshuf_p95"], color="#1f5f99", lw=0.8, ls=(0, (2, 1.2)), zorder=4)
        S.text_halo(axc, A["tshuf_p95"] + 0.8, axc.get_ylim()[1] * 0.95, f"95th pct. {A['tshuf_p95']:.1f} pp",
                    ha="left", va="top", color="#1f5f99", zorder=6)
        S.text_halo(axc, xr[0] + 0.8, axc.get_ylim()[1] * 0.95, f"{len(ts)} time-shuffled\ncatalogs",
                    ha="left", va="top", color=INK2, zorder=6)
        facts["c"] = dict(tshuf_mean=A["tshuf_mean"], tshuf_p95=A["tshuf_p95"], n=int(len(ts)))
    axc.set_ylabel("catalogs")
    axc.set_xlabel("Δ = mean swarm share, releasing − non-releasing (pp)")
    S.clean(axc)
    N.letter(axb, "b", dx=-1.0, dy=0.12)
    N.letter(axc, "c", dx=-1.0, dy=0.05)

    # ---------------- d: rate adjustment
    xd = xl + wb + 1.75
    wd = W - xd - 0.35
    axd = N.axes_cm(fig, xd, yb, wd, hrow)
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
        S.text_halo(axd, 0.03, 0.97, f"class-free fit (quasi-binomial,\nlogit share ~ log n)\nresidual Δ = "
                    f"{A['resid_delta']:.1f} pp, p = {A['resid_p']:.2f}", transform=axd.transAxes, ha="left",
                    va="top", zorder=6)
        facts["d"] = dict(resid_delta=A["resid_delta"], resid_p=A["resid_p"], slope=A["rate_fit_slope_logn"])
    axd.set_xlabel("earthquakes per bin, n")
    axd.set_ylabel("swarm share (%)")
    S.clean(axd, grid_axis="y")
    N.letter(axd, "d", dx=-1.0, dy=0.12)

    name = "ed4_test"
    size = N.save(fig, out, name)
    st = D.gate_status(cfg, D.gate_path(cfg, "result"))
    hard_missing = [m for m in missing if m != "bins_boot"]
    status = ("awaiting gate result" if (hard_missing or not st.startswith("committed")) else
              "partial" if missing else "complete")
    if A and ver:
        ew = ver["east_west"]
        r = ew["ranges"]
        ctl = D.gate(cfg, "controls_a")
        gd_out = float(ctl.set_index("control").loc["N3", "delta"]) if ctl is not None else float("nan")
        zb = ver["zone_block_bootstrap"]
        pc = ver["pass_ceiling"]
        cap = (
            "Swarm share does not differ detectably between releasing step-overs and the rest of the Blanco transform. "
            "a, Swarm share (percentage of earthquakes in swarm families) per 5-km bin for the earthquakes of the "
            "2012-2013 and 2013-2015 OBS deployments; filled symbols: bins with at least 30 earthquakes "
            f"({facts['a']['eligible']}), symbol area by number of earthquakes; numbers above: swarm families in each "
            "eligible bin; dashed lines: class means over eligible bins "
            f"(releasing {A['mean_M1_R']:.1f} %, non-releasing {A['mean_M1_N']:.1f} %); grey line: mean of 100 "
            "time-shuffled catalogs (a reference level, not a null band); purple (post hoc): mean of all eligible bins "
            f"at s = 0-90, 90-180, 180-255 and 255-352 km ({r['0-90']['mean_M1']:.1f}, {r['90-180']['mean_M1']:.1f}, "
            f"{r['180-255']['mean_M1']:.1f} and {r['255-352']['mean_M1']:.1f} %; Spearman ρ = "
            f"{ew['spearman_s_M1']:.2f} between s and swarm share over {ew['bins']} bins). "
            "b, Observed Δ (mean swarm share of releasing bins minus that of non-releasing bins, "
            f"{A['delta']:.1f} percentage points, pp) against the circular-shift null ({A['n_valid']} valid "
            f"configurations; one-sided p = {A['p_one']:.2f}, two-sided p = {A['p_two']:.2f}). The 95th percentile of "
            f"the null, {ver['null']['p95']:.1f} pp, is the contrast a one-sided p ≤ 0.05 needed. Strip: the "
            f"registered two-level bootstrap 95 % interval ({A['boot2_lo']:.1f} to {A['boot2_hi']:.1f} pp) treats bins "
            f"as independent, but adjacent bins correlate at {ver['prereg_bootstrap']['rho_adjacent']:.2f}; resampling "
            f"the 3 releasing zones and 9 non-releasing stretches as blocks (post hoc) gives {zb['lo']:.1f} to "
            f"{zb['hi']:.1f} pp, so a +10 pp effect is not excluded ({100 * zb['frac_ge_10']:.1f} % of draws ≥ 10 pp). "
            f"The negative sign comes from the Gorda Depression, which lies in the swarm-poor eastern {90} km; "
            f"leaving it out gives Δ = {gd_out:+.1f} pp. "
            f"c, Δ in 100 time-shuffled catalogs (mean {A['tshuf_mean']:.1f} pp, 95th percentile "
            f"{A['tshuf_p95']:.1f} pp). "
            f"d, Swarm share against earthquakes per eligible bin with the class-free quasi-binomial fit; residual Δ = "
            f"{A['resid_delta']:.1f} pp (one-sided p = {A['resid_p']:.2f}). The number of earthquakes per bin includes "
            "the swarm earthquakes, so this covariate partly depends on the outcome. "
            f"Verdict under the pre-registered decision table: {A['verdict']}. Releasing bins hold on average "
            f"{pc['capable_share_R_mean']:.1f} % of their earthquakes in families of five or more, so a PASS needed "
            f"the non-releasing mean at or below {pc['N_mean_needed_for_delta_star']:.1f} % against a Blanco base rate "
            f"of {pc['s0_pct']:.1f} %, and the pre-registered power at 10 pp was {A['POW']:.0f}: under the committed "
            "power model neither PASS nor FAIL was reachable (Extended Data Fig. 6). "
            "Per-bin family-bootstrap intervals in a await an output of the test code.")
    else:
        cap = "Swarm share along the Blanco transform by pre-registered geometry class. Awaiting the gate outputs."
    return [dict(name=name, size_mm=size, caption=cap, status=status, gate_status=st, missing=missing,
                 panels=facts, kind="ed", number="4", title="The pre-registered test",
                 inputs=["result", "verification", "bins", "bins_boot", "shift_null", "draws", "controls_a",
                         "events_geom", "clusters"])]
