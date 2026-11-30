"""Extended Data (183 mm), post hoc: stability across the two OBS deployments and the east-west structure.

  a  swarm share per zone in the 2012-2013 and 2013-2015 deployments and in both (posthoc_zone_windows.csv), with the
     number of swarm families
  b  Delta by event window and class choice, with the 95th percentile of each circular-shift null
     (verification.json window_slices)
  c  post-hoc contrasts that remove the east-west structure or weight zones equally (verification.json: zone-weighted,
     local, detrended, frame and bin-edge jitter)
  d  burstiness of inter-event times per eligible 5 km bin (descriptive; computed here from event times only)
Everything except d is read from the gate's verification-stage outputs (RULES section 17 items 4 and 8).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

SR = (-14.0, 366.0)
WIN = {"X9": ("2012-2013 deployment", "^", "#1b1b1b", "#1b1b1b"),
       "Z5": ("2013-2015 deployment", "v", "white", "#1b1b1b"),
       "both": ("both deployments", "o", "#9a9a9a", "#4a4a4a")}


def burst_bins(cfg):
    ev = D.events_e0(cfg, primary=True)
    edges = D.EDGES
    b = np.clip(np.searchsorted(edges, ev.s.values, side="right") - 1, 0, len(edges) - 2)
    td = (ev.t - ev.t.min()).dt.total_seconds().values / 86400
    return pd.DataFrame([dict(bin=k, centre=0.5 * (edges[k] + edges[k + 1]), n=int((b == k).sum()),
                              B=D.burstiness(td[b == k], nmin=30)) for k in range(len(edges) - 1)])


def make(cfg):
    N.use()
    out = cfg["out"]
    W = N.COL2
    H = 11.2
    fig = N.fig_cm(W, H)
    zw, ver = D.gate(cfg, "posthoc_zone_windows"), D.gate(cfg, "verification")
    missing, facts = [], {}
    axa = N.axes_cm(fig, 1.25, 6.35, 5.6, 4.2)
    axb = N.axes_cm(fig, 12.0, 6.35, W - 12.0 - 0.9, 4.2)
    axc = N.axes_cm(fig, 5.6, 0.95, 4.6, 4.3)
    axd = N.axes_cm(fig, 12.0, 0.95, W - 12.0 - 0.3, 4.3)

    # ---------------- a: zones by deployment
    if zw is None:
        N.placeholder(axa, "swarm share per zone and deployment", D.gate_path(cfg, "posthoc_zone_windows"))
        missing.append("posthoc_zone_windows")
    else:
        zw = zw.copy()
        zw["w"] = np.where(zw.window.str.startswith("X9"), "X9", np.where(zw.window.str.startswith("Z5"), "Z5",
                                                                          "both"))
        zones = ["GD", "CAS", "SUR", "EBD", "N (all)"]
        zlab = ["Gorda\nDepr.", "Cascadia\nDepr.", "Surveyor\nDepr.", "East\nBlanco", "all non-\nreleasing"]
        zcls = ["R", "R", "R", "X", "N"]
        for i, z in enumerate(zones):
            axa.axvspan(i - 0.42, i + 0.42, color=N.CLS_COL[zcls[i]], alpha=0.10, lw=0, zorder=0)
            for j, w in enumerate(("X9", "Z5", "both")):
                r = zw[(zw.zone == z) & (zw.w == w)].iloc[0]
                lab, mk, fc, ec = WIN[w]
                x = i + (j - 1) * 0.26
                axa.plot([x], [r.pooled_M1], marker=mk, ms=4.6, mfc=fc, mec=ec, mew=0.7, ls="", zorder=4)
                axa.text(x, -6.5, f"{int(r.swarm_families)}", ha="center", va="top", fontsize=5.0, color=INK2)
        axa.text(-0.55, -6.5, "families", ha="right", va="top", fontsize=5.0, color=INK2)
        axa.set_xticks(range(len(zones)))
        axa.set_xticklabels(zlab, fontsize=FS["small"] - 0.5)
        axa.tick_params(axis="x", length=0, pad=12)
        axa.set_xlim(-0.6, len(zones) - 0.4)
        axa.set_ylim(-3, 85)
        axa.set_ylabel("swarm share, pooled (%)")
        hd = [Line2D([], [], ls="", marker=v[1], ms=4.2, mfc=v[2], mec=v[3], mew=0.7, label=v[0]) for v in WIN.values()]
        axa.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=FS["small"], frameon=False,
                   labelspacing=0.25)
        S.clean(axa, grid_axis="y")
        g = zw.set_index(["zone", "w"])
        facts["a"] = {f"{z}_{w}": float(g.loc[(z, w), "pooled_M1"]) for z in zones for w in ("X9", "Z5", "both")}
    N.letter(axa, "a", dx=-1.0, dy=0.15)

    # ---------------- b: Delta by window and class choice
    if ver is None:
        N.placeholder(axb, "window slices", D.gate_path(cfg, "verification"))
        missing.append("verification")
    else:
        ws = ver["window_slices"]
        name_ev = {"primary": "both deployments", "X9": "2012-2013 only",
                   "X9 minus family 435": "2012-2013, without the Oct 2012\nEast Blanco family (631 events)"}
        name_map = {"option_a": "East Blanco excluded (binding)", "ebdR": "East Blanco releasing"}
        for i, r in enumerate(ws):
            axb.plot([r["delta"]], [i], marker="o", ms=4.2, mfc=INK if r["delta"] > 0 else "white", mec=INK, mew=0.7,
                     ls="", zorder=4)
            axb.plot([r["null_p95"]], [i], marker="|", ms=7, mew=1.0, color="#1f5f99", ls="", zorder=3)
            axb.text(1.02, i, f"p = {r['p_one']:.2f}", transform=axb.get_yaxis_transform(), ha="left", va="center",
                     fontsize=FS["small"])
        axb.set_yticks(range(len(ws)))
        axb.set_yticklabels([f"{name_ev.get(r['events'], r['events'])}; {name_map.get(r['map'], r['map'])}"
                             for r in ws], fontsize=FS["small"] - 0.5)
        axb.set_ylim(len(ws) - 0.5, -0.5)
        for x, c, ls in ((0, INK2, "-"), (10, INK2, (0, (3, 2)))):
            axb.axvline(x, color=c, lw=0.6, ls=ls, zorder=1)
        axb.set_xlim(-12, 26)
        axb.set_xlabel("Δ (pp)")
        hd = [Line2D([], [], ls="", marker="o", ms=4, mfc=INK, mec=INK, label="observed Δ"),
              Line2D([], [], ls="", marker="|", ms=7, mew=1.0, color="#1f5f99", label="null 95th percentile")]
        axb.legend(handles=hd, loc="lower left", fontsize=FS["small"], frameon=True, framealpha=0.92,
                   edgecolor="none")
        S.clean(axb, grid_axis="x")
        axb.tick_params(axis="y", length=0)
        facts["b"] = ws
    N.letter(axb, "b", dx=-6.6, dy=0.15)

    # ---------------- c: post-hoc contrasts
    if ver is not None:
        lc = ver["local"]
        dt = ver["detrended"]
        rows = [("zones weighted equally", ver["zone_weighted"]["obs"], ver["zone_weighted"]["p_upper"]),
                ("against non-releasing bins within 15 km", lc["W15"]["obs"], lc["W15"]["p_upper"]),
                ("within 20 km", lc["W20"]["obs"], lc["W20"]["p_upper"]),
                ("within 30 km", lc["W30"]["obs"], lc["W30"]["p_upper"]),
                ("after removing a 30-km running mean", dt["W30"]["obs"], dt["W30"]["p_upper"]),
                ("50-km running mean", dt["W50"]["obs"], dt["W50"]["p_upper"]),
                ("80-km running mean", dt["W80"]["obs"], dt["W80"]["p_upper"]),
                ("great-circle frame", ver["frame_jitter"]["great_circle"]["delta"],
                 ver["frame_jitter"]["great_circle"]["p_one"])]
        for k, v in ver["frame_jitter"]["shifts"].items():
            rows.append((f"bin edges shifted {float(k):+.1f} km", v["delta"], v["p_one"]))
        for i, (lab, d, p) in enumerate(rows):
            axc.plot([d], [i], marker="o", ms=3.8, mfc=INK if d > 0 else "white", mec=INK, mew=0.7, ls="", zorder=4)
            axc.text(1.03, i, f"p = {p:.2f}", transform=axc.get_yaxis_transform(), ha="left", va="center",
                     fontsize=FS["small"] - 0.5)
        axc.set_yticks(range(len(rows)))
        axc.set_yticklabels([r[0] for r in rows], fontsize=FS["small"] - 0.5)
        axc.set_ylim(len(rows) - 0.5, -0.5)
        axc.axvline(0, color=INK2, lw=0.6)
        axc.axvline(10, color=INK2, lw=0.6, ls=(0, (3, 2)))
        axc.set_xlim(-12, 14)
        axc.set_xlabel("Δ (pp)")
        S.clean(axc, grid_axis="x")
        axc.tick_params(axis="y", length=0)
        facts["c"] = [dict(label=r[0], delta=round(r[1], 2), p=round(r[2], 3)) for r in rows]
    else:
        N.placeholder(axc, "post-hoc contrasts", D.gate_path(cfg, "verification"))
    N.letter(axc, "c", dx=-5.3, dy=0.15)

    # ---------------- d: burstiness (descriptive)
    bb = burst_bins(cfg)
    bins = D.gate(cfg, "bins")
    cls = D.class_maps(cfg).set_index("bin").primary
    for b, (lo, hi, lab) in D.zones_primary(cfg).items():
        if lab != "N":
            axd.axvspan(lo, hi, color=N.CLS_COL[lab], alpha=0.12, lw=0, zorder=0)
    for c in N.CLS_ORDER:
        g = bb[np.isfinite(bb.B) & (bb.bin.map(cls) == c)]
        axd.scatter(g.centre, g.B, s=10, marker=N.CLS_MK[c], c=N.CLS_COL[c], edgecolors="white", linewidths=0.35,
                    zorder=4)
    axd.axhline(0, color=INK2, lw=0.5, zorder=1)
    S.text_halo(axd, SR[1] - 2, -0.03, "Poisson", ha="left", va="top", color=INK2)
    axd.set_ylim(-0.25, 1.0)
    axd.set_xlim(SR[1], SR[0])
    axd.set_ylabel("burstiness B")
    axd.set_xlabel("distance along the transform, s (km)")
    S.clean(axd, grid_axis="y")
    N.letter(axd, "d", dx=-1.0, dy=0.15)
    facts["d"] = dict(bins=int(np.isfinite(bb.B).sum()))

    name = "ed7_posthoc_structure"
    size = N.save(fig, out, name)
    st = D.gate_status(cfg, D.gate_path(cfg, "verification"))
    status = "awaiting gate result" if (missing or not st.startswith("committed")) else "complete"
    if ver is not None and zw is not None:
        a = facts["a"]
        ws = {(r["events"], r["map"]): r for r in ver["window_slices"]}
        lz = ver["local_per_zone_W20"]
        cap = ("Post hoc: swarm share changes between the two OBS deployments, and contrasts that remove the east-west "
               "structure turn Δ positive without reaching significance. "
               "a, Pooled swarm share per zone in the 2012-2013 and 2013-2015 deployments and in both (numbers below: "
               f"swarm families). East Blanco Depression {a['EBD_X9']:.0f} % in 2012-2013 and {a['EBD_Z5']:.0f} % in "
               f"2013-2015; all non-releasing bins {a['N (all)_X9']:.1f} % and {a['N (all)_Z5']:.1f} %; Gorda "
               f"Depression {a['GD_X9']:.1f} % and {a['GD_Z5']:.1f} %. "
               "b, Δ by event window and by the class of the East Blanco Depression, with the 95th percentile of the "
               "circular-shift null of each and the one-sided p. In 2012-2013 with the East Blanco Depression "
               f"releasing, Δ = {ws[('X9', 'ebdR')]['delta']:+.1f} pp (p = {ws[('X9', 'ebdR')]['p_one']:.2f}); without "
               f"the East Blanco swarm family of October 2012 it falls to {ws[('X9 minus family 435', 'ebdR')]['delta']:+.1f}"
               " pp. "
               "c, Contrasts with zones weighted equally, against non-releasing bins within 15-30 km of each zone, after "
               "removing a label-free running mean along strike, in a great-circle frame and with the bin edges "
               f"shifted, each with its one-sided circular-shift p. Against neighbours within 20 km: Gorda Depression "
               f"{lz['GD']:+.1f} pp, Cascadia Depression {lz['CAS']:+.1f} pp, Surveyor Depression {lz['SUR']:+.1f} pp. "
               "d, Burstiness B = (σ − μ)/(σ + μ) of the inter-event times of each bin with at least 30 earthquakes "
               "(σ, μ: standard deviation and mean; 0 for a Poisson process, 1 for extreme clustering); descriptive, "
               "computed from event times only, not part of the test. "
               "All panels were made after the test result was known.")
    else:
        cap = "Post hoc: deployment split and east-west structure. Awaiting the verification outputs."
    return [dict(name=name, size_mm=size, caption=cap, status=status, gate_status=st, missing=missing, panels=facts,
                 kind="ed", number="7", title="Post hoc: deployments and east-west structure",
                 inputs=["posthoc_zone_windows", "verification", "events_geom", "class_maps"])]
