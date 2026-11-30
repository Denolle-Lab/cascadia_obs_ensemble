"""Main-text candidate (183 mm): swarm share by plate-boundary segment, from the segment-scale analysis (Q1 tables,
catalog v6.1, plate boundaries v2). Outcome-independent of the Blanco bends test.

  a  map: the offshore traces (Juan de Fuca and Gorda ridges, Blanco and Mendocino transforms) coloured by the swarm
     share of their segment, and every unit with at least 100 events at its event centroid (marker by type, fill by
     swarm share)
  b  swarm share of every unit with at least 100 events, grouped by type: observed share with its 95 % family
     bootstrap interval, the 5-95 % range and mean of the magnitude-shuffle null (200 draws) and the 95th percentile
     of the time-shuffle null (100 catalogs)

Inclusion: every unit of the segment table with n >= 100 (all 18 units, including the two groups that are not
plate-boundary segments, North America-Pacific south of the triple junction and other onshore crust).
"""
from __future__ import annotations

import numpy as np
import matplotlib as mpl
from matplotlib.lines import Line2D

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

NAMES = {"AX": "Axial Seamount", "JR": "Juan de Fuca Ridge, other", "GR": "Gorda Ridge", "BL": "Blanco transform",
         "MFZ": "Mendocino transform", "MTJ": "Mendocino triple junction", "JP": "Juan de Fuca plate interior",
         "GP": "Gorda plate interior", "EXP": "Explorer plate", "GS": "Gorda slab (south of 41.5° N)",
         "FA": "forearc (north of 41.5° N)", "SIF": "plate interface (north of 41.5° N)",
         "IS": "Juan de Fuca slab (north of 41.5° N)", "PU": "Puget-Georgia crust", "MSH": "Mount St Helens",
         "CAS": "Cascade arc, other", "NAPA": "N. America-Pacific, south of junction",
         "OC": "other onshore crust"}
SHORT = {"AX": "Axial", "JR": "JdF Ridge", "GR": "Gorda\nRidge", "BL": "Blanco", "MFZ": "Mendocino", "MTJ": "triple junction",
         "JP": "JdF plate", "GP": "Gorda\nplate", "EXP": "Explorer", "GS": "Gorda\nslab", "FA": "forearc",
         "SIF": "interface", "IS": "JdF slab", "PU": "Puget", "MSH": "St Helens", "CAS": "Cascade arc",
         "NAPA": "N. Am.-\nPacific", "OC": "onshore\ncrust"}
TYPES = ["ridge", "transform", "triple junction", "intraplate", "subduction", "crustal", "arc", "other"]
TYPE_LABEL = {"ridge": "spreading ridges", "transform": "oceanic transforms", "triple junction": "triple junction",
              "intraplate": "oceanic plate interiors", "subduction": "subduction zone", "crustal": "upper-plate crust",
              "arc": "volcanic arc", "other": "not a plate-boundary segment"}
TRACES = {"JR": "JR", "GR": "GR", "BL": "BL", "MFZ": "MFZ"}       # unit -> plate_axes section prefix
REG = [-131.2, -121.3, 39.75, 49.35]
VMAX = 30.0
# label offsets on the map (points): unit -> (dx, dy, ha)
LAB = {"AX": (-5, 0, "right"), "JR": (6, 3, "left"), "GR": (-6, 0, "right"), "BL": (0, 9, "center"),
       "MFZ": (-5, 7, "right"), "MTJ": (-3, -9, "right"), "JP": (0, 6, "center"), "GP": (2, 9, "center"),
       "EXP": (6, 0, "left"), "GS": (5, 5, "left"), "FA": (-6, 0, "right"), "SIF": (0, -8, "center"),
       "IS": (-6, 0, "right"), "PU": (6, 0, "left"), "MSH": (-6, -1, "right"), "CAS": (-6, 0, "right"),
       "NAPA": (6, 3, "left"), "OC": (6, 0, "left")}


def cmap():
    return S.scm.scm_cmap("batlow")


def make(cfg):
    N.use()
    out = cfg["out"]
    W = N.COL2
    seg = D.q1_segments(cfg)
    nul = D.q1_nulls(cfg)
    ms = nul[nul.null == "mshuf"].set_index("unit_id")
    ts = nul[nul.null == "tshuf"].set_index("unit_id")
    units = [k for k in seg.index if seg.loc[k, "n"] >= 100 and k in ms.index]
    assert len(units) == len(seg), "every unit has >= 100 events and a magnitude-shuffle null"
    cm = cmap()
    norm = mpl.colors.Normalize(0, VMAX)

    # ---------------- a: map
    wA = 6.6
    hA = S.map_height(REG, wA)
    H = round(0.35 + hA + 1.6, 2)
    fig = N.fig_cm(W, H)
    xA, yA = 1.0, H - 0.35 - hA
    ax = N.axes_cm(fig, xA, yA, wA, hA)
    m = S.MapAx(ax, REG, ticks=(3.0, 2.0), labels="WS")
    rel = S.Relief(cfg["relief_cache"])
    rel.draw(m, px=700)
    coast = S.gmt_lines(cfg["relief_cache"], "coast_h", "-Dh -W")
    S.draw_coast(m, coast)
    pb = S.pb2002_lines(cfg.path("pb2002"), axes=cfg.path("plate_axes"))
    S.draw_plates(m, pb, scale=0.7, color="#6a6a6a")
    for u, pre in TRACES.items():
        tr = D.trace_lonlat(cfg, pre)
        col = cm(norm(seg.loc[u, "swarm_share"]))
        S.cased(ax, tr[:, 0], S.merc(tr[:, 1]), color=col, lw=2.2, casing=1.0, zorder=8)
    for u in units:
        t = seg.loc[u, "seg_type_major"]
        mk = S.TYPE_MK[t] if t != "other" else "o"
        ax.scatter(seg.loc[u, "lon"], S.merc(seg.loc[u, "lat"]), s=34 * S.TYPE_MS.get(mk, 1.0) ** 2, marker=mk,
                   c=[cm(norm(seg.loc[u, "swarm_share"]))], edgecolors=INK, linewidths=0.5, zorder=12)
        dx, dy, ha = LAB[u]
        ax.annotate(f"{SHORT[u]}", (seg.loc[u, "lon"], S.merc(seg.loc[u, "lat"])), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=FS["small"], zorder=13,
                    path_effects=S.halo(1.5))
    m.scalebar(-130.9, 40.05, 100)
    m.north(-121.85, 40.05)
    N.letter(ax, "a", dx=-0.85, dy=0.08)
    cax = N.axes_cm(fig, xA + 0.4, yA - 0.88, wA - 0.8, 0.12)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cm, norm=norm, orientation="horizontal", extend="neither",
                                   ticks=[0, 5, 10, 15, 20, 25, 30])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(length=1.8, pad=1, labelsize=FS["small"])
    cb.set_label("swarm share (% of earthquakes in swarm families)", fontsize=FS["small"], labelpad=1.5)

    # ---------------- b: swarm share by unit, grouped by type
    rows = []
    for t in TYPES:
        g = [u for u in units if seg.loc[u, "seg_type_major"] == t]
        g = sorted(g, key=lambda u: -seg.loc[u, "swarm_share"])
        if g:
            rows.append(("hdr", t))
            rows += [("u", u) for u in g]
    xb = xA + wA + 4.45
    wb = W - xb - 0.3
    axb = N.axes_cm(fig, xb, yA, wb, hA)
    y = 0
    ticks, labels, hdr_y = [], [], []
    facts = {}
    for kind, v in rows:
        if kind == "hdr":
            hdr_y.append((y, v))
            y += 0.85
            continue
        u = v
        o, lo, hi = seg.loc[u, ["swarm_share", "swarm_share_lo", "swarm_share_hi"]].astype(float)
        axb.plot([ms.loc[u, "null_p05"], ms.loc[u, "null_p95"]], [y, y], color="#d4d4d4", lw=4.2,
                 solid_capstyle="butt", zorder=2)
        axb.plot([ms.loc[u, "null_mean"]] * 2, [y - 0.3, y + 0.3], color="#8a8a8a", lw=0.8, zorder=3)
        if u in ts.index:
            axb.plot([ts.loc[u, "null_p95"]], [y], marker="|", ms=6, mew=1.0, color="#1f5f99", zorder=4, ls="")
        axb.plot([lo, hi], [y, y], color=INK, lw=0.8, zorder=5, solid_capstyle="butt")
        t = seg.loc[u, "seg_type_major"]
        mk = S.TYPE_MK[t] if t != "other" else "o"
        axb.scatter([o], [y], s=24 * S.TYPE_MS.get(mk, 1.0) ** 2, marker=mk, c=[cm(norm(o))], edgecolors=INK,
                    linewidths=0.5, zorder=6)
        ticks.append(y)
        labels.append(f"{NAMES[u]} ({int(seg.loc[u, 'n']):,})")
        facts[u] = dict(name=NAMES[u], type=t, n=int(seg.loc[u, "n"]), obs=round(o, 2), lo=round(lo, 2),
                        hi=round(hi, 2), mshuf_p05=float(ms.loc[u, "null_p05"]), mshuf_p95=float(ms.loc[u, "null_p95"]),
                        mshuf_mean=float(ms.loc[u, "null_mean"]),
                        tshuf_p95=float(ts.loc[u, "null_p95"]) if u in ts.index else None)
        y += 1
    axb.set_yticks(ticks)
    axb.set_yticklabels(labels, fontsize=FS["small"])
    for yy, t in hdr_y:
        axb.text(-0.015, yy + 0.05, TYPE_LABEL[t], transform=axb.get_yaxis_transform(), ha="right", va="center",
                 fontsize=FS["small"], fontweight="bold", color=INK)
    axb.set_ylim(y - 0.4, -0.6)
    axb.set_xlim(-1.5, 66)
    axb.set_xlabel("swarm share (% of earthquakes in swarm families)")
    S.clean(axb, grid_axis="x")
    axb.tick_params(axis="y", length=0, pad=2)
    N.letter(axb, "b", dx=-4.3, dy=0.08)
    hd = [Line2D([], [], color=INK, lw=0.8, marker="o", ms=3.6, mfc="#9a9a9a", mec=INK, mew=0.5,
                 label="observed, 95 % bootstrap interval"),
          Line2D([], [], color="#d4d4d4", lw=4.2, label="magnitudes shuffled, 5-95 %"),
          Line2D([], [], color="#8a8a8a", lw=0.8, label="magnitudes shuffled, mean"),
          Line2D([], [], ls="", marker="|", ms=6, mew=1.0, color="#1f5f99", label="times shuffled, 95th pct.")]
    axb.legend(handles=hd, loc="upper right", bbox_to_anchor=(1.0, -0.095), ncol=2, fontsize=FS["small"],
               frameon=False, handlelength=1.6, columnspacing=0.9, borderaxespad=0.0)

    name = "main_segment_swarm_share"
    size = N.save(fig, out, name)
    hi_set = [u for u in ("AX", "MSH", "BL", "GR", "JR")]
    lo_set = [u for u in ("GP", "MTJ", "MFZ", "GS")]
    rng_hi = (min(facts[u]["obs"] for u in hi_set), max(facts[u]["obs"] for u in hi_set))
    rng_lo = (min(facts[u]["obs"] for u in lo_set), max(facts[u]["obs"] for u in lo_set))
    f = facts
    cap = (
        f"Swarm share is {rng_hi[0]:.0f}-{rng_hi[1]:.0f} % on the spreading ridges, the Blanco transform and Mount St "
        f"Helens and {rng_lo[0]:.1f}-{rng_lo[1]:.1f} % on the Mendocino transform, the triple junction and the Gorda "
        "plate and slab. "
        "a, Plate boundaries of the Cascadia margin; the Juan de Fuca and Gorda ridges and the Blanco and Mendocino "
        "transforms are coloured by the swarm share of their segment, and every segment or group is marked at the "
        "centroid of its earthquakes (marker by type, fill by swarm share). "
        "b, Swarm share (percentage of earthquakes that belong to swarm families) of every segment and group with at "
        "least 100 earthquakes (number in brackets), with its 95 % bootstrap interval over families; grey bar and "
        "tick: 5-95 % range and mean when magnitudes are permuted within each clustering region, the family trees "
        "kept and the families retyped (200 permutations); blue tick: 95th percentile when origin times are shuffled "
        "(100 catalogs). "
        f"Blanco transform {f['BL']['obs']:.1f} % (interval {f['BL']['lo']:.1f}-{f['BL']['hi']:.1f} %; magnitudes "
        f"permuted {f['BL']['mshuf_p05']:.1f}-{f['BL']['mshuf_p95']:.1f} %); Mendocino transform {f['MFZ']['obs']:.1f} % "
        f"({f['MFZ']['lo']:.1f}-{f['MFZ']['hi']:.1f} %; permuted {f['MFZ']['mshuf_p05']:.1f}-{f['MFZ']['mshuf_p95']:.1f} %). "
        "Earthquakes of the relocated catalog, 2010-2016; families from nearest-neighbour clustering.")
    return [dict(name=name, size_mm=size, caption=cap, status="complete", panels=facts, kind="main", number="M",
                 title="Swarm share by plate-boundary segment (main-text candidate)",
                 inputs=["q1_segments", "q1_nulls", "plate_axes", "pb2002", "relief_cache"])]
