"""Fig. 3 (Gorda storyline, publication build): independent depths and the base of seismicity.

a, b  Cumulative distributions of event depth minus the local 800 C isotherm depth (half-space) in the Gorda plate
      interior (a) and the Mendocino fault zone (b): our well-constrained depths, our depths of the events matched in
      the independent ocean-bottom catalog (Niksejel & Zhang 2026), the independent depths of the same events and all
      independent events of the segment. The independent catalog states no depth datum: each of its curves is a band
      between the sea-level reading and the seafloor reading. Dotted line at 0.9 = the base of seismicity (D90); grey
      shading = within 3 km of the isotherm or above it.
c     Paired depth offsets, ours minus independent, of the primary pair set per segment (histograms; sea-level reading
      filled, seafloor reading outlined), with the median and 95 % block-bootstrap interval from offsets.csv.
d     The test statistic per depth source: median over the 0.5 deg units of D90 minus the 800 C isotherm depth
      (half-space dot, GDH1 tick), ours (Q2 groups_main) and four independent-depth sources of the pre-registered test
      (decisive_runs.csv): ours shifted by the paired offset, independent same events, independent all events,
      independent events within 15 km of an ocean-bottom station; both datum readings as one range; the Blanco
      transform (ours) as the reference where the same catalog and method put the base at the isotherm.
e     Our depth minus the moment-tensor centroid depth of the same earthquake (mt_offsets.csv), subset labelled.

Every number is read from the gate tables or the Q2 tables; the per-event isotherm depths of the ECDFs are computed with
Q2's code (blob hash) exactly as Fig. 1b. Nothing here computes a gate statistic. The coded build (gate run labels,
verdict banner) is f3_test_coded.py (NGEO_CODED=1).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common as C
import ngeo_style as S

NAME = "fig3_gate_test"
KIND = {"GP": "oceanic", "MFZ": "transform"}
SEG_TITLE = {"GP": "Gorda plate interior", "MFZ": "Mendocino fault zone", "BL": "Blanco transform"}
DELTA = 3.0
XE = (-25, 30)
XD = (-8, 30)
SHADE = "#ececec"
ROWS = [("main", "this study"),
        ("a", "this study, shifted by the paired offset"),
        ("b", "independent catalog, same events"),
        ("c_pop", "independent catalog, all events"),
        ("geom", "independent catalog, ≤ 15 km from an OBS")]
ROW_COL = {"main": S.SRC_COL["ours"], "a": "#7a7a7a", "b": S.SRC_COL["ind"], "c_pop": S.SRC_COL["ind_all"],
           "geom": S.SRC_COL["ind_all"]}
ROW_MK = {"main": "o", "a": "o", "b": "D", "c_pop": "s", "geom": "^"}


# ------------------------------------------------------------------ data
def ecdf_inputs(cfg, gate):
    """Per segment: arrays of (event depth - local 800 C half-space isotherm depth), km, positive = below."""
    Ev = C.events_E(cfg)
    pairs = gate.big_parquet("pairs_primary")
    npop = gate.big_parquet("npop")
    out = {}
    for seg in ("GP", "MFZ"):
        e = Ev[Ev.seg.eq(seg)]
        d = {"ours": (e.depth - e.HSC_800_seg).dropna().to_numpy(float)}
        if pairs is not None:
            p = pairs[pairs.seg.eq(seg) & pairs.P_all.astype(bool) & ~pairs.spike.astype(bool)]
            z8 = C.z_iso_events(cfg, p.lon, p.lat, p.srf_ours, KIND[seg])
            d["ours_pairs"] = (p.z_ours.to_numpy(float) - z8)
            d["ind_R1"] = p.zn_R1.to_numpy(float) - z8
            d["ind_R2"] = p.zn_R2.to_numpy(float) - z8
        if npop is not None:
            q = npop[npop.seg.eq(seg) & ~npop.spike.astype(bool)]
            z8 = C.z_iso_events(cfg, q.lon, q.lat, q.srf, KIND[seg])
            d["all_R1"] = q.depth.to_numpy(float) - z8
            d["all_R2"] = (q.depth.to_numpy(float) - q.srf.to_numpy(float)) - z8
        out[seg] = {k: v[np.isfinite(v)] for k, v in d.items()}
    return out


def ecdf(v, x):
    v = np.sort(v)
    return np.searchsorted(v, x, side="right") / max(len(v), 1)


def q2_main(cfg, seg):
    G = C.q2_table(cfg, "groups_main")
    g = G[G.group.eq(f"seg:{seg}")].set_index("level")
    out = {}
    for k in ("HSC_800", "GDH1_800"):
        if k in g.index:
            r = g.loc[k]
            out[k] = (float(r.bias), float(r.bias_lo95), float(r.bias_hi95), int(r.n_units), int(r.n_events))
    return out


# ------------------------------------------------------------------ panels
def panel_ecdf(ax, d, seg, show_y):
    x = np.linspace(XE[0], XE[1], 1101)
    ax.axvspan(XE[0], DELTA, color=SHADE, lw=0, zorder=0)
    ax.axvline(0, color=S.INK2, lw=0.5, zorder=1)
    ax.axhline(0.9, color=S.INK, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ns = {}
    if "all_R1" in d:
        f1, f2 = ecdf(d["all_R1"], x), ecdf(d["all_R2"], x)
        ax.fill_between(x, f1, f2, color=S.SRC_COL["ind_all"], alpha=0.35, lw=0, zorder=2)
        ax.plot(x, f1, color=S.SRC_COL["ind_all"], lw=0.7, zorder=3)
        ax.plot(x, f2, color=S.SRC_COL["ind_all"], lw=0.7, ls=(0, (2.5, 1.2)), zorder=3)
        ns["all"] = len(d["all_R1"])
    if "ind_R1" in d:
        f1, f2 = ecdf(d["ind_R1"], x), ecdf(d["ind_R2"], x)
        ax.fill_between(x, f1, f2, color=S.SRC_COL["ind"], alpha=0.30, lw=0, zorder=4)
        ax.plot(x, f1, color=S.SRC_COL["ind"], lw=0.9, zorder=5)
        ax.plot(x, f2, color=S.SRC_COL["ind"], lw=0.9, ls=(0, (2.5, 1.2)), zorder=5)
        ax.plot(x, ecdf(d["ours_pairs"], x), color=S.SRC_COL["ours_pairs"], lw=0.9, zorder=6)
        ns["pairs"] = len(d["ind_R1"])
    ax.plot(x, ecdf(d["ours"], x), color=S.SRC_COL["ours"], lw=1.3, zorder=7)
    ns["ours"] = len(d["ours"])
    ax.set_xlim(*XE)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 0.9, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "0.9", "1"] if show_y else [])
    if show_y:
        ax.set_ylabel("cumulative fraction of events")
    ax.set_xlabel("event depth − 800 °C isotherm depth (km)")
    S.clean(ax)
    S.text_halo(ax, XE[0] + 0.8, 0.92, "D90", ha="left", va="bottom", fs=S.FS["small"], zorder=9)
    S.text_halo(ax, XE[0] + 0.8, 0.02, "above, or within 3 km", ha="left", va="bottom", fs=S.FS["small"] - 0.5,
                color=S.INK2, zorder=9)
    S.text_halo(ax, XE[1] - 0.5, 0.02, "below →", ha="right", va="bottom", fs=S.FS["small"] - 0.5, color=S.INK2,
                zorder=9)
    lines = [f"this study {ns['ours']}"]
    if "pairs" in ns:
        lines.append(f"matched events {ns['pairs']}")
    if "all" in ns:
        lines.append(f"independent, all {ns['all']}")
    S.text_halo(ax, 0.02, 0.62, "n: " + "\n".join(lines), transform=ax.transAxes, ha="left", va="top",
                fs=S.FS["small"] - 0.5, zorder=9, linespacing=1.15)
    return ns


def panel_offsets(axs, gate):
    off = gate.offsets()
    pairs = gate.big_parquet("pairs_primary")
    meta_f = gate.big / "offset_meta.json"
    prim = json.loads(meta_f.read_text()).get("primary", {}) if meta_f.exists() else {}
    facts = {}
    bins = np.arange(-25, 32.5, 2.5)
    for ax, seg in zip(axs, ("GP", "MFZ")):
        ax.axvline(0, color=S.INK2, lw=0.5, zorder=1)
        if off is None or pairs is None:
            S.stamp(ax, sub="offsets.csv")
            continue
        st = prim.get(seg)
        col = {"P_abc": "in_abc", "P_E": "in_E"}.get(st)
        pp = pairs[pairs.seg.eq(seg) & pairs.P_all.astype(bool) & ~pairs.spike.astype(bool)]
        if col in pp.columns:
            pp = pp[pp[col].astype(bool)]
        h1, _ = np.histogram(pp.d_R1, bins)
        h2, _ = np.histogram(pp.d_R2, bins)
        ax.bar(bins[:-1], h1, width=np.diff(bins), align="edge", color="#c9c9c9", edgecolor="white", lw=0.3,
               zorder=2)
        ax.stairs(h2, bins, color=S.INK, lw=0.7, zorder=3)
        top = max(h1.max(), h2.max(), 1)
        prow = off[off.primary.astype(str).str.lower().eq("true") & off.seg.eq(seg)]
        for rd, y, fill in (("R1", 1.18, True), ("R2", 1.36, False)):
            r = prow[prow.reading.eq(rd)]
            if not len(r):
                continue
            r = r.iloc[0]
            ax.plot([r.lo95, r.hi95], [top * y] * 2, color=S.INK, lw=0.9, zorder=4, clip_on=False)
            ax.plot(r.off, top * y, "o", ms=3.0, mfc=S.INK if fill else "white", mec=S.INK, mew=0.7, zorder=5,
                    clip_on=False)
            facts[f"{seg}_{rd}"] = dict(n=int(r.n), off=float(r.off), lo95=float(r.lo95), hi95=float(r.hi95),
                                        set=str(r.set))
        ax.set_ylim(0, top * 1.48)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_ylabel("pairs")
        S.clean(ax)
        lab = {"P_abc": "quality A–C events", "P_E": "well-constrained events"}.get(st, "")
        ax.text(0.0, 1.03, f"{SEG_TITLE[seg]}: {lab}, n = {len(pp)}", transform=ax.transAxes, ha="left",
                va="bottom", fontsize=S.FS["small"], zorder=9)
    axs[-1].set_xlabel("our depth − independent depth (km)")
    axs[0].tick_params(labelbottom=False)
    return facts


def panel_summary(ax, cfg, gate, words):
    dr = gate.decisive()
    ax.axvspan(XD[0], DELTA, color=SHADE, lw=0, zorder=0)
    ax.axvline(0, color=S.INK2, lw=0.5, zorder=1)
    y, yt, ylab, heads = 0.0, [], [], []
    facts = {}
    for seg in ("GP", "MFZ", "BL"):
        res = words.get(seg)
        head = SEG_TITLE[seg] + (f" · independent test: {res}" if res and seg != "BL" else "") + \
            (" · reference, this study" if seg == "BL" else "")
        heads.append((y, head))
        y += 0.8
        rows = ROWS if seg != "BL" else ROWS[:1]
        for run, lab in rows:
            col, mk = ROW_COL[run], ROW_MK[run]
            if run == "main":
                q = q2_main(cfg, seg)
                if "HSC_800" in q:
                    c, lo, hi, nu, ne = q["HSC_800"]
                    ax.plot([lo, hi], [y, y], color=col, lw=0.8, zorder=3)
                    ax.plot(c, y, mk, ms=3.4, mfc=col, mec=col, zorder=5)
                    facts[f"{seg}:main"] = dict(c=c, lo=lo, hi=hi, n_units=nu, n_events=ne)
                if "GDH1_800" in q:
                    ax.plot(q["GDH1_800"][0], y, "|", ms=4.5, mew=0.9, color=S.INK2, zorder=4)
            elif dr is not None:
                rr = dr[(dr.run == run) & (dr.seg == seg)].set_index("reading")
                if not {"R1", "R2"} <= set(rr.index):
                    continue
                cat = {rd: str(rr.loc[rd, "category"]) for rd in ("R1", "R2")}
                if all(c == "NOT COMPUTABLE" for c in cat.values()):
                    ax.text(XD[0] + 1, y, f"n = {int(rr.loc['R1', 'n_events'])}, below the minimum",
                            fontsize=S.FS["small"] - 0.5, va="center", color=S.INK2)
                else:
                    c1, c2 = (float(rr.loc[rd, "HSC_800:bias_central"]) for rd in ("R1", "R2"))
                    lo = min(float(rr.loc[rd, "HSC_800:q2_5"]) for rd in ("R1", "R2"))
                    hi = max(float(rr.loc[rd, "HSC_800:q97_5"]) for rd in ("R1", "R2"))
                    ax.plot([max(lo, XD[0]), min(hi, XD[1])], [y, y], color=col, lw=0.8, zorder=3)
                    ax.plot([c1, c2], [y, y], color=col, lw=2.6, solid_capstyle="butt", zorder=4, alpha=0.85)
                    ax.plot(c1, y, mk, ms=3.2, mfc=col, mec=S.INK, mew=0.4, zorder=5)
                    ax.plot(c2, y, mk, ms=3.2, mfc="white", mec=col, mew=0.8, zorder=5)
                    for rd in ("R1", "R2"):
                        g = rr.loc[rd, "GDH1_800:bias_central"]
                        if np.isfinite(g):
                            ax.plot(g, y, "|", ms=4.5, mew=0.9, color=S.INK2, zorder=4)
                    if lo < XD[0]:
                        ax.annotate("", xy=(XD[0], y), xytext=(XD[0] + 1.5, y),
                                    arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", lw=0.6,
                                                    color=col))
                    facts[f"{seg}:{run}"] = dict(R1=c1, R2=c2, lo=lo, hi=hi, n_events=int(rr.loc["R1", "n_events"]),
                                                 category=cat)
            yt.append(y)
            ylab.append(lab)
            y += 0.6
        y += 0.2
    ax.set_ylim(y - 0.3, -0.6)
    ax.set_xlim(*XD)
    ax.set_yticks(yt)
    ax.set_yticklabels(ylab)
    ax.tick_params(axis="y", length=0, pad=2)
    for yy, h in heads:
        ax.text(-0.012, yy, h, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=S.FS["small"], fontweight="bold", zorder=8)
    S.clean(ax, left=False, grid_axis="x")
    ax.set_xlabel("base of seismicity (D90) − 800 °C isotherm depth (km)")
    S.text_halo(ax, DELTA + 0.3, -0.55, "3 km", ha="left", va="top", fs=S.FS["small"] - 0.5, color=S.INK2,
                zorder=6)
    if dr is None:
        S.stamp(ax, sub="decisive_runs.csv")
    return facts


def panel_mt(ax, gate):
    mt = gate.table("mt_offsets")
    facts = {}
    ax.axvline(0, color=S.INK2, lw=0.5, zorder=1)
    if mt is None:
        S.stamp(ax, sub="mt_offsets.csv")
        return facts
    q = mt[mt.comparison.astype(str).str.startswith("ours") & (pd.to_numeric(mt.mw_max, errors="coerce") == 5.5)]
    rows = [("GP", "any located", "Gorda plate,\nall located"), ("MFZ", "abc", "Mendocino FZ,\nquality A–C"),
            ("MFZ", "any located", "Mendocino FZ,\nall located")]
    yt, yl = [], []
    for i, (seg, sub, lab) in enumerate(rows):
        y = i * 1.0
        n = None
        for rd, fill, dy in (("bsl", True, -0.13), ("bsf", False, 0.13)):
            r = q[q.group.eq(seg) & q.subset.eq(sub) & q.mt_reading.eq(rd)]
            if not len(r) or not np.isfinite(r["median"].iloc[0]):
                continue
            r = r.iloc[0]
            ax.plot([r.lo95, r.hi95], [y + dy] * 2, color=S.SRC_COL["mt"], lw=0.9, zorder=3)
            ax.plot(r["median"], y + dy, "*", ms=5.0, mfc=S.SRC_COL["mt"] if fill else "white", mec=S.SRC_COL["mt"],
                    mew=0.6, zorder=5)
            n = int(r.n)
            facts[f"{seg}:{sub}:{rd}"] = dict(n=n, median=float(r["median"]), lo95=float(r.lo95), hi95=float(r.hi95))
        yt.append(y)
        yl.append(f"{lab}, n = {n}" if n else lab)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, linespacing=1.0)
    ax.tick_params(axis="y", length=0, pad=2, labelsize=S.FS["small"] - 0.5)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlim(-10, 35)
    S.clean(ax, left=False, grid_axis="x")
    ax.set_xlabel("our depth − centroid depth (km)")
    ax.set_title("moment-tensor centroids, Mw < 5.5", fontsize=S.FS["small"], loc="left", pad=2)
    return facts


def title_sentence(words):
    gp, mfz = words.get("GP"), words.get("MFZ")
    if gp == "below" and mfz == "below":
        return ("Independent ocean-bottom depths place the base of seismicity below the 800 °C isotherm in both the "
                "Gorda plate interior and the Mendocino fault zone.")
    if gp == "below" and mfz:
        return ("Independent ocean-bottom depths place the base of seismicity below the 800 °C isotherm in the Gorda "
                f"plate interior; in the Mendocino fault zone the result is {mfz}.")
    if gp and mfz:
        return (f"Independent ocean-bottom depths: the base of seismicity is {gp} the 800 °C isotherm in the Gorda "
                f"plate interior and {mfz} in the Mendocino fault zone.")
    return "Independent ocean-bottom depths and the base of seismicity."


def make(cfg):
    S.use()
    gate = C.Gate(cfg)
    words = C.verdict_words(gate)
    W, H = S.COL2, 12.0
    fig = S.fig_cm(W, H)
    yT, hT = 6.35, 4.15
    axA = S.axes_cm(fig, 1.05, yT, 4.55, hT)
    axB = S.axes_cm(fig, 6.0, yT, 4.55, hT)
    axC1 = S.axes_cm(fig, 12.2, yT + 2.6, 5.85, 1.55)
    axC2 = S.axes_cm(fig, 12.2, yT, 5.85, 2.2)
    yB, hB = 0.85, 4.35
    axD = S.axes_cm(fig, 5.6, yB, 6.0, hB)
    axE = S.axes_cm(fig, 14.4, yB + 1.55, 3.65, 2.4)
    d = ecdf_inputs(cfg, gate)
    nA = panel_ecdf(axA, d["GP"], "GP", True)
    nB = panel_ecdf(axB, d["MFZ"], "MFZ", False)
    for ax, seg in ((axA, "GP"), (axB, "MFZ")):
        res = words.get(seg)
        ax.set_title(SEG_TITLE[seg] + (f"\nindependent test: {res}" if res else ""), fontsize=S.FS["base"],
                     fontweight="bold", loc="left", pad=3, linespacing=1.1)
    fo = panel_offsets([axC1, axC2], gate)
    axC1.text(0.0, 1.32, "paired depth offsets", transform=axC1.transAxes, fontsize=S.FS["base"], fontweight="bold",
              ha="left", va="bottom")
    fd = panel_summary(axD, cfg, gate, words)
    fe = panel_mt(axE, gate)
    # legends
    axL = S.axes_cm(fig, 1.0, yT + hT + 0.85, 11.0, 0.5)
    axL.axis("off")
    hs = [Line2D([], [], color=S.SRC_COL["ours"], lw=1.3, label="this study, well-constrained depths"),
          Line2D([], [], color=S.SRC_COL["ours_pairs"], lw=0.9, label="this study, matched events"),
          Patch(facecolor=S.SRC_COL["ind"], alpha=0.45, edgecolor=S.SRC_COL["ind"], lw=0.6,
                label="independent catalog, same events"),
          Patch(facecolor=S.SRC_COL["ind_all"], alpha=0.45, edgecolor=S.SRC_COL["ind_all"], lw=0.6,
                label="independent catalog, all events")]
    axL.legend(handles=hs, loc="lower left", ncol=2, frameon=False, borderaxespad=0, columnspacing=1.0,
               handlelength=1.6, labelspacing=0.25)
    axL2 = S.axes_cm(fig, 12.0, 0.1, 6.2, 0.75)
    axL2.axis("off")
    hs2 = [Line2D([], [], ls="", marker="o", ms=3.0, mfc=S.INK2, mec=S.INK2,
                  label="independent depth below sea level"),
           Line2D([], [], ls="", marker="o", ms=3.0, mfc="white", mec=S.INK2, mew=0.8,
                  label="independent depth below the seafloor"),
           Line2D([], [], ls="", marker="|", ms=4.5, mew=0.9, color=S.INK2, label="plate model (GDH1)")]
    axL2.legend(handles=hs2, loc="lower left", ncol=1, frameon=False, borderaxespad=0, handlelength=1.0,
                labelspacing=0.15)
    for ax, s_, dx, dy in ((axA, "a", -0.95, 0.45), (axB, "b", -0.3, 0.45), (axC1, "c", -0.95, 0.55),
                           (axD, "d", -5.45, 0.25), (axE, "e", -2.1, 0.3)):
        S.letter(ax, s_, dx=dx, dy=dy)
    size = S.save(fig, cfg["out"], NAME)
    status = "complete" if (gate.final and gate.table("decisive_runs") is not None) else "awaiting gate result"
    off_txt = ""
    if fo:
        parts = []
        for seg in ("GP", "MFZ"):
            a1, a2 = fo.get(f"{seg}_R1"), fo.get(f"{seg}_R2")
            if a1 and a2:
                parts.append(f"{SEG_TITLE[seg]} {a1['off']:+.1f} km ({a1['lo95']:+.1f} to {a1['hi95']:+.1f}; "
                             f"n = {a1['n']}) with the independent depths below sea level, {a2['off']:+.1f} km below "
                             f"the seafloor")
        off_txt = (" Median offsets (95% intervals): " + "; ".join(parts) + ".").replace("(-", "(−").replace(
            " -", " −")
    cap = (f"**{title_sentence(words)}** "
           "**a**, **b**, Cumulative distributions of event depth minus the local 800 °C isotherm depth (half-space "
           "cooling) for our well-constrained depths, our depths of the events matched in the independent "
           "ocean-bottom catalog of Niksejel & Zhang (2026), the independent depths of the same events, and all "
           "independent events of the segment. The independent catalog states no depth datum; its bands span the "
           "readings below sea level (solid edge) and below the seafloor (dashed edge). Dotted line: 0.9, the base "
           "of seismicity (D90). Grey: within 3 km of the isotherm or above it. **c**, Depth offsets of the same "
           "earthquakes, ours minus independent (filled: independent depths below sea level; outline: below the "
           "seafloor); dot and bar: median and 95% block-bootstrap interval." + off_txt +
           " **d**, Median over 0.5° bins of D90 minus the 800 °C isotherm depth for each depth source: dot, "
           "half-space; tick, plate model GDH1; thin bar, 95% of the draws (bootstrap, location and thermal "
           "parameters); thick bar, the range between the two datum readings. The Blanco transform, located with "
           "the same catalog and method, is the reference. **e**, Our depth minus the moment-tensor centroid depth "
           "of the same earthquake (filled: centroid below sea level; open: below the seafloor; Extended Data "
           "Fig. 5).")
    return [dict(name=NAME, title="Fig. 3 · Independent depths and the base of seismicity",
                 files=[f"{NAME}.pdf", f"{NAME}.png"], size_cm=size, caption=cap, status=status,
                 gate_inputs=["pairs_primary.parquet", "npop.parquet", "offsets.csv", "offset_meta.json",
                              "decisive_runs.csv", "mt_offsets.csv", "verdict.csv"],
                 inputs=["q2_events", "groups_main (Q2)", "age_grid", "Q2 code (blob)"],
                 facts=dict(words=words, ecdf_n=dict(GP=nA, MFZ=nB), offsets=fo, summary=fd, mt=fe,
                            gate_tables=gate.status()))]
