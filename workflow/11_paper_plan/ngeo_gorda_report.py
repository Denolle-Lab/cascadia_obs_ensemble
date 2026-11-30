#!/usr/bin/env python3
"""Gate test "Gorda depths" (D-B118): verdict (RULES section 10), figures and the self-contained HTML report.

  python ngeo_gorda_report.py            verdict.csv, figures, <BIG>/report.html
  python ngeo_gorda_report.py --flagged  prints the computations whose decisive probabilities lie near a threshold
                                         (RULES 9.5; input of the 10,000-draw rerun), comma separated

Every number in the report text is read from the tables written by the other stages.
"""
from __future__ import annotations

import base64
import html
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "08_figures"))
import ngeo_gorda_common as C  # noqa: E402
from scm_palettes import scm_cmap  # noqa: E402

Q = C.Q
P = C.P
FIG = C.BIG / "figures"
OK = {"blue": "#0072B2", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "verm": "#D55E00", "purple": "#CC79A7", "black": "#000000", "grey": "#999999"}
CAT_COL = {"BELOW": OK["blue"], "WITHIN": OK["verm"], "MARGINAL": OK["orange"], "NOT COMPUTABLE": OK["grey"]}
CAT_MK = {"BELOW": "o", "WITHIN": "s", "MARGINAL": "D", "NOT COMPUTABLE": "x"}
RUN_LABEL = {"a": "(a) ours - paired offset", "a_cal": "(a-cal) + Blanco calibration", "b": "(b) Niksejel, paired",
             "b_cal": "(b-cal) Niksejel - beta", "c_pop": "(c-pop) Niksejel population",
             "geom": "(geom) Niksejel, d_OBS <= 15 km", "b_decl": "(b-decl) paired, no sequences",
             "c_pop_decl": "(c-pop-decl) population, no sequences"}
DECISIVE = ["a", "a_cal", "b", "b_cal", "c_pop", "geom"]
SEQFREE = ["b_decl", "c_pop_decl"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "font.family": "DejaVu Sans",
                     "savefig.dpi": 220})


def rd(name, big=False):
    p = (C.BIG if big else C.OUT) / name
    return pd.read_csv(p) if p.exists() else None


# ------------------------------------------------------------------ verdict
def flagged():
    D = rd("decisive_runs.csv")
    x = D[D.kind.isin(["decisive", "sequence-free"]) & D.near_threshold.astype(str).eq("True")]
    return sorted(set(x.run))


def decisive_table():
    """K=1000 rows; flagged computations replaced by their 10,000-draw rerun (the rerun decides, RULES 9.5)."""
    D = rd("decisive_runs.csv").assign(K=1000)
    fl = flagged()
    D10 = rd("decisive_runs_K10000.csv", big=True)
    if fl:
        assert D10 is not None and set(fl) <= set(D10.run), f"flagged {fl} without a 10,000-draw rerun"
        D = pd.concat([D[~D.run.isin(fl)], D10[D10.run.isin(fl)].assign(K=10000)], ignore_index=True)
    order = {r: i for i, r in enumerate(DECISIVE + SEQFREE)}
    D["o"] = D.run.map(order)
    return D.sort_values(["seg", "o", "reading"]).drop(columns="o").reset_index(drop=True), fl


def verdict():
    D, fl = decisive_table()
    FM = rd("false_match.csv")
    MT = rd("mt_offsets.csv")
    SEC = rd("secondary.csv")
    CT = rd("controls.csv")
    seg_out, rows = {}, []
    for s in C.SEGS:
        d = D[(D.seg == s) & D.run.isin(DECISIVE)]
        assert len(d) == 12, (s, len(d))
        below = bool((d.category == "BELOW").all())
        w = D[(D.seg == s) & D.run.isin(["a", "b"])]
        within = bool((w.category == "WITHIN").all() and len(w) == 4)
        fm = FM[(FM.seg == s) & FM.used.astype(str).eq("True")].rate.iloc[0]
        under = bool((d.category == "NOT COMPUTABLE").any() or fm > 0.10)
        labels = []
        if below:
            out = "BELOW"
            if not d.old_side_below.astype(str).eq("True").all():
                labels.append("conditional on the two-sided transform geotherm" if s == "MFZ" else
                              "old-side variant not BELOW")
        elif within:
            out = "WITHIN"
            g = d[d.run.eq("geom")]
            if (g.category == "BELOW").all():
                labels.append("contested by the near-OBS subset")
        elif under:
            out = "UNDERPOWERED"
        else:
            out = "MARGINAL"
        sf = D[(D.seg == s) & D.run.isin(SEQFREE)]
        seq_ok = bool((sf.category == "BELOW").all())
        seg_out[s] = dict(outcome=out, labels=labels, seq_free_below=seq_ok, fm_rate=float(fm),
                          not_below=";".join(f"{r.run} {r.reading}: {r.category}" for r in d.itertuples()
                                             if r.category != "BELOW"),
                          seq_free=";".join(f"{r.run} {r.reading}: {r.category} ({r.n_events:.0f} events)"
                                            for r in sf.itertuples()))
    # overall (section 10)
    down = []
    if all(seg_out[s]["outcome"] == "BELOW" for s in C.SEGS):
        overall, sub = "SURVIVE", ""
        if not all(seg_out[s]["seq_free_below"] for s in C.SEGS):
            down.append("sequence-dependent")
        w = json.loads(MT[MT.comparison.str.startswith("MT weakening")].subset.iloc[0])
        if w.get("downgrade"):
            down.append("primary depths contested by centroid depths")
        for s in C.SEGS:
            g = SEC[(SEC.source == "Gong & Lee 2025") & SEC.item.str.startswith(f"(b)-type run {s}")]
            if len(g) == 2 and (g.value == "WITHIN").all():
                down.append("contested by Gong & Lee")
        if down:
            overall, sub = "INCONCLUSIVE", "; ".join(down)
    elif all(seg_out[s]["outcome"] == "WITHIN" for s in C.SEGS):
        overall, sub = "KILL", ""
    else:
        overall = "INCONCLUSIVE"
        outs = [seg_out[s]["outcome"] for s in C.SEGS]
        if "UNDERPOWERED" in outs:
            sub = "UNDERPOWERED"
        elif sorted(outs) == ["BELOW", "WITHIN"]:
            sub = "SPLIT"
        else:
            sub = "MARGINAL"
    # labels that never change a category (section 13.2): block resampling (17), (a) with sig_z 0 (16).
    # extra_labels: registered labels of section 13.2. descriptive_labels: added after the adversarial verification
    # (2026-11-30, post-hoc, RULES section 14); they restate reported controls next to the segment outcome.
    lab = []
    seg_lab = {s: [] for s in C.SEGS}
    seg_desc = {s: [] for s in C.SEGS}
    if CT is not None:
        b17 = CT[CT.run.str.startswith("17 ")]
        if (b17.category != "BELOW").any():
            lab.append("a (b)/(c-pop) run fails under block resampling")
        for s in C.SEGS:
            for R in ("R1", "R2"):
                a = D[(D.seg == s) & (D.run == "a") & (D.reading == R)]
                c16 = CT[CT.run.str.startswith("16 ") & (CT.seg == s) & (CT.reading == R)]
                if len(a) and len(c16) and c16.category.iloc[0] != a.category.iloc[0]:
                    seg_lab[s].append(f"{s} (a) {a.category.iloc[0]} only with sig_z draws ({R}; control 16 "
                                      f"{c16.category.iloc[0]}, P_far+ {c16['HSC_800:P_far_plus'].iloc[0]:.3f} at "
                                      f"1,000 draws)")
                c18 = CT[CT.run.str.startswith("18 ") & (CT.seg == s) & (CT.reading == R)]
                if len(a) and len(c18) and c18.category.iloc[0] != a.category.iloc[0]:
                    seg_desc[s].append(f"(a) with the tail offset {c18.category.iloc[0]} ({R}, control 18)")
                c8 = CT[CT.run.str.startswith("8 (c-pop) 2012-13") & (CT.seg == s) & (CT.reading == R)]
                if len(c8) and c8.category.iloc[0] not in ("BELOW", "NOT COMPUTABLE"):
                    seg_desc[s].append(f"Niksejel 2012-13 population {c8.category.iloc[0]} ({R}, control 8)")
            ob = D[(D.seg == s) & D.run.isin(["b", "c_pop", "geom"]) & (D.category == "BELOW")]
            nob = ob[~ob.old_side_below.astype(str).eq("True")]
            if len(nob):
                seg_desc[s].append("independent base not BELOW the old-side 800 C isotherm in "
                                   + ", ".join(f"{r.run} {r.reading}" for r in nob.itertuples()))
            c9 = CT[CT.run.str.startswith("9 ") & (CT.seg == s)]
            sf = D[(D.seg == s) & D.run.isin(SEQFREE)]
            if (sf.category == "NOT COMPUTABLE").any() and len(c9) and (c9.category == "BELOW").all():
                seg_desc[s].append("sequence-free runs computable and BELOW with Uhrhammer windows (control 9)")
    for s in C.SEGS:
        rows.append(dict(level="segment", seg=s, outcome=seg_out[s]["outcome"], labels="; ".join(seg_out[s]["labels"]),
                         decisive_not_below=seg_out[s]["not_below"], sequence_free=seg_out[s]["seq_free"],
                         sequence_free_all_below=seg_out[s]["seq_free_below"], false_match_rate=seg_out[s]["fm_rate"],
                         extra_labels="; ".join(seg_lab[s]), descriptive_labels="; ".join(seg_desc[s])))
    gate = "PASS" if overall == "SURVIVE" else "FAIL"
    rows.append(dict(level="overall", seg="GP+MFZ", outcome=overall, labels=sub, decisive_not_below="",
                     sequence_free="", gate=gate, flagged_10000=",".join(fl), extra_labels="; ".join(lab)))
    V = pd.DataFrame(rows)
    V.to_csv(C.OUT / "verdict.csv", index=False, float_format="%.4g")
    return V, D, seg_out, overall, sub, gate, fl


# ------------------------------------------------------------------ figures
def coast(ax):
    f = Q.BIG / "coast_i.txt"
    if not f.exists():
        return
    seg = []
    for ln in f.read_text().splitlines():
        if ln.startswith(">"):
            if len(seg) > 1:
                a = np.array(seg)
                ax.plot(a[:, 0], a[:, 1], color="0.35", lw=0.5, zorder=2)
            seg = []
        else:
            seg.append([float(v) for v in ln.split()[:2]])
    if len(seg) > 1:
        a = np.array(seg)
        ax.plot(a[:, 0], a[:, 1], color="0.35", lw=0.5, zorder=2)


def fig_map(PA, NP, E, ms, st):
    fig, ax = plt.subplots(figsize=(7.0, 4.6), constrained_layout=True)
    ax.scatter(NP.lon, NP.lat, s=2, c=OK["grey"], lw=0, label=f"Niksejel & Zhang GP/MFZ, own epicentre (n {len(NP):,})",
               rasterized=True)
    ax.scatter(PA.lon, PA.lat, s=3, c=OK["sky"], lw=0, label=f"paired v6.1 events, P_all (n {len(PA):,})",
               rasterized=True)
    e = E[E.seg.isin(C.SEGS)]
    ax.scatter(e.lon, e.lat, s=6, c=OK["verm"], marker="D", lw=0, label=f"Q2 set E, GP/MFZ (n {len(e):,})")
    o = st[(st.elev < 0) & (st.s1 >= C.W0s) & (st.s0 <= C.W1s)]
    ax.scatter(o.lon, o.lat, s=14, marker="^", facecolor="none", edgecolor="k", lw=0.6,
               label=f"OBS operating in W (n {len(o)})")
    for r in ms.itertuples():
        L, T = C.gk_window(r.mag)
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(r.lon + L * np.sin(th) / (P.KM * np.cos(np.radians(r.lat))), r.lat + L * np.cos(th) / P.KM,
                ls="--", lw=0.6, c=OK["purple"])
        ax.scatter(r.lon, r.lat, s=60, marker="*", c=OK["purple"], edgecolor="k", lw=0.3, zorder=5)
    ax.plot([], [], ls="--", c=OK["purple"], marker="*", label="ComCat M >= 5 (GP/MFZ/MTJ) and Gardner-Knopoff radius")
    pts, sub, tj = P.pb2002()
    for k in ("OSR", "OTF"):
        ax.plot(pts[k][:, 0], pts[k][:, 1], ".", ms=0.5, c="0.2")
    coast(ax)
    ax.set_xlim(-128.2, -123.8)
    ax.set_ylim(39.7, 42.9)
    ax.set_aspect(1 / np.cos(np.radians(41.3)))
    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.legend(fontsize=6, loc="upper right", markerscale=1.5, framealpha=0.9)
    fig.savefig(FIG / "map.png")
    plt.close(fig)


def fig_offsets(PA, O):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2), constrained_layout=True)
    prim = O[O.primary & O.reading.eq("R1")].set_index("seg")
    for j, s in enumerate(C.SEGS):
        x = PA[PA.seg.eq(s)]
        ps = prim.loc[s, "set"]
        xp = x[x.in_E] if ps == "P_E" else x[x.in_abc]
        ax = axs[0, j]
        bins = np.arange(-30, 40, 2)
        ax.hist(x.d_R1, bins=bins, color=OK["grey"], alpha=0.7, label=f"P_all (n {len(x)})")
        ax.hist(xp.d_R1, bins=bins, color=OK["blue"], alpha=0.85, label=f"{ps} (n {len(xp)}), primary")
        r = prim.loc[s]
        ax.axvline(0, c="k", lw=0.6)
        ax.axvspan(r.lo95, r.hi95, color=OK["orange"], alpha=0.25, lw=0)
        ax.axvline(r.off, c=OK["orange"], lw=1.2, label=f"primary median {r.off:+.1f} km (95% {r.lo95:+.1f} to {r.hi95:+.1f})")
        ax.set_title(f"{s}: ours minus Niksejel & Zhang (R1, km)")
        ax.set_xlabel("depth offset ours - independent (km)")
        ax.set_ylabel("pairs")
        ax.legend(fontsize=6)
        ax = axs[1, j]
        ax.scatter(x.d_obs_n, x.d_R1, s=4, c=OK["sky"], lw=0, label="P_all pairs", rasterized=True)
        ax.scatter(xp.d_obs_n, xp.d_R1, s=8, c=OK["blue"], lw=0, label=ps)
        edges = np.array([0, 10, 15, 20, 30, 40, 60, 100])
        mid, med = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (x.d_obs_n >= a) & (x.d_obs_n < b)
            if m.sum() >= 10:
                mid.append(0.5 * (a + b))
                med.append(np.median(x.d_R1[m]))
        ax.plot(mid, med, "-o", c=OK["verm"], ms=3, lw=1.2, label="binned median (>= 10 pairs)")
        ax.axhline(0, c="k", lw=0.6)
        ax.set_xlabel("Niksejel epicentre to nearest operating OBS, d_OBS (km)")
        ax.set_ylabel("ours - Niksejel (R1, km)")
        ax.legend(fontsize=6)
    fig.savefig(FIG / "offsets.png")
    plt.close(fig)


def fig_forest(D, Q2G):
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 5.0), sharey=True, constrained_layout=True)
    runs = DECISIVE + SEQFREE
    labels = []
    for j, s in enumerate(C.SEGS):
        ax = axs[j]
        y = 0
        ticks = []
        for run in runs:
            for R in ("R1", "R2"):
                r = D[(D.seg == s) & (D.run == run) & (D.reading == R)]
                if not len(r):
                    continue
                r = r.iloc[0]
                for k, dy, mk in (("HSC_800", -0.15, None), ("GDH1_800", 0.15, None)):
                    med, lo, hi = r[f"{k}:med"], r[f"{k}:q2_5"], r[f"{k}:q97_5"]
                    col = CAT_COL[r.category]
                    if np.isfinite(med):
                        ax.plot([max(lo, -15), hi], [y + dy] * 2, c=col, lw=1.2)
                        ax.plot(med, y + dy, CAT_MK[r.category], c=col, ms=4 if k == "HSC_800" else 3.2,
                                mfc=col if k == "HSC_800" else "white")
                ticks.append((y, f"{RUN_LABEL[run]} {R}"))
                y += 1
            y += 0.4
        # Q2 main reference
        q = Q2G[(Q2G.group == f"seg:{s}")].set_index("level")
        for k, dy in (("HSC_800", -0.15), ("GDH1_800", 0.15)):
            ax.plot([q.loc[k, "bias_lo95"], q.loc[k, "bias_hi95"]], [y + dy] * 2, c="k", lw=1.2)
            ax.plot(q.loc[k, "bias"], y + dy, "o", c="k", ms=4 if k == "HSC_800" else 3.2,
                    mfc="k" if k == "HSC_800" else "white")
        ticks.append((y, "Q2 main (our depths, set E)"))
        ax.axvline(0, c="0.3", lw=0.6)
        ax.axvline(3, c="0.3", lw=0.6, ls="--")
        ax.set_xlabel("b = D90 - z(800 C) (km)")
        ax.set_title(f"{s}: filled HSC 800 C, open GDH1 800 C")
        ax.set_xlim(-12, 30)
        labels = ticks
    axs[0].set_yticks([t[0] for t in labels])
    axs[0].set_yticklabels([t[1] for t in labels], fontsize=6.5)
    axs[0].invert_yaxis()
    hs = [axs[1].plot([], [], CAT_MK[cat], c=col, label=cat)[0] for cat, col in CAT_COL.items()]
    fig.legend(handles=hs, fontsize=6.5, loc="outside lower center", ncol=4,
               title="category (HSC + GDH1); positive b = base below the 800 C isotherm; dashed line: 3 km",
               title_fontsize=6.5, frameon=False)
    fig.savefig(FIG / "forest.png")
    plt.close(fig)


def fig_depths(PA, NP, E, U):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True, sharey=True)
    for j, s in enumerate(C.SEGS):
        ax = axs[j]
        e = E[E.seg.eq(s)]
        x = PA[PA.seg.eq(s)]
        n = NP[NP.seg.eq(s)]
        for v, lab, col, ls in ((e.depth, f"ours, Q2 set E (n {len(e)})", OK["verm"], "-"),
                                (x.z_ours, f"ours, paired P_all (n {len(x)})", OK["orange"], "--"),
                                (x.zn_R1, f"Niksejel R1, paired (n {len(x)})", OK["blue"], "--"),
                                (n.depth, f"Niksejel R1, population (n {len(n)})", OK["sky"], "-")):
            v = np.sort(np.asarray(v, float))
            ax.plot(np.arange(1, len(v) + 1) / len(v), v, c=col, ls=ls, lw=1.2, label=lab)
        u = U[(U.grouping == "seg") & (U.key == s)]
        lo = np.nanmin(u[["HSC_800", "GDH1_800"]].values)
        hi = np.nanmax(u[["HSC_800", "GDH1_800"]].values)
        ax.axhspan(lo, hi, color=OK["green"], alpha=0.25, lw=0, label="800 C isotherms of Q2 units (HSC, GDH1), bsl")
        ax.axvline(0.9, c="0.3", lw=0.6, ls=":")
        ax.set_title(f"{s}: cumulative depth distributions (bsl)")
        ax.set_xlabel("cumulative fraction (D90 at 0.9)")
        ax.set_ylim(50, -2)
        ax.legend(fontsize=5.8, loc="lower left")
    axs[0].set_ylabel("depth below sea level (km)")
    fig.savefig(FIG / "depths.png")
    plt.close(fig)


def fig_cal(CAL):
    t = CAL[(CAL.ref == "Lange abs") & CAL.item.eq("beta = median(N - ref)") & CAL.reading_ref.eq("bsl")]
    cls = ["all", "d_obs<=15", "d_obs 15-30", "d_obs>30", "lon West (WBD/EBD)", "lon Surveyor",
           "lon Cascadia Depression", "lon Blanco Ridge", "lon Gorda Depression"]
    cls = [c for c in cls if t[(t.cls == c) & (t.reading_N == "R1")].n.iloc[0] >= 20]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    fig.subplots_adjust(bottom=0.28, top=0.88, left=0.1, right=0.98)
    for i, cl in enumerate(cls):
        for R, dx, col in (("R1", -0.12, OK["blue"]), ("R2", 0.12, OK["orange"])):
            r = t[(t.cls == cl) & (t.reading_N == R)]
            if not len(r) or not np.isfinite(r.value.iloc[0]):
                continue
            r = r.iloc[0]
            ax.plot([i + dx] * 2, [r.lo95, r.hi95], c=col, lw=1.4)
            ax.plot(i + dx, r.value, "o" if R == "R1" else "s", c=col, ms=4)
            ax.text(i + dx, min(r.lo95, r.value) - 0.6, f"{int(r.n)}", fontsize=5, ha="center", va="top")
    ax.plot([], [], "o", c=OK["blue"], label="Niksejel read bsl (R1)")
    ax.plot([], [], "s", c=OK["orange"], label="Niksejel read bsf (R2)")
    ax.axhline(0, c="k", lw=0.6)
    for v in (-1.5, 1.5):
        ax.axhline(v, c="0.5", lw=0.5, ls="--")
    ax.set_xticks(range(len(cls)))
    ax.set_xticklabels([c.replace("lon ", "") for c in cls], rotation=25, ha="right", fontsize=6.5)
    ax.set_ylabel("beta = median(Niksejel - Lange) (km)")
    ax.set_title("Niksejel & Zhang minus Lange et al. (absolute, read bsl) at Blanco; n pairs below each bar\n"
                 "(d_OBS > 30 km: fewer than 20 pairs, not shown; it takes the all-pairs beta)", fontsize=7.5)
    ax.set_ylim(-8, 4)
    ax.legend(fontsize=6.5)
    fig.savefig(FIG / "calibration.png")
    plt.close(fig)


def fig_mt(MTP):
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.3), constrained_layout=True)
    a = MTP[MTP.kind.eq("ours-MT") & MTP.seg.isin(C.SEGS) & (MTP.mw < 5.5)]
    for s, col in zip(C.SEGS, (OK["blue"], OK["verm"])):
        x = a[a.seg.eq(s)]
        axs[0].scatter(x.z_mt, x.z_ours, s=12, c=col, label=f"{s} (n {len(x)})", edgecolor="k", lw=0.2)
    b = MTP[MTP.kind.eq("Niksejel-MT") & (MTP.mw < 5.5)]
    axs[1].scatter(b.z_mt, b.z_n, s=14, c=OK["green"], edgecolor="k", lw=0.2, label=f"box, all segments (n {len(b)})")
    for ax, yl in zip(axs, ("v6.1 depth (km bsl)", "Niksejel depth, R1 (km)")):
        ax.plot([0, 70], [0, 70], c="0.3", lw=0.6)
        ax.set_xlim(0, 35)
        ax.set_ylim(0, 70)
        ax.set_xlabel("ComCat moment-tensor centroid depth (km)")
        ax.set_ylabel(yl)
        ax.legend(fontsize=6.5)
    axs[0].set_title("ours vs centroid (any located v6.1 event, Mw < 5.5)")
    axs[1].set_title("Niksejel vs centroid (Mw < 5.5)")
    fig.savefig(FIG / "mt.png")
    plt.close(fig)


def fig_post(PA, NP, MTPROD):
    """Post-verification figure: MFZ P_E depths in both catalogs by d_OBS class; Niksejel depth distributions by
    d_OBS class (MFZ) and inside / outside the Gardner-Knopoff windows (GP) with the 2014 M 6.8 centroid depths."""
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), constrained_layout=True)
    cls = [("d_OBS<=15", lambda d: d <= 15, OK["blue"]), ("d_OBS 15-30", lambda d: (d > 15) & (d <= 30), OK["orange"]),
           (">30 km", lambda d: d > 30, OK["verm"])]
    x = PA[PA.seg.eq("MFZ") & PA.in_E]
    ax = axs[0]
    for lab, f, col in cls:
        m = f(x.d_obs_n.values)
        ax.scatter(x.zn_R1[m], x.z_ours[m], s=7, c=col, lw=0, label=f"{lab} (n {m.sum()})")
    ax.plot([0, 45], [0, 45], c="0.3", lw=0.6)
    ax.set_xlim(0, 45)
    ax.set_ylim(0, 45)
    ax.set_xlabel("Niksejel depth, R1 (km)")
    ax.set_ylabel("our depth (km bsl)")
    ax.set_title("(a) MFZ, P_E pairs, by d_OBS", fontsize=7.5)
    ax.legend(fontsize=5.8, loc="lower right")
    bins = np.arange(0, 46, 1.0)
    ax = axs[1]
    n = NP[NP.seg.eq("MFZ")]
    for lab, f, col in cls:
        m = f(n.d_obs.values)
        ax.hist(n.depth[m], bins=bins, histtype="step", color=col, lw=1.2, density=True, label=f"{lab} (n {m.sum()})")
    ax.set_xlabel("Niksejel depth, R1 (km)")
    ax.set_ylabel("density")
    ax.set_title("(b) MFZ, Niksejel population", fontsize=7.5)
    ax.legend(fontsize=5.8)
    ax = axs[2]
    g = NP[NP.seg.eq("GP")]
    for lab, m, col in (("inside GK windows", g.seq_gk.values, OK["verm"]),
                        ("outside GK windows", ~g.seq_gk.values, OK["blue"])):
        ax.hist(g.depth[m], bins=bins, histtype="step", color=col, lw=1.2, density=True, label=f"{lab} (n {m.sum()})")
    cz = MTPROD[MTPROD.event_id.eq("nc72182046")].derived_depth.dropna().unique()
    for i, z in enumerate(sorted(cz)):
        ax.axvline(z, c=OK["purple"], lw=0.8, ls="--", label="2014 M 6.8 ComCat centroids" if i == 0 else None)
    ax.set_xlabel("Niksejel depth, R1 (km)")
    ax.set_ylabel("density")
    ax.set_title("(c) GP, Niksejel population", fontsize=7.5)
    ax.legend(fontsize=5.8, loc="upper left")
    fig.savefig(FIG / "post.png")
    plt.close(fig)


# ------------------------------------------------------------------ html helpers
def img(name, alt):
    p = FIG / name
    b = base64.b64encode(p.read_bytes()).decode()
    return f"<figure><img src='data:image/png;base64,{b}' alt='{html.escape(alt)}'><figcaption>{html.escape(alt)}" \
           f"</figcaption></figure>"


def tbl(df, fmt="{:.2f}"):
    h = "<div class='tw'><table><thead><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + \
        "</tr></thead><tbody>"
    for _, r in df.iterrows():
        h += "<tr>" + "".join(
            f"<td>{html.escape('' if (isinstance(v, float) and not np.isfinite(v)) else (fmt.format(v) if isinstance(v, float) else str(v)))}</td>"
            for v in r.values) + "</tr>"
    return h + "</tbody></table></div>"


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()


def f1(v):
    return f"{v:+.1f}"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    V, D, seg_out, overall, sub, gate, fl = verdict()
    O = rd("offsets.csv")
    O10 = rd("offsets_K10000.csv", big=True)
    FM = rd("false_match.csv")
    PS = rd("pairs_summary.csv")
    CAL = rd("calibration_blanco.csv")
    lange_res_spk = str(CAL[CAL.item.astype(str).str.startswith("depth resolution")].value.iloc[0])
    CAL["value"] = pd.to_numeric(CAL.value, errors="coerce")
    CT = rd("controls.csv")
    MT = rd("mt_offsets.csv")
    STP = rd("mt_steps.csv")
    SEC = rd("secondary.csv")
    CHK = rd("checks.csv")
    SPK = rd("spikes.csv")
    PA = pd.read_parquet(C.BIG / "pairs_primary.parquet")
    PA = PA[~PA.spike]
    NP = pd.read_parquet(C.BIG / "npop.parquet")
    NP = NP[~NP.spike]
    E = pd.read_parquet(Q.BIG / "events_q2_main.parquet")
    U = pd.read_parquet(C.BIG / "q2main_ext_K1000_U.parquet")
    Q2G = pd.read_csv(Q.OUT / "groups_main.csv")
    MTP = pd.read_csv(C.BIG / "mt_pairs.csv")
    ms = C.mainshocks()
    st = C.stations()
    meta = json.loads((C.BIG / "offset_meta.json").read_text())
    # post-verification tables (ngeo_gorda_post.py; post-hoc, RULES section 14)
    C1920 = rd("controls_19_20.csv")
    PU = rd("post_units.csv")
    POS = rd("post_offset_subsets.csv")
    PAS = rd("post_a_strat.csv")
    PASO = rd("post_a_strat_offsets.csv")
    PND = rd("post_niksejel_depths.csv")
    PMY = rd("post_mfz_years.csv")
    PMS = rd("post_mainshocks.csv")
    MTPROD = pd.read_csv(C.EXT / "ngeo_comcat_mt_gorda/mt_products.csv")
    fig_map(PA, NP, E, ms, st)
    fig_offsets(PA, O)
    fig_forest(D, Q2G)
    fig_depths(PA, NP, E, U)
    fig_cal(CAL)
    fig_mt(MTP)
    fig_post(PA, NP, MTPROD)

    def drow(run, R, s):
        return D[(D.run == run) & (D.reading == R) & (D.seg == s)].iloc[0]

    def off(s, R, setn=None, tab=O):
        setn = setn or meta["primary"][s]
        return tab[(tab.seg == s) & (tab.set == setn) & (tab.reading == R)].iloc[0]

    def cal(cl, R, ref="Lange abs"):
        return CAL[(CAL.ref == ref) & (CAL.cls == cl) & (CAL.reading_N == R) & (CAL.reading_ref == "bsl")].iloc[0]

    def mt(comp, sub_, grp, mwmax=5.5, rdg="bsl"):
        x = MT[(MT.comparison == comp) & (MT.subset == sub_) & (MT.group == grp) & (MT.mw_max == mwmax)
               & (MT.mt_reading == rdg)]
        return x.iloc[0]

    def ctl(name, R, s):
        x = CT[(CT.run == name) & (CT.reading == R) & (CT.seg == s)]
        return x.iloc[0] if len(x) else None

    head = git("rev-parse", "HEAD")
    now = pd.Timestamp.now(tz="US/Pacific").strftime("%Y-%m-%d %H:%M %Z")
    a1g, a1m, a2m = drow("a", "R1", "GP"), drow("a", "R1", "MFZ"), drow("a", "R2", "MFZ")
    b1g, b1m = drow("b", "R1", "GP"), drow("b", "R1", "MFZ")
    c1g, c1m = drow("c_pop", "R1", "GP"), drow("c_pop", "R1", "MFZ")
    g1g, g1m = drow("geom", "R1", "GP"), drow("geom", "R1", "MFZ")
    oG1, oG2, oM1, oM2 = off("GP", "R1"), off("GP", "R2"), off("MFZ", "R1"), off("MFZ", "R2")
    nk = MT[MT.comparison.str.startswith("MT weakening")].subset.iloc[0]
    wk = json.loads(nk)
    omt_g, omt_m = mt("ours - MT", "any located", "GP"), mt("ours - MT", "any located", "MFZ")
    omt_ma = mt("ours - MT", "abc", "MFZ")
    nmt = MT[(MT.comparison == "Niksejel - MT") & (MT.mw_max == 5.5) & (MT.n_reading == "R1")].iloc[0]
    tail_m = off("MFZ", "R1", "P_E|tail_q90")

    def rng(s, R="R1"):
        v = D[(D.seg == s) & (D.reading == R) & D.run.isin(["b", "c_pop", "geom"])]["HSC_800:med"]
        return f"{v.min():+.1f} to {v.max():+.1f}"
    def rr(s, R):
        v = D[(D.seg == s) & (D.reading == R) & D.run.isin(["b", "c_pop", "geom"])]["HSC_800:med"]
        return f"{v.min():+.1f} to {v.max():+.1f}"

    def ps(s, sub, setn=None, R="R1"):
        setn = setn or meta["primary"][s]
        x = POS[(POS.seg == s) & (POS.pair_set == setn) & (POS.subset == sub) & (POS.reading == R)]
        return x.iloc[0]

    def pu(run, R, s):
        return PU[(PU.run == run) & (PU.reading == R) & (PU.key == s)]

    def pmain(run, R, s):
        x = pu(run, R, s)
        return x.loc[x.n.idxmax()]

    def tr(run, R, s, col="Tbase_HSC"):
        x = pu(run, R, s)[col]
        return f"{x.min():.0f}-{x.max():.0f}" if x.min() != x.max() else f"{x.min():.0f}"

    def pas(s, R):
        return PAS[(PAS.seg == s) & (PAS.reading == R)].iloc[0]

    def pnd(s, sub):
        return PND[(PND.seg == s) & (PND.subset == sub)].iloc[0]

    RB, RBE, RBEo = "(b) Niksejel, paired P_all", "(b-E) Niksejel, P_E (control 1)", "(b-E) ours, P_E (control 1)"
    RC, RG, RQ = "(c-pop) Niksejel population", "(geom) Niksejel, d_OBS <= 15 km", "Q2 main (ours, set E)"
    oG10, oM10 = off("GP", "R1", tab=O10), off("MFZ", "R1", tab=O10)
    oG10b, oM10b = off("GP", "R2", tab=O10), off("MFZ", "R2", tab=O10)
    a10g = drow("a", "R1", "GP")
    c16g = ctl("16 (a) sig_z 0 in Q2 main", "R1", "GP")
    c18g2 = ctl("18 (a-tail) q90 offset", "R2", "GP")
    c6m, c21m = ctl("6 (a) offset P_E tier A", "R1", "MFZ"), ctl("21 (a-decl)", "R1", "MFZ")
    c18m = ctl("18 (a-tail) q90 offset", "R1", "MFZ")
    c8a, c8a2 = ctl("8 (c-pop) 2012-13", "R1", "MFZ"), ctl("8 (c-pop) 2012-13", "R2", "MFZ")
    c9b, c9c = ctl("9 (b-decl) Uhrhammer", "R1", "GP"), ctl("9 (c-pop-decl) Uhrhammer", "R1", "GP")
    m68 = PMS[PMS.id.eq("nc72182046")].iloc[0]
    old_b, old_c = drow("b", "R1", "MFZ"), drow("c_pop", "R1", "MFZ")
    be13 = pu(RBE, "R1", "MFZ").set_index("unit")
    be13r2 = pu(RBE, "R2", "MFZ").set_index("unit")
    ue = be13.n.idxmax()                                  # largest (b-E) MFZ unit
    gpm = pmain(RC, "R1", "GP")
    asg, asm = pas("GP", "R1"), pas("MFZ", "R1")
    asm2 = pas("MFZ", "R2")
    c20 = C1920[C1920.control.eq(20)]
    c20m = c20[(c20.set == "E") & (c20.seg == "MFZ")].set_index("matched")
    c19n = int(C1920[C1920.control.eq(19)].n_removed.sum())
    q2g = Q2G[Q2G.group.isin(["seg:GP", "seg:MFZ"])].set_index(["group", "level"])
    th = Q.THERMAL["HSC"]
    z5 = float(Q.isotherm_depth(800.0 / th["Tm"], Q.a_of(5.0, th["kappa"])))
    z10 = float(Q.isotherm_depth(800.0 / th["Tm"], Q.a_of(10.0, th["kappa"])))
    css = """
:root{--bg:#ffffff;--fg:#1b1d20;--mut:#5d6168;--line:#d6d8dc;--acc:#0b6aa2;--box:#f3f5f7;--warn:#a34a00;--ok:#0b6a3a}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#15171a;--fg:#e8e8ea;--mut:#a5a8ad;
 --line:#34373c;--acc:#7fc4e0;--box:#1e2125;--warn:#f0b35a;--ok:#7fd6a5}}
:root[data-theme="dark"]{--bg:#15171a;--fg:#e8e8ea;--mut:#a5a8ad;--line:#34373c;--acc:#7fc4e0;--box:#1e2125;
 --warn:#f0b35a;--ok:#7fd6a5}
body{background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;
 max-width:1060px;margin:0 auto;padding:16px}
h1{font-size:1.5em;margin:.2em 0}h2{font-size:1.18em;margin-top:1.8em;border-bottom:1px solid var(--line)}
h3{font-size:1.02em;margin-top:1.3em}.mut{color:var(--mut)}.box{background:var(--box);padding:10px 14px;
 border-radius:6px}.warn{color:var(--warn)}.tw{overflow-x:auto;max-width:100%}table{border-collapse:collapse;
 font-size:12.5px;margin:8px 0}th,td{border:1px solid var(--line);padding:3px 6px;text-align:left;vertical-align:top}
th{background:var(--box)}img{max-width:100%;background:#fff;border-radius:4px}figure{margin:10px 0}
figcaption{font-size:12.5px;color:var(--mut)}code{font-size:.92em;word-break:break-all}li{margin:.25em 0}
"""
    H = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-"
         f"width,initial-scale=1'><title>Gorda depths gate</title><style>{css}</style></head><body>"]
    H.append("<h1>Gate test \"Gorda depths\" (D-B118): does the Gorda plate break below its 800 C isotherm with "
             "independent depths?</h1>")
    H.append(f"<p class='mut'>Report written {now} (clock). Branch science/ngeo-gorda-depths, code at commit "
             f"<code>{head[:10]}</code>. Pre-registration: data/paper_plan/ngeo_gates/gorda_depths/RULES.md, commit "
             f"<code>{C.PREREG_COMMIT}</code>, {C.PREREG_TIME}, pushed before any paired offset or depth comparison "
             f"was computed.</p>")
    # ---------------- verdict box
    sG, sM = seg_out["GP"], seg_out["MFZ"]
    H.append("<div class='box'>")
    H.append(f"<p><b>Verdict (pre-registered rule, section 10): {overall}"
             f"{' (' + sub + ')' if sub else ''}. Gate outcome: {gate}.</b> The Nature Geoscience depth storyline "
             f"does not pass this gate.</p><ul>")
    H.append(f"<li>GP (Gorda plate interior): {sG['outcome']}, but fragile. All twelve decisive runs are BELOW; "
             f"(a) R1 passes with P_far+ {a1g['HSC_800:P_far_plus']:.3f} at 10,000 draws (threshold 0.95). It is "
             f"MARGINAL without Q2's location-noise draws (control 16, P_far+ {c16g['HSC_800:P_far_plus']:.3f}; "
             f"registered label 'GP (a) BELOW only with sig_z draws') and with the tail offset (control 18). The "
             f"primary GP offset rests on {int(oG1.n)} pairs. The sequence-free runs are NOT COMPUTABLE "
             f"({html.escape(sG['seq_free'])}): the registered Gardner-Knopoff window of the 2014 M 6.8 lasts "
             f"{m68.gk_days:.0f} days, the rest of the deployment. With the shorter Uhrhammer windows (control 9, "
             f"not decisive) the GP runs are computable and BELOW ({int(c9b.n_events)} and {int(c9c.n_events)} "
             f"events).</li>")
    H.append(f"<li>MFZ (Mendocino fault zone): {sM['outcome']}. Niksejel &amp; Zhang depths put the base BELOW "
             f"the two-sided 800 C geotherm in every decisive (b), (c-pop) and (geom) run ({rr('MFZ', 'R1')} km R1, "
             f"{rr('MFZ', 'R2')} km R2, HSC). Three limits: against the old-side 800 C isotherm the same bases are "
             f"only {f1(old_b['HSC_800_old:med'])} km ((b)) and {f1(old_c['HSC_800_old:med'])} km ((c-pop)) below, "
             f"not BELOW; Niksejel's 2012-13 MFZ population is WITHIN (control 8, {f1(c8a['HSC_800:med'])} km); and "
             f"in the largest paired unit (lon {be13.loc[ue, 'lon_w']:.1f} to {be13.loc[ue, 'lon_w'] + 0.5:.1f}, "
             f"{int(be13.loc[ue, 'n'])} set-E events) the Niksejel base sits at the isotherm "
             f"({f1(be13.loc[ue, 'b_HSC_800'])} km R1). Our depths corrected by the registered uniform median "
             f"offset are WITHIN under R1 ({f1(a1m['HSC_800:med'])} km) and MARGINAL under R2. Not BELOW in all "
             f"twelve runs and not WITHIN in (a) and (b): MARGINAL.</li>")
    H.append(f"<li>The MFZ offset is bimodal, not a uniform shift. Ours minus Niksejel on {meta['primary']['MFZ']}: "
             f"{f1(oM1.off)} km R1 overall (95 % {f1(oM10.lo95)} to {f1(oM10.hi95)} at 10,000 draws), but "
             f"{f1(ps('MFZ', 'tier A').off)} km for our tier A, {f1(ps('MFZ', 'outside GK window').off)} km "
             f"outside sequence windows and {f1(ps('MFZ', 'd_OBS<=15').off)} km within 15 km of an OBS, against "
             f"{f1(ps('MFZ', 'tier B').off)} km for tier B and {f1(ps('MFZ', 'd_OBS>30').off)} km beyond 30 km. "
             f"With the tier-A, sequence-free or tail offset (controls 6, 21, 18) or offsets by distance class "
             f"((a-strat), post-hoc), the MFZ base is BELOW the two-sided 800 C isotherm (R1 "
             f"{f1(c6m['HSC_800:med'])}, {f1(c21m['HSC_800:med'])}, {f1(c18m['HSC_800:med'])} and "
             f"{f1(asm['HSC_800:med'])} km). Against the old-side 800 C isotherm the same corrected bases are "
             f"{f1(c6m['HSC_800_old:med'])}, {f1(c21m['HSC_800_old:med'])}, {f1(c18m['HSC_800_old:med'])} and "
             f"{f1(asm['HSC_800_old:med'])} km: at or above it, except with the tier-A offset.</li>")
    H.append(f"<li>In degrees: the independent GP bases sit at {tr(RB, 'R1', 'GP')} C ((b)) and "
             f"{tr(RC, 'R1', 'GP')} C ((c-pop)) of the half-space model whose mantle is at "
             f"{Q.THERMAL['HSC']['Tm']:.0f} C. Putting the 800 C isotherm at the main GP base would need a "
             f"{gpm.age_for_800C_Myr:.0f} Myr plate, against the {gpm.age:.1f} Myr grid age. A referee can read this "
             f"as an inapplicable conductive model or as depths that are too deep, not only as strong rock.</li>")
    H.append(f"<li>Tertiary check: our depths of M &ge; 4 events are {f1(omt_g['median'])} km (GP, n "
             f"{int(omt_g.n)}) and {f1(omt_m['median'])} km (MFZ, n {int(omt_m.n)}) deeper than ComCat "
             f"moment-tensor centroids; Niksejel minus centroid {f1(nmt['median'])} km (n {int(nmt.n)}; 95 % "
             f"{f1(nmt.lo95)} to {f1(nmt.hi95)}), so the MT rule does not contest the primary catalog.</li>"
             f"<li>Adversarial verification (three lenses, section 17) found no computational error in the gate "
             f"result and did not change the verdict. It added the registered controls 19 and 20, which had not been "
             f"computed, the GP control-16 label in verdict.csv, and the qualifiers above.</li></ul>")
    H.append("</div>")
    # ---------------- question
    H.append("<h2>1. Question</h2>")
    H.append(f"<p>Q2 found that with our depths (catalog v6.1, depth-reliable set E) the base of seismicity (D90) in "
             f"the Gorda plate interior lies {q2g.loc[('seg:GP', 'HSC_800'), 'bias']:.2f} km below the conductive "
             f"800 C half-space (HSC) isotherm and {q2g.loc[('seg:GP', 'GDH1_800'), 'bias']:.2f} km below the GDH1 "
             f"one; in the Mendocino fault zone {q2g.loc[('seg:MFZ', 'HSC_800'), 'bias']:.2f} and "
             f"{q2g.loc[('seg:MFZ', 'GDH1_800'), 'bias']:.2f} km (groups_main.csv). A 350-800 C conductive limit would need our depths "
             f"to be 6-9 km too deep, and no independent catalog had been used there. The gate asks: with "
             f"independent depths, does the base still lie below the 800 C isotherm in both GP and MFZ (claim "
             f"survives), or within the 350-800 C range (claim dies)?</p>")
    # ---------------- rules
    H.append("<h2>2. Pre-registered rules</h2>")
    H.append(f"<p>RULES.md was committed and pushed at {C.PREREG_TIME} (commit <code>{C.PREREG_COMMIT[:10]}</code>) "
             "after the inventory (counts, time spans, epicentres, match counts) and before any depth value of a test "
             "unit was compared. Summary of the rules used here:</p><ul>"
             "<li>Matching: one-to-one, greedy by |dt| then distance, |dt| &le; 5 s and &le; 25 km; depth never used. "
             "Pair sets P_all (located, earthquake, not review P1, inside W = 2012-09-01 to 2015-10-15), P_abc (our "
             "tiers A-C with Q2 quality), P_E (Q2 set E).</li>"
             "<li>Datums: every independent depth is read as below sea level (R1) and as below the seafloor (R2, "
             "depth minus surface_km); both readings are decisive.</li>"
             "<li>Primary statistic: median paired offset ours minus independent, interval from the wider of a UTC-day "
             "and a 0.1 deg cell x deployment-year block bootstrap; minimum 20 pairs, 5 days, 3 cells.</li>"
             "<li>Decisive runs, all through Q2's unchanged isotherm code (q2_analysis.run_config): (a) Q2 main minus "
             "the paired offset (exact transform of Q2's draws), (a-cal) plus the Blanco calibration of the "
             "independent catalog, (b) Niksejel depths of the paired events, (b-cal) minus the calibration, (c-pop) "
             "the independent population by its own epicentres, (geom) its events within 15 km of an OBS; each under "
             "R1 and R2. Minimum one 0.5 deg unit and 40 events per segment.</li>"
             "<li>Gate statistic: b = median over units of (D90 - z800) per draw; BELOW if P(b &gt; 3 km) &ge; 0.95 "
             "and the 2.5th percentile &gt; 0 for both HSC and GDH1 800 C; WITHIN if the median draw is &le; 3 km "
             "for either; MARGINAL otherwise. Q2's two-sided P_far is reported but never decides.</li>"
             "<li>Verdict: SURVIVE if both segments are BELOW in all twelve runs (then downgraded if a sequence-free "
             "run, the moment-tensor rule or Gong &amp; Lee contest it); KILL if (a) and (b) are WITHIN under both "
             "readings in both segments; otherwise INCONCLUSIVE (UNDERPOWERED &gt; SPLIT &gt; MARGINAL). Only "
             "SURVIVE passes the gate; an MFZ-only claim would be post-hoc.</li></ul>")
    H.append("<h3>Deviations, post-hoc items and code fixes (RULES section 14)</h3><ul>"
             "<li>Code fixes, none changing a rule: (1) cell-block identifiers were built with an invalid numpy string "
             "addition (crash before any number); (2) the system curl fails under the pixi LD_LIBRARY_PATH, downloads "
             "now use Python urllib; (3) runs with no unit (Liu S3) crashed the gate code, now NOT COMPUTABLE; (4) "
             "the block bootstrap could not hold the two-reading tail statistic; (5) after the first MT run, tensors "
             "whose preferred product has no derived magnitude were dropped by the Mw &lt; 5.5 cut; the ComCat event "
             "magnitude is now used for them; (6) control 11 used seeds other than its registered 2026113111, "
             "corrected before the final run. The known-answer checks passed at their first run.</li>"
             "<li>Monte Carlo precision rule (registered): (a) and (a-cal) had GP R1 P_far+ at 0.950 with 1,000 draws "
             "and were rerun with 10,000 draws; the rerun decides.</li>"
             "<li>Implementation details not fixed in the rules (no effect on the verdict): the matching was done on "
             "all located v6.1 events and all Niksejel events, the pair-set cuts applied afterwards (as in the "
             "inventory); every bootstrap call restarts its registered seed; the Liu runs use seed 2026113200 and the "
             "Gong run 2026113201 (the seed table did not list secondary sources).</li>"
             "<li>Post-hoc clarification: the three-way closure as written, median of (ours - N) + (N - L) - "
             "(ours - L), is zero by construction; the report gives median(ours - L) - median(ours - N) - "
             "median(N - L) instead.</li>"
             "<li>Gong &amp; Lee: the inventory counted 2-3 pairs for our abc/E events; P_all has 65 GP pairs, so "
             "the registered (b)-type run was computed (the rule asked for it whenever the minimum is met).</li>"
             "<li>After the adversarial verification (2026-11-30, after the results commit a641486f; RULES section "
             "14): registered controls 19 and 20, missing from the first results, were computed "
             "(controls_19_20.csv); verdict.csv now carries the registered control-16 label that the code had "
             "omitted (extra_labels) and descriptive labels; ngeo_gorda_post.py adds per-unit bases, base "
             "temperatures and apparent ages, offsets by subset, the (a-strat) sensitivity, Niksejel depth "
             "concentrations, MFZ by year, the mainshock table and a region-label count (section 11, post-hoc). "
             "No registered number and no category changed; the verdict is unchanged.</li>"
             "</ul>")
    # ---------------- data
    H.append("<h2>3. Data and their independence</h2>")
    H.append(img("map.png", "Figure 1. Gorda plate interior (GP) and Mendocino fault zone (MFZ): Niksejel & Zhang "
                 "(2026) events by their own epicentres, paired v6.1 events, Q2 set E, OBS operating in the overlap "
                 "window, and the M >= 5 mainshocks with their Gardner-Knopoff radii."))
    H.append("<ul><li><b>Ours:</b> catalog v6.1 (NonLinLoc 3-D, true depth below sea level), D-B117 v2 segments "
             "(md5 cc5e6918, PB_AXES=v2), Q2 set E.</li>"
             "<li><b>Primary independent catalog:</b> Niksejel &amp; Zhang (2026), Zenodo 10.5281/zenodo.19003903 "
             "(CC-BY-4.0). Same raw Cascadia Initiative OBS data (and land stations), independent processing: "
             "OBSTransformer/EQTransformer picks, REAL+GaMMA+PyOcto association, template matching, double-difference "
             "relocation. Velocity model, locator, depth datum and uncertainties are not documented; no paper was "
             "found. It is independent in processing, not in station geometry.</li>"
             "<li><b>Calibration:</b> Lange, Ren &amp; Grevemeyer (2026) Blanco OBS catalogs (Zenodo "
             "10.5281/zenodo.16879726; absolute and relative), Zhou et al. (2024).</li>"
             "<li><b>Secondary/tertiary:</b> Gong &amp; Lee (2025) land-network GrowClust; ComCat moment tensors "
             "(refetched 2026-11-30, every product); Liu et al. (2026) Mendocino sequences (other years).</li></ul>")
    H.append(tbl(pd.DataFrame([
        ["v6.1 (ours)", "km below sea level, true depth", "documented"],
        ["Niksejel & Zhang 2026", "not documented", "R1 as given (bsl); R2 = depth - surface_km"],
        ["Lange et al. 2026", "read as bsl (Q2 convention)", "variant bsf"],
        ["ComCat moment tensors", "read as bsl", "variant bsf"],
        ["isotherms", "computed below the seafloor, converted with surface_km of the epicentre used", "Q2 code"]],
        columns=["source", "depth datum", "handling"])))
    H.append("<h3>Known-answer checks (first stage of the driver)</h3>")
    H.append(tbl(CHK[["check", "item", "n_compared", "n_bad", "passed", "time"]]))
    # ---------------- matching
    H.append("<h2>4. Matching, false matches and pair counts</h2>")
    H.append(tbl(FM, "{:.4g}"))
    H.append(f"<p>False-match rates (time shifts of 60 s, 1 h, 1 day) are below 5 % in both segments, so the "
             f"primary 5 s / 25 km tolerance stays. Fixed-depth spikes in Niksejel: "
             f"{'none' if SPK is None or not len(SPK) else ', '.join(map(str, SPK.value_km))} "
             f"(depth resolution 0.1 km; rule applied to the whole catalog and to the GP+MFZ subset).</p>")
    H.append(tbl(PS[["seg", "set", "n", "n_days", "n_cells", "n_seq_gk", "n_d_obs_le15", "dt_signed_median_s"]],
                 "{:.3g}"))
    H.append("<p class='mut'>dt_signed_median_s: median origin-time difference ours minus Niksejel (clock and "
             "depth-origin-time trade-off diagnostic). n_seq_gk: pairs whose v6.1 event lies in a Gardner-Knopoff "
             "window.</p>")
    # ---------------- offsets
    H.append("<h2>5. Paired offsets (primary statistic)</h2>")
    H.append(img("offsets.png", "Figure 2. Top: ours minus Niksejel & Zhang (R1) for the primary pair set and P_all, "
                 "with the primary median and its 95 % block-bootstrap interval. Bottom: the same offset against the "
                 "distance from the Niksejel epicentre to the nearest operating OBS."))
    sel = O[O.set.isin(["P_E", "P_abc", "P_all", "P_E|tail_q90", "P_abc|tail_q90", "P_E|tierA", "P_all|d_obs_n 0-10",
                        "P_all|d_obs_n 10-15", "P_all|d_obs_n 15-30", "P_all|d_obs_n 30-1e+09", "P_all|year 2012",
                        "P_all|year 2013", "P_all|year 2014", "P_all|year 2015"])]
    H.append(tbl(sel[["seg", "set", "reading", "n", "n_days", "n_cells", "meets_min", "off", "lo95", "hi95",
                      "boot_used", "primary"]]))
    if O10 is not None:
        p10 = O10[O10.set.isin([meta["primary"]["GP"], meta["primary"]["MFZ"]])]
        p10 = pd.concat([p10[(p10.seg == s) & (p10.set == meta["primary"][s])] for s in C.SEGS])
        H.append("<p class='mut'>Same primary offsets with 10,000 bootstrap draws. These draws fed the precision "
                 "rerun of (a) and (a-cal), which decides, so these are the intervals to quote with the decisive "
                 "results; the 1,000-draw intervals above are the registered first pass (their draws are the first "
                 "1,000 of the 10,000).</p>" + tbl(p10[["seg", "set", "reading", "n", "off", "lo95", "hi95",
                                                         "boot_used"]]))
    H.append(f"<p>Reading: the MFZ offset is large and heterogeneous. Pairs whose Niksejel epicentre is more than "
             f"30 km from an OBS have a median offset of {f1(off('MFZ', 'R1', 'P_all|d_obs_n 30-1e+09').off)} km, "
             f"pairs within 10-15 km {f1(off('MFZ', 'R1', 'P_all|d_obs_n 10-15').off)} km; our tier A pairs "
             f"{f1(off('MFZ', 'R1', 'P_E|tierA').off)} km. The tail offset q90(ours) - q90(Niksejel) on P_E is "
             f"{f1(tail_m.off)} km, much smaller than the median offset: Niksejel's MFZ depths are spread over a "
             f"wider range, with a deep tail close to ours. In GP the P_all offset is "
             f"{f1(off('GP', 'R1', 'P_all').off)} km (R1) and the primary P_abc offset {f1(oG1.off)} km.</p>")
    # ---------------- calibration
    H.append("<h2>6. Calibration of the independent catalog at Blanco</h2>")
    H.append(img("calibration.png", "Figure 3. Niksejel & Zhang minus Lange et al. (2026, absolute) at Blanco by "
                 "distance class and Blanco segment; 95 % block-bootstrap intervals."))
    ca1, ca2 = cal("all", "R1"), cal("all", "R2")
    three = CAL[CAL.ref.str.startswith("three-way")]
    H.append(f"<p>beta = median(Niksejel - Lange) = {f1(ca1.value)} km with Niksejel read bsl (n {int(ca1.n)}, 95 % "
             f"{f1(ca1.lo95)} to {f1(ca1.hi95)}) and {f1(ca2.value)} km read bsf. Read as below sea level, Niksejel "
             f"is shallower than Lange by more than 1.5 km ('Niksejel shallower than Lange'), so max(beta, 0) = 0 "
             f"and (a-cal), (b-cal) equal (a), (b) under R1; under R2 beta is positive and is subtracted. Niksejel "
             f"is not deep-biased against Lange in either reading by more than {max(ca1.value, ca2.value):.1f} km. "
             f"Lange depth resolution / fixed-depth spike values excluded (km): {html.escape(lange_res_spk)}. "
             + (f"Three-way medians on {int(three.n.iloc[0])} Blanco events: {html.escape(str(three.note.iloc[0]))}."
                if len(three) else "") + "</p>")
    H.append(tbl(CAL[CAL.cls.isin(["all", "d_obs<=15", "d_obs 15-30", "d_obs>30"]) & CAL.reading_ref.eq("bsl")]
                 [["ref", "cls", "reading_N", "n", "value", "lo95", "hi95", "boot_used"]]))
    # ---------------- decisive runs
    H.append("<h2>7. Decisive computations</h2>")
    H.append(img("forest.png", "Figure 4. Gate statistic b = D90 - z(800 C) per run and reading (median draw and "
                 "2.5-97.5 % of the draws); filled HSC, open GDH1; colour and marker = category. Dashed line: 3 km "
                 "(BELOW needs 95 % of draws beyond it). Black: Q2 main with our depths."))
    H.append(img("depths.png", "Figure 5. Cumulative depth distributions in GP and MFZ: our set-E depths, our and "
                 "Niksejel's depths of the paired events, and Niksejel's population; green band: range of the 800 C "
                 "isotherms (HSC and GDH1) of the Q2 units."))
    show = D[["seg", "run", "reading", "K", "category", "sublabel", "n_units", "n_events", "HSC_800:med", "HSC_800:q2_5",
              "HSC_800:P_far_plus", "GDH1_800:med", "GDH1_800:q2_5", "GDH1_800:P_far_plus", "HSC_800_old:med",
              "old_side_below", "info"]].copy()
    H.append(tbl(show))
    H.append(f"<p>Monte Carlo precision: computations with a decisive probability within the registered margin of a "
             f"threshold at 1,000 draws were rerun with 10,000 draws and the rerun decides: "
             f"{', '.join(fl) if fl else 'none'}.</p>")
    # ---------------- verdict
    H.append("<h2>8. Verdict per the registered rule</h2>")
    H.append(tbl(V.fillna("")))
    H.append(f"<ul><li>GP: {sG['outcome']}. MFZ: {sM['outcome']} (runs not BELOW: {html.escape(sM['not_below'])}).</li>"
             f"<li>Overall: {overall}{' (' + sub + ')' if sub else ''}; gate {gate}. Neither SURVIVE (MFZ is not "
             f"BELOW in all twelve runs) nor KILL (no segment has (a) and (b) WITHIN under both readings).</li>"
             f"<li>Had MFZ been BELOW, the result would still have been downgraded: the GP sequence-free runs are "
             f"NOT COMPUTABLE ('sequence-dependent'), and MFZ's (b) and (c-pop) are not BELOW against the old-side "
             f"800 C geotherm (label 'conditional on the two-sided transform geotherm').</li></ul>")
    # ---------------- controls
    H.append("<h2>9. Robustness and descriptive controls (reported; they do not change a category)</h2>")
    cshow = CT[[c for c in ["run", "reading", "seg", "category", "n_units", "n_events", "HSC_800:med", "HSC_800:q2_5",
                            "HSC_800:P_far_plus", "GDH1_800:med", "HSC_800:p90", "info"] if c in CT]].copy()
    H.append(tbl(cshow))
    cE1 = ctl("1 (b-E) Niksejel depths", "R1", "MFZ")
    cE0 = ctl("1 (b-E) our depths", "ours", "MFZ")
    c8a, c8b = ctl("8 (c-pop) 2012-13", "R1", "MFZ"), ctl("8 (c-pop) 2014-15", "R1", "MFZ")
    c16 = ctl("16 (a) sig_z 0 in Q2 main", "R1", "GP")
    c18g, c18m = ctl("18 (a-tail) q90 offset", "R1", "GP"), ctl("18 (a-tail) q90 offset", "R1", "MFZ")
    H.append("<ul>"
             f"<li>Same MFZ events, two catalogs (control 1, the Q2-L2 analogue): D90 is {f1(cE1['HSC_800:med'])} km "
             f"below HSC 800 C with Niksejel depths and {f1(cE0['HSC_800:med'])} km with ours. The bases differ by a "
             f"few km although the median offset is {f1(oM1.off)} km: the disagreement is in the bulk, not in the "
             f"deep tail.</li>"
             f"<li>MFZ by period (control 8): the Niksejel population of 2012-13 is {c8a.category} "
             f"({f1(c8a['HSC_800:med'])} km, {int(c8a.n_events)} events), of 2014-15 {c8b.category} "
             f"({f1(c8b['HSC_800:med'])} km). The deep MFZ base in the independent catalog rests on the 2014-15 "
             f"events.</li>"
             f"<li>(a) with the tail offset (control 18): GP {c18g.category}, MFZ {c18m.category}. (a) with sig_z = 0 "
             f"in Q2 main (control 16): GP R1 {c16.category} (P_far+ {c16['HSC_800:P_far_plus']:.3f}), so the GP (a) "
             f"pass depends on Q2's location-noise draws: label 'GP (a) BELOW only with sig_z draws'.</li>"
             f"<li>Sequence windows: Uhrhammer (1986) windows (shorter than Gardner-Knopoff) leave the GP paired and "
             f"population runs computable and BELOW (control 9); the registered Gardner-Knopoff windows do not.</li>"
             f"<li>Block (UTC-day) D90 resampling, D95, magnitude cuts, matching tolerances, sig_z = 2 km and the "
             f"Lange relative calibration leave every (b) and (c-pop) category unchanged. Not computable: the "
             f"paired near-OBS run (b-geom) in MFZ (fewer than 40 events in units), and every GP run on P_E or "
             f"P_abc pairs (no unit of 20).</li></ul>")
    H.append("<h3>Controls 19 and 20 (registered, computed after the results commit)</h3>"
             "<p>The first results commit lacked registered controls 19 and 20; the statistics verifier flagged "
             "this. Both were computed by ngeo_gorda_post.py (controls_19_20.csv). Neither can change a "
             "category.</p>")
    H.append(f"<ul><li>Control 19 (clock epochs): the two confirmed timing epochs (MH07, MG07, both in 2016) lie "
             f"outside W; {c19n} pairs fall in an epoch within 50 km of the station, so every primary run is "
             f"identical with and without them.</li>"
             f"<li>Control 20 (matched vs unmatched, post-commit selection diagnostic): in MFZ the {int(c20m.loc[True, 'n'])} "
             f"matched set-E events are farther from a station (median dist_min {c20m.loc[True, 'dist_min_p50']:.1f} "
             f"vs {c20m.loc[False, 'dist_min_p50']:.1f} km; share beyond 15 km {c20m.loc[True, 'share_dist_gt15']:.2f} "
             f"vs {c20m.loc[False, 'share_dist_gt15']:.2f}), less often tier A ({c20m.loc[True, 'share_tierA']:.2f} vs "
             f"{c20m.loc[False, 'share_tierA']:.2f}), more often in sequence windows "
             f"({c20m.loc[True, 'share_seq_gk']:.2f} vs {c20m.loc[False, 'share_seq_gk']:.2f}) and in 2014-15 "
             f"({c20m.loc[True, 'share_2014_15']:.2f} vs {c20m.loc[False, 'share_2014_15']:.2f}) than the "
             f"{int(c20m.loc[False, 'n'])} unmatched ones, and deeper (median {c20m.loc[True, 'z_p50']:.1f} vs "
             f"{c20m.loc[False, 'z_p50']:.1f} km; two-sample KS p {c20m.loc[True, 'ks_depth_p']:.2g}). Pairing "
             f"depends on geometry and depth: the paired subset over-represents the far, tier-B, sequence events "
             f"that carry the large offset. In GP only {int(c20[(c20.set == 'E') & (c20.seg == 'GP') & c20.matched].n.iloc[0])} "
             f"of {int(c20[(c20.set == 'E') & (c20.seg == 'GP')].n.sum())} set-E events are matched.</li></ul>")
    H.append(tbl(C1920.drop(columns=[c for c in C1920.columns if C1920[c].isna().all()]).fillna(""), "{:.3g}"))
    # ---------------- secondary
    H.append("<h2>10. Moment tensors, Gong &amp; Lee, Liu et al.</h2>")
    H.append(img("mt.png", "Figure 6. Our depths and Niksejel's against ComCat moment-tensor centroid depths "
                 "(phase18 matching, Mw < 5.5)."))
    H.append(tbl(MT[MT.comparison.isin(["ours - MT", "Niksejel - MT"]) & (MT.mw_max == 5.5)]
                 [["comparison", "subset", "group", "mt_reading", "n_reading", "n", "median", "lo95", "hi95"]]))
    H.append(f"<p>MT weakening rule: n {wk.get('n')}, median(N_R1 - MT) {wk.get('median', np.nan):+.1f} km, 2.5th "
             f"percentile {wk.get('q2_5', np.nan):+.1f} km: no downgrade. Depth-grid steps: "
             f"{', '.join(f'{r.source} {r.step_km:g} km' for r in STP.itertuples())}. Centroid-hypocentre "
             f"differences up to about 3 km are possible for Mw 5-5.5 (variant Mw &lt; 5.0 in mt_offsets.csv).</p>")
    om = MTP[MTP.kind.eq("ours-MT") & MTP.seg.isin(C.SEGS) & (MTP.mw < 5.5)]
    eids = set(E.ID)
    oe = om[om.ID.isin(eids)]
    ntc = int(om.tier.eq("C").sum() + om.tier.eq("D").sum())
    H.append(f"<p class='warn'>Our depths of M &ge; 4 events are about {omt_g['median']:.0f} km (GP) and "
             f"{omt_m['median']:.0f} km (MFZ) deeper than the centroids; for MFZ tier A-C events "
             f"{f1(omt_ma['median'])} km (n {int(omt_ma.n)}). {ntc} of the {len(om)} matched events are tier C or D; "
             f"{len(oe)} are in Q2 set E (median ours - MT {f1(float(np.median(oe.z_ours - oe.z_mt))) if len(oe) else 'n/a'}"
             f" km). The size of the offset says that v6.1 depths of large offshore events are not usable as absolute "
             f"depths, and it is a warning for the set-E depths too.</p>")
    sh = MT[MT.comparison.str.startswith("MT centroid")][["comparison", "group", "mt_reading", "n", "share_below_3km",
                                                          "median"]]
    H.append(tbl(sh))
    H.append(tbl(SEC.fillna(""), "{:.3g}"))
    H.append("<p class='mut'>Gong &amp; Lee GP pairs lie at the coast-side edge of GP; our depths there are far "
             "deeper than theirs. Liu S1 (2024-11 to 2025-01) and S2 (2016-11 to 2017-01) are other "
             "years, template-inherited land-network depths: no power over the verdict. (S1 spans the 2024 Mw 7.0 sequence, "
             "S2 the 2016 Mw 6.6.)</p>")
    # ---------------- post-verification analyses
    H.append("<h2>11. Post-verification analyses (post-hoc; reported, none decides)</h2>")
    H.append("<p>Computed by workflow/11_paper_plan/ngeo_gorda_post.py after the adversarial verification of the "
             "first results (RULES section 14). They use the registered pair tables, Q2's run_config and the gate "
             "statistic; the (a-strat) run and the depth bands are new choices made after the results were seen and "
             "carry no weight in the verdict.</p>")
    H.append(img("post.png", "Figure 7. (a) Our depth against Niksejel's for the MFZ P_E pairs, coloured by the "
                 "distance from the Niksejel epicentre to the nearest OBS. (b) Niksejel MFZ depth distributions by the "
                 "same distance class. (c) Niksejel GP depth distributions inside and outside the Gardner-Knopoff "
                 "windows, with the ComCat centroid depths of the 2014 M 6.8 (dashed)."))
    # 11.1 per-unit
    H.append("<h3>11.1 Per-unit bases, temperatures and apparent plate ages</h3>")
    pshow = PU[PU.reading.isin(["R1", "ours"])][["run", "reading", "key", "unit", "lon_w", "n", "D", "D_bsf",
                                                 "b_HSC_800", "b_GDH1_800", "b_HSC_800_old", "Tbase_HSC",
                                                 "Tbase_GDH1", "age_ref_Myr", "age_ref_kind", "age_for_800C_Myr",
                                                 "age_for_600C_Myr"]]
    H.append(tbl(pshow, "{:.1f}"))
    H.append("<p class='mut'>D: central D90 (km bsl); D_bsf below the seafloor; b_*: D90 minus the isotherm depth "
             "(positive = base below it); Tbase_*: conductive temperature at D90 (Q2's base_temperatures, MFZ with the "
             "two-sided geotherm); age_for_*: half-space age (Q2's HSC constants) that puts 800 C or 600 C at D_bsf; "
             "age_ref: grid age (GP) or old-side age (MFZ). R2 rows are in post_units.csv.</p>")
    H.append(f"<ul><li>MFZ per unit (data verifier): with Niksejel depths of the set-E pairs (control 1, (b-E)) the "
             f"base is {', '.join(f'{f1(r.b_HSC_800)}' for r in be13.sort_values('lon_w').itertuples())} km below "
             f"HSC 800 C in units {', '.join(be13.sort_values('lon_w').index)} (R1; R2 "
             f"{', '.join(f'{f1(r.b_HSC_800)}' for r in be13r2.sort_values('lon_w').itertuples())} km). The "
             f"largest unit ({ue}, {int(be13.loc[ue, 'n'])} events) sits at the isotherm. In the same unit the "
             f"paired P_all events give {f1(pu(RB, 'R1', 'MFZ').set_index('unit').loc[ue, 'b_HSC_800'])} km, "
             f"so the segment medians quoted for (b) and (c-pop) hide one unit at the isotherm in control 1.</li>"
             f"<li>Temperatures (novelty verifier): independent GP bases at {tr(RB, 'R1', 'GP')} C ((b)), "
             f"{tr(RC, 'R1', 'GP')} C ((c-pop)) and {tr(RG, 'R1', 'GP')} C ((geom)) in the half-space model (mantle "
             f"{Q.THERMAL['HSC']['Tm']:.0f} C); {tr(RC, 'R1', 'GP', 'Tbase_GDH1')} C in GDH1 (mantle "
             f"{Q.THERMAL['GDH1']['Tm']:.0f} C). MFZ: {tr(RB, 'R1', 'MFZ')} C ((b)), {tr(RC, 'R1', 'MFZ')} C "
             f"((c-pop)). Q2 with our depths: GP {tr(RQ, 'ours', 'GP')} C, MFZ {tr(RQ, 'ours', 'MFZ')} C.</li>"
             f"<li>Apparent ages: the main GP unit ({gpm.unit}, {int(gpm.n)} Niksejel events) needs a "
             f"{gpm.age_for_800C_Myr:.1f} Myr half-space for 800 C at its base ({gpm.age_for_600C_Myr:.1f} Myr for "
             f"600 C), against a grid age of {gpm.age:.1f} Myr. The MFZ units need "
             f"{pu(RC, 'R1', 'MFZ').age_for_800C_Myr.min():.1f}-{pu(RC, 'R1', 'MFZ').age_for_800C_Myr.max():.1f} "
             f"Myr ((c-pop)) against old-side ages of {pu(RC, 'R1', 'MFZ').age_old.min():.1f}-"
             f"{pu(RC, 'R1', 'MFZ').age_old.max():.1f} Myr, i.e. close to the old-side ages.</li></ul>")
    # 11.2 offsets by subset
    H.append("<h3>11.2 Paired offsets by subset (registered offset statistic, RULES 8)</h3>")
    oshow = POS[POS.reading.eq("R1") & POS.primary_set][["seg", "pair_set", "subset", "n", "n_days", "n_cells",
                                                          "meets_min", "off", "lo95", "hi95", "z_ours_p50", "zn_p50"]]
    H.append(tbl(oshow))
    H.append(f"<p>The MFZ offset has two populations (figure 7a). Where Niksejel places an event near 24 km the two "
             f"catalogs agree: tier A {f1(ps('MFZ', 'tier A').off)} km, outside sequence windows "
             f"{f1(ps('MFZ', 'outside GK window').off)} km, within 15 km of an OBS {f1(ps('MFZ', 'd_OBS<=15').off)} "
             f"km, west of 126.0 W {f1(ps('MFZ', 'lon<-126.0').off)} km. Where Niksejel places it near 15 km they "
             f"differ by {f1(ps('MFZ', 'tier B').off)} km (tier B), {f1(ps('MFZ', 'in GK window').off)} km (sequence "
             f"windows), {f1(ps('MFZ', 'd_OBS>30').off)} km (beyond 30 km) and "
             f"{f1(ps('MFZ', 'lon -125.5..-125.0').off)} km (125.5-125.0 W). Which catalog is wrong for the far "
             f"events cannot be decided here: both use the same OBS, and our depths of M &ge; 4 events are also "
             f"{omt_m['median']:.0f} km deeper than MFZ centroids. GP P_abc subsets are all below the 20-pair "
             f"minimum; GP P_all offsets are near zero except outside sequence windows "
             f"({f1(ps('GP', 'outside GK window', 'P_all').off)} km, n {int(ps('GP', 'outside GK window', 'P_all').n)}).</p>")
    # 11.3 a-strat
    H.append("<h3>11.3 (a-strat): our depths corrected by distance-class offsets (post-hoc sensitivity)</h3>")
    H.append(tbl(PASO, "{:.2f}"))
    H.append(tbl(PAS, "{:.3g}"))
    H.append(f"<p>Each set-E event is shifted by the P_all median offset of its own dist_min class (classes with "
             f"fewer than 20 pairs take the segment's P_all offset; offsets are point values, Q2's seed and draws). "
             f"MFZ: {asm.category} under R1 ({f1(asm['HSC_800:med'])} km, HSC two-sided) and {asm2.category} under "
             f"R2, but {f1(asm['HSC_800_old:med'])} km against the old-side 800 C isotherm (R1; "
             f"{f1(asm2['HSC_800_old:med'])} km R2), i.e. above it. GP: {asg.category} "
             f"({f1(asg['HSC_800:med'])} km); all {int(PASO[(PASO.seg == 'GP') & (PASO.reading == 'R1')].n_set_E.sum())} "
             f"GP set-E events are within 15 km of a station, where only "
             f"{int(PASO[(PASO.seg == 'GP') & (PASO.reading == 'R1') & (PASO.dist_min_class == '<=15')].n_pairs.iloc[0])} "
             f"GP pairs exist. The uniform registered offset is not the only defensible correction, and the "
             f"alternatives move MFZ from WITHIN to BELOW against the two-sided geotherm but not against the "
             f"old-side one.</p>")
    # 11.4 Niksejel depth concentrations
    H.append("<h3>11.4 Niksejel depth concentrations (descriptive; bands chosen by the verifier after looking)</h3>")
    H.append(tbl(PND))
    H.append(f"<p>GP: {pnd('GP', 'all').share_in_band * 100:.0f} % of the {int(pnd('GP', 'all').n)} Niksejel GP "
             f"events lie at {pnd('GP', 'all').band}, {pnd('GP', 'in GK window').share_in_band * 100:.0f} % inside "
             f"the sequence windows and {pnd('GP', 'outside GK window').share_in_band * 100:.0f} % outside (n "
             f"{int(pnd('GP', 'outside GK window').n)}, p50 {pnd('GP', 'outside GK window').z_p50:.1f} km, p90 "
             f"{pnd('GP', 'outside GK window').z_p90:.1f} km). The GP D90 of the independent catalog sits on this "
             f"band, which comes from the 2014 sequence. MFZ: beyond 30 km from an OBS "
             f"{pnd('MFZ', 'd_OBS>30').share_in_band * 100:.0f} % of events lie at {pnd('MFZ', 'all').band} "
             f"(p50 {pnd('MFZ', 'd_OBS>30').z_p50:.1f} km), within 15 km {pnd('MFZ', 'd_OBS<=15').share_in_band * 100:.0f} "
             f"% (p50 {pnd('MFZ', 'd_OBS<=15').z_p50:.1f} km). Niksejel's velocity model is not documented, so a "
             f"layer-interface pile-up cannot be ruled out; the 0.1 km spike rule does not detect bands this wide.</p>")
    # 11.5 MFZ by year
    H.append("<h3>11.5 MFZ by year: does the independent base follow the array?</h3>")
    H.append(tbl(PMY))
    y12, y14 = PMY.set_index("year").loc[2012], PMY.set_index("year").loc[2014]
    H.append(f"<p>Niksejel's MFZ D90 is {y12.niksejel_D90_R1:.1f} km in 2012 (share of events within 15 km of an "
             f"OBS {y12.niksejel_share_d_obs_le15:.2f}) and {y14.niksejel_D90_R1:.1f} km in 2014 (share "
             f"{y14.niksejel_share_d_obs_le15:.2f}); the paired offset is {f1(y12.off_R1_median)} km in 2012 and "
             f"{f1(y14.off_R1_median)} km in 2014. Our set-E D90 also changes, from {y12.ours_D90_set_E:.1f} to "
             f"{y14.ours_D90_set_E:.1f} km. A transform base that moves by this much between OBS deployments "
             f"points to depths set by station geometry in at least one catalog; it is the reason for control 8's "
             f"WITHIN in 2012-13.</p>")
    # 11.6 mainshocks
    H.append("<h3>11.6 M &ge; 5 mainshocks: sequence windows and centroid depths</h3>")
    H.append(tbl(PMS.drop(columns=["lat", "lon"]), "{:.1f}"))
    H.append(f"<p>The 2014 M 6.8 (nc72182046): ComCat centroid depths {html.escape(m68.comcat_centroids)}; v6.1 "
             f"places it at {m68.v61_depth_bsl:.1f} km (tier {m68.v61_tier}); Niksejel &amp; Zhang has no event "
             f"matching it within 5 s / 25 km. Its Niksejel aftershocks of 2014 have p50 "
             f"{pnd('GP', 'year 2014').z_p50:.1f} km, deeper than every centroid of the mainshock. Gardner-Knopoff "
             f"window {m68.gk_days:.0f} days / {m68.gk_radius_km:.0f} km, Uhrhammer {m68.uh_days:.0f} days / "
             f"{m68.uh_radius_km:.0f} km.</p>")
    # ---------------- claims
    H.append("<h2>12. What the paper can and cannot claim</h2><ul>"
             f"<li><b>Can:</b> an independent OBS catalog (Niksejel &amp; Zhang 2026) puts the D90 base of GP "
             f"seismicity {rr('GP', 'R1')} km (R1) and {rr('GP', 'R2')} km (R2) below the conductive HSC 800 C "
             f"isotherm in every decisive (b), (c-pop) and (geom) run, including events within 15 km of an OBS. "
             f"Qualifier: {int(NP[NP.seg.eq('GP')].seq_gk.sum())} of {int(NP.seg.eq('GP').sum())} of these events "
             f"are in the 2014 M 6.8 sequence windows and {pnd('GP', 'all').share_in_band * 100:.0f} % lie in one "
             f"2.5 km depth band.</li>"
             f"<li><b>Can, with qualifiers:</b> the same catalog puts the MFZ base {rr('MFZ', 'R1')} km (R1) and "
             f"{rr('MFZ', 'R2')} km (R2) below the two-sided 800 C geotherm; against the old-side 800 C isotherm it "
             f"is {f1(old_b['HSC_800_old:med'])} km ((b)) and {f1(old_c['HSC_800_old:med'])} km ((c-pop)) below, "
             f"not resolved; the 2012-13 population is WITHIN; one of three paired units sits at the "
             f"isotherm.</li>"
             f"<li><b>Can:</b> for the same MFZ events our depths are deeper than the independent ones by a median "
             f"of {f1(oM1.off)} km (95 % {f1(oM10.lo95)} to {f1(oM10.hi95)} km, 10,000 draws); the difference is "
             f"near zero for tier A, near-OBS and sequence-free pairs and {f1(ps('MFZ', 'd_OBS>30').off)} km beyond "
             f"30 km from an OBS.</li>"
             "<li><b>Cannot:</b> 'the Gorda plate and the Mendocino fault zone break below their thermal limit' as a "
             "gate-tested headline: the pre-registered verdict is INCONCLUSIVE.</li>"
             f"<li><b>Cannot:</b> a GP result outside the 2014 M 6.8 sequence with the independent catalog under the "
             f"registered Gardner-Knopoff windows ({m68.gk_days:.0f} days for the M 6.8). The Uhrhammer control is "
             f"BELOW but was not the registered window.</li>"
             f"<li><b>Cannot:</b> an MFZ base below 800 C from our own depths that does not depend on the offset "
             f"model and the transform geotherm: the registered uniform correction is WITHIN "
             f"({f1(a1m['HSC_800:med'])} km R1); the sequence-free, tail and distance-class offsets put it below "
             f"the two-sided 800 C geotherm but at or above the old-side one ({f1(c21m['HSC_800_old:med'])}, "
             f"{f1(c18m['HSC_800_old:med'])}, {f1(asm['HSC_800_old:med'])} km R1).</li>"
             f"<li><b>Cannot:</b> a rock-strength interpretation without an independent thermal constraint: the "
             f"independent GP bases sit at {tr(RC, 'R1', 'GP')} C in the half-space model, which reads as a wrong "
             f"cooling model or wrong depths as easily as strong rock.</li>"
             "<li><b>Cannot:</b> absolute depths of large offshore events from v6.1 (about 20 km deeper than "
             "moment-tensor centroids).</li></ul>")
    # ---------------- novelty
    H.append("<h2>13. Novelty and prior work</h2><ul>"
             "<li>The 700-800 C limit of oceanic intraplate earthquakes: Wiens &amp; Stein (1983, JGR 88, 6455-6468); "
             "Chen &amp; Molnar (1983, JGR 88, 4183-4214). McKenzie, Jackson &amp; Priestley (2005, EPSL 233, "
             "337-349) place the oceanic limit near 600 C with their thermal model. A referee will add the standard "
             "rheological argument that higher strain rates, as in an aftershock sequence, move brittle failure to "
             "higher temperatures.</li>"
             "<li>Deep Gorda/Mendocino seismicity is not new. Choy &amp; McGarr (2002, GJI 150, 506-523) place Gorda "
             "upper-mantle strike-slip events with high apparent stress at 7-29 km below the seafloor, already below "
             f"a conductive 800 C isotherm in a plate younger than 10 Myr (Q2's half-space model: 800 C at {z5:.1f} km "
             f"for 5 Myr, {z10:.1f} km for 10 Myr). Wei &amp; McGuire (2014, GRL 41, 6367-6373): the 2010 Mw 6.5. "
             "Pollitz, Guns &amp; Yoon (2025, GRL 52(14), e2025GL115613): the 2024 Mw 7.0 on the eastern Mendocino "
             "fault zone nucleated in the oceanic mantle at 20-30 km. Ren, Lange &amp; Grevemeyer (EGU25-17345; same "
             "Cascadia Initiative OBS data): deep clusters to about 40 km along the Mendocino transform. Y. Ren's "
             "2025 Kiel PhD thesis reportedly holds a machine-learning Mendocino catalog and a mantle-rheology "
             "analysis; its text was not accessible (HTTP 403 to the verifier), so its thermal statements are "
             "unverified and remain the main scoop risk.</li>"
             "<li>Seismicity at modelled temperatures of 900-1000 C or more: Kohli &amp; Warren (2020, JGR 125, "
             "e2019JB017751) note OBS-located transform earthquakes at depths corresponding to more than 1000 C; "
             "Kohli, Wolfson-Schwehr, Prigent &amp; Warren (2021, Nat. Geosci. 14, 606-611, "
             "doi:10.1038/s41561-021-00778-1) tie microearthquakes and creep up to about 1000 C to seawater "
             "infiltration, a hydrothermal-cooling explanation already in Nature Geoscience. Yu et al. (2021, Sci. "
             "Adv. 7, eabf3388): Romanche mantle events in 700-900 C mantle. Kuna et al. (2019, Nat. Geosci. 12, "
             "138-142): mantle events at Blanco. Hill et al. (2015, JGR 120, 3723-3747): the 2012 Wharton Basin "
             "ruptures of young oceanic mantle.</li>"
             "<li>Transform geotherms: three-dimensional models give transform lithosphere colder than the "
             "two-sided mean (Behn, Boettcher &amp; Hirth 2007, Geology 35, 307-310; Roland, Behn &amp; Hirth 2010, "
             "G-cubed), so the two-sided mean used for MFZ is not conservative. VanderBeek &amp; Toomey (2019, JGR "
             "124, 8565-8583) find Gorda uppermost-mantle Pn velocities consistent with conductive cooling, which "
             "partly argues against strong hydrothermal cooling of the plate interior.</li>"
             "<li>Journeau et al. (2026, JGR Solid Earth 131(6), doi:10.1029/2025JB032982): one-year OBS catalog of "
             "the Blanco transform (relevant to the companion Blanco test, not to GP/MFZ depths).</li>"
             "<li>Verdict on novelty: 'below the 800 C isotherm' is not new for large Gorda events (Choy &amp; "
             "McGarr 2002; Wei &amp; McGuire 2014; Pollitz et al. 2025) nor for transform microseismicity at modelled "
             "temperatures of 1000 C or more (Kohli &amp; Warren 2020; Kohli et al. 2021; Yu et al. 2021). The only "
             "possible novelty is a systematic microseismic D90 of a young plate interior checked with independent "
             "depths, and this gate leaves it untested outside one aftershock sequence for GP and unresolved for "
             "MFZ.</li></ul>")
    # ---------------- Nature Geoscience assessment
    H.append("<h2>14. Nature Geoscience assessment (frank)</h2>")
    H.append("<p><b>Not a headline-level, general or decisive claim. Do not send the pre-submission enquiry on this "
             "storyline; keep the GP/MFZ depths as a caveated regional observation for Science Advances.</b></p><ul>"
             "<li><b>Headline-level?</b> No. The registered gate fails (INCONCLUSIVE, MARGINAL). Deep mantle "
             "seismicity in the Gorda plate and along the Mendocino transform is published (section 13).</li>"
             "<li><b>General?</b> No. Gorda is a small, internally deformed fragment of the Juan de Fuca system, "
             "compressed against the Pacific plate (Smith et al. 1993). Its GP signal is one aftershock "
             "sequence. Without a second young plate or a global compilation it says nothing about young "
             "oceanic lithosphere in general.</li>"
             "<li><b>Decisive?</b> No. The primary independent catalog has no paper, velocity model, depth datum or "
             "uncertainties and shares our OBS geometry; its MFZ base changes with the deployment year; against the "
             "old-side geotherm the MFZ base is the textbook result.</li></ul>")
    H.append("<p>What a hostile referee would attack, strongest first:</p><ol>"
             f"<li><b>Temperature.</b> In degrees, the independent GP bases sit at {tr(RC, 'R1', 'GP')} C in the "
             f"half-space model (mantle {Q.THERMAL['HSC']['Tm']:.0f} C), and the plate would need to be "
             f"{gpm.age_for_800C_Myr:.0f} Myr old instead of {gpm.age:.1f} Myr. A referee reads this as an "
             "inapplicable conductive age model (compression, lateral or hydrothermal cooling, a wrong age grid) or "
             "depths that are too deep, not as rock strength. The answer needs a thermal constraint independent of "
             "plate age (heat flow, Pn or Vs temperatures).</li>"
             f"<li><b>Depths.</b> Our depths of M &ge; 4 events are {omt_g['median']:.0f} km (GP) and "
             f"{omt_m['median']:.0f} km (MFZ) deeper than moment-tensor centroids, and {f1(oM1.off)} km deeper than "
             "the independent catalog in MFZ. The independent catalog is undocumented and puts most GP events in "
             "one 2.5 km band. The answer needs waveform-modelled depths (depth phases or regional waveform "
             "inversion) for M &ge; 3.5 GP events, or a published catalog with a documented velocity model.</li>"
             f"<li><b>One sequence.</b> GP rests on the 2014 M 6.8 aftershocks, whose band (p50 "
             f"{pnd('GP', 'year 2014').z_p50:.1f} km) lies deeper than every centroid of the mainshock. High strain "
             "rates after a large event can push brittle failure to higher temperatures, which would explain a deep "
             "aftershock band without a strong plate.</li>"
             "<li><b>Transform geotherm.</b> The MFZ result needs the two-sided mean geotherm, which 3-D models "
             "show is too warm (Behn et al. 2007; Roland et al. 2010).</li>"
             "<li><b>Prior and competing work.</b> Choy &amp; McGarr (2002), Wei &amp; McGuire (2014), Pollitz et "
             "al. (2025), Ren et al. (EGU25 and the 2025 thesis, same OBS data), and the hydrothermal explanation of "
             "Kohli et al. (2021) in Nature Geoscience.</li></ol>")
    H.append("<p>What would change the assessment: waveform depths for the larger GP and MFZ events that confirm a "
             "base below 25 km away from the 2014 sequence; an independent thermal model; and the same analysis on "
             "a second young plate. None is available now.</p>")
    # ---------------- bullets
    H.append("<h2>15. Manuscript bullets</h2><ul>"
             f"<li>An independent OBS catalog of the same deployment (Niksejel &amp; Zhang 2026) places the base "
             f"(D90) of Gorda plate seismicity {rr('GP', 'R1')} km below the conductive 800 C half-space isotherm "
             f"(depths read below sea level; {rr('GP', 'R2')} km read below the seafloor).</li>"
             f"<li>Most of these events belong to the 2014 Mw 6.8 aftershock sequence "
             f"({int(NP[NP.seg.eq('GP')].seq_gk.sum())} of {int(NP.seg.eq('GP').sum())}); outside its "
             f"Gardner-Knopoff window ({m68.gk_days:.0f} days) the base cannot be tested with the independent "
             f"catalog.</li>"
             f"<li>In the same half-space model these bases sit at {tr(RC, 'R1', 'GP')} C; a {gpm.age_for_800C_Myr:.0f} "
             f"Myr plate, not the {gpm.age:.1f} Myr grid age, would put 800 C there.</li>"
             f"<li>In the Mendocino fault zone the independent base lies {rr('MFZ', 'R1')} km below the two-sided "
             f"800 C geotherm but only {f1(old_c['HSC_800_old:med'])} to {f1(old_b['HSC_800_old:med'])} km below "
             f"the old-side one, and its depth changes between deployment years.</li>"
             f"<li>For the same Mendocino events our depths are {f1(oM1.off)} km deeper than the independent ones "
             f"(median; 95 % {f1(oM10.lo95)} to {f1(oM10.hi95)} km); the difference is "
             f"{f1(ps('MFZ', 'd_OBS<=15').off)} km within 15 km of an OBS and {f1(ps('MFZ', 'd_OBS>30').off)} km "
             f"beyond 30 km.</li>"
             f"<li>Our depths of M &ge; 4 events exceed moment-tensor centroid depths by "
             f"{min(omt_g['median'], omt_m['median']):.0f}-{max(omt_g['median'], omt_m['median']):.0f} km (median "
             f"per segment); absolute depths of large offshore events in our catalog are not used.</li>"
             "<li>Pre-registered gate (D-B118): inconclusive; the thermal-limit claim stays a hypothesis.</li></ul>")
    # ---------------- limitations
    RCK = rd("post_region_check.csv")
    rck = RCK.set_index("item").n if RCK is not None else None
    H.append("<h2>16. Limitations</h2><ul>"
             "<li>Niksejel &amp; Zhang document neither velocity model, locator, depth datum nor uncertainties; both "
             "datum readings were carried, and the Blanco calibration constrains the datum only through Lange's "
             "(itself read as below sea level).</li>"
             f"<li>Depth concentrations in the independent catalog: {pnd('GP', 'all').share_in_band * 100:.0f} % of "
             f"GP events at {pnd('GP', 'all').band}; {pnd('MFZ', 'd_OBS>30').share_in_band * 100:.0f} % of MFZ events "
             f"beyond 30 km from an OBS at {pnd('MFZ', 'all').band}. An interface artefact cannot be excluded.</li>"
             "<li>Shared station geometry: both catalogs use the same OBS. The geometry control (geom), the distance "
             "classes and the year split address this only in part; the MFZ base of both catalogs changes between "
             "deployments.</li>"
             "<li>Different populations: Niksejel misses our near-OBS GP clusters (5 of 134 set-E GP events "
             "paired); its GP events are mostly the 2014 sequence. Control 20: pairing depends on distance to the "
             "stations, tier, sequence and depth.</li>"
             "<li>The registered (a) uses one median offset per segment. The MFZ offset is bimodal, so (a) is a "
             "model choice; tier-A, sequence-free, tail and distance-class offsets give different answers "
             "(sections 9, 11.3).</li>"
             "<li>GP (a) passes at P_far+ near the 0.95 threshold and only with Q2's location-noise draws (control "
             "16, computed at 1,000 draws: the precision rule covers decisive runs only).</li>"
             "<li>The Gardner-Knopoff windows were registered after the inventory counts were seen (RULES 17); "
             "they can only downgrade.</li>"
             "<li>Conductive isotherms only (no hydrothermal cooling, no shear heating); the implied base "
             "temperatures (section 11.1) show the model, not the rocks, may be what fails. MFZ results depend on "
             "the transform geotherm.</li>"
             + (f"<li>Region labels: the v6.1 'region' column comes from the table, not from the current epicentre; "
                f"{rck.get('region column differs from the boxes at the epicentre', 0)} of "
                f"{rck.get('v6.1 events (located, with segments)', 0)} events differ from the boxes; recomputing the "
                f"segments would change GP or MFZ membership for "
                f"{rck.get('GP or MFZ membership changes when regions are recomputed', 0)} events: "
                f"{sum(v for k, v in rck.items() if k.startswith('GP ->'))} leave GP, "
                f"{sum(v for k, v in rck.items() if k.startswith('MFZ ->'))} leave MFZ, "
                f"{rck.get('into GP from other segments', 0)} enter GP and {rck.get('into MFZ from other segments', 0)} "
                f"enter MFZ (post_region_check.csv). The (c-pop) runs assign the region at the Niksejel epicentre "
                f"with the boxes.</li>" if rck is not None else "")
             + "<li>Moment tensors: few events, coarse depth grids (NC 3 km), continental 1-D models offshore; the "
             "largest mainshock (2014 M 6.8) is absent from the independent catalog.</li></ul>")
    # ---------------- verification
    H.append("<h2>17. Verification (adversarial, three lenses, 2026-11-30)</h2>")
    H.append("<p>Three independent verifiers re-derived the result from the raw files (data), audited the "
             "statistics against the RULES (statistics), and argued as a hostile Nature Geoscience referee "
             "(novelty). None refuted the verdict. Their scripts and tables are in "
             "/wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths/verify_data/, verify_stats/ and verify_novelty/. "
             "What each lens found and what was done:</p>")
    VR = [
        ["data", "Pair sets, set E, segments, datums, sign, windows, d_OBS, central D90, (a) at 1,000 and 10,000 "
                 "draws, Blanco beta and MT medians re-derived from raw files", "reproduced exactly", "none needed"],
        ["data", "MFZ 'below 800 C with independent depths' is a median over units; the largest (b-E) unit sits "
                 "at the isotherm", "valid", "per-unit table and text (11.1); claim and verdict box qualified"],
        ["data", "'11-20 km under both readings' is the R1 range only", "valid",
         "ranges now given per reading; 'every decisive run' wording"],
        ["data", "MFZ (a) WITHIN comes from the bulk of a bimodal offset", "valid",
         "offsets by subset (11.2), (a-strat) (11.3); claim and bullets rewritten"],
        ["data", "GP (a) BELOW only with sig_z draws; label missing from verdict.csv", "valid (code omission)",
         "verdict() writes the control-16 label in extra_labels and the control-18/8/9 and old-side notes in "
         "descriptive_labels"],
        ["data", "v6.1 region column vs boxes at the epicentre", "valid, negligible",
         "counted (post_region_check.csv); limitation"],
        ["statistics", "The +10.9 km offset is not representative; the uniform shift produces the WITHIN",
         "valid; the registered rule still decides", "stand-alone bullet 'our Mendocino base sits at the 800 C "
         "isotherm' removed; subsets, (a-strat) and control 20 reported"],
        ["statistics", "'Can' statement omits control 8, the old-side geotherm, depth pile-ups and R2 range",
         "valid", "claims, bullets, verdict box and limitations updated (11.4, 11.5)"],
        ["statistics", "Offset intervals quoted from 1,000 draws while (a) was decided at 10,000",
         "valid", "10,000-draw intervals quoted with the decisive results; section 5 note"],
        ["statistics", "Registered controls 19 and 20 not computed", "valid (omission)",
         "computed in ngeo_gorda_post.py (controls_19_20.csv), section 9, labelled late"],
        ["statistics", "GP 'cannot be tested outside the sequence' holds only for the registered GK window",
         "valid", "window length stated; Uhrhammer control quoted as not decisive"],
        ["novelty", "Base temperatures and implied plate ages never stated", "valid",
         "computed per unit (11.1); verdict box, section 14 and bullets"],
        ["novelty", "MFZ independent base at the old-side 800 C isotherm", "valid",
         "headline and bullets qualified; Behn et al. 2007 and Roland et al. 2010 cited"],
        ["novelty", "MFZ base depends on deployment years", "valid", "year table (11.5); 'every decisive run'"],
        ["novelty", "GP rests on one sequence; M 6.8 centroids shallower than the aftershock band", "valid",
         "mainshock table (11.6); McKenzie et al. 2005 cited"],
        ["novelty", "Novelty scan missed Kohli et al., Hill et al., McKenzie et al., Pollitz et al., Ren thesis",
         "valid", "section 13 extended; Pollitz, Guns &amp; Yoon and Journeau et al. checked by web search"],
        ["novelty", "Undocumented catalog cannot carry a Nature-level headline; result is not general", "valid",
         "section 14"],
    ]
    H.append(tbl(pd.DataFrame(VR, columns=["lens", "issue", "judgement", "action"])).replace("&amp;amp;", "&amp;"))
    far = 100 * float((c20m.n * c20m.share_dist_gt15).sum() / c20m.n.sum())
    H.append(f"<p>No issue was judged wrong. Two nuances: (1) the statistics lens calls the uniform offset 'not "
             "representative'; it is not representative of the paired subset's two populations, but which catalog "
             f"is right for the far MFZ events is open: {far:.0f} % of set-E MFZ events in W are more than 15 km from a "
             "station and our large-event depths are also deeper than centroids, so a large correction of the far "
             "events is possible. (2) The novelty lens's temperatures and ages were recomputed here with the "
             "stage's own code (post_units.csv) and agree with its tables. One verifier number differs: the "
             f"statistics lens gives 61 % of Niksejel GP events at 26.0-28.5 km; our count on the same population is "
             f"{pnd('GP', 'all').share_in_band * 100:.0f} % (post_niksejel_depths.csv; the novelty lens's 57.9 % is "
             "for 26-29 km). The point, a narrow band holding most GP events, stands.</p>")
    H.append("<h2>18. Reproduction</h2>")
    H.append("<p><code>cd /home/mdenolle/wt_gorda &amp;&amp; bash workflow/11_paper_plan/run_ngeo_gorda.sh</code> "
             "(add <code>--fetch</code> to refetch the ComCat moment tensors). Tables in "
             "data/paper_plan/ngeo_gates/gorda_depths/, large files and this report in "
             "/wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths/. Everything seen before the rules were fixed is "
             "listed in RULES.md section 17; post-hoc changes in section 14.</p>")
    H.append("</body></html>")
    out = C.BIG / "report.html"
    out.write_text("\n".join(H))
    print(V.to_string())
    print(out, out.stat().st_size)


if __name__ == "__main__":
    if "--flagged" in sys.argv:
        print(",".join(flagged()))
    else:
        main()
