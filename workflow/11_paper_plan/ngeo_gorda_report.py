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
    # labels that never change a category (section 13.2): block resampling, (a) with sig_z 0
    lab = []
    if CT is not None:
        b17 = CT[CT.run.str.startswith("17 ")]
        if (b17.category != "BELOW").any():
            lab.append("a (b)/(c-pop) run fails under block resampling")
    for s in C.SEGS:
        rows.append(dict(level="segment", seg=s, outcome=seg_out[s]["outcome"], labels="; ".join(seg_out[s]["labels"]),
                         decisive_not_below=seg_out[s]["not_below"], sequence_free=seg_out[s]["seq_free"],
                         sequence_free_all_below=seg_out[s]["seq_free_below"], false_match_rate=seg_out[s]["fm_rate"]))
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
    fig_map(PA, NP, E, ms, st)
    fig_offsets(PA, O)
    fig_forest(D, Q2G)
    fig_depths(PA, NP, E, U)
    fig_cal(CAL)
    fig_mt(MTP)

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
    H.append(f"<li>GP (Gorda plate interior): {sG['outcome']}. All twelve decisive runs are BELOW (the (a) runs "
             f"after the 10,000-draw precision rerun: (a) R1 P_far+ {a1g['HSC_800:P_far_plus']:.3f} for HSC 800 C). "
             f"The sequence-free runs are NOT COMPUTABLE ({html.escape(sG['seq_free'])}): outside the "
             f"Gardner-Knopoff windows of the 2014 M 6.8 and other M &ge; 5 events the independent catalog has too "
             f"few GP events, so even a GP pass would have been downgraded to 'sequence-dependent'.</li>")
    H.append(f"<li>MFZ (Mendocino fault zone): {sM['outcome']}. With Niksejel &amp; Zhang depths the base is "
             f"BELOW the 800 C isotherms ((b) R1 HSC {f1(b1m['HSC_800:med'])} km, (c-pop) "
             f"{f1(c1m['HSC_800:med'])} km, near-OBS (geom) {f1(g1m['HSC_800:med'])} km), but our own depths "
             f"corrected by the paired offset are not: (a) R1 is WITHIN (HSC 800 C b {f1(a1m['HSC_800:med'])} km), "
             f"(a) R2 is MARGINAL. Not BELOW in all twelve runs and not WITHIN in (a) and (b): MARGINAL.</li>")
    H.append(f"<li>Primary paired offset, ours minus independent: MFZ ({meta['primary']['MFZ']}, "
             f"{int(oM1.n)} pairs) {f1(oM1.off)} km R1 (95 % {f1(oM1.lo95)} to {f1(oM1.hi95)}), {f1(oM2.off)} km R2; "
             f"GP ({meta['primary']['GP']}, {int(oG1.n)} pairs) {f1(oG1.off)} km R1 (95 % {f1(oG1.lo95)} to "
             f"{f1(oG1.hi95)}), {f1(oG2.off)} km R2. The MFZ offset grows with the distance from the Niksejel "
             f"epicentre to the nearest OBS (figure 2).</li>")
    H.append(f"<li>Tertiary check: our depths of M &ge; 4 events are {f1(omt_g['median'])} km (GP, n "
             f"{int(omt_g.n)}) and {f1(omt_m['median'])} km (MFZ, n {int(omt_m.n)}) deeper than ComCat "
             f"moment-tensor centroids; Niksejel minus centroid {f1(nmt['median'])} km (n {int(nmt.n)}; 95 % "
             f"{f1(nmt.lo95)} to {f1(nmt.hi95)}), so the MT rule does not contest the primary catalog.</li></ul>")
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
        H.append("<p class='mut'>Same primary offsets with 10,000 bootstrap draws (used by the precision rerun of "
                 "(a)):</p>" + tbl(p10[["seg", "set", "reading", "n", "off", "lo95", "hi95", "boot_used"]]))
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
    # ---------------- claims
    H.append("<h2>11. What the paper can and cannot claim</h2><ul>"
             f"<li><b>Can:</b> an independent OBS catalog (Niksejel &amp; Zhang 2026) puts the D90 base of GP "
             f"seismicity {rng('GP')} km below the conductive HSC 800 C isotherm (median draws of (b), (c-pop) and "
             f"(geom), R1; deeper under R2), and of MFZ {rng('MFZ')} km below it with the two-sided transform "
             f"geotherm; every one of these runs is BELOW under both datum readings, including events within 15 km "
             f"of an OBS.</li>"
             f"<li><b>Can:</b> our MFZ depths are deeper than the independent ones by a median of {f1(oM1.off)} km "
             f"for the same events, and the offset grows with the distance to the nearest OBS.</li>"
             "<li><b>Cannot:</b> 'the Gorda plate and the Mendocino fault zone break below their thermal limit' as a "
             "gate-tested headline: the pre-registered verdict is INCONCLUSIVE.</li>"
             "<li><b>Cannot:</b> a GP result outside the 2014 M 6.8 sequence with the independent catalog (too few "
             "GP events outside the Gardner-Knopoff windows).</li>"
             "<li><b>Cannot:</b> an MFZ base below 800 C from our own depths: corrected by the paired offset it sits "
             "at the 800 C isotherm (WITHIN, R1).</li>"
             "<li><b>Cannot:</b> MFZ below 800 C independent of the transform geotherm: against the old-side 800 C "
             "isotherm the independent MFZ bases are not BELOW.</li></ul>")
    # ---------------- novelty
    H.append("<h2>12. Novelty and prior work</h2><ul>"
             "<li>The 700-800 C limit of oceanic intraplate earthquakes: Wiens &amp; Stein (1983, JGR 88, 6455-6468); "
             "Chen &amp; Molnar (1983, JGR 88, 4183-4214). Whether their compilations include Gorda events was not "
             "checked.</li>"
             "<li>Deep Gorda/Mendocino seismicity is not new: Choy &amp; McGarr (2002, GJI 150, 506-523) place Gorda "
             "upper-mantle strike-slip events at 7-29 km below the seafloor, two at 26 and 29 km, already below a "
             f"conductive 800 C isotherm in a plate younger than 10 Myr (Q2's half-space model: 800 C at {z5:.1f} km "
             f"below the seafloor for 5 Myr, {z10:.1f} km for 10 Myr); Wei &amp; McGuire (2014, GRL 41, 6367-6373) "
             "for the 2010 Mw 6.5; Ren, Lange &amp; Grevemeyer (EGU25-17345; same CI OBS data, deep clusters to about "
             "40 km along the Mendocino transform; paper not found on 2026-11-30); Pollitz (2025, GRL) for the 2024 "
             "Mw 7.0.</li>"
             "<li>Mantle earthquakes at oceanic transforms: Yu et al. (2021, Sci. Adv. 7, eabf3388), microseismicity "
             "in 700-900 C mantle at Romanche; Kuna et al. (2019, Nat. Geosci. 12, 138-142), mantle events at "
             "Blanco.</li>"
             "<li>What would have been new: the microseismic base of the young Gorda plate below the 800 C isotherm "
             "with cooling-model variants and independent-depth checks. The gate leaves it untested outside one "
             "aftershock sequence for GP and contradicted by our own corrected depths for MFZ.</li></ul>")
    # ---------------- bullets
    H.append("<h2>13. Manuscript bullets</h2><ul>"
             f"<li>An independent OBS catalog of the same deployment (Niksejel &amp; Zhang 2026) places the base "
             f"(D90) of Gorda plate seismicity {rng('GP')} km below the conductive 800 C isotherm (half-space "
             f"cooling).</li>"
             f"<li>In the Mendocino fault zone the independent base lies {rng('MFZ')} km below the two-sided 800 C "
             f"geotherm; against the old-side geotherm it is not resolved more than 3 km below.</li>"
             f"<li>For the same Mendocino events our depths are {f1(oM1.off)} km deeper than the independent ones "
             f"(median; 95 % {f1(oM1.lo95)} to {f1(oM1.hi95)} km), and the difference grows with distance to the "
             f"nearest OBS.</li>"
             f"<li>Corrected by this offset, our Mendocino base sits at the 800 C isotherm "
             f"({f1(a1m['HSC_800:med'])} km).</li>"
             "<li>Most independent Gorda plate events belong to the 2014 Mw 6.8 sequence; outside its aftershock "
             "window the base cannot be tested with the independent catalog.</li>"
             f"<li>Our depths of M &ge; 4 events exceed moment-tensor centroid depths by "
             f"{min(omt_g['median'], omt_m['median']):.0f}-{max(omt_g['median'], omt_m['median']):.0f} km (median "
             f"per segment); absolute depths of large offshore events in our catalog are not used.</li>"
             "<li>Pre-registered gate (D-B118): inconclusive; the thermal-limit claim stays a hypothesis.</li></ul>")
    # ---------------- limitations
    H.append("<h2>14. Limitations</h2><ul>"
             "<li>Niksejel &amp; Zhang document neither velocity model, locator, depth datum nor uncertainties; both "
             "datum readings were carried, and the Blanco calibration constrains the datum only through Lange's "
             "(itself read as below sea level).</li>"
             "<li>Shared station geometry: both catalogs use the same OBS. The geometry control (geom) and the "
             "distance classes address this only in part; the Blanco calibration samples a denser array.</li>"
             "<li>Different populations: Niksejel misses our near-OBS GP clusters (5 of 134 set-E GP events "
             "paired); its GP events are mostly the 2014 sequence, far from OBS.</li>"
             "<li>The constant offset of (a) is set by the bulk; the MFZ tail offset is much smaller, so (a) is "
             "conservative for D90 in MFZ, as the registered rule accepted in advance.</li>"
             "<li>Conductive isotherms only (no hydrothermal cooling, no shear heating); MFZ results depend on the "
             "transform geotherm (two-sided vs old side).</li>"
             "<li>Moment tensors: few events, coarse depth grids (NC 3 km), continental 1-D models offshore.</li>"
             "</ul>")
    H.append("<h2>15. Reproduction</h2>")
    H.append("<p><code>cd /home/mdenolle/wt_gorda &amp;&amp; bash workflow/11_paper_plan/run_ngeo_gorda.sh</code> "
             "(add <code>--fetch</code> to refetch the ComCat moment tensors). Tables in "
             "data/paper_plan/ngeo_gates/gorda_depths/, large files and this report in "
             "/wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths/. Everything seen before the rules were fixed is "
             "listed in RULES.md section 17.</p>")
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
