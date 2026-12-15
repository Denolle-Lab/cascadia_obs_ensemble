#!/usr/bin/env python3
"""Figures for the PI of the minimal-design swarm share with v4B places + v4B magnitudes as the primary arm (D-B205,
2026-12-15). Plots saved tables only: shares and intervals come from stage A shares.csv (rule 1) and stage B
checks.csv (rule 2, check 7e); cluster numbers come from stage A clusters.csv. No new statistic, no p-value.

  F1a, F1b  swarm share per segment, four arms side by side (v4B_v4BM, v4B-v61M, v6.3, v6.1), rule 1 and rule 2
  F2  v4B_v4BM label map (plate boundaries v2, coastline)
  F3  v4B_v4BM distance along the segment against time, BL, GR (hot) and MTJ, GS (cold)
  pages/<cluster>.png  one page per v4B_v4BM cluster typed swarm under rule 1 or rule 2 in nine segments
                       (more than 250: pages for n_members >= 10, the rest listed with their numbers)
  index.html  local index (private notice, relative image links, cluster-level numbers only); rule and interval
              definitions and provenance in captions under each image, not in the figure titles

Sizes (PI 2026-12-15, the text of the first version was far too small; MAIN_NOTE_2026-12-15_figsize.md): figures
about 13 in wide at dpi 150, tick labels >= 14 pt, axis labels 16 pt, panel titles 16-17 pt, legends 14 pt,
annotations >= 13 pt, constrained layout. Redraw only: data, labels, shares, intervals and the page selection are those
of the first version (kept in figs_v4BM/_v1_small/; checked through cluster_pages.csv).

The only numbers this script makes are plotting geometry per cluster (map extent, along-segment span, distance of the
largest event from the cluster's median epicentre), written to cluster_pages.csv. Outputs are private (v4B is
McBrearty's, unpublished; v6.3 unpublished): never into git, never published.

--set db206 (D-B206, 2026-12-15 14:32: each segment's own threshold and a 10 km link cut) writes figs_DB206/ from
minimal/DB206/ (shares_DB206.csv, named_clusters.csv, known_answers.csv, extents_clusters.csv, type_changes.csv and
<arm>/<variant>/ labels): F1a, F1b (seg_cut10, four arms, grey tick = shuffled level), F1c (v4B_v4BM rule 1: before,
pool_cut10, seg_cut10), two before/after canvases (BL-694; the Gorda 2014-03-10 mainshock's cluster), one page per
seg_cut10 cluster typed swarm under rule 1 or 2 with n_members >= 10, and the index. The default set (v4BM) is
unchanged and reproduces figs_v4BM/ byte for byte.

  python min_figs.py [--set v4BM|db206] [--out DIR] [--nproc 4]
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import subprocess

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")      # one thread per process (at most --nproc processes)
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

V = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
MIN = V / "minimal"
A = MIN / "stageA"
B_OLD = MIN / "stageB_labels"          # rule 2 (7e) for v4B, v6.3, v6.1 (2026-12-12)
B_NEW = MIN / "stageB_labels_v4BM"     # rule 2 (7e) for v4B_v4BM (2026-12-15)
OUT0 = MIN / "figs_v4BM"
AXES = Path("/home/mdenolle/wt_v4b_ds/data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv")
COAST = Path("/wd1/mdenolle_data/paper_plan/swarm_share_1215/code/coast_i.txt")
PRIMARY = "v4B_v4BM"
INPUTS = {"v4B_v4BM": V / "s1_v4b/input_v4BM/v4B_s1_input.csv", "v4B": V / "s1_v4b/input/v4B_s1_input.csv",
          "v6.3": Path("/wd1/mdenolle_data/catalog_v6/v6.3_staging/catalog_b4_v6.3.csv"),
          "v6.1": Path("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv")}

# style of swarm_share_1215/code/plot_swarm_share.py (palette, fonts, segment names, hot / cold / known)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ARMS = {"v4B_v4BM": ("v4B places + v4B M (primary)", "#0d2a6b", "o", 14.0, 5.0),   # label, colour, marker, pt, lw pt
        "v4B": ("v4B places + v6.1 M", "#257de0", "D", 10.0, 2.6),
        "v6.3": ("v6.3", "#f47230", "s", 10.0, 2.6),
        "v6.1": ("v6.1", "#00b894", "^", 11.0, 2.6)}
LAB = {"swarm": "#257de0", "mainshock-aftershock": "#f47230"}
OTHER = "#c4c4c4"
ORDER = [("hot", ["BL", "GR", "JR", "EXR"]), ("cold", ["GP", "MFZ", "MTJ", "GS"]), ("known", ["AX", "MSH"])]
NAME = {"BL": "Blanco\ntransform", "GR": "Gorda\nRidge", "JR": "Juan de Fuca\nRidge", "EXR": "Explorer\nRidge",
        "GP": "Gorda plate\ninterior", "MFZ": "Mendocino\nfracture zone", "MTJ": "Mendocino\ntriple jct.",
        "GS": "Gorda slab", "AX": "Axial\nSeamount", "MSH": "Mount St.\nHelens"}
GROUP = {"hot": "Hot boundaries", "cold": "Cold segments", "known": "Known systems"}
SHORT = {"BL": "Blanco", "GR": "Gorda R.", "JR": "JdF Ridge", "EXR": "Explorer", "GP": "Gorda pl.",
         "MFZ": "Mend. FZ", "MTJ": "Mend. TJ", "GS": "Gorda slab", "AX": "Axial", "MSH": "St. Helens"}
PAGE_SEGS = ["BL", "GR", "JR", "EXR", "GP", "MFZ", "MTJ", "GS", "AX"]
ROLE = {s: g for g, ss in ORDER for s in ss}
MAX_PAGES, N_MIN_PAGE = 250, 10
CMAP = "viridis"                       # perceptually uniform, colour-blind safe
KM = 111.195

DPI = 150
FONT = dict(base=14, ticks=14, axis_labels=16, titles=17, legend=14, annotations=14, colourbar_label=13)
plt.rcParams.update({"font.size": FONT["base"], "xtick.labelsize": FONT["ticks"], "ytick.labelsize": FONT["ticks"],
                     "axes.labelsize": FONT["axis_labels"], "axes.titlesize": FONT["titles"],
                     "legend.fontsize": FONT["legend"], "legend.title_fontsize": FONT["legend"],
                     "figure.titlesize": FONT["titles"], "axes.linewidth": 1.1, "xtick.major.width": 1.1,
                     "ytick.major.width": 1.1, "xtick.major.size": 5, "ytick.major.size": 5,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sname(seg):
    return NAME[seg].replace("\n", " ")


# ----------------------------------------------------------------------------------------------------------- tables
def load_shares():
    """Rule 1: each arm's stage A shares.csv (checked against shares_all_4arms.csv when present). Rule 2: check 7e
    rows of stage B checks.csv (v4B_v4BM from stageB_labels_v4BM, the other three from stageB_labels)."""
    cols = ["catalog", "seg", "role", "n_L", "Mc_s", "share_swarm", "share_swarm_lo", "share_swarm_hi",
            "n_swarm_clusters"]
    r1 = pd.concat([pd.read_csv(A / a / "shares.csv")[cols] for a in ARMS], ignore_index=True)
    chk = {}
    p4 = A / "shares_all_4arms.csv"
    if p4.exists():
        s4 = pd.read_csv(p4)
        m = r1.merge(s4[cols], on=["catalog", "seg"], suffixes=("", "_4"))
        d = max(float(np.max(np.abs(m[c] - m[c + "_4"]))) for c in ["n_L", "share_swarm", "share_swarm_lo",
                                                                      "share_swarm_hi"])
        chk["rule1_shares_vs_shares_all_4arms"] = dict(rows=len(m), rows_arms=len(r1), max_abs_diff=d)
    c_old = pd.read_csv(B_OLD / "checks.csv")
    c_new = pd.read_csv(B_NEW / "checks.csv")
    r2 = pd.concat([c_new[(c_new.catalog == PRIMARY) & c_new.check.str.startswith("7e")],
                    c_old[c_old.catalog.isin([a for a in ARMS if a != PRIMARY]) & c_old.check.str.startswith("7e")]],
                   ignore_index=True)
    assert (r2["rule"] == 2).all(), "7e rows must carry rule 2"
    return r1, r2[cols + ["rule"]], chk


def read_coast():
    segs, cur = [], []
    for line in COAST.read_text().splitlines():
        if line.startswith(">"):
            if len(cur) > 1:
                segs.append(np.array(cur))
            cur = []
        else:
            p = line.split()
            cur.append((float(p[0]), float(p[1])))
    if len(cur) > 1:
        segs.append(np.array(cur))
    return segs


def load_events(arm=PRIMARY, d=None):
    """Labels of the arm (stage A, or the folder d) joined on ID to the arm's runner input (time, lat, lon, M)."""
    e = pd.read_parquet((A / arm if d is None else Path(d)) / "events_labels.parquet")
    i = pd.read_csv(INPUTS[arm], usecols=["ID", "time", "lat", "lon", "M"])
    e = e.merge(i, on="ID", how="left", suffixes=("", "_in"))
    if e.lat.isna().any():
        raise SystemExit(f"{int(e.lat.isna().sum())} labelled events without coordinates in {INPUTS[arm]}")
    dm = float(np.nanmax(np.abs(e.M - e.M_in)))
    if dm > 1e-9:
        raise SystemExit(f"labels M differ from the input M by up to {dm}")
    e["t"] = pd.to_datetime(e["time"].str.replace("Z", ""), format="ISO8601")
    e["lab"] = e["label"].where(e["label"].isin(list(LAB)), "other")
    return e


def load_clusters(arm=PRIMARY, d=None):
    c = pd.read_csv((A / arm if d is None else Path(d)) / "clusters.csv")
    c["type_r1"] = c["type"]
    big = c.n_members >= 5
    r2 = np.where(~big, "multiplet", np.where(c.mean_leaf_depth >= 5.0, "swarm", "mainshock-aftershock"))
    if "type_r2" in c.columns:                      # D-B206 runs write rule 2 themselves: must equal the rule
        if not (c["type_r2"].values == r2).all():
            raise SystemExit(f"type_r2 in {d} differs from n_members >= 5 and mean leaf depth >= 5")
    c["type_r2"] = r2
    c["t0"] = pd.to_datetime(c.t_first_utc.str[:26])
    return c


class SegAxis:
    """Main axis of a segment's labelled epicentres (SVD, from their centroid; east or north positive), as in F3."""

    def __init__(self, g):
        self.lon0, self.lat0 = float(g.lon.mean()), float(g.lat.mean())
        self.c = np.cos(np.radians(self.lat0))
        X = self.xy(g.lon.values, g.lat.values)
        u = np.linalg.svd(X - X.mean(0), full_matrices=False)[2][0]
        self.u = -u if u[0] < 0 else u

    def xy(self, lon, lat):
        return np.c_[(np.asarray(lon) - self.lon0) * KM * self.c, (np.asarray(lat) - self.lat0) * KM]

    def d(self, lon, lat):
        return self.xy(lon, lat) @ self.u


# ------------------------------------------------------------------------------------------------------ layout helpers
def fill_map(fig, ax, lon0, lon1, lat0, lat1, passes=1):
    """Widen the shorter side of a lon/lat box so that 1 km has the same length on both axes and the box fills the
    panel (no empty margin). Constrained layout places the panels first; the layout is then frozen. passes=2 lays
    the figure out again with the new tick labels before freezing (figs_DB206; figs_v4BM used one pass)."""
    latc = 0.5 * (lat0 + lat1)
    cl = np.cos(np.radians(latc))
    xc = 0.5 * (lon0 + lon1)
    for _ in range(passes):
        fig.canvas.draw()
        bb = ax.get_window_extent()
        ratio = bb.height / bb.width
        wx, wy = (lon1 - lon0) * KM * cl, (lat1 - lat0) * KM
        if wy / wx < ratio:
            wy = wx * ratio
        else:
            wx = wy / ratio
        ax.set_xlim(xc - wx / 2 / (KM * cl), xc + wx / 2 / (KM * cl))
        ax.set_ylim(latc - wy / 2 / KM, latc + wy / 2 / KM)
    fig.set_layout_engine("none")


def provenance():
    """Written times and code commits of the input runs (their run_meta.json)."""
    out = {}
    for k, p in [("A_" + a, A / a) for a in ARMS] + [("B_old", B_OLD), ("B_new", B_NEW)]:
        m = json.loads((p / "run_meta.json").read_text())
        out[k] = dict(written=str(m.get("written", "?"))[:16] + " " + str(m.get("written", "?"))[-3:],
                      commit=str(m.get("code_commit", "?"))[:8])
    return out


# ---------------------------------------------------------------------------------------------------------------- F1
def fig_share_rule(tab, rule, nL, out, fname):
    """One typing rule: swarm share per segment, four arms side by side (not pooled), 13 x 6.5 in."""
    fig, ax = plt.subplots(figsize=(13, 6.5), layout="constrained")
    shown = []
    x0, ticks, labels = 0, [], []
    for g, segs in ORDER:
        start = x0
        for seg in segs:
            for k, (arm, (lab, col, mk, ms, lw)) in enumerate(ARMS.items()):
                r = tab[(tab.catalog == arm) & (tab.seg == seg)]
                if r.empty:
                    continue
                r = r.iloc[0]
                xx = x0 + (k - 1.5) * 0.2
                v, lo, hi = 100 * r.share_swarm, 100 * r.share_swarm_lo, 100 * r.share_swarm_hi
                ax.plot([xx, xx], [lo, hi], color=col, lw=lw, solid_capstyle="round",
                        alpha=1.0 if arm == PRIMARY else 0.85, zorder=3 if arm == PRIMARY else 2)
                ax.plot(xx, v, mk, color=col, ms=ms, mec="white", mew=1.2, ls="", label=lab if x0 == 0 else None,
                        zorder=4 if arm == PRIMARY else 3)
                if arm == PRIMARY:
                    shown.append(dict(rule=rule, seg=seg, share_swarm=float(r.share_swarm),
                                      lo=float(r.share_swarm_lo), hi=float(r.share_swarm_hi), n_L=int(r.n_L)))
            ticks.append(x0)
            labels.append(f"{SHORT[seg]}\nn {int(nL.get(seg, 0)):,}")
            x0 += 1
        ax.text((start + x0 - 1) / 2, 102, GROUP[g], ha="center", va="bottom", color=INK, fontsize=16,
                weight="bold")
        if g != ORDER[-1][0]:
            ax.axvline(x0 - 0.5, color=GRID, lw=1.5)
    ax.set_xticks(ticks, labels, fontsize=14)
    ax.set_xlim(-0.6, x0 - 0.4)
    ax.set_ylim(-2, 113)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Swarm share (%)")
    ax.yaxis.grid(True, color=GRID, lw=1.0)
    ax.set_axisbelow(True)
    ax.set_title(f"Rule {rule}: swarm share of each segment's labelled events", loc="left")
    fig.legend(loc="outside upper center", ncol=4, frameon=False, handlelength=1.0, columnspacing=1.6)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    return shown


# ---------------------------------------------------------------------------------------------------------------- F2
def fig_map(e, out, coast, pb):
    e = e[e["set"] == "L"]
    fig, ax = plt.subplots(figsize=(10, 12), layout="constrained")
    for c in coast:
        ax.plot(c[:, 0], c[:, 1], color=INK2, lw=0.7)
    for _, g in pb.groupby("section"):
        ax.plot(g.lon, g.lat, color=INK, lw=1.4)
    o = e[e.lab == "other"]
    ax.scatter(o.lon, o.lat, s=3, color=OTHER, lw=0, label=f"background or multiplet ({len(o):,})", rasterized=True)
    for lab in ["mainshock-aftershock", "swarm"]:
        d = e[e.lab == lab]
        ax.scatter(d.lon, d.lat, s=6, color=LAB[lab], lw=0, label=f"{lab} ({len(d):,})", rasterized=True)
    for seg, g in e.groupby("seg"):
        if seg in NAME:
            ax.text(g.lon.median() + 0.25, g.lat.median() + 0.2, seg, fontsize=16, color=INK, weight="bold",
                    path_effects=[pe.withStroke(linewidth=3.5, foreground="white")], zorder=5)
    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    ax.set_title("Rule 1 labels, v4B places + v4B M", loc="left")
    fig.legend(loc="outside lower center", ncol=2, frameon=False, markerscale=4.5, title="Labelled events (n)")
    fill_map(fig, ax, -131.5, -121.0, 39.6, 50.6)
    fig.savefig(out / "F2_v4BM_label_map.png", dpi=DPI)
    plt.close(fig)
    return {k: int((e.lab == k).sum()) for k in ["swarm", "mainshock-aftershock", "other"]}


# ---------------------------------------------------------------------------------------------------------------- F3
def fig_spacetime(e, r1, axes, out):
    e = e[e["set"] == "L"]
    segs = [("BL", "hot"), ("GR", "hot"), ("MTJ", "cold"), ("GS", "cold")]
    s1 = r1[r1.catalog == PRIMARY].set_index("seg")
    fig, axs = plt.subplots(4, 1, figsize=(13, 15), sharex=True, layout="constrained")
    for ax, (seg, role) in zip(axs, segs):
        g = e[e.seg == seg].copy()
        g["d"] = axes[seg].d(g.lon, g.lat)
        o = g[g.lab == "other"]
        ax.scatter(o.t, o.d, s=4, color=OTHER, lw=0, rasterized=True)
        for lab in ["mainshock-aftershock", "swarm"]:
            d = g[g.lab == lab]
            ax.scatter(d.t, d.d, s=9, color=LAB[lab], lw=0, rasterized=True)
        r = s1.loc[seg]
        assert int(r.n_L) == len(g), f"{seg}: n_L {r.n_L} in shares.csv, {len(g)} labelled events"
        ax.set_title(f"{sname(seg)} ({seg}, {role}): {int(r.n_L):,} labelled events, swarm "
                     f"{100 * r.share_swarm:.1f} % ({100 * r.share_swarm_lo:.1f}-{100 * r.share_swarm_hi:.1f} %)",
                     loc="left", fontsize=16)
        ax.set_ylabel("Distance (km)")
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    h = [plt.Line2D([], [], ls="", marker="o", ms=11, color=c) for c in (LAB["swarm"], LAB["mainshock-aftershock"],
                                                                         OTHER)]
    fig.legend(h, ["swarm", "mainshock-aftershock", "background or multiplet"], loc="outside upper center", ncol=3,
               frameon=False)
    axs[-1].set_xlabel("Time (UTC)")
    fig.savefig(out / "F3_v4BM_space_time.png", dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------ cluster pages
G = {}                                  # filled before the pool forks: events, clusters, axes, coast, plate boundaries


def geometry(cid):
    """Plotting geometry of one cluster: map extent, along-segment span (km), largest-to-median distance (km)."""
    c = G["c"].loc[cid]
    m = G["e"][G["e"].cluster_id == cid]
    ax = G["axes"][c.seg]
    seg_d = G["seg_d"][c.seg]
    d = ax.d(m.lon, m.lat)
    lat0 = float(m.lat.median())
    cl = np.cos(np.radians(lat0))
    il = m.M.values.argmax()
    lon_m, lat_m = float(m.lon.median()), float(m.lat.median())
    dl = float(np.hypot((m.lon.values[il] - lon_m) * KM * cl, (m.lat.values[il] - lat_m) * KM))
    wx = max((m.lon.max() - m.lon.min()) * KM * cl * 1.3 + 6.0, 40.0)
    wy = max((m.lat.max() - m.lat.min()) * KM * 1.3 + 6.0, 40.0)
    xc, yc = 0.5 * (m.lon.max() + m.lon.min()), 0.5 * (m.lat.max() + m.lat.min())
    return dict(cluster_id=cid, seg=c.seg, n_members=int(c.n_members), n_L=int(c.n_L),
                along_span_km=float(d.max() - d.min()), seg_along_span_km=float(seg_d.max() - seg_d.min()),
                largest_to_median_km=dl, map_w_km=float(wx), map_h_km=float(wy),
                lon_min=float(xc - wx / 2 / (KM * cl)), lon_max=float(xc + wx / 2 / (KM * cl)),
                lat_min=float(yc - wy / 2 / KM), lat_max=float(yc + wy / 2 / KM), lat_ref=lat0)


def header(c):
    return (f"{c.cluster_id}   {c.t0:%Y-%m-%d %H:%M} UTC, {c.duration_days:.2f} days, n {int(c.n_members)} "
            f"({int(c.n_L)} labelled), Mmax {c.Mmax:.2f}, dM {c.dM:.2f}\n"
            f"{100 * c.frac_before:.0f} % before the largest, mean leaf depth {c.mean_leaf_depth:.1f}, "
            f"rule 1 {ab(c.type_r1)}, rule 2 {ab(c.type_r2)}   ({G.get('tag', 'v4B, private')})")


def ab(t):
    """Type name in a page header; figs_DB206 writes MA for mainshock-aftershock (defined in the index caption)."""
    return ABBR.get(t, t) if G.get("abbr") else t


def page(cid):
    c = G["c"].loc[cid]
    gm = G["geom"][cid]
    seg = c.seg
    e = G["e"]
    sg = e[(e.seg == seg) & (e["set"] == "L") & (e.cluster_id != cid)]
    m = e[e.cluster_id == cid].sort_values("M")                       # large events drawn on top
    t0 = m.t.min()
    days = (m.t - t0).dt.total_seconds().values / 86400.0
    dur = float(days.max())
    vmax = max(float(np.quantile(days, 0.95)), 1e-3)
    sat = vmax < 0.999 * dur                                          # long tail: colour saturates at the 95th pct
    norm = Normalize(0.0, vmax if sat else max(dur, 1e-3))
    Mlo = float(m.M.min())
    size = np.clip(16 + 30 * (m.M.values - Mlo), 16, 220)
    il = int(np.argmax(m.M.values))
    ax_ = G["axes"][seg]

    fig = plt.figure(figsize=(13, 8), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.4])
    a = fig.add_subplot(gs[:, 0])
    b = fig.add_subplot(gs[0, 1])
    cc = fig.add_subplot(gs[1, 1])
    fig.suptitle(header(c), fontsize=16, x=0.005, ha="left", linespacing=1.3)

    # (a) map
    for co in G["coast"]:
        a.plot(co[:, 0], co[:, 1], color=INK2, lw=0.8)
    for _, g in G["pb"].groupby("section"):
        a.plot(g.lon, g.lat, color=INK, lw=1.4)
    a.scatter(sg.lon, sg.lat, s=5, color=OTHER, lw=0, rasterized=True, zorder=2)
    sc = a.scatter(m.lon, m.lat, c=days, cmap=CMAP, norm=norm, s=size, lw=0.4, edgecolor="white", zorder=3)
    a.scatter(m.lon.values[il], m.lat.values[il], marker="*", s=480, facecolor="none", edgecolor="#d62728", lw=2.0,
              zorder=4)
    a.set_xlabel("Longitude (degrees)")
    a.set_ylabel("Latitude (degrees)")
    a.xaxis.set_major_locator(MaxNLocator(4))
    a.yaxis.set_major_locator(MaxNLocator(6))
    a.set_title(f"(a) Map, {seg}", loc="left")
    cb = fig.colorbar(sc, ax=a, location="bottom", fraction=0.05, pad=0.02, shrink=0.95, aspect=22,
                      extend="max" if sat else "neither")
    cb.ax.tick_params(labelsize=14)
    cb.set_label("Days since first event" + (f"; colour stops at\n{vmax:.1f} days (95th pct.), last member "
                                             f"{dur:.1f} days" if sat else ""), fontsize=13)

    # (b) distance along the segment against time, padded window
    pad = pd.Timedelta(days=max(0.5 * dur, 5.0))
    w0, w1 = t0 - pad, m.t.max() + pad
    sw = sg[(sg.t >= w0) & (sg.t <= w1)]
    b.scatter(sw.t, ax_.d(sw.lon, sw.lat), s=5, color=OTHER, lw=0, rasterized=True)
    dm = ax_.d(m.lon, m.lat)
    b.scatter(m.t, dm, c=days, cmap=CMAP, norm=norm, s=size * 0.7, lw=0.4, edgecolor="white", zorder=3)
    b.scatter(m.t.values[il], dm[il], marker="*", s=380, facecolor="none", edgecolor="#d62728", lw=1.8, zorder=4)
    sd = G["seg_d"][seg]
    b.set_ylim(min(sd.min(), dm.min()) - 5, max(sd.max(), dm.max()) + 5)
    b.set_xlim(w0, w1)
    loc = mdates.AutoDateLocator(minticks=3, maxticks=6)
    b.xaxis.set_major_locator(loc)
    b.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    b.set_ylabel("Distance (km)")
    b.yaxis.grid(True, color=GRID, lw=0.8)
    b.set_title(f"(b) Along the {seg} axis, cluster +- {pad.days} days", loc="left")

    # (c) magnitude against time
    cc.vlines(days, Mlo - 0.2, m.M.values, color=OTHER, lw=0.8, zorder=1)
    cc.scatter(days, m.M.values, c=days, cmap=CMAP, norm=norm, s=size * 0.7, lw=0.4, edgecolor="white", zorder=3)
    cc.scatter(days[il], m.M.values[il], marker="*", s=380, facecolor="none", edgecolor="#d62728", lw=1.8, zorder=4)
    cc.annotate(f"largest M {m.M.values[il]:.2f}", (days[il], m.M.values[il]), xytext=(14, 0),
                textcoords="offset points", fontsize=14, color="#d62728", va="center")
    span = max(dur, 1e-3)
    if dur > 10.0:
        cc.set_xscale("symlog", linthresh=1.0)
        cc.set_xlim(-0.05, 1.3 * span)
        cc.set_xlabel("Days since first event (log beyond 1 day)")
    else:
        cc.set_xlim(-0.04 * span, 1.04 * span)
        cc.set_xlabel("Days since first event")
    cc.set_ylim(Mlo - 0.2, float(m.M.max()) + 0.45)
    cc.set_ylabel("Magnitude")
    cc.yaxis.grid(True, color=GRID, lw=0.8)
    cc.set_title("(c) Magnitude, v4B M", loc="left")

    fill_map(fig, a, gm["lon_min"], gm["lon_max"], gm["lat_min"], gm["lat_max"], passes=G.get("fill_passes", 1))
    fig.savefig(G["out"] / "pages" / f"{cid}.png", dpi=DPI)
    plt.close(fig)
    return cid


# --------------------------------------------------------------------------------------------------------------- HTML
CSS = """body{font-family:Helvetica,Arial,sans-serif;font-size:19px;max-width:1320px;margin:24px auto;color:#191919;
line-height:1.45;padding:0 12px}
.priv{background:#fde8e8;border:2px solid #b00020;padding:12px 16px;font-weight:bold;font-size:21px}
img{max-width:100%;border:1px solid #e6e6e6;margin:8px 0 6px 0}
.cap{color:#333;font-size:19px;max-width:1280px;margin:0 0 30px 0}
.line{font-size:18px;margin:22px 0 2px 0}
table{border-collapse:collapse;font-size:18px}td,th{border:1px solid #ddd;padding:3px 9px;text-align:right}
th{background:#f4f4f4}h1{font-size:30px}h2{font-size:25px;border-bottom:1px solid #ccc;padding-bottom:3px}
h3{font-size:22px}summary{cursor:pointer;margin:10px 0;font-size:19px}"""


def cline(c, g, link=True):
    cid = html.escape(c.cluster_id)
    head = f'<a href="pages/{cid}.png"><b>{cid}</b></a>' if link else f"<b>{cid}</b>"
    return (f'{head}: start {c.t0:%Y-%m-%d}, {c.duration_days:.2f} days, n {int(c.n_members)} '
            f'({int(c.n_L)} labelled), Mmax {c.Mmax:.2f}, dM {c.dM:.2f}, {100 * c.frac_before:.0f} % before the '
            f'largest, mean leaf depth {c.mean_leaf_depth:.1f}, rule 1 {c.type_r1}, rule 2 {c.type_r2}; '
            f'along-segment span {g["along_span_km"]:.0f} km of {g["seg_along_span_km"]:.0f} km; largest event '
            f'{g["largest_to_median_km"]:.1f} km from the median epicentre')


def write_index(out, r1, r2, sel, paged, geom, counts, f2n, now, pv):
    p = []
    p.append(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Swarm share v4B places + v4B M: figures "
             f"(private)</title><style>{CSS}</style></head><body>")
    p.append("<p class='priv'>Private: v4B is McBrearty's (unpublished), v6.3 is unpublished; local file only; "
             "no event table</p>")
    p.append(f"<h1>Swarm share per segment with v4B places + v4B magnitudes as the primary arm</h1>"
             f"<p>Figures for checking the minimal-design labels after PI decision D-B205 (2026-12-15 13:30 PST). "
             f"These pages plot saved tables; no data changed since the first version (kept in _v1_small/). "
             f"Redrawn with larger text, index written {html.escape(now)}.</p>")
    s1 = r1.set_index(["catalog", "seg"])
    s2 = r2.set_index(["catalog", "seg"])
    pr, pr2 = s1.loc[PRIMARY], s2.loc[PRIMARY]
    seglist = ("BL Blanco transform, GR Gorda Ridge, JR Juan de Fuca Ridge, EXR Explorer Ridge, GP Gorda plate "
               "interior, MFZ Mendocino fracture zone, MTJ Mendocino triple junction, GS Gorda slab, AX Axial "
               "Seamount, MSH Mount St. Helens")
    arms = ("Arms, left to right within each segment: v4B places + v4B M (McBrearty; primary; large dark-blue dots), "
            "v4B places + v6.1 M (light-blue diamonds), v6.3 (orange squares), v6.1 (green triangles). The four arms "
            "are shown side by side, not pooled.")
    boot = ("Dot: share of the segment's labelled events that lie in clusters typed swarm. Bar: 2.5-97.5 % of 1,000 "
            "cluster-bootstrap draws (clusters and single events resampled as units, fixed seeds).")
    bl, ax = pr.loc["BL"], pr.loc["AX"]
    p.append("<h2>F1a. Swarm share per segment, rule 1</h2><img src='F1a_rule1.png'>")
    p.append(f"<p class='cap'><b>Rule 1</b> types a cluster of 5 or more events as swarm when 2 of 3 criteria hold: "
             f"the two largest magnitudes differ by less than 0.5; at least 20 % of the events come before the "
             f"largest; the mean leaf depth is at least 2 with fewer than half of the events direct offspring of the "
             f"largest. {boot} {arms} n under each segment: labelled events on the primary arm, for example BL "
             f"{int(bl.n_L):,} events (swarm share {100 * bl.share_swarm:.1f} %, {100 * bl.share_swarm_lo:.1f}-"
             f"{100 * bl.share_swarm_hi:.1f} %) and AX {int(ax.n_L):,} events ({100 * ax.share_swarm:.1f} %, "
             f"{100 * ax.share_swarm_lo:.1f}-{100 * ax.share_swarm_hi:.1f} %). Explorer Ridge on the primary arm: "
             f"{int(pr.loc['EXR'].n_L)} labelled events, swarm share {100 * pr.loc['EXR'].share_swarm:.1f} %. "
             f"Segments: {seglist}. SOV and the outgroups EXP and JP are not drawn, as in the 12-12 figure. "
             f"Source: stage A shares.csv of each arm (v4B places + v4B M written {pv['A_v4B_v4BM']['written']}, "
             f"code {pv['A_v4B_v4BM']['commit']}; v4B places + v6.1 M, v6.3 and v6.1 written "
             f"{pv['A_v4B']['written']}, code {pv['A_v4B']['commit']}).</p>")
    blr, axr = pr2.loc["BL"], pr2.loc["AX"]
    p.append("<h2>F1b. Swarm share per segment, rule 2</h2><img src='F1b_rule2.png'>")
    p.append(f"<p class='cap'><b>Rule 2</b> types a cluster of 5 or more events as swarm when its mean leaf depth "
             f"is at least 5, otherwise mainshock-aftershock. The clusters are the same as under rule 1; only the "
             f"typing differs. {boot} Arms and n as in F1a. On the primary arm: BL swarm share "
             f"{100 * blr.share_swarm:.1f} % ({100 * blr.share_swarm_lo:.1f}-{100 * blr.share_swarm_hi:.1f} %), AX "
             f"{100 * axr.share_swarm:.1f} % ({100 * axr.share_swarm_lo:.1f}-{100 * axr.share_swarm_hi:.1f} %). "
             f"Source: check 7e rows of stage B checks.csv (v4B places + v4B M: stageB_labels_v4BM, written "
             f"{pv['B_new']['written']}, code {pv['B_new']['commit']}; the other three arms: stageB_labels, written "
             f"{pv['B_old']['written']}, code {pv['B_old']['commit']}).</p>")
    p.append("<p class='cap'>Labelled events per segment (n_L) and the completeness magnitude Mc_s that sets the "
             "labelled set. Mc_s is a property of the data product, not a result.</p><table><tr><th>segment</th>")
    for a in ARMS:
        p.append(f"<th>{html.escape(a if a != 'v4B' else 'v4B-v61M')} n_L</th><th>Mc_s</th>")
    p.append("</tr>")
    for _, segs in ORDER:
        for seg in segs:
            p.append(f"<tr><td>{seg}</td>")
            for a in ARMS:
                if (a, seg) in s1.index:
                    r = s1.loc[(a, seg)]
                    p.append(f"<td>{int(r.n_L):,}</td><td>{r.Mc_s:.2f}</td>")
                else:
                    p.append("<td>-</td><td>-</td>")
            p.append("</tr>")
    p.append("</table>")
    p.append("<h2>F2. Label map, v4B places + v4B M</h2><img src='F2_v4BM_label_map.png'>")
    p.append(f"<p class='cap'>Labelled events of the primary arm coloured by their rule 1 label: swarm "
             f"{f2n['swarm']:,} events, mainshock-aftershock {f2n['mainshock-aftershock']:,} events, background or "
             f"multiplet {f2n['other']:,} events. Black lines: adopted plate boundaries v2. Grey line: coastline "
             f"(GMT intermediate). Bold codes: segments as in F1. Labels and labelled set from stage A "
             f"events_labels.parquet; epicentres joined on event ID to the v4B places + v4B M runner input.</p>")
    p.append("<h2>F3. Distance along the segment against time</h2><img src='F3_v4BM_space_time.png'>")
    p.append("<p class='cap'>Distance (km) along each segment's main axis against time for two hot segments (BL, GR) "
             "and two cold ones (MTJ, GS), primary arm, rule 1 labels, labelled events only. The axis is the "
             "principal direction of the segment's labelled epicentres, measured from their centroid; east or north "
             "is positive. Colours as in F2. The swarm share and its 2.5-97.5 % range in each panel title are read "
             "from stage A shares.csv.</p>")
    p.append("<h2>Cluster pages</h2>")
    p.append(f"<p class='cap'>{counts['n_sel']} clusters of the primary arm are typed swarm under rule 1 or rule 2 "
             f"in the nine segments BL, GR, JR, EXR, GP, MFZ, MTJ, GS and AX ({counts['n_r1']} under rule 1, "
             f"{counts['n_r2']} under rule 2, {counts['n_both']} under both). That is more than {MAX_PAGES}, so each "
             f"cluster with at least {N_MIN_PAGE} members has a page ({counts['n_pages']} pages); the other "
             f"{counts['n_listed']} are listed with their numbers only. Pages are in time order within a segment. "
             f"<b>Header</b>: cluster id, first event (UTC), duration, n (labelled events in brackets), largest "
             f"magnitude Mmax, gap dM between the two largest magnitudes, share of members before the largest, mean "
             f"leaf depth, type under rule 1 and rule 2. <b>(a)</b> Map: members coloured by days since the first "
             f"event, marker size growing with magnitude; the segment's other labelled events grey; red star the "
             f"largest event; black lines plate boundaries v2; grey line coastline; box at least 40 km across. When "
             f"the last members trail far behind, the colour scale stops at the 95th percentile of member times "
             f"(arrow on the colour bar) so the main burst stays visible. <b>(b)</b> Distance along the segment axis "
             f"(as in F3) against time; window: the cluster padded by half its duration or 5 days, whichever is "
             f"longer; y axis: the whole segment. <b>(c)</b> Magnitude (v4B M) against days since the first event, "
             f"cluster members only; for clusters longer than 10 days the time axis is linear to 1 day and "
             f"logarithmic beyond. Spans and distances on each line are plotting geometry from cluster_pages.csv "
             f"(km).</p>")
    p.append("<ul>" + "".join(f"<li><a href='#{s}'>{sname(s)} ({s})</a>: {counts['per_seg'][s]['pages']} pages, "
                              f"{counts['per_seg'][s]['listed']} listed</li>" for s in PAGE_SEGS) + "</ul>")
    for s in PAGE_SEGS:
        q = sel[sel.seg == s].sort_values("t0")
        p.append(f"<h3 id='{s}'>{sname(s)} ({s}): {counts['per_seg'][s]['pages']} pages, "
                 f"{counts['per_seg'][s]['listed']} listed</h3>")
        if q.empty:
            p.append("<p>No cluster typed swarm under either rule.</p>")
            continue
        for _, c in q[q.cluster_id.isin(paged)].iterrows():
            p.append(f"<p class='line'>{cline(c, geom[c.cluster_id])}</p>"
                     f"<img loading='lazy' src='pages/{html.escape(c.cluster_id)}.png'>")
        rest = q[~q.cluster_id.isin(paged)]
        if len(rest):
            p.append(f"<details><summary>{len(rest)} clusters with fewer than {N_MIN_PAGE} members "
                     f"(numbers only)</summary>")
            for _, c in rest.iterrows():
                p.append(f"<p class='line'>{cline(c, geom[c.cluster_id], link=False)}</p>")
            p.append("</details>")
    p.append("<h2>Reproduce</h2><p class='line'>export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/"
             "default/lib; cd /home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven; nice -n 15 /home/mdenolle/"
             "cascadia_obs_ensemble/.pixi/envs/default/bin/python min_figs.py --nproc 4</p></body></html>")
    (out / "index.html").write_text("\n".join(p))


# ------------------------------------------------------------------------------------------------------ D-B206 set
# --set db206: labels with each segment's own threshold and a 10 km link cut (D-B206, 2026-12-15 14:32), four arms.
# Plots saved tables of minimal/DB206/ only; the "before" state is stage A (pooled threshold, no cut).
DB = MIN / "DB206"
OUT_DB = MIN / "figs_DB206"
SHUF_C = "#8a8a8a"
STATES = {"before": ("before: pooled threshold, no cut", "#56b4e9", "s", 10.0, 2.6),
          "pool_cut10": ("pool_cut10: pooled threshold, 10 km cut", "#e69f00", "D", 10.0, 2.6),
          "seg_cut10": ("seg_cut10: own threshold, 10 km cut (D-B206)", "#0d2a6b", "o", 14.0, 5.0)}
PIECE_C = ["#4477aa", "#ee6677", "#228833", "#ccbb44", "#66ccee", "#aa3377"]   # Tol bright, colour-blind safe
OTHER_PIECE, SINGLE_C, BACK_C = "#555555", "#a8a8a8", "#e3e3e3"
ABBR = {"mainshock-aftershock": "MA", "swarm": "swarm", "multiplet": "multiplet"}


def share_axes(ax, x0, top):
    ax.set_xlim(-0.6, x0 - 0.4)
    ytop = 10 * np.ceil(top / 10.0)
    ax.set_ylim(-2, ytop * 1.14 + 2)
    ax.set_yticks(np.arange(0, ytop + 1, 20 if ytop > 60 else 10))
    ax.yaxis.grid(True, color=GRID, lw=1.0)
    ax.set_axisbelow(True)
    return ytop


def fig_share_db206(sh, rule, out, fname):
    """seg_cut10, one rule: four arms side by side (not pooled), bootstrap bars, grey tick = shuffled level."""
    t = sh[(sh.variant == "seg_cut10") & (sh.rule == rule)]
    p0 = t[t.arm == PRIMARY].set_index("seg")
    fig, ax = plt.subplots(figsize=(13, 6.5), layout="constrained")
    shown, top, x0, ticks, labels, heads = [], 0.0, 0, [], [], []
    for g, segs in ORDER:
        start = x0
        for seg in segs:
            for k, (arm, (lab, col, mk, ms, lw)) in enumerate(ARMS.items()):
                r = t[(t.arm == arm) & (t.seg == seg)]
                if r.empty:
                    continue
                r = r.iloc[0]
                xx = x0 + (k - 1.5) * 0.2
                v, lo, hi = 100 * r.swarm, 100 * r.swarm_lo, 100 * r.swarm_hi
                ax.plot([xx, xx], [lo, hi], color=col, lw=lw, solid_capstyle="round",
                        alpha=1.0 if arm == PRIMARY else 0.85, zorder=3 if arm == PRIMARY else 2)
                ax.plot(xx, v, mk, color=col, ms=ms, mec="white", mew=1.2, ls="", label=lab if x0 == 0 else None,
                        zorder=4 if arm == PRIMARY else 3)
                top = max(top, hi)
                if pd.notna(r.shuf_swarm_median):
                    ax.plot(xx, 100 * r.shuf_swarm_median, marker="_", ms=20, mew=3.0, color=SHUF_C, ls="",
                            zorder=5, label="shuffled level" if (x0 == 0 and k == 0) else None)
                    top = max(top, 100 * r.shuf_swarm_median)
                if arm == PRIMARY:
                    shown.append(dict(rule=rule, seg=seg, swarm=float(r.swarm), lo=float(r.swarm_lo),
                                      hi=float(r.swarm_hi), n_L=int(r.n_L)))
            pr = p0.loc[seg]
            ticks.append(x0)
            labels.append(f"{SHORT[seg]}\nn {int(pr.n_L):,}" + ("\nunstable" if bool(pr.flag_unstable) else ""))
            x0 += 1
        heads.append(((start + x0 - 1) / 2, GROUP[g]))
        if g != ORDER[-1][0]:
            ax.axvline(x0 - 0.5, color=GRID, lw=1.5)
    ytop = share_axes(ax, x0, top)
    for xh, txt in heads:
        ax.text(xh, ytop * 1.04, txt, ha="center", va="bottom", color=INK, fontsize=16, weight="bold")
    ax.set_xticks(ticks, labels, fontsize=14)
    ax.set_ylabel("Swarm share (%)")
    ax.set_title(f"Rule {rule}, D-B206 labels (own threshold, 10 km cut): swarm share per segment", loc="left")
    fig.legend(loc="outside upper center", ncol=3, frameon=False, handlelength=1.2, columnspacing=1.6)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    return shown


def fig_states_db206(sh, out, fname):
    """v4B_v4BM, rule 1: before, pool_cut10 and seg_cut10 side by side per segment."""
    t = sh[(sh.arm == PRIMARY) & (sh.rule == 1)]
    p0 = t[t.variant == "seg_cut10"].set_index("seg")
    fig, ax = plt.subplots(figsize=(13, 6.5), layout="constrained")
    shown, top, x0, ticks, labels, heads = [], 0.0, 0, [], [], []
    for g, segs in ORDER:
        start = x0
        for seg in segs:
            for k, (st, (lab, col, mk, ms, lw)) in enumerate(STATES.items()):
                r = t[(t.variant == st) & (t.seg == seg)]
                if r.empty:
                    continue
                r = r.iloc[0]
                xx = x0 + (k - 1) * 0.25
                v, lo, hi = 100 * r.swarm, 100 * r.swarm_lo, 100 * r.swarm_hi
                ax.plot([xx, xx], [lo, hi], color=col, lw=lw, solid_capstyle="round", zorder=3)
                ax.plot(xx, v, mk, color=col, ms=ms, mec="white", mew=1.2, ls="", label=lab if x0 == 0 else None,
                        zorder=4)
                top = max(top, hi)
                if pd.notna(r.shuf_swarm_median):
                    ax.plot(xx, 100 * r.shuf_swarm_median, marker="_", ms=20, mew=3.0, color=SHUF_C, ls="",
                            zorder=5, label="shuffled level" if (x0 == 0 and k == 0) else None)
                    top = max(top, 100 * r.shuf_swarm_median)
                shown.append(dict(state=st, seg=seg, swarm=float(r.swarm), lo=float(r.swarm_lo),
                                  hi=float(r.swarm_hi)))
            pr = p0.loc[seg]
            ticks.append(x0)
            labels.append(f"{SHORT[seg]}\nn {int(pr.n_L):,}" + ("\nunstable" if bool(pr.flag_unstable) else ""))
            x0 += 1
        heads.append(((start + x0 - 1) / 2, GROUP[g]))
        if g != ORDER[-1][0]:
            ax.axvline(x0 - 0.5, color=GRID, lw=1.5)
    ytop = share_axes(ax, x0, top)
    for xh, txt in heads:
        ax.text(xh, ytop * 1.04, txt, ha="center", va="bottom", color=INK, fontsize=16, weight="bold")
    ax.set_xticks(ticks, labels, fontsize=14)
    ax.set_ylabel("Swarm share (%)")
    ax.set_title("Rule 1, v4B places + v4B M: threshold and cut read apart", loc="left")
    fig.legend(loc="outside upper center", ncol=2, frameon=False, handlelength=1.2, columnspacing=1.6)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    return shown


def ba_page(out, fname, title, eb, ea, cid_before, seg, star_id, t_before, t_after, axis, star_label):
    """Before/after canvas: the before cluster (stage A) against its pieces after seg_cut10. Maps share one extent;
    below, distance along the segment axis against days since the cluster's first event. Titles are given."""
    m = eb[eb.cluster_id == cid_before][["ID", "lon", "lat", "t", "M"]].copy()
    piece = ea.set_index("ID").cluster_id
    m["piece"] = m.ID.map(piece)
    cnt = m.piece.dropna().value_counts()                                       # pieces, largest first
    col = {pid: PIECE_C[i] for i, pid in enumerate(cnt.index[:len(PIECE_C)])}
    sg = eb[(eb.seg == seg) & (eb["set"] == "L") & (eb.cluster_id != cid_before)]
    t0 = m.t.min()
    m["days"] = (m.t - t0).dt.total_seconds() / 86400.0
    m["d"] = axis.d(m.lon, m.lat)
    m = m.sort_values("M")
    Mlo = float(m.M.min())
    size = np.clip(16 + 30 * (m.M.values - Mlo), 16, 220)
    st = m[m.ID == star_id]

    fig = plt.figure(figsize=(13, 10), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.75, 1.0])
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1], sharex=a1, sharey=a1)
    b1 = fig.add_subplot(gs[1, 0])
    b2 = fig.add_subplot(gs[1, 1], sharex=b1, sharey=b1)
    fig.suptitle(title, fontsize=17, x=0.005, ha="left")
    for ax in (a1, a2):
        for co in G["coast"]:
            ax.plot(co[:, 0], co[:, 1], color=INK2, lw=0.8)
        for _, g in G["pb"].groupby("section"):
            ax.plot(g.lon, g.lat, color=INK, lw=1.4)
        ax.scatter(sg.lon, sg.lat, s=5, color=BACK_C, lw=0, rasterized=True, zorder=1)
        ax.set_xlabel("Longitude (degrees)")
        ax.xaxis.set_major_locator(MaxNLocator(4))
    a1.set_ylabel("Latitude (degrees)")
    a1.scatter(m.lon, m.lat, s=size, color=STATES["seg_cut10"][1], lw=0.4, edgecolor="white", zorder=3)
    b1.scatter(m.days, m.d, s=size * 0.6, color=STATES["seg_cut10"][1], lw=0.4, edgecolor="white", zorder=3)
    sgl = m[m.piece.isna()]
    oth = m[m.piece.notna() & ~m.piece.isin(list(col))]
    for ax, xs, ys, k in ((a2, "lon", "lat", 1.0), (b2, "days", "d", 0.6)):
        ax.scatter(sgl[xs], sgl[ys], s=size[m.piece.isna().values] * k, color=SINGLE_C, lw=0.4, edgecolor="white",
                   zorder=2, label=f"singles ({len(sgl)})" if ax is a2 else None)
        ax.scatter(oth[xs], oth[ys], s=size[(m.piece.notna() & ~m.piece.isin(list(col))).values] * k,
                   color=OTHER_PIECE, lw=0.4, edgecolor="white", zorder=3,
                   label=f"{len(cnt) - len(col)} other pieces" if ax is a2 else None)
        for pid in reversed(list(col)):
            q = m[m.piece == pid]
            cr = G["c_after"].loc[pid]
            ax.scatter(q[xs], q[ys], s=size[(m.piece == pid).values] * k, color=col[pid], lw=0.4, edgecolor="white",
                       zorder=4, label=(f"{pid}: n {int(cr.n_members)}, {ABBR[cr.type_r1]} / {ABBR[cr.type_r2]}"
                                        if ax is a2 else None))
    for ax, xs, ys, s in ((a1, "lon", "lat", 480), (a2, "lon", "lat", 480), (b1, "days", "d", 380),
                          (b2, "days", "d", 380)):
        ax.scatter(st[xs], st[ys], marker="*", s=s, facecolor="none", edgecolor="#d62728", lw=2.0, zorder=6)
    h, lab = a2.get_legend_handles_labels()
    h.append(plt.Line2D([], [], ls="", marker="*", ms=16, mfc="none", mec="#d62728", mew=2.0))
    lab.append(star_label)
    fig.legend(h[::-1], lab[::-1], loc="outside lower center", ncol=3, frameon=False, markerscale=1.0,
               title="After seg_cut10: pieces with n and type under rule 1 / rule 2 (MA = mainshock-aftershock)")
    a1.set_title(t_before, loc="left", fontsize=16)
    a2.set_title(t_after, loc="left", fontsize=16)
    dur = float(m.days.max())
    for ax in (b1, b2):
        if dur > 10.0:
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_xlabel("Days since first event (log beyond 1 day)")
        else:
            ax.set_xlabel("Days since first event")
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    b1.set_ylabel(f"Distance along\n{seg} axis (km)")
    lon0, lon1, lat0, lat1 = m.lon.min(), m.lon.max(), m.lat.min(), m.lat.max()
    cl = np.cos(np.radians(0.5 * (lat0 + lat1)))
    padx = max(0.15 * (lon1 - lon0), 3.0 / (KM * cl))
    pady = max(0.15 * (lat1 - lat0), 3.0 / KM)
    lon0, lon1, lat0, lat1 = lon0 - padx, lon1 + padx, lat0 - pady, lat1 + pady
    if (lon1 - lon0) * KM * cl < 40:
        xc = 0.5 * (lon0 + lon1)
        lon0, lon1 = xc - 20 / (KM * cl), xc + 20 / (KM * cl)
    if (lat1 - lat0) * KM < 40:
        yc = 0.5 * (lat0 + lat1)
        lat0, lat1 = yc - 20 / KM, yc + 20 / KM
    fill_map(fig, a1, lon0, lon1, lat0, lat1, passes=2)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    return dict(n_members=len(m), n_pieces=len(cnt), n_singles=int(m.piece.isna().sum()),
                largest_piece=str(cnt.index[0]), piece_types={k: (G["c_after"].loc[k].type_r1,
                                                                   G["c_after"].loc[k].type_r2) for k in cnt.index})


def run_meta_times():
    out = {}
    for a in ARMS:
        for v in ["seg_cut10", "pool_cut10"]:
            m = json.loads((DB / a / v / "run_meta.json").read_text())
            out[f"{a}/{v}"] = dict(written=str(m.get("written", "?")), commit=str(m.get("code_commit", "?"))[:8])
        m = json.loads((A / a / "run_meta.json").read_text())
        out[f"{a}/before"] = dict(written=str(m.get("written", "?")), commit=str(m.get("code_commit", "?"))[:8])
    m = json.loads((DB / "db206_meta.json").read_text())
    out["db206_meta"] = dict(written=str(m.get("written", "?")), commit=str(m.get("code_commit", "?"))[:8])
    return out


def cline_db(c, x, link=True):
    cid = html.escape(c.cluster_id)
    head = f'<a href="pages/{cid}.png"><b>{cid}</b></a>' if link else f"<b>{cid}</b>"
    ext = (f"; r90 {x.r90_km:.1f} km, span {x.span_km:.1f} km" if x is not None else "")
    return (f'{head}: start {c.t0:%Y-%m-%d}, {c.duration_days:.2f} days, n {int(c.n_members)} '
            f'({int(c.n_L)} labelled), Mmax {c.Mmax:.2f}, dM {c.dM:.2f}, {100 * c.frac_before:.0f} % before the '
            f'largest, mean leaf depth {c.mean_leaf_depth:.1f}, rule 1 {c.type_r1}, rule 2 {c.type_r2}{ext}')


def write_index_db206(out, sh, sel, paged, ext, counts, now, pv, ba):
    p = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Swarm share, D-B206 labels: figures (private)"
         f"</title><style>{CSS}</style></head><body>",
         "<p class='priv'>Private: v4B is McBrearty's (unpublished), v6.3 is unpublished; local file only; "
         "no event table</p>",
         f"<h1>Swarm share per segment with the D-B206 labels: each segment's own threshold and a 10 km link cut</h1>"
         f"<p>PI decision D-B206 (2026-12-15 14:32 PST). Four arms: v4B places + v4B M (McBrearty; primary), v4B "
         f"places + v6.1 M, v6.3, v6.1. These pages plot saved tables of minimal/DB206/ (written "
         f"{pv['db206_meta']['written']}, code {pv['db206_meta']['commit']}); the before state is stage A. "
         f"Index written {html.escape(now)}.</p>"]
    lab_def = ("<b>Labels.</b> Nearest-neighbour links (Zaliapin and Ben-Zion; epicentral, df 1.6, b 1.0, rmin 0.5 "
               "km) within each segment. <b>Threshold</b>: seg_cut10 uses each segment's own 2-Gaussian split of its "
               "log10 eta; pool_cut10 and the before state use the pooled split of stage A. <b>Cut</b>: a "
               "parent-child link longer than 10 km (epicentral) is removed before the clusters are formed; a child "
               "whose link is cut roots its own cluster with the links below it, or becomes a single if nothing "
               "links to it. Nothing is moved or dropped. <b>Rule 1</b> types a cluster of 5 or more events as swarm "
               "when 2 of 3 criteria hold: the two largest magnitudes differ by less than 0.5; at least 20 % of the "
               "events come before the largest; the mean leaf depth is at least 2 with fewer than half of the events "
               "direct offspring of the largest. <b>Rule 2</b>: swarm when the mean leaf depth is at least 5, "
               "otherwise mainshock-aftershock (same clusters; only the typing differs). Clusters of 2-4 events are "
               "multiplets.")
    bs_def = ("<b>Dot</b>: share of the segment's labelled events in clusters typed swarm. <b>Bar</b>: 2.5-97.5 % of "
              "1,000 cluster-bootstrap draws (clusters and single events resampled as units). <b>Grey tick</b>: "
              "median swarm share of 20 catalogs with times shuffled within each segment and epoch, run through the "
              "same threshold and cut (a reference level; places and magnitudes kept). Segments with fewer than 100 "
              "labelled events are marked unstable.")
    t = sh[(sh.variant == "seg_cut10")]
    p1 = t[(t.arm == PRIMARY) & (t.rule == 1)].set_index("seg")
    p2 = t[(t.arm == PRIMARY) & (t.rule == 2)].set_index("seg")
    seglist = ("BL Blanco transform, GR Gorda Ridge, JR Juan de Fuca Ridge, EXR Explorer Ridge, GP Gorda plate "
               "interior, MFZ Mendocino fracture zone, MTJ Mendocino triple junction, GS Gorda slab, AX Axial "
               "Seamount, MSH Mount St. Helens")
    unst = sh[(sh.variant == "seg_cut10") & (sh.rule == 1) & sh.flag_unstable.astype(bool)]
    ulist = "; ".join(f"{r.arm} {r.seg} (n {int(r.n_L)})" for r in unst.itertuples())
    src = (f"Source: minimal/DB206/shares_DB206.csv (md5 {md5(DB / 'shares_DB206.csv')[:8]}); seg_cut10 runs written "
           f"{pv[PRIMARY + '/seg_cut10']['written']} (v4B places + v4B M) and {pv['v6.1/seg_cut10']['written']} "
           f"(v6.1), code {pv[PRIMARY + '/seg_cut10']['commit']}.")
    bl1, ax1, bl2 = p1.loc["BL"], p1.loc["AX"], p2.loc["BL"]
    p.append("<h2>F1a. Swarm share per segment, rule 1, D-B206 labels</h2><img src='F1a_rule1_DB206.png'>")
    p.append(f"<p class='cap'>{bs_def} Arms, left to right within each segment: v4B places + v4B M (primary, large "
             f"dark-blue dots), v4B places + v6.1 M (light-blue diamonds), v6.3 (orange squares), v6.1 (green "
             f"triangles); side by side, not pooled. n under each segment: labelled events on the primary arm. "
             f"Primary arm, for example: BL {int(bl1.n_L):,} events, swarm share {100 * bl1.swarm:.1f} % "
             f"({100 * bl1.swarm_lo:.1f}-{100 * bl1.swarm_hi:.1f} %), shuffled level {100 * bl1.shuf_swarm_median:.1f} "
             f"%; AX {int(ax1.n_L):,} events, {100 * ax1.swarm:.1f} % ({100 * ax1.swarm_lo:.1f}-"
             f"{100 * ax1.swarm_hi:.1f} %), shuffled level {100 * ax1.shuf_swarm_median:.1f} %. Unstable (n_L below "
             f"100): {ulist}. SOV and the outgroups EXP and JP are not drawn, as in the earlier figures; their rows "
             f"are in shares_DB206.csv. Segments: {seglist}. {src}</p>")
    p.append(f"<p class='cap'>{lab_def}</p>")
    p.append("<h2>F1b. Swarm share per segment, rule 2, D-B206 labels</h2><img src='F1b_rule2_DB206.png'>")
    p.append(f"<p class='cap'>Rule 2 typing of the same clusters. {bs_def} Arms and n as in F1a. Primary arm BL: "
             f"{100 * bl2.swarm:.1f} % ({100 * bl2.swarm_lo:.1f}-{100 * bl2.swarm_hi:.1f} %), shuffled level "
             f"{100 * bl2.shuf_swarm_median:.1f} %. {src}</p>")
    b0 = sh[(sh.arm == PRIMARY) & (sh.rule == 1) & (sh.variant == "before")].set_index("seg")
    pc = sh[(sh.arm == PRIMARY) & (sh.rule == 1) & (sh.variant == "pool_cut10")].set_index("seg")
    p.append("<h2>F1c. Threshold and cut read apart, v4B places + v4B M, rule 1</h2><img src='F1c_states_DB206.png'>")
    p.append(f"<p class='cap'>Three states per segment, left to right: before (stage A: pooled threshold, no cut; "
             f"light-blue squares), pool_cut10 (pooled threshold with the 10 km cut; orange diamonds), seg_cut10 "
             f"(each segment's own threshold with the 10 km cut, D-B206; large dark-blue dots). Going from before to "
             f"pool_cut10 shows the cut alone; from pool_cut10 to seg_cut10, the threshold alone. Bars and grey "
             f"ticks as in F1a. BL: {100 * b0.loc['BL'].swarm:.1f} %, {100 * pc.loc['BL'].swarm:.1f} %, "
             f"{100 * p1.loc['BL'].swarm:.1f} %; AX: {100 * b0.loc['AX'].swarm:.1f} %, {100 * pc.loc['AX'].swarm:.1f} "
             f"%, {100 * p1.loc['AX'].swarm:.1f} %. Before state: stage A shares (written "
             f"{pv[PRIMARY + '/before']['written']}, code {pv[PRIMARY + '/before']['commit']}); pool_cut10 written "
             f"{pv[PRIMARY + '/pool_cut10']['written']}. {src}</p>")
    for key, cap in ba:
        p.append(f"<h2>{html.escape(cap[0])}</h2><img src='{key}'>")
        p.append(f"<p class='cap'>{cap[1]}</p>")
    p.append("<h2>Cluster pages, D-B206 labels (seg_cut10), v4B places + v4B M</h2>")
    p.append(f"<p class='cap'>{counts['n_sel']} seg_cut10 clusters of the primary arm are typed swarm under rule 1 "
             f"or rule 2 in the nine segments BL, GR, JR, EXR, GP, MFZ, MTJ, GS and AX ({counts['n_r1']} under rule 1, "
             f"{counts['n_r2']} under rule 2, {counts['n_both']} under both). Each with at least {N_MIN_PAGE} members "
             f"has a page ({counts['n_pages']} pages); the other {counts['n_listed']} are listed with their numbers "
             f"only. Pages are in time order within a segment. Page layout as in figs_v4BM: (a) map, members "
             f"coloured by days since the first event (scale stops at the 95th percentile of member times when the "
             f"last members trail far behind), segment's other labelled events grey, red star the largest event, "
             f"MA in the header = mainshock-aftershock, "
             f"plate boundaries v2 black, coastline grey, box at least 40 km; (b) distance along the segment axis "
             f"against time, window padded by half the duration or 5 days; (c) magnitude (v4B M) against days since "
             f"the first event, logarithmic beyond 1 day for clusters longer than 10 days. r90 (90th percentile of "
             f"member distances from the median epicentre) and span (largest member-to-member distance) come from "
             f"DB206/extents_clusters.csv, which covers clusters with at least 10 labelled events.</p>")
    p.append("<ul>" + "".join(f"<li><a href='#{s}'>{sname(s)} ({s})</a>: {counts['per_seg'][s]['pages']} pages, "
                              f"{counts['per_seg'][s]['listed']} listed</li>" for s in PAGE_SEGS) + "</ul>")
    for s in PAGE_SEGS:
        q = sel[sel.seg == s].sort_values("t0")
        p.append(f"<h3 id='{s}'>{sname(s)} ({s}): {counts['per_seg'][s]['pages']} pages, "
                 f"{counts['per_seg'][s]['listed']} listed</h3>")
        if q.empty:
            p.append("<p>No cluster typed swarm under either rule.</p>")
            continue
        for _, c in q[q.cluster_id.isin(paged)].iterrows():
            x = ext.loc[c.cluster_id] if c.cluster_id in ext.index else None
            p.append(f"<p class='line'>{cline_db(c, x)}</p><img loading='lazy' src='pages/"
                     f"{html.escape(c.cluster_id)}.png'>")
        rest = q[~q.cluster_id.isin(paged)]
        if len(rest):
            p.append(f"<details><summary>{len(rest)} clusters with fewer than {N_MIN_PAGE} members "
                     f"(numbers only)</summary>")
            for _, c in rest.iterrows():
                x = ext.loc[c.cluster_id] if c.cluster_id in ext.index else None
                p.append(f"<p class='line'>{cline_db(c, x, link=False)}</p>")
            p.append("</details>")
    p.append("<h2>Reproduce</h2><p class='line'>export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/"
             "default/lib; cd /home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven; nice -n 15 /home/mdenolle/"
             "cascadia_obs_ensemble/.pixi/envs/default/bin/python min_figs.py --set db206 --nproc 4</p></body></html>")
    (out / "index.html").write_text("\n".join(p))


def main_db206(a):
    out = Path(a.out) if a.out else OUT_DB
    (out / "pages").mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M %Z"], capture_output=True, text=True).stdout.strip()
    sh = pd.read_csv(DB / "shares_DB206.csv")
    nam = pd.read_csv(DB / "named_clusters.csv")
    kn = pd.read_csv(DB / "known_answers.csv")
    exc = pd.read_csv(DB / "extents_clusters.csv")
    tch = pd.read_csv(DB / "type_changes.csv")
    dA = DB / PRIMARY / "seg_cut10"
    e = load_events(PRIMARY, dA)
    eb = load_events(PRIMARY)
    c = load_clusters(PRIMARY, dA)
    coast = read_coast()
    pb = pd.read_csv(AXES)
    L = e[e["set"] == "L"]
    axes = {s: SegAxis(L[L.seg == s]) for s in PAGE_SEGS}
    seg_d = {s: axes[s].d(L[L.seg == s].lon, L[L.seg == s].lat) for s in axes}
    sel = c[c.seg.isin(PAGE_SEGS) & ((c.type_r1 == "swarm") | (c.type_r2 == "swarm"))].copy()
    paged = set(sel.cluster_id[sel.n_members >= N_MIN_PAGE])
    G.update(e=e, c=c.set_index("cluster_id", drop=False), c_after=c.set_index("cluster_id", drop=False), axes=axes,
             seg_d=seg_d, coast=coast, pb=pb, out=out, tag="seg_cut10, private", abbr=True, fill_passes=2)
    geom = {cid: geometry(cid) for cid in sorted(paged)}
    G["geom"] = geom
    todo = sorted(paged) if not a.only else a.only.split(",")
    shown, shown_c, ba = [], [], []
    pv = run_meta_times()
    ba_out = {}
    if not a.only:
        shown = (fig_share_db206(sh, 1, out, "F1a_rule1_DB206.png") + fig_share_db206(sh, 2, out, "F1b_rule2_DB206.png"))
        shown_c = fig_states_db206(sh, out, "F1c_states_DB206.png")
        # BL-694 (BL 2015-06-01) before against seg_cut10
        r = nam[(nam.arm == PRIMARY) & (nam.name == "BL 2015-06-01") & (nam.variant == "seg_cut10")].iloc[0]
        star = int(eb[eb.cluster_id == r.before_cluster_id].sort_values("M").ID.iloc[-1])
        tb = (f"Before: {r.before_cluster_id}, n {int(r.before_n_members)}, span {r.before_span_km:.1f} km\n"
              f"rule 1 {ABBR[r.before_type1]}, rule 2 {ABBR[r.before_type2]}")
        ta = (f"After: largest piece {r.after_cluster_id}, n {int(r.after_n_members)}\n"
              f"span {r.after_span_km:.1f} km, rule 1 {ABBR[r.after_type1]}, rule 2 {ABBR[r.after_type2]}")
        ba_out["BL-694"] = ba_page(out, "BA_BL-694.png", f"{r.before_cluster_id} (Blanco, 2015-06-01), v4B places + "
                                   f"v4B M: before and after D-B206 (seg_cut10)",
                                   eb, e, r.before_cluster_id, "BL", star, tb, ta, axes["BL"],
                                   "largest event (M %.2f)" % r.before_Mmax)
        ba.append(("BA_BL-694.png", (
            f"Before and after: {r.before_cluster_id}, the Blanco 2015-06-01 sequence",
            f"Left: the stage A cluster {r.before_cluster_id} (pooled threshold, no cut), {int(r.before_n_members)} "
            f"events, span {r.before_span_km:.1f} km (largest member-to-member distance), r90 "
            f"{r.before_r90_km:.1f} km, rule 1 {r.before_type1}, rule 2 {r.before_type2}. Right: the same events "
            f"after seg_cut10, coloured by the cluster that holds them: {int(r.n_pieces)} pieces and "
            f"{int(r.n_singles)} singles (grey). The largest piece {r.after_cluster_id} holds "
            f"{100 * r.share_in_largest_piece:.1f} % of the events: n {int(r.after_n_members)}, span "
            f"{r.after_span_km:.1f} km, {r.after_duration_days:.1f} days, dM {r.after_dM:.2f}, rule 1 "
            f"{r.after_type1}, rule 2 {r.after_type2}. The six largest pieces have their own colour; the legend "
            f"gives each piece's n and type (rule 1 / rule 2, MA = mainshock-aftershock) from the seg_cut10 "
            f"clusters.csv. Red star: the largest event. Bottom: distance along the Blanco axis against days since "
            f"the cluster's first event. Grey background: the segment's other labelled events. Numbers in the "
            f"titles from DB206/named_clusters.csv.")))
        # Gorda 2014-03-10 Mw 6.8: the mainshock's cluster before against seg_cut10
        kb = kn[(kn.arm == PRIMARY) & (kn.variant == "before") & kn.case.str.startswith("GP 2014")].iloc[0]
        ka = kn[(kn.arm == PRIMARY) & (kn.variant == "seg_cut10") & kn.case.str.startswith("GP 2014")].iloc[0]
        tc = tch[(tch.arm == PRIMARY) & (tch.cluster_before == kb.ms_cluster_cluster_id)].iloc[0]
        xg = exc[(exc.arm == PRIMARY) & (exc.variant == "seg_cut10") & (exc.cluster_id == tc.cluster_after)].iloc[0]
        tb = (f"Before: {kb.ms_cluster_cluster_id}, n {int(kb.ms_cluster_n_members)}, span "
              f"{kb.ms_cluster_span_km:.1f} km\nrule 1 {ABBR[kb.ms_cluster_type1]}, rule 2 {ABBR[kb.ms_cluster_type2]}")
        ta = (f"After: mainshock in {ka.ms_cluster_cluster_id}, n {int(ka.ms_cluster_n_members)}\n"
              f"span {ka.ms_cluster_span_km:.1f} km, rule 1 {ABBR[ka.ms_cluster_type1]}, "
              f"rule 2 {ABBR[ka.ms_cluster_type2]}")
        ba_out["GP-2014"] = ba_page(out, "BA_Gorda2014.png", f"Gorda 2014-03-10 sequence ({kb.ms_cluster_cluster_id}), "
                                    f"v4B places + v4B M: before and after D-B206 (seg_cut10)",
                                    eb, e, kb.ms_cluster_cluster_id, "GP", int(kb.mainshock_ID), tb, ta, axes["GP"],
                                    "mainshock 2014-03-10 (M %.2f)" % kb.mainshock_M)
        ba.append(("BA_Gorda2014.png", (
            f"Before and after: the Gorda 2014-03-10 sequence ({kb.ms_cluster_cluster_id})",
            f"Left: the stage A cluster that holds the 2014-03-10 mainshock (M {kb.mainshock_M:.2f} in v4B M), "
            f"{kb.ms_cluster_cluster_id}: n {int(kb.ms_cluster_n_members)}, span {kb.ms_cluster_span_km:.1f} km, "
            f"{kb.ms_cluster_duration_days:.1f} days, rule 1 {kb.ms_cluster_type1}, rule 2 {kb.ms_cluster_type2}. "
            f"Right: the same events after seg_cut10: {int(tc.n_pieces_after)} pieces and "
            f"{int(tc.n_singles_after)} singles (grey). The mainshock (red star) is in {ka.ms_cluster_cluster_id}: "
            f"n {int(ka.ms_cluster_n_members)}, span {ka.ms_cluster_span_km:.1f} km, rule 1 {ka.ms_cluster_type1}, "
            f"rule 2 {ka.ms_cluster_type2}. The largest piece is {tc.cluster_after} (n {int(tc.n_after)}, span "
            f"{xg.span_km:.1f} km, Mmax {tc.Mmax_after:.2f}, rule 1 {tc.type1_after}, rule 2 {tc.type2_after}). "
            f"In the 30-day, 50-km zone around the mainshock ({int(kb.n_zone_L)} labelled events), the groups "
            f"(clusters + singles) go from {int(kb.n_zone_groups)} to {int(ka.n_zone_groups)}, and the share of the "
            f"zone in the mainshock's cluster from {100 * kb.share_zone_in_mainshock_cluster:.1f} % to "
            f"{100 * ka.share_zone_in_mainshock_cluster:.1f} %. Numbers from DB206/known_answers.csv, "
            f"type_changes.csv and extents_clusters.csv. Bottom: distance along the Gorda plate axis against days "
            f"since the cluster's first event.")))
    with Pool(a.nproc) as pool:
        done = pool.map(page, todo, chunksize=4)
    if a.only:
        print("pages:", done)
        return
    per_seg = {s: dict(pages=int(sel[(sel.seg == s) & sel.cluster_id.isin(paged)].shape[0]),
                       listed=int(sel[(sel.seg == s) & ~sel.cluster_id.isin(paged)].shape[0])) for s in PAGE_SEGS}
    counts = dict(n_sel=len(sel), n_r1=int((sel.type_r1 == "swarm").sum()), n_r2=int((sel.type_r2 == "swarm").sum()),
                  n_both=int(((sel.type_r1 == "swarm") & (sel.type_r2 == "swarm")).sum()), n_pages=len(paged),
                  n_listed=len(sel) - len(paged), per_seg=per_seg)
    pd.DataFrame(geom.values()).to_csv(out / "cluster_pages.csv", index=False)
    # sanity: F1a/F1b primary values equal shares_DB206.csv (re-read); pages = qualifying clusters; the
    # before/after joins reproduce the saved piece and single counts
    s2 = pd.read_csv(DB / "shares_DB206.csv")
    s2 = s2[(s2.arm == PRIMARY) & (s2.variant == "seg_cut10")].set_index(["rule", "seg"])
    f = pd.DataFrame(shown).set_index(["rule", "seg"])
    d = {r: float(np.max(np.abs(f.loc[r][["swarm", "lo", "hi"]].values
                                - s2.loc[r].loc[f.loc[r].index, ["swarm", "swarm_lo", "swarm_hi"]].values)))
         for r in (1, 2)}
    nl = bool((f.loc[1].n_L == s2.loc[1].loc[f.loc[1].index, "n_L"]).all())
    r = nam[(nam.arm == PRIMARY) & (nam.name == "BL 2015-06-01") & (nam.variant == "seg_cut10")].iloc[0]
    kb = kn[(kn.arm == PRIMARY) & (kn.variant == "before") & kn.case.str.startswith("GP 2014")].iloc[0]
    tg = tch[(tch.arm == PRIMARY) & (tch.cluster_before == kb.ms_cluster_cluster_id)].iloc[0]
    n_png = len(list((out / "pages").glob("*.png")))
    san = dict(f1a_rule1_primary_max_abs_diff=d[1], f1b_rule2_primary_max_abs_diff=d[2], f1a_n_L_equal=nl,
               f1a_segments=len(f.loc[1]), pages_written=len(done), pages_expected=len(paged), png_files_in_pages=n_png,
               n_qualifying_any_n=len(sel),
               bl694_pieces_singles=[ba_out["BL-694"]["n_pieces"], ba_out["BL-694"]["n_singles"]],
               bl694_saved=[int(r.n_pieces), int(r.n_singles)],
               bl694_largest=[ba_out["BL-694"]["largest_piece"], r.after_cluster_id],
               gorda_pieces_singles=[ba_out["GP-2014"]["n_pieces"], ba_out["GP-2014"]["n_singles"]],
               gorda_saved=[int(tg.n_pieces_after), int(tg.n_singles_after)],
               gorda_piece_types=ba_out["GP-2014"]["piece_types"], bl694_piece_types=ba_out["BL-694"]["piece_types"])
    san["ok"] = bool(d[1] < 1e-12 and d[2] < 1e-12 and nl and len(done) == len(paged) == n_png
                     and san["bl694_pieces_singles"] == san["bl694_saved"]
                     and san["bl694_largest"][0] == san["bl694_largest"][1]
                     and san["gorda_pieces_singles"] == san["gorda_saved"])
    ext = exc[(exc.arm == PRIMARY) & (exc.variant == "seg_cut10")].set_index("cluster_id")
    meta = dict(written=now, set="db206", script=str(Path(__file__).resolve()), script_md5=md5(__file__),
                code_commit=subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                                           capture_output=True, text=True).stdout.strip(),
                inputs={str(pth): md5(pth) for pth in [DB / "shares_DB206.csv", DB / "named_clusters.csv",
                                                       DB / "known_answers.csv", DB / "extents_clusters.csv",
                                                       DB / "type_changes.csv", dA / "clusters.csv",
                                                       dA / "events_labels.parquet", A / PRIMARY / "events_labels.parquet",
                                                       INPUTS[PRIMARY], AXES, COAST]},
                input_runs=pv, page_rule=f"seg_cut10 clusters typed swarm under rule 1 or 2, n_members >= {N_MIN_PAGE}",
                counts=counts, sanity=san, style=dict(dpi=DPI, font_pt=FONT, F1=[13, 6.5], BA=[13, 10], page=[13, 8]),
                privacy="private-unpublished: v4B McBrearty's, v6.3 unpublished; local only")
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    write_index_db206(out, sh, sel, paged, ext, counts, now, pv, ba)
    print(json.dumps(dict(counts=counts, sanity=san), indent=1, default=str))


# --------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["v4BM", "db206"], default="v4BM",
                    help="v4BM: figs_v4BM (D-B205 labels); db206: figs_DB206 (D-B206 labels, own threshold + 10 km cut)")
    ap.add_argument("--out", default=None, help="output folder (default figs_v4BM or figs_DB206)")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--only", default="", help="comma-separated cluster ids (pages only; for a quick look)")
    ap.add_argument("--previous", default=str(OUT0 / "_v1_small"),
                    help="earlier output folder; its cluster_pages.csv must equal the new one (redraw only)")
    a = ap.parse_args()
    if a.set == "db206":
        return main_db206(a)
    out = Path(a.out) if a.out else OUT0
    (out / "pages").mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M %Z"], capture_output=True, text=True).stdout.strip()

    r1, r2, chk = load_shares()
    e = load_events()
    c = load_clusters()
    coast = read_coast()
    pb = pd.read_csv(AXES)
    L = e[e["set"] == "L"]
    axes = {s: SegAxis(L[L.seg == s]) for s in set(PAGE_SEGS) | {"MTJ", "GS"}}
    seg_d = {s: axes[s].d(L[L.seg == s].lon, L[L.seg == s].lat) for s in axes}

    sel = c[c.seg.isin(PAGE_SEGS) & ((c.type_r1 == "swarm") | (c.type_r2 == "swarm"))].copy()
    paged = set(sel.cluster_id) if len(sel) <= MAX_PAGES else set(sel.cluster_id[sel.n_members >= N_MIN_PAGE])
    G.update(e=e, c=c.set_index("cluster_id", drop=False), axes=axes, seg_d=seg_d, coast=coast, pb=pb, out=out)
    geom = {cid: geometry(cid) for cid in sel.cluster_id}
    G["geom"] = geom

    todo = sorted(paged) if not a.only else a.only.split(",")
    nL = r1[r1.catalog == PRIMARY].set_index("seg").n_L
    if not a.only:
        shown = fig_share_rule(r1, 1, nL, out, "F1a_rule1.png") + fig_share_rule(r2, 2, nL, out, "F1b_rule2.png")
        f2n = fig_map(e, out, coast, pb)
        fig_spacetime(e, r1, axes, out)
    with Pool(a.nproc) as pool:
        done = pool.map(page, todo, chunksize=4)
    if a.only:
        print("pages:", done)
        return

    per_seg = {s: dict(pages=int(sel[(sel.seg == s) & sel.cluster_id.isin(paged)].shape[0]),
                       listed=int(sel[(sel.seg == s) & ~sel.cluster_id.isin(paged)].shape[0]),
                       rule1=int((sel[sel.seg == s].type_r1 == "swarm").sum()),
                       rule2=int((sel[sel.seg == s].type_r2 == "swarm").sum())) for s in PAGE_SEGS}
    counts = dict(n_sel=len(sel), n_r1=int((sel.type_r1 == "swarm").sum()), n_r2=int((sel.type_r2 == "swarm").sum()),
                  n_both=int(((sel.type_r1 == "swarm") & (sel.type_r2 == "swarm")).sum()), n_pages=len(paged),
                  n_listed=len(sel) - len(paged), per_seg=per_seg)

    gt = pd.DataFrame(geom.values())
    gt = gt.merge(sel[["cluster_id", "type_r1", "type_r2"]], on="cluster_id")
    gt["page"] = gt.cluster_id.isin(paged)
    gt.to_csv(out / "cluster_pages.csv", index=False)

    # sanity: F1a/F1b primary values equal their source tables; pages equal the rule-1-or-rule-2 count of
    # clusters.csv; rule-2 typing from clusters.csv reproduces the 7e swarm-cluster counts; cluster set, page
    # selection and plotting geometry equal the previous output (redraw only)
    sa = pd.read_csv(A / PRIMARY / "shares.csv").set_index("seg")
    f1 = pd.DataFrame([x for x in shown if x["rule"] == 1]).set_index("seg")
    d1 = float(np.max(np.abs(f1[["share_swarm", "lo", "hi"]].values
                             - sa.loc[f1.index, ["share_swarm", "share_swarm_lo", "share_swarm_hi"]].values)))
    nl_ok = bool((f1.n_L == sa.loc[f1.index, "n_L"]).all())
    sb = pd.read_csv(B_NEW / "checks.csv")
    sb = sb[(sb.catalog == PRIMARY) & sb.check.str.startswith("7e")].set_index("seg")
    f2 = pd.DataFrame([x for x in shown if x["rule"] == 2]).set_index("seg")
    d2 = float(np.max(np.abs(f2[["share_swarm", "lo", "hi"]].values
                             - sb.loc[f2.index, ["share_swarm", "share_swarm_lo", "share_swarm_hi"]].values)))
    r2c = r2[r2.catalog == PRIMARY].set_index("seg").n_swarm_clusters
    mine = c[(c.type_r2 == "swarm") & (c.n_L > 0)].groupby("seg").size().reindex(r2c.index, fill_value=0)
    n_png = len(list((out / "pages").glob("*.png")))
    san = dict(f1a_rule1_primary_max_abs_diff_vs_shares_csv=d1, f1a_rule1_primary_n_L_equal=nl_ok,
               f1a_segments=len(f1), f1b_rule2_primary_max_abs_diff_vs_7e=d2, f1b_segments=len(f2),
               pages_written=len(done), pages_expected=len(paged), png_files_in_pages=n_png,
               n_rule1_or_rule2_swarm_clusters_9seg=len(sel),
               rule2_counts_equal_7e=bool((mine == r2c).all()), **chk)
    prev = Path(a.previous) / "cluster_pages.csv"
    if prev.exists():
        po = pd.read_csv(prev)
        gn = pd.read_csv(out / "cluster_pages.csv")
        same = (list(po.columns) == list(gn.columns) and len(po) == len(gn)
                and po.cluster_id.tolist() == gn.cluster_id.tolist() and (po.page == gn.page).all()
                and bool(np.allclose(po.select_dtypes("number").values, gn.select_dtypes("number").values,
                                     rtol=0, atol=1e-9)))
        san["cluster_pages_equal_previous"] = bool(same)
    san["ok"] = bool(d1 < 1e-12 and d2 < 1e-12 and nl_ok and len(done) == len(paged) == n_png
                     and san["rule2_counts_equal_7e"] and san.get("cluster_pages_equal_previous", True))
    meta = dict(written=now, script=str(Path(__file__).resolve()), script_md5=md5(__file__),
                code_commit=subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                                           capture_output=True, text=True).stdout.strip(),
                inputs={str(pth): md5(pth) for pth in [A / PRIMARY / "shares.csv", A / PRIMARY / "clusters.csv",
                                                       A / PRIMARY / "events_labels.parquet", INPUTS[PRIMARY],
                                                       B_NEW / "checks.csv", B_OLD / "checks.csv", AXES, COAST]
                        + [A / x / "shares.csv" for x in ARMS if x != PRIMARY]},
                page_rule=f"> {MAX_PAGES} clusters: pages for n_members >= {N_MIN_PAGE}", counts=counts, sanity=san,
                style=dict(dpi=DPI, font_pt=FONT, F1=[13, 6.5], F2=[10, 12], F3=[13, 15], page=[13, 8]),
                privacy="private-unpublished: v4B McBrearty's, v6.3 unpublished; local only")
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    write_index(out, r1[["catalog", "seg", "n_L", "Mc_s", "share_swarm", "share_swarm_lo", "share_swarm_hi"]], r2, sel,
                paged, geom, counts, f2n, now, provenance())
    print(json.dumps(dict(counts=counts, sanity=san), indent=1, default=str))


if __name__ == "__main__":
    main()
