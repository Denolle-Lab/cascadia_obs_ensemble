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

--set db207 (D-B207, 2026-12-15 15:00: link cut max(10 km, L(M_parent)), L = 10**(-2.44 + 0.59 M) km, Wells and
Coppersmith 1994, doi:10.1785/BSSA0840040974; pooled and own threshold side by side, own threshold primary by D-B208)
writes figs_DB207/ from minimal/DB207/ (shares_DB207.csv, named_clusters.csv, extents_clusters.csv, rup_parents_all.csv and
v4B_v4BM/{pool_rup,seg_rup}/ labels): F1a, F1b (two panels each: pool_rup, seg_rup; four arms), three before/after
pages (BL-694, the Gorda 2014-03-10 sequence, the 2012-10 BL swarm; 2 x 2 maps of before, seg_cut10, pool_rup and
seg_rup with distance-time panels, dashed circle of radius L around parents with L > 10 km), pages for pool_rup and
seg_rup clusters typed swarm under rule 1 or 2 with n_members >= 10 and for clusters holding a parent with L > 10 km
(circle drawn), and the index. A seg_rup page identical to its figs_DB206 page (same id, members and numbers, no
circle) is linked, not redrawn. The v4BM and db206 sets are unchanged.

--set db208 (D-B208, 2026-12-15 15:23: seg_rup primary, both typing rules, no ETAS, Fortuna 2014 stream labelled
persistent source by the written rule) writes minimal/FINAL_DB208/figs/ (dirs 700, files 600) from FINAL_DB208/
(final_shares.csv, persistent_sources.csv, <arm>/ labels) and DB207/ for the earlier states: F1a, F1b (seg_rup final,
four arms, GS and GS without Fortuna side by side, GS persistent-source share in a note), F1c (primary arm: stage A,
pool_rup, seg_rup, final; rule 1 and rule 2 panels), three before/after pages (figs_DB207 layout, bottom right =
final), the Fortuna stream page (map, distance-, depth- and M-time on the primary arm; the four arms below), cluster
pages (final swarm clusters with n_members >= 10, the PS clusters, clusters holding a parent with L > 10 km),
plotted_values.csv and the index.

--set db210 (D-B210, 2026-12-15 16:30: the Fortuna stream as one unit, RULES_minimal 10 at d9466be2) writes
minimal/FINAL_DB210/figs/ (dirs 700, files 600) from FINAL_DB210/ (final_shares.csv, gs_unit_split_bootstrap.csv,
literal_reading_GS.csv, box_events_summary.csv, left_unit_db208_ps_outside_box.csv, <arm>/ labels): F1a rule 1
(layout of F1a_rule1_final; GS and GS without the unit; the GS persistent-source share with the one-unit interval and
the split-by-cluster interval beside it), the Fortuna stream page (layout of Fortuna_stream_final; the box drawn as the
space-time rectangle, events changed by D-B210 ringed, the events that left the unit as diamonds), plotted values and
the index. The earlier sets are unchanged.

  python min_figs.py [--set v4BM|db206|db207|db208|db210] [--out DIR] [--nproc 4]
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
            f"rule 1 {ab(c.type_r1)}, rule 2 {ab(c.type_r2)}   ({G.get('tag', 'v4B, private')})"
            + (f"\npersistent source (D-B208 Fortuna rule); D-B207 types: rule 1 {ab(c.type_db207)}, rule 2 "
               f"{ab(c.type_r2_db207)}" if G.get("ps_line") and bool(c.get("persistent_source", False)) else ""))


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
    if G.get("circ") is not None:                                     # figs_DB207: circle of radius L, own parents
        circles7(a, G["circ"][G["circ"].cluster_id == cid])
    fig.savefig(G.get("pdir", G["out"] / "pages") / f"{cid}.png", dpi=DPI)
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


# --set db207: link cut max(10 km, L(M_parent)), L the Wells and Coppersmith (1994) subsurface rupture length (D-B207,
# PI 2026-12-15 15:00). Q-P reopened: pool_rup and seg_rup side by side (D-B208, 15:23: seg_rup primary). Plots saved
# tables of minimal/DB207/ only (the before/after pages also read stage A and DB206/seg_cut10 labels).
DB7 = MIN / "DB207"
OUT_D7 = MIN / "figs_DB207"
VAR7 = {"pool_rup": "pool_rup: pooled threshold, link cut max(10 km, L)",
        "seg_rup": "seg_rup: each segment's own threshold, link cut max(10 km, L)"}
BA7 = {"before": "before (pooled threshold, no cut)", "seg_cut10": "seg_cut10 (own threshold, flat 10 km cut)",
       "pool_rup": "pool_rup (pooled, cut max(10 km, L))", "seg_rup": "seg_rup (own threshold, cut max(10 km, L))"}
BA7_POS = {"before": (0, 0), "seg_cut10": (0, 1), "pool_rup": (2, 0), "seg_rup": (2, 1)}
RANK = ["largest", "2nd", "3rd", "4th", "5th", "6th"]
CIRC_C = "#111111"
PAGE_KEYS = ["n_members", "n_L", "t_first_utc", "duration_days", "Mmax", "dM", "frac_before", "mean_leaf_depth", "type",
             "type_r2", "seg"]


def share_panel7(ax, t, rule, legend):
    """One variant and one rule: four arms side by side per segment (not pooled), bootstrap bars, grey tick =
    shuffled level; returns the primary arm's plotted values for the check."""
    p0 = t[t.arm == PRIMARY].set_index("seg")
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
                ax.plot(xx, v, mk, color=col, ms=ms, mec="white", mew=1.2, ls="",
                        label=lab if (legend and x0 == 0) else None, zorder=4 if arm == PRIMARY else 3)
                top = max(top, hi)
                if pd.notna(r.shuf_swarm_median):
                    ax.plot(xx, 100 * r.shuf_swarm_median, marker="_", ms=20, mew=3.0, color=SHUF_C, ls="", zorder=5,
                            label="shuffled level" if (legend and x0 == 0 and k == 0) else None)
                    top = max(top, 100 * r.shuf_swarm_median)
                if arm == PRIMARY:
                    shown.append(dict(rule=rule, variant=str(r.variant), seg=seg, swarm=float(r.swarm),
                                      lo=float(r.swarm_lo), hi=float(r.swarm_hi), n_L=int(r.n_L),
                                      unstable=bool(r.flag_unstable)))
            pr = p0.loc[seg]
            ticks.append(x0)
            labels.append(f"{SHORT[seg]}\nn {int(pr.n_L):,}" + ("\nunstable" if bool(pr.flag_unstable) else ""))
            x0 += 1
        heads.append(((start + x0 - 1) / 2, GROUP[g]))
        if g != ORDER[-1][0]:
            ax.axvline(x0 - 0.5, color=GRID, lw=1.5)
    ax.set_xticks(ticks, labels, fontsize=14)
    ax.set_ylabel("Swarm share (%)")
    return shown, top, x0, heads


def fig_share_db207(sh, rule, out, fname):
    """One rule, two stacked panels on one y scale: (a) pool_rup, (b) seg_rup."""
    fig, axs = plt.subplots(2, 1, figsize=(13, 13), layout="constrained")
    shown, res = [], []
    for i, (ax, (v, ttl)) in enumerate(zip(axs, VAR7.items())):
        s, top, x0, heads = share_panel7(ax, sh[(sh.variant == v) & (sh.rule == rule)], rule, legend=(i == 0))
        shown += s
        res.append((ax, x0, heads, f"({'ab'[i]}) Rule {rule}, {ttl}", top))
    top = max(r[4] for r in res)
    for ax, x0, heads, ttl, _ in res:
        ytop = share_axes(ax, x0, top)
        for xh, txt in heads:
            ax.text(xh, ytop * 1.04, txt, ha="center", va="bottom", color=INK, fontsize=16, weight="bold")
        ax.set_title(ttl, loc="left", fontsize=17)
    fig.legend(loc="outside upper center", ncol=3, frameon=False, handlelength=1.2, columnspacing=1.6)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    return shown


def circles7(ax, par):
    """Dashed circle of radius L (km) around each parent with L > 10 km whose epicentre lies inside the map; the
    axis limits are fixed before this is called."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    th = np.linspace(0.0, 2.0 * np.pi, 361)
    drawn = []
    for r in par.itertuples():
        if not (x0 <= r.lon <= x1 and y0 <= r.lat <= y1):
            continue
        cl = np.cos(np.radians(r.lat))
        ax.plot(r.lon + r.L_km * np.cos(th) / (KM * cl), r.lat + r.L_km * np.sin(th) / KM, color=CIRC_C, lw=2.2,
                ls=(0, (5, 3)), zorder=7)
        ax.text(r.lon, r.lat + r.L_km / KM, f"L {r.L_km:.1f} km", ha="center", va="bottom", fontsize=14,
                color=CIRC_C, zorder=8, clip_on=True, path_effects=[pe.withStroke(linewidth=3.5, foreground="white")])
        drawn.append(int(r.ID))
    return drawn


def geometry7(cid):
    """geometry() of a cluster page, widened to hold the whole circle of radius L (+ 6 km) of its own parents with
    L > 10 km (plotting geometry only)."""
    gm = geometry(cid)
    q = G["circ"][G["circ"].cluster_id == cid]
    for r in q.itertuples():
        cl = np.cos(np.radians(gm["lat_ref"]))
        gm["lon_min"] = min(gm["lon_min"], r.lon - (r.L_km + 6.0) / (KM * cl))
        gm["lon_max"] = max(gm["lon_max"], r.lon + (r.L_km + 6.0) / (KM * cl))
        gm["lat_min"] = min(gm["lat_min"], r.lat - (r.L_km + 6.0) / KM)
        gm["lat_max"] = max(gm["lat_max"], r.lat + (r.L_km + 6.0) / KM)
        gm["map_w_km"] = float((gm["lon_max"] - gm["lon_min"]) * KM * cl)
        gm["map_h_km"] = float((gm["lat_max"] - gm["lat_min"]) * KM)
    gm["circle_IDs"] = ";".join(str(int(x)) for x in q.ID)
    return gm


def plural(n, w):
    return f"{int(n)} {w}" + ("" if int(n) == 1 else "s")


def ba_title7(s, r, names=None):
    names = BA7 if names is None else names
    t1, t2 = ABBR[r.piece_type1], ABBR[r.piece_type2]
    if s == "before":
        return f"{names[s]}\n{r.piece_cluster_id}: n {int(r.piece_n_members)}, span {r.piece_span_km:.1f} km, {t1} / {t2}"
    txt = (f"{names[s]}\n{int(r.n_stageA)} events: {plural(r.n_pieces, 'cluster')} + {plural(r.n_singles, 'single')}\n"
           f"largest {r.piece_cluster_id}: n {int(r.piece_n_members)}, span {r.piece_span_km:.1f} km, {t1} / {t2}")
    if pd.notna(r.anchor_in_largest_piece) and not bool(r.anchor_in_largest_piece):
        txt += (f"\nstar in {r.anchor_cluster_id}: n {int(r.anchor_n_members)}, span {r.anchor_span_km:.1f} km, "
                f"{ABBR[r.anchor_type1]} / {ABBR[r.anchor_type2]}")
    return txt


def ba_page7(out, fname, title, eb, st_ev, rows, seg, star_id, axis, star_label, par, names=None):
    """2 x 2 maps of one stage A cluster's events in four states (left column pooled threshold, right column own
    threshold; top row before and flat 10 km cut, bottom row rupture cut), each with a small distance-time panel.
    Colour: the cluster that holds the event in that state, ranked by the number of these events it holds."""
    cid0 = rows["before"].piece_cluster_id
    m = eb[eb.cluster_id == cid0][["ID", "lon", "lat", "t", "M"]].copy()
    res = {}
    for s in BA7:
        m[s] = cid0 if s == "before" else m.ID.map(st_ev[s].set_index("ID").cluster_id)
        cnt = m[s].dropna().value_counts().sort_index().sort_values(ascending=False, kind="stable")
        out_n = 0 if s == "before" else int((st_ev[s].cluster_id.isin(cnt.index) & ~st_ev[s].ID.isin(m.ID)).sum())
        res[s] = dict(n_pieces=int(len(cnt)), n_singles=int(m[s].isna().sum()), largest=str(cnt.index[0]),
                      holder_members_outside_before=out_n,
                      col={pid: PIECE_C[i] for i, pid in enumerate(cnt.index[:len(PIECE_C)])})
    sg = eb[(eb.seg == seg) & (eb["set"] == "L") & (eb.cluster_id != cid0)]
    m["days"] = (m.t - m.t.min()).dt.total_seconds() / 86400.0
    m["d"] = axis.d(m.lon, m.lat)
    m = m.sort_values("M", kind="stable")                                     # large events drawn on top
    Mlo = float(m.M.min())
    size = np.clip(16 + 30 * (m.M.values - Mlo), 16, 220)
    st = m[m.ID == star_id]

    fig = plt.figure(figsize=(13, 18), layout="constrained")
    gs = fig.add_gridspec(4, 2, height_ratios=[2.1, 1.0, 2.1, 1.0])
    maps, dts = {}, {}
    for s, (i, j) in BA7_POS.items():
        kw = dict(sharex=maps["before"], sharey=maps["before"]) if maps else {}
        maps[s] = fig.add_subplot(gs[i, j], **kw)
        kw = dict(sharex=dts["before"], sharey=dts["before"]) if dts else {}
        dts[s] = fig.add_subplot(gs[i + 1, j], **kw)
    fig.suptitle(title, fontsize=17, x=0.005, ha="left")
    dur = float(m.days.max())
    for s, (i, j) in BA7_POS.items():
        a, b = maps[s], dts[s]
        cols = np.array([res[s]["col"].get(p, OTHER_PIECE) if isinstance(p, str) else SINGLE_C for p in m[s]],
                        dtype=object)
        for co in G["coast"]:
            a.plot(co[:, 0], co[:, 1], color=INK2, lw=0.8)
        for _, g in G["pb"].groupby("section"):
            a.plot(g.lon, g.lat, color=INK, lw=1.4)
        a.scatter(sg.lon, sg.lat, s=5, color=BACK_C, lw=0, rasterized=True, zorder=1)
        a.scatter(m.lon, m.lat, s=size, c=list(cols), lw=0.4, edgecolor="white", zorder=3)
        b.scatter(m.days, m.d, s=size * 0.5, c=list(cols), lw=0.3, edgecolor="white", zorder=3)
        a.scatter(st.lon, st.lat, marker="*", s=480, facecolor="none", edgecolor="#d62728", lw=2.0, zorder=6)
        b.scatter(st.days, st.d, marker="*", s=300, facecolor="none", edgecolor="#d62728", lw=1.8, zorder=6)
        a.set_title(ba_title7(s, rows[s], names), loc="left", fontsize=16, linespacing=1.25)
        a.set_xlabel("Longitude (degrees)")
        a.xaxis.set_major_locator(MaxNLocator(4))
        if dur > 10.0:
            b.set_xscale("symlog", linthresh=1.0)
            b.set_xlabel("Days since first event (log beyond 1 day)")
        else:
            b.set_xlabel("Days since first event")
        b.yaxis.grid(True, color=GRID, lw=0.8)
        if j == 0:
            a.set_ylabel("Latitude (degrees)")
            b.set_ylabel(f"Along {seg}\naxis (km)")
        else:
            a.tick_params(labelleft=False)
            b.tick_params(labelleft=False)
    h = [plt.Line2D([], [], ls="", marker="o", ms=12, mfc=c, mec="white", label=f"{RANK[i]} cluster")
         for i, c in enumerate(PIECE_C)]
    h += [plt.Line2D([], [], ls="", marker="o", ms=12, mfc=OTHER_PIECE, mec="white", label="other clusters"),
          plt.Line2D([], [], ls="", marker="o", ms=12, mfc=SINGLE_C, mec="white", label="singles (background)"),
          plt.Line2D([], [], ls="", marker="*", ms=17, mfc="none", mec="#d62728", mew=2.0, label=star_label),
          plt.Line2D([], [], color=CIRC_C, lw=2.2, ls=(0, (5, 3)), label="radius L of a parent with L > 10 km")]
    leg = fig.legend(handles=h, loc="outside lower center", ncol=4, frameon=False,
               title="Colour: the cluster holding the event in that state, ranked by size; "
                     "types rule 1 / rule 2 (MA = mainshock-aftershock)")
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
    fill_map(fig, maps["before"], lon0, lon1, lat0, lat1, passes=2)
    circ = {s: circles7(maps[s], par) for s in maps}
    if not any(circ.values()):                                  # no circle on these maps: hide its legend entry
        leg.texts[-1].set_visible(False)
        leg.legend_handles[-1].set_visible(False)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    return {s: dict(n_pieces=res[s]["n_pieces"], n_singles=res[s]["n_singles"], largest=res[s]["largest"],
                    holder_members_outside_before=res[s]["holder_members_outside_before"], circles=circ[s])
            for s in BA7} | dict(n_events=len(m), star_M=float(st.M.iloc[0]) if len(st) else None)


def run_meta_times7():
    out = {}
    for a in ARMS:
        for v in ["pool_rup", "seg_rup"]:
            m = json.loads((DB7 / a / v / "run_meta.json").read_text())
            out[f"{a}/{v}"] = dict(written=str(m.get("written", "?")), commit=str(m.get("code_commit", "?"))[:8])
    m = json.loads((DB / PRIMARY / "seg_cut10" / "run_meta.json").read_text())
    out[f"{PRIMARY}/seg_cut10"] = dict(written=str(m.get("written", "?")), commit=str(m.get("code_commit", "?"))[:8])
    m = json.loads((A / PRIMARY / "run_meta.json").read_text())
    out[f"{PRIMARY}/before"] = dict(written=str(m.get("written", "?")), commit=str(m.get("code_commit", "?"))[:8])
    m = json.loads((DB7 / "db207_meta.json").read_text())
    out["db207_meta"] = dict(written=str(m.get("written", "?")), commit=str(m.get("code_commit", "?"))[:8])
    return out


def cline7(c, x, href=None, note=""):
    cid = html.escape(c.cluster_id)
    head = f'<a href="{html.escape(href)}"><b>{cid}</b></a>' if href else f"<b>{cid}</b>"
    ext = (f"; r90 {x.r90_km:.1f} km, span {x.span_km:.1f} km" if x is not None else "")
    Ltxt = (f"; largest event's L {c.L_Mmax_km:.1f} km" if c.L_Mmax_km > 10.0 else "")
    return (f'{head}: start {c.t0:%Y-%m-%d}, {c.duration_days:.2f} days, n {int(c.n_members)} '
            f'({int(c.n_L)} labelled), Mmax {c.Mmax:.2f}, dM {c.dM:.2f}, {100 * c.frac_before:.0f} % before the '
            f'largest, mean leaf depth {c.mean_leaf_depth:.1f}, rule 1 {c.type_r1}, rule 2 {c.type_r2}{ext}{Ltxt}'
            f'{note}')


def write_index_db207(out, sh, V7, par_all, now, pv, ba, g3):
    p = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Swarm share, D-B207 labels: figures (private)"
         f"</title><style>{CSS}</style></head><body>",
         "<p class='priv'>Private: v4B is McBrearty's (unpublished), v6.3 is unpublished; local file only; "
         "no event table</p>",
         "<h1>Swarm share per segment with the D-B207 labels: link cut max(10 km, rupture length of the parent), "
         "two thresholds side by side</h1>",
         f"<p>PI decision D-B207 (2026-12-15 15:00 PST) reopened Q-P: by \"segment\" the PI meant an identified "
         f"cluster of events, not a plate-boundary segment, so the pooled threshold (pool_rup) and each "
         f"plate-boundary segment's own threshold (seg_rup) were run side by side; the brief for these figures "
         f"(15:15 PST) called neither the answer. <b>Since then, D-B208</b> (PI, 15:23 PST; RULES_minimal.md section "
         f"10, commit 9af5806a) answers Q-P: the primary configuration uses each plate-boundary segment's own "
         f"threshold with the cut max(10 km, L) (seg_rup, panels b), and the pooled-threshold result (pool_rup, "
         f"panels a) goes to the supplement. Both typing rules stay side by side; D-B208 chooses neither. "
         f"Four arms: v4B places + v4B M (McBrearty; primary), v4B places + v6.1 M, v6.3, v6.1. These pages plot "
         f"saved tables of minimal/DB207/ (read-out written {pv['db207_meta']['written']}, code "
         f"{pv['db207_meta']['commit']}; label runs code {pv[PRIMARY + '/pool_rup']['commit']}). "
         f"Index written {html.escape(now)}.</p>"]
    pp = par_all[par_all.arm == PRIMARY].drop_duplicates("ID")
    npar = {a: int(par_all[(par_all.arm == a) & (par_all.variant == "pool_rup")].ID.nunique()) for a in ARMS}
    plist = "; ".join(f"{r.seg} {str(r.utc)[:10]} (M {r.M:.2f}, L {r.L_km:.1f} km)" for r in pp.itertuples())
    cut_def = ("<b>Cut (D-B207).</b> A parent-child link is kept when its epicentral distance is at most "
               "max(10 km, L(M<sub>parent</sub>)), with L = 10<sup>(-2.44 + 0.59 M)</sup> km, the subsurface rupture "
               "length of Wells and Coppersmith (1994), regression on strike-slip, normal and reverse events together "
               "(doi:10.1785/BSSA0840040974). L passes 10 km "
               "at M 5.83 (6.4 km at M 5.5, 37.3 km at M 6.80), so the cut differs from the flat 10 km of D-B206 only "
               "for links from parents above M 5.83. M is the arm's own magnitude of the parent (v4B M on the "
               "primary arm). A child whose link is cut roots its own cluster with the links below it, or becomes a "
               "single (background) if nothing links to it; nothing is moved or dropped. Parents with L &gt; 10 km: "
               + ", ".join(f"{a} {npar[a]}" for a in ARMS) + f" (pool_rup). On the primary arm: {plist}.")
    lab_def = ("<b>Labels.</b> Nearest-neighbour links (Zaliapin and Ben-Zion; epicentral, df 1.6, b 1.0, rmin 0.5 "
               "km) within each plate-boundary segment. <b>Threshold</b>: pool_rup and the before state use the "
               "pooled 2-Gaussian split of log10 eta of stage A; seg_rup and seg_cut10 use each segment's own split. "
               "<b>Rule 1</b> types a cluster of 5 or more events as swarm when 2 of 3 criteria hold: the two largest "
               "magnitudes differ by less than 0.5; at least 20 % of the events come before the largest; the mean "
               "leaf depth is at least 2 with fewer than half of the events direct offspring of the largest. "
               "<b>Rule 2</b>: swarm when the mean leaf depth is at least 5, otherwise mainshock-aftershock (same "
               "clusters; only the typing differs). Clusters of 2-4 events are multiplets.")
    bs_def = ("<b>Dot</b>: share of the segment's labelled events in clusters typed swarm. <b>Bar</b>: 2.5-97.5 % of "
              "1,000 cluster-bootstrap draws (clusters and single events resampled as units). <b>Grey tick</b>: "
              "median swarm share of 20 catalogs with times shuffled within each segment and epoch, run through the "
              "same threshold and the same cut, with each shuffled parent's own M (a reference level; places and "
              "magnitudes kept). Segments with fewer than 100 labelled events are marked unstable under their name.")
    seglist = ("BL Blanco transform, GR Gorda Ridge, JR Juan de Fuca Ridge, EXR Explorer Ridge, GP Gorda plate "
               "interior, MFZ Mendocino fracture zone, MTJ Mendocino triple junction, GS Gorda slab, AX Axial "
               "Seamount, MSH Mount St. Helens")
    unst = sh[(sh.variant == "seg_rup") & (sh.rule == 1) & sh.flag_unstable.astype(bool)]
    ulist = "; ".join(f"{r.arm} {r.seg} (n {int(r.n_L)})" for r in unst.itertuples())
    src = (f"Source: minimal/DB207/shares_DB207.csv (md5 {md5(DB7 / 'shares_DB207.csv')[:8]}); runs written "
           f"{pv[PRIMARY + '/pool_rup']['written']} (v4B places + v4B M, pool_rup) to "
           f"{pv['v6.1/seg_rup']['written']} (v6.1, seg_rup), code {pv[PRIMARY + '/seg_rup']['commit']}.")
    ex = {}
    for v in VAR7:
        for rule in (1, 2):
            q = sh[(sh.arm == PRIMARY) & (sh.variant == v) & (sh.rule == rule)].set_index("seg")
            ex[(v, rule)] = q
    def sx(v, rule, s):
        r = ex[(v, rule)].loc[s]
        return (f"{100 * r.swarm:.1f} % ({100 * r.swarm_lo:.1f}-{100 * r.swarm_hi:.1f} %), shuffled level "
                f"{100 * r.shuf_swarm_median:.1f} %")
    q1 = ex[("pool_rup", 1)].loc["BL"]
    for k, (rule, fn) in enumerate([(1, "F1a_rule1_DB207.png"), (2, "F1b_rule2_DB207.png")]):
        p.append(f"<h2>F1{'ab'[k]}. Swarm share per segment, rule {rule}, D-B207 labels: pooled (a) and per-segment "
                 f"(b) threshold</h2><img src='{fn}'>")
        p.append(f"<p class='cap'>Panel (a) uses the pooled threshold and panel (b) each segment's own threshold, "
                 f"both with the cut max(10 km, L). D-B207 drew them as equals; D-B208 (PI, 15:23 PST) makes (b) the "
                 f"primary configuration and (a) a supplement result. Both panels share one y scale. {bs_def} Arms, left to right within each segment: v4B places + v4B M "
                 f"(primary, large dark-blue dots), v4B places + v6.1 M (light-blue diamonds), v6.3 (orange squares), "
                 f"v6.1 (green triangles); side by side, not pooled. n under each segment: labelled events on the "
                 f"primary arm ({int(q1.n_L):,} at BL). Primary arm, rule {rule}: BL pool_rup "
                 f"{sx('pool_rup', rule, 'BL')}, seg_rup {sx('seg_rup', rule, 'BL')}; AX pool_rup "
                 f"{sx('pool_rup', rule, 'AX')}, seg_rup {sx('seg_rup', rule, 'AX')}. Unstable (n_L below 100): "
                 f"{ulist}. SOV and the outgroups EXP and JP are not drawn, as in the earlier figures; their rows are "
                 f"in shares_DB207.csv, with the before, pool_cut10 and seg_cut10 rows beside them. Segments: "
                 f"{seglist}. {src}</p>")
        if k == 0:
            p.append(f"<p class='cap'>{cut_def}</p><p class='cap'>{lab_def}</p>")
    for key, cap in ba:
        p.append(f"<h2>{html.escape(cap[0])}</h2><img src='{key}'>")
        p.append(f"<p class='cap'>{cap[1]}</p>")
    for gi, (v, d) in enumerate(V7.items()):
        sel, paged, linked, ext, counts = d["sel"], d["paged"], d["linked"], d["ext"], d["counts"]
        p.append(f"<h2 id='g{gi + 1}'>Cluster pages, group {gi + 1}: {VAR7[v]}, v4B places + v4B M</h2>")
        lk = ""
        if linked:
            lk = (f" {len(linked)} of these {counts['n_pages']} pages are the D-B206 seg_cut10 pages "
                  f"(../figs_DB206/pages/), linked, not redrawn: those clusters have the same cluster id, the same "
                  f"members and the same numbers (n, times, Mmax, dM, share before the largest, mean leaf depth, both "
                  f"types) in DB206/v4B_v4BM/seg_cut10/clusters.csv, and hold no parent with L &gt; 10 km, so the "
                  f"page is the same; its header says seg_cut10. The other {counts['n_pages'] - len(linked)} were "
                  f"drawn for D-B207.")
        p.append(f"<p class='cap'>{counts['n_sel']} {v} clusters of the primary arm are typed swarm under rule 1 or "
                 f"rule 2 in the nine segments BL, GR, JR, EXR, GP, MFZ, MTJ, GS and AX ({counts['n_r1']} under rule 1, "
                 f"{counts['n_r2']} under rule 2, {counts['n_both']} under both). Each with at least {N_MIN_PAGE} "
                 f"members has a page ({counts['n_pages']} pages); the other {counts['n_listed']} are listed with their "
                 f"numbers only.{lk} Pages are in time order within a segment. Layout as in figs_DB206: (a) map, "
                 f"members coloured by days since the first event (scale stops at the 95th percentile of member times "
                 f"when the last members trail far behind), segment's other labelled events grey, red star the "
                 f"largest event, plate boundaries v2 black, coastline grey, box at least 40 km; a page whose cluster "
                 f"holds a parent with L &gt; 10 km has a dashed circle of radius L around that parent and a box wide "
                 f"enough for it; (b) distance along the segment axis against time; (c) magnitude (v4B M) against days "
                 f"since the first event, logarithmic beyond 1 day for clusters longer than 10 days. MA in a header = "
                 f"mainshock-aftershock. r90 (90th percentile of member distances from the median epicentre) and span "
                 f"(largest member-to-member distance) come from DB207/extents_clusters.csv (clusters with at least "
                 f"10 labelled events).</p>")
        p.append("<ul>" + "".join(f"<li><a href='#{v}-{s}'>{sname(s)} ({s})</a>: {counts['per_seg'][s]['pages']} "
                                  f"pages, {counts['per_seg'][s]['listed']} listed</li>" for s in PAGE_SEGS) + "</ul>")
        for s in PAGE_SEGS:
            q = sel[sel.seg == s].sort_values("t0")
            p.append(f"<h3 id='{v}-{s}'>{v}, {sname(s)} ({s}): {counts['per_seg'][s]['pages']} pages, "
                     f"{counts['per_seg'][s]['listed']} listed</h3>")
            if q.empty:
                p.append("<p>No cluster typed swarm under either rule.</p>")
                continue
            for _, c in q[q.cluster_id.isin(paged)].iterrows():
                x = ext.loc[c.cluster_id] if c.cluster_id in ext.index else None
                src_p = d["files"][c.cluster_id]
                note = " (D-B206 seg_cut10 page, same members)" if c.cluster_id in linked else ""
                p.append(f"<p class='line'>{cline7(c, x, src_p, note)}</p><img loading='lazy' "
                         f"src='{html.escape(src_p)}'>")
            rest = q[~q.cluster_id.isin(paged)]
            if len(rest):
                p.append(f"<details><summary>{len(rest)} clusters with fewer than {N_MIN_PAGE} members "
                         f"(numbers only)</summary>")
                for _, c in rest.iterrows():
                    x = ext.loc[c.cluster_id] if c.cluster_id in ext.index else None
                    p.append(f"<p class='line'>{cline7(c, x)}</p>")
                p.append("</details>")
    p.append("<h2 id='g3'>Cluster pages, group 3: clusters holding a parent with L &gt; 10 km, v4B places + v4B M</h2>")
    p.append(f"<p class='cap'>{len(g3)} clusters (3 parents, two thresholds): the Gorda 2014-03-10 mainshock, the AX "
             f"2015-04-24 event of D-B168 and the GS 2012-02-13 event. Each page has a dashed circle of radius L "
             f"around the parent; the box is widened to hold the whole circle. Pages already shown in group 1 or 2 "
             f"are linked, not repeated.</p>")
    for g in g3:
        c, x, fpath, shown_before = g["c"], g["x"], g["file"], g["shown"]
        p.append(f"<p class='line'>{g['variant']}: {cline7(c, x, fpath)}</p>")
        if not shown_before:
            p.append(f"<img loading='lazy' src='{html.escape(fpath)}'>")
        else:
            p.append(f"<p>Page shown in group {g['group']}.</p>")
    p.append("<h2>Reproduce</h2><p class='line'>export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/"
             "default/lib; cd /home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven; nice -n 15 /home/mdenolle/"
             "cascadia_obs_ensemble/.pixi/envs/default/bin/python min_figs.py --set db207 --nproc 4</p></body></html>")
    (out / "index.html").write_text("\n".join(p))


def same_page_db206(cid, e7, c7, e6, c6, circ):
    """True when the D-B206 seg_cut10 page of cid is the page this set would draw: same id, same members, same
    page numbers, and no parent with L > 10 km in the cluster (no circle)."""
    if cid not in c6.index or cid in set(circ.cluster_id):
        return False
    if set(e7.ID[e7.cluster_id == cid]) != set(e6.ID[e6.cluster_id == cid]):
        return False
    a, b = c7.loc[cid, PAGE_KEYS], c6.loc[cid, PAGE_KEYS]
    for k in PAGE_KEYS:
        if isinstance(a[k], str) or isinstance(b[k], str):
            if str(a[k]) != str(b[k]):
                return False
        elif not np.isclose(float(a[k]), float(b[k]), rtol=0, atol=1e-12):
            return False
    return (OUT_DB / "pages" / f"{cid}.png").exists()


def main_db207(a):
    out = Path(a.out) if a.out else OUT_D7
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M %Z"], capture_output=True, text=True).stdout.strip()
    sh = pd.read_csv(DB7 / "shares_DB207.csv")
    nam = pd.read_csv(DB7 / "named_clusters.csv")
    exc = pd.read_csv(DB7 / "extents_clusters.csv")
    par_all = pd.read_csv(DB7 / "rup_parents_all.csv")
    par = par_all[par_all.arm == PRIMARY]
    eb = load_events(PRIMARY)
    e6 = load_events(PRIMARY, DB / PRIMARY / "seg_cut10")
    c6 = load_clusters(PRIMARY, DB / PRIMARY / "seg_cut10").set_index("cluster_id", drop=False)
    coast = read_coast()
    pb = pd.read_csv(AXES)
    L = e6[e6["set"] == "L"]                                               # as figs_DB206 (same L set, checked)
    axes = {s: SegAxis(L[L.seg == s]) for s in PAGE_SEGS}
    seg_d = {s: axes[s].d(L[L.seg == s].lon, L[L.seg == s].lat) for s in axes}
    pv = run_meta_times7()
    only = {}
    for x in [y for y in a.only.split(",") if y]:
        v, cid = x.split(":")
        only.setdefault(v, []).append(cid)
    V7, done, geoms, ev = {}, {}, [], {}
    for v in VAR7:
        d = DB7 / PRIMARY / v
        e = load_events(PRIMARY, d)
        c = load_clusters(PRIMARY, d)
        ev[v] = e
        circ = par[par.variant == v][["ID", "lon", "lat", "L_km", "M", "cluster_id"]]
        sel = c[c.seg.isin(PAGE_SEGS) & ((c.type_r1 == "swarm") | (c.type_r2 == "swarm"))].copy()
        paged = set(sel.cluster_id[sel.n_members >= N_MIN_PAGE])
        cix = c.set_index("cluster_id", drop=False)
        linked = (set(x for x in paged if same_page_db206(x, e, cix, e6, c6, circ)) if v == "seg_rup" else set())
        g3 = set(circ.cluster_id)                                          # clusters holding a parent with L > 10 km
        pdir = out / f"pages_{v}"
        pdir.mkdir(exist_ok=True)
        draw = sorted((paged - linked) | g3)
        files = {x: f"pages_{v}/{x}.png" for x in draw}
        files.update({x: f"../figs_DB206/pages/{x}.png" for x in linked})
        G.update(e=e, c=cix, axes=axes, seg_d=seg_d, coast=coast, pb=pb, out=out, pdir=pdir, tag=f"{v}, private",
                 abbr=True, fill_passes=2, circ=circ)
        geom = {x: geometry7(x) for x in draw}
        G["geom"] = geom
        for x in draw:
            geoms.append(dict(variant=v, **geom[x], page=files[x]))
        for x in sorted(linked):
            geoms.append(dict(variant=v, cluster_id=x, page=files[x]))
        todo = draw if not a.only else only.get(v, [])
        with Pool(a.nproc) as pool:
            done[v] = pool.map(page, todo, chunksize=4)
        G.pop("circ")
        per_seg = {s: dict(pages=int(sel[(sel.seg == s) & sel.cluster_id.isin(paged)].shape[0]),
                           listed=int(sel[(sel.seg == s) & ~sel.cluster_id.isin(paged)].shape[0])) for s in PAGE_SEGS}
        counts = dict(n_sel=len(sel), n_r1=int((sel.type_r1 == "swarm").sum()),
                      n_r2=int((sel.type_r2 == "swarm").sum()),
                      n_both=int(((sel.type_r1 == "swarm") & (sel.type_r2 == "swarm")).sum()), n_pages=len(paged),
                      n_listed=len(sel) - len(paged), n_linked=len(linked), n_drawn=len(draw), per_seg=per_seg)
        V7[v] = dict(sel=sel, paged=paged, linked=linked, files=files, counts=counts, c=cix, g3=g3, circ=circ,
                     ext=exc[(exc.arm == PRIMARY) & (exc.variant == v)].set_index("cluster_id"))
    G.pop("pdir")
    if a.only:
        print("pages:", done)
        return
    shown = fig_share_db207(sh, 1, out, "F1a_rule1_DB207.png") + fig_share_db207(sh, 2, out, "F1b_rule2_DB207.png")
    # before/after pages: stage A cluster in four states, all on the primary arm
    G.update(coast=coast, pb=pb)
    st_ev = {"seg_cut10": e6, "pool_rup": ev["pool_rup"], "seg_rup": ev["seg_rup"]}
    ba, ba_out = [], {}
    cases = [("BL 2015-06-01", "BA_BL-694_DB207.png", "BL", "Blanco 2015-06-01"),
             ("Gorda 2014-03-10", "BA_Gorda2014_DB207.png", "GP", "Gorda 2014-03-10 Mw 6.8 sequence"),
             ("BL 2012-10 swarm", "BA_BL-2012-10_DB207.png", "BL", "Blanco 2012-10 swarm")]
    for name, fn, seg, long in cases:
        q = nam[(nam.arm == PRIMARY) & (nam.name == name)].set_index("variant")
        rows = {s: q.loc[s] for s in BA7}
        cid0 = rows["before"].piece_cluster_id
        if pd.notna(rows["before"].anchor_ID):
            star = int(rows["before"].anchor_ID)
            slab = ("mainshock 2014-03-10, M %.2f" if seg == "GP" else "largest event, M %.2f") % rows["before"].anchor_M
        else:
            star = int(eb[eb.cluster_id == cid0].sort_values("M", kind="stable").ID.iloc[-1])
            slab = "largest event, M %.2f" % rows["before"].piece_Mmax
        ba_out[name] = ba_page7(out, fn, f"{cid0} ({long}), v4B places + v4B M: four states of its "
                                         f"{int(rows['before'].n_stageA)} events", eb, st_ev, rows, seg, star,
                                axes[seg], slab, par.drop_duplicates("ID"))
        r0, rs, rp, rr = rows["before"], rows["seg_cut10"], rows["pool_rup"], rows["seg_rup"]
        drawn = ba_out[name]["pool_rup"]["circles"]
        if drawn:
            pr = par.drop_duplicates("ID").set_index("ID").loc[drawn].reset_index()
            circ_txt = ("Dashed circles: radius L around " + " and ".join(
                f"the {r.seg} {str(r.utc)[:10]} event (M {r.M:.2f} in v4B M, L {r.L_km:.1f} km)"
                for r in pr.itertuples()) + ". L is the link reach of such a parent in the two rupture-cut states; "
                "the circles are drawn on the before and seg_cut10 maps too, for comparison. Links stay within a "
                "plate-boundary segment, so a circle reaches only events of its parent's own segment.")
        else:
            circ_txt = ("These maps hold no parent with L &gt; 10 km, so the rupture cut acts here as the flat "
                        "10 km cut.")
        def piece(r, s):
            return (f"{s}: {plural(r.n_pieces, 'cluster')} + {plural(r.n_singles, 'single')}, largest "
                    f"{r.piece_cluster_id} "
                    f"(n {int(r.piece_n_members)}, {100 * r.share_in_largest_piece:.1f} % of the events, span "
                    f"{r.piece_span_km:.1f} km, {r.piece_duration_days:.1f} days, rule 1 {r.piece_type1}, rule 2 "
                    f"{r.piece_type2})")
        anc = ""
        if pd.notna(rs.anchor_in_largest_piece) and not bool(rs.anchor_in_largest_piece):
            anc = (f" Under seg_cut10 the mainshock (star) is in {rs.anchor_cluster_id}, not in the largest cluster: "
                   f"n {int(rs.anchor_n_members)}, span {rs.anchor_span_km:.1f} km, rule 1 {rs.anchor_type1}, rule 2 "
                   f"{rs.anchor_type2}.")
        ba.append((fn, (f"Before and after: {cid0} ({long})",
                        f"The {int(r0.n_stageA)} events of the stage A cluster {cid0} in four states. Left column: "
                        f"pooled threshold; right column: each segment's own threshold. Top: before (no cut) and "
                        f"seg_cut10 (flat 10 km cut, D-B206); bottom: pool_rup and seg_rup (cut max(10 km, L), "
                        f"D-B207). Before: {cid0}, n {int(r0.piece_n_members)}, span {r0.piece_span_km:.1f} km "
                        f"(largest member-to-member distance), r90 {r0.piece_r90_km:.1f} km, "
                        f"{r0.piece_duration_days:.1f} days, rule 1 {r0.piece_type1}, rule 2 {r0.piece_type2}. "
                        f"{piece(rs, 'seg_cut10')}; {piece(rp, 'pool_rup')}; {piece(rr, 'seg_rup')}.{anc} Colour: the "
                        f"cluster that holds the event in that state, ranked by the number of these events it holds "
                        f"(six colours, then dark grey); light grey: singles. No cluster in these states holds events "
                        f"from outside {cid0}. Red star: the {slab}. {circ_txt} Small panels: distance along the "
                        f"{seg} axis against days since the cluster's first event (logarithmic beyond 1 day). Faint "
                        f"grey on the maps: the segment's other labelled events. Numbers in the titles and here from "
                        f"DB207/named_clusters.csv.")))
    g3 = []
    for gi, v in enumerate(VAR7):
        d = V7[v]
        for cid in sorted(d["g3"]):
            c = d["c"].loc[cid]
            x = d["ext"].loc[cid] if cid in d["ext"].index else None
            g3.append(dict(variant=v, c=c, x=x, file=d["files"][cid], shown=cid in d["paged"], group=gi + 1))
    pd.DataFrame(geoms).to_csv(out / "cluster_pages.csv", index=False)
    # checks: F1a/F1b primary values equal shares_DB207.csv (re-read) for both variants; pages = qualifying clusters
    # (drawn + linked); linked files exist; before/after joins reproduce named_clusters.csv pieces and singles
    s2 = pd.read_csv(DB7 / "shares_DB207.csv")
    s2 = s2[s2.arm == PRIMARY].set_index(["variant", "rule", "seg"])
    f = pd.DataFrame(shown).set_index(["variant", "rule", "seg"])
    dif = {f"{v}_rule{r}": float(np.max(np.abs(f.loc[(v, r)][["swarm", "lo", "hi"]].values
                                               - s2.loc[(v, r)].loc[f.loc[(v, r)].index,
                                                                    ["swarm", "swarm_lo", "swarm_hi"]].values)))
           for v in VAR7 for r in (1, 2)}
    nl = bool(all((f.loc[(v, 1)].n_L == s2.loc[(v, 1)].loc[f.loc[(v, 1)].index, "n_L"]).all() for v in VAR7))
    san = dict(f1_primary_max_abs_diff=dif, f1_n_L_equal=nl, f1_segments=int(len(f.loc[("pool_rup", 1)])),
               set_column_equal=bool(all((x["set"].values == eb["set"].values).all()
                                         and (x.ID.values == eb.ID.values).all()
                                         for x in [e6, ev["pool_rup"], ev["seg_rup"]])))
    for v in VAR7:
        dv = V7[v]
        n_png = len(list((out / f"pages_{v}").glob("*.png")))
        san[v] = dict(qualifying_n_ge_10=dv["counts"]["n_pages"], drawn=len(done[v]), linked=len(dv["linked"]),
                      drawn_qualifying=len(dv["paged"] - dv["linked"]), drawn_L_gt_10_only=len(dv["g3"] - dv["paged"]),
                      png_files=n_png, linked_files_exist=all((OUT_DB / "pages" / f"{x}.png").exists()
                                                              for x in dv["linked"]))
        san[v]["pages_equal_qualifying"] = bool(san[v]["drawn_qualifying"] + san[v]["linked"]
                                                == dv["counts"]["n_pages"] and len(done[v]) == n_png
                                                == san[v]["drawn_qualifying"] + san[v]["drawn_L_gt_10_only"])
    bsan = {}
    for name, _, _, _ in cases:
        q = nam[(nam.arm == PRIMARY) & (nam.name == name)].set_index("variant")
        bsan[name] = {s: dict(drawn=[ba_out[name][s]["n_pieces"], ba_out[name][s]["n_singles"],
                                     ba_out[name][s]["largest"]],
                              saved=[int(q.loc[s].n_pieces), int(q.loc[s].n_singles), str(q.loc[s].piece_cluster_id)],
                              outside=ba_out[name][s]["holder_members_outside_before"],
                              circles=ba_out[name][s]["circles"]) for s in BA7}
        bsan[name]["star_M"] = [ba_out[name]["star_M"], float(q.loc["before"].piece_Mmax)]
    san["before_after"] = bsan
    ok_ba = all(b[s]["drawn"] == b[s]["saved"] and b[s]["outside"] == 0 for b in bsan.values() for s in BA7)
    ok_ba = ok_ba and all(abs(b["star_M"][0] - b["star_M"][1]) < 1e-9 for b in bsan.values())
    san["ok"] = bool(max(dif.values()) < 1e-12 and nl and ok_ba and san["set_column_equal"]
                     and all(san[v]["pages_equal_qualifying"] and san[v]["linked_files_exist"] for v in VAR7))
    meta = dict(written=now, set="db207", script=str(Path(__file__).resolve()), script_md5=md5(__file__),
                code_commit=subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                                           capture_output=True, text=True).stdout.strip(),
                inputs={str(pth): md5(pth) for pth in
                        [DB7 / "shares_DB207.csv", DB7 / "named_clusters.csv", DB7 / "extents_clusters.csv",
                         DB7 / "rup_parents_all.csv"]
                        + [DB7 / PRIMARY / v / fn for v in VAR7 for fn in ("clusters.csv", "events_labels.parquet")]
                        + [DB / PRIMARY / "seg_cut10" / "clusters.csv", DB / PRIMARY / "seg_cut10" / "events_labels.parquet",
                           A / PRIMARY / "events_labels.parquet", INPUTS[PRIMARY], AXES, COAST]},
                input_runs=pv, page_rule=(f"pool_rup and seg_rup clusters typed swarm under rule 1 or 2 with n_members "
                                          f">= {N_MIN_PAGE}, plus clusters holding a parent with L > 10 km; seg_rup "
                                          f"pages identical to D-B206 seg_cut10 pages are linked"),
                counts={v: V7[v]["counts"] for v in VAR7}, sanity=san,
                style=dict(dpi=DPI, font_pt=FONT, F1=[13, 13], BA=[13, 18], page=[13, 8]),
                privacy="private-unpublished: v4B McBrearty's, v6.3 unpublished; local only")
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    write_index_db207(out, sh, V7, par_all, now, pv, ba, g3)
    print(json.dumps(dict(counts={v: V7[v]["counts"] for v in VAR7}, sanity=san), indent=1, default=str))


# --set db208: final figures (D-B208, PI 2026-12-15 15:23): seg_rup labels (each segment's own threshold, link cut
# max(10 km, L(M_parent))), both typing rules side by side, no ETAS, the Fortuna 2014 stream labelled "persistent
# source" (PS) by the written rule (RULES_minimal 10, 9af5806a). Plots saved tables of minimal/FINAL_DB208/ (and
# DB207, DB206, stage A for the earlier states) only.
D8 = MIN / "FINAL_DB208"
OUT_D8 = D8 / "figs"
ORDER8 = [("hot", ["BL", "GR", "JR", "EXR"]), ("cold", ["GP", "MFZ", "MTJ", "GS", "GS_noFortuna"]),
          ("known", ["AX", "MSH"])]
SHORT8 = dict(SHORT, GS_noFortuna="GS, no\nFortuna")
STATES8 = {"before": ("stage A: pooled threshold, no cut", "#56b4e9", "s", 10.0, 2.6),
           "pool_rup": ("pool_rup: pooled threshold, cut max(10 km, L)", "#e69f00", "D", 10.0, 2.6),
           "seg_rup": ("seg_rup (D-B207): own threshold, same cut", "#009e73", "^", 11.0, 2.6),
           "final": ("final (D-B208): seg_rup + persistent source", "#0d2a6b", "o", 14.0, 5.0)}
LAB8 = {"swarm": ("swarm", "#0072B2"), "mainshock-aftershock": ("mainshock-aftershock", "#D55E00"),
        "multiplet": ("multiplet", "#CC79A7"), "background": ("background (single)", "#9a9a9a"),
        "persistent source": ("persistent source (PS)", "#009E73")}
BA8 = dict(BA7, seg_rup="final, D-B208 (equals seg_rup here)")
ABBR["persistent source"] = "PS"                 # only final (db208) tables carry this type


def panel8(ax, series, legend, ps_note=None, short=None):
    """One panel: per segment, the series side by side (arms or states), bootstrap bar, grey tick = shuffled level
    (not drawn for GS_noFortuna: its shuffles were not rerun). series: list of (key, label, colour, marker, ms, lw,
    table indexed by seg). Returns the drawn values."""
    shown, top, x0, ticks, labels, heads = [], 0.0, 0, [], [], []
    k0 = (len(series) - 1) / 2.0
    wid = 0.8 / len(series)
    p0 = series[-1][6] if series[-1][0] == "final" else series[0][6]          # n and flags from the primary/final
    for g, segs in ORDER8:
        start = x0
        for seg in segs:
            for k, (key, lab, col, mk, ms, lw, t) in enumerate(series):
                if seg not in t.index:
                    continue
                r = t.loc[seg]
                xx = x0 + (k - k0) * wid
                v, lo, hi = 100 * r.swarm, 100 * r.swarm_lo, 100 * r.swarm_hi
                prim = (k == 0 and key == PRIMARY) or key == "final"
                ax.plot([xx, xx], [lo, hi], color=col, lw=lw, solid_capstyle="round", alpha=1.0 if prim else 0.85,
                        zorder=3 if prim else 2)
                ax.plot(xx, v, mk, color=col, ms=ms, mec="white", mew=1.2, ls="",
                        label=lab if (legend and x0 == 0) else None, zorder=4 if prim else 3)
                top = max(top, hi)
                sh_drawn = np.nan
                if seg != "GS_noFortuna" and pd.notna(r.shuf_swarm_median):
                    ax.plot(xx, 100 * r.shuf_swarm_median, marker="_", ms=20, mew=3.0, color=SHUF_C, ls="", zorder=5,
                            label="shuffled level" if (legend and x0 == 0 and k == 0) else None)
                    top = max(top, 100 * r.shuf_swarm_median)
                    sh_drawn = float(r.shuf_swarm_median)
                shown.append(dict(series=key, seg=seg, swarm=float(r.swarm), lo=float(r.swarm_lo),
                                  hi=float(r.swarm_hi), shuf_drawn=sh_drawn, n_L=int(r.n_L),
                                  unstable=bool(r.flag_unstable)))
            pr = p0.loc[seg]
            ticks.append(x0)
            labels.append(f"{(short or SHORT8)[seg]}\nn {int(pr.n_L):,}" + ("\nunstable" if bool(pr.flag_unstable)
                                                                            else ""))
            x0 += 1
        heads.append(((start + x0 - 1) / 2, GROUP[g]))
        if g != ORDER8[-1][0]:
            ax.axvline(x0 - 0.5, color=GRID, lw=1.5)
    ax.set_xticks(ticks, labels, fontsize=14)
    ax.set_ylabel("Swarm share (%)")
    return shown, top, x0, heads


def finish8(ax, x0, heads, top, title, note=None, note_xy=(0.405, 0.60)):
    ytop = share_axes(ax, x0, top)
    for xh, txt in heads:
        ax.text(xh, ytop * 1.04, txt, ha="center", va="bottom", color=INK, fontsize=16, weight="bold")
    ax.set_title(title, loc="left", fontsize=17)
    if note:
        ax.text(*note_xy, note, transform=ax.transAxes, ha="left", va="top", fontsize=14, color=INK,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID, lw=1.2), zorder=6)


def ps_note8(fs, rule):
    rows = []
    for a, (lab, *_r) in ARMS.items():
        r = fs[(fs.arm == a) & (fs.seg == "GS") & (fs.rule == rule)].iloc[0]
        rows.append(f"{lab}: {100 * r['persistent-source']:.1f} % "
                    f"[{100 * r['persistent-source_lo']:.1f}, {100 * r['persistent-source_hi']:.1f}]")
    return "Gorda slab (GS), persistent-source share:\n" + "\n".join(rows)


def fig_share_db208(fs, rule, out, fname):
    """Final labels, one rule: four arms side by side per segment (primary most prominent), GS and GS without
    Fortuna side by side, the GS persistent-source share in a note."""
    fig, ax = plt.subplots(figsize=(13, 7.5), layout="constrained")
    series = []
    for a, (lab, col, mk, ms, lw) in ARMS.items():
        series.append((a, lab, col, mk, ms, lw, fs[(fs.arm == a) & (fs.rule == rule)].set_index("seg")))
    shown, top, x0, heads = panel8(ax, series, legend=True)
    finish8(ax, x0, heads, top, f"Rule {rule}, final labels (D-B208): swarm share per segment", ps_note8(fs, rule))
    fig.legend(loc="outside upper center", ncol=3, frameon=False, handlelength=1.2, columnspacing=1.6)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    return [dict(figure=fname, rule=rule, arm=x.pop("series"), **x) for x in shown]


def fig_states_db208(fs, s7, out, fname):
    """Primary arm, four states per segment (stage A, pool_rup, seg_rup, final), rule 1 and rule 2 panels."""
    fig, axs = plt.subplots(2, 1, figsize=(13, 13), layout="constrained")
    shown, res = [], []
    for i, (ax, rule) in enumerate(zip(axs, (1, 2))):
        series = []
        for st, (lab, col, mk, ms, lw) in STATES8.items():
            if st == "final":
                t = fs[(fs.arm == PRIMARY) & (fs.rule == rule)].set_index("seg")
            else:
                t = s7[(s7.arm == PRIMARY) & (s7.variant == st) & (s7.rule == rule)].set_index("seg")
            series.append((st, lab, col, mk, ms, lw, t))
        s, top, x0, heads = panel8(ax, series, legend=(i == 0))
        shown += [dict(figure=fname, rule=rule, arm=PRIMARY, state=x.pop("series"), **x) for x in s]
        res.append((ax, x0, heads, top, f"({'ab'[i]}) Rule {rule}, v4B places + v4B M: four states"))
    top = max(r[3] for r in res)
    for ax, x0, heads, _, ttl in res:
        finish8(ax, x0, heads, top, ttl)
    fig.legend(loc="outside upper center", ncol=2, frameon=False, handlelength=1.2, columnspacing=1.6)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    return shown


def load_clusters8(arm, d):
    """Final clusters.csv: rule 2 typing must equal n_members >= 5 and mean leaf depth >= 5 on every cluster that
    is not a persistent source; the PS clusters carry their D-B207 types in *_db207, checked the same way."""
    c = pd.read_csv(Path(d) / "clusters.csv")
    c["type_r1"] = c["type"]
    r2 = np.where(c.n_members < 5, "multiplet", np.where(c.mean_leaf_depth >= 5.0, "swarm", "mainshock-aftershock"))
    ps = c.persistent_source.astype(bool).values
    if not ((c.type_r2.values == r2) | ps).all() or not (c.type_r2_db207.values[ps] == r2[ps]).all():
        raise SystemExit(f"rule 2 typing in {d} differs from n_members >= 5 and mean leaf depth >= 5")
    if not ((c.type.values == c.type_db207.values) | ps).all():
        raise SystemExit(f"rule 1 types in {d} changed outside the persistent-source clusters")
    c["t0"] = pd.to_datetime(c.t_first_utc.str[:26])
    return c


def fortuna_page8(out, fname, ev, ps, pt, r_km, t0, t1):
    """Fortuna stream: primary arm map (5 km circle of the rule), distance-, depth- and M-time panels coloured by
    the rule-1 final label (PS events edged black, PS clusters boxed in time); second row, the four arms."""
    lat0, lon0 = pt
    cl = np.cos(np.radians(lat0))

    def dist(e):
        return np.hypot((e.lon.values - lon0) * KM * cl, (e.lat.values - lat0) * KM)

    sel = {}
    for a, e in ev.items():
        e = e[(e["set"] == "L") & (e.t >= t0) & (e.t <= t1)].copy()
        e["dist"] = dist(e)
        e = e[(e.dist <= r_km) | e.persistent_source.astype(bool)].sort_values("M", kind="stable")
        sel[a] = e
    fig = plt.figure(figsize=(13, 17.5), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[3.0, 1.25], hspace=0.02)
    gs = top.add_gridspec(3, 2, width_ratios=[1.0, 1.25])
    am = top.add_subplot(gs[0:2, 0])
    lax = top.add_subplot(gs[2, 0])
    lax.axis("off")
    ad = top.add_subplot(gs[0, 1])
    az = top.add_subplot(gs[1, 1], sharex=ad)
    aM = top.add_subplot(gs[2, 1], sharex=ad)
    bx = bot.subplots(1, 4, sharex=True, sharey=True)
    e = sel[PRIMARY]
    cols = [LAB8[x][1] if x in LAB8 else "#000000" for x in e.label]
    edge = np.where(e.persistent_source.astype(bool), "#000000", "white")
    Mlo = float(e.M.min())
    size = np.clip(16 + 30 * (e.M.values - Mlo), 16, 220)
    am.scatter(e.lon, e.lat, s=size, c=cols, edgecolors=edge, lw=0.6, zorder=3)
    th = np.linspace(0, 2 * np.pi, 361)
    am.plot(lon0 + r_km * np.cos(th) / (KM * cl), lat0 + r_km * np.sin(th) / KM, color=CIRC_C, lw=2.0, ls=(0, (5, 3)),
            zorder=4)
    am.plot(lon0, lat0, marker="+", ms=22, mew=3, color=CIRC_C, zorder=5)
    for co in G["coast"]:
        am.plot(co[:, 0], co[:, 1], color=INK2, lw=0.8)
    w = max(r_km + 3.0, float(e.dist.max()) + 1.0)
    am.set_xlim(lon0 - w / (KM * cl), lon0 + w / (KM * cl))
    am.set_ylim(lat0 - w / KM, lat0 + w / KM)
    am.set_aspect(1.0 / cl, adjustable="box")
    am.xaxis.set_major_locator(MaxNLocator(4))
    am.set_xlabel("Longitude (degrees)")
    am.set_ylabel("Latitude (degrees)")
    am.set_title("(a) Map, v4B places + v4B M", loc="left", fontsize=16)
    for ax, col_, ylab, ttl in ((ad, "dist", "Distance (km)", "(b) Distance from the rule's point"),
                                (az, "depth_catalog_km", "Depth (km)", "(c) Catalog depth (described only)"),
                                (aM, "M", "Magnitude", "(d) Magnitude, v4B M")):
        ax.scatter(e.t, e[col_], s=size * 0.6, c=cols, edgecolors=edge, lw=0.5, zorder=3)
        ax.set_ylabel(ylab)
        ax.set_title(ttl, loc="left", fontsize=16)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    az.invert_yaxis()
    loc = mdates.MonthLocator(bymonth=[2, 4, 6, 8, 10, 12])
    for ax in (ad, az, aM):
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ad.set_xlim(t0, t1)
    ymax = max(float(x.dist.max()) for x in sel.values()) + 0.6

    def boxes(ax, a, e, fs=14):
        q = ps[ps.arm == a].sort_values("t_first_utc")
        for i, r in enumerate(q.itertuples()):
            m = e[e.cluster_id == r.cluster_id]
            if m.empty:
                continue
            x0_, x1_ = mdates.date2num(m.t.min()), mdates.date2num(m.t.max())
            y0_, y1_ = float(m.dist.min()) - 0.1, float(m.dist.max()) + 0.1
            ax.add_patch(plt.Rectangle((x0_, y0_), max(x1_ - x0_, 1.0), y1_ - y0_, fill=False, ec="#000000", lw=1.6,
                                       zorder=6))
            ax.text(x0_, ymax + 2.55 - (i % 3) * 0.85, r.cluster_id.split("-")[1], fontsize=fs, ha="left", va="top",
                    color="#000000", zorder=7, path_effects=[pe.withStroke(linewidth=3, foreground="white")])

    boxes(ad, PRIMARY, e)
    ad.set_ylim(-0.2, ymax + 2.7)
    for ax, (a, (lab, *_r)) in zip(bx, ARMS.items()):
        x = sel[a]
        c2 = [LAB8[v][1] if v in LAB8 else "#000000" for v in x.label]
        ed = np.where(x.persistent_source.astype(bool), "#000000", "white")
        s2 = np.clip(10 + 20 * (x.M.values - float(x.M.min())), 10, 120)
        ax.scatter(x.t, x.dist, s=s2, c=c2, edgecolors=ed, lw=0.4, zorder=3)
        boxes(ax, a, x)
        n_ps = int((ps.arm == a).sum())
        ax.set_title(f"{lab.replace(' (primary)', '')}\n{n_ps} PS clusters", loc="left", fontsize=14)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3, 7, 11]))
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    bx[0].set_ylabel("Distance (km)")
    bx[0].set_ylim(-0.2, ymax + 2.7)
    bx[0].set_xlim(t0, t1)
    bot.suptitle("(e) Final labels on the four arms: distance from the point against time", x=0.01, ha="left",
                 fontsize=16)
    h = [plt.Line2D([], [], ls="", marker="o", ms=12, mfc=c, mec="white", label=l) for l, c in LAB8.values()]
    h += [plt.Line2D([], [], ls="", marker="o", ms=12, mfc=LAB8["persistent source"][1], mec="#000000", mew=1.2,
                     label="PS event (black edge)"),
          plt.Rectangle((0, 0), 1, 1, fill=False, ec="#000000", lw=1.6, label="PS cluster: time and distance extent"),
          plt.Line2D([], [], color=CIRC_C, lw=2.0, ls=(0, (5, 3)), label=f"{r_km:.0f} km of the rule's point")]
    lax.legend(handles=h, loc="center", ncol=1, frameon=False, fontsize=14,
               title="Colour: final rule-1 label\nnumbers above boxes: PS ids (GS-...)")
    fig.suptitle(f"Fortuna stream ({lat0:.2f} N, {-lon0:.2f} W), {t0:%Y-%m-%d} to {t1:%Y-%m-%d}: final labels",
                 x=0.005, ha="left", fontsize=17)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    res = {}
    for a, x in sel.items():
        b = ev[a][(ev[a]["set"] == "L") & (ev[a].t >= pd.Timestamp("2014-02-01")) & (ev[a].t < pd.Timestamp("2014-11-01"))]
        bd = dist(b) <= r_km
        res[a] = dict(n_drawn=len(x), n_ps_drawn=int(x.persistent_source.sum()),
                      n_ps_total=int(ev[a].persistent_source.sum()), box_FebOct_L=int(bd.sum()),
                      box_FebOct_ps=int(b.persistent_source.values[bd].sum()),
                      ps_outside_box=int(ev[a].persistent_source.sum()) - int(b.persistent_source.values[bd].sum()))
    return res


def main_db208(a):
    os.umask(0o077)                                            # dirs 700, files 600
    out = Path(a.out) if a.out else OUT_D8
    (out / "pages").mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    os.chmod(out / "pages", 0o700)
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M %Z"], capture_output=True, text=True).stdout.strip()
    fs = pd.read_csv(D8 / "final_shares.csv")
    s7 = pd.read_csv(DB7 / "shares_DB207.csv")
    nam = pd.read_csv(DB7 / "named_clusters.csv")
    exc = pd.read_csv(DB7 / "extents_clusters.csv")
    ps = pd.read_csv(D8 / "persistent_sources.csv")
    fm = json.loads((D8 / "final_meta.json").read_text())
    par_all = pd.read_csv(DB7 / "rup_parents_all.csv")
    par = par_all[(par_all.arm == PRIMARY) & (par_all.variant == "seg_rup")]
    coast = read_coast()
    pb = pd.read_csv(AXES)
    G.update(coast=coast, pb=pb)
    ev = {x: load_events(x, D8 / x) for x in ARMS}
    for x, e in ev.items():                                     # parquet lon/lat equal the runner input (joined)
        e7 = pd.read_parquet(DB7 / x / "seg_rup" / "events_labels.parquet", columns=["ID", "cluster_id"])
        if not ((e.ID.values == e7.ID.values).all() and (e.cluster_id.fillna("") == e7.cluster_id.fillna("")).all()):
            raise SystemExit(f"{x}: final cluster ids differ from DB207 seg_rup")
    e = ev[PRIMARY]
    c = load_clusters8(PRIMARY, D8 / PRIMARY)
    e6 = load_events(PRIMARY, DB / PRIMARY / "seg_cut10")
    eb = load_events(PRIMARY)
    L = e6[e6["set"] == "L"]
    axes = {s: SegAxis(L[L.seg == s]) for s in PAGE_SEGS}
    seg_d = {s: axes[s].d(L[L.seg == s].lon, L[L.seg == s].lat) for s in axes}
    sel = c[c.seg.isin(PAGE_SEGS) & ((c.type_r1 == "swarm") | (c.type_r2 == "swarm"))].copy()
    paged_sw = set(sel.cluster_id[sel.n_members >= N_MIN_PAGE])
    paged_ps = set(c.cluster_id[c.persistent_source.astype(bool)])
    paged_L = set(par.cluster_id)
    draw = sorted(paged_sw | paged_ps | paged_L)
    cix = c.set_index("cluster_id", drop=False)
    G.update(e=e, c=cix, axes=axes, seg_d=seg_d, out=out, pdir=out / "pages", tag="final D-B208, private",
             abbr=True, fill_passes=2, circ=par[["ID", "lon", "lat", "L_km", "M", "cluster_id"]], ps_line=True)
    geom = {x: geometry7(x) for x in draw}
    G["geom"] = geom
    todo = draw if not a.only else a.only.split(",")
    with Pool(a.nproc) as pool:
        done = pool.map(page, todo, chunksize=4)
    for k in ("circ", "pdir", "ps_line"):
        G.pop(k)
    if a.only:
        print("pages:", done)
        return
    plotted = (fig_share_db208(fs, 1, out, "F1a_rule1_final.png") + fig_share_db208(fs, 2, out, "F1b_rule2_final.png"))
    plotted_c = fig_states_db208(fs, s7, out, "F1c_states_final.png")
    # before/after pages (layout of figs_DB207; bottom right = final, equal to seg_rup at these clusters)
    st_ev = {"seg_cut10": e6, "pool_rup": load_events(PRIMARY, DB7 / PRIMARY / "pool_rup"), "seg_rup": e}
    cases = [("BL 2015-06-01", "BA_BL-694_final.png", "BL", "Blanco 2015-06-01"),
             ("Gorda 2014-03-10", "BA_Gorda2014_final.png", "GP", "Gorda 2014-03-10 Mw 6.8 sequence"),
             ("BL 2012-10 swarm", "BA_BL-2012-10_final.png", "BL", "Blanco 2012-10 swarm")]
    ba, ba_out = [], {}
    for name, fn, seg, long in cases:
        q = nam[(nam.arm == PRIMARY) & (nam.name == name)].set_index("variant")
        rows = {s: q.loc[s] for s in BA7}
        cid0 = rows["before"].piece_cluster_id
        if pd.notna(rows["before"].anchor_ID):
            star = int(rows["before"].anchor_ID)
            slab = ("mainshock 2014-03-10, M %.2f" if seg == "GP" else "largest event, M %.2f") % rows["before"].anchor_M
        else:
            star = int(eb[eb.cluster_id == cid0].sort_values("M", kind="stable").ID.iloc[-1])
            slab = "largest event, M %.2f" % rows["before"].piece_Mmax
        ba_out[name] = ba_page7(out, fn, f"{cid0} ({long}), v4B places + v4B M: four states of its "
                                         f"{int(rows['before'].n_stageA)} events", eb, st_ev, rows, seg, star,
                                axes[seg], slab, par_all[par_all.arm == PRIMARY].drop_duplicates("ID"), names=BA8)
        ba.append((fn, name, cid0, long, rows, slab))
    fort = fortuna_page8(out, "Fortuna_stream_final.png", ev, ps, tuple(fm["fortuna_rule"]["point"]),
                         float(fm["fortuna_rule"]["radius_km"]), pd.Timestamp("2014-02-01"),
                         pd.Timestamp("2015-02-07"))
    # checks: plotted F1a/F1b values equal final_shares.csv; F1c earlier states equal shares_DB207.csv; pages equal
    # the selection; before/after joins equal named_clusters.csv; Fortuna page holds every PS event
    pv = pd.DataFrame(plotted + plotted_c)
    pv.to_csv(out / "plotted_values.csv", index=False)
    ref = fs.set_index(["arm", "seg", "rule"])
    f1 = pv[pv.figure.str.startswith("F1a") | pv.figure.str.startswith("F1b")]
    rr = ref.loc[list(zip(f1.arm, f1.seg, f1.rule))]
    d_sw = float(np.max(np.abs(f1[["swarm", "lo", "hi"]].values - rr[["swarm", "swarm_lo", "swarm_hi"]].values)))
    dr = f1.shuf_drawn.notna().values
    d_sh = float(np.max(np.abs(f1.shuf_drawn.values[dr] - rr.shuf_swarm_median.values[dr])))
    n_ok = bool((f1.n_L.values == rr.n_L.values).all() and (f1.unstable.values == rr.flag_unstable.values).all())
    noshuf = sorted(set(f1.seg[~f1.shuf_drawn.notna()]))
    fc = pv[pv.figure.str.startswith("F1c")]
    r7 = s7.set_index(["arm", "variant", "seg", "rule"])
    d_c = 0.0
    for r in fc.itertuples():
        t = ref.loc[(PRIMARY, r.seg, r.rule)] if r.state == "final" else r7.loc[(PRIMARY, r.state, r.seg, r.rule)]
        d_c = max(d_c, abs(r.swarm - t.swarm), abs(r.lo - t.swarm_lo), abs(r.hi - t.swarm_hi))
    ok_ba = all(ba_out[n][s]["n_pieces"] == int(nam[(nam.arm == PRIMARY) & (nam.name == n) & (nam.variant == s)]
                                                    .n_pieces.iloc[0])
                and ba_out[n][s]["largest"] == str(nam[(nam.arm == PRIMARY) & (nam.name == n) & (nam.variant == s)]
                                                   .piece_cluster_id.iloc[0])
                and ba_out[n][s]["holder_members_outside_before"] == 0 for n in ba_out for s in BA7)
    n_png = len(list((out / "pages").glob("*.png")))
    ps_c = ps[ps.arm == PRIMARY].cluster_id
    san = dict(f1_rows=len(f1), f1_max_abs_diff_swarm_lo_hi=d_sw, f1_max_abs_diff_shuffled=d_sh, f1_n_and_flags_equal=n_ok,
               shuffled_not_drawn=noshuf, f1c_rows=len(fc), f1c_max_abs_diff=d_c, pages_written=len(done),
               pages_expected=len(draw), png_files=n_png, swarm_pages=len(paged_sw), ps_pages=len(paged_ps),
               L_parent_pages_only=len(paged_L - paged_sw - paged_ps),
               ps_pages_equal_table=sorted(paged_ps) == sorted(ps_c), before_after_equal_named=ok_ba,
               fortuna=fort, fortuna_all_ps_drawn=all(v["n_ps_drawn"] == v["n_ps_total"] for v in fort.values()))
    san["ok"] = bool(d_sw < 1e-12 and d_sh < 1e-12 and n_ok and d_c < 1e-12 and len(done) == len(draw) == n_png
                     and san["ps_pages_equal_table"] and ok_ba and san["fortuna_all_ps_drawn"])
    rows = []
    for x in draw:
        g = dict(geom[x])
        g.update(swarm_page=x in paged_sw, ps_page=x in paged_ps, L_parent_page=x in paged_L)
        rows.append(g)
    pd.DataFrame(rows).to_csv(out / "cluster_pages.csv", index=False)
    meta = dict(written=now, set="db208", script=str(Path(__file__).resolve()), script_md5=md5(__file__),
                code_commit=subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                                           capture_output=True, text=True).stdout.strip(),
                inputs={str(pth): md5(pth) for pth in
                        [D8 / "final_shares.csv", D8 / "persistent_sources.csv", D8 / "final_meta.json",
                         DB7 / "shares_DB207.csv", DB7 / "named_clusters.csv", DB7 / "extents_clusters.csv",
                         DB7 / "rup_parents_all.csv", DB7 / PRIMARY / "pool_rup" / "events_labels.parquet",
                         DB / PRIMARY / "seg_cut10" / "events_labels.parquet", A / PRIMARY / "events_labels.parquet",
                         AXES, COAST]
                        + [D8 / x / fn for x in ARMS for fn in ("events_labels.parquet", "clusters.csv")]
                        + [INPUTS[x] for x in ARMS]},
                final_meta=dict(written=fm["written"], code_commit=fm["code_commit"][:8]),
                page_rule=(f"final clusters typed swarm under rule 1 or 2 with n_members >= {N_MIN_PAGE} in nine "
                           f"segments, the persistent-source clusters, and clusters holding a parent with L > 10 km"),
                sanity=san, style=dict(dpi=DPI, font_pt=FONT, F1ab=[13, 7.5], F1c=[13, 13], BA=[13, 18],
                                       fortuna=[13, 17.5], page=[13, 8]),
                privacy="private-unpublished: v4B McBrearty's, v6.3 unpublished; local only")
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    write_index_db208(out, fs, s7, ps, fm, c, sel, paged_sw, paged_ps, paged_L, exc, ba, now, san)
    print(json.dumps(dict(sanity=san), indent=1, default=str))


def write_index_db208(out, fs, s7, ps, fm, c, sel, paged_sw, paged_ps, paged_L, exc, ba, now, san):
    an = {a: lab.replace(" (primary)", "") for a, (lab, *_r) in ARMS.items()}
    p = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Swarm share, final labels (D-B208): figures "
         f"(private)</title><style>{CSS}</style></head><body>",
         "<p class='priv'>Private: v4B is McBrearty's (unpublished), v6.3 is unpublished; local file only; "
         "no event table</p>",
         "<h1>Swarm share per segment, final labels (D-B208)</h1>"]
    rp = fm["fortuna_rule"]
    lat0, lon0 = rp["point"]
    q = ps.groupby("arm", sort=False)
    npc = {a: int(len(g)) for a, g in q}
    nev = {a: int(g.n_L.sum()) for a, g in q}
    ma1 = [f"{a} {r.cluster_id}" for r in ps.itertuples() for a in [r.arm] if r.type_rule1_before != "swarm"]
    ma2 = [f"{a} {r.cluster_id}" for r in ps.itertuples() for a in [r.arm]
           if r.type_rule2_before != "swarm" and r.type_rule1_before == "swarm"]
    gs = {(r.arm, r.rule): r for r in fs[fs.seg == "GS"].itertuples()}
    ax_ = {(r.arm, r.rule): r for r in fs[fs.seg == "AX"].itertuples()}
    d208 = ("<b>D-B208</b> (PI, 2026-12-15 15:23 PST; answers Q-P, Q-T and Q-E; RULES_minimal.md section 10, "
            "commit 9af5806a). The primary configuration is seg_rup: each plate-boundary segment's own threshold and "
            "a link cut of max(10 km, L(M<sub>parent</sub>)), L the Wells and Coppersmith (1994) subsurface rupture "
            "length (doi:10.1785/BSSA0840040974). Both typing rules are shown side by side; neither is chosen. No ETAS "
            "share. The pooled-threshold result is a supplement table (FINAL_DB208/supplement_pooled.csv), not a "
            "panel here. Primary arm: v4B places + v4B M (McBrearty); checks: v4B places + v6.1 M, v6.3, v6.1.")
    frule = (f"<b>Fortuna rule</b> (RULES_minimal.md section 10, commit 9af5806a): the GS clusters with at least "
             f"{rp['n_L_min']} labelled events, a median epicentre of the members within {rp['radius_km']:.0f} km of "
             f"{lat0:.2f} N, {-lon0:.2f} W, and a first event from {rp['first_event'][0]} to {rp['first_event'][1]} "
             f"are labelled persistent source (PS), neither swarm nor mainshock-aftershock. Nothing else is "
             f"relabelled. The rule takes " + ", ".join(f"{npc[a]} pieces ({nev[a]} labelled events) on {an[a]}"
                                                      for a in ARMS)
             + ". Pieces typed mainshock-aftershock before the relabel: under both rules "
             + ", ".join(ma1) + "; under rule 2 only " + ", ".join(ma2) + " (persistent_sources.csv).")
    shuf = (f"<b>Shuffled level at GS.</b> The grey tick at GS is the median of the 20 D-B207 seg_rup time shuffles; "
            f"the Fortuna events are not relabelled in them and the shuffles were not rerun, so the GS shuffled level "
            f"still includes the Fortuna events (rule 1: " + ", ".join(f"{100 * gs[(a, 1)].shuf_swarm_median:.1f} %"
                                                                       for a in ARMS)
            + " on the four arms). GS without Fortuna has no shuffled level of its own; no grey tick is drawn there.")
    axs = ("<b>AX.</b> The real swarm share sits below the shuffled level on 4 of 4 arms under both rules: rule 1 "
           + "; ".join(f"{an[a]} {100 * ax_[(a, 1)].swarm:.1f} % against {100 * ax_[(a, 1)].shuf_swarm_median:.1f} %"
                       for a in ARMS)
           + "; rule 2 " + "; ".join(f"{an[a]} {100 * ax_[(a, 2)].swarm:.1f} % against "
                                     f"{100 * ax_[(a, 2)].shuf_swarm_median:.1f} %" for a in ARMS) + ".")
    none = "Intervals and counts only: no p-value, test or verdict (D-B187). Completeness (Mc) is in Methods only."
    p.append(f"<p>{d208}</p><p>{frule}</p><p>{shuf}</p><p>{axs}</p><p>{none} These pages plot saved tables of "
             f"minimal/FINAL_DB208/ (written {html.escape(fm['written'])}, code {fm['code_commit'][:8]}); earlier "
             f"states from minimal/DB207/shares_DB207.csv. Index written {html.escape(now)}.</p>")
    bs_def = ("<b>Dot</b>: share of the segment's labelled events in clusters typed swarm. <b>Bar</b>: 2.5-97.5 % of "
              "1,000 cluster-bootstrap draws (clusters and single events resampled as units). <b>Grey tick</b>: median "
              "swarm share of 20 catalogs with times shuffled within each segment and epoch (D-B207 seg_rup "
              "shuffles; a reference level). Segments with fewer than 100 labelled events are marked unstable under "
              "their name.")
    seglist = ("BL Blanco transform, GR Gorda Ridge, JR Juan de Fuca Ridge, EXR Explorer Ridge, GP Gorda plate "
               "interior, MFZ Mendocino fracture zone, MTJ Mendocino triple junction, GS Gorda slab (with the Fortuna "
               "events as their own PS class), GS without Fortuna (the PS events removed from the labelled set, "
               "shares and bootstrap recomputed), AX Axial Seamount, MSH Mount St. Helens")
    unst = fs[(fs.rule == 1) & fs.flag_unstable.astype(bool)]
    ulist = "; ".join(f"{r.arm} {r.seg} (n {int(r.n_L)})" for r in unst.itertuples())
    src = (f"Source: FINAL_DB208/final_shares.csv (md5 {md5(D8 / 'final_shares.csv')[:8]}); plotted values in "
           f"plotted_values.csv (equal to the source: largest difference {san['f1_max_abs_diff_swarm_lo_hi']:.1g}).")
    for k, (rule, fn) in enumerate([(1, "F1a_rule1_final.png"), (2, "F1b_rule2_final.png")]):
        pr = fs[(fs.arm == PRIMARY) & (fs.rule == rule)].set_index("seg")
        p.append(f"<h2>F1{'ab'[k]}. Swarm share per segment, rule {rule}, final labels</h2><img src='{fn}'>")
        p.append(f"<p class='cap'>D-B208 primary configuration (seg_rup), rule {rule}. {bs_def} Arms, left to right "
                 f"within each segment: v4B places + v4B M (primary, large dark-blue dots), v4B places + v6.1 M "
                 f"(light-blue diamonds), v6.3 (orange squares), v6.1 (green triangles); side by side, not pooled. n "
                 f"under each segment: labelled events on the primary arm. GS and GS without Fortuna stand side by "
                 f"side; the box gives the GS persistent-source share [2.5, 97.5 %] per arm. Primary arm, rule {rule}: "
                 f"GS {100 * pr.loc['GS'].swarm:.1f} % [{100 * pr.loc['GS'].swarm_lo:.1f}, "
                 f"{100 * pr.loc['GS'].swarm_hi:.1f}], GS without Fortuna {100 * pr.loc['GS_noFortuna'].swarm:.1f} % "
                 f"[{100 * pr.loc['GS_noFortuna'].swarm_lo:.1f}, {100 * pr.loc['GS_noFortuna'].swarm_hi:.1f}], BL "
                 f"{100 * pr.loc['BL'].swarm:.1f} % [{100 * pr.loc['BL'].swarm_lo:.1f}, {100 * pr.loc['BL'].swarm_hi:.1f}]"
                 f". The GS grey tick includes the Fortuna events (shuffles not rerun). At AX the real share sits "
                 f"below the shuffled level on 4 of 4 arms (values above). Unstable (n_L below 100): {ulist}. SOV and "
                 f"the outgroups EXP and JP are not drawn; their rows are in final_shares.csv. Segments: {seglist}. "
                 f"{src}</p>")
    p0 = {st: s7[(s7.arm == PRIMARY) & (s7.variant == st) & (s7.rule == 1)].set_index("seg") for st in
          ("before", "pool_rup", "seg_rup")}
    f1p = fs[(fs.arm == PRIMARY) & (fs.rule == 1)].set_index("seg")
    p.append("<h2>F1c. Four states, v4B places + v4B M, rule 1 (a) and rule 2 (b)</h2><img src='F1c_states_final.png'>")
    p.append(f"<p class='cap'>Left to right within each segment: stage A (pooled threshold, no cut; light-blue "
             f"squares), pool_rup (pooled threshold, cut max(10 km, L); orange diamonds), seg_rup (own threshold, "
             f"same cut, D-B207; green triangles), final (seg_rup with the Fortuna events as persistent source, "
             f"D-B208; large dark-blue dots). Final equals seg_rup except at GS; GS without Fortuna has the final "
             f"state only. Rule 1, GS: {100 * p0['before'].loc['GS'].swarm:.1f} %, "
             f"{100 * p0['pool_rup'].loc['GS'].swarm:.1f} %, {100 * p0['seg_rup'].loc['GS'].swarm:.1f} %, "
             f"{100 * f1p.loc['GS'].swarm:.1f} %; BL: {100 * p0['before'].loc['BL'].swarm:.1f} %, "
             f"{100 * p0['pool_rup'].loc['BL'].swarm:.1f} %, {100 * p0['seg_rup'].loc['BL'].swarm:.1f} %, "
             f"{100 * f1p.loc['BL'].swarm:.1f} %. Bars and grey ticks as in F1a; the GS ticks include the Fortuna "
             f"events. Earlier states from DB207/shares_DB207.csv (md5 {md5(DB7 / 'shares_DB207.csv')[:8]}), final "
             f"from final_shares.csv; plotted values in plotted_values.csv (largest difference from the source "
             f"{san['f1c_max_abs_diff']:.1g}).</p>")
    fo = ps[ps.arm == PRIMARY]
    p.append("<h2>Fortuna stream</h2><img src='Fortuna_stream_final.png'>")
    p.append(f"<p class='cap'>{frule} Top: v4B places + v4B M. (a) Map of the labelled events within "
             f"{rp['radius_km']:.0f} km of the point (dashed circle; cross = the point) plus the PS events outside "
             f"it, from 2014-02-01 to 2015-02-07 (the window runs past November 2014 because v4B GS-124 runs to "
             f"2015-01-31). (b) distance from the point, (c) catalog depth (described only; the depths are not "
             f"checked here), (d) magnitude (v4B M), plotted against time. Colour: final rule-1 label; PS events have a "
             f"black edge; boxes: time and distance extent of each PS cluster, numbered by its id (GS-...). The "
             f"{len(fo)} primary-arm pieces: " + "; ".join(
                 f"{r.cluster_id} {r.t_first_utc[:10]} to {r.t_last_utc[:10]}, n {int(r.n_L)}, before "
                 f"{ABBR[r.type_rule1_before]} / {ABBR[r.type_rule2_before]}" for r in fo.itertuples())
             + f". (e) The final labels on the four arms, same window and selection: the stream splits into "
             + ", ".join(f"{npc[a]} pieces on {an[a]}" for a in ARMS)
             + ". Box events that are not PS keep their D-B207 labels in their own colours (README section 3 lists "
             "them per arm for February-October 2014: 24-49 events, under rule 1 background, swarm, multiplet and, "
             "on v6.1, MA). Rule-2 labels of those events are not drawn. MA = mainshock-aftershock.</p>")
    for fn, name, cid0, long, rows, slab in ba:
        r0, rs, rp_, rr = rows["before"], rows["seg_cut10"], rows["pool_rup"], rows["seg_rup"]

        def piece(r, s):
            return (f"{s}: {plural(r.n_pieces, 'cluster')} + {plural(r.n_singles, 'single')}, largest "
                    f"{r.piece_cluster_id} (n {int(r.piece_n_members)}, span {r.piece_span_km:.1f} km, rule 1 "
                    f"{r.piece_type1}, rule 2 {r.piece_type2})")
        p.append(f"<h2>Before and after: {cid0} ({html.escape(long)})</h2><img src='{fn}'>")
        p.append(f"<p class='cap'>Layout of figs_DB207. The {int(r0.n_stageA)} events of the stage A cluster {cid0}: "
                 f"left column pooled threshold, right column own threshold; top before (no cut) and seg_cut10 (flat "
                 f"10 km cut, D-B206), bottom pool_rup (supplement) and final (D-B208). At this cluster the final "
                 f"labels equal seg_rup (same cluster ids; the relabel touches only the Fortuna clusters). Before: "
                 f"n {int(r0.piece_n_members)}, span {r0.piece_span_km:.1f} km, rule 1 {r0.piece_type1}, rule 2 "
                 f"{r0.piece_type2}. {piece(rs, 'seg_cut10')}; {piece(rp_, 'pool_rup')}; {piece(rr, 'final')}. "
                 f"Colour: the cluster holding the event in that state, ranked by size; light grey: singles. Red star: "
                 f"the {slab}. Dashed circles (Gorda page): radius L around parents with L &gt; 10 km on the map. "
                 f"Numbers from DB207/named_clusters.csv.</p>")
    ext = exc[(exc.arm == PRIMARY) & (exc.variant == "seg_rup")].set_index("cluster_id")
    hdr = ("Page layout as in figs_DB207: (a) map, members coloured by days since the first event, segment's other "
           "labelled events grey, red star the largest event, plate boundaries v2 black, coastline grey; (b) distance "
           "along the segment axis against time; (c) magnitude (v4B M) against days since the first event. Header "
           "tag: final D-B208. MA = mainshock-aftershock, PS = persistent source. r90 and span from "
           "DB207/extents_clusters.csv (seg_rup; the final clusters have the same members).")
    p.append("<h2>Cluster pages, group 1: swarm clusters, final labels, v4B places + v4B M</h2>")
    nl = sel[~sel.cluster_id.isin(paged_sw)]
    p.append(f"<p class='cap'>{len(sel)} final clusters of the primary arm are typed swarm under rule 1 or rule 2 in "
             f"the nine segments BL, GR, JR, EXR, GP, MFZ, MTJ, GS and AX ({int((sel.type_r1 == 'swarm').sum())} under "
             f"rule 1, {int((sel.type_r2 == 'swarm').sum())} under rule 2). Each with at least {N_MIN_PAGE} members "
             f"has a page ({len(paged_sw)} pages); the other {len(nl)} are listed with their numbers only. The pages "
             f"are drawn here from the final labels, not copied, so the folder stands alone. {hdr}</p>")
    for s in PAGE_SEGS:
        qq = sel[sel.seg == s].sort_values("t0")
        npg = int(qq.cluster_id.isin(paged_sw).sum())
        p.append(f"<h3 id='g1-{s}'>{sname(s)} ({s}): {npg} pages, {len(qq) - npg} listed</h3>")
        if qq.empty:
            p.append("<p>No cluster typed swarm under either rule.</p>")
            continue
        for _, cc in qq[qq.cluster_id.isin(paged_sw)].iterrows():
            x = ext.loc[cc.cluster_id] if cc.cluster_id in ext.index else None
            p.append(f"<p class='line'>{cline7(cc, x, 'pages/' + cc.cluster_id + '.png')}</p><img loading='lazy' "
                     f"src='pages/{html.escape(cc.cluster_id)}.png'>")
        rest = qq[~qq.cluster_id.isin(paged_sw)]
        if len(rest):
            p.append(f"<details><summary>{len(rest)} clusters with fewer than {N_MIN_PAGE} members (numbers only)"
                     f"</summary>")
            for _, cc in rest.iterrows():
                x = ext.loc[cc.cluster_id] if cc.cluster_id in ext.index else None
                p.append(f"<p class='line'>{cline7(cc, x)}</p>")
            p.append("</details>")
    p.append("<h2>Cluster pages, group 2: the persistent-source (Fortuna) clusters, v4B places + v4B M</h2>")
    p.append(f"<p class='cap'>{len(paged_ps)} pages, one per PS cluster. The header's third line gives the D-B207 "
             f"types before the relabel. {hdr}</p>")
    cix = c.set_index("cluster_id", drop=False)
    for cid in sorted(paged_ps, key=lambda x: cix.loc[x].t0):
        cc = cix.loc[cid]
        x = ext.loc[cid] if cid in ext.index else None
        note = f"; D-B207 types: rule 1 {cc.type_db207}, rule 2 {cc.type_r2_db207}"
        p.append(f"<p class='line'>{cline7(cc, x, 'pages/' + cid + '.png', note)}</p>"
                 f"<img loading='lazy' src='pages/{html.escape(cid)}.png'>")
    only_L = sorted(paged_L - paged_sw - paged_ps)
    p.append("<h2>Cluster pages, group 3: clusters holding a parent with L &gt; 10 km, v4B places + v4B M</h2>")
    p.append(f"<p class='cap'>{len(paged_L)} clusters hold a parent with L &gt; 10 km under the final labels ("
             + ", ".join(sorted(paged_L)) + f"); {len(only_L)} of them are not in group 1 and are drawn here. Dashed "
             f"circle: radius L around the parent; the box is widened to hold it.</p>")
    for cid in only_L:
        cc = cix.loc[cid]
        x = ext.loc[cid] if cid in ext.index else None
        p.append(f"<p class='line'>{cline7(cc, x, 'pages/' + cid + '.png')}</p><img loading='lazy' "
                 f"src='pages/{html.escape(cid)}.png'>")
    p.append("<h2>Reproduce</h2><p class='line'>export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/"
             "default/lib; cd /home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven; nice -n 15 /home/mdenolle/"
             "cascadia_obs_ensemble/.pixi/envs/default/bin/python min_figs.py --set db208 --nproc 8</p></body></html>")
    (out / "index.html").write_text("\n".join(p))


# --set db210: D-B210 (PI 2026-12-15 16:30): the Fortuna stream as one unit (RULES_minimal 10, d9466be2). Labelled
# events within 5 km of 40.59 N 124.09 W from 2014-02-01 to 2015-01-31 are persistent source under both rules; D-B208
# PS events outside the box go back to their D-B207 labels. Plots saved tables of minimal/FINAL_DB210/ only (and
# FINAL_DB208/final_shares.csv for the before values in the text).
D10 = MIN / "FINAL_DB210"
OUT_D10 = D10 / "figs"
SHORT10 = dict(SHORT8, GS_noFortuna="GS, no\nunit")
NEIGH_KM10 = 11.0                    # drawn neighbourhood around the point: holds the 3 leavers per arm (6.6-10.0 km)
WIN10 = (pd.Timestamp("2014-01-01"), pd.Timestamp("2015-03-01"))      # one month either side of the box
BOX_C = "#000000"


def ps_note10(fs, sp):
    """GS persistent-source share per arm, rule 1: the one-unit interval (final_shares.csv) and, beside it, the
    interval with the box split by D-B208 cluster (gs_unit_split_bootstrap.csv)."""
    rows, vals = [], []
    for a, (lab, *_r) in ARMS.items():
        r = fs[(fs.arm == a) & (fs.seg == "GS") & (fs.rule == 1)].iloc[0]
        q = sp[(sp.arm == a) & (sp.seg == "GS") & (sp.rule == 1)].iloc[0]
        rows.append(f"{lab.replace(' (primary)', '')}: {100 * r['persistent-source']:.1f} "
                    f"[{100 * r['persistent-source_lo']:.1f}, {100 * r['persistent-source_hi']:.1f}]; split "
                    f"[{100 * q['persistent-source_lo']:.1f}, {100 * q['persistent-source_hi']:.1f}]")
        vals.append(dict(figure="F1a_rule1_DB210.png note", arm=a, seg="GS", rule=1, ps=float(r["persistent-source"]),
                         ps_lo_unit=float(r["persistent-source_lo"]), ps_hi_unit=float(r["persistent-source_hi"]),
                         ps_split=float(q["persistent-source"]), ps_lo_split=float(q["persistent-source_lo"]),
                         ps_hi_split=float(q["persistent-source_hi"])))
    head = ("GS persistent-source share, % [2.5, 97.5]:\nbox as one bootstrap unit; split = the box\n"
            "split by D-B208 cluster\n")
    return head + "\n".join(rows), vals


def fig_share_db210(fs, sp, out, fname):
    """D-B210 labels, rule 1: four arms per segment (primary most prominent), GS and GS without the unit side by
    side, the GS persistent-source share with both intervals in a note."""
    fig, ax = plt.subplots(figsize=(13, 7.5), layout="constrained")
    series = []
    for a, (lab, col, mk, ms, lw) in ARMS.items():
        series.append((a, lab, col, mk, ms, lw, fs[(fs.arm == a) & (fs.rule == 1)].set_index("seg")))
    shown, top, x0, heads = panel8(ax, series, legend=True, short=SHORT10)
    note, vals = ps_note10(fs, sp)
    finish8(ax, x0, heads, top, "Rule 1, D-B210 labels (Fortuna stream as one unit): swarm share per segment", note,
            note_xy=(0.37, 0.66))
    fig.legend(loc="outside upper center", ncol=3, frameon=False, handlelength=1.2, columnspacing=1.6)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    return [dict(figure=fname, rule=1, arm=x.pop("series"), **x) for x in shown], vals


def fortuna_page10(out, fname, ev, pt, r_km, b0, b1, win, rn):
    """Fortuna stream as one unit: primary-arm map (5 km circle), distance-, depth- and M-time panels coloured by the
    final rule-1 label; the box as the space-time rectangle on the distance-time panels; events changed by D-B210
    ringed (newly PS) or drawn as diamonds (left the unit); second row, the four arms. Draws the box events and the
    labelled events within rn km of the point in the window win."""
    lat0, lon0 = pt
    cl = np.cos(np.radians(lat0))

    def dist(e):
        return np.hypot((e.lon.values - lon0) * KM * cl, (e.lat.values - lat0) * KM)

    sel = {}
    for a, e in ev.items():
        e = e[(e["set"] == "L") & (e.t >= win[0]) & (e.t < win[1])].copy()
        e["dist"] = dist(e)
        e = e[(e.dist <= rn) | e.in_box_db210.astype(bool)].sort_values("M", kind="stable")
        e["new"] = e.changed_db210.astype(bool) & e.in_box_db210.astype(bool)
        e["left"] = e.changed_db210.astype(bool) & ~e.in_box_db210.astype(bool)
        sel[a] = e
    fig = plt.figure(figsize=(13, 17.5), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[3.0, 1.35], hspace=0.02)
    gs = top.add_gridspec(3, 2, width_ratios=[1.0, 1.25])
    am = top.add_subplot(gs[0:2, 0])
    lax = top.add_subplot(gs[2, 0])
    lax.axis("off")
    ad = top.add_subplot(gs[0, 1])
    az = top.add_subplot(gs[1, 1], sharex=ad)
    aM = top.add_subplot(gs[2, 1], sharex=ad)
    bx = bot.subplots(1, 4, sharex=True, sharey=True)
    xb0, xb1 = mdates.date2num(b0), mdates.date2num(b1)

    def draw(ax, e, xcol, ycol, s0, sk, smax, lw):
        cols = np.array([LAB8[x][1] if x in LAB8 else "#000000" for x in e.label])
        size = np.clip(s0 + sk * (e.M.values - float(e.M.min())), s0, smax)
        X, Y = e[xcol].values, e[ycol].values
        k = ~e.left.values
        ax.scatter(X[k], Y[k], s=size[k], c=cols[k], edgecolors="white", lw=lw, zorder=3)
        n = e.new.values
        ax.scatter(X[n], Y[n], s=size[n] * 2.4 + 0.6 * s0, facecolors="none", edgecolors=BOX_C, lw=1.2, zorder=4)
        lf = e.left.values
        ax.scatter(X[lf], Y[lf], s=size[lf] * 2.2 + 2 * s0, marker="D", c=cols[lf], edgecolors=BOX_C, lw=1.8, zorder=5)

    def rect(ax):
        ax.add_patch(plt.Rectangle((xb0, 0.0), xb1 - xb0, r_km, fill=False, ec=BOX_C, lw=2.2, zorder=6))

    e = sel[PRIMARY]
    draw(am, e, "lon", "lat", 16, 30, 220, 0.6)
    th = np.linspace(0, 2 * np.pi, 361)
    am.plot(lon0 + r_km * np.cos(th) / (KM * cl), lat0 + r_km * np.sin(th) / KM, color=CIRC_C, lw=2.0, ls=(0, (5, 3)),
            zorder=6)
    am.plot(lon0, lat0, marker="+", ms=22, mew=3, color=CIRC_C, zorder=7)
    for co in G["coast"]:
        am.plot(co[:, 0], co[:, 1], color=INK2, lw=0.8)
    w = max(r_km + 3.0, float(e.dist.max()) + 1.0)
    am.set_xlim(lon0 - w / (KM * cl), lon0 + w / (KM * cl))
    am.set_ylim(lat0 - w / KM, lat0 + w / KM)
    am.set_aspect(1.0 / cl, adjustable="box")
    am.xaxis.set_major_locator(MaxNLocator(4))
    am.set_xlabel("Longitude (degrees)")
    am.set_ylabel("Latitude (degrees)")
    am.set_title("(a) Map, v4B places + v4B M", loc="left", fontsize=16)
    for ax, col_, ylab, ttl in ((ad, "dist", "Distance (km)", "(b) Distance from the rule's point"),
                                (az, "depth_catalog_km", "Depth (km)", "(c) Catalog depth (described only)"),
                                (aM, "M", "Magnitude", "(d) Magnitude, v4B M")):
        e["tn"] = mdates.date2num(e.t)
        draw(ax, e, "tn", col_, 10, 18, 130, 0.5)
        ax.set_ylabel(ylab)
        ax.set_title(ttl, loc="left", fontsize=16)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        if ax is not ad:
            for xv in (xb0, xb1):
                ax.axvline(xv, color=BOX_C, lw=1.5, ls=(0, (4, 3)), zorder=1)
    rect(ad)
    az.invert_yaxis()
    loc = mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11])
    for ax in (ad, az, aM):
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ad.set_xlim(mdates.date2num(win[0]), mdates.date2num(win[1]))
    ymax = max(float(x.dist.max()) for x in sel.values()) + 0.5
    ad.set_ylim(-0.3, ymax)
    res = {}
    for ax, (a, (lab, *_r)) in zip(bx, ARMS.items()):
        x = sel[a]
        x["tn"] = mdates.date2num(x.t)
        draw(ax, x, "tn", "dist", 8, 14, 90, 0.4)
        rect(ax)
        nb = int(ev[a].in_box_db210.astype(bool).sum())
        ax.set_title(f"{lab.replace(' (primary)', '')}\nbox {nb} PS ({int(x.new.sum())} new); {int(x.left.sum())} left",
                     loc="left", fontsize=14)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3, 7, 11]))
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
        o = x[~x.in_box_db210.astype(bool)]
        af = o[(o.dist <= r_km) & (o.t >= b1)]                  # within the radius, after the box's time end
        asw = af[af.label == "swarm"]
        res[a] = dict(n_drawn=len(x), n_box_drawn=int(x.in_box_db210.astype(bool).sum()), n_box_L=nb,
                      n_ps_total=int(ev[a].persistent_source.astype(bool).sum()),
                      n_ps_drawn=int(x.persistent_source.astype(bool).sum()), n_new_drawn=int(x.new.sum()),
                      n_left_drawn=int(x.left.sum()), n_changed_L=int(ev[a].changed_db210.astype(bool).sum()),
                      left_times=sorted(x.t[x.left].astype(str).str[:19]), left_cids=sorted(x.cluster_id[x.left]),
                      left_rule2_swarm=int((x.left & (x.label_r2 == "swarm")).sum()),
                      n_outside_drawn=len(o), outside_rule1=o.label.value_counts().to_dict(),
                      outside_rule2=o.label_r2.value_counts().to_dict(), after_end_n=len(af),
                      after_end_rule1=af.label.value_counts().to_dict(), after_end_rule2=af.label_r2.value_counts().to_dict(),
                      after_end_swarm_clusters=", ".join(f"{k} {str(g.t.min())[:10]} ({len(g)} events within "
                                                         f"{r_km:.0f} km)"
                                                         for k, g in asw.groupby("cluster_id")),
                      after_end_swarm_in_box=int(sum(ev[a].cluster_id.isin(asw.cluster_id.unique())
                                                     & ev[a].in_box_db210.astype(bool))))
    bx[0].set_ylabel("Distance (km)")
    bx[0].set_ylim(-0.3, ymax)
    bx[0].set_xlim(mdates.date2num(win[0]), mdates.date2num(win[1]))
    bot.suptitle("(e) D-B210 labels on the four arms: distance from the point against time", x=0.01, ha="left",
                 fontsize=16)
    an = [ARMS[a][0].replace(" (primary)", "") for a in ARMS]
    o2 = {k: " / ".join(str(res[a]["outside_rule2"].get(k, 0)) for a in ARMS)
          for k in ("swarm", "mainshock-aftershock", "multiplet", "background")}
    bot.supxlabel(f"Drawn events outside the box, rule-2 labels (arms left to right): swarm {o2['swarm']}, MA "
                  f"{o2['mainshock-aftershock']},\nmultiplet {o2['multiplet']}, background (single) {o2['background']}",
                  x=0.01, ha="left", fontsize=14)
    h = [plt.Line2D([], [], ls="", marker="o", ms=12, mfc=c, mec="white", label=l) for l, c in LAB8.values()]
    h += [plt.Line2D([], [], ls="", marker="o", ms=15, mfc="none", mec=BOX_C, mew=1.3, label="ring: newly PS (D-B210)"),
          plt.Line2D([], [], ls="", marker="D", ms=11, mfc="white", mec=BOX_C, mew=1.8,
                     label="diamond: left the unit (D-B208 PS\noutside the box, D-B207 label)"),
          plt.Rectangle((0, 0), 1, 1, fill=False, ec=BOX_C, lw=2.2,
                        label=f"the box: {r_km:.0f} km, {b0:%Y-%m-%d} to\n{b1 - pd.Timedelta(days=1):%Y-%m-%d} "
                              "(dashed in c, d)"),
          plt.Line2D([], [], color=CIRC_C, lw=2.0, ls=(0, (5, 3)), label=f"{r_km:.0f} km of the rule's point")]
    lax.legend(handles=h, loc="center", ncol=1, frameon=False, fontsize=14, labelspacing=0.45,
               title="Colour: final rule-1 label")
    fig.suptitle(f"Fortuna stream as one unit ({lat0:.2f} N, {-lon0:.2f} W), D-B210 labels", x=0.005, ha="left",
                 fontsize=17)
    fig.savefig(out / fname, dpi=DPI)
    plt.close(fig)
    return res


def main_db210(a):
    os.umask(0o077)                                            # dirs 700, files 600
    out = Path(a.out) if a.out else OUT_D10
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M %Z"], capture_output=True, text=True).stdout.strip()
    fs = pd.read_csv(D10 / "final_shares.csv")
    fs8 = pd.read_csv(D8 / "final_shares.csv")
    sp = pd.read_csv(D10 / "gs_unit_split_bootstrap.csv")
    lit = pd.read_csv(D10 / "literal_reading_GS.csv")
    bes = pd.read_csv(D10 / "box_events_summary.csv")
    lv = pd.read_csv(D10 / "left_unit_db208_ps_outside_box.csv")
    fm = json.loads((D10 / "final_meta.json").read_text())
    bxm = fm["box"]
    G.update(coast=read_coast())
    ev = {x: load_events(x, D10 / x) for x in ARMS}
    for x, e in ev.items():                                     # D-B210 never changes a cluster id
        e8 = pd.read_parquet(D8 / x / "events_labels.parquet", columns=["ID", "cluster_id"])
        if not ((e.ID.values == e8.ID.values).all() and (e.cluster_id.fillna("") == e8.cluster_id.fillna("")).all()):
            raise SystemExit(f"{x}: D-B210 cluster ids differ from FINAL_DB208")
    plotted, note = fig_share_db210(fs, sp, out, "F1a_rule1_DB210.png")
    b0 = pd.Timestamp(bxm["t0_utc"][:19])
    b1 = pd.Timestamp(bxm["t1_utc_exclusive"][:19])
    fort = fortuna_page10(out, "Fortuna_stream_DB210.png", ev, (bxm["lat"], bxm["lon"]), float(bxm["radius_km"]), b0,
                          b1, WIN10, NEIGH_KM10)
    # checks: plotted F1a values and note values equal the tables; the drawn box, new and left counts equal the
    # labels' tables; the GS rule-2 swarm events are the events that left the unit
    pv = pd.DataFrame(plotted)
    pv.to_csv(out / "plotted_values.csv", index=False)
    nv = pd.DataFrame(note)
    nv.to_csv(out / "plotted_note_values.csv", index=False)
    ref = fs.set_index(["arm", "seg", "rule"])
    rr = ref.loc[list(zip(pv.arm, pv.seg, pv.rule))]
    d_sw = float(np.max(np.abs(pv[["swarm", "lo", "hi"]].values - rr[["swarm", "swarm_lo", "swarm_hi"]].values)))
    dr = pv.shuf_drawn.notna().values
    d_sh = float(np.max(np.abs(pv.shuf_drawn.values[dr] - rr.shuf_swarm_median.values[dr])))
    n_ok = bool((pv.n_L.values == rr.n_L.values).all() and (pv.unstable.values == rr.flag_unstable.values).all())
    noshuf = sorted(set(pv.seg[~dr]))
    rn = ref.loc[[(x, "GS", 1) for x in nv.arm]]
    spi = sp[sp.rule == 1].set_index("arm").loc[nv.arm]
    d_note = float(max(np.max(np.abs(nv[["ps", "ps_lo_unit", "ps_hi_unit"]].values - rn[
        ["persistent-source", "persistent-source_lo", "persistent-source_hi"]].values)),
        np.max(np.abs(nv[["ps_split", "ps_lo_split", "ps_hi_split"]].values - spi[
            ["persistent-source", "persistent-source_lo", "persistent-source_hi"]].values))))
    pt_same = bool(np.allclose(nv.ps.values, nv.ps_split.values, rtol=0, atol=1e-12))
    bs = bes[bes.seg == "GS"].set_index("arm")
    ba = bes[bes.seg == "ALL"].set_index("arm")
    chk = {}
    for x, f in fort.items():
        L = ev[x][ev[x]["set"] == "L"]
        gs2 = L[(L.seg == "GS") & (L.label_r2 == "swarm")]
        q = lv[lv.arm == x]
        r2 = ref.loc[(x, "GS", 2)]
        chk[x] = dict(box_equal_meta_and_summary=f["n_box_L"] == fm["box_n"][x] == int(bs.loc[x, "n_box"]),
                      box_drawn=f["n_box_drawn"] == f["n_box_L"], ps_equal_box=f["n_ps_total"] == f["n_box_L"]
                      and bool((L.persistent_source.astype(bool) == L.in_box_db210.astype(bool)).all()),
                      new_equal_summary=f["n_new_drawn"] == int(bs.loc[x, "n_changed"]),
                      left_equal_table=f["n_left_drawn"] == len(q) == int(ba.loc[x, "n_left_unit"])
                      and f["left_cids"] == sorted(q.cluster_id)
                      and all(abs((pd.Timestamp(u) - pd.Timestamp(v)).total_seconds()) <= 1.0
                              for u, v in zip(f["left_times"], sorted(q.t_utc))),
                      changed_equal_summary=f["n_changed_L"] == int(ba.loc[x, "n_changed_all"]),
                      gs_rule2_swarm_n=len(gs2), gs_rule2_swarm_n_from_share=round(float(r2.swarm) * int(r2.n_L), 6),
                      gs_rule2_swarm_are_leavers=bool(gs2.changed_db210.astype(bool).all()
                                                      and (~gs2.in_box_db210.astype(bool)).all()))
    ok_f = all(v["box_equal_meta_and_summary"] and v["box_drawn"] and v["ps_equal_box"] and v["new_equal_summary"]
               and v["left_equal_table"] and v["changed_equal_summary"] and v["gs_rule2_swarm_are_leavers"]
               and v["gs_rule2_swarm_n"] == v["gs_rule2_swarm_n_from_share"] for v in chk.values())
    san = dict(f1a_rows=len(pv), f1a_max_abs_diff_swarm_lo_hi=d_sw, f1a_shuffled_rows=int(dr.sum()),
               f1a_max_abs_diff_shuffled=d_sh, f1a_n_and_flags_equal=n_ok, shuffled_not_drawn=noshuf,
               note_rows=len(nv), note_max_abs_diff=d_note, note_point_unit_equals_split=pt_same, fortuna=fort,
               fortuna_checks=chk)
    san["ok"] = bool(d_sw < 1e-12 and d_sh < 1e-12 and n_ok and d_note < 1e-12 and pt_same and ok_f
                     and noshuf == ["GS_noFortuna"])
    meta = dict(written=now, set="db210", script=str(Path(__file__).resolve()), script_md5=md5(__file__),
                code_commit=subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                                           capture_output=True, text=True).stdout.strip(),
                inputs={str(pth): md5(pth) for pth in
                        [D10 / fn for fn in ("final_shares.csv", "gs_unit_split_bootstrap.csv", "literal_reading_GS.csv",
                                             "box_events_summary.csv", "left_unit_db208_ps_outside_box.csv",
                                             "final_meta.json", "README.md")]
                        + [D8 / "final_shares.csv", COAST]
                        + [D10 / x / "events_labels.parquet" for x in ARMS]
                        + [D8 / x / "events_labels.parquet" for x in ARMS] + [INPUTS[x] for x in ARMS]},
                final_meta=dict(written=fm["written"], code_commit=fm["code_commit"][:8]),
                drawn=dict(neighbourhood_km=NEIGH_KM10, window=[str(WIN10[0].date()), str(WIN10[1].date())],
                           window_end="exclusive"),
                sanity=san, style=dict(dpi=DPI, font_pt=FONT, F1a=[13, 7.5], fortuna=[13, 17.5]),
                privacy="private-unpublished: v4B McBrearty's, v6.3 unpublished; local only")
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    write_index_db210(out, fs, fs8, sp, lit, bes, lv, fm, fort, chk, now, san)
    print(json.dumps(dict(sanity=san), indent=1, default=str))


def write_index_db210(out, fs, fs8, sp, lit, bes, lv, fm, fort, chk, now, san):
    an = {a: lab.replace(" (primary)", "") for a, (lab, *_r) in ARMS.items()}
    arms4 = " / ".join(an[a] for a in ARMS)
    bxm = fm["box"]
    r_km, lat0, lon0 = float(bxm["radius_km"]), bxm["lat"], bxm["lon"]
    bs = bes[bes.seg == "GS"].set_index("arm")
    ba = bes[bes.seg == "ALL"].set_index("arm")
    gi = fs.set_index(["arm", "rule", "seg"])
    g8 = fs8.set_index(["arm", "rule", "seg"])
    si = sp.set_index(["arm", "rule"])
    li = lit.set_index(["arm", "rule"])
    ab = {"mainshock-aftershock": "MA"}

    def per(f):
        return " / ".join(f(a) for a in ARMS)

    def pc(v):
        return f"{100 * v:.1f}"

    def iv(r, k):
        return f"{pc(r[k])} % [{pc(r[k + '_lo'])}, {pc(r[k + '_hi'])}]"

    p = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Fortuna stream as one unit (D-B210): figures "
         f"(private)</title><style>{CSS}</style></head><body>",
         "<p class='priv'>Private: v4B is McBrearty's (unpublished), v6.3 is unpublished; local file only; "
         "no event table</p>",
         "<h1>Swarm share with the Fortuna stream as one unit (D-B210)</h1>"]
    d210 = (f"<b>D-B210</b> (PI, 2026-12-15 16:30 PST: \"yes, treat the Fortuna stream as one unit\"; RULES_minimal.md "
            f"section 10, commit d9466be2). The labelled events within {r_km:.0f} km (great-circle) of {lat0:.2f} N, "
            f"{-lon0:.2f} W with origin times from 2014-02-01 to 2015-01-31 (UTC, both days included) are persistent "
            f"source (PS) under rule 1 and rule 2: {per(lambda a: str(fm['box_n'][a]))} events on the four arms "
            f"({arms4}). This replaces the D-B208 cluster rule. D-B208 PS events outside the box go back to their "
            f"D-B207 labels. The other events keep their D-B208 label, role, cluster and type; there is no new "
            f"clustering. Base configuration as in D-B208: seg_rup (each segment's own threshold, link cut max(10 km, "
            f"L(M<sub>parent</sub>))), both typing rules side by side, no ETAS. Labels: minimal/FINAL_DB210 "
            f"(min_final_db210.py, commit {fm['code_commit'][:8]}, written {html.escape(fm['written'])}; ledger "
            f"EL-328).")
    lvx = {a: lv[lv.arm == a].sort_values("t_utc") for a in ARMS}
    lvl = "; ".join(f"{an[a]} " + ", ".join(f"{r.cluster_id} {r.t_utc[:10]} {ab.get(r.label, r.label)} / "
                                            f"{ab.get(r.label_r2, r.label_r2)}" for r in lvx[a].itertuples())
                    for a in ARMS)
    box = (f"<b>The box and what changed</b> (box_events_summary.csv, left_unit_db208_ps_outside_box.csv). Box events: "
           f"{per(lambda a: str(int(ba.loc[a, 'n_box'])))}; in GS {per(lambda a: str(int(bs.loc[a, 'n_box'])))}, "
           f"outside GS {per(lambda a: str(int(ba.loc[a, 'n_box']) - int(bs.loc[a, 'n_box'])))}. Of the box events, "
           f"{per(lambda a: str(int(bs.loc[a, 'n_was_ps_db208'])))} were PS under D-B208 and "
           f"{per(lambda a: str(int(bs.loc[a, 'n_changed'])))} are newly PS. Under D-B208 rule 1 the newly PS events "
           f"were background (single) {per(lambda a: str(int(bs.loc[a, 'from_background_rule1'])))}, multiplet "
           f"{per(lambda a: str(int(bs.loc[a, 'from_multiplet_rule1'])))}, swarm "
           f"{per(lambda a: str(int(bs.loc[a, 'from_swarm_rule1'])))} and mainshock-aftershock (MA) "
           f"{per(lambda a: str(int(bs.loc[a, 'from_mainshock-aftershock_rule1'])))}; under D-B208 rule 2 those "
           f"that were swarm or MA under rule 1 were MA "
           f"({per(lambda a: str(int(bs.loc[a, 'from_mainshock-aftershock_rule2'])))}). "
           f"{per(lambda a: str(len(lvx[a])))} D-B208 PS events lie outside the box "
           f"({lv.dist_km.min():.1f}-{lv.dist_km.max():.1f} km from the point) and left the unit; they went back to "
           f"their D-B207 labels (cluster, date, rule 1 / rule 2): {lvl}. Events changed in total: "
           f"{per(lambda a: str(int(ba.loc[a, 'n_changed_all'])))}.")
    n2 = per(lambda a: str(chk[a]["gs_rule2_swarm_n"]))
    lv_ok = all(chk[a]["gs_rule2_swarm_are_leavers"] for a in ARMS)
    r2sw = (f"<b>GS rule-2 swarm: {n2} events, not 0.</b> Under rule 2, {n2} labelled GS events are swarm "
            f"({per(lambda a: pc(gi.loc[(a, 2, 'GS'), 'swarm']))} % of the labelled GS events; D-B208 "
            f"{per(lambda a: pc(g8.loc[(a, 2, 'GS'), 'swarm']))} %). "
            + (f"These {n2} events are D-B208 PS events that left the unit and went back to their D-B207 type "
               f"(checked on the event labels). " if lv_ok else "")
            + f"The literal reading of the note (the {per(lambda a: str(int(li.loc[(a, 2), 'n_db208_ps_outside_box'])))} "
            f"D-B208 PS events outside the box kept as PS; literal_reading_GS.csv) gives a GS rule-2 swarm share of "
            f"{per(lambda a: pc(li.loc[(a, 2), 'swarm']))} % and a rule-1 share of "
            f"{per(lambda a: pc(li.loc[(a, 1), 'swarm']))} % (D-B210: "
            f"{per(lambda a: pc(gi.loc[(a, 1, 'GS'), 'swarm']))} %).")
    shuf = (f"<b>Shuffled level.</b> Carried from FINAL_DB208, which carried the 20 D-B207 seg_rup time shuffles: the "
            f"box events are not relabelled in them and the shuffles were not rerun. The GS grey tick therefore still "
            f"includes the box events (rule 1: {per(lambda a: pc(gi.loc[(a, 1, 'GS'), 'shuf_swarm_median']))} %; "
            f"rule 2: {per(lambda a: pc(gi.loc[(a, 2, 'GS'), 'shuf_swarm_median']))} %). GS without the unit has no "
            f"shuffled level of its own and no grey tick.")
    nbel = {r: sum(gi.loc[(a, r, "AX"), "swarm"] < gi.loc[(a, r, "AX"), "shuf_swarm_median"] for a in ARMS)
            for r in (1, 2)}
    axs = (f"<b>AX</b> (rows unchanged from D-B208). The real swarm share sits below the shuffled level on {nbel[1]} "
           f"of 4 arms under rule 1 and {nbel[2]} of 4 under rule 2: rule 1 "
           + "; ".join(f"{an[a]} {pc(gi.loc[(a, 1, 'AX'), 'swarm'])} % against "
                       f"{pc(gi.loc[(a, 1, 'AX'), 'shuf_swarm_median'])} %" for a in ARMS)
           + "; rule 2 " + "; ".join(f"{an[a]} {pc(gi.loc[(a, 2, 'AX'), 'swarm'])} % against "
                                     f"{pc(gi.loc[(a, 2, 'AX'), 'shuf_swarm_median'])} %" for a in ARMS) + ".")
    nd = int(fs.differs_from_db208.sum())
    dsegs = ", ".join(sorted(fs.seg[fs.differs_from_db208].unique()))
    rest = (f"Intervals and counts only: no p-value, test or verdict (D-B187). Completeness (Mc) is in Methods only. "
            f"{len(fs) - nd} of {len(fs)} rows of final_shares.csv equal FINAL_DB208; the {nd} that differ are {dsegs} "
            f"(GS_noFortuna = GS without the unit). Only F1a (rule 1) and the Fortuna page are redrawn here. F1b "
            f"(rule 2), F1c, the before/after pages and the cluster pages stay in <a href='../../FINAL_DB208/figs/"
            f"index.html'>FINAL_DB208/figs</a> with the D-B208 labels; they differ from D-B210 only at GS and GS "
            f"without the unit (rule-2 GS values in the table below). The six PS cluster pages there show the D-B208 "
            f"PS clusters; under D-B210 the unit is the box, not those clusters. These figures plot saved tables of "
            f"minimal/FINAL_DB210/ (D-B208 values in the text from FINAL_DB208/final_shares.csv). Index written "
            f"{html.escape(now)}.")
    p.append(f"<p>{d210}</p><p>{box}</p><p>{r2sw}</p><p>{shuf}</p><p>{axs}</p><p>{rest}</p>")
    # GS rows, D-B208 against D-B210
    t = ["<table><tr><th>arm</th><th>rule</th><th>row</th><th>n_L D-B208 to D-B210</th><th>swarm D-B208</th>"
         "<th>swarm D-B210</th><th>PS D-B208</th><th>PS D-B210, unit</th><th>PS D-B210, split</th></tr>"]
    for a in ARMS:
        for r in (1, 2):
            for sg, nm in (("GS", "GS"), ("GS_noFortuna", "GS without the unit")):
                x, y = gi.loc[(a, r, sg)], g8.loc[(a, r, sg)]
                ps = sg == "GS"
                t.append(f"<tr><td>{an[a]}</td><td>{r}</td><td>{nm}</td><td>{int(y.n_L):,} to {int(x.n_L):,}</td>"
                         f"<td>{iv(y, 'swarm')}</td><td>{iv(x, 'swarm')}</td>"
                         f"<td>{iv(y, 'persistent-source') if ps else '-'}</td>"
                         f"<td>{iv(x, 'persistent-source') if ps else '-'}</td>"
                         f"<td>{iv(si.loc[(a, r)], 'persistent-source') if ps else '-'}</td></tr>")
    t.append("</table>")
    p.append("<h2>GS rows, D-B208 against D-B210</h2>" + "".join(t))
    p.append("<p class='cap'>% of the labelled events of the row, [2.5, 97.5 %] of 1,000 cluster-bootstrap draws. "
             "D-B208: FINAL_DB208/final_shares.csv (GS without Fortuna = the D-B208 PS events removed). D-B210: "
             "FINAL_DB210/final_shares.csv, the box events of GS as one bootstrap unit (GS without the unit = the box "
             "events removed). Split: FINAL_DB210/gs_unit_split_bootstrap.csv, the box events split by their D-B208 "
             "cluster; the point value is the same as with the unit.</p>")
    bs_def = ("<b>Dot</b>: share of the segment's labelled events in clusters typed swarm. <b>Bar</b>: 2.5-97.5 % of "
              "1,000 cluster-bootstrap draws (clusters and single events resampled as units; the box events of GS "
              "form one unit). <b>Grey tick</b>: median swarm share of 20 catalogs with times shuffled within each "
              "segment and epoch (D-B207 seg_rup shuffles, carried; a reference level). Segments with fewer than 100 "
              "labelled events are marked unstable under their name.")
    seglist = ("BL Blanco transform, GR Gorda Ridge, JR Juan de Fuca Ridge, EXR Explorer Ridge, GP Gorda plate "
               "interior, MFZ Mendocino fracture zone, MTJ Mendocino triple junction, GS Gorda slab (with the box "
               "events as their own PS class), GS without the unit (the box events removed from the labelled set, "
               "shares and bootstrap recomputed), AX Axial Seamount, MSH Mount St. Helens")
    unst = fs[(fs.rule == 1) & fs.flag_unstable.astype(bool)]
    ulist = "; ".join(f"{r.arm} {r.seg} (n {int(r.n_L)})" for r in unst.itertuples())
    n0 = sum(gi.loc[(a, 1, "GS"), "persistent-source_lo"] == 0.0 for a in ARMS)
    pr = {sg: gi.loc[(PRIMARY, 1, sg)] for sg in ("GS", "GS_noFortuna", "BL")}
    pr8 = {sg: g8.loc[(PRIMARY, 1, sg)] for sg in ("GS", "GS_noFortuna")}
    p.append("<h2>F1a. Swarm share per segment, rule 1, D-B210 labels</h2><img src='F1a_rule1_DB210.png'>")
    p.append(f"<p class='cap'>Layout of F1a_rule1_final (FINAL_DB208/figs). Rule 1, D-B210 labels. {bs_def} Arms, "
             f"left to right within each segment: v4B places + v4B M (primary, large dark-blue dots), v4B places + "
             f"v6.1 M (light-blue diamonds), v6.3 (orange squares), v6.1 (green triangles); side by side, not pooled. "
             f"n under each segment: labelled events on the primary arm. GS and GS without the unit stand side by "
             f"side (n_L without the unit {per(lambda a: format(int(gi.loc[(a, 1, 'GS_noFortuna'), 'n_L']), ','))}; "
             f"D-B208 without Fortuna {per(lambda a: format(int(g8.loc[(a, 1, 'GS_noFortuna'), 'n_L']), ','))}). The "
             f"box gives the GS PS share per arm, % of the labelled GS events, with the 2.5-97.5 % interval of the "
             f"draws in which the box events form one unit: a draw that leaves the unit out has no PS, so the lower "
             f"bound is 0.0 on {n0} of 4 arms. Beside it, marked split, the interval with the box events split by "
             f"their D-B208 cluster (gs_unit_split_bootstrap.csv); the point values are the same. Primary arm, rule 1: "
             f"GS {iv(pr['GS'], 'swarm')} (D-B208 {iv(pr8['GS'], 'swarm')}), GS without the unit "
             f"{iv(pr['GS_noFortuna'], 'swarm')} (D-B208 without Fortuna {iv(pr8['GS_noFortuna'], 'swarm')}), BL "
             f"{iv(pr['BL'], 'swarm')}. The GS grey tick includes the box events (shuffles not rerun). At AX the real "
             f"share sits below the shuffled level on {nbel[1]} of 4 arms (values above). Unstable (n_L below 100): "
             f"{ulist}. SOV and the outgroups EXP and JP are not drawn; their rows are in final_shares.csv. Segments: "
             f"{seglist}. Source: FINAL_DB210/final_shares.csv (md5 {md5(D10 / 'final_shares.csv')[:8]}); plotted "
             f"values in plotted_values.csv and plotted_note_values.csv (largest difference from the sources "
             f"{max(san['f1a_max_abs_diff_swarm_lo_hi'], san['note_max_abs_diff']):.1g}).</p>")
    o1 = {k: per(lambda a: str(fort[a]["outside_rule1"].get(k, 0)))
          for k in ("swarm", "mainshock-aftershock", "multiplet", "background")}
    o2 = {k: per(lambda a: str(fort[a]["outside_rule2"].get(k, 0)))
          for k in ("swarm", "mainshock-aftershock", "multiplet", "background")}
    l2 = per(lambda a: str(fort[a]["left_rule2_swarm"]))
    w0, w1 = WIN10[0], WIN10[1] - pd.Timedelta(days=1)
    p.append("<h2>Fortuna stream as one unit</h2><img src='Fortuna_stream_DB210.png'>")
    p.append(f"<p class='cap'>Layout of Fortuna_stream_final (FINAL_DB208/figs). Top: v4B places + v4B M. Drawn: the "
             f"box events and the labelled events within {NEIGH_KM10:.0f} km of the point from {w0:%Y-%m-%d} to "
             f"{w1:%Y-%m-%d} (one month either side of the box; the events that left the unit lie "
             f"{lv.dist_km.min():.1f}-{lv.dist_km.max():.1f} km from the point). (a) Map (dashed circle: "
             f"{r_km:.0f} km of the point; cross: the point). (b) Distance from the point, (c) catalog depth "
             f"(described only; the depths are not checked here), (d) magnitude (v4B M), plotted against time. Black "
             f"rectangle in (b) and (e): the box ({r_km:.0f} km, 2014-02-01 to 2015-01-31); dashed lines in (c) and "
             f"(d): its time limits. Colour: final rule-1 label; the box events are PS "
             f"({per(lambda a: str(fort[a]['n_box_drawn']))} drawn of "
             f"{per(lambda a: str(fort[a]['n_box_L']))}). Ring: newly PS in D-B210 "
             f"({per(lambda a: str(fort[a]['n_new_drawn']))}). Diamond: D-B208 PS events that left the unit, in the "
             f"colour of their D-B207 rule-1 label ({per(lambda a: str(fort[a]['n_left_drawn']))}). (e) The four "
             f"arms, same selection; the panel titles give the box count, the newly PS events and the events that "
             f"left. Drawn events outside the box: {per(lambda a: str(fort[a]['n_outside_drawn']))}. Their rule-1 "
             f"labels (the colours): swarm {o1['swarm']}, MA {o1['mainshock-aftershock']}, multiplet "
             f"{o1['multiplet']}, background (single) {o1['background']}. Their rule-2 labels (the note under (e)): "
             f"swarm {o2['swarm']}, MA {o2['mainshock-aftershock']}, multiplet {o2['multiplet']}, background (single) "
             f"{o2['background']}; of the rule-2 swarm events, {l2} left the unit. After the box's time end, within "
             f"{r_km:.0f} km of the point and up to {w1:%Y-%m-%d}: {per(lambda a: str(fort[a]['after_end_n']))} "
             f"labelled events, of which swarm under rule 1 "
             f"{per(lambda a: str(fort[a]['after_end_rule1'].get('swarm', 0)))} (MA under rule 2: "
             f"{per(lambda a: str(fort[a]['after_end_rule2'].get('mainshock-aftershock', 0)))}); the swarm clusters: "
             f"{per(lambda a: fort[a]['after_end_swarm_clusters'] or '-')}, with "
             f"{per(lambda a: str(fort[a]['after_end_swarm_in_box']))} members in the box. The rule leaves them "
             f"outside the unit. Arms in the order {arms4}. "
             f"MA = mainshock-aftershock.</p>")
    p.append("<h2>Reproduce</h2><p class='line'>export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/"
             "default/lib; cd /home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven; nice -n 15 /home/mdenolle/"
             "cascadia_obs_ensemble/.pixi/envs/default/bin/python min_figs.py --set db210</p></body></html>")
    (out / "index.html").write_text("\n".join(p))


# --------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["v4BM", "db206", "db207", "db208", "db210"], default="v4BM",
                    help="v4BM: figs_v4BM (D-B205 labels); db206: figs_DB206 (D-B206 labels, own threshold + 10 km "
                         "cut); db207: figs_DB207 (D-B207 labels, cut max(10 km, L), pooled and own threshold); "
                         "db208: FINAL_DB208/figs (final labels, D-B208); db210: FINAL_DB210/figs (F1a and the "
                         "Fortuna page, the Fortuna stream as one unit, D-B210)")
    ap.add_argument("--out", default=None, help="output folder (default figs_v4BM, figs_DB206 or figs_DB207)")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--only", default="", help="comma-separated cluster ids (pages only; for a quick look); "
                                                "db207: variant:cluster_id, e.g. pool_rup:GP-22")
    ap.add_argument("--previous", default=str(OUT0 / "_v1_small"),
                    help="earlier output folder; its cluster_pages.csv must equal the new one (redraw only)")
    a = ap.parse_args()
    if a.set == "db206":
        return main_db206(a)
    if a.set == "db207":
        return main_db207(a)
    if a.set == "db208":
        return main_db208(a)
    if a.set == "db210":
        return main_db210(a)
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
