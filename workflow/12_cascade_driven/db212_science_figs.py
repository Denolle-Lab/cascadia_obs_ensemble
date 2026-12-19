#!/usr/bin/env python
"""D-B212 (4) science-learning figures (plan EL-338).

Draws figures only, from tables and catalogs that D-B212 (1)-(3), D-B208 and D-B210 already wrote. No new
statistic is computed: every plotted value is read from an output table, or is an epicentre or a label read from the
private catalog and label files. Depth is not read (D-B211). Outputs go to the private run folder on /wd1
(dir 700, files 600); nothing here writes data into git.

Figures (13 in wide, text >= 14 pt):
  F1  southern offshore map: bathymetry, PB2002, v2 adopted axes, v4B picks, the 41 offshore traces by class
  F2  offsets from PB2002 per section and segment, v6.1 against v4B p80, and the v4B - v6.1 shifts
  F3  Blanco along strike: v4B and v6.1 axis picks with the step-overs, and swarm share per 5 km bin by class
  F4  Mendocino triple junction: epicentres by D-B210 label, traces, the Fortuna box, the forearc region edge
  F5  swarm share by boundary type, four arms, both typing rules
  F6  time against latitude of labelled events (primary arm), both typing rules

Usage:
  export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib
  nice -n 15 /home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python -I db212_science_figs.py [--figs F1,F3]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

R = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream"
OUT = f"{R}/figs_DB212"
PB = f"{R}/FINAL_DB212/plate_boundaries"
FA = f"{R}/FINAL_DB212/faults"
SG = f"{R}/FINAL_DB212/swarm_geology"
LAB = f"{R}/minimal/FINAL_DB210"
CAT = f"{R}/ingest/v4B_events.parquet"
P80_KM = 22.0417362  # FINAL_DB212/plate_boundaries/run_meta.json p80_spatial_sigma_km
N_P80 = 134054       # same file, n_v4b_p80
AXES_V2 = "/home/mdenolle/wt_v4b_ds/data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv"
PB2002 = "/home/mdenolle/wt_v4b_ds/data/tectonics/PB2002_boundaries.json"
GEBCO = "/wd1/mdenolle_data/external_geo/derived/gebco_subset/gebco_2026_cascadia.bil"
EPOCH = np.datetime64("2010-01-01T00:00:00")  # tday origin (min_final_db210.py docstring)
FORTUNA = (40.59, -124.09, 5.0)  # D-B210 box: lat, lon, radius km
FA_SOUTH_EDGE = 40.31            # forearc region south edge (FINAL_DB212/faults/README.md)

plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 14, "figure.dpi": 100, "savefig.dpi": 150})

CLS_COL = {"known fault": "#1f5fbf", "new candidate": "#e07b00", "artefact": "#7f7f7f"}
LAB_COL = {"swarm": "#d62728", "mainshock-aftershock": "#1f77b4", "persistent source": "#9467bd"}


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    os.chmod(OUT, 0o700)
    p = f"{OUT}/{name}.png"
    fig.savefig(p, bbox_inches="tight")
    os.chmod(p, 0o600)
    plt.close(fig)
    print("wrote", p)


def gebco(bbox, step=2):
    """Return lon, lat, elevation (m) of the GEBCO 2026 subset inside bbox (lon0, lon1, lat0, lat1)."""
    n = 3840
    z = np.fromfile(GEBCO, dtype="<i2").reshape(n, n)
    lon = -133.997916666667 + np.arange(n) * 0.00416666666666667
    lat = 53.4979166666667 - np.arange(n) * 0.00416666666666667
    j = np.where((lon >= bbox[0]) & (lon <= bbox[1]))[0]
    i = np.where((lat >= bbox[2]) & (lat <= bbox[3]))[0]
    zz = z[i[0]:i[-1] + 1:step, j[0]:j[-1] + 1:step].astype(float)
    zz[zz == -32767] = np.nan
    return lon[j[0]:j[-1] + 1:step], lat[i[0]:i[-1] + 1:step], zz


def basemap(ax, bbox, step=2):
    lon, lat, z = gebco(bbox, step)
    ls = LightSource(azdeg=315, altdeg=45)
    dx = 111e3 * np.cos(np.deg2rad(np.mean(bbox[2:]))) * (lon[1] - lon[0])
    dy = 111e3 * abs(lat[1] - lat[0])
    rgb = ls.shade(np.clip(z, -5000, 2000), cmap=plt.get_cmap("Blues_r"), vmin=-4500, vmax=1500,
                   blend_mode="soft", dx=dx, dy=dy, vert_exag=8)
    land = z >= 0
    rgb[land, :3] = 0.80 + 0.12 * (rgb[land, :3] - rgb[land, :3].mean())
    ax.imshow(rgb, extent=[lon[0], lon[-1], lat[-1], lat[0]], origin="upper", aspect="auto", zorder=0)
    ax.set_xlim(bbox[0], bbox[1])
    ax.set_ylim(bbox[2], bbox[3])
    ax.set_aspect(1.0 / np.cos(np.deg2rad(np.mean(bbox[2:]))))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")


def pale(ax, bb, step=2, strength=0.16):
    """Pale grey relief: the sharp hillshade stays, the colour goes."""
    lon, lat, z = gebco(bb, step)
    dx = 111e3 * np.cos(np.deg2rad(np.mean(bb[2:]))) * (lon[1] - lon[0]); dy = 111e3 * abs(lat[1] - lat[0])
    h = LightSource(azdeg=315, altdeg=45).hillshade(np.nan_to_num(z), vert_exag=8, dx=dx, dy=dy); land = z >= 0
    v = (0.955 - strength * (1 - h) - 0.05 * np.clip(-z / 4500, 0, 1))[..., None] * np.array([0.972, 0.988, 1.0])
    v = np.where(land[..., None], (0.975 - 0.75 * strength * (1 - h))[..., None] * np.array([1.0, 0.985, 0.955]), v)
    ax.imshow(np.clip(v, 0, 1), extent=[lon[0], lon[-1], lat[-1], lat[0]], origin="upper", aspect="auto", zorder=0, interpolation="none" if step == 1 else "antialiased")
    ax.contour(lon, lat, z, levels=[0], colors="#7d8a94", linewidths=1.1, zorder=1)
    ax.set_xlim(*bb[:2]); ax.set_ylim(*bb[2:]); ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(bb[2:]))))


def pb2002(ax, bbox, **kw):
    g = json.load(open(PB2002))
    for f in g["features"]:
        c = np.array(f["geometry"]["coordinates"])
        c[:, 0] = np.where(c[:, 0] > 180, c[:, 0] - 360, c[:, 0])
        inb = (c[:, 0] >= bbox[0] - 1) & (c[:, 0] <= bbox[1] + 1) & (c[:, 1] >= bbox[2] - 1) & (c[:, 1] <= bbox[3] + 1)
        if inb.any():
            ax.plot(c[:, 0], c[:, 1], **kw)


def pb2002_in_frame(code):
    """The PB2002 PA-JF line in the (s, u) frame of a D-B116 section (pbv2_common.SECTIONS)."""
    sys.path.insert(0, "/home/mdenolle/wt_v4b_ds/workflow/11_paper_plan")
    from pbv2_common import SECTIONS
    sec, S, U = SECTIONS[code], [], []
    for f in json.load(open(PB2002))["features"]:
        n = f["properties"].get("Name") or ""
        if "PA" in n and "JF" in n:
            c = np.array(f["geometry"]["coordinates"])
            c = np.concatenate([np.linspace(c[i], c[i + 1], 50) for i in range(len(c) - 1)])
            s, u = sec.su(c[:, 0], c[:, 1])
            m = (s >= 0) & (s <= sec.length) & (u >= sec.uwin[0]) & (u <= sec.uwin[1])
            S.append(np.where(m, s, np.nan)); U.append(np.where(m, u, np.nan))
    return np.concatenate(S), np.concatenate(U)


def epicentres_p80():
    e = pd.read_parquet(CAT, columns=["lon", "lat", "spatial_sigma_km", "is_earthquake_v4b"])
    e = e[e.is_earthquake_v4b.astype(bool) & (e.spatial_sigma_km <= P80_KM)]
    if len(e) != N_P80:
        sys.exit(f"p80 selection has {len(e)} events, expected {N_P80}: stop")
    return e


def traces():
    return pd.read_csv(f"{FA}/traces_offshore_v4B.csv")


def draw_traces(ax, t, ids=None, label_ids=(), fs=14, sep=(0.17, 0.035), z=8):
    placed = []
    for _, r in t.sort_values("mid_lat", ascending=False).iterrows():
        if ids is not None and r.id not in ids:
            continue
        st = r.stability == "stable"
        ax.plot([r.lon1, r.lon2], [r.lat1, r.lat2], color=CLS_COL[r.lit_class], lw=4.5 if st else 2.5,
                ls="-" if st else (0, (3, 1.5)), solid_capstyle="round", zorder=z)
        if r.id in label_ids:
            x, y = r.mid_lon + 0.02, r.mid_lat + 0.02
            while any(abs(x - a) < sep[0] and abs(y - b) < sep[1] for a, b in placed):
                y -= sep[1] * 1.1
            placed.append((x, y))
            ax.annotate(r.id, (r.mid_lon, r.mid_lat), xytext=(x, y), textcoords="data", fontsize=fs, color="k",
                        zorder=z + 2, arrowprops=dict(arrowstyle="-", color="k", lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def trace_legend(ax, extra=(), outside=False):
    h = [Line2D([], [], color=c, lw=4.5, label=k) for k, c in CLS_COL.items()]
    h += [Line2D([], [], color="k", lw=4.5, label="stable"), Line2D([], [], color="k", lw=2.5, ls=(0, (3, 1.5)),
                                                                     label="exploratory")]
    h += list(extra)
    if outside:
        ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, framealpha=0.9)
    else:
        ax.legend(handles=h, loc="lower left", framealpha=0.9)


# ---------------------------------------------------------------------------------------------------------- F1
def fig1():
    bbox = (-131.2, -123.6, 39.8, 45.2)
    e = epicentres_p80()
    fig, ax = plt.subplots(figsize=(13, 11))
    basemap(ax, bbox, step=2)
    m = (e.lon.between(*bbox[:2])) & (e.lat.between(*bbox[2:]))
    ax.scatter(e.lon[m], e.lat[m], s=1.0, c="k", alpha=0.3, lw=0, zorder=2, rasterized=True)
    pb2002(ax, bbox, color="#c00000", lw=1.6, zorder=4)
    a = pd.read_csv(AXES_V2)
    for sec, g in a.groupby("section", sort=False):
        ax.plot(g.lon, g.lat, color="yellow", lw=1.8, zorder=5)
    p = pd.read_csv(f"{PB}/picks_v4B.csv")
    p = p[(p.catalog == "v4B p80") & (p.used.astype(str) == "True")]
    ax.scatter(p.lon, p.lat, s=12, marker="D", facecolor="white", edgecolor="k", lw=0.6, zorder=5)
    t = traces()
    lab = ["BL-01", "BL-03", "BL-04", "BL-05", "GM-02", "GM-03", "GM-04", "GM-10", "GM-14", "FA-01", "FA-04", "FA-06"]
    draw_traces(ax, t, label_ids=lab, sep=(0.45, 0.09))
    for txt, x, y in [("Blanco", -128.6, 43.05), ("Gorda Ridge", -127.25, 42.3), ("Mendocino", -126.6, 40.15),
                      ("Gorda plate", -125.85, 41.55), ("Juan de Fuca Ridge", -129.75, 44.95)]:
        ax.text(x, y, txt, fontsize=15, style="italic", zorder=9,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    extra = [Line2D([], [], color="#c00000", lw=1.6, label="PB2002"),
             Line2D([], [], color="yellow", lw=1.8, label="v2 axis (v6.1)"),
             Line2D([], [], marker="D", color="w", mec="k", ms=7, lw=0, label="v4B axis picks")]
    trace_legend(ax, extra)
    ax.set_title("Offshore boundaries from v4B epicentres")
    save(fig, "F1_map_boundaries_traces")


# ---------------------------------------------------------------------------------------------------------- F2
def fig2():
    o = pd.read_csv(f"{PB}/offsets_v61_vs_v4B.csv")
    o = o[o.selection == "v4B p80"].reset_index(drop=True)
    lab = [f"{r.section} {r.span.replace('segment ', 'seg ')}" for r in o.itertuples()]
    y = np.arange(len(o))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 10), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
    for dy, pre, col, name in [(0.17, "v61", "#555555", "v6.1 adopted"), (-0.17, "v4B", "#d62728", "v4B p80")]:
        v, lo, hi = o[f"{pre}_O_km"], o[f"{pre}_lo"], o[f"{pre}_hi"]
        ok = v.notna()
        a1.errorbar(v[ok], y[ok] + dy, xerr=[(v - lo)[ok], (hi - v)[ok]], fmt="o", ms=8, color=col, capsize=3,
                    lw=2, label=name)
    a1.axvline(0, color="k", lw=1)
    a1.set_xlabel("offset from PB2002 (km)\n+ north (transforms), + east (ridge)")
    a1.legend(loc="lower left")
    a1.set_title("Offset from PB2002")
    for dy, pre, col, name in [(0.17, "diff", "#d62728", "v4B - v6.1 (own bins)"),
                               (-0.17, "shift", "#1f77b4", "shift over common bins")]:
        v = o["diff_km" if pre == "diff" else "shift_common_km"]
        lo, hi = o[f"{pre}_lo"], o[f"{pre}_hi"]
        ok = v.notna()
        a2.errorbar(v[ok], y[ok] + dy, xerr=[(v - lo)[ok], (hi - v)[ok]], fmt="s", ms=7, color=col, capsize=3,
                    lw=2, label=name)
    a2.axvspan(-2, 2, color="0.85", zorder=0, label="+-2 km (v4B bias)")
    a2.axvline(0, color="k", lw=1)
    a2.set_xlabel("v4B minus v6.1 (km)")
    a2.legend(loc="lower left", fontsize=13.5)
    a2.set_title("Catalog change")
    a1.set_yticks(y)
    a1.set_yticklabels(lab)
    for a in (a1, a2):
        a.grid(axis="x", color="0.85")
    fig.suptitle("Plate-boundary offsets, 95 % intervals (day-block bootstrap)", y=0.995)
    fig.tight_layout()
    save(fig, "F2_offsets_v61_v4B")


# ---------------------------------------------------------------------------------------------------------- F3
def fig3():
    p = pd.read_csv(f"{PB}/picks_v4B.csv")
    p = p[(p.section == "BL") & (p.used.astype(str) == "True")]
    b = pd.read_csv(f"{SG}/blanco_bins.csv")
    b = b[b["map"].str.startswith("D-B118 primary") & b["window"].str.startswith("OBS")]
    g = p[p.catalog == "v4B p80"].sort_values("s_km")
    print("BL s orientation: s=%.1f at lon %.2f; s=%.1f at lon %.2f" % (g.s_km.iloc[0], g.lon.iloc[0],
                                                                      g.s_km.iloc[-1], g.lon.iloc[-1]))
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(13, 12.5), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1.2, 1, 1]))
    for cat, col, mk in [("v6.1 S0", "#555555", "o"), ("v4B p80", "#d62728", "D")]:
        q = p[p.catalog == cat].sort_values("s_km")
        a1.errorbar(q.s_km, q.pick_u_km, yerr=q.sig_boot_km, fmt=mk, ms=6, color=col, lw=1.2, capsize=0,
                    label=cat.replace(" S0", " (adopted)"))
    for s, txt, col, yy in [(190, "step-over 1\n(both)", "k", 0.97), (235, "step-over 2\n(v6.1)", "#555555", 0.97),
                            (260, "break\n(v4B)", "#d62728", 0.62)]:
        for a in (a1, a2, a3):
            a.axvline(s, color=col, ls="--", lw=1.6)
        a1.text(s + 2, yy, txt, fontsize=14, color=col, va="top", transform=a1.get_xaxis_transform())
    # corrected 2026-12-18: y = 0 is the straight line of the Blanco v2 frame; PB2002 is drawn at its own place in it
    a1.axhline(0, color="0.6", lw=1.2, ls=":", label="straight reference line")
    sp, up = pb2002_in_frame("BL")
    sp = np.where(sp > 3, sp, np.nan)                    # leave out the Gorda Ridge step at the east end
    a1.plot(sp, up, color="#c00000", lw=1.6, label="PB2002")
    a1.set_ylim(-19, 11)
    a1.set_ylabel("position across strike (km)\n+ north")
    a1.legend(loc="lower left", ncol=1)
    a1.set_title("Blanco: axis position and swarm share along strike")
    colc = {"R": "#e07b00", "N": "#1f5fbf", "X": "#7f7f7f"}
    for ax, col_, rl in [(a2, "swarm_r1", "rule 1"), (a3, "swarm_r2", "rule 2")]:
        for c in ["N", "R", "X"]:
            q = b[b.cls == c]
            el = q.eligible.astype(str) == "True"
            ax.bar(q.bin_lo + 2.5, 4, bottom=-6, width=4.6, color=colc[c], lw=0)
            ax.bar(q.bin_lo[el] + 2.5, 100 * q[col_][el], width=4.6, color=colc[c], edgecolor="k", lw=0.5,
                   label=f"{c} (>= 30 events)")
            if (~el).any():
                ax.bar(q.bin_lo[~el] + 2.5, 100 * q[col_][~el], width=4.6, color=colc[c], alpha=0.3, lw=0,
                       label=f"{c} (< 30)")
        ax.set_ylabel(f"swarm share (%)\n{rl}")
        ax.set_ylim(-7, 100)
        ax.axhline(0, color="k", lw=0.8)
        ax.grid(axis="y", color="0.9")
    h, l = a2.get_legend_handles_labels()
    a2.legend(h, l, ncol=3, loc="upper left", fontsize=13.5)
    a3.set_xlabel("distance along the Blanco v2 frame from its east end (km); strip = class of every bin")
    a1.text(0.0, 1.02, "east", transform=a1.transAxes, fontsize=14)
    a1.text(1.0, 1.02, "west", transform=a1.transAxes, fontsize=14, ha="right")
    a1.set_xlim(-5, 357)
    fig.tight_layout()
    save(fig, "F3_blanco_section")


# ---------------------------------------------------------------------------------------------------------- F4
def fig4():
    bbox = (-125.9, -123.75, 39.95, 41.35)
    e = epicentres_p80()
    L = pd.read_parquet(f"{LAB}/v4B_v4BM/events_labels.parquet", columns=["set", "lon", "lat", "label"])
    L = L[L.set == "L"]
    fig, ax = plt.subplots(figsize=(13, 10.5))
    basemap(ax, bbox, step=1)
    m = (e.lon.between(*bbox[:2])) & (e.lat.between(*bbox[2:]))
    ax.scatter(e.lon[m], e.lat[m], s=1.5, c="k", alpha=0.25, lw=0, zorder=2, rasterized=True)
    for k in ["mainshock-aftershock", "swarm", "persistent source"]:
        q = L[(L.label == k) & L.lon.between(*bbox[:2]) & L.lat.between(*bbox[2:])]
        ax.scatter(q.lon, q.lat, s=7, c=LAB_COL[k], lw=0, alpha=0.8, zorder=3, rasterized=True)
    pb2002(ax, bbox, color="#c00000", lw=1.8, zorder=4)
    lat0, lon0, rk = FORTUNA
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(lon0 + rk / (111.2 * np.cos(np.deg2rad(lat0))) * np.cos(th), lat0 + rk / 111.2 * np.sin(th),
            color="#9467bd", lw=2.5, zorder=7)
    ax.axhline(FA_SOUTH_EDGE, xmin=0, xmax=1, color="k", lw=1.5, ls=":", zorder=5)
    ax.text(bbox[1] - 0.03, FA_SOUTH_EDGE - 0.012, "forearc region south edge", fontsize=14, zorder=9, ha="right",
            va="top", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    t = traces()
    inb = t.mid_lon.between(*bbox[:2]) & t.mid_lat.between(*bbox[2:])
    draw_traces(ax, t[inb], label_ids=set(t.id[inb]), fs=14, sep=(0.13, 0.03))
    extra = [Line2D([], [], color="#c00000", lw=1.8, label="PB2002"),
             Line2D([], [], color="#9467bd", lw=2.5, label="Fortuna box (5 km)")]
    extra += [Line2D([], [], marker="o", color="w", mfc=c, ms=9, lw=0, label=k) for k, c in LAB_COL.items()]
    trace_legend(ax, extra, outside=True)
    ax.set_title("Mendocino triple junction: traces and slip style (rule 1)")
    save(fig, "F4_mtj_traces_labels")


# ---------------------------------------------------------------------------------------------------------- F5
def fig5():
    b = pd.read_csv(f"{SG}/boundary_type_pooled.csv")
    order = ["ridge", "transform", "arc", "intraplate", "subducting plate", "triple junction"]
    arms = [("v4B_v4BM", "#d62728", "o"), ("v4B", "#ff9896", "s"), ("v6.3", "#1f77b4", "^"), ("v6.1", "#555555", "v")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    for ax, rule in zip(axs, [1, 2]):
        for k, (arm, col, mk) in enumerate(arms):
            q = b[(b.arm == arm) & (b.rule == rule)].set_index("seg_type").reindex(order)
            x = np.arange(len(order)) + (k - 1.5) * 0.17
            ax.errorbar(x, 100 * q.swarm, yerr=[100 * (q.swarm - q.swarm_lo), 100 * (q.swarm_hi - q.swarm)],
                        fmt=mk, ms=9 if k == 0 else 7, color=col, capsize=3, lw=2.2 if k == 0 else 1.3,
                        label=arm + (" (primary)" if k == 0 else ""))
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels(["ridge", "transform", "arc", "intra-\nplate", "subduct.\nplate", "triple\njunction"])
        ax.set_title(f"rule {rule}")
        ax.grid(axis="y", color="0.9")
    axs[0].set_ylabel("swarm share of labelled events (%)")
    axs[0].legend(loc="upper right")
    fig.suptitle("Swarm share by boundary type, 95 % cluster-bootstrap intervals", y=1.0)
    fig.tight_layout()
    save(fig, "F5_swarm_share_boundary_type")


# ---------------------------------------------------------------------------------------------------------- F6
def fig6():
    L = pd.read_parquet(f"{LAB}/v4B_v4BM/events_labels.parquet",
                        columns=["set", "seg", "lat", "tday", "label", "label_r2"])
    L = L[(L.set == "L") & (L.seg != "MSH")]
    t = EPOCH + (L.tday.values * 86400).astype("timedelta64[s]")
    fig, axs = plt.subplots(2, 1, figsize=(13, 13), sharex=True)
    med = L.groupby("seg").lat.median()
    for ax, col, rl in [(axs[0], "label", "rule 1"), (axs[1], "label_r2", "rule 2")]:
        bg = L[col].isin(["background", "multiplet"]).values
        ax.scatter(t[bg], L.lat.values[bg], s=1.2, c="0.6", lw=0, alpha=0.5, rasterized=True)
        for k in ["mainshock-aftershock", "swarm", "persistent source"]:
            q = (L[col] == k).values
            ax.scatter(t[q], L.lat.values[q], s=5, c=LAB_COL[k], lw=0, alpha=0.8, rasterized=True, label=k)
        ax.set_ylabel(f"latitude ({rl})")
        ax.set_ylim(39.8, 51.2)
        prev = -1e9
        for s, y in med.sort_values().items():
            y = max(y, prev + 0.42)
            prev = y
            ax.text(1.005, (y - 39.8) / 11.4, s, transform=ax.transAxes, fontsize=14, va="center")
        ax.grid(color="0.92")
    axs[0].scatter([], [], s=5, c="0.6", label="background or multiplet")
    axs[0].legend(loc="upper left", ncol=2, markerscale=3, framealpha=0.9)
    axs[0].set_title("Labelled events in time, v4B places and McBrearty M (D-B210)")
    axs[1].set_xlabel("origin time (UTC)")
    fig.tight_layout()
    save(fig, "F6_time_latitude_labels")


FIGS = dict(F1=fig1, F2=fig2, F3=fig3, F4=fig4, F5=fig5, F6=fig6)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", default=",".join(FIGS))
    a = ap.parse_args()
    for k in a.figs.split(","):
        FIGS[k]()
