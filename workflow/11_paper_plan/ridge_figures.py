"""Figures of the ridge-style scoping report (D-B119 study 2). Inputs: tables and work files of ridge_coverage.py and
ridge_depth_diag.py. Descriptive only (counts, coverage, location-quality diagnostics); no style statistic."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import xarray as xr

import ridge_common as R

F = R.OUT / "figures"
F.mkdir(parents=True, exist_ok=True)
T = R.OUT / "tables"
WD = R.WORK / "depth"
WC = R.WORK / "coverage"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "font.family": "DejaVu Sans"})
INK = "#222222"
C = {"A": "#0072B2", "B": "#56B4E9", "C": "#E69F00", "D": "#BBBBBB"}
SEGC = {"GR_S": "#D55E00", "GR_N": "#E69F00", "CLEFT": "#999933", "VANCE": "#117733", "AXIAL": "#CC79A7",
        "COAX": "#44AA99", "NSYM": "#88CCEE", "ENDV": "#0072B2", "EXPL": "#332288"}


def coast(ax):
    try:
        xs, ys = [], []
        for line in open(R.WD1 / "paper_plan/q2_depth_limit/coast_i.txt"):
            if line.startswith(">"):
                if xs:
                    ax.plot(xs, ys, color="#888888", lw=0.5, zorder=1)
                xs, ys = [], []
            else:
                a = line.split()
                xs.append(float(a[0]))
                ys.append(float(a[1]))
        if xs:
            ax.plot(xs, ys, color="#888888", lw=0.5, zorder=1)
    except FileNotFoundError:
        pass


def fig_map():
    c = pd.read_parquet(WC / "v61_aseg.parquet")
    st = R.stations()
    st = st[st.elev_m < -500].drop_duplicates("sid")
    fig, ax = plt.subplots(figsize=(6.3, 7.2))
    coast(ax)
    bg = c[(c.aseg == "") & c.lon.between(-131.6, -124.0) & c.lat.between(40.0, 49.6)]
    ax.scatter(bg.lon, bg.lat, s=0.3, c="#dddddd", lw=0, zorder=2, rasterized=True)
    r = c[c.aseg != ""]
    for t in ("D", "C", "B", "A"):
        g = r[r.tier == t]
        ax.scatter(g.lon, g.lat, s=0.8 if t in "CD" else 1.2, c=C[t], lw=0, zorder=3, rasterized=True,
                   label=f"tier {t} ({len(g):,})")
    for code, x, y in R.axes():
        ax.plot(x, y, color=INK, lw=1.2, zorder=4)
    for code, x, y in R.transforms():
        ax.plot(x, y, color="#666666", lw=0.9, ls="--", zorder=4)
    ax.scatter(st.lon, st.lat, marker="^", s=9, facecolor="white", edgecolor=INK, lw=0.5, zorder=5, label="OBS (all epochs)")
    for name, code, a, b, _ in R.SEGMENTS:
        y = 0.5 * (a + b)
        if code == "EXPL":
            y = 48.9
        ax.text(-131.55, y, code, color=SEGC[code], fontsize=7, fontweight="bold", va="center", zorder=6)
        ax.plot([-131.0, -130.85], [a, a], color=SEGC[code], lw=0.8)
    for lab, box in (("MLDD / Wilcock 2016", (-130.06, -129.93, 45.90, 46.01)),
                     ("Krauss 2023 (NV)", (-129.25, -128.95, 47.80, 48.10))):
        x0, x1, y0, y1 = box
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="#CC79A7", lw=1.0, zorder=6)
        ax.text(x1 + 0.05, y1, lab, fontsize=6.5, color="#CC79A7", va="bottom", zorder=6)
    ax.set_xlim(-131.6, -124.0)
    ax.set_ylim(40.0, 49.6)
    ax.set_aspect(1 / np.cos(np.radians(45)))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o", ms=4, mfc=C[t], mec="none", label=f"tier {t} ({int((r.tier == t).sum()):,})")
          for t in ("A", "B", "C", "D")]
    hs += [Line2D([], [], ls="", marker="^", ms=5, mfc="white", mec=INK, label="OBS (all epochs)"),
           Line2D([], [], color=INK, lw=1.2, label="v2 spreading axis"),
           Line2D([], [], color="#666666", lw=0.9, ls="--", label="v2 transform")]
    ax.legend(handles=hs, loc="lower right", frameon=True, framealpha=0.9, edgecolor="none")
    ax.set_title("v6.1 events within 15 km of a v2 spreading axis (closer to it than to a transform)", loc="left")
    fig.tight_layout()
    fig.savefig(F / "f1_map.png")
    plt.close(fig)


def fig_timeline():
    s = pd.read_csv(T / "coverage_obs_within30km_by_month.csv", parse_dates=["month"])
    c = pd.read_parquet(WC / "v61_aseg.parquet")
    ey = pd.read_csv(T / "coverage_external_per_year.csv")
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    codes = R.SEG_CODES[::-1]
    ext_col = "#CC79A7"
    for i, code in enumerate(codes):
        g = s[(s.segment == code) & (s.n_obs_30km > 0)]
        for m in g.month:
            ax.add_patch(plt.Rectangle((mdates.date2num(m), i - 0.32), 30, 0.28, color="#0072B2", lw=0))
        ev = c[c.aseg == code].set_index("t").resample("MS").size()
        if len(ev):
            v = np.log10(ev.clip(lower=1).values)
            ax.bar(ev.index, 0.3 * v / 4.5, bottom=i + 0.0, width=28, color="#555555", align="edge")
        py = ey[(ey.segment == code) & (ey.n >= 20)]
        tot = py.groupby("catalog").n.sum()
        for k, cat in enumerate([x for x in tot.index if tot[x] >= 1000]):
            yy = i + 0.36 + 0.1 * k
            for _, r in py[py.catalog == cat].iterrows():
                a = pd.Timestamp(f"{int(r.year)}-01-01")
                ax.plot([a, a + pd.Timedelta(days=364)], [yy, yy], color=ext_col, lw=2.2, solid_capstyle="butt")
            last = pd.Timestamp(f"{int(py[py.catalog == cat].year.max())}-12-31")
            ax.text(last, yy, " " + cat, fontsize=5.5, va="center", color=ext_col)
    ax.set_yticks(range(len(codes)))
    ax.set_yticklabels(codes)
    ax.set_xlim(pd.Timestamp("1995-01-01"), pd.Timestamp("2029-06-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(-0.6, len(codes) - 0.1)
    ax.axvspan(pd.Timestamp("2014-11-01"), pd.Timestamp("2015-09-30"), color="#f2e6ee", zorder=0)
    ax.text(pd.Timestamp("2015-03-01"), len(codes) - 0.2, "Axial OOI + Gorda OBS\n2014-11 to 2015-09", fontsize=6,
            ha="center", va="top")
    ax.set_title("Blue: months with >= 1 OBS within 30 km of the axis (v6.1 picks); grey bars: v6.1 events per month "
                 "(log); pink: external catalogs", loc="left", fontsize=7)
    fig.tight_layout()
    fig.savefig(F / "f2_timeline.png")
    plt.close(fig)


def fig_depth_vs_station():
    c = pd.read_parquet(WD / "cat_seg.parquet")
    c = c[c.seg.isin(["GR", "AX", "JR", "EN", "EXR"]) & c.loc_source.eq("nll3d")]
    bins = [0, 5, 10, 15, 30, 60, 1000]
    labs = ["0-5", "5-10", "10-15", "15-30", "30-60", ">60"]
    c["b"] = pd.cut(c.dist_min, bins, labels=labs)
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    segs = ["AX", "GR", "JR", "EN", "EXR"]
    cols = {"AX": "#CC79A7", "GR": "#D55E00", "JR": "#009E73", "EN": "#0072B2", "EXR": "#332288"}
    w = 0.15
    for k, sg in enumerate(segs):
        for j, lb in enumerate(labs):
            g = c[(c.seg == sg) & (c.b == lb)].bsf.dropna()
            if len(g) < 10:
                continue
            x = j + (k - 2) * w
            q = np.quantile(g, [0.1, 0.5, 0.9])
            ax.plot([x, x], [q[0], q[2]], color=cols[sg], lw=1.2)
            ax.plot(x, q[1], "o", color=cols[sg], ms=3.5, label=sg if j == 0 or (sg in ("EN", "EXR", "JR") and lb in ("15-30", "30-60") and not ax.get_legend_handles_labels()[1].count(sg)) else None)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs)
    ax.set_xlabel("distance from the epicentre to the nearest station with a pick (km)")
    ax.set_ylabel("depth below the seafloor (km)")
    ax.invert_yaxis()
    ax.axhspan(0, 4, color="#eeeeee", zorder=0)
    ax.text(5.45, 2.0, "published ridge-axis\nrange (<= ~4 km)", fontsize=6, ha="right", va="center")
    h, l = ax.get_legend_handles_labels()
    d = dict(zip(l, h))
    ax.legend([d[s] for s in segs if s in d], [s for s in segs if s in d], frameon=False, ncol=5, loc="lower left")
    ax.set_title("Ridge-axis events (all tiers, v6.1): median and 10-90 % of depth by nearest-station distance "
                 "(bins with >= 10 events)", loc="left", fontsize=7)
    fig.tight_layout()
    fig.savefig(F / "f3_depth_vs_station.png")
    plt.close(fig)


def fig_scan():
    z = pd.read_parquet(WD / "zscan_grE.parquet")
    c = pd.read_parquet(WD / "cat_seg.parquet").set_index("ID")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.2))
    ax = axs[0]
    cols = {"all": INK, "Ponly": "#0072B2", "far30": "#D55E00", "near30": "#009E73", "noS_near": "#E69F00"}
    for v, col in cols.items():
        g = z[z.variant == v].copy()
        g["bsf"] = g.z + c.surface_km.reindex(g.ID).values
        g["rel"] = g.mis - g.groupby("ID").mis.transform("min")
        g["zb"] = np.round(g.bsf)
        m = g.groupby("zb").rel.median()
        m = m[(m.index >= -1) & (m.index <= 35)]
        ax.plot(m.values, m.index, color=col, lw=1.3, label=f"{v} (n {g.ID.nunique()})")
    ax.set_ylim(35, -1)
    ax.set_xlabel("misfit above the event's minimum (s, median)")
    ax.set_ylabel("fixed depth below the seafloor (km)")
    ax.legend(frameon=False, fontsize=6)
    ax.set_title("a  fixed-depth scans (3-D grids)", loc="left")
    ax = axs[1]
    rs = pd.read_parquet(WD / "resid_grE.parquet")
    rs["db"] = pd.cut(rs.epi, [0, 10, 20, 40, 70, 100, 150, 250])
    for (case, pha), g in rs.groupby(["case", "pha"]):
        m = g.groupby("db", observed=True).res.median()
        x = [iv.mid for iv in m.index]
        ax.plot(x, m.values, marker="o" if pha == "P" else "s", ms=3, lw=1,
                color="#0072B2" if case == "best" else "#D55E00", ls="-" if pha == "P" else "--",
                label=f"{pha}, {case}")
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("epicentral distance (km)")
    ax.set_ylabel("residual obs - pred (s, median)")
    ax.legend(frameon=False, fontsize=6)
    ax.set_title("b  residuals vs distance", loc="left")
    ax = axs[2]
    J = pd.read_parquet(WD / "jk_grE.parquet")
    J["bsf"] = J.zbest + c.surface_km.reindex(J.ID).values
    g = J[J["rank"] <= 6].groupby("rank").bsf.quantile([0.1, 0.5, 0.9]).unstack()
    ax.errorbar(g.index, g[0.5], yerr=[g[0.5] - g[0.1], g[0.9] - g[0.5]], fmt="o", color=INK, ms=3.5, lw=0.8)
    allb = z[z.variant == "all"].copy()
    allb["bsf"] = allb.z + c.surface_km.reindex(allb.ID).values
    med_all = allb.loc[allb.groupby("ID").mis.idxmin()].bsf.median() if False else \
        np.median([h.bsf.values[h.mis.values.argmin()] for _, h in allb.groupby("ID")])
    ax.axhline(med_all, color="#999999", ls="--", lw=0.8)
    ax.text(6.2, med_all, "all stations", fontsize=6, va="bottom", ha="right")
    ax.set_xlabel("station removed (0 = nearest)")
    ax.set_ylabel("best depth below the seafloor (km)")
    ax.invert_yaxis()
    ax.set_title("c  jackknife over stations", loc="left")
    fig.tight_layout()
    fig.savefig(F / "f4_depth_scans.png")
    plt.close(fig)


def fig_model():
    m = pd.read_csv(T / "depth_model_v042_gorda_box.csv")
    b = pd.read_parquet(WD / "oned_best.parquet")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.4), gridspec_kw=dict(width_ratios=[1, 1.3]))
    ax = axs[0]
    ax.plot(m.Vp, m.depth_km, "o-", color=INK, ms=3, label="v0.4.2 Vp (median, Gorda box)")
    ax.plot(m.Vp_start, m.depth_km, "--", color="#E69F00", lw=1, label="start model Vp")
    ax.plot(m.Brocher_Vp_of_Vs_start, m.depth_km, ":", color="#0072B2", lw=1.2, label="Brocher (2005) Vp(Vs start)")
    # CRUST1.0 Gorda plate cell (41.5 N, 125.5 W): mantle 7.85 below 9.56 km bsl
    zc = [3.56, 4.16, 4.16, 5.48, 5.48, 9.56, 9.56, 40]
    vc = [5.0, 5.0, 6.5, 6.5, 7.1, 7.1, 7.85, 7.85]
    ax.plot(vc, zc, color="#009E73", lw=1.2, label="CRUST1.0, Gorda plate cell")
    ax.axvline(7.8, color="#bbbbbb", lw=0.6)
    ax.set_ylim(36, 2)
    ax.set_xlim(4.5, 8.3)
    ax.set_xlabel("Vp (km/s)")
    ax.set_ylabel("depth below sea level (km)")
    ax.legend(frameon=False, fontsize=6, loc="lower left")
    ax.set_title("a  model under the Gorda region", loc="left")
    ax = axs[1]
    order = ["v042col", "v042col_mantle79", "ocean", "ocean_no2A", "ocean_slowmantle"]
    lab = {"v042col": "v0.4.2 column", "v042col_mantle79": "column, mantle 7.9", "ocean": "oceanic, mantle 7.9",
           "ocean_no2A": "oceanic, no layer 2A", "ocean_slowmantle": "oceanic, mantle 7.4"}
    for k, cl in enumerate(["N", "S"]):
        g = b[b.cluster == cl]
        for j, mo in enumerate(order):
            h = g[g.model == mo].zbest_bsf
            q = np.quantile(h, [0.1, 0.5, 0.9])
            y = j + (k - 0.5) * 0.3
            ax.plot([q[0], q[2]], [y, y], color=["#0072B2", "#D55E00"][k], lw=1.2)
            ax.plot(q[1], y, "o", color=["#0072B2", "#D55E00"][k], ms=4,
                    label=(["north cluster (G36D)", "south cluster (G21)"][k] if j == 0 else None))
        zc = g.drop_duplicates("ID").zcat_bsf.median()
        ax.axvline(zc, color=["#0072B2", "#D55E00"][k], ls=":", lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([lab[o] for o in order])
    ax.invert_yaxis()
    ax.set_xlabel("best depth below the seafloor (km); dotted: catalog median")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.set_title("b  same OBS picks, 1-D models", loc="left")
    fig.tight_layout()
    fig.savefig(F / "f5_model_1d.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in sys.argv[1:] or ["map", "timeline", "depth_vs_station", "scan", "model"]:
        globals()["fig_" + f]()
        print("fig", f, flush=True)
