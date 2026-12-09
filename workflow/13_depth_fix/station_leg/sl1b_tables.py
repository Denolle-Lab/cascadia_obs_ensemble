#!/usr/bin/env python
"""F2a stage 1b (draft/test run): summary tables of the cheap tests (halving, reference-difference) and figures.

tables/halving_summary.csv : raw Grid2Time lateness (T_B minus exact from B, nodes >= 0.45 km below z_src, R 5-60 km)
                             by station, phase, cell size and off-axis band, R >= 30 km, and the ratios of successive
                             cell sizes (the halving test: about 2 means first order in dx, i.e. discretisation).
tables/d1d_cheap_test.csv  : the reference-difference test at J68C and J63B (sl1b_delta_test), plain Podvin-Lecomte
                             error and D1D residual per world, phase and R.
figures/                   : G6 at the real geometry by azimuth (D1D against F2a's recipe), the halving test, the D1D
                             residual against distance per world.
Usage: python sl1b_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402


def p95(x):
    return float(np.percentile(np.abs(x), 95))


def halving(run):
    rows = []
    for f in sorted((run / "checks" / "halving").glob("raw_*.csv")):
        d = pd.read_csv(f)
        d = d[d.R >= 30]
        d["band"] = pd.cut(d.off_axis, [-0.1, 2, 10, 20, 45.1], labels=["on (<=2)", "2-10", "10-20", "20-45"])
        for (s, ph, dx, band), g in d.groupby(["sta", "phase", "dx", "band"], observed=True):
            rows.append(dict(station=s, phase=ph, dx=dx, band=str(band), n=len(g), median=round(g.dt.median(), 5),
                             p95abs=round(p95(g.dt), 5)))
        for (s, ph, dx), g in d.groupby(["sta", "phase", "dx"]):
            rows.append(dict(station=s, phase=ph, dx=dx, band="all", n=len(g), median=round(g.dt.median(), 5),
                             p95abs=round(p95(g.dt), 5)))
    H = pd.DataFrame(rows).sort_values(["station", "phase", "band", "dx"])
    rat = []
    for (s, ph, band), g in H.groupby(["station", "phase", "band"]):
        m = g.set_index("dx")["median"]
        rat.append(dict(station=s, phase=ph, band=band,
                        ratio_0p5_over_0p25=round(m.get(0.5, np.nan) / m.get(0.25, np.nan), 2),
                        ratio_0p25_over_0p125=round(m.get(0.25, np.nan) / m.get(0.125, np.nan), 2)))
    H = H.merge(pd.DataFrame(rat), on=["station", "phase", "band"])
    H.to_csv(run / "tables" / "halving_summary.csv", index=False)
    return H


def cheap(run):
    rows = []
    for f in sorted((run / "checks" / "delta_test").glob("d1d_raw_*.csv")):
        d = pd.read_csv(f)
        for (s, ph, w, R), g in d.groupby(["sta", "phase", "world", "R"]):
            rows.append(dict(station=s, phase=ph, world=w, R=R, n=len(g), pl_median=round(g.pl_err.median(), 5),
                             pl_p95abs=round(p95(g.pl_err), 5), d1d_median=round(g.d1d_err.median(), 5),
                             d1d_p95abs=round(p95(g.d1d_err), 5)))
    D = pd.DataFrame(rows)
    D.to_csv(run / "tables" / "d1d_cheap_test.csv", index=False)
    return D


def figures(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = run / "figures"
    fd.mkdir(exist_ok=True)
    files = sorted((run / "checks" / "g6").glob("rows_*_hung.csv.gz"))
    if files:
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        d = d[~d.near]
        fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
        for i, ph in enumerate("PS"):
            tol = B.G6[ph]
            for j, w in enumerate(["tile", "otherOZB.CN", "pert"]):
                ax = axs[i, j]
                g = d[(d.phase == ph) & (d.world.isin([w] if w != "otherOZB.CN" else [w, "otherJ69C.7D"]))]
                if g.empty:
                    continue
                b = g.groupby((g.az // 15) * 15)
                ax.plot(b.plain_dt.median().index, b.plain_dt.median().values, "-", color="0.5", label="F2a recipe")
                ax.plot(b.cand_dt.median().index, b.cand_dt.median().values, "-", color="C0", label="D1D median")
                ax.plot(b.cand_dt.quantile(0.95).index, b.cand_dt.quantile(0.95).values, ":", color="C0",
                        label="D1D 95th pct")
                ax.axhline(tol[0], color="C3", lw=0.8)
                ax.axhline(-tol[0], color="C3", lw=0.8)
                ax.axhline(0, color="k", lw=0.5)
                ax.set_title(f"{ph}, world {w} ('hung')", fontsize=9)
                if j == 0:
                    ax.set_ylabel("time minus exact (s)")
                if i == 1:
                    ax.set_xlabel("azimuth from station (deg)")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle("F2a stage 1b (draft/test run): G6 at the tile pick geometry x 72 azimuths, 11 stations pooled; "
                     "red = G6 median tolerance", fontsize=9)
        fig.tight_layout()
        fig.savefig(fd / "g6_azimuth_d1d_vs_f2a.png", dpi=130)
        plt.close(fig)
    H = pd.read_csv(run / "tables" / "halving_summary.csv")
    fig, ax = plt.subplots(figsize=(5, 4))
    for (s, ph), g in H[H.band.isin(["on (<=2)", "10-20"])].groupby(["station", "phase"]):
        for band, gg in g.groupby("band"):
            ax.loglog(gg.dx, gg["median"], "o-" if band == "10-20" else "s--", label=f"{s} {ph} {band}")
    x = np.array([0.125, 0.5])
    ax.loglog(x, 0.02 * x / 0.25, "k:", label="first order")
    ax.set_xlabel("Grid2Time cell (km)")
    ax.set_ylabel("median lateness, R >= 30 km (s)")
    ax.legend(fontsize=6)
    ax.set_title("halving test (draft/test run)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fd / "halving_test.png", dpi=130)
    plt.close(fig)


def main():
    run = Path(B.cfg()["run"])
    (run / "tables").mkdir(exist_ok=True)
    H = halving(run)
    print(H[H.band.isin(["on (<=2)", "10-20", "all"])].to_string(index=False))
    D = cheap(run)
    print(D[D.R.isin([30, 60])].to_string(index=False))
    figures(run)


if __name__ == "__main__":
    main()
