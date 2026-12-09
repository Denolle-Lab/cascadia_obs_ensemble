#!/usr/bin/env python
"""F2a stage 1 figures (written to the study folder only; the old-minus-new figure shows private numbers).

1. f2a_forward_dt_vs_distance.png: corrected grid (0.25 km nodes) minus exact layered time against distance, P and S,
   in the laterally homogeneous checks of every station (sources 0.5 km or more below the seafloor), G6 bands.
2. f2a_old_minus_new.png: production minus corrected time at the tile events, per station and phase (median and
   5-95 % range over the events the station picked), for each column definition present.

Usage: python sl_figs.py --study <study>/F/F2a [--lathom checks/forward/lathom/dx0.25]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sl_common as C  # noqa: E402


def forward(study, lathom, out):
    fig, axs = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True, constrained_layout=True)
    for sd in sorted(p for p in lathom.iterdir() if (p / "dt_0.25km_vs_vb.csv").exists()):
        d = pd.read_csv(sd / "dt_0.25km_vs_vb.csv")
        d = d[d.h_bsf >= 0.5]
        for ax, ph in zip(axs, "PS"):
            g = d[d.phase == ph]
            ax.scatter(g.X, g.dt, s=3, alpha=0.35, lw=0, color="0.35" if sd.name != C.LAND_CONTROL else "tab:orange")
    for ax, ph in zip(axs, "PS"):
        med, p95 = C.G6[ph]
        ax.axhspan(-med, med, color="tab:blue", alpha=0.08, lw=0)
        for v in (-p95, p95):
            ax.axhline(v, color="tab:blue", lw=0.8, ls="--")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel(f"{ph}: corrected - exact (s)")
        ax.set_ylim(-0.12, 0.12)
    axs[1].set_xlabel("epicentral distance (km)")
    axs[0].set_title("F2a corrected station leg, 0.25 km nodes: 10 tile OBS (grey) and OZB.CN (orange)\n"
                     "G6: shaded = median tolerance, dashed = p95 tolerance", fontsize=9)
    fig.savefig(out / "f2a_forward_dt_vs_distance.png", dpi=200)
    plt.close(fig)


def old_new(study, out):
    files = sorted(study.glob("old_minus_new_events*.csv"))
    if not files:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True, constrained_layout=True)
    stations = C.TILE_OBS + [C.LAND_CONTROL]
    for n, f in enumerate(files):
        d = pd.read_csv(f)
        d = d[(d.new_nodes == "0.25km") & d.picked]
        lab = f.stem.replace("old_minus_new_events", "") or "_gap"
        for ax, ph in zip(axs, "PS"):
            for i, s in enumerate(stations):
                g = d[(d.station == s) & (d.phase == ph)].old_minus_new.dropna()
                if g.empty:
                    continue
                y = i + 0.18 * (n - (len(files) - 1) / 2)
                ax.plot([g.quantile(0.05), g.quantile(0.95)], [y, y], color=f"C{n}", lw=1)
                ax.plot(g.median(), y, "o", color=f"C{n}", ms=4, label=lab.strip("_") if (i == 0) else None)
    for ax, ph in zip(axs, "PS"):
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel(f"{ph}: production - corrected (s)")
        ax.set_yticks(range(len(stations)))
        ax.set_yticklabels(stations, fontsize=7)
    axs[0].legend(fontsize=7, title="column", title_fontsize=7)
    axs[0].invert_yaxis()
    fig.suptitle("Tile t10_45 events (it2 positions), picked phases: median and 5-95 % (private)", fontsize=9)
    fig.savefig(out / "f2a_old_minus_new.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--lathom", default="checks/forward/lathom/dx0.25")
    a = ap.parse_args()
    study = Path(a.study)
    out = study / "figures"
    out.mkdir(exist_ok=True)
    forward(study, study / a.lathom, out)
    old_new(study, out)


if __name__ == "__main__":
    main()
