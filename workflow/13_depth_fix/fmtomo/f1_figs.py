#!/usr/bin/env python
"""F1 figures: fm3d minus reference against distance (1D runs and tile t10_45), P and S, tolerance bands; the
production NLL recipe in 1D against exact times (nll1d_check.py).

Usage: python f1_figs.py --checks <study>/F/checks/forward --out <study>/F/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TOL = {"P": 0.05, "S": 0.0875}
RUNS_1D = [("stress_explicit", "explicit slow base + explicit Moho"), ("stress_top", "explicit slow base, Moho as nodes"),
           ("stress_nodes0.1", "slow layer as 0.1 km nodes"), ("wedge_explicit", "wedge, explicit"),
           ("wedge_top", "wedge, Moho as nodes"), ("v052s_top", "v0.5.2 column (J69C), sediment explicit"),
           ("v052s_allnodes0.1", "v0.5.2 column, all nodes")]


def residuals(d, ref):
    f = d / ref / "forward_check_residuals.csv"
    return pd.read_csv(f) if f.exists() else None


def fig_1d(chk, out):
    fig, axes = plt.subplots(len(RUNS_1D), 2, figsize=(10, 2.2 * len(RUNS_1D)), sharex=True)
    cols = {"C1": "#1f77b4", "C2": "#ff7f0e", "C3": "#2ca02c"}
    for i, (run, label) in enumerate(RUNS_1D):
        for j, ph in enumerate("PS"):
            ax = axes[i, j]
            ax.axhspan(-TOL[ph], TOL[ph], color="0.9", zorder=0)
            ax.axhline(0, color="0.5", lw=0.5)
            for cfg, c in cols.items():
                m = residuals(chk / "1d" / f"{run}__{cfg}", "own")
                if m is None:
                    continue
                m = m[m.phase == ph]
                ax.plot(m.distance_km, m.dt, ".", ms=2.5, color=c, label=cfg if (i == 0 and j == 0) else None)
            ax.set_ylim(-0.4, 0.4)
            ax.set_title(f"{run} ({label}) {ph}", fontsize=7)
            if j == 0:
                ax.set_ylabel("fm3d - exact (s)", fontsize=7)
            ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("distance (km)", fontsize=7)
    axes[0, 0].legend(fontsize=6, loc="lower left")
    fig.suptitle("fm3d against exact 1D times of its own model (grey: p95 tolerance; clipped at +-0.4 s)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "f1_1d_dt_vs_distance.png", dpi=150)
    plt.close(fig)


def fig_tile(chk, out):
    for cfg_dir in sorted((chk / "tile_t10_45").glob("C*")):
        fig, axes = plt.subplots(2, 2, figsize=(10, 6))
        for j, ph in enumerate("PS"):
            for k, (ref, lab) in enumerate((("fm3d_vs_nll_fine", "fm3d - NLL fine"), ("fm3d_vs_nll_wide", "fm3d - NLL wide"))):
                m = residuals(cfg_dir, ref)
                ax = axes[k, j]
                ax.axhspan(-TOL[ph], TOL[ph], color="0.9", zorder=0)
                ax.axhline(0, color="0.5", lw=0.5)
                if m is not None:
                    m = m[m.phase == ph]
                    sc = ax.scatter(m.distance_km, m.dt, c=m.source_depth_km, s=4, cmap="viridis", vmin=0, vmax=32)
                    if j == 1 and k == 0:
                        fig.colorbar(sc, ax=ax, label="source depth (km bsl)")
                ax.set_title(f"{lab}, {ph}, tile t10_45 {cfg_dir.name}", fontsize=8)
                ax.set_ylabel("dt (s)", fontsize=7)
                ax.set_xlabel("epicentral distance (km)", fontsize=7)
                ax.tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(out / f"f1_tile_t10_45_{cfg_dir.name}_dt_vs_distance.png", dpi=150)
        plt.close(fig)


def fig_nll1d(chk, out):
    """Production NLL recipe (T = Richardson grid, T0.5, T1) in a laterally homogeneous copy of each station's
    production column, minus exact 1D times."""
    sts = sorted(d for d in (chk / "nll1d").glob("*") if d.is_dir())
    if not sts:
        return
    fig, axes = plt.subplots(len(sts), 2, figsize=(10, 2.2 * len(sts)), sharex=True, squeeze=False)
    cols = {"T": "#d62728", "T05": "#1f77b4", "T1": "#7f7f7f"}
    for i, d in enumerate(sts):
        for j, ph in enumerate("PS"):
            ax = axes[i, j]
            ax.axhspan(-TOL[ph], TOL[ph], color="0.9", zorder=0)
            ax.axhline(0, color="0.5", lw=0.5)
            for lab, c in cols.items():
                m = residuals(d, f"{lab}_vs_exact")
                if m is None:
                    continue
                m = m[m.phase == ph]
                ax.plot(m.distance_km, m.dt, ".", ms=2.5, color=c,
                        label={"T": "T (production grid)", "T05": "T0.5", "T1": "T1"}[lab] if (i == 0 and j == 0) else None)
            ax.set_ylim(-1.0, 1.0)
            ax.set_title(f"{d.name} {ph}", fontsize=7)
            if j == 0:
                ax.set_ylabel("NLL - exact (s)", fontsize=7)
            ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("distance (km)", fontsize=7)
    axes[0, 0].legend(fontsize=6, loc="upper right")
    fig.suptitle("Production NLL recipe (v0.5.2 grids) in 1D copies of station columns against exact 1D times "
                 "(grey: p95 tolerance)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "f1_nll1d_dt_vs_distance.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_1d(Path(a.checks), out)
    fig_tile(Path(a.checks), out)
    fig_nll1d(Path(a.checks), out)


if __name__ == "__main__":
    main()
