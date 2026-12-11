"""R1a figures (draft/test run, region config not signed off).

  python r1a_figures.py --g6-bins G6_BINS.csv --recovery RECOVERY.csv --diag-profiles PROFILES.csv.gz \
      --diag DIAG.csv --out FIGDIR [--tol-z 0.5]

1 fig_g6_by_distance.png  median and p95 |NLLoc grid time - bayes1d forward| per distance bin, column, phase, with the
                          declared tolerances.
2 fig_recovery_dz.png     ML depth miss of the synthetic events against the nearest picked station distance and against
                          NLLoc's own sigma_z, with the declared 0.5 km tolerance.
3 fig_recovery_profiles.png  for the events over tolerance: min over epicentre of chi2(z) (origin time solved, the
                          recipe's noise model) from the recipe grids and from exact times, with true and ML depths.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
TOL = {"P": (0.02, 0.05), "S": (0.035, 0.0875)}


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_g6(bins, out):
    b = pd.read_csv(bins)
    b["dmid"] = [np.mean([float(x) for x in s.strip("(]").split(",")]) for s in b.dbin]
    cols = list(dict.fromkeys(b.column))
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    for ax, ph in zip(axs, ("P", "S")):
        for k, c in enumerate(cols):
            s = b[(b.column == c) & (b.phase == ph)].sort_values("dmid")
            ax.plot(s.dmid, s["median"].abs() * 1e3, "-o", color=SERIES[k % 4], lw=2, ms=4, label=f"{c} median")
            ax.plot(s.dmid, s.p95_abs * 1e3, "--", color=SERIES[k % 4], lw=1.2, label=f"{c} p95")
        ax.axhline(TOL[ph][0] * 1e3, color=INK, lw=1, ls=":")
        ax.axhline(TOL[ph][1] * 1e3, color=INK, lw=1, ls="-.")
        ax.text(2, TOL[ph][0] * 1e3, " median tolerance", va="bottom", fontsize=7, color=INK2)
        ax.text(2, TOL[ph][1] * 1e3, " p95 tolerance", va="bottom", fontsize=7, color=INK2)
        ax.set_title(f"{ph}: NLLoc grid time - bayes1d forward", fontsize=9, color=INK)
        ax.set_xlabel("epicentral distance (km)", fontsize=8, color=INK2)
        ax.set_ylabel("|dt| (ms)", fontsize=8, color=INK2)
        style(ax)
    axs[1].legend(fontsize=6, frameon=False, loc="center right", ncol=1)
    fig.suptitle("R1a G6 forward check (DRAFT/TEST RUN, region config not signed off)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_g6_by_distance.png", dpi=160)
    plt.close(fig)


def fig_recovery(rec, out, tol):
    t = pd.read_csv(rec)
    keys = list(dict.fromkeys(zip(t.tile, t.column)))
    tiles = list(dict.fromkeys(t.tile))
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for k, (tile, col) in enumerate(keys):
        s = t[(t.tile == tile) & (t.column == col)]
        mk = "os^D"[tiles.index(tile) % 4]
        lab = f"{tile} {col}"
        axs[0].scatter(s.nearest_km, s.dz, s=22, marker=mk, color=SERIES[k % 4], edgecolor="white", lw=0.8, label=lab)
        axs[1].scatter(s.sigma_z, s.dz.abs(), s=22, marker=mk, color=SERIES[k % 4], edgecolor="white", lw=0.8)
    for y in (-tol, tol):
        axs[0].axhline(y, color=INK, lw=1, ls=":")
    axs[0].set_xlabel("nearest picked station (km)", fontsize=8, color=INK2)
    axs[0].set_ylabel("z_ML - z_true (km)", fontsize=8, color=INK2)
    axs[0].set_title(f"ML depth miss; dotted: declared tolerance +-{tol} km", fontsize=9, color=INK)
    axs[1].axhline(tol, color=INK, lw=1, ls=":")
    xs = np.linspace(0, max(1.0, float(t.sigma_z.max())), 50)
    axs[1].plot(xs, xs, color=INK2, lw=1, ls="--")
    axs[1].text(xs[-1], xs[-1], " |dz| = sigma_z", fontsize=7, color=INK2, ha="right", va="bottom")
    axs[1].set_xlabel("NLLoc sigma_z (km)", fontsize=8, color=INK2)
    axs[1].set_ylabel("|z_ML - z_true| (km)", fontsize=8, color=INK2)
    axs[1].set_title("miss against the location's own depth error", fontsize=9, color=INK)
    for ax in axs:
        style(ax)
    axs[0].legend(fontsize=6, frameon=False)
    fig.suptitle("R1a locator recovery, noise-free synthetics (DRAFT/TEST RUN, region config not signed off)",
                 fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_recovery_dz.png", dpi=160)
    plt.close(fig)


def fig_profiles(prof, diag, out, tol):
    p = pd.read_csv(prof)
    d = pd.read_csv(diag)
    d = d[d.dz.abs() > tol]
    if d.empty:
        return
    n = len(d)
    nc = min(3, n)
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.8 * nr), squeeze=False)
    for ax, (_, e) in zip(axs.ravel(), d.iterrows()):
        for k, T in enumerate(("grid", "exact")):
            s = p[(p.tile == e.tile) & (p.column == e.column) & (p.eid == e.eid) & (p["T"] == T)]
            if len(s):
                ax.plot(s.z, s.chi2_min_xy, color=SERIES[k], lw=2, label=f"{T} times")
        ax.axvline(e.z_true, color=INK, lw=1, ls="-", label="true depth")
        ax.axvline(e.z_ml, color=INK, lw=1, ls="--", label="NLLoc ML depth")
        ax.set_title(f"{e.tile} {e.column[:12]} miss {e.dz:+.2f} km\nnearest {e.nearest_km:.0f} km, "
                     f"{int(e.n_used)} arrivals, sigma_z {e.sigma_z_nlloc:.1f} km", fontsize=7, color=INK)
        ax.set_xlabel("z (km bsl)", fontsize=7, color=INK2)
        ax.set_ylabel("min_xy chi2", fontsize=7, color=INK2)
        style(ax)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    axs.ravel()[0].legend(fontsize=6, frameon=False)
    fig.suptitle("Misfit depth profiles of the missed events (DRAFT/TEST RUN, region config not signed off)",
                 fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_recovery_profiles.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g6-bins", required=True)
    ap.add_argument("--recovery", required=True)
    ap.add_argument("--diag-profiles", required=True)
    ap.add_argument("--diag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol-z", type=float, default=0.5)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_g6(a.g6_bins, out)
    fig_recovery(a.recovery, out, a.tol_z)
    fig_profiles(a.diag_profiles, a.diag, out, a.tol_z)


if __name__ == "__main__":
    main()
