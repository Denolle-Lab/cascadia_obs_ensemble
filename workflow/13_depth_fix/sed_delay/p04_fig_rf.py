"""P1 figure: receiver-function stacks per station (track P, D-B174). PRIVATE run folder only.

Per station: radial RFs sorted by back-azimuth (image), the radial stack with a bootstrap 16-84 % band, the
transverse stack, and the orientation-free stack of the horizontal RF envelope. Marks: the picked Ps-P (radial and
envelope), and the H/V times t_S = 1/(4 f0) and 2 t_S (the negative PpSs+PsPs sediment multiple of a layer arrives
near 2 t_S).

Usage: python p04_fig_rf.py --stations-csv <p00_stations.csv> --out <dir> --tag local_hi --fig <png>
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fig", required=True)
    ap.add_argument("--tmax", type=float, default=8.0)
    a = ap.parse_args()
    S = pd.read_csv(a.stations_csv).set_index("sta")
    P = pd.read_csv(os.path.join(a.out, f"psp_{a.tag}.csv")).set_index("sta")
    H = pd.read_csv(os.path.join(a.out, "hv_stations.csv")).set_index("sta")
    stas = [s for s in S.index if os.path.exists(os.path.join(a.out, "rf", s, f"rf_{a.tag}.npz"))]
    if not stas:
        print("no rf files")
        return
    fig, ax = plt.subplots(2, len(stas), figsize=(2.7 * len(stas), 7), squeeze=False,
                           gridspec_kw=dict(height_ratios=[2, 1]))
    rng = np.random.default_rng(1)
    for j, sta in enumerate(stas):
        z = np.load(os.path.join(a.out, "rf", sta, f"rf_{a.tag}.npz"), allow_pickle=True)
        lag, R, T, E, baz = z["lag"], z["R"], z["T"], z["Henv"], z["baz"]
        o = np.argsort(baz)
        m = (lag >= -2) & (lag <= a.tmax)
        cl = np.percentile(np.abs(R[:, m]), 98) or 1.0
        ax[0, j].imshow(R[o][:, m], aspect="auto", cmap="RdBu_r", vmin=-cl, vmax=cl,
                        extent=[lag[m][0], lag[m][-1], len(o), 0], interpolation="nearest")
        ax[0, j].set_title(f"{sta} ({S.loc[sta, 'cls'].split()[0]})\n{a.tag}, n {len(R)}", fontsize=8)
        ax[0, j].set_ylabel("events by back-azimuth" if j == 0 else "", fontsize=7)
        bt = np.array([R[rng.integers(0, len(R), len(R))].mean(0) for _ in range(300)])
        st = R.mean(0)
        sc_ = np.abs(st[m]).max() or 1.0
        ax[1, j].fill_between(lag, np.percentile(bt, 16, 0) / sc_, np.percentile(bt, 84, 0) / sc_, color="0.8")
        ax[1, j].plot(lag, st / sc_, "k", lw=1, label="R")
        ax[1, j].plot(lag, T.mean(0) / sc_, "C3", lw=0.7, label="T")
        es = E.mean(0)
        ax[1, j].plot(lag, es / (np.abs(es[m]).max() or 1) - 1.2, "C0", lw=0.8, label="|H| env")
        if sta in P.index:
            for col, c in (("psp_R_s", "k"), ("psp_env_s", "C0")):
                v = P.loc[sta, col]
                if np.isfinite(v):
                    for i in (0, 1):
                        ax[i, j].axvline(v, color=c, lw=0.8, ls="--")
        if sta in H.index and np.isfinite(H.loc[sta, "tS_hv_s"]):
            ts = H.loc[sta, "tS_hv_s"]
            for v, lab in ((ts, "tS_hv"), (2 * ts, "2 tS_hv")):
                if v < a.tmax:
                    ax[1, j].axvline(v, color="C2", lw=1)
                    ax[1, j].text(v, 1.05, lab, fontsize=6, color="C2", rotation=90, va="bottom")
        ax[1, j].set_xlim(-2, a.tmax)
        ax[1, j].set_ylim(-2.4, 1.6)
        ax[1, j].set_xlabel("lag after P (s)", fontsize=7)
        ax[1, j].tick_params(labelsize=6)
        ax[0, j].tick_params(labelsize=6)
    ax[1, 0].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(a.fig, dpi=110)


if __name__ == "__main__":
    main()
