"""P1 figure: H/V day curves and component PSDs per station (track P, D-B174). PRIVATE run folder only.

Marks on each panel: f0 picked by the pre-declared rule (p01_hv.py pick), the water-column resonance of the
vertical f_w = 1.5 / (4 h) (h = water depth, km), the infragravity/compliance cut-off f_c = sqrt(g / (2 pi h)) (below
it seafloor loading by infragravity waves raises the vertical), and, for comparison only, the frequency a layer
would need to give the production S term as its vertical S time, 1 / (4 term_S).

Usage: python p04_fig_hv.py --stations-csv <p00_stations.csv> --out <dir> --fig <png>
"""
import argparse
import glob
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
    ap.add_argument("--fig", required=True)
    a = ap.parse_args()
    S = pd.read_csv(a.stations_csv).set_index("sta")
    H = pd.read_csv(os.path.join(a.out, "hv_stations.csv")).set_index("sta")
    n = len(S)
    fig, ax = plt.subplots(2, n, figsize=(2.6 * n, 6.4), sharex=True, squeeze=False)
    for j, sta in enumerate(S.index):
        r = S.loc[sta]
        files = sorted(glob.glob(os.path.join(a.out, "hv", sta, "*.npz")))
        curves = []
        for f in files:
            z = np.load(f)
            ax[0, j].loglog(z["f"], z["hv_gmean"], color="0.6", lw=0.7)
            curves.append(np.log10(z["hv_gmean"]))
            fq = z["f"]
        if curves:
            ax[0, j].loglog(fq, 10 ** np.mean(curves, 0), "k", lw=1.6)
            z = np.load(files[len(files) // 2])
            for c, col in (("Z", "C0"), ("1", "C1"), ("2", "C2")):
                ax[1, j].loglog(z["f"], z[f"psd_{c}"], color=col, lw=1, label=c)
        h = r.depth_bsl_km
        marks = [("f_w", 1.5 / (4 * h), "C0", ":"), ("f_c", np.sqrt(9.81 / (2 * np.pi * h * 1000)), "C3", ":")]
        if sta in H.index and np.isfinite(H.loc[sta, "f0_med_hz"]):
            marks.append(("f0", H.loc[sta, "f0_med_hz"], "k", "-"))
        if np.isfinite(r.term_S_s) and r.term_S_s > 0.05:
            marks.append(("1/(4 term_S)", 1 / (4 * r.term_S_s), "C2", "--"))
        for lab, fv, col, ls in marks:
            for i in (0, 1):
                ax[i, j].axvline(fv, color=col, ls=ls, lw=1)
            ax[0, j].text(fv, 0.12, lab, rotation=90, fontsize=6, color=col, va="bottom")
        ttl = f"{sta}\n{r.cls}, h {h:.2f} km\nterm S {r.term_S_s:+.2f} s" if np.isfinite(r.term_S_s) else sta
        ax[0, j].set_title(ttl, fontsize=8)
        ax[0, j].set_ylim(0.1, 30)
        ax[0, j].grid(which="both", alpha=0.2)
        ax[1, j].grid(which="both", alpha=0.2)
        ax[1, j].set_xlabel("Hz", fontsize=8)
        ax[0, j].tick_params(labelsize=7)
        ax[1, j].tick_params(labelsize=7)
    ax[0, 0].set_ylabel("H/V (gray: days; black: mean)", fontsize=8)
    ax[1, 0].set_ylabel("PSD (m/s)^2/Hz, middle day", fontsize=8)
    ax[1, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.fig, dpi=110)


if __name__ == "__main__":
    main()
