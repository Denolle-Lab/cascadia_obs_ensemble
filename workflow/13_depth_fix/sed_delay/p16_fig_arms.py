"""P2 (track P, plan EL-110): figure of the two-arm, two-band radial RF stacks per OBS (p15_rf_arms.py output),
with the positive peak picked in each arm-band and, at the calibration OBS, Zhu 2020's dT (both Table 1 entries
where there are two) and the +-0.3 s pass band. PRIVATE run folder only (event list from an unpublished association).

Colour = arm (S: chain, blue; E: independent, orange; slots 1-2 of the dataviz reference palette); line style = band
(1-8 Hz solid, 2-10 Hz dashed), so arm and band are not told by colour alone. Each stack is divided by its own
direct-P amplitude (largest |value| within 0.2 s of zero lag) so that the two deconvolutions share a scale.
Pick markers: filled = the arm-band passes its checks, open = it does not.

Usage: python p16_fig_arms.py --out <p2 dir> --arms <psp_arms.csv> --fig <png> [--calib <calibration.csv>]
       [--only STA,STA] [--ncol 4]
"""
import argparse
import os

import numpy as np
import pandas as pd

C = {"S": "#257de0", "E": "#f47230"}
LS = {"mid": "-", "hi": "--"}
BAND = {"mid": "1-8 Hz", "hi": "2-10 Hz"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--fig", required=True)
    ap.add_argument("--calib", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--ncol", type=int, default=4)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    A = pd.read_csv(a.arms).set_index("sta")
    stas = a.only.split(",") if a.only else A.index.tolist()
    K = pd.read_csv(a.calib) if a.calib else None
    if K is not None:
        K["sta"] = K.station.str.split(".").str[0] + "." + K.station.str.split(".").str[1]
        K = K.set_index("sta")
        order = K.sort_values(["zhu_site", "role", "zhu_dist_km"]).index.tolist()
        stas = [s for s in order if s in stas]
    stas = [s for s in stas if os.path.exists(os.path.join(a.out, "rf", s, "rf_arms_stacks.npz"))]
    n = len(stas)
    nc = min(a.ncol, max(n, 1))
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.3 * nr), squeeze=False)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    for ax, s in zip(axs.flat, stas):
        z = np.load(os.path.join(a.out, "rf", s, "rf_arms_stacks.npz"))
        lag = z["lag"]
        w = A.loc[s]
        m = (lag >= -1.0) & (lag <= 6.0)
        if K is not None and s in K.index:
            k = K.loc[s]
            for zd, ls in ((k.zhu_dT_s, "-"), (k.get("zhu2_dT_s", np.nan), ":")):
                if np.isfinite(zd):
                    ax.axvspan(zd - 0.3, zd + 0.3, color=GRID, alpha=0.5, lw=0, zorder=0)
                    ax.axvline(zd, color=INK2, lw=1.0, ls=ls, zorder=1)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        for arm in ("S", "E"):
            for bn in ("mid", "hi"):
                key = f"{arm}_{bn}"
                if key not in z.files:
                    continue
                y = z[key]
                p0 = np.abs(y[np.abs(lag) <= 0.2]).max()
                y = y / p0 if p0 > 0 else y
                ax.plot(lag[m], y[m], color=C[arm], ls=LS[bn], lw=1.4 if bn == "mid" else 1.1, zorder=3)
                t = w.get(f"{key}_lag_s", np.nan)
                if np.isfinite(t):
                    yi = np.interp(t, lag, y)
                    ok = str(w.get(f"{key}_valid")) == "True"
                    ax.plot(t, yi, "o", ms=6, mfc=C[arm] if ok else "white", mec=C[arm], mew=1.5, zorder=4)
        if not any(f"{x}_{b}" in z.files for x in ("S", "E") for b in ("mid", "hi")):
            ax.text(0.5, 0.5, "no event passed the SNR test", transform=ax.transAxes, ha="center", fontsize=7,
                    color=INK2)
            ax.set_yticks([])
        nn = "/".join(str(int(w.get(f"{x}_n", 0)) if np.isfinite(w.get(f"{x}_n", np.nan)) else "0")
                      for x in ("S_mid", "S_hi"))
        title = f"{s}  flag {w.psp_flag}  n(S) {nn}"
        if K is not None and s in K.index:
            title = f"{s} ({K.loc[s, 'role'][:3]}, {K.loc[s, 'zhu_site'].replace('zhu2020_', '')})  " \
                    f"flag {w.psp_flag}  n(S) {nn}"
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlim(-1, 6)
        ax.tick_params(labelsize=7, colors=INK2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(INK2)
    for ax in axs.flat[max(0, n - nc):n]:
        ax.set_xlabel("lag after P (s)", fontsize=8, color=INK)
    for ax in axs[:, 0]:
        ax.set_ylabel("radial RF / direct P", fontsize=8, color=INK)
    h = [Line2D([], [], color=C["S"], ls="-", label="arm S 1-8 Hz"),
         Line2D([], [], color=C["S"], ls="--", label="arm S 2-10 Hz"),
         Line2D([], [], color=C["E"], ls="-", label="arm E 1-8 Hz"),
         Line2D([], [], color=C["E"], ls="--", label="arm E 2-10 Hz"),
         Line2D([], [], marker="o", color=INK2, ls="", mfc=INK2, label="pick, checks pass"),
         Line2D([], [], marker="o", color=INK2, ls="", mfc="white", label="pick, checks fail")]
    if K is not None:
        h += [Line2D([], [], color=INK2, ls="-", label="Zhu 2020 dT (+-0.3 s shaded)"),
              Line2D([], [], color=INK2, ls=":", label="second Zhu entry")]
    h.append(Line2D([], [], ls="", label="n(S): events in arm S, 1-8 / 2-10 Hz"))
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07 if nr > 1 else 0.14, 1, 1))
    fig.savefig(a.fig, dpi=150)
    print(a.fig, n)


if __name__ == "__main__":
    main()
