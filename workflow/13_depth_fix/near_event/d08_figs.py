"""D1 step 8: figures (private study folder only).
F1 residual against distance by station class and region (P, S), baseline origin-time convention.
F2 OBS residual against distance before and after the best per-event depth shift, uniform velocity scaling and
   above-source scaling.
F3 model swap: OBS residual against distance in v0.5.2 (3D grids) and in published local 1D columns; and the per-event
   best depth shift in each model from arrivals within 70 km (near-only fit, free origin time).
F4 reference choice: OBS residual against distance per reference (ComCat nc, Morton 2023, Hutchinson 2023), deep-water
   and shelf/slope OBS, Gorda and Mendocino split by the v6.3 region label.
Statistic per 10 km bin: median over events of per-event medians (bins with >= 5 events).
Colours: reference categorical palette slots 1-4 in fixed order (blue, orange, aqua, yellow), with line style as a
second channel."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RES, SIG, WORK, l1_ot  # noqa: E402

FIG = RES / "figures"
REGS = ["Nootka-Explorer", "WA/OR margin", "Blanco", "Gorda/Mendocino"]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (1, 1))]
EDGES = np.r_[0:80:10, 80:160:20, 160:260:50]


def binned(R, col, min_ev=5):
    R = R[R[col].notna()].copy()
    R["b"] = pd.cut(R.epi_km, EDGES, right=False)
    e = R.groupby(["b", "key"], observed=True)[col].median().reset_index()
    g = e.groupby("b", observed=True)[col].agg(["size", "median"])
    g = g[g["size"] >= min_ev]
    mid = np.array([iv.mid for iv in g.index])
    return mid, g["median"].values


def style(ax):
    ax.axhline(0, color="#9c9c9c", lw=0.8)
    ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig1(R):
    f, axs = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey="row")
    for j, reg in enumerate(REGS):
        for i, ph in enumerate(("P", "S")):
            ax = axs[i, j]
            for k, (cl, lab) in enumerate([("shelfslope", "shelf/slope OBS"), ("deep", "deep-water OBS"), ("land", "land")]):
                q = R[(R.reg == reg) & (R.pha == ph) & (R.cls == cl)]
                x, y = binned(q, "r_conv")
                if len(x):
                    ax.plot(x, y, color=COL[k], ls=LS[k], lw=2, marker="o", ms=4, label=lab)
            q = R[(R.reg == reg) & (R.pha == ph) & R.cls.isin(["shelfslope", "deep"]) & (R.group == "ComCat")]
            x, y = binned(q, "r_conv")
            if len(x):
                ax.plot(x, y, color="#4a4a4a", ls=":", lw=1.5, label="OBS, ComCat refs only")
            style(ax)
            ax.set_title(f"{reg}, {ph}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{ph} residual (s), v0.5.2 at reference position")
            if i == 1:
                ax.set_xlabel("epicentral distance (km)")
    axs[0, 0].legend(fontsize=8, frameon=False)
    f.suptitle("D1-F1: residual vs distance at reference positions (origin time: land P, else all P); median of event medians per bin", fontsize=10)
    f.tight_layout(); f.savefig(FIG / "F1_residual_vs_distance_by_class_region.png", dpi=130); plt.close(f)


def fig2(R):
    f, axs = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey="row")
    var = [("r_conv", "reference position"), ("r_dz_all", "best depth shift / event"), ("r_k_uni", "uniform velocity scale / event"),
           ("r_c_up", "above-source scale / event")]
    for j, reg in enumerate(REGS):
        for i, ph in enumerate(("P", "S")):
            ax = axs[i, j]
            q = R[(R.reg == reg) & (R.pha == ph) & R.cls.isin(["shelfslope", "deep"])]
            for k, (c, lab) in enumerate(var):
                x, y = binned(q, c)
                if len(x):
                    ax.plot(x, y, color=COL[k], ls=LS[k], lw=2, marker="o", ms=4, label=lab)
            style(ax); ax.set_title(f"{reg}, {ph}, OBS (shelf/slope + deep)", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{ph} residual (s)")
            if i == 1:
                ax.set_xlabel("epicentral distance (km)")
    axs[0, 0].legend(fontsize=8, frameon=False)
    f.suptitle("D1-F2: OBS residual vs distance before and after one-parameter fits per event (plus origin time)", fontsize=10)
    f.tight_layout(); f.savefig(FIG / "F2_before_after_depth_and_velocity_fits.png", dpi=130); plt.close(f)


def near_ot(R):
    """3D residual with the origin time from P within 70 km (the swap's near-only rule): r_conv minus the weighted L1
    origin time of the near P residuals of the same event."""
    R = R[R.epi_km < 70].copy()
    w = 1.0 / np.where(R.pha == "P", SIG["P"], SIG["S"]) ** 2
    R["w"] = w
    sh = {k: l1_ot(g.r_conv.values, g.w.values) for k, g in R[R.pha == "P"].groupby("key") if len(g) >= 2}
    R["r_near0"] = R.r_conv - R.key.map(sh)
    return R


def fig3(R, S, Fs, Sp):
    f, axs = plt.subplots(3, 4, figsize=(16, 10.5))
    E = np.r_[0:80:10]
    for j, reg in enumerate(REGS):
        ms = [m for m in S[S.reg == reg].model.unique()]
        ms = [m for m in ms if m.startswith("v052col")] + [m for m in ms if not m.startswith("v052col")]
        keys = set(S[(S.reg == reg) & S.r_near0.notna()].key)
        Rn = near_ot(R[(R.reg == reg) & R.key.isin(keys)])
        for i, ph in enumerate(("P", "S")):
            ax = axs[i, j]
            q = Rn[(Rn.pha == ph) & Rn.cls.isin(["shelfslope", "deep"])]
            x, y = binned(q, "r_near0")
            ax.plot(x, y, color="#191919", lw=2.2, marker="o", ms=4, label="v0.5.2 3D grids")
            for k, m in enumerate(ms[:6]):
                q = S[(S.reg == reg) & (S.model == m) & (S.pha == ph) & S.cls.isin(["shelfslope", "deep"])]
                x, y = binned(q, "r_near0")
                if len(x):
                    ax.plot(x, y, color=COL[k], ls=LS[k], lw=1.8, label=m.replace("::" + reg, " (1D)"))
            style(ax); ax.set_title(f"{reg}, {ph}, OBS < 70 km, reference depth", fontsize=10); ax.set_xlim(0, 72)
            if j == 0:
                ax.set_ylabel(f"{ph} residual (s), origin time from P < 70 km")
            ax.set_xlabel("epicentral distance (km)")
        axs[0, j].legend(fontsize=7, frameon=False)
        ax = axs[2, j]
        data, labs = [], []
        data.append(Sp[Sp.reg == reg].dz_near.dropna().values); labs.append("v0.5.2 3D")
        for m in ms[:6]:
            data.append(Fs[(Fs.reg == reg) & (Fs.model == m)].dz_near.dropna().values); labs.append(m.replace("::" + reg, " 1D"))
        ax.boxplot(data, vert=False, showfliers=False, widths=0.6)
        ax.set_yticks(range(1, len(labs) + 1)); ax.set_yticklabels(labs, fontsize=7)
        ax.axvline(0, color="#9c9c9c", lw=0.8); ax.set_xlabel("depth shift, fit < 70 km (km, + = deeper)", fontsize=9)
        ax.grid(alpha=0.25, lw=0.5, axis="x")
    f.suptitle("D1-F3: model swap within 70 km - same picks, reference positions; origin time from P < 70 km; published 1D columns hung from each station", fontsize=10)
    f.tight_layout(); f.savefig(FIG / "F3_model_swap.png", dpi=130); plt.close(f)


def fig4(R):
    F = pd.read_parquet(WORK / "fits.parquet")[["key", "region"]]
    R = R.merge(F, on="key", how="left")
    R["reg2"] = np.where(R.reg == "Gorda/Mendocino", R.region, R.reg)
    panels = ["Gorda", "Mendocino", "WA/OR margin", "Nootka-Explorer"]
    refs = [("ComCat_nc", "ComCat nc"), ("Morton2023", "Morton 2023"), ("Hutchinson2023", "Hutchinson 2023")]
    f, axs = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey="row")
    for j, reg in enumerate(panels):
        for i, ph in enumerate(("P", "S")):
            ax = axs[i, j]
            for k, (src, lab) in enumerate(refs):
                for cl, ls, cl_lab in [("deep", "-", "deep-water OBS"), ("shelfslope", "--", "shelf/slope OBS")]:
                    q = R[(R.reg2 == reg) & (R.pha == ph) & (R.cls == cl) & (R.src == src)]
                    x, y = binned(q, "r_conv")
                    if len(x):
                        ax.plot(x, y, color=COL[k], ls=ls, lw=2, marker="o" if cl == "deep" else "s", ms=4, label=f"{lab}, {cl_lab}")
            style(ax); ax.set_title(f"{reg}, {ph}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{ph} residual (s), v0.5.2 at reference position")
            if i == 1:
                ax.set_xlabel("epicentral distance (km)")
            ax.legend(fontsize=7, frameon=False)
    f.suptitle("D1-F4: reference choice - same picks and model, position and depth from each reference; origin time from land P (else all P)", fontsize=10)
    f.tight_layout(); f.savefig(FIG / "F4_reference_choice.png", dpi=130); plt.close(f)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    R = pd.read_parquet(WORK / "resid.parquet"); R = R[R.reg.isin(REGS)]
    fig1(R); fig2(R); fig4(R)
    try:
        # interface-corrected swap tables (d11) when present
        suf = "_fixed" if (WORK / "swap_fits_fixed.parquet").exists() else ""
        S = pd.read_parquet(WORK / f"swap_resid{suf}.parquet"); Fs = pd.read_parquet(WORK / f"swap_fits{suf}.parquet")
        print("swap outputs:", suf or "uncorrected")
        fig3(R, S, Fs, pd.read_parquet(WORK / "fits_split.parquet"))
    except FileNotFoundError:
        print("swap not ready")
    print("figures in", FIG)


if __name__ == "__main__":
    main()
