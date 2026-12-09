"""N1a figures (PRIVATE; PNGs in OUT/figs). Every value is read from the N1a tables (n1a_scores.csv,
n1a_paired.csv, n1a_static_history.csv, n1a_shelf_slope_S_terms.csv) or the per-iteration term files in SCR.

  python n1a_figs.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from n1a_common import OUT, SCR, TAB, log  # noqa: E402

C = ["#257de0", "#f47230", "#00b894", "#f2a600"]        # categorical slots 1-4, fixed order (dataviz palette)
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})


def fig_iterations(S):
    refs = [("nootka", "Hutchinson seaward", "Nootka seaward - Hutchinson 2023"),
            ("blanco", "Lange", "Blanco - Lange 2026"),
            ("blanco", "S-P kuna Blanco W", "Blanco W - S-P depth (Kuna column)"),
            ("blanco", "S-P kuna Blanco E", "Blanco E - S-P depth (Kuna column)")]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), sharey=False)
    for a, (sname, ref, title) in zip(ax, refs):
        g = S[(S.set == sname) & (S.reference == ref) & (S.dist_class == "all")]
        for i, (arm, lab) in enumerate([("static", "static terms"), ("ssst", "SSST")]):
            h = pd.concat([g[g.arm == "it0"].assign(it=0), g[g.arm == arm]]).sort_values("it")
            if len(h) < 2:
                continue
            a.fill_between(h.it, h.ci_lo, h.ci_hi, color=C[i], alpha=0.15, lw=0)
            a.plot(h.it, h.median_km, color=C[i], marker="os"[i], ms=5, label=lab)
        a.axhline(0, color=INK2, lw=0.8)
        a.axvline(4, color=INK2, lw=0.8, ls=":")
        a.set_title(title, fontsize=9, color=INK)
        a.set_xlabel("iteration (0 = no terms; dotted: production stop, 4 updates)")
        n = g[g.arm == "it0"].n
        a.text(0.02, 0.02, f"n {int(n.iloc[0]) if len(n) else 0} pairs (it0)", transform=a.transAxes, color=INK2, fontsize=8)
    ax[0].set_ylabel("median depth minus reference (km)\nband: tile-block bootstrap 95 %")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figs" / "n1a_offset_vs_iteration.png", dpi=150)
    plt.close(fig)


def fig_terms_distance():
    f = SCR / "static_terms_all_iterations.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    for j, sname in enumerate(("nootka", "blanco")):
        h = pd.read_csv(TAB / "n1a_static_history.csv")
        K = int(h[h.set == sname].iteration.max()) if (h.set == sname).any() else None
        if K is None:
            continue
        tt = t[(t.it == K) & (t.n >= 10)]
        # terms of the set: the static run folder of the set (terms files are per set)
        tt = pd.read_csv(SCR / "static" / sname / f"terms_it{K}.csv").merge(
            t[["sta", "cls", "z"]].drop_duplicates("sta"), on="sta", how="left")
        tt = tt[tt.n >= 10]
        for i, ph in enumerate(("P", "S")):
            a = ax[i, j]
            for c, cls in enumerate(("land", "deep OBS", "shelf/slope OBS")):
                g = tt[(tt.phase == ph) & (tt.cls == cls)]
                a.scatter(g.dist_med, g["T"], s=14 + 0 * g.n, color=C[c], marker="o^s"[c], label=f"{cls} ({len(g)})",
                          edgecolor="white", linewidth=0.5)
            a.axhline(0, color=INK2, lw=0.8)
            a.set_title(f"{sname}: {ph} static terms, iteration {K} (n >= 10 picks)", fontsize=9, color=INK)
            a.set_ylabel("term (s)")
            a.legend(frameon=False, fontsize=8)
            if i == 1:
                a.set_xlabel("median event-station distance of the picks (km)")
    fig.tight_layout()
    fig.savefig(OUT / "figs" / "n1a_terms_vs_distance.png", dpi=150)
    plt.close(fig)


def fig_decomp(S):
    g = S[(S.set == "nootka") & S.arm.str.startswith("decomp_") & (S.reference == "Hutchinson seaward") &
          (S.dist_class == "all")].copy()
    if g.empty:
        return
    g["terms"] = np.where(g.arm.str.startswith("decomp_it0"), "it0 (no terms)", "converged static terms")
    g["variant"] = g.arm.str.replace("decomp_it0_", "").str.replace("decomp_static_", "")
    order = ["all", "obs_only", "land_only", "no_shelf", "P_only"]
    fig, a = plt.subplots(figsize=(7.5, 3.6))
    w = 0.38
    for i, lab in enumerate(["it0 (no terms)", "converged static terms"]):
        h = g[g.terms == lab].set_index("variant").reindex(order)
        x = np.arange(len(order)) + (i - 0.5) * w
        a.bar(x, h.median_km, width=w - 0.04, color=C[i], label=lab)
        a.errorbar(x, h.median_km, yerr=[h.median_km - h.ci_lo, h.ci_hi - h.median_km], fmt="none", ecolor=INK2, lw=1)
        for xx, n in zip(x, h.n):
            if np.isfinite(n):
                a.text(xx, 0.3, f"{int(n)}", ha="center", va="bottom", fontsize=7, color=INK)
    a.axhline(0, color=INK2, lw=0.8)
    a.set_xticks(np.arange(len(order)), ["all picks", "OBS only", "land only", "no shelf/slope OBS", "P only"])
    a.set_ylabel("median depth - Hutchinson (km)")
    a.set_title("Nootka seaward, pick-set decomposition (numbers: pairs located)", fontsize=9, color=INK)
    a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figs" / "n1a_nootka_decomposition.png", dpi=150)
    plt.close(fig)


def fig_shelf():
    f = TAB / "n1a_shelf_slope_S_terms.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    t = t[t.scheme == "static final"]
    t = t[t.n >= 10]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for a, (col, lab) in zip(ax, [("it0_med_res", "it0 median S residual, no terms (s)"),
                                  ("prod_v63_delay", "production v6.3 static S term (s)")]):
        for i, sname in enumerate(("nootka", "blanco")):
            g = t[t.set == sname]
            a.scatter(g[col], g.term, color=C[i], marker="os"[i], s=22, label=f"{sname} ({len(g)})", edgecolor="white",
                      linewidth=0.5)
        lim = [min(-0.5, np.nanmin(t[[col, "term"]].values)), max(3.2, np.nanmax(t[[col, "term"]].values))]
        a.plot(lim, lim, color=INK2, lw=0.8, ls=":")
        a.set_xlabel(lab)
        a.set_ylabel("N1a converged static S term (s)")
        a.legend(frameon=False, fontsize=8)
    fig.suptitle("Shelf/slope OBS (seafloor shallower than 2 km), S terms, stations with >= 10 picks", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figs" / "n1a_shelf_slope_S_terms.png", dpi=150)
    plt.close(fig)


def main():
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(TAB / "n1a_scores.csv")
    fig_iterations(S)
    fig_terms_distance()
    fig_decomp(S)
    fig_shelf()
    log(f"figures in {OUT / 'figs'}")


if __name__ == "__main__":
    main()
