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
        for i, (arm, lab) in enumerate([("static", "static terms (damped, zero-mean)"),
                                        ("ssst", "SSST (damped, zero-mean)"),
                                        ("prod_ssst", "production SSST (v6.3 it1-it2)"),
                                        ("ssst_obsS4", "SSST, OBS S residual cap 4 s")]):
            h = pd.concat([g[g.arm == "it0"].assign(it=0), g[g.arm == arm]]).sort_values("it")
            if len(h) < 2:
                continue
            a.fill_between(h.it, h.ci_lo, h.ci_hi, color=C[i], alpha=0.15, lw=0)
            a.plot(h.it, h.median_km, color=C[i], marker="os^D"[i], ms=5, label=lab)
        a.axhline(0, color=INK2, lw=0.8)
        a.axvline(4, color=INK2, lw=0.8, ls=":")
        n = g[g.arm == "it0"].n
        a.set_title(f"{title}\nn {int(n.iloc[0]) if len(n) else 0} pairs at it0", fontsize=9, color=INK)
        a.set_xlabel("iteration or pass (0 = it0, no terms)")
    ax[0].set_ylabel("median depth minus reference (km)\nband: tile-block bootstrap 95 %")
    hs, ls_ = ax[0].get_legend_handles_labels()
    fig.legend(hs, ls_, loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 0.045))
    fig.text(0.015, 0.01, "dotted line: production static stop (4 updates); production SSST = 2 passes (CharDist 9999, 16 km)",
             ha="left", va="bottom", color=INK2, fontsize=8)
    fig.tight_layout(rect=[0, 0.13, 1, 1])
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
    import json
    K = json.loads((SCR / "static" / "nootka" / "static.json").read_text())["iterations"]
    lab2 = f"static terms of iteration {K} (last)"
    g["terms"] = np.where(g.arm.str.startswith("decomp_it0"), "it0 (no terms)", lab2)
    g["variant"] = g.arm.str.replace("decomp_it0_", "").str.replace("decomp_static_", "")
    order = ["all", "obs_only", "land_only", "no_shelf", "P_only"]
    fig, a = plt.subplots(figsize=(7.5, 3.6))
    w = 0.38
    for i, lab in enumerate(["it0 (no terms)", lab2]):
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
    a.set_title("Nootka seaward, pick-set decomposition (numbers: Hutchinson pairs located; whiskers: tile-block 95 %)",
                fontsize=9, color=INK)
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
    from n1a_terms import W1
    if W1.exists():
        w1 = pd.read_csv(W1).set_index("sta")
        t = t.join(w1[["dS_5", "setting"]], on="sta")
        t.loc[t.setting != "margin (forearc domain)", "dS_5"] = np.nan
    else:
        t["dS_5"] = np.nan
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    for a, (col, lab) in zip(ax, [("it0_med_res", "it0 median S residual, no terms (s)"),
                                  ("prod_v63_it0_static_term", "production v6.3 it0 static S term (f03) (s)"),
                                  ("dS_5", "W1 published-column S delay to 5 km bsf\nminus v0.5.2 (s; margin OBS only)")]):
        for i, sname in enumerate(("nootka", "blanco")):
            g = t[t.set == sname]
            if g[col].notna().sum() == 0:
                continue
            a.scatter(g[col], g.term, color=C[i], marker="os"[i], s=22, label=f"{sname} ({int(g[col].notna().sum())})", edgecolor="white",
                      linewidth=0.5)
        if t[col].notna().sum() == 0:
            continue
        lim = [min(-0.5, np.nanmin(t[[col, "term"]].values)), max(3.2, np.nanmax(t[[col, "term"]].values))]
        a.plot(lim, lim, color=INK2, lw=0.8, ls=":")
        a.set_xlabel(lab)
        a.set_ylabel("N1a static S term, last iteration (s)")
        a.legend(frameon=False, fontsize=8)
    fig.suptitle("Shelf/slope OBS (seafloor shallower than 2 km), S terms, stations with >= 10 picks; dotted: 1:1", fontsize=9)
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
