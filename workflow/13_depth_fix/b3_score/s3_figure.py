"""S3 figure (RULES_S3 section 6): figs/s3_blanco_full.png.

DRAFT/TEST RUN: region config not signed off (signed_off: null). PRIVATE input: the per-event table written by
s3_score.py in the private folder; the figure stays in the private run folder. Code only: no path or count in this file.
Panels: Lange 2026 as filed (bsl), Lange 2026 plus the merged-surface water depth (bsf reading), and near-OBS S-P (Kuna
column, unambiguous events) when P4 is computable (read from the verdict table). Reference depth (x) against arm depth
(y), km bsl, equal axes, depth down, 1:1 line and +/-10 km band; V grey, C-250-full blue, small marks with transparency.
Scored set only (events located in V and C-250-full); PQ50 (a) pairs.

Usage: python -I s3_figure.py <private events csv> <s3_verdicts.csv> <s3_measures.csv> <out png>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GREY, BLUE = "#7a7a7a", "#1f5fa8"


def panel(ax, D, ref, title, lim):
    x = D[ref].values
    g = np.linspace(*lim, 50)
    ax.fill_between(g, g - 10, g + 10, color="#ececec", lw=0, zorder=0)
    ax.plot(g, g, color="k", lw=0.8, zorder=1)
    ax.scatter(x, D.zV.values, s=4, c=GREY, alpha=0.35, lw=0, zorder=2, rasterized=True)
    ax.scatter(x, D.zC.values, s=4, c=BLUE, alpha=0.35, lw=0, zorder=3, rasterized=True)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("reference depth (km bsl)")
    ax.set_ylabel("arm depth (km bsl)")
    ax.set_title(title, fontsize=8.5)
    ax.grid(alpha=0.3, lw=0.5)


def word(V, datum):
    r = V[(V.row == "C-250-full vs V") & (V.datum == datum) & (V.reading == "WORD for this datum reading")]
    s = V[V.row.str.contains("DEV-S3-001") & (V.datum == datum) & V.reading.str.startswith("SENSITIVITY WORD")]
    w = r.word.iloc[0] if len(r) else "n/a"
    return w + (f" (DEV-S3-001, 3.0 km pairs out: {s.word.iloc[0]})" if len(s) else "")


def p1txt(Ms, datum):
    r = Ms[(Ms.row == "C-250-full vs V") & (Ms.reading == f"Lange {datum}, PQ50 (a)")
           & Ms.measure.str.startswith("P1")].iloc[0]
    lo = min(r.lo_s1, r.lo_s2, r.lo_s3)
    hi = max(r.hi_s1, r.hi_s2, r.hi_s3)
    return f"P1 {r.point:+.3f} [{lo:+.3f}, {hi:+.3f}], n_eff {int(r.n_eff)}"


def main(ev_csv, verd_csv, meas_csv, out_png):
    T = pd.read_csv(ev_csv)
    V = pd.read_csv(verd_csv, comment="#")
    Ms = pd.read_csv(meas_csv, comment="#")
    S = T[np.isfinite(T.zV) & np.isfinite(T.zC)].copy()
    L1 = S[np.isfinite(S.zL1)]
    L2 = S[np.isfinite(S.zL2)]
    P = S[np.isfinite(S.sp_kuna_unamb)]
    p4 = V[(V.row == "C-250-full vs V") & (V.reading == "(a)") & (V.datum == "bsl")].P4.iloc[0]
    show_sp = p4 != "not computable"
    n = 3 if show_sp else 2
    hi = np.nanmax(np.r_[L1.zL1, L2.zL2, L1.zV, L1.zC, P.zC if show_sp else [], P.zV if show_sp else []])
    lim = (0.0, max(40.0, float(np.ceil((hi + 2) / 5) * 5)))
    fig, axs = plt.subplots(1, n, figsize=(5.0 * n, 5.9))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.09, top=0.80, wspace=0.25)
    panel(axs[0], L1, "zL1", f"Lange 2026 as filed (bsl reading): n = {len(L1)} pairs\nword: {word(V, 'bsl')}\n"
          f"{p1txt(Ms, 'bsl')}", lim)
    panel(axs[1], L2, "zL2", f"Lange 2026 + merged-surface water depth (bsf reading): n = {len(L2)} pairs\n"
          f"word: {word(V, 'bsf')}\n{p1txt(Ms, 'bsf')}", lim)
    if show_sp:
        panel(axs[2], P, "sp_kuna_unamb", f"near-OBS S-P, Kuna column, unambiguous: n = {len(P)} events, "
              f"{P.sp_obs.nunique()} OBS\nP4 (bsl row): {p4}", lim)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", ms=4, mfc=GREY, mec=GREY, label="v6.3 (V)"),
         Line2D([], [], marker="o", ls="", ms=4, mfc=BLUE, mec=BLUE,
                label="C-250-full (J1, picks <= 250 km, static terms)"),
         Line2D([], [], color="k", lw=0.8, label="1:1"),
         plt.Rectangle((0, 0), 1, 1, fc="#ececec", label="+/-10 km")]
    axs[0].legend(handles=h, fontsize=7, loc="lower left", framealpha=0.9)
    nsp = "" if show_sp else f"; S-P panel not shown: P4 not computable ({len(P)} events, {P.sp_obs.nunique()} OBS)"
    fig.suptitle(f"DRAFT/TEST (region config not signed off). Blanco full relocation set, row C-250-full vs V (RULES_S3), "
                 f"scored set n = {len(S)} events{nsp}\nPQ50 (a) pairs; agreement with a reference, not an accepted "
                 "depth; intervals over 3 seeds, no p-values", fontsize=9)
    fig.savefig(out_png, dpi=200)
    print(out_png, len(S), len(L1), len(L2), len(P), show_sp)


if __name__ == "__main__":
    main(*sys.argv[1:5])
