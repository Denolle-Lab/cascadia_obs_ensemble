"""S2 figure (RULES_S1 section 6 as restricted by DEV-007): figs/s1_blanco.png.

DRAFT/TEST RUN: region config not signed off (signed_off: null). PRIVATE input: the per-event table written by
s2_score.py in the private folder; the figure stays in the private run folder. Code only: no path or count in this file.
Panels: Lange 2026 (reading 1, km bsl) and near-OBS S-P (Kuna column, unambiguous events). Reference depth (x)
against arm depth (y), km bsl, equal axes, depth down, 1:1 line and +/-10 km band. V grey circles, C-250 open
squares; PQ50 rows hollow (V) and thin dashed outline (C-250, already open); BB200-dead events as triangles (V grey,
C-250 open). No Bayesian series (DEV-005, DEV-007). Scored set only (chain events located in V and C-250).

Usage: python -I s2_figure.py <private events csv> <out png>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GREY, BLUE = "#6e6e6e", "#1f5fa8"


def panel(ax, D, ref, title, pq_col=None):
    x = D[ref].values
    lim_hi = np.nanmax(np.r_[x, D.zV.values, D.zC.values]) + 2
    lim = (0.0, max(40.0, float(np.ceil(lim_hi / 5) * 5)))
    g = np.linspace(*lim, 50)
    ax.fill_between(g, g - 10, g + 10, color="#e9e9e9", lw=0, zorder=0, label="+/-10 km")
    ax.plot(g, g, color="k", lw=0.8, zorder=1, label="1:1")
    pq = D[pq_col].values.astype(bool) if pq_col else np.zeros(len(D), bool)
    dead = D.bb200_dead.values.astype(bool)
    for is_dead, mk in ((False, "o"), (True, "^")):
        for is_pq in (False, True):
            s = (dead == is_dead) & (pq == is_pq)
            if not s.any():
                continue
            ax.scatter(x[s], D.zV.values[s], marker=mk, s=22, zorder=2,
                       facecolor="none" if is_pq else GREY, edgecolor=GREY, lw=0.8)
            ax.scatter(x[s], D.zC.values[s], marker="s" if not is_dead else "^", s=26, zorder=3, facecolor="none",
                       edgecolor=BLUE, lw=0.6 if is_pq else 1.0, linestyle="--" if is_pq else "-")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("reference depth (km bsl)")
    ax.set_ylabel("arm depth (km bsl)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3, lw=0.5)


def main(ev_csv, out_png):
    T = pd.read_csv(ev_csv)
    S = T[np.isfinite(T.zV) & np.isfinite(T.zC)].copy()
    S["pq50b"] = S.L_flag_ez.astype(bool) | S.L_flag_above1.astype(bool)
    L = S[np.isfinite(S.zL1)]
    P = S[np.isfinite(S.sp_kuna_unamb)]
    namb = int((S.sp_kuna_n >= 2).sum())
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 6.3))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.09, top=0.85, wspace=0.22)
    panel(axs[0], L, "zL1",
          f"Lange 2026, reading 1 (bsl): n = {len(L)} pairs\n(PQ50-flagged {int(L.pq50b.sum())}, BB200-dead {int(L.bb200_dead.sum())})",
          "pq50b")
    panel(axs[1], P, "sp_kuna_unamb",
          f"near-OBS S-P, Kuna column, unambiguous: n = {len(P)} events, {P.sp_obs.nunique()} OBS\n"
          f"(ambiguous {namb} not shown; P4 not computable below 20 pairs and 10 OBS)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc=GREY, mec=GREY, label="v6.3 (V)"),
         Line2D([], [], marker="s", ls="", mfc="none", mec=BLUE, label="C-250 (J1, picks <= 250 km, static terms)"),
         Line2D([], [], marker="o", ls="", mfc="none", mec=GREY, label="PQ50 (b) excluded row (V hollow, C-250 dashed)"),
         Line2D([], [], marker="^", ls="", mfc=GREY, mec=BLUE, label="BB200 vertical dead (from 2013-09-01)"),
         Line2D([], [], color="k", lw=0.8, label="1:1"),
         plt.Rectangle((0, 0), 1, 1, fc="#e9e9e9", label="+/-10 km")]
    axs[0].legend(handles=h, fontsize=7, loc="lower left", framealpha=0.9)
    fig.suptitle(f"DRAFT/TEST (region config not signed off) - Blanco, row C-250 vs V (RULES_S1 DEV-007), scored set n = {len(S)} "
                 "events\nagreement with a reference, not an accepted depth; no Bayesian series", fontsize=10)
    fig.savefig(out_png, dpi=200)
    print(out_png, len(S), len(L), len(P))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
