"""Catalog v6.2 step 3: HTML report of the sensitivity arms (D-B137 rule, D-B157 arms A, B and C) for the PI.

Reads the scorer's outputs (b4_v62_sens.py score: score/decision.json, sens_table.csv, tier_table.csv,
sens_events.parquet) and writes params v62_sens.report_dir/index.html with three figures and a manifest. Nothing is
chosen here: the page shows the rule's numbers, the per-set and per-tier tables, and the figures.

Usage: pixi default env, python b4_v62_sens_report.py
"""
import html
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import b4_v62_sens as S
from manifest import write_manifest

P = S.P
SC = S.ROOT / "score"
OUT = Path(P["report_dir"])
SHOW = [a for a in P["report_arms"]]
COL = {"v042": "#9e9e9e", "v042s": "#4d4d4d", "Anom": "#1b7837", "Bnom": "#2166ac", "C": "#b2182b"}
PASS = "ssst16"


def colour(a):
    return COL.get(a, {"A": "#5aae61", "B": "#67a9cf"}.get(a[:1], "#999999"))


def table(df, fmt=None):
    fmt = fmt or {}
    h = ["<table><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr>"]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                v = "" if not np.isfinite(v) else (fmt.get(c, "{:.2f}").format(v))
            cells.append(f"<td>{html.escape(str(v))}</td>")
        h.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(h) + "</table>"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dec = json.loads((SC / "decision.json").read_text())
    st = pd.read_csv(SC / "sens_table.csv")
    tt = pd.read_csv(SC / "tier_table.csv")
    pe = pd.read_parquet(SC / "sens_events.parquet")
    arms = [a for a in SHOW if a in set(pe.arm)]
    q = pe[(pe.pass_ == PASS) & pe.arm.isin(arms)]

    # Table 1: the D-B137 rule
    rows = []
    for a in arms:
        r = dec["arms"].get(a, {})
        rows.append(dict(arm=a, located=r.get("located"), above_surface=r.get("above_surface"),
                         MT_n=r.get("mt_n"), MT_absdz_med_km=r.get("mt_absdz_med"), MT_se_km=r.get("mt_absdz_se"),
                         MT_dz_med_km=r.get("mt_dz_med"), rms_offshore_med_s=r.get("rms_off_med"),
                         PU_absdz_vs_base_km=r.get("pu_absdz_med_vs_base"), PU_rms_change=r.get("pu_rms_change_rel"),
                         gate_surface=r.get("gate_surface"), gate_PU=r.get("gate_pu")))
    t1 = pd.DataFrame(rows)

    # Table 2: per set
    s2 = st[(st.pass_ == PASS) & st.arm.isin(arms)].copy()
    s2["arm"] = pd.Categorical(s2.arm, arms)
    s2 = s2.sort_values(["set", "arm"])
    keep = ["set", "arm", "n", "located", "depth_med", "bsf_med", "bsf_d90", "dz_v61_med", "dz_v61_mad",
            "above_surface", "n_mt_centroid", "absdz_mt_centroid_med", "ax_ab_within2km", "ax_ab_within2km_v61"]
    t2 = s2[[c for c in keep if c in s2]]

    # Table 3: per tier, offshore sets
    t3 = tt[(tt.pass_ == PASS) & tt.arm.isin(arms) & tt.set.isin(S.OFFSHORE + ("AX",))].copy()
    t3["arm"] = pd.Categorical(t3.arm, arms)
    t3 = t3.sort_values(["set", "tier", "arm"])[["set", "tier", "arm", "n", "located", "dz_v61_med", "dz_v61_mad",
                                                  "flips_gt10km", "gap_med", "above_surface"]]

    figs = []
    # F1: Axial tier A-B, depth below the seafloor
    ax_ = q[(q.set == "AX") & q.tier.isin(["A", "B"]) & q.depth_new.notna()]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.arange(-0.5, 8.01, 0.25)
    for a in arms:
        v = ax_[ax_.arm == a].bsf_new
        if len(v):
            ax.hist(v, bins=bins, histtype="step", lw=1.6, color=colour(a),
                    label=f"{a}: {100 * (v.abs() <= 2).mean():.1f}% within 2 km")
    ax.axvline(2.0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("depth below the seafloor (km)")
    ax.set_ylabel("events")
    ax.set_title("Axial Seamount, tier A-B (target: 85% within 2 km)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "f1_axial_bsf.png", dpi=150)
    plt.close(fig)
    figs.append(("f1_axial_bsf.png", "Axial Seamount tier A-B events: depth below the seafloor per arm (final pass)."))

    # F2: depth below the surface per set and arm
    sets = [s for s in ("GR", "GP", "MFZ", "MTJ", "BL", "OF", "AX", "PU") if s in set(q.set)]
    fig, axs = plt.subplots(1, len(sets), figsize=(2.0 * len(sets), 3.8), sharey=False)
    for ax, s in zip(np.atleast_1d(axs), sets):
        g = q[(q.set == s) & q.depth_new.notna()]
        data = [g[g.arm == a].bsf_new.to_numpy() for a in arms]
        bp = ax.boxplot(data, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.6)
        for patch, a in zip(bp["boxes"], arms):
            patch.set_facecolor(colour(a))
            patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(arms) + 1))
        ax.set_xticklabels(arms, rotation=90, fontsize=7)
        ax.set_title(s, fontsize=9)
        ax.invert_yaxis()
    np.atleast_1d(axs)[0].set_ylabel("depth below the surface (km)")
    fig.tight_layout()
    fig.savefig(OUT / "f2_depth_by_set.png", dpi=150)
    plt.close(fig)
    figs.append(("f2_depth_by_set.png", "Depth below the model surface per test set and arm (final pass); boxes 25-75 %, whiskers 5-95 %."))

    # F3: MT centroid depth vs located depth, offshore
    mt = q[q.set.isin(S.OFFSHORE) & (q.ref == "mt_centroid") & q.depth_new.notna()]
    fig, axs = plt.subplots(1, len(arms), figsize=(2.4 * len(arms), 2.8), sharex=True, sharey=True)
    for ax, a in zip(np.atleast_1d(axs), arms):
        g = mt[mt.arm == a]
        ax.scatter(g.z_ref, g.depth_new, s=10, color=colour(a))
        ax.plot([0, 40], [0, 40], "k-", lw=0.6)
        e = (g.depth_new - g.z_ref).abs()
        ax.set_title(f"{a}: n {len(g)}, med |dz| {e.median():.1f} km", fontsize=8)
        ax.set_xlabel("MT centroid depth (km)", fontsize=8)
    np.atleast_1d(axs)[0].set_ylabel("located depth (km)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "f3_mt_centroid.png", dpi=150)
    plt.close(fig)
    figs.append(("f3_mt_centroid.png", "Offshore MT-matched events: located depth against the MT centroid depth."))

    why = dec.get("why", "")
    body = [f"<h1>Catalog v6.2: sensitivity arms A, B and C (D-B157) against v042s</h1>",
            f"<p>Scored {html.escape(json.loads((SC / 'summary.json').read_text())['utc'])}; final pass ({PASS}); "
            f"baseline {html.escape(str(dec.get('baseline')))}. Rule: notes/v62_model.md D-B137, written before any score. "
            f"Gates: no event above the surface; Puget Lowland control moves at most 0.2 km and its RMS at most 1%. "
            f"Among arms that pass, offshore RMS within 2% of the best, then the smallest median |z - z_MT|, ties within one "
            f"bootstrap SE broken by the literature order.</p>",
            f"<p><b>Rule output:</b> passing gates {html.escape(str(dec.get('passing_gates')))}; "
            f"choice {html.escape(str(dec.get('choice')))}. {html.escape(why)}</p>",
            "<p>Arm C (network 1D models) replaces the onshore model too, so it cannot pass the onshore gate; it is shown "
            "for comparison. Nothing is registered: the PI decides.</p>",
            "<h2>1. The decision rule's numbers</h2>", table(t1, {"PU_rms_change": "{:+.3f}"}),
            "<h2>2. Per test set</h2>", table(t2), "<h2>3. Per set and tier (descriptive)</h2>",
            table(t3, {"flips_gt10km": "{:.3f}", "gap_med": "{:.0f}"})]
    for f, cap in figs:
        body.append(f'<figure><img src="{f}" style="max-width:100%"><figcaption>{html.escape(cap)}</figcaption></figure>')
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>v6.2 sensitivity arms</title><style>"
            "body{font-family:sans-serif;max-width:1150px;margin:2em auto;font-size:14px}"
            "table{border-collapse:collapse;font-size:12px;margin:0.5em 0}td,th{border:1px solid #ccc;padding:2px 6px;"
            "text-align:right}th{background:#f2f2f2}figcaption{font-size:12px;color:#444}</style></head><body>"
            + "\n".join(body) + "</body></html>")
    (OUT / "index.html").write_text(page)
    outs = [OUT / "index.html"] + [OUT / f for f, _ in figs]
    write_manifest("b4_v62_sens_report", OUT, inputs=[SC / "decision.json", SC / "sens_table.csv", SC / "tier_table.csv",
                                                       SC / "sens_events.parquet"],
                   outputs=outs, params={k: P[k] for k in ("report_dir", "report_arms", "baseline", "arms")},
                   counts={"arms": arms, "events_final_pass": int(len(q))})
    print(OUT / "index.html")


if __name__ == "__main__":
    main()
