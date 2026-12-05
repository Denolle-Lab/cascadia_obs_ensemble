#!/usr/bin/env python3
"""b-value per plate-boundary segment on catalog v6.1 (decision D-B124, reports hub stream of D-B125).

Descriptive only: no test, no correlation with covariates, no group statistic (the cascade-versus-driven tests are
pre-registered by another stream, D-B123). The figure replaces Mc per segment as the main seismicity-style panel on the
hub; Mc stays in the methods part of each report.

Inputs (read only)
  catalog v6.1 (registered)          /wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv
  segment join, plate boundaries v2  /wd1/mdenolle_data/paper_plan/v6.1/events_segments_v61.parquet
    (pb_common.assign_segments with the adopted axes plate_axes_v2_adopted.csv, D-B117; identical row by row to the
    Q1 v2 event table, checked below)
Event set
  located earthquakes (event_flag empty), tiers A-C, not in the waveform-review set P1, magnitude present.
  Same as the Q1 event set (D-B115) without its clustering Mc cut: each estimator applies its own threshold.
Estimators
  Aki-Utsu: b = log10(e) / (mean(M) - Mc) over events with M >= Mc (magnitudes carry three decimals, so no bin
    correction); Mc = maximum curvature on 0.1 bins + 0.2 (the Q1 / Mc-map convention), re-estimated in every bootstrap
    resample so the interval includes the Mc uncertainty. Also reported: the Shi & Bolt (1982) standard error and the
    estimate above the uniform Mc 2.15 of Q1 (largest regional Mc of the v6.1 clustering).
  b-positive (van der Elst 2021, JGR 126, e2020JB021027): differences between consecutive events in time within the
    segment, kept when dM >= dMc = 0.2; b+ = log10(e) / (mean(dM) - dMc). Variants in the table: dMc 0.1 and 0.3, and
    consecutive events taken within each 0.2 degree cell (Q1 cells) then pooled, which limits pairs that mix areas
    of different completeness.
  Bootstrap: 1000 resamples (events for Aki-Utsu, positive differences for b+), percentile 95 % intervals,
    seed 20261205. Shown when at least 50 events (Aki-Utsu) or 50 positive differences (b+) remain.
Groups (D-B115, as in q1_common): hot AX JR EN EXR GR BL SOV MSH; cold GP MFZ MTJ GS; the rest "other".

Outputs (HUB = /wd1/mdenolle_data/paper_plan/cascade_driven/hub)
  b_per_segment_v61.csv, fig_b_per_segment_v61.png, b_per_segment_v61_manifest.json
Usage: python b_per_segment.py   (pixi env of the main checkout; see run_hub.sh)
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "workflow/11_paper_plan"))
sys.path.insert(0, str(ROOT / "workflow/08_figures"))
import pb_common as P  # noqa: E402
from pb_figures import TYPE_COL, TYPE_MK  # noqa: E402

WD1 = Path("/wd1/mdenolle_data")
CAT = WD1 / "catalog_v6/v6.1/cascadia_catalog_v6.1.csv"
SEGPQ = WD1 / "paper_plan/v6.1/events_segments_v61.parquet"
Q1EV = WD1 / "paper_plan/q1_slip_style/tables/events_q1_v61.parquet"
HUB = WD1 / "paper_plan/cascade_driven/hub"
SEED = 20261205
NB = 1000
NMIN = 50
DMC = 0.2
DMC_VARIANTS = (0.1, 0.3)
MC_U = 2.15
HOT = ["AX", "JR", "EN", "EXR", "GR", "BL", "SOV", "MSH"]
COLD = ["GP", "MFZ", "MTJ", "GS"]
LOG10E = np.log10(np.e)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "font.family": "DejaVu Sans"})


def md5(path, n=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def mc_maxc(m, corr=0.2):
    """Maximum curvature on 0.1 bins plus corr (as q1_common.mc_maxc)."""
    m = m[np.isfinite(m)]
    if len(m) < NMIN:
        return np.nan
    h, ed = np.histogram(m, bins=np.arange(-2, 8, 0.1))
    return float(ed[np.argmax(h)] + 0.05 + corr)


def b_aki(m, mc):
    m = m[m >= mc - 1e-9]
    if len(m) < NMIN:
        return np.nan, len(m)
    return float(LOG10E / (m.mean() - mc)), len(m)


def shi_bolt(m, mc, b):
    m = m[m >= mc - 1e-9]
    n = len(m)
    if n < NMIN or not np.isfinite(b):
        return np.nan
    return float(2.30 * b * b * np.sqrt(np.sum((m - m.mean()) ** 2) / (n * (n - 1))))


def pos_diffs(m_sorted, dmc):
    d = np.diff(m_sorted)
    return d[d >= dmc - 1e-9]


def b_pos(d, dmc):
    if len(d) < NMIN:
        return np.nan
    return float(LOG10E / (d.mean() - dmc))


def pct(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if len(a) < 0.9 * NB:          # an interval only when almost every resample gives an estimate
        return np.nan, np.nan
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def load():
    s = pd.read_parquet(SEGPQ, columns=["ID", "t", "lon", "lat", "M", "seg", "seg_type", "is_eq", "abc", "review_P1",
                                        "loc_source"])
    q = pd.read_parquet(Q1EV, columns=["ID", "seg"])
    chk = s[["ID", "seg"]].merge(q, on="ID", suffixes=("", "_q1"), validate="1:1")
    same = float((chk.seg == chk.seg_q1).mean())
    if same < 1.0:
        raise SystemExit(f"segment join differs from the Q1 v2 event table ({same:.4f} identical)")
    e = s[s.is_eq & s.abc & ~s.review_P1 & s.M.notna() & s.loc_source.ne("none")].copy()
    e = e.sort_values("t", kind="mergesort").reset_index(drop=True)
    e["cell"] = (np.floor((e.lon + 132.0) / 0.2).astype(int).astype(str) + "_"
                 + np.floor((e.lat - 38.0) / 0.2).astype(int).astype(str))
    return e, same


def group_of(k):
    return "hot" if k in HOT else "cold" if k in COLD else "other"


def segment_row(k, g, rng):
    m = g.M.values                                  # time order
    r = dict(seg=k, name=P.SEGMENTS[k][0], seg_type=P.SEGMENTS[k][1], group=group_of(k), n_events=len(m),
             M_min=float(m.min()), M_max=float(m.max()))
    # Aki-Utsu above the segment Mc
    mc = mc_maxc(m)
    b, n = b_aki(m, mc) if np.isfinite(mc) else (np.nan, 0)
    bb, mcb = [], []
    if np.isfinite(b):
        for _ in range(NB):
            mm = m[rng.integers(0, len(m), len(m))]
            q = mc_maxc(mm)
            mcb.append(q)
            bb.append(b_aki(mm, q)[0] if np.isfinite(q) else np.nan)
    lo, hi = pct(bb) if bb else (np.nan, np.nan)
    mlo, mhi = pct(mcb) if mcb else (np.nan, np.nan)
    r.update(Mc=mc, Mc_lo=mlo, Mc_hi=mhi, n_above_Mc=n, b_aki=b, b_aki_lo=lo, b_aki_hi=hi,
             b_aki_se_shibolt=shi_bolt(m, mc, b) if np.isfinite(mc) else np.nan)
    # Aki-Utsu above the uniform Mc of Q1
    bu, nu = b_aki(m, MC_U)
    bbu = []
    if np.isfinite(bu):
        mu = m[m >= MC_U - 1e-9]
        bbu = [b_aki(mu[rng.integers(0, len(mu), len(mu))], MC_U)[0] for _ in range(NB)]
    lo, hi = pct(bbu) if bbu else (np.nan, np.nan)
    r.update(n_above_McU=nu, b_aki_McU=bu, b_aki_McU_lo=lo, b_aki_McU_hi=hi)
    # b-positive, consecutive events in the segment
    for dmc, tag in [(DMC, "")] + [(v, f"_dmc{v:.1f}") for v in DMC_VARIANTS]:
        d = pos_diffs(m, dmc)
        bp = b_pos(d, dmc)
        bbp = [b_pos(d[rng.integers(0, len(d), len(d))], dmc) for _ in range(NB)] if np.isfinite(bp) else []
        lo, hi = pct(bbp) if bbp else (np.nan, np.nan)
        r.update({f"n_pos{tag}": len(d), f"b_pos{tag}": bp, f"b_pos{tag}_lo": lo, f"b_pos{tag}_hi": hi})
    # b-positive, consecutive events within each 0.2 degree cell, pooled
    d = np.concatenate([pos_diffs(c.M.values, DMC) for _, c in g.groupby("cell", sort=False)] or [np.array([])])
    bp = b_pos(d, DMC)
    bbp = [b_pos(d[rng.integers(0, len(d), len(d))], DMC) for _ in range(NB)] if np.isfinite(bp) else []
    lo, hi = pct(bbp) if bbp else (np.nan, np.nan)
    r.update(n_pos_cell=len(d), b_pos_cell=bp, b_pos_cell_lo=lo, b_pos_cell_hi=hi)
    return r


def figure(t, out):
    order = [k for k in HOT + COLD if k in t.index] + [k for k in P.SEG_ORDER if k in t.index and group_of(k) == "other"]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.0, 3.7), constrained_layout=True)
    spans = {"hot": "#f6e3d3", "cold": "#d9e6f2"}
    for grp, lab in [("hot", "hot (D-B115)"), ("cold", "cold (D-B115)")]:
        idx = [i for i, k in enumerate(order) if group_of(k) == grp]
        if idx:
            ax.axvspan(min(idx) - 0.5, max(idx) + 0.5, color=spans[grp], lw=0, zorder=0)
            ax.text((min(idx) + max(idx)) / 2, 1.73, lab, ha="center", va="top", fontsize=7.5, color="0.25")
    other = [i for i, k in enumerate(order) if group_of(k) == "other"]
    if other:
        ax.text((min(other) + max(other)) / 2, 1.73, "other segments", ha="center", va="top", fontsize=7.5,
                color="0.45")
    for i, k in enumerate(order):
        r = t.loc[k]
        c, mk = TYPE_COL[r.seg_type], TYPE_MK[r.seg_type]
        if mk == ".":
            mk = "o"
        if np.isfinite(r.b_aki):
            ax.errorbar(i - 0.15, r.b_aki, yerr=[[r.b_aki - r.b_aki_lo], [r.b_aki_hi - r.b_aki]], fmt=mk, color=c,
                        ms=5.5 if mk != "*" else 8, mec="k", mew=0.4, capsize=2, lw=0.9, zorder=3)
        if np.isfinite(r.b_pos):
            ax.errorbar(i + 0.15, r.b_pos, yerr=[[r.b_pos - r.b_pos_lo], [r.b_pos_hi - r.b_pos]], fmt=mk, mfc="white",
                        color=c, ms=5.5 if mk != "*" else 8, mec=c, mew=1.1, capsize=2, lw=0.9, zorder=3)
        if not (np.isfinite(r.b_aki) or np.isfinite(r.b_pos)):
            ax.text(i, 1.0, f"too few events (n = {int(r.n_events)})", ha="center", va="center", fontsize=6, color="0.35",
                    rotation=90, bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.8), zorder=2)
    ax.axhline(1.0, color="0.55", lw=0.6, ls="--", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=7.5)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(0.6, 1.76)
    ax.set_ylabel("b-value")
    ax.grid(axis="y", lw=0.3, color="0.85", zorder=0)
    h = [plt.Line2D([], [], marker="o", color="0.3", mec="k", mew=0.4, ls="", ms=5,
                    label="Aki-Utsu above segment Mc (max. curvature + 0.2)"),
         plt.Line2D([], [], marker="o", color="0.3", mfc="white", mew=1.1, ls="", ms=5,
                    label=f"b-positive, dMc = {DMC}")]
    types = [ty for ty in TYPE_COL if ty in set(t.loc[order, "seg_type"])]
    h += [plt.Line2D([], [], marker=TYPE_MK[ty] if TYPE_MK[ty] != "." else "o", color=TYPE_COL[ty], mec="k", mew=0.4,
                     ls="", ms=5, label=ty) for ty in types]
    fig.legend(handles=h, fontsize=6.3, ncol=5, loc="outside lower center", frameon=False)
    ax.set_title("b-value per plate-boundary segment, catalog v6.1, plate boundaries v2 (95 % bootstrap intervals)",
                 fontsize=8)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    HUB.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    e, same = load()
    rows = [segment_row(k, g, rng) for k, g in e.groupby("seg", sort=False) if k in P.SEGMENTS]
    t = pd.DataFrame(rows).set_index("seg")
    t = t.loc[[k for k in P.SEG_ORDER if k in t.index]]
    tab = HUB / "b_per_segment_v61.csv"
    t.round(4).to_csv(tab)
    fig = HUB / "fig_b_per_segment_v61.png"
    figure(t, fig)
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", str(HERE)],
                                    capture_output=True, text=True).stdout.strip())
    except Exception:
        commit, dirty = "", None
    man = dict(
        product="b-value per plate-boundary segment, catalog v6.1, plate boundaries v2 (descriptive; D-B124)",
        created=datetime.now().astimezone().isoformat(timespec="seconds"),
        code=dict(path=str(Path(__file__).relative_to(ROOT)), commit=commit, uncommitted_changes=dirty,
                  branch="reports/curation"),
        inputs={str(CAT): md5(CAT), str(SEGPQ): md5(SEGPQ), str(Q1EV): md5(Q1EV),
                str(ROOT / "data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv"):
                    md5(ROOT / "data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv")},
        segment_join_identical_to_q1_v2=same,
        event_set="located earthquakes (event_flag empty), tiers A-C, not review set P1, M present",
        n_events=int(len(e)),
        parameters=dict(mc="maximum curvature, 0.1 bins, + 0.2, re-estimated per bootstrap resample", nmin=NMIN,
                        dmc=DMC, dmc_variants=list(DMC_VARIANTS), mc_uniform=MC_U, n_boot=NB, seed=SEED,
                        interval="percentile 2.5-97.5", cell_deg=0.2, hot=HOT, cold=COLD),
        outputs={str(tab): md5(tab), str(fig): md5(fig)},
        notes="Descriptive. No test, correlation or group statistic (D-B123 pre-registers the cascade tests).",
    )
    (HUB / "b_per_segment_v61_manifest.json").write_text(json.dumps(man, indent=1))
    cols = ["group", "n_events", "Mc", "n_above_Mc", "b_aki", "b_aki_lo", "b_aki_hi", "n_pos", "b_pos", "b_pos_lo",
            "b_pos_hi", "b_aki_McU", "b_pos_cell"]
    print(t[cols].round(2).to_string())


if __name__ == "__main__":
    main()
