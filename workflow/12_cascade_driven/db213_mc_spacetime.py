#!/usr/bin/env python3
"""D-B213 (plan EL-345): spatio-temporal Mc of the labelled set, tabulated from existing outputs.

PI (2026-12-16 06:26 PST): "The seismic network is moving and we can't do anything about it except for a
spatio-temporal evaluation of Mc." Mc is a data-product completeness only (Methods/supplement, never main text).

Nothing is relabelled. Inputs per arm (v4B_v4BM primary, v4B, v6.3, v6.1):
- minimal/stageA/<arm>/mc_epochs.csv: Mc(s, e) as min_labels.prep wrote it (RULES_minimal 3: maximum curvature + 0.2,
  s1_common.mc_maxc, over the open time of epoch e if it holds >= 50 events with M, else the segment's largest epoch
  value Mc_s);
- the epochs.csv, gaps.csv and obs_count_daily.csv that s1_epochs.py wrote for the arm (paths from run_meta.json);
- minimal/FINAL_DB210/<arm>/events_labels.parquet: checked to carry the same Mc_e per segment-epoch;
- the arm's catalog through s1_common.load_events (event counts per epoch and the one Mc recomputation).

Outputs (private, /wd1 only): R/FINAL_DB213/mc_spacetime/mc_by_segment_epoch.csv, checks.csv, manifest.json;
R/figs_DB213/F_Mc_spacetime.png. Aggregated rows only (no per-event rows).

Run: python db213_mc_spacetime.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1_common as C  # noqa: E402

R = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
ARMS = ["v4B_v4BM", "v4B", "v6.3", "v6.1"]
PRIMARY = "v4B_v4BM"
OUT = R / "FINAL_DB213/mc_spacetime"
FIG = R / "figs_DB213"
JUMP = 0.3
SANITY = ("v4B_v4BM", "BL", 1)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def day2date(d):
    return (C.EPOCH + pd.Timedelta(days=float(d))).strftime("%Y-%m-%d")


def private_dir(p):
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(p, 0o700)


def private_write(df_or_text, path):
    if isinstance(df_or_text, pd.DataFrame):
        df_or_text.to_csv(path, index=False)
    else:
        Path(path).write_text(df_or_text)
    os.chmod(path, 0o600)


def arm_table(arm, checks, manifest):
    meta = json.load(open(R / "minimal/stageA" / arm / "run_meta.json"))
    mct = pd.read_csv(R / "minimal/stageA" / arm / "mc_epochs.csv")
    ep_p, gp_p = Path(meta["epochs"]), Path(meta["gaps"])
    cnt_p = ep_p.parent / "obs_count_daily.csv"
    lab_p = R / "minimal/FINAL_DB210" / arm / "events_labels.parquet"
    for k, p in (("mc_epochs", R / "minimal/stageA" / arm / "mc_epochs.csv"), ("epochs", ep_p), ("gaps", gp_p),
                 ("obs_count_daily", cnt_p), ("labels_DB210", lab_p), ("catalog", Path(meta["catalog"]))):
        manifest[f"{arm}:{k}"] = dict(path=str(p), md5=md5(p))
    ep_tab, gap_tab, cnt = pd.read_csv(ep_p), pd.read_csv(gp_p), pd.read_csv(cnt_p)
    E = C.load_events(meta["catalog"], keep_nomag=True)
    lab = pd.read_parquet(lab_p, columns=["seg", "set", "epoch", "Mc_e", "M", "tday"])
    rows = []
    for _, r in mct.iterrows():
        seg, e = r.seg, int(r.epoch)
        ex, edges = C.epochs_and_gaps(seg, ep_tab, gap_tab)
        assert np.isclose(edges[e], r.t0) and np.isclose(edges[e + 1], r.t1), (arm, seg, e)
        g = E[(E.seg == seg) & (E.tday >= r.t0) & (E.tday < r.t1)]
        ing = np.zeros(len(g), bool)
        for a, b in ex:
            ing |= (g.tday.values >= a) & (g.tday.values < b)
        g = g[~ing]
        c = cnt[cnt.seg == seg]
        dd = c.day.values + 0.5
        openday = (dd >= r.t0) & (dd < r.t1)
        for a, b in ex:
            openday &= ~((dd >= a) & (dd < b))
        ns = c.n_all.values[openday]
        # Mc_e carried into the D-B210 final labels for this segment-epoch
        lm = lab[(lab.seg == seg) & (lab.epoch == e)].Mc_e.unique()
        same = (len(lm) == 0) or (len(lm) == 1 and np.isclose(lm[0], r.Mc_e_used))
        checks.append(dict(arm=arm, check="Mc_e in FINAL_DB210 labels equals stageA mc_epochs", seg=seg, epoch=e,
                           value=";".join(f"{x:.2f}" for x in lm), expected=f"{r.Mc_e_used:.2f}",
                           result="pass" if same else "fail"))
        rows.append(dict(arm=arm, seg=seg, epoch=e, t_start=day2date(r.t0), t_end=day2date(r.t1),
                         open_days=round(float(r.open_days), 1), n_events=int(len(g)),
                         n_with_M=int(np.isfinite(g.M.values).sum()), n_with_M_table=int(r.n_with_M),
                         Mc_e_own=round(float(r.Mc_e_own), 2) if np.isfinite(r.Mc_e_own) else np.nan,
                         Mc_e=round(float(r.Mc_e_used), 2) if np.isfinite(r.Mc_e_used) else np.nan,
                         fallback="yes" if not np.isfinite(r.Mc_e_own) else "no",
                         Mc_s=round(float(r.Mc_s), 2) if np.isfinite(r.Mc_s) else np.nan, n_L=int(r.n_L),
                         n_stations_open=float(np.median(ns)) if len(ns) else np.nan,
                         n_stations_min=int(ns.min()) if len(ns) else np.nan,
                         n_stations_max=int(ns.max()) if len(ns) else np.nan))
        if (arm, seg, e) == SANITY:
            m_full = g.M.values[np.isfinite(g.M.values)]
            mc_re = C.mc_maxc(m_full)
            checks.append(dict(arm=arm, check="mc_maxc recomputed from load_events on the open time", seg=seg,
                               epoch=e, value=f"{mc_re:.2f}", expected=f"{r.Mc_e_own:.2f}",
                               result="pass" if np.isclose(mc_re, r.Mc_e_own) else "fail"))
            lL = lab[(lab.seg == seg) & (lab.epoch == e) & (lab.set == "L")].M.values
            checks.append(dict(arm=arm, check="mc_maxc on the labels file alone (holds only M >= Mc_e; not an Mc)",
                               seg=seg, epoch=e, value=f"{C.mc_maxc(lL):.2f} (n={len(lL)})",
                               expected="truncated set, cannot reproduce Mc_e", result="info"))
    return pd.DataFrame(rows), cnt, gap_tab


def figure(T, cnt, gap_tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14})
    segs = [s for s in C.SEG_ORDER if s in set(T.seg)]
    fig, axs = plt.subplots(4, 4, figsize=(13, 13), sharex=True)
    x0, x1 = pd.Timestamp("2011-10-01"), pd.Timestamp("2017-03-01")
    for ax, seg in zip(axs.flat, segs):
        t = T[T.seg == seg].sort_values("epoch")
        c = cnt[cnt.seg == seg]
        ax2 = ax.twinx()
        ax2.fill_between(pd.Timestamp("2010-01-01") + pd.to_timedelta(c.day.values, "D"), c.n_all.values, step="post",
                         color="0.85", lw=0, zorder=0)
        ax2.set_ylim(0, max(1, c.n_all.max()) * 1.05)
        ax2.tick_params(axis="y", colors="0.45")
        ax2.yaxis.set_major_locator(plt.MaxNLocator(nbins=5, integer=True))
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        for _, g in gap_tab[gap_tab.seg == seg].iterrows():
            ax.axvspan(pd.Timestamp(g.start).tz_localize(None), pd.Timestamp(g.end).tz_localize(None),
                       color="#f4c7c3", lw=0, zorder=0.5)
        for _, r in t.iterrows():
            a, b = pd.Timestamp(r.t_start), pd.Timestamp(r.t_end)
            if np.isfinite(r.Mc_e):
                ax.plot([a, b], [r.Mc_e, r.Mc_e], color="#c0392b" if r.fallback == "yes" else "k", lw=3,
                        ls="--" if r.fallback == "yes" else "-", solid_capstyle="butt")
            ax.axvline(a, color="#2c7fb8", lw=1, ls=":")
        own = t.Mc_e_own.dropna()
        rng = f"{own.min():.2f}-{own.max():.2f}" if len(own) else "no Mc"
        ax.set_title(f"{seg}  ({rng})", loc="left")
        if t.Mc_e.notna().any():
            lo, hi = t.Mc_e.min(), t.Mc_e.max()
            ax.set_ylim(lo - 0.35, hi + 0.35)
        else:
            ax.set_yticks([])
            ax.text(0.5, 0.5, "< 50 events with M\nin every epoch", transform=ax.transAxes, ha="center", va="center")
        ax.set_xlim(x0, x1)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(labelbottom=True)
    for ax in axs.flat[len(segs):]:
        ax.axis("off")
    leg = axs.flat[len(segs)]
    leg.plot([], [], "k-", lw=3, label="Mc(s, e), own epoch")
    leg.plot([], [], color="#c0392b", ls="--", lw=3, label="fallback to Mc_s")
    leg.plot([], [], color="#2c7fb8", ls=":", lw=1, label="epoch edge")
    leg.fill_between([], [], color="0.85", label="serving stations/day\n(right axis)")
    leg.fill_between([], [], color="#f4c7c3", label="recording gap\n(excluded)")
    leg.legend(loc="center", frameon=False, fontsize=14)
    for ax in axs[:, 0]:
        ax.set_ylabel("Mc")
    fig.suptitle("Mc per segment and station epoch (v4B places, McBrearty M)", fontsize=17, x=0.01, ha="left")
    fig.text(0.99, 0.995, "for Methods / supplement", ha="right", va="top", fontsize=14, style="italic")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    os.chmod(path, 0o600)


def main():
    private_dir(OUT.parent)
    private_dir(OUT)
    private_dir(FIG)
    checks, manifest, tabs = [], {}, []
    prim = None
    for arm in ARMS:
        T, cnt, gap_tab = arm_table(arm, checks, manifest)
        tabs.append(T)
        if arm == PRIMARY:
            prim = (T, cnt, gap_tab)
        n_agree = int((T.n_with_M == T.n_with_M_table).sum())
        checks.append(dict(arm=arm, check="n_with_M recount equals mc_epochs n_with_M", seg="all", epoch="all",
                           value=f"{n_agree}/{len(T)}", expected=f"{len(T)}/{len(T)}",
                           result="pass" if n_agree == len(T) else "fail"))
    A = pd.concat(tabs, ignore_index=True)
    fs = pd.read_csv(R / "minimal/FINAL_DB210/final_shares.csv")
    fs = fs[fs.rule == 1][["arm", "seg", "Mc_s"]].assign(Mc_s_final=lambda d: d.Mc_s.round(2)).drop(columns="Mc_s")
    m = A.groupby(["arm", "seg"]).Mc_s.first().reset_index().merge(fs, on=["arm", "seg"], how="inner")
    bad = m[~np.isclose(m.Mc_s, m.Mc_s_final)]
    checks.append(dict(arm="all", check="Mc_s equals final_shares.csv Mc_s (rule 1)", seg="all", epoch="all",
                       value=f"{len(m) - len(bad)}/{len(m)}", expected=f"{len(m)}/{len(m)}",
                       result="pass" if len(bad) == 0 else "fail"))
    # per-segment summary: range of own epoch Mc, largest step between consecutive own epochs
    summ = []
    for (arm, seg), t in A.groupby(["arm", "seg"], sort=False):
        own = t.sort_values("epoch").Mc_e_own.dropna().values
        steps = np.abs(np.diff(own)) if len(own) > 1 else np.array([])
        summ.append(dict(arm=arm, seg=seg, n_epochs=len(t), n_own=len(own), n_fallback=int((t.fallback == "yes").sum()),
                         Mc_min=own.min() if len(own) else np.nan, Mc_max=own.max() if len(own) else np.nan,
                         range=round(own.max() - own.min(), 2) if len(own) else np.nan,
                         max_step=round(steps.max(), 2) if len(steps) else np.nan,
                         change_gt_0p3="yes" if len(own) and round(own.max() - own.min(), 2) > JUMP else "no"))
    S = pd.DataFrame(summ)
    cols = ["arm", "seg", "epoch", "t_start", "t_end", "n_events", "n_with_M", "Mc_e", "fallback", "n_stations_open",
            "Mc_e_own", "Mc_s", "n_L", "open_days", "n_stations_min", "n_stations_max"]
    private_write(A[cols], OUT / "mc_by_segment_epoch.csv")
    private_write(S, OUT / "mc_range_by_segment.csv")
    private_write(pd.DataFrame(checks), OUT / "checks.csv")
    manifest["code"] = dict(path=str(Path(__file__).resolve()), md5=md5(__file__))
    private_write(json.dumps(manifest, indent=1), OUT / "manifest.json")
    figure(*prim, FIG / "F_Mc_spacetime.png")
    pd.set_option("display.width", 220)
    print(S.to_string(index=False))
    ck = pd.DataFrame(checks)
    print(ck[ck.result != "pass"].to_string(index=False))
    print(ck.groupby(["arm", "check"]).result.agg(lambda r: ",".join(sorted(set(r)))).to_string())
    P = A[A.arm == PRIMARY]
    print(P[["seg", "epoch", "t_start", "t_end", "n_with_M", "Mc_e", "fallback", "n_stations_open",
             "n_stations_min", "n_stations_max"]].to_string(index=False))
    for arm in ARMS:
        t = A[A.arm == arm]
        print(arm, "segment-epochs", len(t), "fallback", int((t.fallback == "yes").sum()), "of which no Mc_s",
              int(t.Mc_e.isna().sum()))


if __name__ == "__main__":
    main()
