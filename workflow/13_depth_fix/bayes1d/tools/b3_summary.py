"""Stage B3 (D-B181): summary of the random-start ladders on a real data set, the seed-spread stop rule first.

  python tools/b3_summary.py --chains <dir with seed<s>/chain.npz> --data <dataset.npz> --events <events.csv>
      --lit <published columns csv> --tables <dir> --figure <png> --private <dir> [--seeds 0,1,2,3]
      [--stop-share 0.10] [--e-floor 1.0] [--label <text>]

Stop rule (RULES_S1 DEV-005), evaluated before anything else: per chain event i, s_i = range over the seeds of the
posterior median depth, e_i = max(e_floor, (q95 - q05) / 3.29 of the pooled draws). If s_i > e_i for more than
stop_share of the chain events the verdict is STOP: the per-event table is written under a name the scorer does not
read (events_posterior_NOT_FOR_SCORING_PRIVATE.csv) and no events_posterior_PRIVATE.csv is written.

Depths. bayes1d's hypocentre depth hz is already km below sea level (positive down) in the data set's frame (the
surface grid surf_w is -elevation/1000 of the merged solid surface): depth_* columns are hz with no conversion. Depth
below the seafloor of a draw is hz - surf_w(hx, hy) at that draw's epicentre. The column depth axis is km below each
station's solid surface (station-hung), reported as km below the seafloor.

Tables (counts, column and term summaries; no per-event rows): seed_spread.csv, seed_spread_strata.csv,
column_summary.csv, column_seed_spread.csv, column_metrics.csv, term_summary.csv, term_seed_spread.csv, mixing.csv,
stop_rule.json. Private (per-event, --private): events_posterior_PRIVATE.csv (or the NOT_FOR_SCORING name),
events_posterior_draws_PRIVATE.npz, term_posterior_PRIVATE.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from bayes1d.data import tm_proj  # noqa: E402
from run_chains import load  # noqa: E402

REDRAW_T = 9.0


def q(a, p, axis=0):
    return np.quantile(a, p, axis=axis)


def vtime(v, grid, h):
    """One-way vertical time from 0 to h (km) through profiles v (n, ngrid) on the depth grid (trapezoid on 1/v)."""
    m = grid <= h + 1e-9
    return np.trapz(1.0 / v[:, m], grid[m], axis=1)


def first_depth(v, grid, vmin):
    out = np.full(v.shape[0], np.nan)
    hit = v >= vmin
    any_ = hit.any(axis=1)
    out[any_] = grid[np.argmax(hit[any_], axis=1)]
    return out


def interp_rows(v, grid, z):
    return np.array([np.interp(z, grid, row) for row in v])


def lineage_reach(trace_lin, trace_sweep, betas, start_samp):
    """Share of sampled T = 1 trace rows whose lineage had been at a redraw level (T >= 9) earlier (trace every 10
    sweeps, so approximate)."""
    hot = np.flatnonzero(1.0 / betas >= REDRAW_T * (1 - 1e-12))
    if hot.size == 0:
        return np.nan
    visited = set()
    n = hit = 0
    for row, sw in zip(trace_lin, trace_sweep):
        for j in hot:
            visited.add(int(row[j]))
        if sw > start_samp:
            n += 1
            hit += int(int(row[0]) in visited)
    return hit / n if n else np.nan


def rhat(chains):
    """Split-free Gelman-Rubin R-hat over chains (m, n)."""
    m, n = chains.shape
    if m < 2 or n < 2:
        return np.nan
    W = chains.var(axis=1, ddof=1).mean()
    B = n * chains.mean(axis=1).var(ddof=1)
    var = (n - 1) / n * W + B / n
    return float(np.sqrt(var / W)) if W > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--lit", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--figure", required=True)
    ap.add_argument("--private", required=True)
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--stop-share", type=float, default=0.10)
    ap.add_argument("--e-floor", type=float, default=1.0)
    ap.add_argument("--label", default="DRAFT/TEST RUN (region config not signed off)")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    tab, priv = Path(a.tables), Path(a.private)
    tab.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)
    d, surf, box = load(a.data)
    raw = np.load(a.data, allow_pickle=False)
    ev = pd.read_csv(a.events)
    if list(ev.ev_name) != list(d.ev_names):
        raise SystemExit("events table and data set disagree on the event order")
    C, M = {}, {}
    for s in seeds:
        z = np.load(Path(a.chains) / f"seed{s}" / "chain.npz", allow_pickle=False)
        C[s] = {k: z[k] for k in z.files}
        M[s] = json.loads((Path(a.chains) / f"seed{s}" / "chain.manifest.json").read_text())
        if list(C[s]["ev_names"]) != list(d.ev_names):
            raise SystemExit(f"seed {s}: chain events differ from the data set")
    E = d.n_ev
    grid = C[seeds[0]]["depth_grid"]
    nd = {s: C[s]["hz"].shape[0] for s in seeds}

    # ---------------- per-event depths (km bsl) and the stop rule
    hz = {s: C[s]["hz"] for s in seeds}
    bsf = {s: C[s]["hz"] - surf(C[s]["hx"], C[s]["hy"]) for s in seeds}
    pooled = np.concatenate([hz[s] for s in seeds], axis=0)
    pooled_bsf = np.concatenate([bsf[s] for s in seeds], axis=0)
    med_s = np.stack([np.median(hz[s], axis=0) for s in seeds], axis=1)          # (E, n_seeds)
    q05, q50, q95 = q(pooled, 0.05), q(pooled, 0.5), q(pooled, 0.95)
    s_i = med_s.max(axis=1) - med_s.min(axis=1)
    e_i = np.maximum(a.e_floor, (q95 - q05) / 3.29)
    flag = s_i > e_i
    share = float(flag.mean())
    verdict = "STOP" if share > a.stop_share else "PASS"
    above = (pooled_bsf < 0).sum(axis=0)                                         # draws above the solid surface
    n_pk = np.bincount(d.pk_ev, minlength=E)
    n_P = np.bincount(d.pk_ev[d.pk_ph == 0], minlength=E)
    n_S = np.bincount(d.pk_ev[d.pk_ph == 1], minlength=E)
    dnear = np.array([np.min(np.hypot(d.sta_x[d.pk_sta[d.pk_ev == i]] - ev.x_km[i],
                                      d.sta_y[d.pk_sta[d.pk_ev == i]] - ev.y_km[i])) for i in range(E)])
    fb_file = Path(a.chains) / f"seed{seeds[0]}" / "start_fallback_events.json"
    fb = set(json.loads(fb_file.read_text())["events"]) if fb_file.exists() else set()
    fall = np.array([n in fb for n in d.ev_names])
    rh = np.array([rhat(np.stack([hz[s][:, i] for s in seeds])) for i in range(E)])
    stop = dict(rule="RULES_S1 DEV-005: s_i = range of the seeds' posterior median depths; e_i = max(1 km, (q95 - "
                     "q05) / 3.29 of the pooled draws); STOP if s_i > e_i for more than 10 % of chain events",
                seeds=seeds, n_events=int(E), n_flagged=int(flag.sum()), share_flagged=share,
                stop_share=a.stop_share, verdict=verdict,
                s_i_median_km=float(np.median(s_i)), s_i_p90_km=float(q(s_i, 0.9)), s_i_max_km=float(s_i.max()),
                e_i_median_km=float(np.median(e_i)), e_i_at_floor=int((e_i == a.e_floor).sum()),
                draws_per_seed={str(s): int(nd[s]) for s in seeds},
                draws_above_surface=int(above.sum()), events_with_draws_above_surface=int((above > 0).sum()),
                depth_rhat_gt_1p1=int(np.nansum(rh > 1.1)), depth_rhat_median=float(np.nanmedian(rh)),
                label=a.label)
    (tab / "stop_rule.json").write_text(json.dumps(stop, indent=1))
    rows = []
    for name, m in (("all", np.ones(E, bool)),
                    ("picks < 6", n_pk < 6), ("picks 6-15", (n_pk >= 6) & (n_pk <= 15)), ("picks > 15", n_pk > 15),
                    ("nearest picked station <= 15 km", dnear <= 15),
                    ("nearest picked station 15-30 km", (dnear > 15) & (dnear <= 30)),
                    ("nearest picked station > 30 km", dnear > 30),
                    ("start from the prior box (far first station)", fall),
                    ("start near the first-picking station", ~fall)):
        rows.append(dict(stratum=name, n=int(m.sum()), n_flagged=int(flag[m].sum()),
                         share_flagged=float(flag[m].mean()) if m.any() else np.nan,
                         s_i_median_km=float(np.median(s_i[m])) if m.any() else np.nan,
                         e_i_median_km=float(np.median(e_i[m])) if m.any() else np.nan,
                         width90_median_km=float(np.median((q95 - q05)[m])) if m.any() else np.nan,
                         rhat_gt_1p1=int(np.nansum(rh[m] > 1.1))))
    pd.DataFrame(rows).to_csv(tab / "seed_spread_strata.csv", index=False)
    hist = np.histogram(s_i / e_i, bins=[0, 0.25, 0.5, 0.75, 1.0, 1.5, 2, 3, 5, np.inf])
    pd.DataFrame(dict(ratio_lo=hist[1][:-1], ratio_hi=hist[1][1:], n_events=hist[0])).to_csv(
        tab / "seed_spread.csv", index=False)

    # ---------------- per-event rows (private)
    lon0, lat0 = float(raw["lon0"]), float(raw["lat0"])
    proj = tm_proj(lat0, lon0)
    hxm = np.median(np.concatenate([C[s]["hx"] for s in seeds]), axis=0)
    hym = np.median(np.concatenate([C[s]["hy"] for s in seeds]), axis=0)
    lon_m, lat_m = proj(hxm * 1e3, hym * 1e3, inverse=True)
    P = pd.DataFrame(dict(ev_name=d.ev_names, ID=ev.ID.values, depth_med=q50, q05=q05, q95=q95))
    for k, s in enumerate(seeds):
        P[f"med_seed{s}"] = med_s[:, k]
    P["n_draws"] = pooled.shape[0]
    P["depth_bsf_med"], P["bsf_q05"], P["bsf_q95"] = q(pooled_bsf, 0.5), q(pooled_bsf, 0.05), q(pooled_bsf, 0.95)
    P["lat_med"], P["lon_med"] = lat_m, lon_m
    P["n_picks"], P["n_P"], P["n_S"], P["dnear_v63_km"] = n_pk, n_P, n_S, dnear
    P["start_from_prior_box"] = fall
    P["seed_range_km"], P["loc_error_km"], P["seed_spread_gt_error"] = s_i, e_i, flag
    P["depth_rhat"] = rh
    P["draws_above_surface"] = above
    P["datum"] = "km bsl (hz, no conversion); bsf = hz - merged surface at the draw epicentre"
    name = "events_posterior_PRIVATE.csv" if verdict == "PASS" else "events_posterior_NOT_FOR_SCORING_PRIVATE.csv"
    P.to_csv(priv / name, index=False)
    np.savez_compressed(priv / "events_posterior_draws_PRIVATE.npz", ev_names=np.asarray(d.ev_names), seeds=seeds,
                        **{f"hz_seed{s}": hz[s] for s in seeds}, **{f"bsf_seed{s}": bsf[s] for s in seeds},
                        **{f"hx_seed{s}": C[s]["hx"] for s in seeds}, **{f"hy_seed{s}": C[s]["hy"] for s in seeds})

    # ---------------- column: Vp, Vs, Vp/Vs against depth below the seafloor
    zrep = np.round(np.arange(0.0, 40.0001, 0.5), 3)
    idx = np.searchsorted(grid, zrep)
    crow, srow, mrow = [], [], []
    vps = {s: C[s]["vp_prof"] for s in seeds}
    vss = {s: C[s]["vs_prof"] for s in seeds}
    for s in list(seeds) + ["pooled"]:
        vp = np.concatenate([vps[t] for t in seeds]) if s == "pooled" else vps[s]
        vs = np.concatenate([vss[t] for t in seeds]) if s == "pooled" else vss[s]
        r = vp / vs
        for zi, j in zip(zrep, idx):
            crow.append(dict(seed=s, depth_bsf_km=zi, vp_med=np.median(vp[:, j]), vp_q05=q(vp[:, j], .05),
                             vp_q95=q(vp[:, j], .95), vs_med=np.median(vs[:, j]), vs_q05=q(vs[:, j], .05),
                             vs_q95=q(vs[:, j], .95), vpvs_med=np.median(r[:, j]), vpvs_q05=q(r[:, j], .05),
                             vpvs_q95=q(r[:, j], .95)))
        tP, tS = vtime(vp, grid, 10.0), vtime(vs, grid, 10.0)
        moho = first_depth(vp, grid, 7.5)
        v10 = interp_rows(vp, grid, 10.0)
        v05 = interp_rows(vp, grid, 0.5)
        top = np.array([np.mean((vp / vs)[k, grid <= 1.5]) for k in range(vp.shape[0])])
        for metric, x in (("tP 0-10 km bsf (s)", tP), ("tS 0-10 km bsf (s)", tS),
                          ("first depth Vp >= 7.5 (km bsf)", moho), ("Vp at 10 km bsf (km/s)", v10),
                          ("Vp at 0.5 km bsf (km/s)", v05), ("mean Vp/Vs 0-1.5 km bsf", top)):
            mrow.append(dict(seed=s, metric=metric, median=np.nanmedian(x), q05=np.nanquantile(x, .05),
                             q95=np.nanquantile(x, .95), n_nan=int(np.isnan(x).sum())))
    colsum = pd.DataFrame(crow)
    colsum.to_csv(tab / "column_summary.csv", index=False)
    pd.DataFrame(mrow).to_csv(tab / "column_metrics.csv", index=False)
    cs = colsum[colsum.seed != "pooled"]
    pool = colsum[colsum.seed == "pooled"].set_index("depth_bsf_km")
    for zi in zrep[zrep <= 20.0]:
        g = cs[cs.depth_bsf_km == zi]
        srow.append(dict(depth_bsf_km=zi, vp_seed_range=g.vp_med.max() - g.vp_med.min(),
                         vp_pooled_w90=pool.loc[zi, "vp_q95"] - pool.loc[zi, "vp_q05"],
                         vs_seed_range=g.vs_med.max() - g.vs_med.min(),
                         vs_pooled_w90=pool.loc[zi, "vs_q95"] - pool.loc[zi, "vs_q05"],
                         vpvs_seed_range=g.vpvs_med.max() - g.vpvs_med.min(),
                         vpvs_pooled_w90=pool.loc[zi, "vpvs_q95"] - pool.loc[zi, "vpvs_q05"]))
    pd.DataFrame(srow).to_csv(tab / "column_seed_spread.csv", index=False)

    # ---------------- station terms
    tid = C[seeds[0]]["term_ids"]
    sta = tid // 2
    ph = np.where(tid % 2 == 0, "P", "S")
    grp = np.asarray(d.group_names)[d.sta_group[sta]]
    npk_term = np.array([int(np.sum((d.pk_sta == st_) & (d.pk_ph == p_))) for st_, p_ in zip(sta, tid % 2)])
    tau = {s: C[s]["tau"] for s in seeds}
    tp = np.concatenate([tau[s] for s in seeds])
    T = pd.DataFrame(dict(station=np.asarray(d.sta_names)[sta], phase=ph, group=grp, n_picks=npk_term,
                          med=np.median(tp, axis=0), q05=q(tp, .05), q95=q(tp, .95)))
    tmed = np.stack([np.median(tau[s], axis=0) for s in seeds], axis=1)
    for k, s in enumerate(seeds):
        T[f"med_seed{s}"] = tmed[:, k]
    T["seed_range"] = tmed.max(axis=1) - tmed.min(axis=1)
    T["seed_range_gt_w90_over_3.29"] = T.seed_range > (T.q95 - T.q05) / 3.29
    T.to_csv(priv / "term_posterior_PRIVATE.csv", index=False)
    trow = []
    for (g_, p_), G in T.groupby(["group", "phase"]):
        r = dict(group=g_, phase=p_, n_terms=len(G), median_of_term_medians_s=G.med.median(),
                 iqr_lo=G.med.quantile(.25), iqr_hi=G.med.quantile(.75),
                 median_w90_s=(G.q95 - G.q05).median(), seed_range_median_s=G.seed_range.median(),
                 seed_range_p90_s=G.seed_range.quantile(.9), seed_range_max_s=G.seed_range.max(),
                 n_seed_range_gt_w90_over_3p29=int(G["seed_range_gt_w90_over_3.29"].sum()))
        for k, s in enumerate(seeds):
            r[f"median_seed{s}_s"] = float(np.median(G[f"med_seed{s}"]))
        trow.append(r)
    pd.DataFrame(trow).to_csv(tab / "term_summary.csv", index=False)
    hyper = []
    for s in seeds:
        mu, sg = C[s]["mu"], C[s]["sig"]
        for h in range(mu.shape[1]):
            hyper.append(dict(seed=s, group=d.group_names[h // 2], phase="PS"[h % 2], mu_med=np.median(mu[:, h]),
                              mu_q05=q(mu[:, h], .05), mu_q95=q(mu[:, h], .95), sig_med=np.median(sg[:, h])))
    pd.DataFrame(hyper).to_csv(tab / "term_seed_spread.csv", index=False)

    # ---------------- mixing
    mx = []
    for s in seeds:
        c, m = C[s], M[s]
        rate = c["swap__accepted"] / np.maximum(c["swap__proposed"], 1)
        betas = c["swap__betas"]
        jmin = int(np.argmin(rate))
        start_samp = m["warm"] + m["burn"]
        tr_s = c["trace__sweep"]
        llt = c["trace__ll"][tr_s > start_samp]
        acc = {k[5:]: c[k] for k in c if k.startswith("acc__")}
        lev_redraw = c["level_acc__redraw"]
        hot = (1.0 / betas) >= REDRAW_T * (1 - 1e-12)
        rd = lev_redraw[hot]
        mx.append(dict(seed=s, sweeps=m["warm"] + m["burn"] + m["samp"], warm=m["warm"], burn=m["burn"],
                       samp=m["samp"], thin=m["thin"], draws=int(nd[s]), swap_rate_min=float(rate.min()),
                       swap_min_pair=f"{jmin}-{jmin + 1}", swap_min_T=f"{1 / betas[jmin]:.2f}-{1 / betas[jmin + 1]:.2f}",
                       swap_rate_median=float(np.median(rate)), round_trips=int(c["round_trips__total"]),
                       lineage_reach_share=lineage_reach(c["trace__lineage_levels"], tr_s, betas, start_samp),
                       redraw_acc_hot=float(rd[:, 0].sum() / max(rd[:, 1].sum(), 1)),
                       ll_T1_samp_median=float(np.median(llt)), ll_T1_samp_sd=float(np.std(llt)),
                       k_median=float(np.median(c["k"])), lamP_median=float(np.median(c["lam"][:, 0])),
                       lamS_median=float(np.median(c["lam"][:, 1])),
                       acc_T1_epi=float(acc["epi"][0] / max(acc["epi"][1], 1)),
                       acc_T1_depth=float(acc["depth"][0] / max(acc["depth"][1], 1)),
                       acc_T1_jvp=float(acc["j_vp"][0] / max(acc["j_vp"][1], 1)),
                       cpu_core_h=m["timing"].get("cpu_s_all_processes", np.nan) / 3600.0,
                       wall_h=m["timing"].get("wall_s", np.nan) / 3600.0, n_proc=m.get("n_proc"),
                       code_commit=m["code"]["git_commit"]))
    pd.DataFrame(mx).to_csv(tab / "mixing.csv", index=False)

    # ---------------- figure: the posterior column per seed with the published Blanco columns
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lit = pd.read_csv(a.lit)
    pubs = {"Kuna 2020 (whole BTFZ)": lit[(lit.paper_key == "kuna2020_thesis") & lit.region.str.startswith("whole")],
            "Ren 2023 (VELEST, digitised)": lit[lit.paper_key == "ren2023"]}
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    ink, ink2 = "#1f1f1f", "#6b6b6b"
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 5.6), sharey=True)
    zmax_plot = 30.0
    keys = (("vp", "Vp (km/s)"), ("vs", "Vs (km/s)"), ("vpvs", "Vp/Vs"))
    pl = colsum[colsum.seed == "pooled"]
    for ax, (k, lab) in zip(axs, keys):
        ax.fill_betweenx(pl.depth_bsf_km, pl[f"{k}_q05"], pl[f"{k}_q95"], color="#d9d9d9", lw=0,
                         label="pooled 5-95 %")
        for col, s in zip(colors, seeds):
            g = colsum[colsum.seed == s]
            ax.plot(g[f"{k}_med"], g.depth_bsf_km, color=col, lw=1.6, label=f"seed {s} median")
        for (nm, L), ls in zip(pubs.items(), ("-", "--")):
            tops = L.layer_top_km.values.astype(float)
            val = (L.vp_kms.values if k == "vp" else L.vs_kms.values if k == "vs"
                   else L.vp_kms.values / L.vs_kms.values).astype(float)
            zz = np.repeat(np.append(tops, zmax_plot), 2)[1:-1]
            ax.plot(np.repeat(val, 2), zz, color=ink if ls == "-" else ink2, lw=1.4, ls=ls, label=nm)
        ax.set_xlabel(lab)
        ax.grid(color="#ececec", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylim(zmax_plot, 0)
    axs[0].set_ylabel("depth below the seafloor (km; column hung from each station)")
    axs[2].set_xlim(1.4, float(min(6.2, max(3.2, 1.05 * pl.vpvs_q95[pl.depth_bsf_km <= zmax_plot].max()))))
    axs[0].legend(loc="lower left", fontsize=7.5, frameon=False)
    fig.suptitle(f"B3 Blanco: bayes1d posterior column, {len(seeds)} random-start seeds, {E} events, {d.n_pk} picks "
                 f"within 250 km\n{a.label}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.figure, dpi=170)
    print(json.dumps(stop))


if __name__ == "__main__":
    main()
