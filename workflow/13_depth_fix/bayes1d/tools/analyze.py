"""Posterior summaries, convergence diagnostics and synthetic coverage of a run (chains from run_chains.py).

  python tools/analyze.py --run <run dir> --data <dataset.npz> [--truth truth.json] --out <dir> [--label name]

Gauge: a common shift of every station term is exactly absorbed by the origin times (they are marginalised), so terms
and origin times are reported with the mean of the active P terms set to 0 in every sample (and in the truth).
Writes: convergence.csv, events.csv, terms.csv, column.csv, derived.csv, correlations.csv, coverage.csv,
summary.json, and figures (column, depths, terms, traces).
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
from bayes1d.diagnostics import ess, rhat  # noqa: E402
from run_chains import load  # noqa: E402

Q = (2.5, 50.0, 97.5)
DEPTHS_MON = (0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0)


def vertical_time(prof, grid, zmax=10.0):
    """Vertical travel time from 0 to zmax through a sampled profile (midpoint rule on the 0.05 km grid)."""
    m = grid < zmax - 1e-9
    dz = np.diff(grid)[0]
    return (dz / prof[..., m]).sum(-1)


def exact_vertical(tops, v, zmax=10.0):
    tops = np.asarray(tops, float)
    v = np.asarray(v, float)
    bot = np.append(tops[1:], np.inf)
    th = np.clip(np.minimum(bot, zmax) - tops, 0, None)
    return float(np.sum(th / v))


def first_depth(prof, grid, thr):
    ok = prof >= thr
    idx = np.where(ok.any(-1), ok.argmax(-1), -1)
    return np.where(idx >= 0, grid[np.maximum(idx, 0)], np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--truth", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--figs", action="store_true")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d, surf, box = load(a.data)
    files = sorted(run.glob("chain_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    C = [dict(np.load(f, allow_pickle=False)) for f in files]
    nch = len(C)
    term_ids = C[0]["term_ids"]
    grid = C[0]["depth_grid"]
    a_ph = term_ids % 2
    a_sta = term_ids // 2
    st = lambda k: np.stack([c[k] for c in C])  # noqa: E731   (chains, draws, ...)
    tau = st("tau")
    gauge = tau[..., a_ph == 0].mean(-1, keepdims=True)
    tau_g = tau - gauge
    t0_g = st("t0") + gauge
    hx, hy, hz = st("hx"), st("hy"), st("hz")
    vp, vs = st("vp_prof"), st("vs_prof")
    tP, tS = vertical_time(vp, grid), vertical_time(vs, grid)
    moho = first_depth(vp, grid, 7.5)
    lam, sig, mu, k, ll = st("lam"), st("sig"), st("mu"), st("k"), st("ll")
    n_draw = tau.shape[1]
    pool = lambda x: x.reshape((-1,) + x.shape[2:])  # noqa: E731

    truth = json.loads(Path(a.truth).read_text()) if a.truth else None
    rows_c = []

    def conv(name, x):
        rows_c.append(dict(quantity=name, rhat=rhat(x), ess=ess(x)))

    conv("loglik", ll)
    conv("k", k.astype(float))
    conv("lambda_P", lam[..., 0])
    conv("lambda_S", lam[..., 1])
    for h in range(sig.shape[-1]):
        g = d.group_names[h // 2] + "_" + "PS"[h % 2]
        if np.any(d.sta_group[a_sta] == h // 2):
            conv(f"sigma_{g}", sig[..., h])
            conv(f"mu_{g}_gauged", mu[..., h] - gauge[..., 0])
    for j in range(len(term_ids)):
        conv(f"term_{d.sta_names[a_sta[j]]}_{'PS'[a_ph[j]]}", tau_g[..., j])
    for i in range(d.n_ev):
        conv(f"ev{i}_x", hx[..., i])
        conv(f"ev{i}_y", hy[..., i])
        conv(f"ev{i}_z", hz[..., i])
    for z in DEPTHS_MON:
        iz = int(np.argmin(np.abs(grid - z)))
        conv(f"Vp_{z}km", vp[..., iz])
        conv(f"Vs_{z}km", vs[..., iz])
    conv("tvert_P_0_10", tP)
    conv("tvert_S_0_10", tS)
    cv = pd.DataFrame(rows_c)
    cv.to_csv(out / "convergence.csv", index=False, float_format="%.4f")

    # acceptance and timing
    acc = {}
    for c in C:
        for kk in c:
            if kk.startswith("acc__"):
                m = kk[5:]
                acc.setdefault(m, [0, 0])
                acc[m][0] += int(c[kk][0])
                acc[m][1] += int(c[kk][1])
    acc_rate = {m: v[0] / v[1] for m, v in acc.items() if v[1]}
    t_fwd = np.mean([float(c["timing__forward_s"]) / float(c["timing__n_forward"]) for c in C])
    t_sweep = np.mean([float(c["timing__wall_s"]) / float(c["timing__sweeps"]) for c in C])

    # events
    qz = np.percentile(pool(hz), Q, axis=0)
    qx = np.percentile(pool(hx), Q, axis=0)
    qy = np.percentile(pool(hy), Q, axis=0)
    ev = pd.DataFrame(dict(event=d.ev_names, z_lo=qz[0], z_med=qz[1], z_hi=qz[2], z_width95=qz[2] - qz[0],
                           x_lo=qx[0], x_med=qx[1], x_hi=qx[2], y_lo=qy[0], y_med=qy[1], y_hi=qy[2],
                           w_surface=surf(qx[1], qy[1]), n_picks=np.bincount(d.pk_ev, minlength=d.n_ev),
                           frac_within_0p5km_of_surface=(pool(hz) - surf(pool(hx), pool(hy)) < 0.5).mean(0)))
    # nearest picked station (at the posterior median epicentre)
    nearest, near_d = [], []
    for i in range(d.n_ev):
        s = np.unique(d.pk_sta[d.pk_ev == i])
        dist = np.hypot(d.sta_x[s] - qx[1][i], d.sta_y[s] - qy[1][i])
        nearest.append(int(s[np.argmin(dist)]))
        near_d.append(float(dist.min()))
    ev["nearest_station"] = d.sta_names[nearest]
    ev["nearest_km"] = near_d
    # term/depth correlation per event
    P_hz, P_tau, P_t0 = pool(hz), pool(tau_g), pool(t0_g)
    corr_rows = []
    for i in range(d.n_ev):
        used = np.unique(d.pk_sta[d.pk_ev == i] * 2 + d.pk_ph[d.pk_ev == i])
        aj = np.searchsorted(term_ids, used)
        zc = P_hz[:, i] - P_hz[:, i].mean()
        best, bj = 0.0, -1
        for j in aj:
            tc = P_tau[:, j] - P_tau[:, j].mean()
            den = np.sqrt((zc ** 2).sum() * (tc ** 2).sum())
            r = float((zc * tc).sum() / den) if den > 0 else 0.0
            corr_rows.append(dict(event=d.ev_names[i], term=f"{d.sta_names[a_sta[j]]}_{'PS'[a_ph[j]]}",
                                  station_km=float(np.hypot(d.sta_x[a_sta[j]] - qx[1][i], d.sta_y[a_sta[j]] - qy[1][i])),
                                  corr_depth_term=r))
            if abs(r) > abs(best):
                best, bj = r, j
        ev.loc[i, "max_abs_corr_depth_term"] = abs(best)
        ev.loc[i, "max_corr_term"] = f"{d.sta_names[a_sta[bj]]}_{'PS'[a_ph[bj]]}" if bj >= 0 else ""
        t0c = P_t0[:, i] - P_t0[:, i].mean()
        ev.loc[i, "corr_depth_origin"] = float((zc * t0c).sum() / np.sqrt((zc ** 2).sum() * (t0c ** 2).sum()))
        for ph in (0, 1):
            tid = nearest[i] * 2 + ph
            if tid in term_ids:
                j = int(np.searchsorted(term_ids, tid))
                tc = P_tau[:, j] - P_tau[:, j].mean()
                ev.loc[i, f"corr_depth_nearest_{'PS'[ph]}"] = float((zc * tc).sum() / np.sqrt((zc ** 2).sum() * (tc ** 2).sum()))
    # mean S term (gauged) against depth: does a common late S trade with depth?
    mS = P_tau[:, a_ph == 1].mean(1)
    ev["corr_depth_meanS"] = [float(np.corrcoef(P_hz[:, i], mS)[0, 1]) for i in range(d.n_ev)]
    pd.DataFrame(corr_rows).to_csv(out / "correlations.csv", index=False, float_format="%.4f")
    rz = cv.set_index("quantity")
    ev["z_rhat"] = [rz.loc[f"ev{i}_z", "rhat"] for i in range(d.n_ev)]
    ev["z_ess"] = [rz.loc[f"ev{i}_z", "ess"] for i in range(d.n_ev)]

    # terms
    qt = np.percentile(P_tau, Q, axis=0)
    tm = pd.DataFrame(dict(station=d.sta_names[a_sta], phase=np.array(["P", "S"])[a_ph], group=np.array(d.group_names)[d.sta_group[a_sta]],
                           n_picks=np.bincount(np.searchsorted(term_ids, d.pk_sta * 2 + d.pk_ph), minlength=len(term_ids)),
                           lo=qt[0], med=qt[1], hi=qt[2], width95=qt[2] - qt[0]))
    tm["rhat"] = [rz.loc[f"term_{s}_{p}", "rhat"] for s, p in zip(tm.station, tm.phase)]
    tm["ess"] = [rz.loc[f"term_{s}_{p}", "ess"] for s, p in zip(tm.station, tm.phase)]

    # column
    qvp = np.percentile(pool(vp), Q, axis=0)
    qvs = np.percentile(pool(vs), Q, axis=0)
    col = pd.DataFrame(dict(depth_km_below_station_surface=grid, vp_lo=qvp[0], vp_med=qvp[1], vp_hi=qvp[2],
                            vs_lo=qvs[0], vs_med=qvs[1], vs_hi=qvs[2], vp_mean=pool(vp).mean(0),
                            vs_mean=pool(vs).mean(0)))
    der = []
    for name, x in (("tvert_P_0_10km_s", tP), ("tvert_S_0_10km_s", tS), ("moho_first_vp7.5_km", moho),
                    ("lambda_P", lam[..., 0]), ("lambda_S", lam[..., 1]), ("k", k.astype(float))):
        px = pool(x)
        q = np.nanpercentile(px, Q)
        der.append(dict(quantity=name, lo=q[0], med=q[1], hi=q[2], frac_nan=float(np.isnan(px).mean())))
    for h in range(sig.shape[-1]):
        if np.any(d.sta_group[a_sta] == h // 2):
            g = d.group_names[h // 2] + "_" + "PS"[h % 2]
            q = np.percentile(pool(sig[..., h]), Q)
            der.append(dict(quantity=f"sigma_{g}", lo=q[0], med=q[1], hi=q[2], frac_nan=0.0))
    der = pd.DataFrame(der)

    summary = dict(label=a.label, run=str(run), chains=nch, draws_per_chain=int(n_draw), acceptance=acc_rate,
                   s_per_forward=t_fwd, s_per_sweep=t_sweep, n_picks=int(d.n_pk),
                   rhat_max=float(cv.rhat.max()), rhat_n_gt_1p05=int((cv.rhat > 1.05).sum()),
                   rhat_n_gt_1p10=int((cv.rhat > 1.10).sum()), n_monitored=int(len(cv)),
                   ess_min_depth=float(ev.z_ess.min()), ess_min_terms=float(tm.ess.min()),
                   ess_tvert=[float(rz.loc["tvert_P_0_10", "ess"]), float(rz.loc["tvert_S_0_10", "ess"])],
                   depth_width95_median=float(ev.z_width95.median()),
                   corr_depth_term_max_abs_median=float(ev.max_abs_corr_depth_term.median()),
                   corr_depth_nearestS_median=float(np.nanmedian(ev.get("corr_depth_nearest_S", np.nan))),
                   corr_depth_nearestP_median=float(np.nanmedian(ev.get("corr_depth_nearest_P", np.nan))),
                   corr_depth_origin_median=float(ev.corr_depth_origin.median()),
                   corr_depth_meanS_median=float(ev.corr_depth_meanS.median()))

    if truth:
        tz = np.array(truth["ev_z"])
        ev["z_true"] = tz
        ev["z_true_bsf"] = tz - np.array(truth["ev_w"])
        ev["z_err_med"] = ev.z_med - tz
        ev["z_cov"] = (tz >= ev.z_lo) & (tz <= ev.z_hi)
        ev["x_cov"] = (np.array(truth["ev_x"]) >= ev.x_lo) & (np.array(truth["ev_x"]) <= ev.x_hi)
        ev["y_cov"] = (np.array(truth["ev_y"]) >= ev.y_lo) & (np.array(truth["ev_y"]) <= ev.y_hi)
        tt = np.array(truth["tau"])[term_ids]
        ttg = tt - tt[a_ph == 0].mean()
        tm["true"] = ttg
        tm["cov"] = (ttg >= tm.lo) & (ttg <= tm.hi)
        tm["err_med"] = tm.med - ttg
        tm["wedge"] = tm.station.isin(truth["wedge_stations"])
        t0t = np.array(truth["ev_t0_minus_ref"]) + tt[a_ph == 0].mean()
        q0 = np.percentile(P_t0, Q, axis=0)
        ev["t0_cov"] = (t0t >= q0[0]) & (t0t <= q0[2])
        ev["t0_err_med"] = q0[1] - t0t
        tops, tvp, tvs = (np.array(truth[x], float) for x in ("tops", "vp", "vs"))
        li = np.clip(np.searchsorted(tops, grid, side="right") - 1, 0, len(tops) - 1)
        col["vp_true"], col["vs_true"] = tvp[li], tvs[li]
        col["vp_cov"] = (col.vp_true >= col.vp_lo) & (col.vp_true <= col.vp_hi)
        col["vs_cov"] = (col.vs_true >= col.vs_lo) & (col.vs_true <= col.vs_hi)
        near_if = np.min(np.abs(grid[:, None] - tops[None, 1:]), axis=1) <= 0.25 if len(tops) > 1 else np.zeros(grid.size, bool)
        col["near_interface"] = near_if
        truth_der = {"tvert_P_0_10km_s": exact_vertical(tops, tvp), "tvert_S_0_10km_s": exact_vertical(tops, tvs),
                     "moho_first_vp7.5_km": float(tops[np.argmax(tvp >= 7.5)]) if np.any(tvp >= 7.5) else np.nan,
                     "lambda_P": 1.0, "lambda_S": 1.0, "k": float(len(tops))}
        der["true"] = der.quantity.map(truth_der)
        der["cov"] = (der.true >= der.lo) & (der.true <= der.hi)
        sel = (grid <= 12.0) & ~near_if
        cov = dict(
            depth=(int(ev.z_cov.sum()), int(d.n_ev)), epicentre_x=(int(ev.x_cov.sum()), int(d.n_ev)),
            epicentre_y=(int(ev.y_cov.sum()), int(d.n_ev)), origin_time=(int(ev.t0_cov.sum()), int(d.n_ev)),
            terms=(int(tm["cov"].sum()), int(len(tm))),
            wedge_terms=(int(tm.loc[tm.wedge, "cov"].sum()), int(tm.wedge.sum())),
            column_vp_0_12km=(int(col.loc[sel, "vp_cov"].sum()), int(sel.sum())),
            column_vs_0_12km=(int(col.loc[sel, "vs_cov"].sum()), int(sel.sum())))
        cov_rows = [dict(item=kk, covered=v[0], n=v[1], frac=v[0] / v[1] if v[1] else np.nan) for kk, v in cov.items()]
        for r in der.itertuples():
            if r.quantity in ("k", "moho_first_vp7.5_km"):
                continue
            cov_rows.append(dict(item=r.quantity, covered=int(bool(r.cov)), n=1, frac=float(bool(r.cov))))
        covdf = pd.DataFrame(cov_rows)
        covdf.to_csv(out / "coverage.csv", index=False, float_format="%.4f")
        # verdict by RULES_syn50.md
        conv_ok = bool(summary["rhat_n_gt_1p10"] == 0 and ev.z_ess.min() >= 100 and tm.ess.min() >= 100
                       and min(summary["ess_tvert"]) >= 100)
        crit = dict(
            r1_convergence=conv_ok,
            r2_depth=bool(ev.z_cov.mean() >= 0.90),
            r3_terms=bool(tm["cov"].mean() >= 0.90 and tm.loc[tm.wedge, "cov"].all()),
            r4_column=bool(der.set_index("quantity").loc[["tvert_P_0_10km_s", "tvert_S_0_10km_s"], "cov"].all()
                           and col.loc[sel, "vp_cov"].mean() >= 0.90 and col.loc[sel, "vs_cov"].mean() >= 0.90),
            r5_noise=bool(der.set_index("quantity").loc[["lambda_P", "lambda_S"], "cov"].all()))
        summary.update(coverage={r["item"]: [r["covered"], r["n"]] for r in cov_rows}, criteria=crit,
                       verdict_r1_r5="pass" if all(crit.values()) else "fail",
                       depth_err_median_abs=float(ev.z_err_med.abs().median()),
                       depth_err_median=float(ev.z_err_med.median()),
                       term_err_median_abs=float(tm.err_med.abs().median()),
                       wedge_terms=tm.loc[tm.wedge, ["station", "phase", "true", "lo", "med", "hi"]].to_dict("records"))
    ev.to_csv(out / "events.csv", index=False, float_format="%.4f")
    tm.to_csv(out / "terms.csv", index=False, float_format="%.4f")
    col.to_csv(out / "column.csv", index=False, float_format="%.4f")
    der.to_csv(out / "derived.csv", index=False, float_format="%.4f")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    if a.figs:
        figures(out, C, grid, vp, vs, ev, tm, truth, d)
    print(json.dumps({k: summary[k] for k in summary if k not in ("wedge_terms",)}, indent=1, default=float))


def figures(out, C, grid, vp, vs, ev, tm, truth, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pool = lambda x: x.reshape((-1,) + x.shape[2:])  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 5.5), sharey=True)
    for ax, pr, lab, rng_ in ((axs[0], vp, "Vp (km/s)", (1.5, 9)), (axs[1], vs, "Vs (km/s)", (0.2, 5.2))):
        P = pool(pr)
        bins = np.linspace(*rng_, 120)
        H = np.stack([np.histogram(P[:, j], bins=bins)[0] for j in range(grid.size)])
        ax.pcolormesh(0.5 * (bins[1:] + bins[:-1]), grid, H / np.maximum(H.max(1, keepdims=True), 1), cmap="Greys",
                      shading="nearest")
        q = np.percentile(P, Q, axis=0)
        ax.plot(q[0], grid, "C0", lw=0.8, label="95 % interval")
        ax.plot(q[2], grid, "C0", lw=0.8)
        ax.plot(q[1], grid, "C0--", lw=1, label="median")
        if truth:
            tops = np.array(truth["tops"])
            v = np.array(truth["vp" if lab.startswith("Vp") else "vs"])
            zz = np.repeat(np.append(tops, 40.0), 2)[1:-1]
            ax.plot(np.repeat(v, 2), zz, "C3", lw=1.5, label="truth")
        ax.set_xlabel(lab)
        ax.set_ylim(20, 0)
    axs[0].set_ylabel("depth below station surface (km)")
    axs[0].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_column.png", dpi=150)
    plt.close(fig)
    if truth:
        fig, axs = plt.subplots(1, 2, figsize=(9, 4))
        o = np.argsort(ev.z_true.values)
        x = np.arange(len(o))
        axs[0].errorbar(x, ev.z_med.values[o], yerr=[ev.z_med.values[o] - ev.z_lo.values[o],
                                                     ev.z_hi.values[o] - ev.z_med.values[o]], fmt="o", ms=3,
                        color="C0", lw=0.8, label="posterior median, 95 %")
        axs[0].plot(x, ev.z_true.values[o], "C3x", label="truth")
        axs[0].set_xlabel("event (sorted by true depth)")
        axs[0].set_ylabel("depth (km below sea level)")
        axs[0].invert_yaxis()
        axs[0].legend(fontsize=7)
        axs[1].errorbar(tm.true, tm.med, yerr=[tm.med - tm.lo, tm.hi - tm.med], fmt="o", ms=3, lw=0.8,
                        color=np.where(tm.phase == "S", "C1", "C0").tolist()[0])
        for ph, c in (("P", "C0"), ("S", "C1")):
            m = tm.phase == ph
            axs[1].errorbar(tm.true[m], tm.med[m], yerr=[tm.med[m] - tm.lo[m], tm.hi[m] - tm.med[m]], fmt="o",
                            ms=3, lw=0.8, color=c, label=f"{ph} terms")
        lim = [min(tm.true.min(), tm.lo.min()) - 0.1, max(tm.true.max(), tm.hi.max()) + 0.1]
        axs[1].plot(lim, lim, "k-", lw=0.5)
        axs[1].set_xlabel("true term (s, gauge: mean P term 0)")
        axs[1].set_ylabel("posterior term (s)")
        axs[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "fig_depths_terms.png", dpi=150)
        plt.close(fig)
    fig, axs = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for i, c in enumerate(C):
        tr = {k[7:]: c[k] for k in c if k.startswith("trace__")}
        axs[0].plot(tr["sweep"], tr["ll"], lw=0.5)
        axs[1].plot(tr["sweep"], tr["k"], lw=0.5)
    axs[0].set_ylabel("log-likelihood")
    lo = np.nanpercentile(np.concatenate([c["trace__ll"] for c in C]), 5)
    axs[0].set_ylim(lo, None)
    axs[1].set_ylabel("number of nodes k")
    axs[1].set_xlabel("sweep")
    fig.tight_layout()
    fig.savefig(out / "fig_traces.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
