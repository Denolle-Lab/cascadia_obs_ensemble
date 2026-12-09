"""P1 (track P, D-B174): waveforms of the late S picks at the shelf/slope OBS. PRIVATE run folder only.

Question: is the picked "S" at the shelf/slope OBS the S onset delayed by the sediment, or a converted phase or a
reverberation (picked later than the first S energy)?

For each --stations OBS:
- every S (and P) pick at the station (events_local.csv of p02_events.py) gets a residual against model v0.5.2 at
  the v6.3 hypocentre: pick - (v6.3 origin + production grid time), without station term
  -> <out>/late_s/residuals_<STA>.csv and a summary row (median, IQR, n) per station and phase.
- the --nplot S picks with the highest M - 2 log10(dist) within --dmax km are cut from the archive
  (S pick - 30 s to + 30 s) and drawn: Z, H1, H2 band-passed 0.5-5 Hz and 2-8 Hz, with the S pick, the model S
  (no term), the model S plus the production S term, and the P pick or model P. -> <fig>
- orientation-free S-to-P precursor check on up to --nsp events: sum over the two horizontals of the squared
  cross-correlation between Z and H in S - 8 .. S + 8 s (invariant to the horizontal orientation), stacked; a peak at
  lag +d means energy on Z leads the horizontal S by d (an Sp conversion at the sediment base gives
  d = integral of (1/Vs - 1/Vp), the same quantity as Ps-P). -> <out>/late_s/sp_<STA>.npz and sp_summary.csv

Usage: python p05_late_s.py --stations-csv <p00_stations.csv> --out <dir> --stations NC89.NV,... --fig <png>
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sed_common as sc  # noqa: E402
import p03_psp as p3  # noqa: E402


def main():
    import logging
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from obspy import UTCDateTime, read_inventory
    from pnwstore.mseed import WaveformClient
    logging.getLogger("pnwstore").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--fig", required=True)
    ap.add_argument("--nplot", type=int, default=6)
    ap.add_argument("--nsp", type=int, default=80)
    ap.add_argument("--dmax", type=float, default=200.0)
    ap.add_argument("--inventory", default=sc.INV_FULL)
    a = ap.parse_args()
    S = pd.read_csv(a.stations_csv).set_index("sta")
    L = pd.read_csv(os.path.join(a.out, "events_local.csv"))
    od = sc.ensure_dir(os.path.join(a.out, "late_s"))
    inv = read_inventory(a.inventory)
    client = WaveformClient()
    stas = a.stations.split(",")
    fig, axes = plt.subplots(a.nplot, len(stas), figsize=(3.6 * len(stas), 1.9 * a.nplot), squeeze=False)
    summ, sp_rows = [], []
    fs = sc.FS
    for j, sta in enumerate(stas):
        s = S.loc[sta]
        srow = s.copy()
        srow["sta"] = sta
        e = L[L.station == sta].copy()
        n_nohypo = int(e.time.isna().sum())      # v6.3 events without a hypocentre (tier U): no residual possible
        e = e[e.time.notna()].copy()
        gP, gS = sc.TimeGrid(sta, "P"), sc.TimeGrid(sta, "S")
        e["ttP"] = gP(e.lat.values, e.lon.values, e.depth.values)
        e["ttS"] = gS(e.lat.values, e.lon.values, e.depth.values)
        org = np.array([UTCDateTime(t) for t in e.time])
        for ph in ("P", "S"):
            col = f"t_{ph}"
            if col not in e:
                e[col] = np.nan
            e[f"res_{ph}"] = [(UTCDateTime(t) - o) - tt if isinstance(t, str) and np.isfinite(tt) else np.nan
                              for t, o, tt in zip(e[col], org, e[f"tt{ph}"])]
        e.to_csv(os.path.join(od, f"residuals_{sta}.csv"), index=False, float_format="%.4f")
        for ph in ("P", "S"):
            r = e[f"res_{ph}"].dropna()
            summ.append(dict(sta=sta, phase=ph, n=len(r), res_med=r.median() if len(r) else np.nan,
                             res_q25=r.quantile(.25) if len(r) else np.nan,
                             res_q75=r.quantile(.75) if len(r) else np.nan,
                             term=s.get(f"term_{ph}_s", np.nan)))
        es = e[e.t_S.notna() & (e.dist_km <= a.dmax)].copy()
        es["rank"] = es.M - 2.0 * np.log10(np.maximum(es.dist_km, 5.0))
        es = es.sort_values("rank", ascending=False).head(max(a.nplot, a.nsp)).reset_index(drop=True)
        es["ev_id"] = es.event_ID
        es["t_ref"] = [UTCDateTime(t) for t in es.t_S]
        av = pd.read_csv(os.path.join(a.out, "availability", f"{sta}.csv")).set_index("day")
        data, keep, lg, nd = p3.fetch_windows(client, inv, s.rename({"station": "station"}), es, -30.0, 30.0, av)
        K = es.loc[keep].reset_index(drop=True)
        t = -30.0 + np.arange(data.shape[-1]) / fs if len(data) else np.array([])
        # plots
        for i in range(min(a.nplot, len(K))):
            ax = axes[i, j]
            x = p3.bandpass(data[i] - data[i].mean(-1, keepdims=True), fs, 0.5, 5.0)
            xh = p3.bandpass(data[i] - data[i].mean(-1, keepdims=True), fs, 2.0, 8.0)
            for k, (lab, col) in enumerate((("Z", "C0"), ("1", "C1"), ("2", "C2"))):
                m = np.abs(x[:, (t > -10) & (t < 10)]).max()
                ax.plot(t, x[k] / m + 2.2 * k, color=col, lw=0.5)
                mh = np.abs(xh[:, (t > -10) & (t < 10)]).max()
                ax.plot(t, xh[k] / mh + 2.2 * k + 7.0, color=col, lw=0.5)
            r = K.loc[i]
            tS_mod = (UTCDateTime(r.time) + r.ttS) - r.t_ref
            ax.axvline(0, color="k", lw=1)
            ax.axvline(tS_mod, color="m", lw=1, ls="--")
            if np.isfinite(s.term_S_s):
                ax.axvline(tS_mod + s.term_S_s, color="m", lw=1)
            tP = (UTCDateTime(r.t_P) - r.t_ref) if isinstance(r.t_P, str) else (UTCDateTime(r.time) + r.ttP) - r.t_ref
            if tP > -30:
                ax.axvline(tP, color="g", lw=1, ls="-" if isinstance(r.t_P, str) else "--")
            ax.set_xlim(-15, 15)
            ax.set_yticks([])
            ax.set_title(f"{sta} ev {int(r.event_ID)} M{r.M:.1f} {r.dist_km:.0f} km, S res {r.res_S:+.2f} s",
                         fontsize=6.5)
            ax.tick_params(labelsize=6)
        # orientation-free Z-H cross-correlation energy in the S window
        nl = int(6 * fs)
        lags = np.arange(-nl, nl + 1) / fs
        acc = []
        for i in range(len(K)):
            x = p3.bandpass(data[i] - data[i].mean(-1, keepdims=True), fs, 0.5, 5.0)
            w = (t >= -8) & (t <= 8)
            z, h1, h2 = x[0, w], x[1, w], x[2, w]
            nz = np.sqrt(np.sum(z ** 2) * (np.sum(h1 ** 2) + np.sum(h2 ** 2)))
            if nz == 0:
                continue
            # C(tau) = sum_t Z(t) H(t + tau); Z leading H by d gives a peak at tau = +d
            c1 = np.correlate(h1, z, mode="full")[len(z) - 1 - nl:len(z) + nl]
            c2 = np.correlate(h2, z, mode="full")[len(z) - 1 - nl:len(z) + nl]
            acc.append((c1 ** 2 + c2 ** 2) / nz ** 2)
        if acc:
            A = np.array(acc)
            stk = A.mean(0)
            pk = p3.peak_lag(lags, stk, 0.25, 6.0)
            pkn = p3.peak_lag(-lags[::-1], stk[::-1], 0.25, 6.0)
            np.savez_compressed(os.path.join(od, f"sp_{sta}.npz"), lags=lags, A=A, stack=stk,
                                ev_id=K.event_ID.values[:len(A)])
            sp_rows.append(dict(sta=sta, n_events=len(A), zlead_peak_s=pk[0], zlead_peak_amp=pk[1],
                                zlag_peak_s=pkn[0], zlag_peak_amp=pkn[1], zero_lag_amp=float(stk[nl])))
        print(json.dumps({"sta": sta, "S_picks": int(e.t_S.notna().sum()), "events_without_hypocentre": n_nohypo,
                          "windows": len(K), "days": nd}),
              flush=True)
    for ax in axes[-1]:
        ax.set_xlabel("s after S pick", fontsize=7)
    fig.suptitle("Late S picks: lower traces 0.5-5 Hz, upper 2-8 Hz (Z blue, H1 orange, H2 green); black S pick, "
                 "magenta dashed model S (v0.5.2, v6.3 hypocentre, no term), magenta solid + production S term, "
                 "green P (solid pick, dashed model)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(a.fig, dpi=100)
    pd.DataFrame(summ).to_csv(os.path.join(od, "residual_summary.csv"), index=False, float_format="%.3f")
    pd.DataFrame(sp_rows).to_csv(os.path.join(od, "sp_summary.csv"), index=False, float_format="%.3f")
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print(pd.DataFrame(sp_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
