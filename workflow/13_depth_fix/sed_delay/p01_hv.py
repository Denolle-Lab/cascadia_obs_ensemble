"""P1 (track P, D-B174): ambient-noise H/V spectral ratio per OBS station-day, and its fundamental peak f0.

Assumption for the delay: a soft layer over a stiff half-space resonates at f0 = Vs / (4 H), so the vertical S time
through the layer is t_S = H / Vs = 1 / (4 f0). A velocity gradient in the sediment changes that factor (the
literature agent collects the relations); the raw f0 is kept in every table.

Steps (each resumable; a station-day with an output file is skipped):
  avail  : days with a vertical and two horizontal seismometer channels in the pnwstore index, 2010-2016
           -> <out>/availability/<STA.NET>.csv (one row per day: band, channels)
  run    : N days per station spread evenly over its available days (stratified in time, so seasons are sampled)
           -> <out>/hv/<STA.NET>/<YYYY-MM-DD>.npz
  pick   : f0 per day and per station -> <out>/hv_days.csv, <out>/hv_stations.csv

Method per day: 600 s windows, 50 % overlap, on the merged day at 25 Hz (zero-phase low-pass, decimation); a
window is used only when all three components cover it without a gap. Per window: demean, linear detrend, Hann
taper, PSD divided by |instrument response|^2 (velocity), Konno-Ohmachi smoothing (b = 40) onto 300 log-spaced
frequencies 0.02-10 Hz. H/V = sqrt(((P1 + P2) / 2) / PZ). Windows whose 0.5-10 Hz power on any component exceeds
3 x the day median of that component are rejected (earthquakes, ship passages, glitches). Day curve: geometric
mean over accepted windows, with the 16th/84th percentiles.

Peak rule (written before any curve was looked at): peaks of the log day curve between 0.05 and 8 Hz with
prominence >= log10(1.5) and H/V >= 2; f0 = the lowest such peak; f_max = the highest-amplitude peak. Water-column
resonance of the vertical (f_w = 1.5 km/s / (4 h)) is recorded for each station so a trough or a spurious peak there
can be flagged.

Usage:
  python p01_hv.py avail --stations-csv <p00_stations.csv> --out <dir>
  python p01_hv.py run   --stations-csv <p00_stations.csv> --out <dir> --days 8 --workers 4
  python p01_hv.py pick  --stations-csv <p00_stations.csv> --out <dir>
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sed_common as sc  # noqa: E402

WIN, STEP = 600.0, 300.0
F_OUT = np.logspace(np.log10(0.02), np.log10(10.0), 300)
YEARS = range(2010, 2017)


# ------------------------------------------------------------------ availability
def cmd_avail(a):
    S = pd.read_csv(a.stations_csv)
    out = sc.ensure_dir(os.path.join(a.out, "availability"))
    summ = []
    for r in S.itertuples():
        f = os.path.join(out, f"{r.sta}.csv")
        if os.path.exists(f) and not a.force:
            d = pd.read_csv(f)
        else:
            rows = []
            for y in YEARS:
                for day, chans in sorted(sc.day_index(r.network, r.station, y).items()):
                    b = sc.choose_band(chans)
                    rows.append(dict(day=day, band=b or "",
                                     channels=",".join(sorted(c for c in chans if b and c[:2] == b)),
                                     all_channels=",".join(sorted(chans))))
            d = pd.DataFrame(rows, columns=["day", "band", "channels", "all_channels"])
            d.to_csv(f, index=False)
        ok = d[d.band.fillna("") != ""]
        summ.append(dict(sta=r.sta, days_indexed=len(d), days_3c=len(ok),
                         first=ok.day.min() if len(ok) else "", last=ok.day.max() if len(ok) else "",
                         bands=",".join(sorted(ok.band.unique())) if len(ok) else ""))
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(a.out, "availability_summary.csv"), index=False)
    print(summ.to_string(index=False))


def pick_days(d, n):
    """n days spread evenly over the available 3-component days (by rank in time)."""
    ok = d[d.band.fillna("") != ""].sort_values("day").reset_index(drop=True)
    if len(ok) <= n:
        return ok
    idx = np.unique(np.round(np.linspace(0, len(ok) - 1, n + 2)[1:-1]).astype(int))
    return ok.iloc[idx]


# ------------------------------------------------------------------ one station-day
_CLIENT = None
_INV = None
_KO = {}


def _init(inv_path):
    global _CLIENT, _INV
    import logging
    logging.getLogger("pnwstore").setLevel(logging.WARNING)
    from obspy import read_inventory
    from pnwstore.mseed import WaveformClient
    _CLIENT = WaveformClient()
    _INV = read_inventory(inv_path)


def hv_day(task):
    from obspy import Stream, UTCDateTime
    sta_net, band, day, outf = task
    sta, net = sta_net.split(".")
    t0 = UTCDateTime(day)
    res = dict(sta=sta_net, day=day, band=band, status="", n_win=0, n_acc=0)
    try:
        st = sc.read_day(_CLIENT, net, sta, band, t0)
        if len(st) == 0:
            res["status"] = "no_data"
            return res
        comps = {}
        for tr in st:
            c = sc.comp_of(tr.stats.channel)
            if c:
                comps.setdefault(c, Stream()).append(tr)
        if set(comps) != {"Z", "1", "2"}:
            res["status"] = "missing_component:" + "".join(sorted(comps))
            return res
        segs, ids = {}, {}
        for c, s in comps.items():
            ids[c] = s[0].id
            try:
                s = s.merge(method=0)
            except Exception:
                pass
            s = s.split()
            segs[c] = [sc.to_fs(tr.copy()) for tr in s if tr.stats.npts / tr.stats.sampling_rate >= WIN]
        fs = sc.FS
        N = int(round(WIN * fs))
        f_lin = np.fft.rfftfreq(N, 1.0 / fs)
        key = (N, fs)
        if key not in _KO:
            _KO[key] = sc.ko_matrix(f_lin, F_OUT, 40.0)
        W = _KO[key]
        amp = {}
        for c in segs:
            r = sc.resp_amp(_INV, ids[c], t0 + 43200, f_lin)
            if r is None:
                r = sc.resp_amp(_INV, ids[c], t0 + 3600, f_lin)
            if r is None:
                res["status"] = f"no_response:{ids[c]}"
                return res
            amp[c] = r
        win = np.hanning(N)
        norm = 2.0 / (fs * np.sum(win ** 2))
        band_mask = (f_lin >= 0.5) & (f_lin <= 10.0)
        P = {c: [] for c in segs}
        bandp = {c: [] for c in segs}
        starts = []
        nk = int((86400.0 - WIN) / STEP) + 1
        for k in range(nk):
            ws = t0 + k * STEP
            arrs = {}
            for c, ss in segs.items():
                for tr in ss:
                    if tr.stats.starttime <= ws and tr.stats.endtime >= ws + WIN - 1.0 / fs:
                        i0 = int(round((ws - tr.stats.starttime) * fs))
                        x = tr.data[i0:i0 + N]
                        if len(x) == N:
                            arrs[c] = x
                        break
            res["n_win"] += 1 if len(arrs) == 3 else 0
            if len(arrs) != 3:
                continue
            ok = True
            spec = {}
            for c, x in arrs.items():
                x = x - x.mean()
                tt = np.arange(N)
                x = x - np.polyval(np.polyfit(tt, x, 1), tt)
                if np.std(x) == 0:
                    ok = False
                    break
                X = np.fft.rfft(x * win)
                with np.errstate(divide="ignore", invalid="ignore"):
                    p = norm * np.abs(X) ** 2 / np.maximum(amp[c], 1e-30) ** 2
                p[0] = 0.0
                spec[c] = p
            if not ok:
                continue
            for c in spec:
                P[c].append(spec[c])
                bandp[c].append(spec[c][band_mask].sum())
            starts.append(float(ws.timestamp))
        n = len(starts)
        if n == 0:
            res["status"] = "no_window"
            return res
        acc = np.ones(n, bool)
        for c in bandp:
            bp = np.asarray(bandp[c])
            acc &= bp <= 3.0 * np.median(bp)
        res["n_acc"] = int(acc.sum())
        if acc.sum() < 6:
            res["status"] = "few_windows"
            return res
        sm = {c: np.asarray(P[c])[acc] @ W.T for c in P}       # windows x F_OUT
        hv = np.sqrt(0.5 * (sm["1"] + sm["2"]) / sm["Z"])
        lhv = np.log10(hv)
        np.savez_compressed(
            outf, f=F_OUT, hv_gmean=10 ** lhv.mean(0), hv_p16=10 ** np.percentile(lhv, 16, axis=0),
            hv_p84=10 ** np.percentile(lhv, 84, axis=0), hv_median=10 ** np.median(lhv, 0),
            psd_Z=10 ** np.log10(sm["Z"]).mean(0), psd_1=10 ** np.log10(sm["1"]).mean(0),
            psd_2=10 ** np.log10(sm["2"]).mean(0), h1_h2=10 ** np.log10(sm["1"] / sm["2"]).mean(0),
            win_start=np.asarray(starts)[acc], n_win=res["n_win"], n_acc=res["n_acc"],
            ids=np.array([ids["Z"], ids["1"], ids["2"]]))
        res["status"] = "ok"
        return res
    except Exception as e:
        res["status"] = "error:" + type(e).__name__ + ":" + str(e)[:120]
        traceback.print_exc()
        return res


def cmd_run(a):
    S = pd.read_csv(a.stations_csv)
    tasks = []
    for r in S.itertuples():
        d = pd.read_csv(os.path.join(a.out, "availability", f"{r.sta}.csv"))
        n = a.days_nv if (r.network in ("NV", "OO") and a.days_nv) else a.days
        od = sc.ensure_dir(os.path.join(a.out, "hv", r.sta))
        for x in pick_days(d, n).itertuples():
            f = os.path.join(od, f"{x.day}.npz")
            if not os.path.exists(f):
                tasks.append((r.sta, x.band, x.day, f))
    print(json.dumps({"tasks": len(tasks), "workers": a.workers}), flush=True)
    log = os.path.join(a.out, "hv_run_log.csv")
    t_start = time.time()
    from multiprocessing import Pool
    with Pool(a.workers, initializer=_init, initargs=(a.inventory,)) as pool:
        for i, res in enumerate(pool.imap_unordered(hv_day, tasks)):
            res["elapsed_s"] = round(time.time() - t_start, 1)
            pd.DataFrame([res]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            print(json.dumps(res), flush=True)


# ------------------------------------------------------------------ peaks
def peaks(f, hv, fmin=0.05, fmax=8.0, prom=np.log10(1.5), amin=2.0):
    from scipy.signal import find_peaks
    m = (f >= fmin) & (f <= fmax)
    lf, lh = f[m], np.log10(hv[m])
    idx, pr = find_peaks(lh, prominence=prom)
    keep = [i for i in idx if 10 ** lh[i] >= amin]
    return [(float(lf[i]), float(10 ** lh[i]), float(pr["prominences"][list(idx).index(i)])) for i in keep]


def cmd_pick(a):
    S = pd.read_csv(a.stations_csv).set_index("sta")
    rows = []
    for sta in S.index:
        for f in sorted(glob.glob(os.path.join(a.out, "hv", sta, "*.npz"))):
            z = np.load(f)
            pk = peaks(z["f"], z["hv_gmean"])
            f0 = pk[0] if pk else (np.nan, np.nan, np.nan)
            fm = max(pk, key=lambda p: p[1]) if pk else (np.nan, np.nan, np.nan)
            rows.append(dict(sta=sta, day=os.path.basename(f)[:-4], n_acc=int(z["n_acc"]), n_win=int(z["n_win"]),
                             n_peaks=len(pk), f0_hz=f0[0], a0=f0[1], prom0=f0[2], fmax_hz=fm[0], amax=fm[1],
                             peaks=";".join(f"{p[0]:.3f}:{p[1]:.1f}" for p in pk)))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "hv_days.csv"), index=False, float_format="%.4f")
    out = []
    for sta, g in D.groupby("sta"):
        r = S.loc[sta]
        fw = 1.5 / (4.0 * r.depth_bsl_km) if r.depth_bsl_km > 0 else np.nan
        f0 = g.f0_hz.dropna()
        # station curve: geometric mean of the day curves
        curves = [np.load(os.path.join(a.out, "hv", sta, f"{d}.npz"))["hv_gmean"] for d in g.day]
        sc_ = 10 ** np.mean(np.log10(np.vstack(curves)), 0)
        pk = peaks(F_OUT, sc_)
        out.append(dict(sta=sta, n_days=len(g), n_days_peak=len(f0),
                        f0_med_hz=f0.median() if len(f0) else np.nan,
                        f0_q25_hz=f0.quantile(.25) if len(f0) else np.nan,
                        f0_q75_hz=f0.quantile(.75) if len(f0) else np.nan,
                        f0_stack_hz=pk[0][0] if pk else np.nan, a0_stack=pk[0][1] if pk else np.nan,
                        peaks_stack=";".join(f"{p[0]:.3f}:{p[1]:.1f}" for p in pk), f_water_hz=fw))
    O = pd.DataFrame(out)
    O["tS_hv_s"] = 1.0 / (4.0 * O.f0_med_hz)
    O["tS_hv_lo_s"] = 1.0 / (4.0 * O.f0_q75_hz)
    O["tS_hv_hi_s"] = 1.0 / (4.0 * O.f0_q25_hz)
    O.to_csv(os.path.join(a.out, "hv_stations.csv"), index=False, float_format="%.4f")
    print(O.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["avail", "run", "pick"])
    ap.add_argument("--stations-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--days-nv", type=int, default=0, help="days for long-running cabled stations (NV, OO)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--inventory", default=sc.INV_FULL)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"avail": cmd_avail, "run": cmd_run, "pick": cmd_pick}[a.cmd](a)


if __name__ == "__main__":
    main()
