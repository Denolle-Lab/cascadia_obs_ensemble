"""P1 (track P, D-B174): Ps-P converted-wave delay at the sediment base under each OBS, from receiver-function
stacks over local events (production catalog v6.3, PRIVATE) and teleseismic P (USGS, public).

Ps-P = integral over the sediment of (1/Vs - 1/Vp) along the near-vertical ray: it is a relative time on one
record, so it does not depend on the station clock or on the event location (only the back-azimuth and the P
window come from the catalog).

Commands (each resumable):
  select : local events per station from catalog v6.3: within --dmax km, M >= --mmin, inside the station's data
           days, not flagged non-earthquake; P and S times predicted at the v6.3 hypocentre from the production
           v0.5.2 NonLinLoc grids plus the production station terms (the picked P is used where it exists);
           ranked by M - 2 log10(dist) (a proxy for amplitude), top --nmax with S-P >= 7 s (so the window holds
           up to 6 s of P coda before S).  Teleseisms: events_tele.csv (p02_events.py tele), M >= --mtele.
           -> <out>/rf/<STA>/events_{local,tele}.csv
  fetch  : one window per event (local tP-30..tP+60 s; tele tP-60..tP+120 s), all three components at 25 Hz in
           counts / sensitivity (m/s), from the pnwstore day files (both days when the window crosses midnight).
           -> <out>/rf/<STA>/win_{local,tele}.npz ; per-event status in win_{kind}_log.csv
  rf     : band-pass, SNR, horizontal orientation (P-window polarisation against the back-azimuth: axial mean over
           events, both channel handedness tested), rotation to radial/transverse, water-level deconvolution by
           the vertical (Gaussian a), stacks and a bootstrap over events; also the orientation-free stack of the
           horizontal RF envelope. -> <out>/rf/<STA>/rf_{kind}.npz, <out>/psp_{kind}.csv

Usage: python p03_psp.py {select,fetch,rf} --stations-csv <p00_stations.csv> --out <dir> [--kind local|tele]
"""
import argparse
import json
import os
import sys
import time
import traceback
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sed_common as sc  # noqa: E402

CAT = "/wd4/mdenolle_v63_v052/run/catalog/catalog_b4_v6.3.csv"
WIN = {"local": (-30.0, 60.0), "tele": (-60.0, 120.0)}
PAR = {"local": dict(band=(0.5, 5.0), a=4.0, pre=5.0, post_max=25.0, snr=3.0, pol=(-0.3, 4.0),
                     sig=(-0.5, 3.0), noise=(-15.0, -2.0)),
       "tele": dict(band=(0.05, 2.0), a=2.0, pre=10.0, post_max=40.0, snr=2.5, pol=(-2.0, 6.0),
                    sig=(-2.0, 8.0), noise=(-40.0, -5.0))}


# ------------------------------------------------------------------ select
def cmd_select(a):
    from obspy.geodetics import gps2dist_azimuth
    S = pd.read_csv(a.stations_csv)
    C = pd.read_csv(CAT, usecols=["ID", "time", "lat", "lon", "depth", "M", "review_not_earthquake"])
    L = pd.read_csv(os.path.join(a.out, "events_local.csv"))
    summ = []
    for s in S.itertuples():
        od = sc.ensure_dir(os.path.join(a.out, "rf", s.sta))
        av = pd.read_csv(os.path.join(a.out, "availability", f"{s.sta}.csv"))
        days = set(av[av.band.fillna("") != ""].day)
        n_nohypo = int((C.M >= a.mmin).sum() - ((C.M >= a.mmin) & C.lat.notna() & C.time.notna()).sum())
        c = C[(C.M >= a.mmin) & C.lat.notna() & C.time.notna()].copy()   # tier U events have no hypocentre
        c = c[c.time.str[:10].isin(days)]
        ne = c.review_not_earthquake.astype(str).str.lower().isin(["true", "1"])
        c = c[~ne]
        dlat = np.abs(c.lat - s.lat) * 111.0
        c = c[dlat <= a.dmax]
        dd = [gps2dist_azimuth(s.lat, s.lon, r.lat, r.lon) for r in c.itertuples()]
        c["dist_km"] = [x[0] / 1000.0 for x in dd]
        c["baz_deg"] = [x[1] for x in dd]
        c = c[c.dist_km <= a.dmax]
        n_in = len(c)
        n_grid = n_smp = n_in
        if n_in:
            gP, gS = sc.TimeGrid(s.sta, "P"), sc.TimeGrid(s.sta, "S")
            ttp, tts = gP(c.lat.values, c.lon.values, c.depth.values), gS(c.lat.values, c.lon.values, c.depth.values)
            tP0 = np.array([np.datetime64(t.rstrip("Z")) for t in c.time]).astype("datetime64[us]")
            termP = 0.0 if not np.isfinite(s.term_P_s) else s.term_P_s
            termS = 0.0 if not np.isfinite(s.term_S_s) else s.term_S_s
            c["tP_pred"] = [str(t + np.timedelta64(int(round((x + termP) * 1e6)), "us")) if np.isfinite(x) else ""
                            for t, x in zip(tP0, ttp)]
            c["SmP_pred_s"] = (tts + termS) - (ttp + termP)
            l = L[L.station == s.sta].set_index("event_ID")
            c["tP_pick"] = c.ID.map(l.t_P) if "t_P" in l else np.nan
            c["tS_pick"] = c.ID.map(l.t_S) if "t_S" in l else np.nan
            c["t_P"] = c.tP_pick.where(c.tP_pick.notna(), c.tP_pred).astype(str).str.rstrip("Z")
            c = c[(c.t_P != "") & (c.t_P != "nan") & np.isfinite(c.SmP_pred_s)]
            n_grid = len(c)                       # events outside the per-station time grid have no prediction
            c = c[c.SmP_pred_s >= a.smp_min]
            n_smp = len(c)
            c["rank"] = c.M - 2.0 * np.log10(np.maximum(c.dist_km, 5.0))
            c = c.sort_values("rank", ascending=False).head(a.nmax)
        c = c.rename(columns={"ID": "ev_id"})
        c.to_csv(os.path.join(od, a.sel_name), index=False)
        T = pd.read_csv(os.path.join(a.out, "events_tele.csv"))
        t = T[(T.station == s.sta) & (T.M >= a.mtele)].copy()
        t = t[t.time.str[:10].isin(days) | t.t_P.str[:10].isin(days)]
        t["t_P"] = t.t_P.str.rstrip("Z")
        t.to_csv(os.path.join(od, "events_tele.csv"), index=False)
        summ.append(dict(sta=s.sta, catalog_M_ge_min_without_hypocentre=n_nohypo, local_candidates=n_in, local_with_grid_time=n_grid, local_SmP_ge_7s=n_smp, local_selected=len(c),
                         local_with_P_pick=int(c.tP_pick.notna().sum()) if len(c) else 0,
                         local_M_min=c.M.min() if len(c) else np.nan, tele_selected=len(t)))
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(a.out, "rf_select_summary.csv" if a.sel_name == "events_local.csv"
                             else f"rf_select_summary_{os.path.splitext(a.sel_name)[0]}.csv"), index=False)
    print(summ.to_string(index=False))


# ------------------------------------------------------------------ fetch
def fetch_windows(client, inv, s, E, w0, w1, av):
    """Windows [t_ref + w0, t_ref + w1] (E.t_ref: UTCDateTime) of Z, 1, 2 at sc.FS in m/s (counts / sensitivity),
    for station row s; av = availability table indexed by day. Returns (array n_ok x 3 x n, kept index, log)."""
    from obspy import Stream, UTCDateTime
    n = int(round((w1 - w0) * sc.FS))
    data, keep, log = [], [], []
    # Events in time order with a rolling cache of at most the days the current window touches (P2: reading every
    # day first held up to 40 GB per process at the cabled 200 Hz OBS).
    cache, tried = {}, set()
    for i in sorted(E.index, key=lambda j: E.at[j, "t_ref"]):
        r = E.loc[i]
        t0, t1 = r.t_ref + w0, r.t_ref + w1
        need = {str(t0.date), str(t1.date)}
        for d in [d for d in cache if d < min(need)]:
            del cache[d]
        for d in sorted(need - tried):
            tried.add(d)
            if d not in av.index or not isinstance(av.loc[d, "band"], str):
                continue
            try:
                cache[d] = sc.read_day(client, s.network, s.station, av.loc[d, "band"], UTCDateTime(d))
            except Exception as e:
                log.append(dict(day=d, status="read_error:" + str(e)[:80]))
        st = Stream()
        for d in {str(t0.date), str(t1.date)}:
            if d in cache:
                st += cache[d].slice(t0 - 5, t1 + 5).copy()
        status, arr = "ok", None
        comps = {}
        for tr in st:
            c = sc.comp_of(tr.stats.channel)
            if c:
                comps.setdefault(c, Stream()).append(tr)
        if set(comps) != {"Z", "1", "2"}:
            status = "missing:" + "".join(sorted(comps))
        else:
            arr = np.zeros((3, n))
            for k, c in enumerate(("Z", "1", "2")):
                x = comps[c]
                try:
                    x = x.merge(method=1, fill_value=None)
                except Exception:
                    status = "merge_fail"
                    break
                tr = x[0]
                if np.ma.is_masked(tr.data) or tr.stats.starttime > t0 + 0.01 or tr.stats.endtime < t1 - 0.01:
                    status = "gap"
                    break
                try:
                    sens = inv.get_response(tr.id, r.t_ref).instrument_sensitivity.value
                except Exception:
                    status = "no_response"
                    break
                tr.detrend("demean")
                tr = sc.to_fs(tr)
                i0 = int(round((t0 - tr.stats.starttime) * sc.FS))
                seg = tr.data[i0:i0 + n]
                if len(seg) != n:
                    status = "short"
                    break
                arr[k] = seg / sens
        log.append(dict(ev_id=r.ev_id, status=status))
        if status == "ok":
            data.append(arr)
            keep.append(i)
    n_read = len([d for d in tried if d in av.index and isinstance(av.loc[d, "band"], str)])
    return np.array(data), keep, pd.DataFrame(log), n_read


def cmd_fetch(a):
    import logging
    from obspy import UTCDateTime, read_inventory
    from pnwstore.mseed import WaveformClient
    logging.getLogger("pnwstore").setLevel(logging.WARNING)
    S = pd.read_csv(a.stations_csv)
    if a.only:
        S = S[S.sta.isin(a.only.split(","))]
    inv = read_inventory(a.inventory)
    client = WaveformClient()
    w0, w1 = WIN[a.kind]
    for s in S.itertuples():
        od = os.path.join(a.out, "rf", s.sta)
        outf = os.path.join(od, a.win_name or f"win_{a.kind}.npz")
        if os.path.exists(outf) and not a.force:
            continue
        E = pd.read_csv(os.path.join(od, a.sel_name if a.kind == "local" else f"events_{a.kind}.csv"))
        if a.exclude_npz:                       # incremental: skip events whose windows exist in another file
            ex = os.path.join(od, a.exclude_npz)
            if os.path.exists(ex):
                have = set(np.load(ex, allow_pickle=True)["ev_id"].astype(str))
                E = E[~E.ev_id.astype(str).isin(have)]
        if not len(E) or "t_P" not in E:        # no selected event (P2: an OBS without candidates crashed a group)
            np.savez_compressed(outf, data=np.zeros((0, 3, int(round((w1 - w0) * sc.FS)))), ev_id=np.array([], "U40"),
                                baz=np.array([]), dist=np.array([]), M=np.array([]), t_P=np.array([], "U40"),
                                smp=np.array([]), ids=np.array([f"{s.network}.{s.station}"]), w0=w0, fs=sc.FS)
            pd.DataFrame(columns=["ev_id", "status"]).to_csv(
                os.path.join(od, os.path.splitext(a.win_name or f"win_{a.kind}.npz")[0] + "_log.csv"), index=False)
            print(json.dumps({"sta": s.sta, "kind": a.kind, "events": 0, "ok": 0, "days": 0, "status": {}, "s": 0.0}),
                  flush=True)
            continue
        av = pd.read_csv(os.path.join(a.out, "availability", f"{s.sta}.csv")).set_index("day")
        E["t_ref"] = [UTCDateTime(t) for t in E.t_P]
        t_start = time.time()
        data, keep, lg, ndays = fetch_windows(client, inv, s, E, w0, w1, av)
        K = E.loc[keep]
        np.savez_compressed(outf, data=data, ev_id=np.array(K.ev_id.astype(str).tolist(), dtype="U40"),
                            baz=K.baz_deg.values, dist=(K.dist_km.values if "dist_km" in K else K.dist_deg.values),
                            M=K.M.values, t_P=np.array(K.t_P.astype(str).tolist(), dtype="U40"),
                            smp=(K.SmP_pred_s.values if "SmP_pred_s" in K else np.full(len(K), 99.0)),
                            ids=np.array([f"{s.network}.{s.station}"]), w0=w0, fs=sc.FS)
        lg.to_csv(os.path.join(od, os.path.splitext(a.win_name or f"win_{a.kind}.npz")[0] + "_log.csv"), index=False)
        print(json.dumps({"sta": s.sta, "kind": a.kind, "events": len(E), "ok": len(keep), "days": ndays,
                          "status": lg.status.value_counts().to_dict() if len(lg) else {},
                          "s": round(time.time() - t_start, 1)}), flush=True)


# ------------------------------------------------------------------ rf
def bandpass(x, fs, f1, f2):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [f1, f2], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def deconv(num, den, fs, a, wl=0.01, nfft=None):
    """Water-level deconvolution num / den with Gaussian low-pass exp(-w^2 / (4 a^2)); lags start at index 0."""
    n = nfft or 2 ** int(np.ceil(np.log2(2 * len(den))))
    N, D = np.fft.rfft(num, n), np.fft.rfft(den, n)
    w = 2 * np.pi * np.fft.rfftfreq(n, 1.0 / fs)
    G = np.exp(-w ** 2 / (4 * a ** 2))
    dd = (D * np.conj(D)).real
    dd = np.maximum(dd, wl * dd.max())
    rf = np.fft.irfft(N * np.conj(D) / dd * G, n)
    norm = np.fft.irfft(D * np.conj(D) / dd * G, n)[0]
    return rf / norm


def orientation(H1, H2, Z, baz, i0, i1):
    """Per event: P-window horizontal principal angle phi (rad, from H1 toward H2) and linearity."""
    phis, lins = [], []
    for k in range(len(baz)):
        h1, h2 = H1[k, i0:i1], H2[k, i0:i1]
        C = np.cov(np.vstack([h1, h2]))
        ev, V = np.linalg.eigh(C)
        v = V[:, 1]
        phis.append(np.arctan2(v[1], v[0]))
        lins.append(1 - ev[0] / ev[1] if ev[1] > 0 else 0.0)
    return np.array(phis), np.array(lins)


def axial_mean(ang, w):
    z = np.sum(w * np.exp(2j * ang)) / np.sum(w)
    return (np.angle(z) / 2) % np.pi, np.abs(z)


def peak_lag(t, y, tmin=0.25, tmax=6.0):
    from scipy.signal import find_peaks
    m = (t >= tmin) & (t <= tmax)
    ay = np.abs(y[m])
    idx, _ = find_peaks(ay)
    if len(idx) == 0:
        return np.nan, np.nan
    j = idx[np.argmax(ay[idx])]
    # parabolic refinement
    if 0 < j < len(ay) - 1:
        y0, y1, y2 = ay[j - 1], ay[j], ay[j + 1]
        dj = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
    else:
        dj = 0.0
    tt = t[m]
    return float(tt[j] + dj * (tt[1] - tt[0])), float(y[m][j])


def cmd_rf(a):
    S = pd.read_csv(a.stations_csv)
    p = dict(PAR[a.kind])
    if a.band:
        p["band"] = tuple(float(v) for v in a.band.split(","))
    if a.gauss:
        p["a"] = a.gauss
    tag = f"{a.kind}_{a.tag}" if a.tag else a.kind
    rows = []
    for s in S.itertuples():
        # bootstrap seed per station, so a station's interval does not depend on which stations are in the run
        rng = np.random.default_rng([20261208, zlib.crc32(s.sta.encode())])
        od = os.path.join(a.out, "rf", s.sta)
        f = os.path.join(od, f"win_{a.kind}.npz")
        row = dict(sta=s.sta, kind=a.kind, tag=tag, band=f"{p['band'][0]}-{p['band'][1]}", gauss_a=p["a"],
                   n_windows=0, n_snr=0)
        if not os.path.exists(f):
            row["status"] = "no_windows"
            rows.append(row)
            continue
        z = np.load(f, allow_pickle=True)   # our own files (older ones hold object string arrays)
        D = z["data"]
        row["n_windows"] = len(D)
        if len(D) == 0:
            row["status"] = "no_windows"
            rows.append(row)
            continue
        fs, w0 = float(z["fs"]), float(z["w0"])
        X = bandpass(D - D.mean(-1, keepdims=True), fs, *p["band"])
        t = w0 + np.arange(X.shape[-1]) / fs
        ip = int(round(-w0 * fs))

        def rms(x, a0, a1):
            return np.sqrt(np.mean(x[..., int(ip + a0 * fs):int(ip + a1 * fs)] ** 2, axis=-1))
        (s0, s1), (n0, n1) = p["sig"], p["noise"]
        snrZ = rms(X[:, 0], s0, s1) / rms(X[:, 0], n0, n1)
        snrH = np.sqrt(rms(X[:, 1], s0, s1 + 1.0) ** 2 + rms(X[:, 2], s0, s1 + 1.0) ** 2) / \
            np.sqrt(rms(X[:, 1], n0, n1) ** 2 + rms(X[:, 2], n0, n1) ** 2)
        good = (snrZ >= p["snr"]) & (snrH >= 2.0)
        row["n_snr"] = int(good.sum())
        if good.sum() < 3:
            row["status"] = "few_snr"
            rows.append(row)
            continue
        X, baz, smp = X[good], np.radians(z["baz"][good]), z["smp"][good]
        ev_ids = z["ev_id"][good]
        # orientation: axial mean of A over events, both handedness
        i0, i1 = int(ip + p["pol"][0] * fs), int(ip + p["pol"][1] * fs)
        phi, lin = orientation(X[:, 1], X[:, 2], X[:, 0], baz, i0, i1)
        az_motion = baz + np.pi
        best = None
        for hand in (+1, -1):
            A = az_motion - hand * phi
            Am, R = axial_mean(A, lin)
            if best is None or R > best[2]:
                best = (hand, Am, R)
        hand, Am, Rax = best
        # 180 deg ambiguity: zero-lag correlation of Z and radial in the first 0.5 s of P, summed over events
        sgn = []
        for Atry in (Am, Am + np.pi):
            ang = (az_motion - Atry)[:, None]
            rad = X[:, 1] * np.cos(ang) + hand * X[:, 2] * np.sin(ang)
            c = np.sum(X[:, 0, ip:ip + int(0.5 * fs)] * rad[:, ip:ip + int(0.5 * fs)], axis=-1)
            sgn.append(np.sum(np.sign(c)))
        A_est = Am if sgn[0] >= sgn[1] else Am + np.pi
        ang = (az_motion - A_est)[:, None]
        Rc = X[:, 1] * np.cos(ang) + hand * X[:, 2] * np.sin(ang)
        Tc = -X[:, 1] * np.sin(ang) + hand * X[:, 2] * np.cos(ang)
        # receiver functions
        pre = p["pre"]
        lag = np.arange(int(-pre * fs), int(p["post_max"] * fs)) / fs
        RF = {"R": [], "T": [], "H1": [], "H2": []}
        for k in range(len(X)):
            post = min(p["post_max"], smp[k] - 1.0) if a.kind == "local" else p["post_max"]
            j0, j1 = int(ip - pre * fs), int(ip + post * fs)
            tap = np.ones(j1 - j0)
            nt = int(1.0 * fs)
            tap[:nt] = 0.5 - 0.5 * np.cos(np.pi * np.arange(nt) / nt)
            tap[-nt:] = tap[:nt][::-1]
            zz = X[k, 0, j0:j1] * tap
            for key, comp in (("R", Rc[k]), ("T", Tc[k]), ("H1", X[k, 1]), ("H2", X[k, 2])):
                r = deconv(comp[j0:j1] * tap, zz, fs, p["a"])
                r = np.roll(r, int(pre * fs))[:len(lag)]
                if len(r) < len(lag):
                    r = np.pad(r, (0, len(lag) - len(r)))
                # mask lags beyond this event's window
                r[lag > post] = 0.0
                RF[key].append(r)
        RF = {k: np.array(v) for k, v in RF.items()}
        Henv = np.sqrt(RF["H1"] ** 2 + RF["H2"] ** 2)
        stackR = RF["R"].mean(0)
        stackE = Henv.mean(0)
        tR, aR = peak_lag(lag, stackR)
        tE, aE = peak_lag(lag, stackE)
        bt_R, bt_E = [], []
        n = len(RF["R"])
        for _ in range(1000):
            ii = rng.integers(0, n, n)
            bt_R.append(peak_lag(lag, RF["R"][ii].mean(0))[0])
            bt_E.append(peak_lag(lag, Henv[ii].mean(0))[0])
        bt_R, bt_E = np.array(bt_R), np.array(bt_E)
        ev_lag = np.array([peak_lag(lag, r)[0] for r in RF["R"]])
        # NV and other oriented stations: inventory azimuth of channel 1 for comparison
        np.savez_compressed(os.path.join(od, f"rf_{tag}.npz"), lag=lag, R=RF["R"], T=RF["T"], Henv=Henv,
                            baz=np.degrees(baz), ev_id=ev_ids, snrZ=snrZ[good], phi=phi, lin=lin,
                            A_est=np.degrees(A_est) % 360, hand=hand)
        row.update(dict(status="ok", orient_A1_deg=np.degrees(A_est) % 360, orient_hand=hand,
                        orient_R=Rax, lin_med=float(np.median(lin)),
                        psp_R_s=tR, psp_R_amp=aR, psp_R_p2_5=np.nanpercentile(bt_R, 2.5),
                        psp_R_p16=np.nanpercentile(bt_R, 16), psp_R_p84=np.nanpercentile(bt_R, 84),
                        psp_R_p97_5=np.nanpercentile(bt_R, 97.5),
                        psp_env_s=tE, psp_env_p16=np.nanpercentile(bt_E, 16), psp_env_p84=np.nanpercentile(bt_E, 84),
                        psp_ev_median_s=float(np.nanmedian(ev_lag)),
                        psp_ev_iqr_s=float(np.nanpercentile(ev_lag, 75) - np.nanpercentile(ev_lag, 25)),
                        T_over_R=float(np.sqrt(np.mean(RF["T"].mean(0) ** 2) / np.mean(stackR ** 2)))))
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"psp_{tag}.csv"), index=False, float_format="%.4f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "fetch", "rf"])
    ap.add_argument("--stations-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", default="local", choices=["local", "tele"])
    ap.add_argument("--dmax", type=float, default=200.0)
    ap.add_argument("--mmin", type=float, default=2.0)
    ap.add_argument("--nmax", type=int, default=150)
    ap.add_argument("--mtele", type=float, default=6.3)
    ap.add_argument("--inventory", default=sc.INV_FULL)
    ap.add_argument("--only", default="")
    ap.add_argument("--band", default="", help="rf: band-pass f1,f2 (Hz); default PAR[kind]")
    ap.add_argument("--gauss", type=float, default=0.0, help="rf: Gaussian a; default PAR[kind]")
    ap.add_argument("--tag", default="", help="rf: output tag")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smp-min", type=float, default=7.0, help="select: minimum predicted S-P (s)")
    ap.add_argument("--sel-name", default="events_local.csv", help="select/fetch: per-station local event file")
    ap.add_argument("--win-name", default="", help="fetch: output window file (default win_<kind>.npz)")
    ap.add_argument("--exclude-npz", default="", help="fetch: skip events already in this window file")
    a = ap.parse_args()
    {"select": cmd_select, "fetch": cmd_fetch, "rf": cmd_rf}[a.cmd](a)


if __name__ == "__main__":
    main()
