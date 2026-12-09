"""P2 (track P, plan EL-110): polarity-aware Ps-P from local-event receiver functions in two processing arms and two
bands, with a water-echo rule. Written after the VP1 verifiers (A: EL-113, B: EL-114) refuted parts of the P1 picks.
PRIVATE run folder only (event list from the unpublished v6.3 association).

Arms (both on the same fetched windows, p03_psp.py fetch; same SNR selection as p03: vertical SNR >= 3 and
horizontal SNR >= 2 in the band):
- S ("chain"): the P1 chain. Station-wide horizontal orientation (axial mean of the P-window polarisation against the
  back-azimuth, both handedness, 180 deg resolved by the Z-radial sign), water-level deconvolution (0.01).
- E ("independent"): per-event rotation to the event's own P motion (principal horizontal direction in -0.2..1.5 s,
  sign so that the first 0.5 s of P has positive Z-radial correlation; no catalog back-azimuth, no station
  orientation) and iterative time-domain deconvolution (Ligorria & Ammon 1999 style, Gaussian a of the band, at most
  200 spikes, stop when the misfit improves by < 0.1 %).
Bands: mid 1-8 Hz (Gaussian a 6) and hi 2-10 Hz (a 10).

Per arm and band (stack = mean radial RF):
- lag_s, amp: the largest POSITIVE local maximum of the stack in 0.25-6 s that the water-echo rule does not explain
  (a Ps conversion under a slow layer is positive; VP1-B V1);
- dom_lag_s, dom_amp: the largest |stack| peak in 0.25-6 s with its sign (reported, not used);
- p16_s, p84_s: bootstrap over events (1000, seed [20261208, crc32(sta), band, arm]) of the positive-peak lag;
- ev_frac_within: fraction of events whose own largest positive peak (same rule) lies within 0.15 s of lag_s;
  ev_iqr_s of those per-event lags (VP1-A);
- second_rel, second_lag_s: largest other positive peak more than 0.3 s from lag_s, over amp;
- amp_over_preP: amp over the rms of the stack in -4.5..-0.5 s (VP1-B "no lobe above 2-4 times the pre-P noise").
Water-echo rule (VP1-B V4): tau_w = 2 h / 1.5 km/s with h the inventory water depth (--water-csv). At an OBS with
tau_w < 0.4 s, a positive peak within 0.06 s of any m * tau_w (m >= 1) is "echo-explained" and not used. This is a
timing-only rule (no amplitude model): it rejects more than a full water-layer synthetic would.

Band-arm validity: n >= 5, a positive peak, per-event agreement >= 0.5, second_rel < 0.7, bootstrap 16-84 % width
<= 1.0 s, amp_over_preP >= 2.
Station rule (psp_flag): needs (i) arm S valid in both bands with the two lags within 0.1 s (same positive peak in
two bands; VP1-B V2) and (ii) arm E valid in at least one band and within 0.1 s of arm S there (independent arm;
VP1-B V3/V7). The value is arm S in the band with more events (hi on a tie). A: that band has n >= 10 and bootstrap
width <= 0.3 s; B: otherwise; C: (i) or (ii) fails (psp_flag_reason); none: no windows. Calibration (p13) also needs
n >= 10.
second arrival: psp_2nd_rel (arm S, chosen band) >= 0.5 -> psp_two_arrivals (forearc: no single tS).

Usage: python p15_rf_arms.py --stations-csv <csv> --out <dir> --dest <psp_arms.csv>
       [--win-files win_local.npz,win_local_r.npz] [--sel-name events_local_r.csv] [--water-csv water.csv]
"""
import argparse
import json
import os
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p03_psp import PAR, axial_mean, bandpass, deconv, orientation  # noqa: E402

BANDS = {"mid": ((1.0, 8.0), 6.0), "hi": ((2.0, 10.0), 10.0)}
TMIN, TMAX, TOL_EV, EXCL, ECHO_TOL, TAU_MAX = 0.25, 6.0, 0.15, 0.3, 0.06, 0.4
PRE, POST_MAX = 5.0, 25.0


def gauss_filter(x, fs, a, n):
    w = 2 * np.pi * np.fft.rfftfreq(n, 1.0 / fs)
    return np.fft.irfft(np.fft.rfft(x, n) * np.exp(-w ** 2 / (4 * a ** 2)), n)[:len(x)]


def itdecon(num, den, fs, a, nit=200, tol=1e-3, pre=PRE):
    """Iterative time-domain deconvolution; returns an RF on lags -pre.. (index 0 = lag -pre)."""
    n = len(den)
    nfft = 2 ** int(np.ceil(np.log2(2 * n)))
    zf = gauss_filter(den, fs, a, nfft)
    rf_ = gauss_filter(num, fs, a, nfft)
    Zf = np.fft.rfft(zf, nfft)
    pz = float(np.sum(zf ** 2))
    if pz <= 0:
        return np.zeros(n)
    resid = rf_.copy()
    spikes = np.zeros(nfft)
    p0 = float(np.sum(rf_ ** 2))
    prev = 1.0
    ipre = int(round(pre * fs))
    for _ in range(nit):
        cc = np.fft.irfft(np.fft.rfft(resid, nfft) * np.conj(Zf), nfft)   # cc[k] = sum resid[t+k] z[t]
        # allowed lags -pre..n: negative lags sit at the end of the circular result
        cand = np.concatenate([cc[nfft - ipre:], cc[:n]])
        k = int(np.argmax(np.abs(cand)))
        lagk = k - ipre
        spikes[lagk % nfft] += cand[k] / pz
        pred = np.fft.irfft(np.fft.rfft(spikes, nfft) * Zf, nfft)[:n]
        resid = rf_ - pred
        mis = float(np.sum(resid ** 2)) / p0 if p0 > 0 else 0.0
        if prev - mis < tol:
            break
        prev = mis
    out = gauss_filter(spikes, fs, a, nfft)          # Gaussian-shaped spikes, unit-area normalisation below
    norm = gauss_filter(np.r_[1.0, np.zeros(nfft - 1)], fs, a, nfft)[0]
    out = out / norm if norm else out
    return np.roll(out, ipre)[:n]


def pos_peaks(t, y, tau_w):
    """Positive local maxima in TMIN..TMAX not explained by the water echo train: (lags, amps), sorted by amp."""
    from scipy.signal import find_peaks
    m = (t >= TMIN) & (t <= TMAX)
    tt, yy = t[m], y[m]
    idx, _ = find_peaks(yy)
    idx = [i for i in idx if yy[i] > 0]
    if np.isfinite(tau_w) and tau_w < TAU_MAX:
        idx = [i for i in idx if np.min(np.abs(tt[i] - tau_w * np.arange(1, int(TMAX / tau_w) + 2))) > ECHO_TOL]
    idx = sorted(idx, key=lambda i: -yy[i])
    return np.array([tt[i] for i in idx]), np.array([yy[i] for i in idx])


def dom_peak(t, y):
    m = (t >= TMIN) & (t <= TMAX)
    j = int(np.argmax(np.abs(y[m])))
    return float(t[m][j]), float(y[m][j])


def summarise(lag, RF, tau_w, rng):
    """Positive-peak pick and its checks for one arm-band (RF: n x lag)."""
    o = dict(n=int(len(RF)))
    if len(RF) < 3:
        return o
    st = RF.mean(0)
    L, A = pos_peaks(lag, st, tau_w)
    o["dom_lag_s"], o["dom_amp"] = dom_peak(lag, st)
    pre = st[(lag >= -4.5) & (lag <= -0.5)]
    o["preP_rms"] = float(np.sqrt(np.mean(pre ** 2))) if len(pre) else np.nan
    if not len(L):
        o["status"] = "no positive peak (or all echo-explained)"
        return o
    t0, a0 = float(L[0]), float(A[0])
    oth = [(l_, a_) for l_, a_ in zip(L[1:], A[1:]) if abs(l_ - t0) > EXCL]
    bt = []
    n = len(RF)
    for _ in range(1000):
        Lb, _ = pos_peaks(lag, RF[rng.integers(0, n, n)].mean(0), tau_w)
        bt.append(Lb[0] if len(Lb) else np.nan)
    bt = np.array(bt)
    ev = []
    for r in RF:
        Le, _ = pos_peaks(lag, r, tau_w)
        ev.append(Le[0] if len(Le) else np.nan)
    ev = np.array(ev)
    evf = ev[np.isfinite(ev)]
    o.update(status="ok", lag_s=t0, amp=a0, amp_over_preP=a0 / o["preP_rms"] if o["preP_rms"] > 0 else np.nan,
             p16_s=float(np.nanpercentile(bt, 16)), p84_s=float(np.nanpercentile(bt, 84)),
             boot_nan=float(np.mean(~np.isfinite(bt))),
             ev_frac_within=float(np.mean(np.abs(ev - t0) <= TOL_EV)) if len(ev) else np.nan,
             ev_median_s=float(np.median(evf)) if len(evf) else np.nan,
             ev_iqr_s=float(np.subtract(*np.percentile(evf, [75, 25]))) if len(evf) else np.nan,
             second_lag_s=float(oth[0][0]) if oth else np.nan,
             second_rel=float(oth[0][1] / a0) if oth else 0.0)
    return o


def valid(o):
    why = []
    if o.get("n", 0) < 5:
        why.append("n<5")
    if o.get("status") != "ok":
        why.append(o.get("status", "few events"))
        return False, why
    if not o["ev_frac_within"] >= 0.5:
        why.append("events<50%within0.15s")
    if not o["second_rel"] < 0.7:
        why.append("competing-peak>=0.7")
    if not (o["p84_s"] - o["p16_s"]) <= 1.0:
        why.append("bootstrap>1s")
    if not o["amp_over_preP"] >= 2.0:
        why.append("amp<2xpreP")
    return not why, why


def station_rfs(z, keep_ids, band, a):
    """Radial RFs of both arms for one band: (lag, RF_S, RF_E, n_snr)."""
    D, ev = z["data"], z["ev_id"].astype(str)
    sel = np.isin(ev, keep_ids) if keep_ids is not None else np.ones(len(ev), bool)
    D, baz, smp = D[sel], np.radians(z["baz"][sel]), z["smp"][sel]
    fs, w0 = float(z["fs"]), float(z["w0"])
    p = PAR["local"]
    X = bandpass(D - D.mean(-1, keepdims=True), fs, *band)
    ip = int(round(-w0 * fs))

    def rms(x, a0, a1):
        return np.sqrt(np.mean(x[..., int(ip + a0 * fs):int(ip + a1 * fs)] ** 2, axis=-1))
    (s0, s1), (n0, n1) = p["sig"], p["noise"]
    snrZ = rms(X[:, 0], s0, s1) / rms(X[:, 0], n0, n1)
    snrH = np.sqrt(rms(X[:, 1], s0, s1 + 1.0) ** 2 + rms(X[:, 2], s0, s1 + 1.0) ** 2) / \
        np.sqrt(rms(X[:, 1], n0, n1) ** 2 + rms(X[:, 2], n0, n1) ** 2)
    good = (snrZ >= p["snr"]) & (snrH >= 2.0)
    lag = np.arange(int(-PRE * fs), int(POST_MAX * fs)) / fs
    if good.sum() < 3:
        return lag, np.zeros((0, len(lag))), np.zeros((0, len(lag))), int(good.sum())
    X, baz, smp = X[good], baz[good], smp[good]
    # arm S orientation (as p03)
    i0, i1 = int(ip + p["pol"][0] * fs), int(ip + p["pol"][1] * fs)
    phi, lin = orientation(X[:, 1], X[:, 2], X[:, 0], baz, i0, i1)
    az_motion = baz + np.pi
    best = None
    for hand in (+1, -1):
        Am, R = axial_mean(az_motion - hand * phi, lin)
        if best is None or R > best[2]:
            best = (hand, Am, R)
    hand, Am, _ = best
    sgn = []
    for Atry in (Am, Am + np.pi):
        ang = (az_motion - Atry)[:, None]
        rad = X[:, 1] * np.cos(ang) + hand * X[:, 2] * np.sin(ang)
        sgn.append(np.sum(np.sign(np.sum(X[:, 0, ip:ip + int(0.5 * fs)] * rad[:, ip:ip + int(0.5 * fs)], axis=-1))))
    A_est = Am if sgn[0] >= sgn[1] else Am + np.pi
    ang = (az_motion - A_est)[:, None]
    RcS = X[:, 1] * np.cos(ang) + hand * X[:, 2] * np.sin(ang)
    # arm E: per-event P-motion direction
    j0, j1 = int(ip - 0.2 * fs), int(ip + 1.5 * fs)
    RcE = np.zeros_like(RcS)
    for k in range(len(X)):
        h1, h2 = X[k, 1, j0:j1], X[k, 2, j0:j1]
        ev_, V = np.linalg.eigh(np.cov(np.vstack([h1, h2])))
        v = V[:, 1]
        r = X[k, 1] * v[0] + X[k, 2] * v[1]
        if np.sum(X[k, 0, ip:ip + int(0.5 * fs)] * r[ip:ip + int(0.5 * fs)]) < 0:
            r = -r
        RcE[k] = r
    RFS, RFE = [], []
    for k in range(len(X)):
        post = min(POST_MAX, smp[k] - 1.0)
        a0, a1 = int(ip - PRE * fs), int(ip + post * fs)
        tap = np.ones(a1 - a0)
        nt = int(1.0 * fs)
        tap[:nt] = 0.5 - 0.5 * np.cos(np.pi * np.arange(nt) / nt)
        tap[-nt:] = tap[:nt][::-1]
        zz = X[k, 0, a0:a1] * tap
        rS = np.roll(deconv(RcS[k, a0:a1] * tap, zz, fs, a), int(PRE * fs))[:len(lag)]
        rE = itdecon(RcE[k, a0:a1] * tap, zz, fs, a)[:len(lag)]
        for r_, L_ in ((rS, RFS), (rE, RFE)):
            if len(r_) < len(lag):
                r_ = np.pad(r_, (0, len(lag) - len(r_)))
            r_ = r_.copy()
            r_[lag > post] = 0.0
            L_.append(r_)
    return lag, np.array(RFS), np.array(RFE), int(good.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--win-files", default="win_local.npz")
    ap.add_argument("--sel-name", default="", help="restrict to the events of this per-station file (rf/<STA>/)")
    ap.add_argument("--water-csv", default="", help="sta, water_inv_km (inventory water depth)")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    S = pd.read_csv(a.stations_csv)
    if a.only:
        S = S[S.sta.isin(a.only.split(","))]
    W = pd.read_csv(a.water_csv).set_index("sta") if a.water_csv else None
    rows = []
    for s in S.itertuples():
        od = os.path.join(a.out, "rf", s.sta)
        h = float(W.loc[s.sta, "water_inv_km"]) if (W is not None and s.sta in W.index) else np.nan
        tau_w = 2.0 * h / 1.5 if np.isfinite(h) else np.nan
        row = dict(sta=s.sta, water_inv_km=h, tau_w_s=tau_w, echo_rule=bool(np.isfinite(tau_w) and tau_w < TAU_MAX))
        parts = []
        for f in a.win_files.split(","):
            fp = os.path.join(od, f)
            if os.path.exists(fp):
                z = np.load(fp, allow_pickle=True)
                if len(z["data"]):
                    parts.append(z)
        if not parts:
            row.update(psp_flag="none", psp_flag_reason="no windows")
            rows.append(row)
            continue
        z = dict(data=np.concatenate([p["data"] for p in parts]), ev_id=np.concatenate([p["ev_id"].astype(str)
                                                                                         for p in parts]),
                 baz=np.concatenate([p["baz"] for p in parts]), smp=np.concatenate([p["smp"] for p in parts]),
                 fs=parts[0]["fs"], w0=parts[0]["w0"])
        _, first = np.unique(z["ev_id"], return_index=True)            # de-duplicate events across files
        first = np.sort(first)
        for k in ("data", "ev_id", "baz", "smp"):
            z[k] = z[k][first]
        keep = None
        if a.sel_name and os.path.exists(os.path.join(od, a.sel_name)):
            keep = pd.read_csv(os.path.join(od, a.sel_name)).ev_id.astype(str).values
        row["n_windows"] = int(len(z["ev_id"]) if keep is None else np.isin(z["ev_id"], keep).sum())
        res = {}
        stacks = {}
        for bi, (bn, (band, ga)) in enumerate(BANDS.items()):
            lag, RFS, RFE, nsnr = station_rfs(z, keep, band, ga)
            for ai, (an, RF) in enumerate((("S", RFS), ("E", RFE))):
                rng = np.random.default_rng([20261208, zlib.crc32(s.sta.encode()), bi, ai])
                o = summarise(lag, RF, tau_w, rng)
                ok, why = valid(o)
                o.update(valid=ok, why=";".join(why))
                res[(an, bn)] = o
                for k, v in o.items():
                    row[f"{an}_{bn}_{k}"] = v
                if len(RF):
                    stacks[f"{an}_{bn}"] = RF.mean(0)
        np.savez_compressed(os.path.join(od, "rf_arms_stacks.npz"), lag=lag, **stacks)
        # station rule
        sm, sh = res[("S", "mid")], res[("S", "hi")]
        why = []
        two_band = sm["valid"] and sh["valid"] and abs(sm["lag_s"] - sh["lag_s"]) <= 0.1
        if not two_band:
            why.append("arm S not the same positive peak in both bands" if (sm["valid"] and sh["valid"])
                       else f"arm S invalid ({'mid: ' + sm['why'] if not sm['valid'] else ''}"
                            f"{'; ' if not sm['valid'] and not sh['valid'] else ''}"
                            f"{'hi: ' + sh['why'] if not sh['valid'] else ''})")
        indep = [bn for bn in ("mid", "hi") if res[("E", bn)]["valid"] and res[("S", bn)].get("status") == "ok"
                 and abs(res[("E", bn)]["lag_s"] - res[("S", bn)]["lag_s"]) <= 0.1]
        if not indep:
            why.append("arm E does not reproduce arm S within 0.1 s in any band")
        row["arms_agree_bands"] = ",".join(indep)
        if sm.get("status") == "ok" or sh.get("status") == "ok":
            bn = "hi" if sh.get("n", 0) >= sm.get("n", 0) else "mid"
            if res[("S", bn)].get("status") != "ok":
                bn = "mid" if bn == "hi" else "hi"
            o = res[("S", bn)]
            row.update(psp_s=o["lag_s"], psp_p16_s=o["p16_s"], psp_p84_s=o["p84_s"], psp_n=o["n"],
                       psp_source=f"S_{bn}", psp_amp=o["amp"], psp_sign="+",
                       psp_dom_lag_s=o["dom_lag_s"], psp_dom_sign="+" if o["dom_amp"] > 0 else "-",
                       psp_ev_frac_within=o["ev_frac_within"], psp_ev_iqr_s=o["ev_iqr_s"],
                       psp_2nd_s=o["second_lag_s"], psp_2nd_rel=o["second_rel"],
                       psp_E_s=res[("E", bn)].get("lag_s", np.nan))
            if not why:
                w = o["p84_s"] - o["p16_s"]
                row["psp_flag"] = "A" if (o["n"] >= 10 and w <= 0.3) else "B"
                row["psp_flag_reason"] = ""
            else:
                row["psp_flag"] = "C"
                row["psp_flag_reason"] = " | ".join(why)
            row["psp_two_arrivals"] = bool(row["psp_flag"] in ("A", "B") and o["second_rel"] >= 0.5)
        else:
            row.update(psp_flag="C", psp_flag_reason=" | ".join(why) or "no positive peak")
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                          if k in ("sta", "n_windows", "tau_w_s", "psp_flag", "psp_s", "psp_source", "psp_E_s",
                                   "psp_flag_reason", "S_mid_lag_s", "S_hi_lag_s", "E_mid_lag_s", "E_hi_lag_s",
                                   "S_mid_n", "S_hi_n")}), flush=True)
    pd.DataFrame(rows).to_csv(a.dest, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
