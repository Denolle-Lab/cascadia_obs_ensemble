"""P2 (track P): per-event agreement and competing peaks of a radial receiver-function stack (rf/<STA>/rf_<tag>.npz
written by p03_psp.py rf). Added after verifier VP1-A (ledger EL-113) refuted a flag-A Ps-P (M01C) whose stack peak
had a tight bootstrap but whose events did not agree and whose stack had other peaks of similar size.

- ev_frac_within: fraction of events whose own radial peak lag (p03_psp.peak_lag on |R|, 0.25-6 s) lies within
  --tol (0.15 s) of the stack peak lag; ev_median, ev_q25, ev_q75 and ev_iqr of those per-event lags.
- second_lag_s, second_rel: the largest other local maximum of |stack| in 0.25-6 s that lies more than EXCL (0.3 s)
  from the main peak (so the side lobes of the same band-limited pulse are not counted), and its amplitude over the
  main peak's.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TOL, EXCL, TMIN, TMAX = 0.15, 0.3, 0.25, 6.0


def rf_quality(npz, tol=TOL, excl=EXCL):
    from scipy.signal import find_peaks
    from p03_psp import peak_lag
    out = dict(ev_n=0, ev_frac_within=np.nan, ev_median_s=np.nan, ev_q25_s=np.nan, ev_q75_s=np.nan,
               ev_iqr_s=np.nan, stack_lag_s=np.nan, second_lag_s=np.nan, second_rel=np.nan)
    if not os.path.exists(npz):
        return out
    z = np.load(npz, allow_pickle=True)
    lag, R = z["lag"], z["R"]
    if len(R) == 0:
        return out
    stack = R.mean(0)
    t0, _ = peak_lag(lag, stack)
    ev = np.array([peak_lag(lag, r)[0] for r in R])
    ev = ev[np.isfinite(ev)]
    m = (lag >= TMIN) & (lag <= TMAX)
    ay, tt = np.abs(stack[m]), lag[m]
    idx, _ = find_peaks(ay)
    out.update(ev_n=int(len(ev)), stack_lag_s=t0)
    if len(ev):
        q25, q50, q75 = np.percentile(ev, [25, 50, 75])
        out.update(ev_frac_within=float(np.mean(np.abs(ev - t0) <= tol)), ev_median_s=float(q50),
                   ev_q25_s=float(q25), ev_q75_s=float(q75), ev_iqr_s=float(q75 - q25))
    if len(idx):
        amain = ay[idx].max()
        oth = [i for i in idx if abs(tt[i] - t0) > excl]
        if oth:
            j = max(oth, key=lambda i: ay[i])
            out.update(second_lag_s=float(tt[j]), second_rel=float(ay[j] / amain))
        else:
            out.update(second_rel=0.0)
    return out
