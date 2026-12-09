"""P1 (track P): is the H/V peak shaped by seafloor compliance or tilt? Coherence between the vertical and the
pressure gauge (compliance / infragravity loading) and between the vertical and the horizontals (tilt), per
station-day, on the days of p01_hv.py. PRIVATE run folder only.

A resonance of the sediment column does not need either coherence. A vertical that is coherent with pressure at
the H/V peak is loaded by infragravity waves there; a vertical coherent with a horizontal at low frequency carries
tilt noise. Either makes the peak a noise-field feature rather than a site property.

Welch estimates, 600 s Hann segments, 50 % overlap, on the merged day at 5 Hz (pressure channels are often 1 Hz:
then everything is taken to 1 Hz). Output: <out>/coherence/<STA>/<day>.npz and <out>/coherence_at_f0.csv
(median over days at the station f0 and at 0.2 Hz).

Usage: python p09_coherence.py --stations-csv <p00_stations.csv> --out <dir> [--days-per-station 4]
"""
import argparse
import glob
import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sed_common as sc  # noqa: E402

PRESSURE_PREF = ("BDH", "HDH", "LDH", "BXH", "HXH", "LDD", "BDG", "HDG")


def day_streams(client, net, sta, day, band):
    from obspy import Stream, UTCDateTime
    t0 = UTCDateTime(day)
    st = sc.read_day(client, net, sta, band, t0)
    rows = set(client._query(["channel"], network=net, station=sta, year=t0.year, doy=t0.julday))
    chans = {r[0] for r in rows}
    pch = next((c for c in PRESSURE_PREF if c in chans), None)
    p = Stream()
    if pch:
        p = client.get_waveforms(network=net, station=sta, location="*", channel=pch, year=t0.year, doy=t0.julday)
        for tr in p:
            tr.data = tr.data.astype(np.float64)
    return st, p, pch


def common_segments(traces, fs, minlen):
    """Common gap-free spans of several merged traces, resampled to fs; list of arrays (ncomp x n)."""
    from obspy import Stream
    spans = None
    parts = []
    for s in traces:
        s = s.copy()
        for tr in s:
            r = round(tr.stats.sampling_rate, 3)
            tr.stats.sampling_rate = r
        try:
            s = s.merge(method=1, fill_value=None)
        except Exception:
            return []
        s = Stream([t for t in s.split() if t.stats.npts / t.stats.sampling_rate >= minlen])
        parts.append(s)
        iv = [(t.stats.starttime.timestamp, t.stats.endtime.timestamp) for t in s]
        if spans is None:
            spans = iv
        else:
            new = []
            for a0, a1 in spans:
                for b0, b1 in iv:
                    lo, hi = max(a0, b0), min(a1, b1)
                    if hi - lo >= minlen:
                        new.append((lo, hi))
            spans = new
    out = []
    for lo, hi in spans or []:
        arrs = []
        for s in parts:
            tr = [t for t in s if t.stats.starttime.timestamp <= lo and t.stats.endtime.timestamp >= hi][0].copy()
            tr.detrend("demean")
            sr = tr.stats.sampling_rate
            if sr > fs:
                q = sr / fs
                tr.filter("lowpass", freq=0.4 * fs, corners=8, zerophase=True)
                if abs(q - round(q)) < 1e-6:
                    tr.decimate(int(round(q)), no_filter=True)
                else:
                    tr.resample(fs)
            from obspy import UTCDateTime
            tr.trim(UTCDateTime(lo), UTCDateTime(hi))
            arrs.append(tr.data)
        n = min(len(x) for x in arrs)
        out.append(np.vstack([x[:n] for x in arrs]))
    return out


def coh_row(sta, day, pch, H, f, fs, coh):
    f0 = H.loc[sta, "f0_med_hz"] if sta in H.index else np.nan
    row = dict(sta=sta, day=day, pressure_channel=pch, f0_hz=f0)
    for k, c in coh.items():
        for lab, fv in (("f0", f0), ("0.2", 0.2), ("0.05", 0.05)):
            if np.isfinite(fv) and fv < fs / 2:
                m = (f >= fv / 1.15) & (f <= fv * 1.15)
                row[f"coh_{k}_at_{lab}"] = float(np.median(c[m]))
    return row


def main():
    from obspy import Stream
    from pnwstore.mseed import WaveformClient
    from scipy.signal import csd, welch
    logging.getLogger("pnwstore").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--days-per-station", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    S = pd.read_csv(a.stations_csv)
    if a.only:
        S = S[S.sta.isin(a.only.split(","))]
    H = pd.read_csv(os.path.join(a.out, "hv_stations.csv")).set_index("sta")
    client = WaveformClient()
    rows = []
    for s in S.itertuples():
        od = sc.ensure_dir(os.path.join(a.out, "coherence", s.sta))
        av = pd.read_csv(os.path.join(a.out, "availability", f"{s.sta}.csv")).set_index("day")
        days = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.out, "hv", s.sta, "*.npz")))
        days = [days[i] for i in np.unique(np.linspace(0, len(days) - 1, a.days_per_station).round().astype(int))]
        for day in days:
            fn = os.path.join(od, f"{day}.npz")
            if os.path.exists(fn):                      # resume: a day already done is read back, not recomputed
                z = np.load(fn)
                pch = str(z["pressure_channel"])
                fs = 1.0 if (pch and pch.startswith("L")) else 5.0
                f = z["f"]
                coh = {k: z[k] for k in z.files if k not in ("f", "pressure_channel")}
                rows.append(coh_row(s.sta, day, pch, H, f, fs, coh))
                continue
            st, p, pch = day_streams(client, s.network, s.station, day, av.loc[day, "band"])
            comps = {}
            for tr in st:
                c = sc.comp_of(tr.stats.channel)
                if c:
                    comps.setdefault(c, Stream()).append(tr)
            if set(comps) != {"Z", "1", "2"}:
                continue
            fs = 1.0 if (pch and pch.startswith("L")) else 5.0
            tr_list = [comps["Z"], comps["1"], comps["2"]] + ([p] if pch else [])
            segs = common_segments(tr_list, fs, 1200.0)
            if not segs:
                continue
            nper = int(600 * fs)
            acc = {}
            for x in segs:
                if x.shape[1] < 2 * nper:
                    continue
                pairs = {"Z_1": (0, 1), "Z_2": (0, 2), "1_2": (1, 2)}
                if pch:
                    pairs.update({"Z_P": (0, 3), "1_P": (1, 3)})
                psd = {}
                for k in range(x.shape[0]):
                    f, psd[k] = welch(x[k], fs, nperseg=nper)
                w = x.shape[1]
                for key, (i, j) in pairs.items():
                    f, c = csd(x[i], x[j], fs, nperseg=nper)
                    acc.setdefault(key, [0, 0, 0, 0])
                    acc[key][0] = acc[key][0] + c * w
                    acc[key][1] = acc[key][1] + psd[i] * w
                    acc[key][2] = acc[key][2] + psd[j] * w
                    acc[key][3] += w
            if not acc:
                continue
            coh = {k: np.abs(v[0]) ** 2 / (v[1] * v[2]) for k, v in acc.items()}
            np.savez_compressed(fn, f=f, pressure_channel=pch or "", **coh)
            row = coh_row(s.sta, day, pch or "", H, f, fs, coh)
            rows.append(row)
            print(row, flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "coherence_days.csv"), index=False, float_format="%.3f")
    if len(D):
        G = D.drop(columns=["day", "pressure_channel"]).groupby("sta").median()
        G["n_days"] = D.groupby("sta").size()
        G["pressure_channel"] = D.groupby("sta").pressure_channel.first()
        G.to_csv(os.path.join(a.out, "coherence_at_f0.csv"), float_format="%.3f")
        print(G.round(2).to_string())


if __name__ == "__main__":
    main()
