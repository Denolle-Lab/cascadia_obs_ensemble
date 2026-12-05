#!/usr/bin/env python3
"""S1 (D-B123): ocean-bottom station operation per segment -> recording gaps and station epochs (RULES 3.3).

Uses station operation only (no event statistic): the PickBlue station-days with status "loaded" (ocean-bottom
stations, one row per station and day with data) and the station coordinates of stations_ver5_v6.csv. A station
serves a segment when it lies within R_SERVE km of at least one E0 epicentre of the segment inside its window.

Rules (RULES 3.3):
- n_s(d): number of serving stations on day d: ocean-bottom stations with data that day plus land stations inside
  their FDSN epoch (land data availability is not checked day by day).
- Gap: a day with n_s(d) < 0.5 x the median of n_s over the window, for segments whose median is >= 3. Consecutive
  gap days form one gap. Gaps are excluded intervals (4.1) in the real, null and synthetic-check catalogs alike.
- Epoch break: a day d where the Jaccard similarity of the station sets operating in [d-15, d) and [d, d+15) is below
  0.5 (station sets counted over the 15 days). Breaks closer than 60 days to each other are merged (first kept).
  Epochs are the intervals between breaks; the background rate of the cascade model is constant within an epoch.

Run: python s1_epochs.py [--catalog CSV] [--out DIR]. Output: epochs.csv, gaps.csv, obs_count_daily.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import s1_common as C

R_SERVE = 100.0
STADAYS = "/wd1/mdenolle_data/picks_share/pickblue/pickblue_station_days.csv"
STATIONS = "/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv"
HALF = 15
J_MIN = 0.5
MERGE = 60
GAP_FRAC = 0.5
MED_MIN = 3


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]) * 6371.0


def segment_epochs(seg, E, sd, st, land):
    T0, T1 = C.window(seg)
    g = E[(E.seg == seg) & (E.tday >= T0) & (E.tday < T1)]
    days = np.arange(int(np.floor(T0)), int(np.ceil(T1)))
    if len(g) == 0:
        return days, np.zeros(len(days)), np.zeros(len(days)), [], []
    tree = cKDTree(xyz(g.lat.values, g.lon.values))
    d, _ = tree.query(xyz(st.lat.values, st.lon.values))
    serve = set(st.tid[d <= R_SERVE])
    s = sd[sd.tid.isin(serve)]
    on = {}
    for tid, grp in s.groupby("tid"):
        on[tid] = set(grp.day.values.tolist())
    cnt_obs = np.array([sum(1 for t in on if dd in on[t]) for dd in days])
    dl, _ = tree.query(xyz(land.lat.values, land.lon.values))
    ll = land[dl <= R_SERVE]
    cnt_land = np.array([int(((ll.t0 <= dd) & (ll.t1 > dd)).sum()) for dd in days])
    cnt = cnt_obs + cnt_land
    gaps = []
    med = float(np.median(cnt)) if len(cnt) else 0.0
    if med >= MED_MIN:
        low = cnt < GAP_FRAC * med
        k = 0
        while k < len(days):
            if low[k]:
                j = k
                while j + 1 < len(days) and low[j + 1]:
                    j += 1
                gaps.append((float(days[k]), float(days[j] + 1)))
                k = j + 1
            else:
                k += 1
    breaks = []
    if on:
        tids = list(on)
        M = np.zeros((len(tids), len(days)), bool)
        for i, t in enumerate(tids):
            M[i] = np.isin(days, list(on[t]))
        cs = np.concatenate([np.zeros((len(tids), 1), int), np.cumsum(M, axis=1)], axis=1)
        for k in range(HALF, len(days) - HALF):
            bef = (cs[:, k] - cs[:, k - HALF]) > 0
            aft = (cs[:, k + HALF] - cs[:, k]) > 0
            u = (bef | aft).sum()
            if u == 0:
                continue
            jac = (bef & aft).sum() / u
            if jac < J_MIN and (not breaks or days[k] - breaks[-1] >= MERGE):
                breaks.append(float(days[k]))
    return days, cnt, cnt_obs, gaps, breaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv")
    ap.add_argument("--out", default=str(C.HERE.parents[1] / "data/paper_plan/cascade_driven/s1/inventory"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    E = C.load_events(a.catalog)
    sd = pd.read_csv(STADAYS)
    sd = sd[sd.status.eq("loaded") & (sd.npks > 0)].copy()
    sd["day"] = ((pd.to_datetime(sd.date, utc=True) - C.EPOCH).dt.total_seconds() / 86400.0).round().astype(int)
    st = pd.read_csv(STATIONS)
    st["tid"] = st.network + "." + st.station + "."
    for k in ("epoch_start", "epoch_end"):
        st[k] = (pd.to_datetime(st[k].astype(str).str.slice(0, 10).replace("3000-01-01", "2100-01-01"), utc=True, errors="coerce") - C.EPOCH).dt.total_seconds() / 86400.0
    land = st[~st.seafloor.astype(bool)].copy()
    land["t0"] = land.epoch_start
    land["t1"] = land.epoch_end.fillna(1e9)
    st = st.drop_duplicates("tid")
    st = st[st.tid.isin(set(sd.tid))]
    rows_e, rows_g, rows_c = [], [], []
    for seg in C.SEG_ORDER:
        days, cnt, cnt_obs, gaps, breaks = segment_epochs(seg, E, sd, st, land)
        T0, T1 = C.window(seg)
        edges = [T0] + [b for b in breaks if T0 < b < T1] + [T1]
        for i in range(len(edges) - 1):
            rows_e.append(dict(seg=seg, epoch=i, start=C.EPOCH + pd.Timedelta(days=edges[i]),
                               end=C.EPOCH + pd.Timedelta(days=edges[i + 1]), t0=edges[i], t1=edges[i + 1]))
        for g0, g1 in gaps:
            rows_g.append(dict(seg=seg, start=C.EPOCH + pd.Timedelta(days=g0), end=C.EPOCH + pd.Timedelta(days=g1),
                               t0=g0, t1=g1, days=g1 - g0))
        for dd, cc in zip(days, cnt):
            rows_c.append(dict(seg=seg, day=int(dd), n_all=int(cc)))
        print(seg, "median all", float(np.median(cnt)) if len(cnt) else 0, "obs", float(np.median(cnt_obs)), "breaks",
              [str((C.EPOCH + pd.Timedelta(days=b)).date()) for b in breaks],
              "gaps", [(str((C.EPOCH + pd.Timedelta(days=x)).date()), round(y - x)) for x, y in gaps])
    pd.DataFrame(rows_e).to_csv(out / "epochs.csv", index=False)
    pd.DataFrame(rows_g).to_csv(out / "gaps.csv", index=False)
    pd.DataFrame(rows_c).to_csv(out / "obs_count_daily.csv", index=False)


if __name__ == "__main__":
    main()
