#!/usr/bin/env python3
"""D-B224: catalog events that are airgun shots of R/V Marcus G. Langseth, summer 2012 (MGL1211 with the Cascadia Thrust Zone survey of
3-6 July, MGL1212 COAST). Ship position: R2R one-minute navigation (NCEI accessions 0104315, 0104336). For each event inside a cruise: distance
of the epicentre from the ship at the origin time, and the same with the track shifted by whole days (what chance gives).
Output private: /wd1/mdenolle_data/paper_plan/airgun_1218/."""
import sys
sys.argv = sys.argv[:1]
from pathlib import Path
import numpy as np, pandas as pd
NAV = "/wd1/mdenolle_data/external_geo/airgun_nav/"
OUT = Path("/wd1/mdenolle_data/paper_plan/airgun_1218"); OUT.mkdir(exist_ok=True)
V4B = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/ingest/v4B_events.parquet"


def km(lo1, la1, lo2, la2):
    return np.hypot((lo1 - lo2) * 111.2 * np.cos(np.radians((la1 + la2) / 2)), (la1 - la2) * 111.2)


def nav(c):
    n = pd.read_csv(NAV + f"{c}_1min.geoCSV", comment="#")
    n["h"] = (pd.to_datetime(n.iso_time, utc=True) - pd.Timestamp("2012-01-01", tz="UTC")).dt.total_seconds() / 3600
    return n.dropna(subset=["ship_longitude", "ship_latitude"]).sort_values("h")


def ship(n, h):
    j = np.clip(np.searchsorted(n.h, h), 1, len(n) - 1)
    ok = (h >= n.h.iloc[0]) & (h <= n.h.iloc[-1]) & (n.h.values[j] - n.h.values[j - 1] < 0.5)
    return [np.where(ok, np.interp(h, n.h, n[c]), np.nan) for c in ("ship_longitude", "ship_latitude", "speed_made_good")]


if __name__ == "__main__":
    e = pd.read_parquet(V4B)
    e = e[e.is_earthquake_v4b].copy()
    e["h"] = (pd.to_datetime(e.time, utc=True) - pd.Timestamp("2012-01-01", tz="UTC")).dt.total_seconds() / 3600
    res = []
    for c in ("MGL1211", "MGL1212"):
        n = nav(c)
        q = e[(e.h >= n.h.iloc[0]) & (e.h <= n.h.iloc[-1])].copy()
        lo, la, v = ship(n, q.h.values)
        q["cruise"], q["ship_lon"], q["ship_lat"], q["ship_kn"], q["ship_km"] = c, lo, la, v, km(q.lon.values, q.lat.values, lo, la)
        ch = {}
        for R in (10, 15, 20, 30):
            f = []
            for d in (-7, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7):
                l2, a2, _ = ship(n, q.h.values + 24 * d)
                f.append(int((km(q.lon.values, q.lat.values, l2, a2) <= R).sum()))
            ch[R] = (int((q.ship_km <= R).sum()), round(float(np.mean(f)), 1), max(f))
        print(c, n.iso_time.iloc[0], n.iso_time.iloc[-1], "events", len(q), "within R km: (count, shifted mean, shifted max)", ch)
        res.append(q)
    q = pd.concat(res)
    q["day"] = pd.to_datetime(q.time, utc=True).dt.strftime("%m-%d")
    near = q[q.ship_km <= 20]
    print(near.groupby(["cruise", "day"]).agg(n=("h", "size"), km=("ship_km", "median"), M=("magnitude", "median"), sdM=("magnitude", "std"), nS=("n_S", "median"), seg=("seg", lambda s: s.value_counts().to_dict())).round(2).to_string())
    w = q[(q.h >= 24 * 184 + 21) & (q.h <= 24 * 187 + 12)]                          # 3 July 21:00 to 6 July 12:00
    print("3-6 July, forearc box: events", (w.seg.isin(["FA", "SIF", "IS"])).sum())
    z = w[w.seg.isin(["FA", "SIF", "IS"])]
    print(z[["time", "lat", "lon", "magnitude", "n_P", "n_S", "ship_lat", "ship_lon", "ship_kn", "ship_km", "seg"]].round(2).to_string())
    q.to_parquet(OUT / "events_during_cruises.parquet", index=False)
