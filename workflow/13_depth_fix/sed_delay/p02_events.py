"""P1 (track P, D-B174): event lists for the converted-wave (Ps-P) stacks and the late-S waveform check.

PRIVATE: local events and picks come from catalog v6.3 and the v4.1tc pick file (a collaborator's unpublished
association of our picks). Outputs stay in the private run/scratch folders.

local : every P and S pick at the --stations in Cascadia_picks_catalog_v4.1tc.csv (pick times are in the record
        header time base: D-B072 re-timing included; the D-B090 clock corrections touch MH07.XD and MG07.XD only),
        joined to catalog v6.3 (catalog_b4_v6.3.csv) by event ID; epicentral distance and back-azimuth (station to
        event) from the v6.3 hypocentre. -> <out>/events_local.csv (one row per station-event)
        Row counts in and out of every join are printed and written to <out>/events_local_counts.json.
tele  : USGS ComCat M >= 6.0 (public query: time range and magnitude only, no private data), 30-95 deg from each
        station inside its data span, P time from TauP iasp91. -> <out>/events_tele.csv

Usage: python p02_events.py local --stations-csv <p00_stations.csv> --out <dir>
       python p02_events.py tele  --stations-csv <p00_stations.csv> --out <dir>
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

PICKS = "/wd1/mdenolle_data/tomo_v1/checks/pick_timing_v6/Cascadia_picks_catalog_v4.1tc.csv"
CAT = "/wd4/mdenolle_v63_v052/run/catalog/catalog_b4_v6.3.csv"


def cmd_local(a):
    from obspy.geodetics import gps2dist_azimuth
    S = pd.read_csv(a.stations_csv).set_index("sta")
    want = set(S.index)
    parts, n_rows = [], 0
    for ch in pd.read_csv(PICKS, skipinitialspace=True, chunksize=500_000,
                          usecols=["event_ID", "pick_datetime", "travel_time(s)", "station", "phase", "pick_prob",
                                   "total_correction_s", "clock_correction_s"]):
        n_rows += len(ch)
        parts.append(ch[ch.station.isin(want)])
    P = pd.concat(parts)
    counts = {"pick_file_rows": n_rows, "picks_at_stations": len(P),
              "picks_by_station_phase": P.groupby(["station", "phase"]).size().unstack(fill_value=0).to_dict("index"),
              "null_event_ID": int(P.event_ID.isna().sum()), "null_pick_datetime": int(P.pick_datetime.isna().sum()),
              "nonzero_clock_correction": int((P.clock_correction_s.fillna(0) != 0).sum())}
    C = pd.read_csv(CAT, usecols=["ID", "time", "lat", "lon", "depth", "M", "M_type", "tier", "region",
                                  "depth_quality", "review_not_earthquake"])
    counts["catalog_rows"] = len(C)
    X = P.merge(C, left_on="event_ID", right_on="ID", how="left", indicator=True)
    counts["picks_without_catalog_event"] = int((X._merge != "both").sum())
    X = X[X._merge == "both"].drop(columns="_merge")
    pv = X.pivot_table(index=["station", "event_ID"], columns="phase",
                       values=["pick_datetime", "pick_prob", "travel_time(s)"], aggfunc="first")
    pv.columns = [f"{v}_{p}".replace("pick_datetime", "t").replace("travel_time(s)", "tt").replace("pick_prob", "prob")
                  for v, p in pv.columns]
    pv = pv.reset_index()
    ev = X.drop_duplicates(["station", "event_ID"]).set_index(["station", "event_ID"])[
        ["time", "lat", "lon", "depth", "M", "M_type", "tier", "region", "depth_quality", "review_not_earthquake"]]
    E = pv.join(ev, on=["station", "event_ID"])
    d, baz = [], []
    for r in E.itertuples():
        s = S.loc[r.station]
        m, az_ev_to_sta, az_sta_to_ev = gps2dist_azimuth(r.lat, r.lon, s.lat, s.lon)
        d.append(m / 1000.0)
        baz.append(az_sta_to_ev)
    E["dist_km"] = d
    E["baz_deg"] = baz
    counts["station_events"] = len(E)
    counts["station_events_by_station"] = E.groupby("station").size().to_dict()
    E.to_csv(os.path.join(a.out, "events_local.csv"), index=False, float_format="%.4f")
    json.dump(counts, open(os.path.join(a.out, "events_local_counts.json"), "w"), indent=1, default=int)
    print(json.dumps({k: v for k, v in counts.items() if k != "picks_by_station_phase"}, default=int))
    print(E.groupby("station").agg(n=("event_ID", "size"), nP=("t_P", "count"), nS=("t_S", "count"),
                                   M_med=("M", "median"), M_max=("M", "max"),
                                   d_med=("dist_km", "median")).to_string())


def cmd_tele(a):
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client
    from obspy.geodetics import gps2dist_azimuth, kilometer2degrees
    from obspy.taup import TauPyModel
    S = pd.read_csv(a.stations_csv)
    av = pd.read_csv(os.path.join(a.out, "availability_summary.csv")).set_index("sta")
    t0 = UTCDateTime(av["first"].min())
    t1 = UTCDateTime(av["last"].max()) + 86400
    cache = os.path.join(a.out, "usgs_m6.csv")
    if not os.path.exists(cache):
        cat = Client("USGS", timeout=120).get_events(starttime=t0, endtime=t1, minmagnitude=a.minmag,
                                                     orderby="time-asc")
        rows = []
        for e in cat:
            o = e.preferred_origin() or e.origins[0]
            m = e.preferred_magnitude() or e.magnitudes[0]
            rid = str(e.resource_id)                 # ...query?eventid=<id>&format=quakeml
            mt = re.search(r"eventid=([^&]+)", rid)
            rows.append(dict(ev_id=mt.group(1) if mt else rid, time=str(o.time), lat=o.latitude,
                             lon=o.longitude, depth_km=(o.depth or 0) / 1000.0, mag=m.mag, mag_type=m.magnitude_type))
        pd.DataFrame(rows).to_csv(cache, index=False)
    U = pd.read_csv(cache)
    model = TauPyModel("iasp91")
    out = []
    for s in S.itertuples():
        first, last = UTCDateTime(av.loc[s.sta, "first"]), UTCDateTime(av.loc[s.sta, "last"]) + 86400
        for e in U.itertuples():
            te = UTCDateTime(e.time)
            if not (first <= te <= last):
                continue
            m, az, baz = gps2dist_azimuth(s.lat, s.lon, e.lat, e.lon)
            deg = kilometer2degrees(m / 1000.0)
            if not (a.dmin <= deg <= a.dmax):
                continue
            arr = model.get_travel_times(source_depth_in_km=max(e.depth_km, 0.0), distance_in_degree=deg,
                                         phase_list=["P"])
            if not arr:
                continue
            out.append(dict(station=s.sta, ev_id=e.ev_id, time=e.time, lat=e.lat, lon=e.lon, depth_km=e.depth_km,
                            M=e.mag, mag_type=e.mag_type, dist_deg=deg, baz_deg=az,
                            t_P=str(te + arr[0].time), ray_p_s_per_deg=arr[0].ray_param_sec_degree,
                            incidence_deg=arr[0].incident_angle))
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(a.out, "events_tele.csv"), index=False)
    print(O.groupby("station").agg(n=("ev_id", "size"), M_max=("M", "max")).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["local", "tele"])
    ap.add_argument("--stations-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minmag", type=float, default=6.0)
    ap.add_argument("--dmin", type=float, default=30.0)
    ap.add_argument("--dmax", type=float, default=95.0)
    a = ap.parse_args()
    {"local": cmd_local, "tele": cmd_tele}[a.cmd](a)


if __name__ == "__main__":
    main()
