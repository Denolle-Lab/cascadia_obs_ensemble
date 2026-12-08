#!/usr/bin/env python3
"""v4B ingest step 3e (draft, exploratory, v4B not gated): record, without correcting, how v4B origin times sit
against v4, v6.1 and our picks.

- v4B minus v4 origin time on shared events (raw_ID join; v4B times after the documented +1 day fix of 21 events).
- v4B minus v6.1 origin time on shared events (v6.1 = final NonLinLoc locations, a different locator and model).
- Apparent P velocity to the nearest picked station: hypocentral distance (depth as given, read below sea level, to
  the station elevation) over the P travel time (pick minus v4B origin). Above 8 km/s within 15 km epicentral
  distance is not physical for a crustal path; a late origin time shows as too-fast or negative travel times.
- The D-B161 pilot (/wd1/mdenolle_data/paper_plan/cascade_driven/pilot_v4b, README item 4) refit origins at the v4B
  hypocentres at Blanco and Nootka-Explorer; this script does not refit origins.

Nothing is edited. Output: RUN/checks/origin_offset.json, RUN/checks/origin_offset_by_region.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ingest_common as C

FMT = "%Y-%m-%dT%H:%M:%S.%fZ"


def q(s):
    s = pd.Series(s).dropna()
    if len(s) == 0:
        return {"n": 0}
    return {"n": int(len(s)), "median": round(float(s.median()), 3), "p05": round(float(s.quantile(0.05)), 3),
            "p25": round(float(s.quantile(0.25)), 3), "p75": round(float(s.quantile(0.75)), 3),
            "p95": round(float(s.quantile(0.95)), 3)}


def nearest_p(ev, pk, sti):
    """Nearest picked P station of each event: epicentral distance, travel time (pick - origin) and apparent velocity
    (hypocentral distance with depth as given read below sea level, to the station elevation, over travel time)."""
    pk = pk[pk.phase == "P"].join(sti, on="station")
    el = ev.set_index("event_id")
    pk = pk.assign(dist_km=C.haversine_km(el.lat.reindex(pk.event_ID).values, el.lon.reindex(pk.event_ID).values,
                                          pk.lat.values, pk.lon.values))
    tp = pd.to_datetime(pk.pick_datetime, format=FMT, utc=True)
    to = pd.DatetimeIndex(el.t.reindex(pk.event_ID).values)
    to = to.tz_localize("UTC") if to.tz is None else to
    pk["tt"] = (tp - to).dt.total_seconds().values
    dz = el.depth_km.reindex(pk.event_ID).values + pk.elev_m.values / 1000.0
    pk["hypo_km"] = np.sqrt(pk.dist_km.values ** 2 + dz ** 2)
    near = pk.loc[pk.dropna(subset=["dist_km"]).groupby("event_ID").dist_km.idxmin()].set_index("event_ID")
    return pd.DataFrame({"near_P_dist_km": near.dist_km, "near_P_tt_s": near.tt,
                         "near_P_vapp": np.where(near.tt > 0, near.hypo_km / near.tt, np.nan)}, index=near.index)


def main():
    e = pd.read_parquet(C.RUN / "v4B_events.parquet",
                        columns=["event_id", "raw_ID", "time", "time_fix", "lat", "lon", "depth_km", "region_v4B",
                                 "offshore", "v61_time", "source"])
    v4 = C.read_genie(C.V4_EVENTS)
    v4 = v4.dropna(subset=["raw_ID"])
    v4["raw_ID"] = v4.raw_ID.astype(np.int64)
    v4["t_v4"] = pd.to_datetime(v4.datetime, utc=True, format="ISO8601")
    t = pd.to_datetime(e.time, utc=True, format="ISO8601")
    e["d_v4"] = (t - e.raw_ID.map(v4.set_index("raw_ID").t_v4)).dt.total_seconds()
    e["d_v61"] = (t - pd.to_datetime(e.v61_time, utc=True, format="ISO8601")).dt.total_seconds()

    # apparent P velocity to the nearest picked station: v4B, and v4 on the same test as a baseline
    st = pd.read_csv(C.STATIONS)
    st["sid"] = st.station + "." + st.network
    sti = st.groupby("sid").agg(lat=("lat", "first"), lon=("lon", "first"), elev_m=("elev_m", "first"))
    pk = C.read_picks(C.V4B_PICKS, usecols=lambda c: c.strip() in ("event_ID", "pick_datetime", "station", "phase"))
    near = nearest_p(e.assign(t=t), pk, sti)
    for c in ("near_P_dist_km", "near_P_tt_s", "near_P_vapp"):
        e[c] = e.event_id.map(near[c])
    w15 = e.near_P_dist_km <= 15
    e["near15_fast_or_negative"] = w15 & ((e.near_P_tt_s <= 0) | (e.near_P_vapp > 8))
    v4e = C.read_genie(C.V4_EVENTS)
    v4e = v4e.rename(columns={"ID": "event_id", "latitude": "lat", "longitude": "lon", "depth(km)": "depth_km"})
    v4e["t"] = pd.to_datetime(v4e.datetime, utc=True, format="ISO8601")
    pk4 = C.read_picks(C.V4_PICKS, usecols=lambda c: c.strip() in ("event_ID", "pick_datetime", "station", "phase"))
    n4 = nearest_p(v4e, pk4, sti)
    v4e = v4e.join(n4, on="event_id")
    v4e["region_v4B"] = v4e.raw_ID.map(e.set_index("raw_ID").region_v4B)
    w4 = v4e.near_P_dist_km <= 15
    v4e["near15_fast_or_negative"] = w4 & ((v4e.near_P_tt_s <= 0) | (v4e.near_P_vapp > 8))
    base_v4 = {"events_nearest_P_within_15km": int(w4.sum()),
               "of_those_tt_le_0_or_vapp_gt_8": int(v4e.near15_fast_or_negative.sum()),
               "share_pct": round(100 * float(v4e.near15_fast_or_negative.sum() / max(w4.sum(), 1)), 1),
               "nearest_P_vapp_within_15km_km_per_s": q(v4e.loc[w4, "near_P_vapp"])}

    out = {"label": C.LABEL,
           "v4B_minus_v4_origin_s (shared, after +1 day fix)": q(e.d_v4),
           "v4B_minus_v61_origin_s (shared; v6.1 = NonLinLoc, other model)": q(e.d_v61),
           "events_nearest_P_within_15km": int(w15.sum()),
           "of_those_tt_le_0_or_vapp_gt_8": int(e.near15_fast_or_negative.sum()),
           "share_pct": round(100 * float(e.near15_fast_or_negative.sum() / max(w15.sum(), 1)), 1),
           "nearest_P_vapp_within_15km_km_per_s": q(e.loc[w15, "near_P_vapp"]),
           "v4_same_test (v4 hypocentres, origins and picks)": base_v4,
           "pilot_refit_note": "origin refit at the v4B hypocentres: /wd1/mdenolle_data/paper_plan/cascade_driven/"
                               "pilot_v4b/README.md item 4 (Blanco and Nootka-Explorer tiles)",
           "use": "recorded, not corrected. Matters for windows shorter than about a minute (pick-based timing, "
                  "ANSS matching within 3 s, inter-event times of seconds); not for daily or longer rates.",
           "note": "Apparent velocity uses depth as given read below sea level and the station elevation; a "
                   "too-fast or negative nearest travel time can also come from a wrong depth or epicentre, so this "
                   "count bounds, not measures, the origin-time effect."}
    g = e.groupby("region_v4B")
    reg = pd.DataFrame({"n": g.size(),
                        "v4B_minus_v4_median_s": g.d_v4.median().round(3),
                        "v4B_minus_v61_median_s": g.d_v61.median().round(3),
                        "n_nearest_P_within_15km": g.apply(lambda x: int((x.near_P_dist_km <= 15).sum()),
                                                           include_groups=False),
                        "n_fast_or_negative_within_15km": g.near15_fast_or_negative.sum(),
                        "nearest_P_vapp_median_within_15km": g.apply(
                            lambda x: x.loc[x.near_P_dist_km <= 15, "near_P_vapp"].median(),
                            include_groups=False).round(2)}).reset_index()
    g4 = v4e.groupby("region_v4B")
    reg["v4_n_nearest_P_within_15km"] = reg.region_v4B.map(g4.apply(lambda x: int((x.near_P_dist_km <= 15).sum()),
                                                                     include_groups=False))
    reg["v4_n_fast_or_negative_within_15km"] = reg.region_v4B.map(g4.near15_fast_or_negative.sum())
    reg.insert(0, "label", C.LABEL)
    reg.to_csv(C.CHECKS / "origin_offset_by_region.csv", index=False)
    C.write_json(C.CHECKS / "origin_offset.json", out)
    print(out)
    print(reg.to_string())


if __name__ == "__main__":
    main()
