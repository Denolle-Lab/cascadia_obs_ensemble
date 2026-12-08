#!/usr/bin/env python3
"""v4B ingest step 5 (draft, exploratory, v4B not gated): stage counts per sub-region and station class.

Every stage of this ingest keeps every event and every pick. This table shows it per sub-region (region_v4B, the
v4B epicentre in the a2_parse_hyp boxes) and per station class (seafloor or land, from the ELEP station list), with
the rows each stage flagged. Output: RUN/checks/stage_counts.csv.
"""
from __future__ import annotations

import pandas as pd

import ingest_common as C


def main():
    e = pd.read_parquet(C.RUN / "v4B_events.parquet",
                        columns=["event_id", "region_v4B", "time_fix", "v61_joined", "event_flag_v4b",
                                 "above_surface_R1", "above_surface_R2", "deep_bound_R1", "source"])
    raw = C.read_genie(C.V4B_EVENTS)
    pk = C.read_picks(C.V4B_PICKS, usecols=lambda c: c.strip() in ("event_ID", "station"))
    st = pd.read_csv(C.STATIONS)
    st["sid"] = st.station + "." + st.network
    sea = st.groupby("sid").seafloor.first()
    pk["station_class"] = pk.station.map(sea).map({True: "seafloor", False: "land"}).fillna("not in station list")
    pk["region_v4B"] = pk.event_ID.map(e.set_index("event_id").region_v4B)
    assert len(raw) == len(e) and set(raw.ID) == set(e.event_id)

    rows = []

    def add(stage, region, cls, ev_in, ev_out, pk_in, pk_out, sta_in, sta_out, flagged, note):
        rows.append({"label": C.LABEL, "stage": stage, "sub_region": region, "station_class": cls,
                     "n_events_in": ev_in, "n_events_out": ev_out, "n_picks_in": pk_in, "n_picks_out": pk_out,
                     "n_stations_in": sta_in, "n_stations_out": sta_out, "n_flagged": flagged, "note": note})

    regions = ["all"] + sorted(e.region_v4B.unique())
    for r in regions:
        er = e if r == "all" else e[e.region_v4B == r]
        n = len(er)
        add("0 read events as received", r, "all", n, n, "", "", "", "", "", "no filter")
        for cls in ["all", "seafloor", "land", "not in station list"]:
            p = pk if r == "all" else pk[pk.region_v4B == r]
            p = p if cls == "all" else p[p.station_class == cls]
            add("2 read picks", r, cls, "", "", len(p), len(p), p.station.nunique(), p.station.nunique(), "",
                "no filter; picks counted by the region of their event")
        add("4 +1 day fix", r, "all", n, n, "", "", "", "", int(er.time_fix.ne("").sum() if er.time_fix.dtype == object
                                                               else er.time_fix.notna().sum()),
            "origin time changed on the flagged rows only")
        add("3 depth checks (flags only, i2c)", r, "all", n, n, "", "", "", "", int(er.above_surface_R1.sum()),
            f"n_flagged = above surface R1; R2 {int(er.above_surface_R2.sum())}; deep beyond R1 "
            f"{int((er.deep_bound_R1 == 'beyond').sum())}")
        add("6 join v6.1 by raw_ID", r, "all", n, n, "", "", "", "", int((~er.v61_joined).sum()),
            "n_flagged = not evaluated (no v6.1 row)")
        add("7 rule flags + union", r, "all", n, n, "", "", "", "", int(er.event_flag_v4b.ne("").sum()),
            "flags never drop a row")
        add("8 write v4B_events.parquet", r, "all", n, n, "", "", "", "", "", "read back and compared")
    out = pd.DataFrame(rows)
    out.to_csv(C.CHECKS / "stage_counts.csv", index=False)
    print(out[out.sub_region == "all"].to_string())
    print("stations not in the station list:", int((pk.station_class == "not in station list").sum()))


if __name__ == "__main__":
    main()
