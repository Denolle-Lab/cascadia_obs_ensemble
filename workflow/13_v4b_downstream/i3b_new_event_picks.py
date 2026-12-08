#!/usr/bin/env python3
"""v4B ingest step 3b: dates of the picks of the v4B events that have no v4 row ("new" events), against the source pick
set (ELEP ver6 = ver3 + ver4 added + ver5 added + ver6 added, /wd1/mdenolle_data/picks_share).

The picks of the new events match no v4 pick (i3_fix.py, checks/fix_scan.json), so their dates are checked here
against the full pick tables: a pick is found when a source pick has the same network, station, phase and time
(to 0.5 ms); a one-day dating error would show as a match only after +1 day (or -1 day). The source files are
streamed through awk, keeping only rows on the station-days (day - 1 .. day + 1) of these picks.

Output: RUN/checks/new_event_picks_vs_ver6.csv (one row per pick), RUN/checks/new_event_picks_vs_ver6.json.
"""
from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd

import ingest_common as C

SRC = ["/wd1/mdenolle_data/picks_share/ver3/all_picks_all_regions_2010_2015_ver3.csv.gz",
       "/wd1/mdenolle_data/picks_share/ver4/ver4_added_picks.csv.gz",
       "/wd1/mdenolle_data/picks_share/ver5/ver5_added_picks_part1.csv.gz",
       "/wd1/mdenolle_data/picks_share/ver5/ver5_added_picks_part2.csv.gz",
       "/wd1/mdenolle_data/picks_share/ver6/ver6_added_picks_part1.csv.gz",
       "/wd1/mdenolle_data/picks_share/ver6/ver6_added_picks_part2.csv.gz",
       "/wd1/mdenolle_data/picks_share/ver6/ver6_added_picks_part3.csv.gz"]
FMT = "%Y-%m-%dT%H:%M:%S.%fZ"


def main():
    b = pd.read_parquet(C.WORK / "v4B_base.parquet", columns=["event_id", "raw_ID"])
    v4 = C.read_genie(C.V4_EVENTS)
    new = set(b.event_id[~b.raw_ID.isin(v4.raw_ID.dropna().astype(np.int64))])
    pb = C.read_picks(C.V4B_PICKS)
    p = pb[pb.event_ID.isin(new)].copy()
    p["sta"], p["net"] = p.station.str.split(".").str[0], p.station.str.split(".").str[1]
    p["t"] = pd.to_datetime(p.pick_datetime, format=FMT)
    keys = set()
    for dd in (-1, 0, 1):
        d = (p.t + pd.Timedelta(days=dd)).dt.strftime("%Y-%m-%d")
        keys |= set(p.net + "." + p.sta + "|" + d)
    kf = C.WORK / "new_event_station_days.txt"
    kf.write_text("\n".join(sorted(keys)) + "\n")
    out = C.WORK / "ver6_rows_new_event_station_days.csv"
    awk = ("awk -F, 'NR==FNR{k[$1]=1; next} ($3\".\"$4\"|\"substr($10,1,10)) in k {print $3\",\"$4\",\"$7\",\"$10}' "
           f"{kf} -")
    with open(out, "w") as fo:
        for f in SRC:
            subprocess.run(f"zcat {f} | {awk}", shell=True, check=True, stdout=fo)
    s = pd.read_csv(out, names=["net", "sta", "phase", "pick_time"])
    s["t"] = pd.to_datetime(s.pick_time, format=FMT)
    rows = []
    for shift in (0, 1, -1):
        q = p[["event_ID", "net", "sta", "phase", "t"]].copy()
        q["t_src"] = q.t + pd.Timedelta(days=shift)
        m = pd.merge_asof(q.sort_values("t_src"), s.rename(columns={"t": "t_src_match"}).sort_values("t_src_match"),
                          left_on="t_src", right_on="t_src_match", by=["net", "sta", "phase"],
                          direction="nearest", tolerance=pd.Timedelta(milliseconds=0.5))
        m = m.set_index(q.sort_values("t_src").index).sort_index()
        p[f"found_shift_{shift:+d}d"] = m.t_src_match.notna().values
    p["found_any"] = p[[c for c in p.columns if c.startswith("found_shift")]].any(axis=1)
    p.drop(columns=["t"]).to_csv(C.CHECKS / "new_event_picks_vs_ver6.csv", index=False)
    ev = p.groupby("event_ID").agg(n=("station", "size"), n_as_is=("found_shift_+0d", "sum"),
                                   n_plus1=("found_shift_+1d", "sum"), n_minus1=("found_shift_-1d", "sum"))
    res = {"new_events": len(new), "new_event_picks": len(p), "source_rows_on_those_station_days": len(s),
           "picks_found_as_is": int(p["found_shift_+0d"].sum()),
           "picks_found_only_after_plus_1_day": int((p["found_shift_+1d"] & ~p["found_shift_+0d"]).sum()),
           "picks_found_only_after_minus_1_day": int((p["found_shift_-1d"] & ~p["found_shift_+0d"]).sum()),
           "picks_not_found": int((~p.found_any).sum()),
           "events_all_picks_found_as_is": int((ev.n_as_is == ev.n).sum()),
           "events_with_a_pick_found_only_after_a_day_shift": int(((ev.n_plus1 + ev.n_minus1) > 0).sum()),
           "sources": SRC}
    C.write_json(C.CHECKS / "new_event_picks_vs_ver6.json", res)
    print(res)


if __name__ == "__main__":
    main()
