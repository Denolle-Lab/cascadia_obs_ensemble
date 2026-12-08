#!/usr/bin/env python3
"""v4B ingest step 3d (draft, exploratory, v4B not gated): every v4B pick that is absent from the v6.1 pick table
(v4.1tc) under its own raw event, station and time (counted by i3c, in new and shared events) is looked up in the full source pick set (ver3 + ver4/ver5/ver6 added, /wd1/mdenolle_data/picks_share)
by network, station and time to 0.5 ms, with any phase label, as received and shifted by +1 and -1 day.

It answers two questions: does every v4B pick come from the source pick set (no pick from nowhere), and does its
phase label match the source label. Nothing is edited.

Output: RUN/checks/unmatched_picks_vs_source.json, RUN/checks/unmatched_picks_vs_source_by_net.csv.
"""
from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd

import ingest_common as C
from i3b_new_event_picks import SRC, FMT


def main():
    pk = C.read_picks(C.V4B_PICKS, usecols=lambda c: c.strip() in (
        "event_ID", "raw_event_ID", "pick_datetime", "station", "phase"))
    pk["t"] = pd.to_datetime(pk.pick_datetime, format=FMT, utc=True)
    tc = C.read_picks(C.V61_PICKS_TC, usecols=lambda c: c.strip() in (
        "raw_event_ID", "pick_datetime", "station", "total_correction_s"))
    tc = tc.dropna(subset=["raw_event_ID"])
    tc["raw_event_ID"] = tc.raw_event_ID.astype(np.int64)
    tc["k"] = (pd.to_datetime(tc.pick_datetime, format=FMT, utc=True)
               - pd.to_timedelta(tc.total_correction_s.fillna(0.0), unit="s")).dt.round("1ms")
    pk["k"] = pk.t.dt.round("1ms")
    pk["raw_event_ID"] = pk.raw_event_ID.astype(np.int64)
    key = ["raw_event_ID", "station", "k"]
    inn = pk[key].merge(tc[key].drop_duplicates(), on=key, how="left", indicator=True)["_merge"].eq("both").values
    p = pk[~inn].copy()
    p["new_event"] = ~p.raw_event_ID.isin(tc.raw_event_ID.unique())
    p["sta"], p["net"] = p.station.str.split(".").str[0], p.station.str.split(".").str[1]
    tn = p.t.dt.tz_localize(None)
    keys = set()
    for dd in (-1, 0, 1):
        d = (tn + pd.Timedelta(days=dd)).dt.strftime("%Y-%m-%d")
        keys |= set(p.net + "." + p.sta + "|" + d)
    kf = C.WORK / "unmatched_pick_station_days.txt"
    kf.write_text("\n".join(sorted(keys)) + "\n")
    out = C.WORK / "src_rows_unmatched_pick_station_days.csv"
    awk = ("awk -F, 'NR==FNR{k[$1]=1; next} ($3\".\"$4\"|\"substr($10,1,10)) in k {print $3\",\"$4\",\"$7\",\"$10}' "
           f"{kf} -")
    with open(out, "w") as fo:
        for f in SRC:
            subprocess.run(f"zcat {f} | {awk}", shell=True, check=True, stdout=fo)
    s = pd.read_csv(out, names=["net", "sta", "phase_src", "pick_time"])
    s["t_src_match"] = pd.to_datetime(s.pick_time, format=FMT)
    s = s.sort_values("t_src_match")
    for shift in (0, 1, -1):
        q = p[["net", "sta", "phase"]].copy()
        q["t_src"] = tn + pd.Timedelta(days=shift)
        q = q.sort_values("t_src")
        for tag, by in (("same", ["net", "sta", "phase"]), ("any", ["net", "sta"])):
            right = s[["net", "sta", "phase_src", "t_src_match"]]
            if tag == "same":
                right = right.rename(columns={"phase_src": "phase"})
            m = pd.merge_asof(q, right, left_on="t_src", right_on="t_src_match", by=by, direction="nearest",
                              tolerance=pd.Timedelta(milliseconds=0.5))
            m.index = q.index
            p[f"found_{tag}_{shift:+d}d"] = m.t_src_match.notna().reindex(p.index).values
    same0 = p["found_same_+0d"]
    other0 = ~same0 & p["found_any_+0d"]
    shifted = ~same0 & ~other0 & (p["found_any_+1d"] | p["found_any_-1d"])
    p["status"] = np.select([same0, other0, shifted], ["found, same phase", "found, other phase label only",
                                                     "found only after a day shift"], "not in source")
    p.loc[p.status == "found only after a day shift", ["event_ID", "raw_event_ID", "station", "phase",
                                                       "pick_datetime"]].to_csv(
        C.CHECKS / "unmatched_picks_day_shift.csv", index=False)
    by = p.groupby(["new_event", "net", "status"]).size().rename("n").reset_index()
    by.insert(0, "label", C.LABEL)
    by.to_csv(C.CHECKS / "unmatched_picks_vs_source_by_net.csv", index=False)
    res = {"label": C.LABEL, "picks_checked (absent from v4.1tc under own raw event)": len(p),
           "in_new_events": int(p.new_event.sum()), "in_shared_events": int((~p.new_event).sum()),
           "source_rows_on_those_station_days": len(s)}
    for grp, g in (("new_events", p[p.new_event]), ("shared_events", p[~p.new_event])):
        res[grp] = {k: int(v) for k, v in g.status.value_counts().items()}
        res[grp]["events_with_a_pick_not_in_source"] = int(g.loc[g.status == "not in source", "event_ID"].nunique())
        oth = g.status == "found, other phase label only"
        res[grp]["events_with_other_phase_label_only"] = int(g.loc[oth, "event_ID"].nunique())
        res[grp]["other_phase: v4B S, source P"] = int((oth & (g.phase == "S")).sum())
        res[grp]["other_phase: v4B P, source S"] = int((oth & (g.phase == "P")).sum())
        res[grp]["events_with_a_pick_found_only_after_a_day_shift"] = int(
            g.loc[g.status == "found only after a day shift", "event_ID"].nunique())
    res["sources"] = SRC
    C.write_json(C.CHECKS / "unmatched_picks_vs_source.json", res)
    print(res)


if __name__ == "__main__":
    main()
