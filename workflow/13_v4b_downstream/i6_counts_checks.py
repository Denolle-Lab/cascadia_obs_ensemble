#!/usr/bin/env python3
"""v4B ingest: add the read-only pick and origin checks (i3b-i3e) to counts.csv, from their own json outputs, and
sort the steps. These checks change no row; n_flagged counts what each found."""
import json

import pandas as pd

import ingest_common as C

j = lambda f: json.load(open(C.CHECKS / f))
cnt = C.Counts(C.RUN / "counts.csv")
a, b, c, d = (j("new_event_picks_vs_ver6.json"), j("phase_labels_vs_source.json"), j("unmatched_picks_vs_source.json"),
              j("origin_offset.json"))
cnt.add("3b new-event picks vs source pick files (read only)", a["new_event_picks"], a["new_event_picks"],
        a["picks_found_only_after_plus_1_day"] + a["picks_found_only_after_minus_1_day"],
        f"picks; n_flagged = found only after a day shift; same phase as is {a['picks_found_as_is']}, "
        f"not found with same phase {a['picks_not_found']}")
cnt.add("3c pick phase labels vs v4.1tc (read only)", b["v4B_picks"], b["v4B_picks"], b["phase_label_differs"],
        f"picks; found under own raw event {b['v4B_picks_found_by_raw_station_time_1ms']}, "
        f"not found {b['v4B_picks_not_found_by_raw_station_time']}")
ne, se = c["new_events"], c["shared_events"]
oth = ne["found, other phase label only"] + se["found, other phase label only"]
cnt.add("3d picks absent from v4.1tc vs source pick files (read only)", c["picks_checked (absent from v4.1tc under own "
        "raw event)"], c["picks_checked (absent from v4.1tc under own raw event)"], oth,
        f"picks; n_flagged = other phase label only; day shift {se.get('found only after a day shift', 0)} "
        f"(the 21 fixed events); not in source {ne['events_with_a_pick_not_in_source'] + se['events_with_a_pick_not_in_source']} events")
cnt.add("3e origin-time offset (recorded, not corrected)", d["events_nearest_P_within_15km"],
        d["events_nearest_P_within_15km"], d["of_those_tt_le_0_or_vapp_gt_8"],
        "events with the nearest P pick within 15 km; n_flagged = travel time <= 0 or apparent velocity > 8 km/s")
ivc = pd.read_csv(C.RUN / "impossible_values_counts.csv")
g = lambda side, rd: int(ivc[(ivc.side == side) & (ivc.reading == rd) & (ivc.group == "all")].n_flagged.iloc[0])
n_ev = len(pd.read_parquet(C.RUN / "v4B_events.parquet", columns=["event_id"]))
cnt.add("3f above-surface and deep-bound flags (i2c, flags only)", n_ev, n_ev, g("above surface", "R1"),
        f"n_flagged = above surface R1 (merged surface, tol 0); R2 {g('above surface', 'R2')}; beyond deep bound "
        f"R1 {g('deep bound', 'R1')}, R2 {g('deep bound', 'R2')}; no event moved")
df = pd.read_csv(C.RUN / "counts.csv")
df["k"] = df.step.str.extract(r"^(\d+[a-z]?)")[0]
df["k1"] = df.k.str.extract(r"(\d+)")[0].astype(int)
df = df.sort_values(["k1", "k"]).drop(columns=["k", "k1"])
df.to_csv(C.RUN / "counts.csv", index=False)
print(df.to_string())
