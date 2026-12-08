"""Phase labels of v4B picks against the source picks (draft, exploratory, v4B not gated).

i3b found picks of the new events with no source pick of the same network, station, phase and time, but with a
source pick at the same time under the other phase label. This script tests the same
on the shared events: every v4B pick is looked up in the v6.1 pick table (v4.1tc) by raw_event_ID, station and time
(the original ver6 time = v4.1tc time minus its total correction), and the phase labels are compared.

Nothing is edited. Output: checks/phase_labels_vs_source.json and checks/phase_relabels_by_net.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ingest_common as C

FMT = "%Y-%m-%dT%H:%M:%S.%fZ"


def main():
    pk = C.read_picks(C.V4B_PICKS, usecols=lambda c: c.strip() in (
        "event_ID", "raw_event_ID", "pick_datetime", "station", "phase"))
    nulls_raw = int(pk.raw_event_ID.isna().sum())
    pk["t"] = pd.to_datetime(pk.pick_datetime, format=FMT, utc=True)
    tc = C.read_picks(C.V61_PICKS_TC, usecols=lambda c: c.strip() in (
        "raw_event_ID", "pick_datetime", "station", "phase", "total_correction_s"))
    n_tc = len(tc)
    tc_null_raw = int(tc.raw_event_ID.isna().sum())
    tc = tc.dropna(subset=["raw_event_ID"])
    tc["raw_event_ID"] = tc.raw_event_ID.astype(np.int64)
    tc["t_orig"] = (pd.to_datetime(tc.pick_datetime, format=FMT, utc=True)
                    - pd.to_timedelta(tc.total_correction_s.fillna(0.0), unit="s"))
    # key on raw event, station and original time rounded to 1 ms
    pk["k"] = pk.t.dt.round("1ms")
    tc["k"] = tc.t_orig.dt.round("1ms")
    tcu = tc.drop_duplicates(["raw_event_ID", "station", "k"], keep=False)
    pk2 = pk.dropna(subset=["raw_event_ID"]).copy()
    pk2["raw_event_ID"] = pk2.raw_event_ID.astype(np.int64)
    m = pk2.merge(tcu[["raw_event_ID", "station", "k", "phase"]].rename(columns={"phase": "phase_src"}),
                  on=["raw_event_ID", "station", "k"], how="left")
    found = m.phase_src.notna()
    same = found & (m.phase == m.phase_src)
    swap = found & (m.phase != m.phase_src)
    m["net"] = m.station.str.split(".").str[-1]
    by = m[found].assign(swap=swap[found]).groupby(["net", "phase", "phase_src"]).size().rename("n").reset_index()
    by = by[by.phase != by.phase_src].sort_values("n", ascending=False)
    by.insert(0, "label", C.LABEL)
    by.to_csv(C.CHECKS / "phase_relabels_by_net.csv", index=False)
    out = {
        "label": C.LABEL,
        "v4B_picks": len(pk), "v4B_picks_raw_event_ID_null": nulls_raw,
        "v41tc_picks": n_tc, "v41tc_picks_raw_event_ID_null (v4.1 additions, not used)": tc_null_raw,
        "v4B_picks_found_by_raw_station_time_1ms": int(found.sum()),
        "same_phase_label": int(same.sum()),
        "phase_label_differs": int(swap.sum()),
        "phase_label_differs_P_to_S (source P, v4B S)": int((swap & (m.phase == "S")).sum()),
        "phase_label_differs_S_to_P (source S, v4B P)": int((swap & (m.phase == "P")).sum()),
        "events_with_a_relabelled_pick": int(m.loc[swap, "event_ID"].nunique()),
        "v4B_picks_not_found_by_raw_station_time": int((~found).sum()),
        "note": "A v4B pick with the other phase label at the same station and time in the source picks is a pick "
                "whose phase GENIE reassigned (or a label carried over from another source). Recorded, not edited. "
                "Not found = new events (no raw_ID in v4.1tc), duplicate keys, or picks absent from v4.1tc.",
    }
    # picks not found under their own raw event: look them up by station and time only (any event of v4.1tc)
    nf = m[~found].drop(columns=["phase_src"])
    tcs = tc.drop_duplicates(["station", "k"], keep=False)
    m2 = nf.merge(tcs[["station", "k", "phase", "raw_event_ID"]].rename(
        columns={"phase": "phase_src", "raw_event_ID": "raw_src"}), on=["station", "k"], how="left")
    f2 = m2.phase_src.notna()
    new_ev = ~m2.raw_event_ID.isin(tc.raw_event_ID.unique())
    out["not_found_split"] = {
        "in_events_without_v41tc_row (new events)": int(new_ev.sum()),
        "found_by_station_time_under_another_event": int(f2.sum()),
        "of_those_same_phase": int((f2 & (m2.phase == m2.phase_src)).sum()),
        "of_those_other_phase": int((f2 & (m2.phase != m2.phase_src)).sum()),
        "of_those_in_new_events": int((f2 & new_ev).sum()),
        "of_those_in_new_events_other_phase": int((f2 & new_ev & (m2.phase != m2.phase_src)).sum()),
        "not_in_v41tc_at_all (station, time)": int((~f2).sum()),
        "not_in_v41tc_at_all_in_shared_events": int((~f2 & ~new_ev).sum()),
        "events_with_a_pick_absent_from_v41tc (shared events)": int(m2.loc[~f2 & ~new_ev, "event_ID"].nunique()),
    }
    out["note_not_found"] = ("v4.1tc holds the picks v6.1 associated to each raw event; a v4B pick absent from it is a "
                             "pick GENIE v2 added to an event (taken from the shared pick pool), or a pick of an "
                             "event v6.1 does not keep. i3b checks the new events against the full ver3-ver6 pick "
                             "files.")
    C.write_json(C.CHECKS / "phase_labels_vs_source.json", out)
    print(out)
    print(by.head(20).to_string())


if __name__ == "__main__":
    main()
