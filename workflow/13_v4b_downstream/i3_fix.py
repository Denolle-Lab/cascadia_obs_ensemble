#!/usr/bin/env python3
"""v4B ingest step 3: the documented +1 day fix (utils/fix_catalog_v4.py), verified on the v4B picks.

fix_catalog_v4.SHIFT holds 21 catalog v4 *ID* values (column 0 of the v4 file). They are mapped to raw_ID (GENIE
association id) through the v4 event list, found in v4B by raw_ID, and verified against the picks: as received, each
v4B event's origin is seconds before a midnight and its picks just after it, and its picks match no v4 pick (v4 picks =
the ver6 picks, after v4's own +1 day fix); one day later, each pick matches the v4 pick of the same station and phase.
Then the fix of fix_catalog_v4.py (plus_one_day, imported, not re-implemented) is applied to the ORIGIN TIME of those
events in the canonical table only; no pick file is written. A scan of every v4B event checks for other events whose
picks sit exactly one day before the v4 picks of the same station and phase.

Outputs: RUN/work/v4B_timefix.parquet (event_id, time, time_fix), RUN/checks/fix_plus1day_events.csv,
RUN/checks/fix_plus1day_picks.csv, RUN/checks/fix_scan.json; counts rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ingest_common as C

FMT = "%Y-%m-%dT%H:%M:%S.%fZ"
DAY = pd.Timedelta(days=1)


def main():
    fx = C.fix_module()
    shift = sorted(fx.SHIFT)
    counts = C.Counts(C.RUN / "counts.csv")
    b = pd.read_parquet(C.WORK / "v4B_base.parquet", columns=["event_id", "raw_ID", "time_as_received"])
    v4 = C.read_genie(C.V4_EVENTS)
    v1 = C.read_genie(C.VER1_EVENTS)
    # 1. v4 ID -> raw_ID; v4 times are the fixed ones, ver_1 (as received) one day earlier
    s4 = v4[v4.ID.isin(shift)][["ID", "raw_ID", "datetime"]].rename(columns={"ID": "v4_ID", "datetime": "v4_time"})
    s1 = v1[v1.ID.isin(shift)][["ID", "raw_ID", "datetime"]].rename(columns={"ID": "v4_ID", "datetime": "ver1_time",
                                                                            "raw_ID": "ver1_raw_ID"})
    s = s4.merge(s1, on="v4_ID", how="outer")
    assert len(s) == len(shift) and s.raw_ID.notna().all(), "a SHIFT id is missing from the v4 file"
    assert (s.raw_ID == s.ver1_raw_ID).all()
    s["v4_minus_ver1_h"] = (pd.to_datetime(s.v4_time, format=FMT) - pd.to_datetime(s.ver1_time, format=FMT)
                            ).dt.total_seconds() / 3600
    s["raw_ID"] = s.raw_ID.astype(np.int64)
    # 2. find in v4B by raw_ID
    s = s.merge(b.rename(columns={"event_id": "v4B_ID", "time_as_received": "v4B_time_as_received"}),
                on="raw_ID", how="left")
    found = s.v4B_ID.notna()
    t_b = pd.to_datetime(s.v4B_time_as_received, format=FMT)
    t_4 = pd.to_datetime(s.v4_time, format=FMT)
    s["v4B_minus_v4_origin_s"] = (t_b - t_4).dt.total_seconds()
    s["v4B_seconds_before_midnight"] = (t_b.dt.normalize() + DAY - t_b).dt.total_seconds()
    s["v4B_time_after_fix"] = [fx.plus_one_day(x) if isinstance(x, str) else None for x in s.v4B_time_as_received]
    s["v4B_after_fix_minus_v4_origin_s"] = (pd.to_datetime(s.v4B_time_after_fix, format=FMT) - t_4).dt.total_seconds()

    # 3. picks of these events: v4B (as received and +1 day) against v4 picks (same station and phase)
    pb = C.read_picks(C.V4B_PICKS)
    p4 = C.read_picks(C.V4_PICKS)
    ids_b = set(s.v4B_ID.dropna().astype(int))
    q = pb[pb.event_ID.isin(ids_b)].merge(s[["v4B_ID", "v4_ID"]].dropna().astype(int), left_on="event_ID",
                                          right_on="v4B_ID")
    r = p4[p4.event_ID.isin(shift)].rename(columns={"event_ID": "v4_ID", "pick_datetime": "v4_pick"})
    m = q.merge(r[["v4_ID", "station", "phase", "v4_pick"]], on=["v4_ID", "station", "phase"], how="outer",
                indicator=True)
    tp_b = pd.to_datetime(m.pick_datetime, format=FMT)
    tp_4 = pd.to_datetime(m.v4_pick, format=FMT)
    m["v4B_minus_v4_pick_s"] = (tp_b - tp_4).dt.total_seconds()
    m["match_as_received"] = m.v4B_minus_v4_pick_s.abs() < 5e-4
    m["match_after_plus1day"] = (m.v4B_minus_v4_pick_s + 86400).abs() < 5e-4
    m["v4B_pick_seconds_after_midnight"] = (tp_b - tp_b.dt.normalize()).dt.total_seconds()
    m.to_csv(C.CHECKS / "fix_plus1day_picks.csv", index=False)
    per = m.groupby("v4_ID").agg(n_pick_rows=("station", "size"), n_both=("_merge", lambda x: int((x == "both").sum())),
                                 n_v4B_only=("_merge", lambda x: int((x == "left_only").sum())),
                                 n_v4_only=("_merge", lambda x: int((x == "right_only").sum())),
                                 n_match_as_received=("match_as_received", "sum"),
                                 n_match_after_plus1day=("match_after_plus1day", "sum"),
                                 v4B_pick_s_after_midnight_min=("v4B_pick_seconds_after_midnight", "min"),
                                 v4B_pick_s_after_midnight_max=("v4B_pick_seconds_after_midnight", "max"))
    s = s.merge(per, left_on="v4_ID", right_index=True, how="left")
    # every v4B pick of the event on the calendar day after its (as received) origin date
    q["next_day"] = (pd.to_datetime(q.pick_datetime, format=FMT).dt.normalize()
                     == pd.to_datetime(q.v4B_ID.map(dict(zip(s.v4B_ID.dropna().astype(int),
                                                             s.v4B_time_as_received.dropna()))), format=FMT)
                     .dt.normalize() + DAY)
    nd = q.groupby("v4_ID").agg(n_v4B_picks=("next_day", "size"), n_v4B_picks_next_day=("next_day", "sum"))
    s = s.merge(nd, left_on="v4_ID", right_index=True, how="left")
    # signature (lead's brief): origin seconds before midnight, picks just after it, and the picks match the source
    # (v4 = ver6) picks only after +1 day. First version of this script also required the last pick < 60 s after
    # midnight; one event's last pick is 65.4 s after (a far station): reported in first_criterion_last_pick_lt_60s,
    # replaced by "every pick on the next calendar day" (deviation recorded in FIXES.md).
    s["first_criterion_last_pick_lt_60s"] = s.v4B_pick_s_after_midnight_max < 60
    s["verified"] = found & (s.n_match_as_received == 0) & (s.n_match_after_plus1day == s.n_both) & (s.n_both > 0) \
        & (s.v4B_seconds_before_midnight < 60) & (s.n_v4B_picks_next_day == s.n_v4B_picks)
    s.insert(0, "label", C.LABEL)
    s.to_csv(C.CHECKS / "fix_plus1day_events.csv", index=False)

    # 4. scan of every v4B event: picks exactly one day before the v4 pick of the same raw_ID, station and phase
    p4k = p4.merge(v4[["ID", "raw_ID"]].rename(columns={"ID": "event_ID"}), on="event_ID")[
        ["raw_ID", "station", "phase", "pick_datetime"]].rename(columns={"pick_datetime": "v4_pick"})
    p4k = p4k[p4k.raw_ID.notna()].astype({"raw_ID": np.int64})
    a = pb[["event_ID", "raw_event_ID", "station", "phase", "pick_datetime"]].merge(
        p4k, left_on=["raw_event_ID", "station", "phase"], right_on=["raw_ID", "station", "phase"], how="left")
    d = (pd.to_datetime(a.pick_datetime, format=FMT) - pd.to_datetime(a.v4_pick, format=FMT)).dt.total_seconds()
    a["day_early"] = (d + 86400).abs() < 5e-4
    a["same"] = d.abs() < 5e-4
    ev_day = a.groupby("event_ID").day_early.sum()
    ev_cmp = a.groupby("event_ID").v4_pick.count()
    scan_ids = sorted(ev_day.index[ev_day > 0])
    # new events (no v4 row by raw_ID): their picks against every v4 pick by station, phase and time (exact)
    newe = set(b.event_id[~b.raw_ID.isin(v4.raw_ID.dropna().astype(np.int64))])
    pn = pb[pb.event_ID.isin(newe)].copy()
    key4 = set(zip(p4.station, p4.phase, p4.pick_datetime))
    pn["in_v4_as_is"] = [k in key4 for k in zip(pn.station, pn.phase, pn.pick_datetime)]
    plus = [fx.plus_one_day(x) for x in pn.pick_datetime]
    pn["in_v4_plus1day"] = [k in key4 for k in zip(pn.station, pn.phase, plus)]
    scan = {"v4B_picks": len(pb), "v4B_picks_with_v4_pick_same_raw_station_phase": int(a.v4_pick.notna().sum()),
            "of_those_identical_time": int(a.same.sum()), "of_those_exactly_one_day_early": int(a.day_early.sum()),
            "events_with_a_pick_one_day_early": len(scan_ids),
            "events_with_a_pick_one_day_early_are_the_SHIFT_events": set(scan_ids) == ids_b,
            "events_compared": int((ev_cmp > 0).sum()),
            "new_events": len(newe), "new_event_picks": len(pn),
            "new_event_picks_found_in_v4_picks_as_is": int(pn.in_v4_as_is.sum()),
            "new_event_picks_found_in_v4_picks_only_after_plus1day": int((pn.in_v4_plus1day & ~pn.in_v4_as_is).sum()),
            "new_events_with_any_pick_found_only_after_plus1day": int(pn[pn.in_v4_plus1day & ~pn.in_v4_as_is]
                                                                      .event_ID.nunique()),
            "note": "picks of new events that are in no v4 pick are not checked against the full ver6 pick set here "
                    "(about 30 M rows); a time error of one day would show as picks that match v4 only after +1 day"}
    C.write_json(C.CHECKS / "fix_scan.json", scan)

    # 5. apply the fix to the origin times of the verified events (and only those)
    t = b.time_as_received.copy()
    fixed_ids = set(s.loc[s.verified, "v4B_ID"].astype(int))
    sel = b.event_id.isin(fixed_ids)
    t[sel] = [fx.plus_one_day(x) for x in b.time_as_received[sel]]
    out = pd.DataFrame({"event_id": b.event_id, "time": t,
                        "time_fix": np.where(sel, "plus_one_day (utils/fix_catalog_v4.py, as v4)", "")})
    out.to_parquet(C.WORK / "v4B_timefix.parquet")
    counts.add("4 +1 day fix (origin times)", len(b), len(out), int(sel.sum()),
               f"{int(found.sum())} of {len(shift)} SHIFT events found in v4B by raw_ID; {int(s.verified.sum())} "
               f"verified on picks and fixed; picks file not modified")
    pd.set_option("display.width", 250)
    print(s[["v4_ID", "raw_ID", "v4B_ID", "v4_minus_ver1_h", "v4B_minus_v4_origin_s", "v4B_seconds_before_midnight",
             "v4B_after_fix_minus_v4_origin_s", "n_both", "n_v4B_only", "n_v4_only", "n_match_as_received",
             "n_match_after_plus1day", "v4B_pick_s_after_midnight_max", "n_v4B_picks", "n_v4B_picks_next_day",
             "first_criterion_last_pick_lt_60s", "verified"]].to_string(index=False))
    print(scan)


if __name__ == "__main__":
    main()
