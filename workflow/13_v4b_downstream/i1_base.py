#!/usr/bin/env python3
"""v4B ingest step 1: base event table, pick audit, station inventory, availability and pick timing.

Input: the canonical table written by `seismo catalog normalize` (RUN/work/v4B_normalized_as_received.csv) and the v4B
file as received; the v4B picks; the station list; the v6.1 re-timed pick file (timing comparison only).
Output (private run directory): work/v4B_base.parquet (one row per v4B event, file order, nothing moved or dropped),
checks/pick_audit.json, checks/station_inventory.csv, checks/picks_per_network_month.csv,
checks/pick_timing_vs_v41tc.csv, checks/stage_counts.csv rows.

Per event: surface elevation (km, positive up) at the v4B epicentre from two surfaces, earth_relief 01m bilinear (the
region config's surfaces.topography, sampled with the plugin's own sampler) and the D-B068 merged surface of v6.x
(b4_surface.surface_m); pick counts; nearest picked station and nearest station with an S pick (epicentral km);
share of seafloor stations among the picked ones.

    python i1_base.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import ingest_common as C

sys.path.insert(0, "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/lib")
sys.path.insert(0, str(C.WT / "workflow/10_tomography"))
from seismo_agents.depth import load_grid2d, sample_bilinear  # noqa: E402

FMT = "%Y-%m-%dT%H:%M:%S.%fZ"


def main():
    C.WORK.mkdir(parents=True, exist_ok=True)
    C.CHECKS.mkdir(parents=True, exist_ok=True)
    counts = C.Counts(C.RUN / "counts.csv")
    audit = {"label": C.LABEL}

    # ---------------------------------------------------------------- events
    raw = C.read_genie(C.V4B_EVENTS)
    nz = pd.read_csv(C.WORK / "v4B_normalized_as_received.csv", dtype={"event_id": str}, keep_default_na=False,
                     na_values=[""])
    assert len(raw) == len(nz), (len(raw), len(nz))
    assert (raw.ID.astype(str).values == nz.event_id.values).all(), "normalize changed the row order or ids"
    for a, b in (("latitude", "lat"), ("longitude", "lon"), ("depth(km)", "depth_km")):
        assert np.array_equal(raw[a].values, nz[b].values.astype(float)), f"{a} changed by normalize"
    audit["nulls_before_any_filter"] = {k: int(v) for k, v in raw.isna().sum().items()}
    counts.add("0 read v4B file as received", len(raw), len(raw), "", f"md5 {C.md5(C.V4B_EVENTS)}")
    counts.add("1 seismo catalog normalize", len(raw), len(nz), "",
               "canonical columns; rows preserved (checks/normalize.json); time_format iso fails, ISO8601 used")

    ev = pd.DataFrame({"event_id": raw.ID.values, "raw_ID": raw.raw_ID.values, "time_as_received": raw.datetime.values,
                       "lat": raw.latitude.values, "lon": raw.longitude.values, "depth_km": raw["depth(km)"].values,
                       "magnitude": raw.magnitude.values, "n_P": raw.Num_p_picks.values, "n_S": raw.Num_s_picks.values,
                       "sigma_m": raw["spatial_sigma(m)"].values, "detection_value": raw.detection_value.values})
    t0 = pd.to_datetime(ev.time_as_received, format=FMT, utc=True)
    assert t0.notna().all()

    # ---------------------------------------------------------------- surfaces
    g = load_grid2d(C.SURFACE_GRID, "z", units="m", bbox=(ev.lat.min(), ev.lat.max(), ev.lon.min(), ev.lon.max()))
    ev["surface_km_er01m"] = sample_bilinear(g, ev.lat.values, ev.lon.values)
    import b4_surface as BS
    ev["surface_km_merged"] = BS.surface_m(ev.lon.values, ev.lat.values) / 1000.0
    audit["surface"] = {"er01m_nan": int(ev.surface_km_er01m.isna().sum()),
                        "merged_nan": int(ev.surface_km_merged.isna().sum()),
                        "merged_minus_er01m_km_median": float((ev.surface_km_merged - ev.surface_km_er01m).median()),
                        "merged_minus_er01m_km_absp95": float((ev.surface_km_merged - ev.surface_km_er01m).abs()
                                                              .quantile(.95)),
                        "merged_source": "b4_surface.surface_m (D-B068: GMRT patches, earth_relief 01m elsewhere)"}

    # ---------------------------------------------------------------- picks
    pk = C.read_picks(C.V4B_PICKS)
    n_pk = len(pk)
    audit["picks_rows"] = n_pk
    audit["picks_nulls"] = {k: int(v) for k, v in pk.isna().sum().items()}
    pk["t"] = pd.to_datetime(pk.pick_datetime, format=FMT, utc=True)
    assert pk.t.notna().all()
    o = pd.Series(t0.values, index=ev.event_id.values)          # tz-naive UTC values
    known = pk.event_ID.isin(ev.event_id)
    audit["picks_with_unknown_event"] = int((~known).sum())
    ev_raw = pd.Series(ev.raw_ID.values, index=ev.event_id.values)
    audit["picks_raw_id_mismatch"] = int((pk.raw_event_ID.values != ev_raw.reindex(pk.event_ID).values).sum())
    tt_calc = (pk.t - pd.DatetimeIndex(o.reindex(pk.event_ID).values).tz_localize("UTC")).dt.total_seconds()
    dtt = tt_calc - pk["travel_time(s)"]
    audit["travel_time_minus_pick_minus_origin_s"] = {"abs_max": float(dtt.abs().max()),
                                                      "n_abs_gt_1ms": int((dtt.abs() > 1e-3).sum())}
    tt = pk["travel_time(s)"]
    audit["negative_travel_times"] = {"n_lt_0": int((tt < 0).sum()), "n_lt_-0.5s": int((tt < -0.5).sum()),
                                      "n_events_with_lt_0": int(pk.loc[tt < 0, "event_ID"].nunique()),
                                      "min_s": float(tt.min())}
    amp = pk["amplitude(mm)"]
    audit["amplitudes_mm"] = {"n_nan": int(amp.isna().sum()), "n_le_0": int((amp <= 0).sum()),
                              "n_gt_100": int((amp > 100).sum()), "max": float(amp.max())}
    pp = pk.pick_prob
    audit["pick_prob"] = {"min": float(pp.min()), "max": float(pp.max()), "n_outside_0_1": int(((pp < 0) | (pp > 1)).sum())}
    audit["phases"] = pk.phase.value_counts().to_dict()
    dup = pk.duplicated(["event_ID", "station", "phase"], keep=False)
    audit["duplicate_event_station_phase_rows"] = int(dup.sum())
    npc = pk.groupby(["event_ID", "phase"]).size().unstack(fill_value=0).reindex(ev.event_id, fill_value=0)
    audit["num_p_picks_equal_count"] = int((npc.get("P", 0).values == ev.n_P.values).sum())
    audit["num_s_picks_equal_count"] = int((npc.get("S", 0).values == ev.n_S.values).sum())
    audit["events_without_picks"] = int((~ev.event_id.isin(pk.event_ID)).sum())
    audit["events_with_0_P"] = int((ev.n_P == 0).sum())
    counts.add("2 read v4B picks", n_pk, n_pk, "", f"md5 {C.md5(C.V4B_PICKS)}; {audit['picks_with_unknown_event']} "
               f"picks of unknown events; {audit['events_without_picks']} events without picks")

    # ---------------------------------------------------------------- station inventory
    st = pd.read_csv(C.STATIONS)
    st["sid"] = st.station + "." + st.network
    sti = st.groupby("sid").agg(lat=("lat", "first"), lon=("lon", "first"), elev_m=("elev_m", "first"),
                                seafloor=("seafloor", "first"), epoch_start=("epoch_start", "min"),
                                epoch_end=("epoch_end", lambda s: None if s.isna().any() else s.max()),
                                n_epochs=("epoch_start", "size"), lat_spread=("lat", lambda s: s.max() - s.min()))
    pst = pk.groupby("station").agg(n_picks=("t", "size"), first=("t", "min"), last=("t", "max"),
                                    n_events=("event_ID", "nunique"))
    inv = pst.join(sti, how="outer")
    inv["has_picks"] = inv.n_picks.notna()
    inv["has_metadata"] = inv.lat.notna()
    es = pd.to_datetime(inv.epoch_start, utc=True)
    ee = pd.to_datetime(inv.epoch_end.where(inv.epoch_end.astype(str) < "2100"), utc=True) + pd.Timedelta(days=1)
    inv["picks_before_epoch"] = inv.has_picks & inv.has_metadata & (inv["first"] < es)
    inv["picks_after_epoch"] = inv.has_picks & inv.has_metadata & ee.notna() & (inv["last"] >= ee)
    inv.index.name = "station"
    inv.to_csv(C.CHECKS / "station_inventory.csv")
    audit["stations"] = {"with_picks": int(inv.has_picks.sum()), "in_station_list": int(inv.has_metadata.sum()),
                         "picks_but_no_metadata": int((inv.has_picks & ~inv.has_metadata).sum()),
                         "picks_no_metadata_list": sorted(inv.index[inv.has_picks & ~inv.has_metadata])[:200],
                         "picks_no_metadata_n_picks": int(inv.loc[inv.has_picks & ~inv.has_metadata, "n_picks"].sum()),
                         "metadata_but_no_v4B_picks": int((~inv.has_picks & inv.has_metadata).sum()),
                         "picks_outside_epoch_stations": int((inv.picks_before_epoch | inv.picks_after_epoch).sum()),
                         "stations_moving_between_epochs": int((inv.lat_spread.fillna(0) > 1e-3).sum()),
                         "note": "the station list is the ELEP pick runs' list (ver5 + v6), not response metadata: "
                                 "instrument responses are not checked here (no waveforms are read in this stage)"}

    # ---------------------------------------------------------------- availability: picks per network per month
    pk["net"] = pk.station.str.split(".").str[-1]
    pk["month"] = pk.t.dt.strftime("%Y-%m")
    nm = pk.groupby(["net", "month"]).size().rename("n_picks").reset_index()
    full = pd.MultiIndex.from_product([nm.net.unique(), pd.period_range("2010-01", "2016-12", freq="M").astype(str)],
                                      names=["net", "month"])
    nm = nm.set_index(["net", "month"]).reindex(full, fill_value=0).reset_index()
    med = nm[nm.n_picks > 0].groupby("net").n_picks.median()
    nm["net_median_active_month"] = nm.net.map(med)
    nm["below_10pct_of_median"] = nm.n_picks < 0.1 * nm.net_median_active_month
    nm.to_csv(C.CHECKS / "picks_per_network_month.csv", index=False)
    stmon = pk.groupby(["station", "month"]).size().rename("n_picks").reset_index()
    stmon.to_csv(C.CHECKS / "picks_per_station_month.csv", index=False)
    audit["availability"] = {"networks": int(nm.net.nunique()),
                             "network_months_below_10pct_of_median": int(nm.below_10pct_of_median.sum()),
                             "note": "gaps in picks look like rate changes: see checks/picks_per_network_month.csv; "
                                     "known: 2016 onshore not picked (v4 audit 11-21), NC 2010-11/2016 pick gap"}

    # ---------------------------------------------------------------- per-event station geometry
    pk = pk.join(sti[["lat", "lon", "elev_m", "seafloor"]].rename(columns=lambda c: "st_" + c), on="station")
    el = ev.set_index("event_id")
    pk["dist_km"] = C.haversine_km(el.lat.reindex(pk.event_ID).values, el.lon.reindex(pk.event_ID).values,
                                   pk.st_lat.values, pk.st_lon.values)
    gsta = pk.groupby("event_ID")
    per = pd.DataFrame({"n_picks": gsta.size(), "n_sta": gsta.station.nunique(),
                        "dist_min_km": gsta.dist_km.min(), "dist_med_km": gsta.dist_km.median(),
                        "n_picks_no_station_coords": gsta.st_lat.apply(lambda s: int(s.isna().sum()))})
    per["dist_min_S_km"] = pk[pk.phase == "S"].groupby("event_ID").dist_km.min()
    per["n_neg_tt"] = (pk["travel_time(s)"] < 0).groupby(pk.event_ID).sum()      # picks before the v4B origin time
    per["min_tt_s"] = gsta["travel_time(s)"].min()
    sf = pk.drop_duplicates(["event_ID", "station"])
    per["share_seafloor_sta"] = sf.groupby("event_ID").st_seafloor.mean()
    per["n_seafloor_sta"] = sf.groupby("event_ID").st_seafloor.sum()
    ev = ev.join(per, on="event_id")
    audit["events_dist_min_nan"] = int(ev.dist_min_km.isna().sum())

    # ---------------------------------------------------------------- pick timing: v4B pick times vs v6.1 re-timed picks
    tc = C.read_picks(C.V61_PICKS_TC, usecols=lambda c: c.strip() in (
        "raw_event_ID", "pick_datetime", "station", "phase", "timing_correction_s", "clock_correction_s",
        "total_correction_s", "clock_epoch"))
    tc = tc.dropna(subset=["raw_event_ID"])
    tc["raw_event_ID"] = tc.raw_event_ID.astype(np.int64)
    tc["t_tc"] = pd.to_datetime(tc.pick_datetime, format=FMT, utc=True)
    tc = tc.drop_duplicates(["raw_event_ID", "station", "phase"], keep=False)
    m = pk[["raw_event_ID", "station", "phase", "t", "net", "month"]].merge(
        tc[["raw_event_ID", "station", "phase", "t_tc", "total_correction_s", "timing_correction_s",
            "clock_correction_s"]], on=["raw_event_ID", "station", "phase"], how="left")
    m["d_v4b_minus_tc_s"] = (m.t - m.t_tc).dt.total_seconds()
    m["d_v4b_minus_tc_uncorrected_s"] = m.d_v4b_minus_tc_s + m.total_correction_s   # v4B minus the original ver6 time
    ok = m.t_tc.notna()
    big = ok & (m.total_correction_s.abs() > 0.005)
    tsum = m[ok].assign(corr_gt5ms=m.total_correction_s.abs() > 0.005,
                        corr_gt100ms=m.total_correction_s.abs() > 0.1,
                        v4b_eq_original=m.d_v4b_minus_tc_uncorrected_s.abs() < 5e-4,
                        v4b_eq_corrected=m.d_v4b_minus_tc_s.abs() < 5e-4)
    tab = tsum.groupby("net").agg(n_matched=("t", "size"), n_corr_gt5ms=("corr_gt5ms", "sum"),
                                  n_corr_gt100ms=("corr_gt100ms", "sum"), max_abs_corr_s=(
                                      "total_correction_s", lambda s: float(s.abs().max())),
                                  n_v4b_equals_original=("v4b_eq_original", "sum"),
                                  n_v4b_equals_corrected=("v4b_eq_corrected", "sum")).reset_index()
    tab.to_csv(C.CHECKS / "pick_timing_vs_v41tc.csv", index=False)
    audit["pick_timing"] = {
        "v4B_picks": len(pk), "matched_to_v41tc_by_raw_station_phase": int(ok.sum()),
        "not_matched": int((~ok).sum()),
        "matched_with_correction_gt_5ms": int(big.sum()),
        "of_those_v4B_equals_original_time": int((big & (m.d_v4b_minus_tc_uncorrected_s.abs() < 5e-4)).sum()),
        "of_those_v4B_equals_corrected_time": int((big & (m.d_v4b_minus_tc_s.abs() < 5e-4)).sum()),
        "max_abs_correction_s_on_v4B_picks": float(m.loc[ok, "total_correction_s"].abs().max()),
        "events_with_a_pick_correction_gt_0.1s": int(m.loc[ok & (m.total_correction_s.abs() > 0.1), "raw_event_ID"]
                                                     .nunique()),
        "note": "v6.1 picks = ver6 picks re-timed from short reads (D-B072/D-B075, day-merge sample-count drift of the "
                "UW analog channels) plus the MH07/MG07.XD clock corrections (D-B090). Where v4B equals the original "
                "time, v4B carries the uncorrected drift. Not corrected here (no data are edited in this stage)."}
    ev_has_big = m[ok & (m.total_correction_s.abs() > 0.1)].groupby("raw_event_ID").size()
    ev["n_picks_drift_gt_0p1s_uncorrected"] = ev.raw_ID.map(ev_has_big).fillna(0).astype(int)

    ev.to_parquet(C.WORK / "v4B_base.parquet")
    C.write_json(C.CHECKS / "pick_audit.json", audit)
    counts.add("3 base table (surfaces, pick geometry, timing comparison)", len(raw), len(ev), "",
               "no row moved or dropped; work/v4B_base.parquet")
    for k in ("negative_travel_times", "amplitudes_mm", "stations", "pick_timing"):
        print(k, {kk: vv for kk, vv in audit[k].items() if kk != "picks_no_metadata_list"})
    print({k: audit[k] for k in ("picks_with_unknown_event", "picks_raw_id_mismatch", "events_without_picks",
                                 "duplicate_event_station_phase_rows", "num_p_picks_equal_count",
                                 "num_s_picks_equal_count", "travel_time_minus_pick_minus_origin_s", "surface")})


if __name__ == "__main__":
    main()
