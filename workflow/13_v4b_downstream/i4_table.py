#!/usr/bin/env python3
"""v4B ingest step 4: the canonical v4B event table with segments, surface and deep-bound flags, the v6.1 join by
raw_ID, and the rule-based non-earthquake flags recomputed on every v4B row.

Draft, exploratory, v4B not gated. Nothing is moved, clamped or dropped: every row in is a row out, in the
order of the file as received. Flags only (CONSTITUTION A3).

Columns (canonical names of plugin docs/DESIGN.md 3.4 where one exists):
  event_id (v4B ID), raw_ID (GENIE association id, the join key), time (UTC ISO, after the documented +1 day fix of
  21 events), time_as_received, time_fix, lat, lon, depth_km and raw_depth_km (v4B depth as given, never changed),
  depth_datum ("unknown (assumed below sea level)"), spatial_sigma_m (GraphDD spatial_sigma, metres, definition not
  documented) and spatial_sigma_km, n_P, n_S, n_phase, n_sta, dist_min_km, dist_min_S_km, detection_value,
  magnitude, mag_type ("v4B GENIE magnitude (scale not documented)"), region_v4B (a2_parse_hyp box rules on the v4B
  epicentre), seg / seg_type (pb_common.assign_segments, boundaries v2 D-B117, on v4B epicentres; depth read below sea
  level, R1) and seg_R2 (depth read below the surface), surface_km (D-B068 merged surface, km, positive up),
  above_surface_R1 / _R2 and heights, deep_bound_R1 / _R2 (beyond, within, no_bound, not_applicable), unit (R1).
  v61_*: catalog v6.1 columns joined by raw_ID (v61_joined False = "not evaluated": no v6.1 row; never "no flag").
  Rule-based flags on every row (flag_rule_*), and event_flag_v4b = union of the rule flags and the v6.1 event_flag,
  with event_flag_v4b_sources naming the source of every token.

Rule-based flags (written here before computing them; the parameters are those of the region config local_rules and
of the v6.x code, not tuned):
  * quarry_blast_likely (D-B071, local rule texada_quarry_box) and anss_<type> (D-B071, ComCat non-earthquakes within
    3 s and 20 km): b4_catalog.flags, the v6.x matcher itself, on the v4B epicentre and the fixed origin time; ComCat
    file data/tomo_v1/ref_models/comcat_nonquake_2010-2016.csv (the matcher's file; data/magnitude_v4/anss_2010-16.csv
    lacks most event types, its README says, and is reported as a sensitivity only).
  * analog_test_signal (D-B108, local rule msh_analog_test_signal): v4B epicentre in the MSH box (46.05-46.30 N,
    122.35-122.10 W), origin on a Wednesday between 11:30 and 13:00 America/Los_Angeles, and at least one v4B pick on
    HSR.UW, EDM.UW or STD.UW. Variants for the agreement table only: two or more of the three stations; the timing
    class T and guard G of the v6.1 rule (RULE.md: >= 3 picks and >= 50 % of the event's picks on the 25 signal
    stations inside the v6.1 pulse windows, <= 3 picks on other stations), without its waveform test.

Outputs: RUN/v4B_events.parquet, RUN/flag_join_summary.csv, RUN/flag_agreement.csv, RUN/checks/membership_*.csv,
RUN/checks/new_events_summary.csv, counts rows.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import ingest_common as C

sys.path.insert(0, str(C.WT / "workflow/10_tomography"))
sys.path.insert(0, str(C.WT / "workflow/11_paper_plan"))
import b4_catalog as BC  # noqa: E402
import pb_common as PB  # noqa: E402

FMT = "%Y-%m-%dT%H:%M:%S.%fZ"
MSH_BOX = dict(lat=(46.05, 46.30), lon=(-122.35, -122.10))   # region config msh_analog_test_signal geometry
MSH_STA = ["HSR.UW", "EDM.UW", "STD.UW"]
S1_SEGMENTS = ["BL", "GR", "GP", "MFZ", "MTJ", "GS", "AX", "JR", "EXP", "MSH"]


def tokens(s):
    return [x for x in str(s).split(";") if x and x != "nan"]


def main():
    counts = C.Counts(C.RUN / "counts.csv")
    b = pd.read_parquet(C.WORK / "v4B_base.parquet")
    d = pd.read_parquet(C.WORK / "v4B_diag.parquet")
    tf = pd.read_parquet(C.WORK / "v4B_timefix.parquet")
    assert (b.event_id.values == d.event_id.values).all() and (b.event_id.values == tf.event_id.values).all()
    n = len(b)
    t = pd.DataFrame({
        "event_id": b.event_id.astype(np.int64), "raw_ID": b.raw_ID.astype(np.int64), "time": tf.time.values,
        "time_as_received": b.time_as_received.values, "time_fix": tf.time_fix.values,
        "lat": b.lat.values, "lon": b.lon.values, "depth_km": b.depth_km.values, "raw_depth_km": b.depth_km.values,
        "depth_datum": "unknown (assumed below sea level)",
        "spatial_sigma_m": b.sigma_m.values, "spatial_sigma_km": b.sigma_m.values / 1000.0,
        "n_P": b.n_P.values, "n_S": b.n_S.values, "n_phase": (b.n_P + b.n_S).values, "n_sta": b.n_sta.values,
        "dist_min_km": b.dist_min_km.values, "dist_min_S_km": b.dist_min_S_km.values,
        "detection_value": b.detection_value.values, "magnitude": b.magnitude.values,
        "mag_type": "v4B GENIE magnitude (scale not documented)",
        "n_neg_travel_times": b.n_neg_tt.values, "min_travel_time_s": b.min_tt_s.values,
        "n_picks_drift_gt_0p1s_uncorrected": b.n_picks_drift_gt_0p1s_uncorrected.values,
        "surface_km": b.surface_km_merged.values, "surface_km_er01m": b.surface_km_er01m.values})
    for c in ["region_v4B", "offshore", "z_bsf_R1", "z_bsf_R2", "above_surface_R1", "above_surface_R2",
              "height_above_R1_km", "height_above_R2_km", "above_sea_level_R1", "in_water_column_R1",
              "above_surface_R1_er01m", "unit_R1", "unit_type_R1", "unit_R2", "unit_type_R2", "age_myr",
              "deep_bound_R1", "deep_bound_R2", "T_hsc_C_R1", "T_gdh1_C_R1", "T_hsc_C_R2", "T_gdh1_C_R2"]:
        t[c] = d[c].values
    t["unit"] = t.unit_R1
    t["t"] = pd.to_datetime(t.time, format=FMT, utc=True)

    # ------------------------------------------------------------------ segments (pb_common, boundaries v2, D-B117)
    sg = PB.assign_segments(t.assign(depth=t.depth_km, region=t.region_v4B)[["lon", "lat", "depth", "region"]])
    t["seg"], t["seg_type"] = sg.seg.values, sg.seg_type.values
    t["slab_km"], t["rel_slab_km_R1"] = sg.slab_km.values, sg.rel_slab.values
    sg2 = PB.assign_segments(t.assign(depth=t.depth_km - t.surface_km, region=t.region_v4B)[
        ["lon", "lat", "depth", "region"]])
    t["seg_R2"] = sg2.seg.values
    assert (t.seg != "").all()
    counts.add("5 segments (pb_common.assign_segments, v4B epicentres)", n, n, int((t.seg != t.seg_R2).sum()),
               "n_flagged = events whose segment differs between the two depth readings")

    # ------------------------------------------------------------------ v6.1 join by raw_ID (EXP-242)
    assert C.md5(C.V61) == C.V61_MD5
    v = pd.read_csv(C.V61, low_memory=False, usecols=[
        "ID", "raw_ID", "loc_source", "tier", "event_flag", "review_problems", "review_not_earthquake", "region",
        "M", "M_type", "lat", "lon", "depth", "time", "above_surface"])
    nv = len(v)
    v_null_raw = int(v.raw_ID.isna().sum())
    v = v[v.raw_ID.notna()].astype({"raw_ID": np.int64})
    assert v.raw_ID.is_unique
    vv = v.rename(columns={c: f"v61_{c}" for c in v.columns if c != "raw_ID"})
    t = t.merge(vv, on="raw_ID", how="left", validate="one_to_one")
    assert len(t) == n
    t["v61_joined"] = t.v61_ID.notna()
    t["v61_P1"] = pd.array(np.where(t.v61_joined, t.v61_review_problems.fillna("").astype(str).str.contains("P1"),
                                    pd.NA), dtype="boolean")
    t["v61_flag_state"] = np.where(~t.v61_joined, "not evaluated (no v6.1 row)",
                                   np.where(t.v61_event_flag.fillna("").astype(str) != "", "flagged", "no flag"))
    t["v61_tier"] = t.v61_tier.where(t.v61_joined, "not evaluated")
    v61_not_in_v4b = v[~v.raw_ID.isin(t.raw_ID)]
    counts.add("6 join v6.1 by raw_ID", n, n, int((~t.v61_joined).sum()),
               f"{int(t.v61_joined.sum())} joined, {int((~t.v61_joined).sum())} not evaluated (no v6.1 row); "
               f"v6.1 rows {nv}: {v_null_raw} without raw_ID (v4.1 additions), {len(v61_not_in_v4b)} not in v4B")

    # membership summary after the join, by region, segment, flag type and source
    t["source"] = np.where(t.v61_joined, "shared with v6.1 (raw_ID)", "new in v4B (no v6.1 row)")
    rows = []
    for by in (["source"], ["source", "region_v4B"], ["source", "seg"]):
        g = t.groupby(by)
        s = pd.DataFrame({"n": g.size(), "n_v61_flagged": g.apply(lambda x: int((x.v61_flag_state == "flagged").sum())),
                          "n_v61_no_flag": g.apply(lambda x: int((x.v61_flag_state == "no flag").sum())),
                          "n_not_evaluated": g.apply(lambda x: int((x.v61_flag_state.str.startswith("not")).sum())),
                          "n_v61_P1": g.apply(lambda x: int(x.v61_P1.fillna(False).sum())),
                          "n_v61_tier_ABC": g.apply(lambda x: int(x.v61_tier.isin(["A", "B", "C"]).sum()))}).reset_index()
        s.insert(0, "grouping", "+".join(by))
        rows.append(s)
    ftype = t.loc[t.v61_joined].assign(tok=t.v61_event_flag.map(tokens)).explode("tok")
    ft = ftype[ftype.tok.notna()].groupby(["tok"]).size().rename("n").reset_index().rename(columns={"tok": "flag_type"})
    ft.insert(0, "grouping", "v6.1 event_flag token (shared events)")
    ft["source"] = "shared with v6.1 (raw_ID)"
    tier = t.groupby(["source", "v61_tier"]).size().rename("n").reset_index()
    tier.insert(0, "grouping", "source+v61_tier")
    nv_reg = v61_not_in_v4b.groupby("region").size().rename("n").reset_index().rename(columns={"region": "region_v4B"})
    nv_reg.insert(0, "grouping", "v6.1 rows not in v4B, by v6.1 region (v4 epicentre)")
    nv_reg["source"] = "v6.1 only"
    summ = pd.concat(rows + [ft, tier, nv_reg], ignore_index=True)
    summ.insert(0, "label", C.LABEL)
    summ.to_csv(C.RUN / "flag_join_summary.csv", index=False)
    assert int((t.v61_flag_state == "not evaluated (no v6.1 row)").sum()) == int((~t.v61_joined).sum())
    print(summ[summ.grouping.isin(["source", "v6.1 event_flag token (shared events)", "source+v61_tier"])].to_string())

    # ------------------------------------------------------------------ rule-based flags on every row
    c = pd.DataFrame({"time": t.time.values, "lat": t.lat.values, "lon": t.lon.values, "region": t.region_v4B.values,
                      "dist_min": t.dist_min_km.values})
    _, f = BC.flags(c)                                          # Texada + ANSS, the v6.x matcher (b4_catalog.py)
    t["flag_rule_texada"] = [("quarry_blast_likely" in tokens(x)) for x in f]
    t["flag_rule_anss"] = [";".join(k for k in tokens(x) if k.startswith("anss_")) for x in f]
    # sensitivity: the same matcher with data/magnitude_v4/anss_2010-16.csv (non-earthquake types only)
    a = pd.read_csv(C.ANSS)
    a = a[a.type.ne("earthquake")]
    tmp = C.WORK / "anss_2010-16_nonquake_for_matcher.csv"
    pd.DataFrame({"type": a.type, "t": pd.to_datetime(a.time, utc=True, format="ISO8601").astype("int64") / 1e9,
                  "lat": a.latitude, "lon": a.longitude}).to_csv(tmp, index=False)
    keep, BC.NONQUAKE = BC.NONQUAKE, tmp
    an2 = BC.anss_nonquake(c, pd.to_datetime(c.time, format="ISO8601", utc=True))
    BC.NONQUAKE = keep
    t["flag_rule_anss_sens_anss2010_16"] = an2

    # D-B108 MSH rule
    pk = C.read_picks(C.V4B_PICKS, usecols=lambda x: x.strip() in ("event_ID", "station", "phase", "pick_datetime"))
    pk["tu"] = pd.to_datetime(pk.pick_datetime, format=FMT, utc=True).astype("int64") / 1e9
    nmsh = pk[pk.station.isin(MSH_STA)].groupby("event_ID").station.nunique()
    t["n_msh_stations"] = t.event_id.map(nmsh).fillna(0).astype(int)
    tl = t.t.dt.tz_convert("America/Los_Angeles")
    mins = tl.dt.hour * 60 + tl.dt.minute
    inbox = t.lat.between(*MSH_BOX["lat"]) & t.lon.between(*MSH_BOX["lon"])
    wed = (tl.dt.weekday == 2) & (mins >= 11 * 60 + 30) & (mins < 13 * 60)
    t["msh_box"], t["msh_wed_window"] = inbox, wed
    t["flag_rule_msh"] = inbox & wed & (t.n_msh_stations >= 1)
    t["flag_rule_msh_2sta"] = inbox & wed & (t.n_msh_stations >= 2)
    # v6.1 timing class T and guard G on the v4B picks (no waveform test)
    S = set(json.loads((C.MSH_WORK / "signal_stations.json").read_text())["signal_stations"])
    W = pd.read_csv(C.MSH_WORK / "windows.csv")
    lo, hi = W.t_lo.to_numpy(float), W.t_hi.to_numpy(float)
    o = np.argsort(lo)
    lo, hi = lo[o], hi[o]
    j = np.searchsorted(lo, pk.tu.values, side="right") - 1
    inwin = (j >= 0) & (pk.tu.values <= hi[np.clip(j, 0, None)])
    pk["on_signal"] = pk.station.isin(S).values & inwin
    pk["nonS"] = ~pk.station.isin(S)
    g = pk.groupby("event_ID")
    tg = pd.DataFrame({"n_tot": g.size(), "n_in": g.on_signal.sum(), "n_nonS": g.nonS.sum()})
    tg = tg.reindex(t.event_id).fillna(0)
    T = (tg.n_in.values >= 3) & (tg.n_in.values >= 0.5 * tg.n_tot.values)
    G = tg.n_nonS.values <= 3
    anyS = pk.assign(isS=pk.station.isin(S)).groupby("event_ID").isS.any()
    scope = inbox.values | anyS.reindex(t.event_id).fillna(False).values.astype(bool)
    t["flag_v61rule_T_G"] = scope & T & G
    t["flag_v61rule_T"] = scope & T

    # ------------------------------------------------------------------ union flag with sources
    ev_flag, ev_src = [], []
    for r in t[["flag_rule_texada", "flag_rule_anss", "flag_rule_msh", "v61_event_flag"]].itertuples(index=False):
        toks = {}
        if r.flag_rule_texada:
            toks.setdefault("quarry_blast_likely", []).append("rule:D-B071 Texada box (region config)")
        for k in tokens(r.flag_rule_anss):
            toks.setdefault(k, []).append("rule:D-B071 ComCat match 3 s 20 km (b4_catalog.py)")
        if r.flag_rule_msh:
            toks.setdefault("analog_test_signal", []).append("rule:D-B108 MSH box Wed 11:30-13:00 + HSR/EDM/STD pick")
        for k in tokens(r.v61_event_flag):
            toks.setdefault(k, []).append("v6.1 event_flag (raw_ID join)")
        ev_flag.append(";".join(sorted(toks)))
        ev_src.append(" | ".join(f"{k}<-{' + '.join(v)}" for k, v in sorted(toks.items())))
    t["event_flag_v4b"] = ev_flag
    t["event_flag_v4b_sources"] = ev_src
    t["is_earthquake_v4b"] = t.event_flag_v4b == ""
    counts.add("7 rule-based flags + union (event_flag_v4b)", n, n, int((~t.is_earthquake_v4b).sum()),
               f"rule texada {int(t.flag_rule_texada.sum())}, rule anss {int((t.flag_rule_anss != '').sum())}, "
               f"rule msh {int(t.flag_rule_msh.sum())}; union incl. v6.1 flags {int((~t.is_earthquake_v4b).sum())}")

    # ------------------------------------------------------------------ agreement with the joined v6.1 flags
    sh = t[t.v61_joined].copy()
    v61t = sh.v61_event_flag.map(tokens)
    rows = []

    def agree(name, rule, v61, note=""):
        rule, v61 = np.asarray(rule, bool), np.asarray(v61, bool)
        n11, n10, n01, n00 = (rule & v61).sum(), (rule & ~v61).sum(), (~rule & v61).sum(), (~rule & ~v61).sum()
        nn = n11 + n10 + n01 + n00
        po = (n11 + n00) / nn
        pe = ((n11 + n10) * (n11 + n01) + (n01 + n00) * (n10 + n00)) / nn ** 2
        rows.append(dict(flag=name, n_shared=int(nn), n_both=int(n11), n_rule_only=int(n10), n_v61_only=int(n01),
                         n_neither=int(n00), kappa=(po - pe) / (1 - pe) if pe < 1 else np.nan,
                         recall_of_v61=n11 / (n11 + n01) if n11 + n01 else np.nan,
                         precision_vs_v61=n11 / (n11 + n10) if n11 + n10 else np.nan, note=note))
    agree("quarry_blast_likely", sh.flag_rule_texada, v61t.map(lambda k: "quarry_blast_likely" in k),
          "same rule; differences come from the epicentre (v4B vs v6.1) and the origin time")
    for k in ["anss_explosion", "anss_quarry_blast", "anss_other_event", "anss_sonic_boom"]:
        agree(k, sh.flag_rule_anss.map(lambda x: k in tokens(x)), v61t.map(lambda z: k in z),
              "same matcher and ComCat file; v4B origins are late (checks/origin_offset.json) against the 3 s window")
    agree("any anss_*", sh.flag_rule_anss != "", v61t.map(lambda z: any(x.startswith("anss_") for x in z)))
    agree("anss_* (sensitivity: anss_2010-16.csv)", pd.Series(sh.flag_rule_anss_sens_anss2010_16).ne(""),
          v61t.map(lambda z: any(x.startswith("anss_") for x in z)), "anss_2010-16.csv lacks most non-earthquake types")
    v61_msh = v61t.map(lambda z: "analog_test_signal" in z)
    agree("analog_test_signal (region-config rule, >= 1 of HSR/EDM/STD)", sh.flag_rule_msh, v61_msh,
          "v6.1 flag = timing + waveform + guard rule (RULE.md, certain class); the region-config rule is coarser")
    agree("analog_test_signal (variant: >= 2 of HSR/EDM/STD)", sh.flag_rule_msh_2sta, v61_msh, "agreement table only")
    agree("analog_test_signal (variant: v6.1 timing T + guard G, no waveform)", sh.flag_v61rule_T_G, v61_msh,
          "agreement table only")
    agree("any flag (union of rules) vs any v6.1 flag", sh.flag_rule_texada | sh.flag_rule_msh | sh.flag_rule_anss.ne(""),
          sh.v61_flag_state.eq("flagged"))
    ag = pd.DataFrame(rows)
    ag.insert(0, "label", C.LABEL)
    ag.to_csv(C.RUN / "flag_agreement.csv", index=False)
    pd.set_option("display.width", 250)
    print(ag.round(3).to_string())
    new = t[~t.v61_joined]
    print("new events: rule flags texada", int(new.flag_rule_texada.sum()), "anss", int((new.flag_rule_anss != "").sum()),
          "msh", int(new.flag_rule_msh.sum()), "msh_T_G", int(new.flag_v61rule_T_G.sum()))

    # ------------------------------------------------------------------ new-events summary (for the proposal)
    ns = new.groupby(["region_v4B", "seg"]).agg(
        n=("event_id", "size"), n_rule_flagged=("is_earthquake_v4b", lambda x: int((~x).sum())),
        n_above_surface_R1=("above_surface_R1", "sum"), n_deep_beyond_R1=("deep_bound_R1", lambda x: int((x == "beyond").sum())),
        median_mag=("magnitude", "median"), median_n_phase=("n_phase", "median"),
        median_sigma_km=("spatial_sigma_km", "median"), median_detection=("detection_value", "median")).reset_index()
    ns.to_csv(C.CHECKS / "new_events_summary.csv", index=False)
    comp = pd.DataFrame({
        "group": ["new (no v6.1 row)", "shared"],
        "n": [len(new), len(sh)],
        "median_magnitude": [new.magnitude.median(), sh.magnitude.median()],
        "median_n_phase": [new.n_phase.median(), sh.n_phase.median()],
        "median_spatial_sigma_km": [new.spatial_sigma_km.median(), sh.spatial_sigma_km.median()],
        "median_detection_value": [new.detection_value.median(), sh.detection_value.median()],
        "pct_above_surface_R1": [100 * new.above_surface_R1.mean(), 100 * sh.above_surface_R1.mean()],
        "n_in_S1_segments": [int(new.seg.isin(S1_SEGMENTS).sum()), int(sh.seg.isin(S1_SEGMENTS).sum())],
        "n_rule_flagged": [int((~new.is_earthquake_v4b).sum()), int((~sh.is_earthquake_v4b).sum())],
        "n_by_year": [new.t.dt.year.value_counts().sort_index().to_dict(), sh.t.dt.year.value_counts().sort_index()
                      .to_dict()]})
    comp.to_csv(C.CHECKS / "new_vs_shared.csv", index=False)
    print(comp.to_string())

    # ------------------------------------------------------------------ write, read back, compare (EXP-196)
    t = t.drop(columns=["t"])
    t.insert(1, "label", C.LABEL)
    out = C.RUN / "v4B_events.parquet"
    t.to_parquet(out, index=False)
    r = pd.read_parquet(out)
    assert len(r) == n and (r.event_id.values == b.event_id.values).all()
    for col in ("lat", "lon", "depth_km", "raw_ID", "magnitude"):
        assert np.array_equal(r[col].values, t[col].values, equal_nan=True), col
    raw = C.read_genie(C.V4B_EVENTS)
    assert np.array_equal(r.lat.values, raw.latitude.values) and np.array_equal(r.depth_km.values, raw["depth(km)"].values)
    changed_time = (r.time != r.time_as_received).sum()
    assert changed_time == (r.time_fix != "").sum() == 21, changed_time
    counts.add("8 write v4B_events.parquet (read back and compared)", n, len(r), int((~r.is_earthquake_v4b).sum()),
               "ids, coordinates, depths, magnitudes identical to the file as received; 21 origin times changed by "
               "the documented +1 day fix only")
    print("written", out, len(r), "columns", len(r.columns))


if __name__ == "__main__":
    main()
