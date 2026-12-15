#!/usr/bin/env python3
"""S1 amendment A3 (RULES_catalog_tests.md section 17): the runner input for catalog v4B.

Reads the ingest table of study 20261207-v4b-downstream (ingest/v4B_events.parquet) and the v4B source CSV as
received, checks that the ingest kept every row, v4B's hypocentres and magnitudes, and only the documented +1 day fix,
and writes one CSV in the v6.1 column layout that s1_common.load_events reads. The A3 event-set rules are applied by
the loader, not here: no row is dropped and no value is changed. MD5SUMS and input_meta.json are written next to it.

Columns written (A3):
  ID, raw_ID             v4B ID and raw_ID (the join to the ingest table is on raw_ID, unique in v4B)
  time                   ingest time (the +1 day fix on the documented 21 events), ISO 8601 UTC
  lat, lon, depth        v4B hypocentre; depth enters no test (the segment rule reads it, RULES 3.3)
  loc_source             "v4B" (every row has a hypocentre)
  tier                   v6.1 tier joined by raw_ID, empty for events new in v4B: a v6.1 location quality
  region                 ingest region label (input of pb_common.assign_segments)
  h_max, h_min           empty: v4B has no error ellipse; the A3 location-error rule is s1_common.SIGMA_LOC_V4B
  event_flag             event_flag_v4b (rule-based flags on every row, union with the joined v6.1 flag)
  review_problems        v6.1 waveform-review problems joined by raw_ID (empty for new events: not evaluated)
  review_not_earthquake  v6.1 review flag joined by raw_ID, written True/False (empty for new events)
  M, ML, M_type          --magnitude v4BM (A3.3): v4B magnitude in M and ML, M_type "Mw" (the A3 reading).
                         --magnitude v61M (A4, the PI's answer of 2026-12-08): the v6.1 magnitude of the same
                         detection: M and M_type from the ingest columns v61_M and v61_M_type, ML the v6.1 ML of the
                         same v6.1 ID (v6.1 release file; its M and M_type must equal the ingest's on every joined
                         row). Events without a v6.1 M (the events new in v4B among them) get none. The v4B magnitude
                         is checked against the source and not written. One scale per input (column mag_source).
  M_unc                  empty (v4B gives none; the runner uses and reports its default)
  above_surface          union of the ingest's v4B above-surface flags (columns above_surface*, both datum readings
                         and the 0.1 km tolerance; v6.1's own v61_above_surface excluded); used by one A3 control
  v61_status             "joined" or "not evaluated" (no v6.1 row); read by control K_shared (A3.8)
  n_p_picks, n_s_picks   v4B Num_p_picks and Num_s_picks as received: the A3.2 quality rule reads their sum
  catalog_version        "v4B": marks the A3 input for s1_common.load_events and s1_run.py
  mag_source             "v4BM" or "v61M" (A4): the magnitude source, checked by s1_run.py against the PI's decision;
                         a v4BM input is the primary arm of the minimal-design swarm share (D-B205, label
                         s1_common.V4B_LABEL_V4BM_DB205 in input_meta.json)
  v61_ID                 the v6.1 ID of the joined detection, empty for events new in v4B (A4 revision, reviews R6 and
                         R12): s1_run.py checks a v61M input's M, M_type and ML against the registered v6.1 release
  seg_depth_R2           A4.7 diagnostic, read by no test: the segment with the depth below the local surface (ingest
                         seg_R2, reading R2); empty if the ingest has none
  seg_depth_v61          A4.7 diagnostic: the segment from the v4B epicentre and region with the v6.1 depth of the same
                         detection (pb_common.assign_segments); events without a v6.1 row get the no-depth label

Run (project pixi environment), only from a committed script (A3.7; s1_run.py refuses an input whose input_meta.json
says script_uncommitted true or names a commit other than the runner's):
  python s1_v4b_input.py --parquet .../ingest/v4B_events.parquet --out-dir .../s1_v4b/input --magnitude v61M
v4B is private (McBrearty, unpublished): the output folder must be outside every git work tree. The v4B-derived values
the script checks (source md5, number of +1 day fixes) are read from the private A3_registry.json, not kept in git
(RULES A3, D6).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import s1_common as C

HERE = Path(__file__).resolve().parent
SOURCE = "/home/mdenolle/cascadia_obs_ensemble/data/catalog_v4B/Cascadia_relocated_file_ver_2.csv"
V61 = "/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv"       # v6.1 release (A4: ML of a v61M input)
# private registry of the v4B-derived values (source md5, n_shift = events dated one day early, utils/fix_catalog_v4.py)
REGISTRY = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/s1_v4b/A3_registry.json")
OUT_NAME = "v4B_s1_input.csv"
# ingest column names, first match wins (the ingest table is described in the study's ingest/ README)
CAND = dict(raw_id=["raw_ID", "raw_id"], time=["time", "time_fixed", "datetime"], lat=["lat", "latitude"],
            lon=["lon", "longitude"], depth=["depth_km", "depth", "depth(km)"], mag=["magnitude", "M", "mag"],
            region=["region", "region_v4B"], flag=["event_flag_v4b"], tier=["v61_tier"], rp=["v61_review_problems"],
            rne=["v61_review_not_earthquake"], v61flag=["v61_event_flag"], segment=["segment", "seg"],
            joined=["v61_joined", "in_v61", "v61_ID", "v61_id"], v61_m=["v61_M"], v61_mt=["v61_M_type"],
            v61_id=["v61_ID", "v61_id"], v61_depth=["v61_depth"], seg_r2=["seg_R2"])
REQUIRED = ("raw_id", "time", "lat", "lon", "depth", "mag", "region", "flag", "tier", "rp")
# region labels of the v6.1 catalog: the labels pb_common.assign_segments reads (RULES 3.3)
REGIONS = {"Axial", "Blanco", "Cascades", "Endeavour", "Explorer", "Gorda", "JdF ridge/plate", "Mendocino",
           "Offshore forearc", "Other onshore", "Puget/Georgia"}
EMPTY = {"", "nan", "none", "false", "not evaluated", "<na>"}


def pick(df, key):
    return next((c for c in CAND[key] if c in df.columns), None)


def blank(s: pd.Series) -> pd.Series:
    """True where a flag or label is empty (NaN, '', False, 'not evaluated')."""
    if s.dtype == bool:
        return ~s
    return s.isna() | s.astype(str).str.strip().str.lower().isin(EMPTY)


def read_source(path):
    s = pd.read_csv(path, skipinitialspace=True)
    s.columns = [c.strip() for c in s.columns]
    return s


def in_git(path) -> bool:
    p = Path(path)
    while not p.exists():
        p = p.parent
    r = subprocess.run(["git", "-C", str(p), "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True)
    return r.stdout.strip() == "true"


def registry(path=REGISTRY) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"no A3 registry {p} (private; RULES A3.7)")
    return json.loads(p.read_text())


def v61_magnitudes(q, col, v61):
    """A4: M, M_type and ML of a v61M input. M and M_type are the ingest's v61_M and v61_M_type; ML is the v6.1 ML of
    the same v6.1 ID. Refuses unless the v6.1 release file has the ingest's M and M_type on every joined row, and no
    row without a v6.1 ID has a v6.1 M."""
    miss = [k for k in ("v61_m", "v61_mt", "v61_id") if col[k] is None]
    if miss:
        raise SystemExit(f"--magnitude v61M: the ingest table lacks {[CAND[k] for k in miss]} (A4)")
    vid = pd.to_numeric(q[col["v61_id"]], errors="coerce")
    m = pd.to_numeric(q[col["v61_m"]], errors="coerce").to_numpy(float)
    mt = q[col["v61_mt"]].astype(object).where(~blank(q[col["v61_mt"]]), np.nan)
    if (vid.isna().to_numpy() & np.isfinite(m)).any():
        raise SystemExit("--magnitude v61M: a row without a v6.1 ID has a v6.1 magnitude (A4)")
    if vid.dropna().ne(vid.dropna().round()).any():
        raise SystemExit("--magnitude v61M: v6.1 IDs that are not integers (A4)")
    V = pd.read_csv(v61, usecols=["ID", "M", "M_type", "ML"], low_memory=False).set_index("ID")
    j = vid.notna().to_numpy()
    ids = vid[j].astype("int64").to_numpy()
    if not np.isin(ids, V.index.to_numpy()).all():
        raise SystemExit(f"--magnitude v61M: {int((~np.isin(ids, V.index.to_numpy())).sum())} v6.1 IDs of the "
                         f"ingest are not in {v61} (A4)")
    Vj = V.loc[ids]
    vm = Vj.M.to_numpy(float)
    if not (np.array_equal(np.isnan(vm), np.isnan(m[j])) and
            np.allclose(vm[~np.isnan(vm)], m[j][~np.isnan(vm)], rtol=0, atol=1e-9)):
        raise SystemExit("--magnitude v61M: the ingest's v61_M differs from M of the v6.1 release (A4)")
    if not (Vj.M_type.astype(object).where(Vj.M_type.notna(), "").to_numpy()
            == mt[j].where(mt[j].notna(), "").to_numpy()).all():
        raise SystemExit("--magnitude v61M: the ingest's v61_M_type differs from M_type of the v6.1 release (A4)")
    ml = np.full(len(q), np.nan)
    ml[j] = Vj.ML.to_numpy(float)
    return m, mt.to_numpy(), ml


def build(parquet, source=SOURCE, source_md5=None, n_shift=None, magnitude=C.MAG_V4BM, v61=V61):
    """Return (runner-input frame, checks dict). Raises SystemExit when a check fails (nothing is written then).
    source_md5: the md5 the source must have (None: not checked, tests only); n_shift: the number of +1 day fixes;
    magnitude: C.MAG_V4BM (A3.3, v4B M) or C.MAG_V61M (A4, v6.1 M of the same detection; v61: the v6.1 release)."""
    if n_shift is None:
        raise SystemExit("n_shift is required (A3_registry.json)")
    if magnitude not in C.MAG_SOURCES:
        raise SystemExit(f"magnitude must be one of {sorted(C.MAG_SOURCES)} (A4)")
    m_src = C.md5(source)
    if source_md5 and m_src != source_md5:
        raise SystemExit(f"source {source} md5 {m_src} is not the A3 md5 {source_md5}")
    q = pd.read_parquet(parquet) if str(parquet).endswith(".parquet") else pd.read_csv(parquet, low_memory=False)
    col = {k: pick(q, k) for k in CAND}
    miss = [k for k in REQUIRED if col[k] is None]
    if miss:
        raise SystemExit(f"ingest table lacks {miss} (candidates: {[CAND[k] for k in miss]})")
    # v4B above-surface flags of the ingest (both datum readings and the 0.1 km tolerance); v61_* is v6.1's own flag
    asf = [c for c in q.columns if "above_surf" in c.lower() and not c.lower().startswith("v61_")]
    if not asf and "flags" not in q.columns:
        raise SystemExit("ingest table has no above-surface flag column")
    src = read_source(source)
    for k in ("Num_p_picks", "Num_s_picks"):
        if k not in src:
            raise SystemExit(f"source lacks {k} (A3.2 quality rule)")
        v = pd.to_numeric(src[k], errors="coerce")
        if (v.dropna() < 0).any() or not np.allclose(v.dropna(), np.round(v.dropna())):
            raise SystemExit(f"{k}: values other than non-negative integers")
    if not (q[col["raw_id"]].is_unique and src.raw_ID.is_unique):
        raise SystemExit("raw_ID is not unique in the ingest table or the source")
    if len(q) != len(src) or not q[col["raw_id"]].isin(src.raw_ID).all():
        raise SystemExit(f"ingest rows {len(q)} do not match the source rows {len(src)} one to one")
    s = src.set_index("raw_ID").loc[q[col["raw_id"]].values]
    # the ingest keeps v4B's hypocentres and magnitudes and moves only the 21 documented origin times by +1 day
    for k, sc in (("lat", "latitude"), ("lon", "longitude"), ("depth", "depth(km)")):
        d = np.abs(q[col[k]].to_numpy(float) - s[sc].to_numpy(float))
        if not np.all(d < 1e-9):
            raise SystemExit(f"{k} differs from the v4B source in {int((~(d < 1e-9)).sum())} rows")
    mq, ms = q[col["mag"]].to_numpy(float), s["magnitude"].to_numpy(float)
    if not np.array_equal(np.isnan(mq), np.isnan(ms)) or not np.allclose(mq[~np.isnan(mq)], ms[~np.isnan(ms)],
                                                                         rtol=0, atol=1e-12):
        raise SystemExit("magnitude differs from the v4B source")
    tq = pd.to_datetime(q[col["time"]], utc=True, format="ISO8601") if q[col["time"]].dtype == object \
        else pd.to_datetime(q[col["time"]], utc=True)
    ts = pd.to_datetime(s["datetime"].astype(str).str.strip(), utc=True, format="ISO8601")
    dt = (tq.reset_index(drop=True) - ts.reset_index(drop=True)).dt.total_seconds().to_numpy()
    shifted = np.abs(dt - 86400.0) < 1e-3
    same = np.abs(dt) < 1e-3
    if int(shifted.sum()) != n_shift or int(same.sum()) != len(q) - n_shift:
        raise SystemExit(f"origin times: {int(shifted.sum())} rows moved by +1 day (expected {n_shift}), "
                         f"{int((~shifted & ~same).sum())} rows moved otherwise")
    bad_reg = ~q[col["region"]].isin(REGIONS)
    if bad_reg.any():
        raise SystemExit(f"{int(bad_reg.sum())} rows have a region label outside the v6.1 set {sorted(REGIONS)}")
    flag = q[col["flag"]]
    if col["v61flag"] and (~blank(q[col["v61flag"]]) & blank(flag)).any():
        raise SystemExit("event_flag_v4b misses a joined v6.1 flag (it must be their union)")
    if asf:
        above = np.zeros(len(q), bool)
        for c in asf:
            above |= q[c].astype(str).str.strip().str.lower().isin({"true", "1", "1.0"}).to_numpy()
    else:
        above = q["flags"].fillna("").astype(str).str.contains("above_surface").to_numpy()
    if col["joined"] and q[col["joined"]].dtype == bool:
        joined = q[col["joined"]].to_numpy()
    elif col["joined"]:
        joined = (~q[col["joined"]].isna()).to_numpy()
    else:
        joined = ~(blank(q[col["tier"]]) & blank(q[col["rp"]])).to_numpy()
    if (~joined & ~blank(q[col["tier"]]).to_numpy()).any():
        raise SystemExit("a row without a v6.1 join has a v6.1 tier")

    def keep_or_nan(c):
        v = q[c].astype(object).where(~blank(q[c]), np.nan) if c else pd.Series(np.nan, index=q.index)
        return v.to_numpy()

    def truth(c):
        """A v6.1 yes/no review flag as 'True'/'False' text (the loader removes 'true'); NaN when not evaluated."""
        if not c:
            return np.full(len(q), np.nan, object)
        s = q[c]
        if s.dtype == bool or pd.api.types.is_numeric_dtype(s):
            x = pd.to_numeric(s, errors="coerce")
            if not x.dropna().isin([0, 1]).all():
                raise SystemExit(f"{c}: numeric values other than 0 and 1")
            return x.map({1.0: "True", 0.0: "False"}).astype(object).to_numpy()   # NaN stays NaN
        return keep_or_nan(c)
    if magnitude == C.MAG_V61M:                 # A4: the v6.1 magnitude of the same detection; v4B M not written
        m_out, mt_out, ml_out = v61_magnitudes(q, col, v61)
    else:                                       # A3.3: the v4B magnitude, read as Mw
        m_out, mt_out, ml_out = mq, "Mw", mq
    seg_r2 = q[col["seg_r2"]].astype(object).to_numpy() if col["seg_r2"] else np.full(len(q), np.nan, object)
    v61id = (pd.to_numeric(q[col["v61_id"]], errors="coerce").round().astype("Int64").array if col["v61_id"]
             else pd.array([pd.NA] * len(q), dtype="Int64"))
    if col["v61_depth"]:                        # A4.7: v4B epicentre and region, v6.1 depth of the same detection
        z61 = pd.DataFrame({"lat": q[col["lat"]].to_numpy(float), "lon": q[col["lon"]].to_numpy(float),
                            "depth": pd.to_numeric(q[col["v61_depth"]], errors="coerce").to_numpy(float),
                            "region": q[col["region"]].to_numpy()})
        seg_z61 = C.PB.assign_segments(z61).seg.to_numpy()
    else:
        seg_z61 = np.full(len(q), np.nan, object)
    out = pd.DataFrame({
        "ID": s["ID"].to_numpy(), "raw_ID": q[col["raw_id"]].to_numpy(),
        "time": tq.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ").to_numpy(),
        "lat": q[col["lat"]].to_numpy(float), "lon": q[col["lon"]].to_numpy(float),
        "depth": q[col["depth"]].to_numpy(float), "loc_source": "v4B", "tier": keep_or_nan(col["tier"]),
        "region": q[col["region"]].to_numpy(), "h_max": np.nan, "h_min": np.nan,
        "event_flag": (pd.Series("flagged_v4b", index=q.index) if flag.dtype == bool
                       else flag.astype(str).str.strip()).astype(object).where(~blank(flag), np.nan).to_numpy(),
        "review_problems": keep_or_nan(col["rp"]), "review_not_earthquake": truth(col["rne"]),
        "M": m_out, "M_type": mt_out, "ML": ml_out, "M_unc": np.nan, "above_surface": above,
        "v61_status": np.where(joined, "joined", "not evaluated"),
        "n_p_picks": pd.to_numeric(s["Num_p_picks"], errors="coerce").to_numpy(),
        "n_s_picks": pd.to_numeric(s["Num_s_picks"], errors="coerce").to_numpy(), "catalog_version": C.V4B_KIND,
        "mag_source": magnitude, "v61_ID": v61id, "seg_depth_R2": seg_r2, "seg_depth_v61": seg_z61})
    out = out.sort_values(["time", "ID"], kind="mergesort").reset_index(drop=True)
    # the loader recomputes segments from these hypocentres (RULES 3.3); the ingest's segment must agree
    n_mis = None
    if col["segment"]:
        seg_q = pd.Series(q[col["segment"]].to_numpy(), index=q[col["raw_id"]].to_numpy())
        seg_l = C.PB.assign_segments(out[["lat", "lon", "depth", "region"]].copy()).seg.to_numpy()
        n_mis = int((seg_q.loc[out.raw_ID.to_numpy()].astype(str).to_numpy() != seg_l.astype(str)).sum())
        if n_mis:
            raise SystemExit(f"{n_mis} rows: the ingest segment differs from pb_common.assign_segments (RULES 3.3)")
    checks = dict(n_rows=int(len(out)), n_time_shifted=int(shifted.sum()), source_md5=m_src,
                  segment_mismatches=n_mis, ingest_columns={k: v for k, v in col.items() if v},
                  above_surface_columns=asf or ["flags"], n_joined_v61=int(joined.sum()),
                  n_not_evaluated=int((~joined).sum()), n_above_surface_union=int(above.sum()),
                  n_pick_counts_missing=int((out.n_p_picks.isna() | out.n_s_picks.isna()).sum()),
                  magnitude_source=magnitude, magnitude_rule=C.MAG_SOURCES[magnitude],
                  magnitude_columns=(dict(M=col["v61_m"], M_type=col["v61_mt"], ML=f"ML of {v61} by {col['v61_id']}")
                                     if magnitude == C.MAG_V61M else dict(M=col["mag"], M_type="Mw", ML=col["mag"])),
                  depth_label_columns=dict(seg_depth_R2=col["seg_r2"], seg_depth_v61=col["v61_depth"]))
    return out, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="ingest/v4B_events.parquet of the study")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--magnitude", required=True, choices=sorted(C.MAG_SOURCES),
                    help="v61M: v6.1 M of the same detection (A4, the PI's answer of 2026-12-08); v4BM: v4B M (A3.3)")
    ap.add_argument("--v61", default=V61, help="v6.1 release file (A4: ML of a v61M input)")
    a = ap.parse_args()
    od = Path(a.out_dir)
    if in_git(od):
        raise SystemExit(f"refusing: {od} is inside a git work tree (v4B is private)")
    reg = registry()
    out, ck = build(a.parquet, a.source, source_md5=reg["source_md5"], n_shift=int(reg["n_shift"]),
                    magnitude=a.magnitude, v61=a.v61)
    od.mkdir(parents=True, exist_ok=True)
    f = od / OUT_NAME
    out.to_csv(f, index=False)
    m_out, m_pq = C.md5(f), C.md5(a.parquet)
    (od / "MD5SUMS").write_text(f"{m_out}  {OUT_NAME}\n{ck['source_md5']}  {Path(a.source).resolve()}\n"
                                f"{m_pq}  {Path(a.parquet).resolve()}\n")
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", str(HERE)],   # script and loader
                           capture_output=True, text=True).stdout.strip()
    # D-B205: a v4BM input is the primary arm of the swarm share (minimal design); its label says so (s1_common)
    meta = dict(run_label=C.V4B_LABEL_V61M if a.magnitude == C.MAG_V61M else C.V4B_LABEL_V4BM_DB205,
                rules="RULES_catalog_tests.md section 17, amendments A3" + (" and A4" if a.magnitude == C.MAG_V61M
                                                                            else "; D-B205 (RULES_minimal.md)"),
                v61_catalog=str(Path(a.v61).resolve()) if a.magnitude == C.MAG_V61M else None,
                v61_catalog_md5=C.md5(a.v61) if a.magnitude == C.MAG_V61M else None,
                derived=str(f.resolve()), derived_md5=m_out, source=str(Path(a.source).resolve()),
                parquet=str(Path(a.parquet).resolve()), parquet_md5=m_pq, script_md5=C.md5(__file__),
                code_commit=sha, script_uncommitted=bool(dirty), created=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                registry=str(REGISTRY), registry_md5=C.md5(REGISTRY), fake=False, **ck)
    (od / "input_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(dict(derived=str(f), derived_md5=m_out, n_rows=ck["n_rows"], magnitude_source=a.magnitude,
                          script_uncommitted=bool(dirty)), indent=1))


if __name__ == "__main__":
    main()
