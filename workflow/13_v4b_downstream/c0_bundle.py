"""Characterization stage, step 0: private v4B bundles in the v6.1 layout for the v6.1 characterization code.

Study 20261207-v4b-downstream (plan EL-030, PI exception EL-028). Label: exploratory (v4B), not gated. v4B
(McBrearty: GENIE + station terms + GraphDD) is unpublished and PRIVATE: every file written here goes to the study
folder on /wd1 (characterize/inputs/), never to git. This script holds no v4B number.

Writes (OUT = characterize/inputs):
  v4B_bundle_main.csv            every v4B row (count: inputs/bundle_counts.json), v6.1 layout (see the method card):
                                 ID = v6.1 ID of the same detection (raw_ID join), 9,000,000 + v4B event_id for new
                                 events; M = v4B magnitude; event_flag = event_flag_v4b; tier, h_min, h_max, sig_z, gap
                                 borrowed from the v6.1 row (new events: tier 'not evaluated', errors NaN); M_v61 for
                                 variant v61M; extra columns for the controls and segments.
  v4B_bundle_ctl_noimp.csv       control 1 (EL-028): without events above the surface or beyond the deep bound of
                                 their unit, depths read below sea level (reading R1)
  v4B_bundle_ctl_noimp_union.csv control 1b: the same with either datum reading (R1 or R2)
  v4B_bundle_ctl_nonew.csv       control 2 (EL-028): without the events that have no v4/v6.1 row
  v61_bundle_shared.csv          v6.1 rows whose raw_ID is in v4B (the v6.1 side of the shared-detection pairing)
  v4B_pickcounts.csv             event_ID, phase rows rebuilt from n_P and n_S (equal to the v4B pick counts for every
                                 event, ingest README) for the QC variant of v4_mc_maps.py
  v61_segments.csv               ID, seg, seg_type of every located v6.1 row: pb_common.assign_segments (axes v2) on
                                 the v6.1 hypocentres, as s1_common.load_events does
  bundle_counts.json             rows of every file and the md5 of the inputs
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "11_paper_plan"))
os.environ.setdefault("PB_AXES", "v2")

STUDY = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
ING = STUDY / "ingest/v4B_events.parquet"
V61 = Path("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv")
OUT = STUDY / "characterize/inputs"
NEW_ID0 = 9_000_000


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(ING)
    n0 = len(d)
    v = pd.read_csv(V61, low_memory=False)
    assert v.ID.is_unique
    shared = d.v61_ID.notna()
    assert d.loc[shared, "v61_ID"].astype(int).is_unique
    ids = np.where(shared, d.v61_ID.fillna(-1).astype(int), NEW_ID0 + d.event_id.astype(int))
    assert pd.Series(ids).is_unique and not np.isin(ids[~shared.values], v.ID.values).any()
    vb = v.set_index("ID")
    sid = d.v61_ID.where(shared)

    def borrow(col):
        return sid.map(vb[col]).where(shared)

    tier = borrow("tier").fillna("not evaluated")
    imp_r1 = d.above_surface_R1 | d.deep_bound_R1.eq("beyond")
    imp_union = imp_r1 | d.above_surface_R2 | d.deep_bound_R2.eq("beyond")
    flag = d.event_flag_v4b.fillna("").astype(str)
    b = pd.DataFrame({
        "ID": ids, "v4B_event_id": d.event_id.values, "raw_ID": d.raw_ID.values,
        "catalog_label": "exploratory (v4B), not gated",
        "time": d.time.values, "lat": d.lat.values, "lon": d.lon.values,
        # depth: descriptive 'not gated' columns only (no depth in the links); R1 reading = as given
        "depth": d.depth_km.values, "loc_source": "v4B GraphDD", "tier": tier.values,
        "region": d.region_v4B.values,
        "h_min": borrow("h_min").values, "h_max": borrow("h_max").values, "sig_z": borrow("sig_z").values,
        "gap": borrow("gap").values,
        "depth_quality": np.where(imp_r1, "impossible_R1 (above surface or beyond deep bound)", "ok"),
        "event_flag": flag.values,
        "floor_limited": False, "far_only": False, "deep_pass": False,
        "five_phase": (d.n_P + d.n_S).eq(5).values,
        "M": d.magnitude.values, "n_sta": d.n_sta.values,
        "M_type": "v4B GENIE magnitude (scale not documented)", "magnitude_source": "v4B",
        "M_v61": d.v61_M.values, "M_type_v61": d.v61_M_type.values,
        "review_problems": borrow("review_problems").values,
        "v61_P1": d.v61_P1.fillna(False).astype(bool).values,
        "source": np.where(shared, "shared", "new"),
        "seg": d.seg.values, "seg_R2": d.seg_R2.values, "offshore": d.offshore.values,
        "above_surface_R1": d.above_surface_R1.values, "above_surface_R2": d.above_surface_R2.values,
        "deep_bound_R1": d.deep_bound_R1.values, "deep_bound_R2": d.deep_bound_R2.values,
        "impossible_R1": imp_r1.values, "impossible_union": imp_union.values,
        "n_P": d.n_P.values, "n_S": d.n_S.values, "spatial_sigma_km": d.spatial_sigma_km.values,
        "dist_min_km": d.dist_min_km.values,
    })
    files = {}

    def write(df, name):
        p = OUT / name
        df.to_csv(p, index=False, float_format="%.6f")
        files[name] = dict(rows=len(df), md5=md5(p))
        print(name, len(df), flush=True)

    write(b, "v4B_bundle_main.csv")
    write(b[~b.impossible_R1], "v4B_bundle_ctl_noimp.csv")
    write(b[~b.impossible_union], "v4B_bundle_ctl_noimp_union.csv")
    write(b[b.source.eq("shared")], "v4B_bundle_ctl_nonew.csv")
    # v6.1 rows of the same detections (raw_ID in v4B); v6.1 layout unchanged
    vs = v[v.raw_ID.isin(d.raw_ID)]
    write(vs, "v61_bundle_shared.csv")
    # pick counts for the QC variant of the Mc maps (v4_mc_maps.pick_counts reads event_ID, phase)
    pc = pd.DataFrame({"event_ID": np.concatenate([np.repeat(b.ID.values, b.n_P.values),
                                                   np.repeat(b.ID.values, b.n_S.values)]),
                       "phase": np.concatenate([np.repeat("P", b.n_P.sum()), np.repeat("S", b.n_S.sum())])})
    write(pc, "v4B_pickcounts.csv")
    # v6.1 segments on the v6.1 hypocentres (as s1_common.load_events)
    import pb_common as PB
    vl = v[v.loc_source.ne("none")][["ID", "lat", "lon", "depth", "region"]].reset_index(drop=True)
    sg = PB.assign_segments(vl)
    write(sg[["ID", "seg", "seg_type"]], "v61_segments.csv")
    rec = dict(inputs={str(ING): md5(ING), str(V61): md5(V61)}, n_v4B=n0, n_shared=int(shared.sum()),
               n_new=int((~shared).sum()), n_impossible_R1=int(imp_r1.sum()), n_impossible_union=int(imp_union.sum()),
               n_flagged=int(flag.ne("").sum()), n_v61_rows_shared=len(vs), n_v61_rows=len(v),
               pb_axes=os.environ["PB_AXES"], files=files, label="exploratory (v4B), not gated; PRIVATE")
    (OUT / "bundle_counts.json").write_text(json.dumps(rec, indent=1))
    assert len(b) == n0


if __name__ == "__main__":
    main()
