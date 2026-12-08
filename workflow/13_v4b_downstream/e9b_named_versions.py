"""Interpretation stage (catalog-interpret E9, part 2): per catalog version, the family that holds each named event
(published sequences) and the migrating swarm families of the S1 segments.

Named events (times from the literature table and ComCat, none from v4B):
  P-SEQ-23  BL 2013-01-30 ML 5.5 (Kuna et al. 2019): the largest BL-segment event of that UTC day.
  P-SEQ-66  2012-09-14 11:53 Mw 4.4 (Chen & McGuire 2016): the event nearest in time within 60 s.
  P-SEQ-126 2014-04-24 03:10 Mw 6.5 off Vancouver Island (Hutchinson 2020; ComCat): the largest event within 60 s.
For each: the family id, type, start, end, number of members, and whether the family starts within 1 day of the
named event (a separate sequence) or long before it (merged into an earlier family).

Study 20261207-v4b-downstream, plan EL-036; exploratory (v4B), not gated; PRIVATE outputs (interpret/ on /wd1).
No v4B-derived number in this file. Writes interpret/tables/versions_named_events.csv and
interpret/tables/versions_migrating_swarms.csv.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PB_AXES", "v2")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_characterize as C2  # noqa: E402
import e9_versions as E9  # noqa: E402

OUT = C2.STUDY / "interpret/tables"
NAMED = [
    ("P-SEQ-23", "BL 2013-01-30 ML 5.5", "day_max_seg", "2013-01-30", "BL"),
    ("P-SEQ-66", "2012-09-14 11:53 Mw 4.4", "nearest", "2012-09-14T11:53:16Z", None),
    ("P-SEQ-126", "2014-04-24 03:10 Mw 6.5", "nearest_max", "2014-04-24T03:10:11Z", None),
]


def find_event(e, how, t, seg):
    e = e[e.M.notna()]
    if how == "day_max_seg":
        d0 = pd.Timestamp(t, tz="UTC")
        g = e[(e.t >= d0) & (e.t < d0 + pd.Timedelta(days=1)) & (e.seg == seg)]
        return g.loc[g.M.idxmax()] if len(g) else None
    t0 = pd.Timestamp(t)
    g = e[(e.t - t0).abs() <= pd.Timedelta(seconds=60)]
    if not len(g):
        return None
    if how == "nearest":
        return g.loc[(g.t - t0).abs().idxmin()]
    return g.loc[g.M.idxmax()]


def named_rows(version, e, fam):
    idcol = "event_id" if "event_id" in e else "ID"
    fam = fam.set_index("family_id")
    rows = []
    for pid, name, how, t, seg in NAMED:
        x = find_event(e, how, t, seg)
        r = dict(version=version, prior_id=pid, named_event=name)
        if x is None:
            r.update(found=False)
            rows.append(r)
            continue
        fid = x.family_id
        r.update(found=True, event_time=str(x.t)[:19], M=round(float(x.M), 2), seg=x.seg, event_id=x[idcol])
        if pd.notna(fid) and fid in fam.index and fid > 0:
            f = fam.loc[fid]
            t0 = pd.Timestamp(str(f.start)).tz_localize("UTC") if pd.Timestamp(str(f.start)).tzinfo is None \
                else pd.Timestamp(str(f.start))
            lead = (x.t - t0).total_seconds() / 86400
            r.update(family_id=int(fid), family_type=f.type, family_start=str(f.start)[:19],
                     family_n_all=int(f.n_all), family_duration_days=round(float(f.duration_days), 2),
                     days_from_family_start_to_event=round(lead, 2),
                     separate_sequence=bool(lead <= 1.0))
        else:
            r.update(family_id=np.nan, family_type="background", separate_sequence=False)
        rows.append(r)
    return rows


def mig_rows(version, fam):
    migcol = "mig_migrating" if "mig_migrating" in fam else ("migrating" if "migrating" in fam else None)
    if migcol is None:
        return [dict(version=version, seg="", start="", note="no migration column")]
    f = fam[(fam.type == "swarm") & E9.tobool(fam[migcol]) & fam.seg.isin(C2.SEGS)]
    vcol = next((c for c in ("mig_v_radial_km_day", "v_radial_km_day", "mig_speed_km_day") if c in f), None)
    out = []
    for _, x in f.sort_values("start").iterrows():
        out.append(dict(version=version, seg=x.seg, start=str(x.start)[:19], n_all=int(x.n_all),
                        speed_km_day=round(float(x[vcol]), 2) if vcol else np.nan, migration_column=migcol))
    if not out:
        out.append(dict(version=version, seg="", start="", note="no migrating swarm in the S1 segments",
                        migration_column=migcol))
    return out


def main():
    ref = E9.load_v61_ref()
    N, M = [], []
    for name in E9.VERS:
        e, fam, _ = E9.load_version(name, ref)
        N += named_rows(name, e, fam)
        M += mig_rows(name, fam)
        print(name, "done", flush=True)
    for key in ("main", "ctl_nonew", "ctl_noimp"):
        e, fam = C2.load_run(key)
        e = e.rename(columns={"family_id": "family_id"})
        N += named_rows(f"v4B {key}", e, fam)
        M += mig_rows(f"v4B {key}", fam)
        print("v4B", key, "done", flush=True)
    lab = "exploratory (v4B), not gated; v4 rows rest on McBrearty's v1 catalog (private)"
    N, M = pd.DataFrame(N), pd.DataFrame(M)
    for d in (N, M):
        d.insert(0, "label", lab)
    N.to_csv(OUT / "versions_named_events.csv", index=False)
    M.to_csv(OUT / "versions_migrating_swarms.csv", index=False)
    print(N.drop(columns="label").to_string())
    print(M.drop(columns="label").to_string())


if __name__ == "__main__":
    main()
