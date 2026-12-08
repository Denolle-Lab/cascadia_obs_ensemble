"""Interpretation stage (catalog-interpret E3/E5): remove the depth input from the GS swarm share.

pb_common.assign_segments puts an event of catalog region "Other onshore" south of 41.5 N into OC when it lies more
than 10 km above Slab2 and into GS otherwise, so the GS membership of onshore events uses depth. This script gives the
GS swarm share on the subset whose segment does not depend on depth (GS events outside the "Other onshore" and
"Puget/Georgia" regions), for v6.1 and the v4B runs, and the share of GS event-set events that sit in the
depth-dependent part. Study 20261207-v4b-downstream, plan EL-036; exploratory (v4B), not gated; PRIVATE outputs
(interpret/ on /wd1). No v4B-derived number in this file. Writes interpret/tables/gs_depthfree_subset.csv.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_characterize as C2  # noqa: E402
import e9_versions as E9  # noqa: E402

DEPTH_DEP = ("Other onshore", "Puget/Georgia")


def runs():
    """(name, events with seg, event_set, cls and cat_region). v6.1 and v4B through the characterization loader;
    v6.0, v5.1 and v4 through the E9 loader (v4: segment and region of the v6.1 row of the same detection)."""
    for run in ("v61", "main", "ctl_noimp", "ctl_nonew"):
        e, _ = C2.load_run(run)
        reg = pd.read_csv(C2.RUNS[run]["cat"], usecols=["ID", "region"], low_memory=False).drop_duplicates("ID")
        yield run, e.merge(reg.rename(columns={"region": "cat_region"}), on="ID", how="left")
    ref = E9.load_v61_ref()
    v61reg = pd.read_csv(E9.V61CAT, usecols=["ID", "raw_ID", "region"], low_memory=False)
    for name in ("v6.0", "v5.1", "v4 (v4.1 M)"):
        e, _, _ = E9.load_version(name, ref)
        if name.startswith("v4"):
            m = v61reg.dropna(subset=["raw_ID"]).drop_duplicates("raw_ID").set_index("raw_ID").region
            e["cat_region"] = e.raw_ID.map(m)
        else:
            reg = pd.read_csv(E9.VERS[name]["cat"], usecols=["ID", "region"], low_memory=False).drop_duplicates("ID")
            e = e.drop(columns=[c for c in ("cat_region",) if c in e]).merge(
                reg.rename(columns={"region": "cat_region"}), on="ID", how="left")
        yield name, e


def main():
    rows = []
    for run, e in runs():
        g = e[e.event_set & (e.seg == "GS")]
        dep = g.cat_region.isin(DEPTH_DEP)
        free = g[~dep]
        rows.append(dict(label=C2.LABEL, run=run, n_GS_event_set=len(g), n_depth_dependent=int(dep.sum()),
                         share_depth_dependent=round(float(dep.mean()), 4) if len(g) else np.nan,
                         swarm_share_all_GS=round(100 * float((g.cls == "swarm").mean()), 2) if len(g) else np.nan,
                         n_depth_free=len(free),
                         swarm_share_depth_free_GS=round(100 * float((free.cls == "swarm").mean()), 2)
                         if len(free) else np.nan,
                         swarm_share_depth_dependent_GS=round(100 * float((g[dep].cls == "swarm").mean()), 2)
                         if dep.any() else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(C2.STUDY / "interpret/tables/gs_depthfree_subset.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
