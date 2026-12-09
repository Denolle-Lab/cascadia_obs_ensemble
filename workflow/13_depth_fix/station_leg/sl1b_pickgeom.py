#!/usr/bin/env python
"""F2a stage 1b (draft/test run): pick geometry of tile t10_45 for the checks at the real geometry.

PRIVATE output: reads the it2 hypocentres and picks of the tile (unpublished catalog); writes one row per pick of the
11 tile stations (station, phase, event id, Lambert x, y, true depth, epicentral distance, azimuth from the station,
depth below the local v0.5.2 seafloor) into the stage run folder only. Paths from the stage config (SL1B_CONFIG):
key 'v63_run' (production run tree, read only) and 'tile' (tile id).
Usage: python sl1b_pickgeom.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402

C, N = B.C, B.N


def events(tdir):
    rows = []
    for blk in (tdir / "loc.sum.grid0.loc.hyp").read_text().split("END_NLLOC"):
        m = re.search(r'^NLLOC\s+"([^"]+)"\s+"(\w+)"', blk, re.M)
        h = re.search(r"^HYPOCENTER\s+x\s+(\S+)\s+y\s+(\S+)\s+z\s+(\S+)", blk, re.M)
        if m and h:
            pid = re.search(r"(v\d+_\d+)", m.group(1))
            rows.append(dict(pid=pid.group(1) if pid else m.group(1), status=m.group(2), x=float(h.group(1)),
                             y=float(h.group(2)), zf=float(h.group(3))))
    return pd.DataFrame(rows)


def picks(tdir):
    rows, pid = [], None
    for line in (tdir / "events.obs").read_text().splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "PUBLIC_ID":
            pid = t[1]
        elif pid is not None and len(t) > 10:
            rows.append(dict(pid=pid, station=t[0], phase=t[4].upper()[:1], err=float(t[10])))
    return pd.DataFrame(rows).drop_duplicates(["pid", "station", "phase"])


def main():
    import v052_model as V
    cf = B.cfg()
    tdir = Path(cf["v63_run"]) / "v63" / "it2" / cf.get("tile", "t10_45")
    ev = events(tdir)
    pk = picks(tdir)
    pk = pk[pk.station.isin(B.STATIONS)]
    d = pk.merge(ev, on="pid", how="left")
    assert d.x.notna().all(), "picks without hypocentre"
    d["z_true"] = N.unflat(d.zf.values)
    d["seafloor"] = -V.surface_km(d.x.values, d.y.values)
    d["h_bsf"] = d.z_true - d.seafloor
    rows = []
    for s, g in d.groupby("station"):
        st = C.station(s, 0.0 if C.station(s).land else 2.0)
        g = g.copy()
        g["r"] = np.hypot(g.x - st.sx, g.y - st.sy)
        g["az"] = np.degrees(np.arctan2(g.y - st.sy, g.x - st.sx)) % 360
        g["z_sta"], g["z_src"] = st.z_sta, st.z_src
        g["below_sta"] = g.z_true - st.z_sta
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    p = cf["run"] / "tables" / "pick_rows_PRIVATE.csv"
    out.to_csv(p, index=False, float_format="%.5f")
    print(p, len(out), "picks;", out.groupby("phase").size().to_dict(), "events", out.pid.nunique())
    print(out.groupby(["station", "phase"]).agg(n=("r", "size"), r_min=("r", "min"), r_max=("r", "max"),
                                                z_max=("z_true", "max"), hbsf_max=("h_bsf", "max")).round(2))


if __name__ == "__main__":
    main()
