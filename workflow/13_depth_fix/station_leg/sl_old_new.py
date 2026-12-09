#!/usr/bin/env python
"""F2a stage 1: production minus corrected travel times at the tile events' own positions (no relocation).

Old: the tile-cut production grids NLLoc read for tile t10_45 (v63/base/t10_45/cascadia3d.<ph>.<sta>.time, 1 km).
New: the corrected grids (sl_grid.py real; 1 km, 0.5 km and 0.25 km nodes). Both read trilinearly at the events'
grid-frame hypocentres (Lambert x, y; flattened z) from the v6.3 run (it2 = final, it0 = first pass with the static
terms). Per station and phase: median old - new over the events, split at 2 km below the local merged seafloor, the
J63A/B/C pair differences before and after, and the production static terms (v63/terms/station_terms.csv) for context.
Statistics are given over every tile event and over the events the station has a pick of that phase for (events.obs of
the iteration), with counts of picked events inside the near zone (r <= R_DIR, above z_src + Z_NEAR) and less than
0.5 km below the seafloor (where the corrected grids are least certain).
Private numbers: output goes to the study's run folder only.
Usage: python sl_old_new.py --out <study>/F/F2a [--iters it2,it0] [--new 0.25km]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl_common as C  # noqa: E402
import sl_grid as G  # noqa: E402

N = C.N
V63 = Path("/wd4/mdenolle_v63_v052/run/v63")
TILE = "t10_45"


def events(it):
    rows = []
    txt = (V63 / it / TILE / "loc.sum.grid0.loc.hyp").read_text().split("END_NLLOC")
    for blk in txt:
        m = re.search(r'^NLLOC "([^"]+)" "(\w+)"', blk, re.M)
        h = re.search(r"^HYPOCENTER\s+x\s+(\S+)\s+y\s+(\S+)\s+z\s+(\S+)", blk, re.M)
        if not (m and h):
            continue
        eid = m.group(1).split("loc.")[-1].replace(".grid0", "")
        rows.append(dict(event=eid, status=m.group(2), x=float(h.group(1)), y=float(h.group(2)), zf=float(h.group(3))))
    return pd.DataFrame(rows)


def picks(it):
    """(public id, station, phase) of the tile picks NLLoc used (events.obs of the iteration)."""
    rows, pid = [], None
    for line in (V63 / it / TILE / "events.obs").read_text().splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "PUBLIC_ID":
            pid = t[1]
        elif pid and len(t) > 5:
            rows.append((pid, t[0], t[4].upper()[:1]))
    return pd.DataFrame(rows, columns=["pid", "station", "phase"]).drop_duplicates()


def read(root):
    h = N.read_hdr(f"{root}.hdr")
    return h, np.fromfile(f"{root}.buf", "<f4").reshape(h["nx"], h["ny"], h["nz"])


def tri(h, t, x, y, zf):
    from scipy.ndimage import map_coordinates
    c = np.vstack([(x - h["x0"]) / h["dx"], (y - h["y0"]) / h["dy"], (zf - h["z0"]) / h["dz"]])
    ok = (c[0] >= 0) & (c[0] <= h["nx"] - 1) & (c[1] >= 0) & (c[1] <= h["ny"] - 1) & (c[2] >= 0) & (c[2] <= h["nz"] - 1)
    out = np.full(x.shape, np.nan)
    out[ok] = map_coordinates(t, c[:, ok], order=1, mode="nearest")
    return out


def main():
    import v052_model as V
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", default="it2,it0")
    ap.add_argument("--new", default="0.25km,0.5km,1km")
    ap.add_argument("--dx", type=float, default=0.25)
    ap.add_argument("--stations", default=",".join(C.TILE_OBS + [C.LAND_CONTROL]))
    ap.add_argument("--tag", default="", help="suffix of the output files (e.g. _hung)")
    a = ap.parse_args()
    out = Path(a.out)
    terms = pd.read_csv(V63 / "terms" / "station_terms.csv").set_index(["sta", "phase"])["delay"]
    rows, perev = [], []
    for it in a.iters.split(","):
        ev = events(it)
        ev["zt"] = N.unflat(ev.zf)
        ev["sf"] = -V.surface_km(ev.x.values, ev.y.values)
        ev["h_bsf"] = ev.zt - ev.sf
        ev["pid"] = ev.event.str.split("_", n=1).str[1]
        pk = picks(it)
        assert ev.pid.isin(pk.pid).all(), "event ids do not match events.obs"
        for sta in a.stations.split(","):
            st = C.station(sta)
            delta = 0.0 if st.land else G.DELTA_OBS
            wd = G.WORK / "real" / f"dx{a.dx:g}_d{delta:g}" / sta / "out"
            r_epi = np.hypot(ev.x.values - st.sx, ev.y.values - st.sy)
            st_d = C.station(sta, delta)
            near = (r_epi <= G.R_DIR) & (ev.zt.values < st_d.z_src + G.Z_NEAR)
            for ph in ("P", "S"):
                picked = ev.pid.isin(pk.loc[(pk.station == sta) & (pk.phase == ph), "pid"]).values
                old_root = V63 / "base" / TILE / f"cascadia3d.{ph}.{sta}.time"
                ho, to = read(old_root)
                told = tri(ho, to, ev.x.values, ev.y.values, ev.zf.values)
                for lab in a.new.split(","):
                    hn, tn = read(wd / lab / f"cascadia3d.{ph}.{sta}.time")
                    tnew = tri(hn, tn, ev.x.values, ev.y.values, ev.zf.values)
                    d = told - tnew
                    ok = np.isfinite(d)
                    okp = ok & picked
                    sh = ok & (ev.h_bsf.values < 2.0)
                    dp = ok & (ev.h_bsf.values >= 2.0)
                    rows.append(dict(column=C.COLUMN, iteration=it, station=sta, phase=ph, new_nodes=lab,
                                     n_events=int(ok.sum()),
                                     median_old_minus_new=round(float(np.median(d[ok])), 4) if ok.any() else None,
                                     p05=round(float(np.percentile(d[ok], 5)), 4) if ok.any() else None,
                                     p95=round(float(np.percentile(d[ok], 95)), 4) if ok.any() else None,
                                     n_shallow_lt2_bsf=int(sh.sum()),
                                     median_shallow=round(float(np.median(d[sh])), 4) if sh.any() else None,
                                     n_deep_ge2_bsf=int(dp.sum()),
                                     median_deep=round(float(np.median(d[dp])), 4) if dp.any() else None,
                                     shallow_minus_deep=(round(float(np.median(d[sh]) - np.median(d[dp])), 4)
                                                         if sh.any() and dp.any() else None),
                                     n_picked=int(okp.sum()),
                                     median_picked=round(float(np.median(d[okp])), 4) if okp.any() else None,
                                     median_picked_shallow=(round(float(np.median(d[okp & sh])), 4)
                                                            if (okp & sh).any() else None),
                                     median_picked_deep=(round(float(np.median(d[okp & dp])), 4)
                                                         if (okp & dp).any() else None),
                                     n_picked_near_zone=int((okp & near).sum()),
                                     n_picked_h_lt0p5=int((okp & (ev.h_bsf.values < 0.5)).sum()),
                                     n_events_near_zone=int((ok & near).sum()),
                                     static_term_v63=float(terms.get((sta, ph), np.nan)),
                                     prod_station_depth_km=round(float(N.unflat(ho["sz"])), 4),
                                     new_station_depth_km=round(st.z_sta, 4)))
                    if it == a.iters.split(",")[0]:
                        perev.append(pd.DataFrame(dict(iteration=it, event=ev.event, status=ev.status, station=sta,
                                                       phase=ph, new_nodes=lab, h_bsf=ev.h_bsf.round(3),
                                                       r_epi=r_epi.round(3), near_zone=near, picked=picked, old=told,
                                                       new=tnew, old_minus_new=d)))
    df = pd.DataFrame(rows)
    df.to_csv(out / f"old_minus_new{a.tag}.csv", index=False)
    pe = pd.concat(perev, ignore_index=True)
    pe.to_csv(out / f"old_minus_new_events{a.tag}.csv", index=False, float_format="%.5f")
    # J63A/B/C convergence at common events (first iteration, finest new grid). J63A, J63B and J63C are deployments
    # at one site 0.16-0.26 km apart (no event is picked by two of them), so the pair difference at the same source
    # also holds the horizontal offset. 'geometry-removed': T_a(e) - T_b(e + s_b - s_a), station b's grid read at the
    # source moved by the station offset (same source-station geometry as for a): what is left is the station depth,
    # the station column and the grid itself.
    lab = a.new.split(",")[0]
    conv = []
    q = pe[pe.new_nodes == lab]
    ev = events(a.iters.split(",")[0])
    for ph in ("P", "S"):
        grids = {}
        for sta in ("J63A.7D", "J63B.7D", "J63C.7D"):
            st = C.station(sta)
            delta = 0.0 if st.land else G.DELTA_OBS
            grids[sta] = dict(st=st, old=read(V63 / "base" / TILE / f"cascadia3d.{ph}.{sta}.time"),
                              new=read(G.WORK / "real" / f"dx{a.dx:g}_d{delta:g}" / sta / "out" / lab /
                                       f"cascadia3d.{ph}.{sta}.time"))
        for a_, b_ in (("J63B.7D", "J63A.7D"), ("J63C.7D", "J63A.7D"), ("J63B.7D", "J63C.7D")):
            sa, sb = grids[a_]["st"], grids[b_]["st"]
            row = dict(phase=ph, events="all", pair=f"{a_} - {b_} (geometry removed)",
                       offset_km=round(float(np.hypot(sa.sx - sb.sx, sa.sy - sb.sy)), 3),
                       dz_station_km=round(sa.z_sta - sb.z_sta, 4))
            for k in ("old", "new"):
                ta = tri(*grids[a_][k], ev.x.values, ev.y.values, ev.zf.values)
                tb = tri(*grids[b_][k], ev.x.values + sb.sx - sa.sx, ev.y.values + sb.sy - sa.sy, ev.zf.values)
                dd = ta - tb
                dd = dd[np.isfinite(dd)]
                row[f"{k}_n"] = int(dd.size)
                row[f"{k}_median"] = round(float(np.median(dd)), 4)
                row[f"{k}_range"] = [round(float(dd.min()), 4), round(float(dd.max()), 4)]
            conv.append(row)
    for ph, sel in (("P", "all"), ("S", "all"), ("P", "picked_by_both"), ("S", "picked_by_both")):
        w_old = q[q.phase == ph].pivot_table(index="event", columns="station", values="old")
        w_new = q[q.phase == ph].pivot_table(index="event", columns="station", values="new")
        for a_, b_ in (("J63B.7D", "J63A.7D"), ("J63C.7D", "J63A.7D"), ("J63B.7D", "J63C.7D")):
            if a_ in w_old and b_ in w_old:
                do, dn = (w_old[a_] - w_old[b_]).dropna(), (w_new[a_] - w_new[b_]).dropna()
                if sel != "all":
                    wp = q[q.phase == ph].pivot_table(index="event", columns="station", values="picked")
                    both = wp.index[(wp.get(a_, False) == True) & (wp.get(b_, False) == True)]  # noqa: E712
                    do, dn = do[do.index.isin(both)], dn[dn.index.isin(both)]
                if dn.empty:
                    conv.append(dict(phase=ph, events=sel, pair=f"{a_} - {b_}", n=0))
                    continue
                conv.append(dict(phase=ph, events=sel, pair=f"{a_} - {b_}", n=int(len(dn)),
                                 old_median=round(float(do.median()), 4),
                                 old_range=[round(float(do.min()), 4), round(float(do.max()), 4)],
                                 new_median=round(float(dn.median()), 4),
                                 new_range=[round(float(dn.min()), 4), round(float(dn.max()), 4)]))
    (out / f"j63_convergence{a.tag}.json").write_text(json.dumps(dict(column=C.COLUMN, pairs=conv), indent=1))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[df.new_nodes == lab].drop(columns=["new_nodes"]).to_string(index=False))
        print(pd.DataFrame(conv).to_string(index=False))


if __name__ == "__main__":
    main()
