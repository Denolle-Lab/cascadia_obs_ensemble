"""R1a network 1D arm (J1, D-B157 arm C model) on a relocation set, with the 1-D NonLinLoc recipe (nll1d), all picks
or picks within --max-dist km of the v6.3 epicentre (draft/test run, region config not signed off).

  python r1a_netw1d.py --tile NAME --npz DATASET_le250km.npz --relocset RELOCATION_SET.csv --obs RELOCATION_SET.obs \
      --stations STATIONS_METADATA_DEPTH.csv --out OUTDIR --work SCRATCH --nllbin DIR --topo TOPO.bin \
      --surface-dir DIR_WITH_b4_surface [--max-dist 250] [--nproc 14] [--chunk 60] [--h 0.1]

Model: PNSN_JdF ('J1', Stone et al. 2018 ds03; Vp 6.5 km/s to 5 km, 8.0 below; Vp/Vs 1.78), the model arm C took
for every relocation-set event of both tiles (I1 notes section 9). Recipe: as the Bayesian arm will use it (column
hung from each station's solid surface at its metadata depth; bayes1d frame); arm C itself read 3-D grids with the
model hung from the merged surface under every point, the EFT frame and the it0 -> static -> SSST chain (D-B157),
so this arm is the J1 column in the Bayesian arm's recipe, without station terms (it0).
Writes hypocentres_PRIVATE.csv (one row per event of the set, with the reason when not located), phases_PRIVATE.csv.gz,
counts.json, timing.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nll1d as N  # noqa: E402
import reloc_run as RR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", required=True)
    ap.add_argument("--npz", required=True, help="bayes1d le250km dataset: frame (lat0, lon0)")
    ap.add_argument("--relocset", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--nllbin", required=True)
    ap.add_argument("--topo", required=True)
    ap.add_argument("--surface-dir", required=True)
    ap.add_argument("--max-dist", type=float, default=None)
    ap.add_argument("--nproc", type=int, default=14)
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--nodes", type=int, default=200000)
    ap.add_argument("--h", type=float, default=0.1)
    ap.add_argument("--dmin", type=float, default=None,
                    help="top of the grid in column depth (km); default: search-box top minus the deepest station "
                         "minus 1 km, so that NLLoc keeps every arrival (IsGrid2DBigEnough)")
    ap.add_argument("--dmax-z", type=float, default=82.0)
    ap.add_argument("--ymax", type=float, default=None, help="grid distance extent (default: from the geometry)")
    ap.add_argument("--limit", type=int, default=None, help="first n events only (timing sample)")
    a = ap.parse_args()
    t_start = time.time()
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.npz)
    lat0, lon0 = float(z["lat0"]), float(z["lon0"])
    proj = N.tm_proj(lat0, lon0)
    rs = pd.read_csv(a.relocset)
    rs["eid"] = "v4_" + rs.ID.astype(str)
    if a.limit:
        rs = rs.iloc[: a.limit].copy()
    st = pd.read_csv(a.stations)
    picks, cnt = RR.load_picks(a.obs, rs, st, proj, a.max_dist)
    picks = picks[picks.eid.isin(rs.eid)]
    used = st[st.sta.isin(picks.sta)].copy()
    # grid extent: farthest station used from any corner of the event's search box, plus margin
    ymax = a.ymax
    if ymax is None:
        far = 0.0
        sxy = dict(zip(used.sta, zip(*RR.tm_xy(proj, used.lon.values, used.lat.values))))
        for tile, g in picks.merge(rs[["eid", "obs_tile"]], on="eid").groupby("obs_tile"):
            x0, x1, y0, y1 = N.tile_box_tm(tile, proj)
            xs = np.array([sxy[s][0] for s in g.sta.unique()])
            ys = np.array([sxy[s][1] for s in g.sta.unique()])
            for cx, cy in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):
                far = max(far, float(np.hypot(xs - cx, ys - cy).max()))
        ymax = float(np.ceil((far + 5.0) / 10.0) * 10.0)
    dmin = a.dmin
    if dmin is None:
        dmin = float(np.floor(RR.Z_BOX[0] - used.z_sensor_km_bsl.max() - 1.0))
    g = N.GridSpec(a.h, dmin, a.dmax_z, ymax)
    col = N.j1_column()
    tag = f"{col.name}_h{a.h:g}_y{ymax:g}"
    root, infos = RR.grid_for(col, g, used, proj, N.trans_line(lat0, lon0), work, a.nllbin, tag)
    t_grid = time.time() - t_start
    dirs, res, wall = RR.locate(picks, rs[["eid", "obs_tile"]], root, proj, lat0, lon0, work, a.nllbin, a.topo,
                                nproc=a.nproc, chunk=a.chunk, nodes=a.nodes)
    bad = [d for d, r in zip(dirs, res) if r["rc"] != 0]
    sys.path.insert(0, a.surface_dir)
    import b4_surface
    hyp, phases, missing = RR.collect(dirs, picks, rs[["eid", "obs_tile", "v63_depth_bsl", "v63_lat", "v63_lon"]],
                                      surface_fn=b4_surface.surface_m)
    # one row per relocation-set event, with the reason when it was not located
    allev = rs[["eid", "ID"]].merge(hyp.drop(columns=["ID"]), on="eid", how="left")
    allev["reason"] = np.where(~allev.eid.isin(picks.eid), "no pick in the pick set",
                               np.where(allev.status.isna(), "no NLLoc output",
                                        np.where(allev.status.eq("LOCATED"), "", allev.message.fillna(""))))
    allev["tile"] = a.tile
    allev["pick_set"] = "all" if a.max_dist is None else f"le{a.max_dist:g}km"
    allev.to_csv(out / "hypocentres_PRIVATE.csv", index=False, float_format="%.6f")
    if len(phases):
        phases.to_csv(out / "phases_PRIVATE.csv.gz", index=False, float_format="%.5f")
    loc = allev.status.eq("LOCATED")
    counts = dict(tile=a.tile, pick_set=allev.pick_set.iloc[0], events=int(len(allev)),
                  located=int(loc.sum()), rejected=int(allev.status.eq("REJECTED").sum()),
                  other_status=int((allev.status.notna() & ~allev.status.isin(["LOCATED", "REJECTED"])).sum()),
                  no_picks=int((allev.reason == "no pick in the pick set").sum()),
                  no_output=int((allev.reason == "no NLLoc output").sum()),
                  reject_messages=allev.loc[allev.status.eq("REJECTED"), "message"].value_counts().to_dict(),
                  arrivals_given_located=int(allev.loc[loc, "n_given"].sum()),
                  arrivals_phase_lines_located=int(allev.loc[loc, "n_phase_lines"].sum()),
                  arrivals_used_located=int(allev.loc[loc, "n_used"].sum()),
                  above_surface=int(allev.loc[loc, "above_surface"].sum()),
                  floor_within_0p1km=int(allev.loc[loc, "floor_within_0p1km"].sum()),
                  min_depth_below_surface_km=float(allev.loc[loc, "depth_below_surface_km"].min()),
                  depth_below_80km_box_bottom_within_0p1=int((allev.loc[loc, "z"] > 79.9).sum()),
                  chunks_failed=bad, picks=cnt, grid=g.to_dict(), column=col.to_dict(),
                  frame=dict(lat0=lat0, lon0=lon0, trans=N.trans_line(lat0, lon0)), topo=a.topo,
                  nodes=a.nodes)
    (out / "counts.json").write_text(json.dumps(counts, indent=1, default=str))
    cpu = float(sum(r["cpu_s"] for r in res))
    timing = dict(grid_and_headers_s=t_grid, nll_wall_s=wall, nll_cpu_s=cpu, events_run=int(picks.eid.nunique()),
                  cpu_s_per_event=cpu / max(picks.eid.nunique(), 1), chunks=len(res),
                  max_rss_kb=max(r["maxrss_kb"] for r in res), grid_build_s=
                  {ph: infos[ph]["seconds"] for ph in infos}, total_wall_s=time.time() - t_start)
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(dict(counts={k: counts[k] for k in ("events", "located", "rejected", "no_picks", "above_surface",
                                                         "floor_within_0p1km")}, timing=timing), indent=1))


if __name__ == "__main__":
    main()
