"""Q9A step 2 stage a (DRAFT/TEST RUN, region config not signed off): station metadata of the 86 land stations of
tile t10_45 and the stage-a selection rule (RULES_q9a2.md section 2). Metadata only: no travel time is read or scored.

Writes <out>/tables/land_stations_meta.csv (86 rows: network, sensor elevation, distance from the production source
position to the tile centroid, tile pick counts, served grid kind per phase, production source depth, sensor depth,
placement error, flags) and <out>/tables/stations_stage_a.csv (the 10 stations, the cell that chose each, and why).
Usage: python q9a2_select.py --config CONFIG
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q9a2_common as C  # noqa: E402

RUN = "DRAFT/TEST RUN, region config not signed off"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    F, _, _ = C.import_vfc()
    if C.md5(cfg["placement_csv"]) != cfg["placement_csv_md5"]:
        raise SystemExit("placement csv md5 changed")
    ls = pd.read_csv(cfg["land_stations_csv"])
    ls = ls[ls.land_rule.astype(bool)].copy()
    assert len(ls) == 86, len(ls)
    pl = pd.read_csv(cfg["placement_csv"]).set_index("sta")
    cnt = C.tile_pick_counts()
    cx, cy = cfg["tile_centroid_xy"]
    rows = []
    for _, r in ls.iterrows():
        s = r.station
        sg = C.served_grids(s)
        hdr = {ph: F.read_hdr(sg[ph]["root"]) for ph in "PS"}
        assert abs(hdr["P"]["sx"] - hdr["S"]["sx"]) < 1e-6 and abs(hdr["P"]["sz"] - hdr["S"]["sz"]) < 1e-6
        sx, sy, sz = hdr["P"]["sx"], hdr["P"]["sy"], hdr["P"]["sz"]
        p = pl.loc[s]
        rows.append(dict(sta=s, net=s.split(".")[1], elev_m=float(r.elev_m), dist_c_km=round(float(np.hypot(sx - cx, sy - cy)), 2),
                         sx=sx, sy=sy, n_tile_P=cnt.get(s, {}).get("P", 0), n_tile_S=cnt.get(s, {}).get("S", 0),
                         grid_P=sg["P"]["kind"], grid_S=sg["S"]["kind"], z_prod_flat_km=sz,
                         z_prod_true_km=round(float(F.unflat(sz)), 5), z_meta_km=float(p.z_meta),
                         placement_km=round(float(F.unflat(sz)) - float(p.z_meta), 4),
                         placement_table_km=float(p.z_grid_minus_meta), merged_surface_km=float(p.merged_surface),
                         sensor_above_surface_km=round(float(p.merged_surface) - float(p.z_meta), 4),
                         stage1b_domain_land=bool(r.stage1b_domain_land), v052_domain_ocean=bool(p.v052_domain_ocean),
                         flag=cfg["flag_stations"].get(s, ""), run=RUN))
    d = pd.DataFrame(rows).sort_values("dist_c_km").reset_index(drop=True)
    d["n_tile"] = d.n_tile_P + d.n_tile_S
    # --- selection rule (RULES_q9a2.md section 2)
    fixed = ["GDR.CN", "B928.PB"]
    cand = d[~d.sta.isin(["OZB.CN"] + fixed)].copy()
    assert len(cand) == 83
    q = np.percentile(cand.dist_c_km, [25, 50, 75])
    cand["dq"] = 1 + np.searchsorted(q, cand.dist_c_km.to_numpy(), side="right")
    cand["elev_class"] = np.where(cand.elev_m >= 200.0, "high", "low")
    netc = {}
    for s in fixed:
        netc[s.split(".")[1]] = netc.get(s.split(".")[1], 0) + 1
    chosen = [dict(sta=s, cell="reproduction check (VF2b-C)", why="fixed by the brief") for s in fixed]
    for dq in (1, 2, 3, 4):
        for ec in ("low", "high"):
            cell = cand[(cand.dq == dq) & (cand.elev_class == ec) & ~cand.sta.isin([c["sta"] for c in chosen])].copy()
            if dq < 4:
                cell = cell.sort_values(["n_tile", "sta"], ascending=[False, True])
                key = "most tile picks (P+S)"
            else:
                cell = cell.sort_values(["dist_c_km", "sta"], ascending=[False, True])
                key = "farthest from the tile centroid"
            ok = cell[cell.net.map(lambda n: netc.get(n, 0) < 3)]
            capnote = ""
            if ok.empty:
                ok = cell
                capnote = "; network cap relaxed (no station of the cell under the cap)"
            if ok.empty:
                chosen.append(dict(sta="", cell=f"Q{dq} {ec}", why="empty cell"))
                continue
            s = ok.iloc[0]
            netc[s.net] = netc.get(s.net, 0) + 1
            chosen.append(dict(sta=s.sta, cell=f"Q{dq} {ec}", why=key + capnote))
    sel = pd.DataFrame(chosen).merge(d, on="sta", how="left")
    sel["run"] = RUN
    out = Path(cfg["out"]) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    d["selected_stage_a"] = d.sta.isin(sel.sta)
    d["dist_quartile_edges_km"] = ";".join(f"{x:.1f}" for x in q)
    d.to_csv(out / "land_stations_meta.csv", index=False)
    sel.to_csv(out / "stations_stage_a.csv", index=False)
    pd.set_option("display.width", 250)
    print("distance quartile edges of the 83 candidates (km):", np.round(q, 1))
    print(sel[["sta", "cell", "why", "net", "elev_m", "dist_c_km", "n_tile_P", "n_tile_S", "grid_P", "grid_S",
               "placement_km", "sensor_above_surface_km"]].to_string(index=False))
    print("networks:", sel.net.value_counts().to_dict())


if __name__ == "__main__":
    main()
