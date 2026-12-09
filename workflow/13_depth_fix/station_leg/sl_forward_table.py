#!/usr/bin/env python
"""F2a stage 1: the forward table (one row per station, phase and output node spacing) from the laterally homogeneous
checks (sl_check.py), with
* rows counted here (not taken from `seismo forward compare`, which can clear with 0 rows: P-DF6);
* `seismo forward compare` rerun on the G6 domain (sources 0.5 km or more below the seafloor) and on all rows, per
  station, and once on the pooled G6-domain rows of every station (checks/forward/forward_check.json);
* a node test for the shallowest sources: the corrected grid AT its own nodes (no interpolation) against the exact
  time at the node, along the 0-degree profile, for nodes 0-0.5 km and 0.5-1.5 km below the station. If the nodes
  are right and the interpolated values at 0.25 km below the seafloor are not, the shallow-source error is the node
  spacing (trilinear interpolation across the sediment base), not the recipe.

Usage: python sl_forward_table.py --checks <study>/F/F2a/checks/forward/lathom/dx0.25 --out <study>/F/F2a
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import sl_common as C
import sl_grid as G

N = C.N
TOL = ["P:0.02:0.05", "S:0.035:0.0875"]


def seismo_compare(cand, ref, od, label):
    od.mkdir(parents=True, exist_ok=True)
    cand.to_csv(od / "candidate.csv", index=False, float_format="%.6f")
    ref.to_csv(od / "reference.csv", index=False, float_format="%.6f")
    p = subprocess.run(["seismo", "forward", "compare", "--candidate", str(od / "candidate.csv"), "--reference",
                        str(od / "reference.csv"), *sum([["--tol", t] for t in TOL], []), "--out-dir", str(od),
                        "--label", label], capture_output=True, text=True)
    try:
        j = json.loads(p.stdout)
    except json.JSONDecodeError:
        j = {}
    n_res = len(pd.read_csv(od / "forward_check_residuals.csv")) if (od / "forward_check_residuals.csv").exists() \
        else 0
    n_miss = len(pd.read_csv(od / "forward_check_missing.csv")) if (od / "forward_check_missing.csv").exists() else 0
    checks = {c.get("check_id"): c.get("status") for c in j.get("checks", [])} if isinstance(j.get("checks"), list) \
        else {}
    return dict(rc=p.returncode, verdict=j.get("verdict"), rows_in_candidate=len(cand), rows_residuals=n_res,
                rows_missing=n_miss, failed_checks=";".join(k for k, v in checks.items() if v != "pass"))


def node_test(name, lab="0.25km"):
    delta = 0.0 if C.station(name).land else G.DELTA_OBS
    st = C.station(name, delta)
    wd = G.WORK / "lathom" / f"dx0.25_d{delta:g}" / name / "out" / lab
    zb, vp, vs, _ = C.station_column(st)
    rows = []
    for ph, v in (("P", vp), ("S", vs)):
        h = N.read_hdr(str(wd / f"cascadia3d.{ph}.{name}.time.hdr"))
        T = np.fromfile(str(wd / f"cascadia3d.{ph}.{name}.time.buf"), "<f4").reshape(h["nx"], h["ny"], h["nz"])
        j = int(round((st.sy - h["y0"]) / h["dx"]))
        x = h["x0"] + h["dx"] * np.arange(h["nx"])
        r = np.hypot(x - st.sx, h["y0"] + h["dx"] * j - st.sy)
        keep = (x >= st.sx - 0.01) & (r <= 150)
        zt = N.unflat(h["z0"] + h["dx"] * np.arange(h["nz"]))
        for k in np.nonzero((zt >= st.z_sta + 1e-3) & (zt <= st.z_sta + 1.5))[0]:
            te = C.exact(zb, v, float(zt[k]), st.z_sta, r[keep])
            rows.append(pd.DataFrame(dict(station=name, phase=ph, r=r[keep], h=zt[k] - st.z_sta,
                                          dt=T[keep, j, k] - te)))
    d = pd.concat(rows)
    out = []
    for (ph, cls), g in d.groupby(["phase", pd.cut(d.h, [0, 0.5, 1.5])], observed=True):
        out.append(dict(station=name, phase=ph, nodes_below_station=str(cls), n=len(g),
                        median=round(float(g.dt.median()), 4), p95abs=round(float(g.dt.abs().quantile(0.95)), 4),
                        maxabs=round(float(g.dt.abs().max()), 4)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="", help="suffix of the outputs; the pooled compare goes to checks/forward only "
                                              "without a tag (the shipped definition), else to checks/forward/pooled<tag>")
    a = ap.parse_args()
    chk, out = Path(a.checks), Path(a.out)
    rows, nodes, pool_c, pool_r = [], [], [], []
    for sd in sorted(p for p in chk.iterdir() if (p / "summary.json").exists()):
        s = json.loads((sd / "summary.json").read_text())
        name = s["station"]["name"]
        st = s["station"]
        for lab in s["outputs"]:
            dt = pd.read_csv(sd / f"dt_{lab}_vs_vb.csv")
            cand = pd.read_csv(sd / f"candidate_{lab}.csv")
            ref = pd.read_csv(sd / "reference_vb.csv")
            g6ids = set(dt.loc[dt.h_bsf >= 0.5, "event_id"])
            sc_g6 = seismo_compare(cand[cand.event_id.isin(g6ids)], ref[ref.event_id.isin(g6ids)],
                                   chk.parent / "compare_g6_domain" / f"{name}_{lab}",
                                   f"F2a corrected station leg, {name}, {lab} nodes, sources >= 0.5 km bsf, vs exact")
            sc_all = s[lab]["vb"]["seismo_compare"]
            r = s[lab]["vb"]
            for ph in ("P", "S"):
                g = r["g6"][ph]
                row = dict(station=name, phase=ph, nodes=lab, delta_km=st["delta"], z_sta=st["z_sta"],
                           sed_km=round(st["sed"], 4), land=st["land"], rows_merged_both_phases=r["rows_merged"],
                           rows_g6=g["n"], median=g["median"], p95abs=g["p95abs"], maxabs=g["maxabs"],
                           g6_pass=g["passes"],
                           outside_near_zone_n=r["outside_near_zone"][ph]["n"],
                           outside_near_zone_median=r["outside_near_zone"][ph]["median"],
                           outside_near_zone_p95abs=r["outside_near_zone"][ph]["p95abs"],
                           near_zone_n=r["near_zone_1d_by_construction"][ph]["n"],
                           near_zone_median=r["near_zone_1d_by_construction"][ph]["median"],
                           near_zone_p95abs=r["near_zone_1d_by_construction"][ph]["p95abs"],
                           shallow_lt2_median=r["shallow_lt2"][ph]["median"],
                           shallow_lt2_p95abs=r["shallow_lt2"][ph]["p95abs"],
                           deep_ge2_median=r["deep_ge2"][ph]["median"], deep_ge2_p95abs=r["deep_ge2"][ph]["p95abs"],
                           h0p25_n=r["sediment_sources"][ph]["n"], h0p25_median=r["sediment_sources"][ph]["median"],
                           h0p25_p95abs=r["sediment_sources"][ph]["p95abs"],
                           h0p25_pass=r["sediment_sources"][ph]["passes"],
                           slope_s_per_100km=r["slope_dt_per_100km"][ph],
                           dist_median_0_5=r["by_distance_median"].get(f"{ph}(-0.1, 5.0]"),
                           dist_median_100_151=r["by_distance_median"].get(f"{ph}(100.0, 151.0]"),
                           vs_seismo_ref_median=s[lab]["seismo"]["g6"][ph]["median"],
                           vs_seismo_ref_p95abs=s[lab]["seismo"]["g6"][ph]["p95abs"],
                           seismo_g6domain_verdict=sc_g6["verdict"], seismo_g6domain_rows=sc_g6["rows_residuals"],
                           seismo_g6domain_missing=sc_g6["rows_missing"], seismo_g6domain_failed=sc_g6["failed_checks"],
                           seismo_all_rows_verdict=sc_all["verdict"],
                           seismo_all_rows_failed=";".join(k for k, v in (sc_all["checks"] or {}).items()
                                                           if v != "pass"))
                rows.append(row)
            if lab == "0.25km":
                c = cand[cand.event_id.isin(g6ids)].copy()
                rr = ref[ref.event_id.isin(g6ids)].copy()
                c["event_id"] = name + "_" + c.event_id
                rr["event_id"] = name + "_" + rr.event_id
                pool_c.append(c)
                pool_r.append(rr)
        nodes += node_test(name)
        print(name, "done", flush=True)
    ft = pd.DataFrame(rows)
    ft.insert(0, "column", C.COLUMN)
    ft.to_csv(out / f"forward_table{a.tag}.csv", index=False)
    pd.DataFrame(nodes).to_csv(out / "checks" / "forward" / f"node_test_shallow{a.tag}.csv", index=False)
    pc, pr = pd.concat(pool_c), pd.concat(pool_r)
    pd_ = out / "checks" / "forward" / (f"pooled{a.tag}" if a.tag else "")
    sc = seismo_compare(pc, pr, pd_,
                        f"F2a corrected station leg ({C.COLUMN} station column), 0.25 km nodes, 10 tile OBS + OZB.CN "
                        "pooled, sources >= 0.5 km bsf, laterally homogeneous station columns vs exact layered times "
                        "(vb_exact)")
    (pd_ / "pooled_compare_rows.json").write_text(json.dumps(dict(sc, column=C.COLUMN), indent=1))
    print("pooled:", sc)
    m = ft[ft.nodes == "0.25km"]
    print(m.groupby("phase")[["g6_pass", "h0p25_pass"]].sum(), len(m) // 2, "stations")


if __name__ == "__main__":
    main()
