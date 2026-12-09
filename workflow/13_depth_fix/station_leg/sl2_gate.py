"""F2a stage 2: R0 C0 gate (C0 it0 against v6.3 it0) and S9 C0_Thalo reproduction (against v6.3 it2). DRAFT/TEST RUN.

  python sl2_gate.py c0                 # -> checks/c0_gate.json, checks/c0_gate_events.csv
  python sl2_gate.py thalo              # -> tables/c0_thalo_vs_v63_it2.csv, checks/c0_thalo.json
  python sl2_gate.py chain ARM          # ARM_T (tile-only chain) against v6.3 it2 -> checks/<ARM>_T_vs_v63_it2.json

Controls are compared line by line after replacing the run root by a token (only paths may differ). Per event: status,
dz' (flattened z), dh, origin time, nphs, rms. Gate R0: same status for every event, abs(dz') and dh <= 0.01 km for every
event located in both.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sl2_common import CHK, PROD_ROOT, SCR, TAB, TILE, json_dump, log
from n1a_common import parse_event_hyp


def events(d):
    rows = {}
    for f in sorted(Path(d).glob("loc.*_v4_*.grid0.loc.hyp")):
        e, a = parse_event_hyp(f)
        if "ID" in e:
            e["n_arr"] = len(a)
            e["n_arr_w"] = int(sum(x["w"] > 0 for x in a))
            rows[e["ID"]] = e
    return rows


def compare(mine_dir, prod_dir, ids, tol=0.01):
    a, b = events(mine_dir), events(prod_dir)
    rows = []
    for i in ids:
        x, y = a.get(i), b.get(i)
        r = dict(ID=i, status=(x or {}).get("status", "NO_ROW"), v63_status=(y or {}).get("status", "NO_ROW"))
        if x and y and "zflat" in x and "zflat" in y:
            r.update(dz=x["z"] - y["z"], dh=float(np.hypot(x["x"] - y["x"], x["y"] - y["y"])),
                     dt_s=(pd.Timestamp(x["time"]) - pd.Timestamp(y["time"])).total_seconds(),
                     nphs=x["nphs"], v63_nphs=y["nphs"], rms=x["rms"], v63_rms=y["rms"], z=x["z"], v63_z=y["z"])
        rows.append(r)
    t = pd.DataFrame(rows)
    both = t[(t.status == "LOCATED") & (t.v63_status == "LOCATED")]
    s = dict(n=len(t), status_same=int((t.status == t.v63_status).sum()), located_both=len(both),
             max_abs_dz_km=float(both.dz.abs().max()) if len(both) else None,
             max_dh_km=float(both.dh.max()) if len(both) else None,
             max_abs_dt_s=float(both.dt_s.abs().max()) if len(both) else None,
             n_dz_or_dh_gt_tol=int(((both.dz.abs() > tol) | (both.dh > tol)).sum()),
             nphs_same=int((both.nphs == both.v63_nphs).sum()) if len(both) else 0,
             median_dz_km=float(both.dz.median()) if len(both) else None,
             median_abs_dz_km=float(both.dz.abs().median()) if len(both) else None,
             p90_abs_dz_km=float(both.dz.abs().quantile(.9)) if len(both) else None,
             median_dh_km=float(both.dh.median()) if len(both) else None,
             p90_dh_km=float(both.dh.quantile(.9)) if len(both) else None,
             n_abs_dz_gt_1km=int((both.dz.abs() > 1).sum()) if len(both) else 0,
             status_counts=t.status.value_counts().to_dict(), v63_status_counts=t.v63_status.value_counts().to_dict())
    s["pass"] = bool(s["status_same"] == len(t) and s["n_dz_or_dh_gt_tol"] == 0)
    return t, s


def control_diff(mine, prod, root_mine, root_prod):
    def norm(p, r):
        return [l.replace(str(r), "<ROOT>") for l in Path(p).read_text().splitlines()]
    a, b = norm(mine, root_mine), norm(prod, root_prod)
    return [dict(mine=x, v63=y) for x, y in zip(a, b) if x != y] + \
        ([dict(mine=f"{len(a)} lines", v63=f"{len(b)} lines")] if len(a) != len(b) else [])


def ids_of_tile():
    from n1a_common import read_blocks
    return [int(b.split("\n", 1)[0].split()[1].split("_")[1]) for b in read_blocks(PROD_ROOT / "plan" / "obs" / f"{TILE}.obs")]


def main():
    what = sys.argv[1]
    ids = ids_of_tile()
    if what == "c0":
        root = SCR / "arms" / "C0"
        t, s = compare(root / "it0" / TILE, PROD_ROOT / "it0" / TILE, ids)
        s["control_differences"] = control_diff(root / "it0" / TILE / "nlloc.in", PROD_ROOT / "it0" / TILE / "nlloc.in",
                                                root, PROD_ROOT)
        s["rule"] = "R0: same status for every event; abs(dz') and dh <= 0.01 km for every event located in both"
        t.to_csv(CHK / "c0_gate_events.csv", index=False)
        json_dump(s, CHK / "c0_gate.json")
        log(f"C0 gate: {s}")
    elif what in ("thalo", "chain"):
        arm = "C0_Thalo" if what == "thalo" else sys.argv[2]
        root = SCR / "arms" / arm
        out = {}
        for k in (1, 2):
            t, s = compare(root / f"it{k}" / TILE, PROD_ROOT / f"it{k}" / TILE, ids)
            s["control_differences"] = control_diff(root / f"it{k}" / TILE / "nlloc.in",
                                                    PROD_ROOT / f"it{k}" / TILE / "nlloc.in", root, PROD_ROOT)
            t["pass_"] = k
            out[f"it{k}"] = s
            if k == 2:
                (t.to_csv(TAB / "c0_thalo_vs_v63_it2.csv", index=False) if what == "thalo"
                 else t.to_csv(CHK / f"{arm}_T_vs_v63_it2_events.csv", index=False))
        json_dump(out, CHK / ("c0_thalo.json" if what == "thalo" else f"{arm}_T_vs_v63_it2.json"))
        log(f"{arm} against v6.3 it1/it2: {out}")


if __name__ == "__main__":
    main()
