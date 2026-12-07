"""v0.4.4 (D-B162) scripted gates of the rebuild chain (run_chain.sh). Each gate writes <v044.out>/gates/<name>.json,
appends one line to <v044.out>/gates/gates.md and exits 1 on a hard failure. Impossible results (NaN, events above the
true surface or above tomoDD's floor) are counted and reported, never clamped, moved or dropped: they stop the chain
so the cause can be traced (hard rule 3).

  python b2_v044_gates.py run REGION TAG [--old-root DIR]
      hard: log 'exit 0'; Output_Files tomoDD.reloc, Vp_model.dat, Vs_model.dat, model_geo.npz; 12 iterations; binary
      (run manifest) under params v044.binaries; tomoDD-SE.inp byte-identical to the v0.4.2 run's; weighted and absolute
      rms lower at the end than at the start; no NaN or non-positive node velocity; no NaN hypocentre; floored stages:
      no final hypocentre above the true surface (b4_surface.surface_m) or more than 2 m above tomoDD's floor.
      no air quake in tomoDD-SE.log and as many final hypocentres as input events (nothing dropped).
      reported: rms start/final (and v0.4.2's), events kept, floor lines / events parked at the floor / not met,
      negative depths, Vp, Vs and Vp/Vs ranges of the interior nodes, hypocentre shifts against v0.4.2, run time.
  python b2_v044_gates.py merge FILE REFFILE
      hard: file opens; merge rule attributes (excluded and gated tiles, gate_max_smooth, vpvs_min, dws_s_min) equal to
      the v0.4.2 merge's; same grid; NaN only where v0.4.2 has NaN; positive velocities.
      reported: Vp, Vs, Vp/Vs ranges; v0.4.4 - v0.4.2 by depth (rms, max |d|) on covered nodes.
  python b2_v044_gates.py product
      hard: nodes_written.json failed_checks == []; staged files exist with the sha256 written; no registry row for v0.4.4.
Default env python (product: reads netCDF only).
"""
import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from manifest import load_params  # noqa: E402

P = load_params()
T, V = P["tomodd"], P["v044"]
RUNS = Path(T["runs"])
OUT = Path(os.environ.get("V044_GATES_OUT") or Path(V["out"]) / "gates")   # env: prep checks write elsewhere
OLD_ROOT = Path("/wd1/mdenolle_data/tomo_v1/b2_tomodd")
EPS_KM, AT_FLOOR_KM = 0.002, 0.005          # as b2_v041_analyse (REAL*4 positions; 'at the floor' within 5 m)


def parse_log(run):
    txt = (run / "tomoDD-SE.log").read_text(errors="replace")
    wt = [float(x) for x in re.findall(r"weighted ct rms \[s\][^=]*=\s+([-\d.]+)", txt)]
    ab = [float(x) for x in re.findall(r"absolute ct rms \[s\] =\s+([-\d.]+)", txt)]
    ev = [int(x) for x in re.findall(r"# events =\s+(\d+)", txt)]
    aq = [int(x) for x in re.findall(r"Number of air quakes \(AQ\) =\s+(\d+)", txt)]
    it = [int(x) for x in re.findall(r"Iteration\s+(\d+) finished", txt)]
    hits = [ln.split()[1] for ln in txt.splitlines() if ln.startswith(">>>Floor: ")]
    notmet = [ln for ln in txt.splitlines() if ln.startswith(">>>Floor not met")]
    return dict(rms_wt=(wt[0], wt[-1]) if wt else None, rms_abs=(ab[0], ab[-1]) if ab else None,
                events_final=ev[-1] if ev else None, aq_total=sum(aq), iterations=max(it) if it else 0,
                floor_lines=len(hits), floor_events=len(set(hits)), floor_not_met=len(notmet))


def rng(a):
    a = np.asarray(a, float)
    return [round(float(np.nanmin(a)), 4), round(float(np.nanmax(a)), 4)]


def emit(name, rec, hard):
    OUT.mkdir(parents=True, exist_ok=True)
    rec = dict(gate=name, time=datetime.now().astimezone().isoformat(timespec="seconds"), problems=hard, **rec)
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))
    with open(OUT / "gates.md", "a") as f:
        f.write(f"- {rec['time']} {name}: {'PASS' if not hard else 'FAIL ' + '; '.join(hard)} "
                f"({json.dumps(rec.get('summary', {}), default=str)})\n")
    print(json.dumps(rec, indent=1, default=str))
    sys.exit(1 if hard else 0)


def gate_run(region, tag, old_root):
    import b2_v040_analyse as A
    import b2_v041_analyse as F
    import b2_tomodd_floor as FLR
    run, old = RUNS / region / tag, old_root / region / tag
    hard, rec = [], {}
    lg = RUNS / region / f"{tag}.log"
    if not (lg.exists() and "exit 0" in lg.read_text(errors="replace")):
        hard.append(f"{lg}: no 'exit 0'")
    for f in ("tomoDD.reloc", "tomoDD.reloc_geo", "Vp_model.dat", "Vs_model.dat", "model_geo.npz"):
        if not (run / "Output_Files" / f).exists() or (run / "Output_Files" / f).stat().st_size == 0:
            hard.append(f"Output_Files/{f} missing or empty")
    if hard:
        emit(f"run_{region}_{tag}", dict(run=str(run)), hard)
    man = json.loads(next(run.glob("*.manifest.json")).read_text())
    binary = man["params"]["binary"]
    rec["binary"] = binary
    if not binary.startswith(str(V["binaries"])):
        hard.append(f"binary {binary} is not under {V['binaries']}")
    inp_same = (run / "tomoDD-SE.inp").read_bytes() == (old / "tomoDD-SE.inp").read_bytes()
    rec["inp_identical_to_v042"] = inp_same
    if not inp_same:
        hard.append("tomoDD-SE.inp differs from the v0.4.2 run's")
    L, L0 = parse_log(run), parse_log(old)
    rec["log"], rec["log_v042"] = L, L0
    nit = sum(s[0] for s in T["inp"]["sets"])
    if L["iterations"] != nit:
        hard.append(f"{L['iterations']} iterations finished, expected {nit}")
    for k in ("rms_wt", "rms_abs"):
        if not L[k] or not L[k][1] < L[k][0]:
            hard.append(f"{k} did not decrease: {L[k]}")
    g = np.load(run / "Output_Files" / "model_geo.npz")
    vp, vs = g["vp"][1:-1, 1:-1, 1:-1], g["vs"][1:-1, 1:-1, 1:-1]
    rec["interior_vp_range"], rec["interior_vs_range"], rec["interior_vpvs_range"] = rng(vp), rng(vs), rng(vp / vs)
    nn = int((~np.isfinite(vp)).sum() + (~np.isfinite(vs)).sum())
    npos = int((vp <= 0).sum() + (vs <= 0).sum())
    rec["nan_nodes"], rec["nonpositive_nodes"] = nn, npos
    if nn or npos:
        hard.append(f"model: {nn} non-finite, {npos} non-positive node velocities")
    g0 = np.load(old / "Output_Files" / "model_geo.npz")
    d = vp - g0["vp"][1:-1, 1:-1, 1:-1]
    rec["dvp_vs_v042"] = dict(rms=round(float(np.sqrt(np.nanmean(d ** 2))), 4), max_abs=round(float(np.nanmax(np.abs(d))), 4))
    floored = T["regions"].get(region, {}).get("floor_spacing_s") is not None
    F.RUNS = RUNS
    fin = F.final_positions(region, int(tag.split("_s")[1]), floored)
    rec["events_final"] = len(fin)
    rec["events_input"] = int(pd.read_csv(RUNS / region / "inputs" / "events.csv").shape[0])
    rec["nan_hypocentres"] = int(fin[["lat", "lon", "depth"]].isna().any(axis=1).sum())
    rec["negative_depth_bsl"] = int((fin.depth < 0).sum())
    rec["above_true_surface"] = int((fin.below_surface_km < 0).sum())
    if rec["nan_hypocentres"]:
        hard.append(f"{rec['nan_hypocentres']} NaN hypocentres")
    # air quakes (events tomoDD moved above the surface and dropped) and events lost between input and output are
    # impossible results hidden by dropping data (hard rule 3): stop and trace. Every v0.4.2 run had 0 and none lost.
    if L["aq_total"]:
        hard.append(f"{L['aq_total']} air quakes in tomoDD-SE.log (events dropped above the surface: trace, never drop)")
    if rec["events_final"] != rec["events_input"]:
        hard.append(f"{rec['events_final']} final hypocentres for {rec['events_input']} input events")
    if floored:
        rec["at_floor"] = int(fin.at_floor.sum())
        rec["above_floor_gt_2m"] = int((fin.above_floor_km > EPS_KM).sum())
        if rec["above_true_surface"] or rec["above_floor_gt_2m"]:
            hard.append(f"{rec['above_true_surface']} final hypocentres above the true surface, "
                        f"{rec['above_floor_gt_2m']} more than 2 m above the floor (computation error: trace, never clamp)")
    F.RUNS = old_root
    fo = F.final_positions(region, int(tag.split("_s")[1]), floored)
    F.RUNS = RUNS
    m = fin.merge(fo, on="ID", suffixes=("", "_42"))
    dz = m.depth - m.depth_42
    dh = 111.19 * np.hypot(m.lat - m.lat_42, (m.lon - m.lon_42) * np.cos(np.deg2rad(m.lat)))
    rec["shift_vs_v042"] = dict(events=len(m), dz_median=round(float(dz.median()), 3),
                                dz_p05_p95=[round(float(dz.quantile(0.05)), 3), round(float(dz.quantile(0.95)), 3)],
                                dh_median_km=round(float(dh.median()), 3), dz_abs_gt_5km=int((dz.abs() > 5).sum()))
    rec["at_floor_v042"] = int(fo.at_floor.sum()) if floored else None
    tm = (run / "time.txt").read_text().split()
    rec["wall_min"] = round(float(tm[-6]) / 60, 1) if len(tm) >= 6 else None
    rec["summary"] = dict(rms_abs=L["rms_abs"], rms_abs_v042=L0["rms_abs"], floor_events=L["floor_events"],
                          floor_events_v042=L0["floor_events"], above_surface=rec["above_true_surface"],
                          dz_median=rec["shift_vs_v042"]["dz_median"], wall_min=rec["wall_min"])
    emit(f"run_{region}_{tag}", rec, hard)


def gate_merge(f, ref):
    import xarray as xr
    hard, rec = [], {}
    a, b = xr.open_dataset(f), xr.open_dataset(ref)
    for c in ("longitude", "latitude", "depth"):
        if not np.array_equal(a[c].values, b[c].values):
            hard.append(f"grid {c} differs from {ref}")
    keys = [k for k in b.attrs if k.startswith("merge_") or k in ("excluded_tiles", "gated_tiles", "gate_max_smooth",
                                                                    "vpvs_min", "dws_s_min", "tiles_without_mask")]
    rule = {k: (a.attrs.get(k), b.attrs.get(k)) for k in keys if any(w in k for w in (
        "excluded", "gated", "gate_max", "vpvs_min", "dws_s_min", "without_mask", "taper", "floor", "mask"))}
    rec["rule_attrs"] = rule
    bad = [k for k, (x, y) in rule.items() if str(x) != str(y)]
    if bad:
        hard.append(f"merge rule attributes differ from v0.4.2: {bad}")
    for v in ("Vp", "Vs"):
        x, y = a[v].values, b[v].values
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            hard.append(f"{v}: NaN pattern differs from v0.4.2 ({int(np.isnan(x).sum())} vs {int(np.isnan(y).sum())})")
        if np.nanmin(x) <= 0:
            hard.append(f"{v}: non-positive values")
        rec[f"{v}_range"] = rng(x)
    rec["VpVs_range"] = rng(a.Vp.values / a.Vs.values)
    by = []
    for k, z in enumerate(a.depth.values):
        dp, ds = a.Vp.values[k] - b.Vp.values[k], a.Vs.values[k] - b.Vs.values[k]
        by.append(dict(depth=float(z), dvp_rms=round(float(np.sqrt(np.nanmean(dp ** 2))), 4),
                       dvp_max_abs=round(float(np.nanmax(np.abs(dp))), 4),
                       dvs_rms=round(float(np.sqrt(np.nanmean(ds ** 2))), 4),
                       dvs_max_abs=round(float(np.nanmax(np.abs(ds))), 4)))
    rec["diff_vs_v042_by_depth"] = by
    if "vs_reverted" in a:
        rec["vs_reverted"] = [int(np.nansum(a.vs_reverted.values)), int(np.nansum(b.vs_reverted.values))]
    rec["summary"] = dict(Vp=rec["Vp_range"], Vs=rec["Vs_range"], VpVs=rec["VpVs_range"],
                          dvp_rms_max_depth=max(r["dvp_rms"] for r in by))
    emit(f"merge_{Path(f).stem}", rec, hard)


def gate_product():
    hard, rec = [], {}
    nw = json.loads((Path(V["out"]) / "product" / "nodes_written.json").read_text())
    rec["failed_checks"] = nw["failed_checks"]
    if nw["failed_checks"]:
        hard.append(f"nodes_written failed_checks {nw['failed_checks']}")
    for k, v in nw["files"].items():
        p = Path(v["path"])
        if not p.exists():
            hard.append(f"{p} missing")
        elif p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() != v["sha256"]:
            hard.append(f"{p} sha256 differs from nodes_written.json")
    reg = Path(T["models"]["store"]) / T["models"]["name"] / "registry.csv"
    if reg.exists():
        r = pd.read_csv(reg, dtype={"version": str})
        if (r.version == str(V["version"])).any():
            hard.append(f"v{V['version']} has a registry row in {reg} (D-B162: not registered by this chain)")
    rec["checks"] = nw["checks"]
    rec["summary"] = dict(files={k: v["path"] for k, v in nw["files"].items()}, vpvs_rock=nw["checks"].get("vpvs_rock_min_max"))
    emit("product_v044", rec, hard)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "merge", "product"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--old-root", default=str(OLD_ROOT))
    a = ap.parse_args()
    if a.cmd == "run":
        gate_run(a.args[0], a.args[1], Path(a.old_root))
    elif a.cmd == "merge":
        gate_merge(a.args[0], a.args[1])
    else:
        gate_product()


if __name__ == "__main__":
    main()
