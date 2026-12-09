"""F2a stage 2 phase 2a: depth reliability (depth-reliability skill; RULES.md section 6) on the NLLoc arms C0, C0_T, C1,
C1_T. DRAFT/TEST RUN.

  python sl2_reliab.py            # after sl2_score.py (reads tables/per_event_depths.csv)

Per arm: canonical catalog (depth_km = true depth below sea level, raw_depth_km = NLLoc flattened z', surface_km = merged
solid surface at the arm's own epicentre) in SCR/canon; `seismo depth above-surface`, `model-controlled`,
`station-trend` and `no-clamp`; the no-clamp difference after undoing the flattening (computed here, because the tool's
transforms are add/subtract only); the nearest-station jackknife (C0_jack against C0, NLLoc, production it0 recipe); the
swap test from the network 1D call (sl2_n1d.py: J1 against the v0.5.2 tile column, `seismo locate1d swap-test`).
Prerequisites recorded: forward check of the grids read (production v0.5.2 grids fail G6 at the OBS: F1 EL-123, W2
verifier B; no forward check passes for these grids), G1 status of the field (D-B166).
Writes OUT/depth_reliability.csv and OUT/checks/reliab/<arm>_*.{csv,json}.
"""
import json
import subprocess

import numpy as np
import pandas as pd

from sl2_common import CHK, OUT, SCR, TAB, json_dump, log
from n1a_common import unflatten

SEISMO = "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/bin/seismo"
ARMS = ["C0", "C0_T", "C1", "C1_T"]


def seismo(args, out):
    r = subprocess.run([SEISMO] + args + ["--out", str(out)], capture_output=True, text=True)
    try:
        j = json.loads(r.stdout) if r.stdout.strip() else {}
    except json.JSONDecodeError:
        j = {"raw": r.stdout[-2000:]}
    d = j.pop("details", {}) or {}
    j["details"] = {k: v for k, v in d.items() if not k.endswith("_ids") and k not in ("groups", "events")}
    j["exit_code"] = r.returncode
    j["stderr_tail"] = r.stderr[-500:]
    return j


def verdict(arm, rs, jk, sw):
    """reliability verdict from the numbers (no number is written into this code)."""
    h = rs[(rs.kind == "offset") & (rs.reference == "Hutchinson_all") & (rs.group == "own") & (rs.arm == arm)]
    parts = ["not interpretable: the grids read fail G6 at the OBS"]
    if arm.startswith("C1"):
        parts.insert(0, "pick-set control that cannot be read for depth (VF2a-B, EL-154, verdict line L4)")
    if sw.get("status") == "fail":
        parts.append("swap test fails (network 1D call)")
    if jk:
        parts.append(f"nearest-station jackknife median |dz| {jk['median_abs_dz_km']:.1f} km")
    if len(h) and pd.notna(h.median_offset_km.iloc[0]):
        parts.append(f"Hutchinson offset median {h.median_offset_km.iloc[0]:+.1f} km "
                     f"[{h.lo.iloc[0]:+.1f}, {h.hi.iloc[0]:+.1f}] (n = {int(h.n.iloc[0])})")
    return "; ".join(parts)


def main():
    pe = pd.read_csv(TAB / "per_event_depths.csv")
    rs = pd.read_csv(TAB / "reference_scores.csv")
    cd = SCR / "canon"
    cd.mkdir(exist_ok=True)
    ck = CHK / "reliab"
    ck.mkdir(parents=True, exist_ok=True)
    sw = json.loads((SCR / "n1d" / "swap_test.json").read_text())
    rows = []
    for arm in ARMS:
        t = pe[(pe.arm == arm) & (pe.status == "LOCATED")]
        c = pd.DataFrame(dict(event_id=t.ID.astype(str), time=t.time, latitude=t.lat, longitude=t.lon, lat=t.lat,
                              lon=t.lon, depth_km=t.depth, depth_datum="sea_level", raw_depth_km=t.zflat,
                              sig_z_km=t.sig_z, dist_min_km=t.dist_min, tier="none", surface_km=t.surface_km))
        f = cd / f"{arm}.csv"
        c.to_csv(f, index=False)
        rec = dict(arm=arm, n=len(c))
        rec["above_surface"] = seismo(["depth", "above-surface", str(f), "--surface-col", "surface_km"], ck / f"{arm}_above_surface.csv")
        rec["model_controlled"] = seismo(["depth", "model-controlled", str(f), "--surface-col", "surface_km", "--k", "1.5"],
                                         ck / f"{arm}_model_controlled.csv")
        rec["station_trend"] = seismo(["depth", "station-trend", str(f)], ck / f"{arm}_station_trend.csv")
        rec["no_clamp_tool"] = seismo(["depth", "no-clamp", str(f), "--transform", "none"], ck / f"{arm}_no_clamp.csv")
        rec["no_clamp_unflattened_max_diff_km"] = float(np.abs(unflatten(c.raw_depth_km) - c.depth_km).max())
        if arm == "C0":
            j = pe[(pe.arm == "C0_jack")].set_index("ID")
            b = t.set_index("ID")
            both = b.index[b.index.isin(j.index[j.status == "LOCATED"])]
            dz = j.depth.reindex(both) - b.depth.reindex(both)
            thr = np.maximum(2.0, 2 * b.sig_z.reindex(both))
            rec["jackknife"] = dict(events=int(len(both)), lost=int(len(b) - len(both)),
                                    lost_reason="no row (fewer than 5 picks without the nearest station) or REJECTED",
                                    median_dz_km=float(dz.median()), median_abs_dz_km=float(dz.abs().median()),
                                    p90_abs_dz_km=float(dz.abs().quantile(.9)), share_abs_dz_gt_10km=float((dz.abs() > 10).mean()),
                                    share_unstable=float((dz.abs() > thr).mean()),
                                    rule="unstable: |dz| > max(2 km, 2 sig_z)")
        json_dump(rec, ck / f"{arm}.json")
        mc, trd, jk = rec["model_controlled"], rec["station_trend"], rec.get("jackknife", {})
        rows.append(dict(arm=arm, n=len(c),
                         above_surface=rec["above_surface"].get("value"), above_surface_status=rec["above_surface"].get("status"),
                         share_model_controlled=mc.get("value"), model_controlled_status=mc.get("status"),
                         swap_test=f"{sw['status']}: {sw['message']} (seismo locate1d, J1 against the v0.5.2 tile column; "
                                   "same picks; the NLLoc arms themselves were not swapped)",
                         share_start_controlled="not applicable (oct-tree global search, no start)",
                         jackknife_median_abs_dz_km=jk.get("median_abs_dz_km"), jackknife_share_unstable=jk.get("share_unstable"),
                         jackknife_share_abs_dz_gt_10km=jk.get("share_abs_dz_gt_10km"),
                         station_trend_rho=trd.get("value"), station_trend_status=trd.get("status"),
                         no_clamp_tool_status=rec["no_clamp_tool"].get("status"),
                         no_clamp_unflattened_max_diff_km=rec["no_clamp_unflattened_max_diff_km"],
                         prerequisites="forward check: production v0.5.2 grids fail G6 at the OBS (F1 EL-123, W2 verifier B, "
                                       "N1a-D6); the corrected 0.25 km grids pass G6 in F2a stage 1 but are phase 2b; "
                                       "G1 PASS on the field (D-B166)",
                         verdict=verdict(arm, rs, jk, sw),
                         run="draft/test run (region config not signed off)"))
        log(f"reliability {arm}: done")
    pd.DataFrame(rows).to_csv(OUT / "depth_reliability.csv", index=False)


if __name__ == "__main__":
    main()
