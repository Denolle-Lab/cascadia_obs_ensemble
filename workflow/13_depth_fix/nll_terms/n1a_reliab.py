"""N1a depth-reliability checks per tile set and arm (PRIVATE; canonical tables in SCR/canon, outputs in OUT/checks).

  python n1a_reliab.py

For it0, the converged static arm and the converged SSST arm of each set: a canonical catalog (DESIGN.md 3.4: event_id,
time, latitude, longitude, depth_km bsl, depth_datum sea_level, raw_depth_km = the locator's flattened z', sig_z_km,
dist_min_km = nearest station used by NLLoc, surface_km = merged solid surface at the epicentre), then
  seismo depth above-surface   (--surface-col surface_km)
  seismo depth model-controlled (--surface-col surface_km, k = 1.5: nearest station farther than 1.5 focal depths)
  seismo depth station-trend   (depth against nearest-station distance)
and two checks without a seismo tool (plugin gap, written here):
  no-clamp: depth_km equals the inverse Earth-flattening of raw_depth_km for every event (largest difference);
  jackknife: depth change when the station nearest to the it0 epicentre is removed (n1a_run.py jack), share of events
             moving more than max(2 km, 2 sig_z).
Writes OUT/depth_reliability.csv (one row per set and arm) and OUT/checks/reliab/*.json.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from n1a_common import OUT, SCR, log, unflatten

SEISMO = "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/bin/seismo"


def final_runs():
    out = []
    for sname in ("nootka", "blanco"):
        out.append((sname, "it0", SCR / "runs" / f"it0_{sname}"))
        f = SCR / "static" / sname / "static.json"
        if f.exists():
            K = json.loads(f.read_text())["iterations"]
            out.append((sname, f"static_it{K}", SCR / "runs" / f"static_{sname}_it{K}"))
        for sd in sorted((SCR / "ssst").glob(f"{sname}*")):
            if (sd / "ssst.json").exists():
                k = json.loads((sd / "ssst.json").read_text())["passes"]
                out.append((sname, f"{sd.name.replace(sname, 'ssst')}_it{k}", sd / f"it{k}"))
    return out


def seismo(args, out):
    r = subprocess.run([SEISMO] + args + ["--out", str(out)], capture_output=True, text=True)
    try:
        j = json.loads(r.stdout) if r.stdout.strip() else {}
    except json.JSONDecodeError:
        j = {"raw": r.stdout[-2000:]}
    d = j.pop("details", {}) or {}
    j["details"] = {k: v for k, v in d.items() if not k.endswith("_ids") and k != "groups"}
    if "groups" in d:
        j["details"]["groups"] = d["groups"][:6]
    j["exit_code"] = r.returncode
    j["stderr_tail"] = r.stderr[-500:]
    return j


def main():
    pe = pd.read_parquet(SCR / "per_event_depths.parquet")
    cd = SCR / "canon"
    cd.mkdir(exist_ok=True)
    ck = OUT / "checks" / "reliab"
    ck.mkdir(parents=True, exist_ok=True)
    rows = []
    for sname, arm, rd in final_runs():
        ev = pd.read_parquet(rd / "events.parquet")
        ev = ev[ev.status == "LOCATED"].copy()
        armkey, it = (arm, 0) if arm == "it0" else (arm.split("_it")[0], int(arm.split("_it")[1]))
        p = pe[(pe.set == sname) & (pe.arm == armkey) & (pe.it == it)].set_index("ID")
        c = pd.DataFrame(dict(event_id=ev.ID.astype(str), time=ev.time, latitude=ev.lat, longitude=ev.lon, lat=ev.lat, lon=ev.lon,
                              depth_km=ev.depth, depth_datum="sea_level", raw_depth_km=ev.zflat, sig_z_km=ev.sig_z,
                              dist_min_km=ev.dist_min, tier="none",
                              surface_km=ev.ID.map(p.bsf - p.depth).values))
        f = cd / f"{sname}_{arm}.csv"
        c.to_csv(f, index=False)
        rec = dict(set=sname, arm=arm, n=len(c))
        rec["above_surface"] = seismo(["depth", "above-surface", str(f), "--surface-col", "surface_km"],
                                      ck / f"{sname}_{arm}_above_surface.csv")
        rec["model_controlled"] = seismo(["depth", "model-controlled", str(f), "--surface-col", "surface_km", "--k", "1.5"],
                                         ck / f"{sname}_{arm}_model_controlled.csv")
        rec["station_trend"] = seismo(["depth", "station-trend", str(f)], ck / f"{sname}_{arm}_station_trend.csv")
        rec["no_clamp_max_diff_km"] = float(np.abs(unflatten(c.raw_depth_km) - c.depth_km).max())
        # jackknife (nearest station removed), same terms as the arm where it was run
        jl = {"it0": f"jack_it0_{sname}", "static": f"jack_static_{sname}"}.get(armkey)
        if jl and (SCR / "runs" / jl / "events.parquet").exists():
            j = pd.read_parquet(SCR / "runs" / jl / "events.parquet").set_index("ID")
            b = ev.set_index("ID")
            both = b.index[b.index.isin(j.index[j.status == "LOCATED"])]
            dz = (j.depth.reindex(both) - b.depth.reindex(both))
            thr = np.maximum(2.0, 2 * b.sig_z.reindex(both))
            rec["jackknife"] = dict(events=int(len(both)), lost=int(len(b) - len(both)),
                                    median_dz_km=float(dz.median()), median_abs_dz_km=float(dz.abs().median()),
                                    p90_abs_dz_km=float(dz.abs().quantile(.9)),
                                    share_unstable=float((dz.abs() > thr).mean()))
        (ck / f"{sname}_{arm}.json").write_text(json.dumps(rec, indent=1, default=str))
        mc, trd, jk = rec["model_controlled"], rec["station_trend"], rec.get("jackknife", {})
        rows.append(dict(unit=f"{sname} seaward" if sname == "nootka" else "Blanco", arm=arm, n=len(c),
                         above_surface=rec["above_surface"].get("value"),
                         above_surface_status=rec["above_surface"].get("status"),
                         share_model_controlled=mc.get("details", {}).get("per_unit", {}).get("all", {}).get("share", mc.get("value")),
                         model_controlled_status=mc.get("status"),
                         share_start_controlled="not_applicable (oct-tree global search, no start)",
                         swap_test_dz_km="not run in N1a (needs new grids or a 1D swap; main session swap tests)",
                         jackknife_median_abs_dz_km=jk.get("median_abs_dz_km"), jackknife_share_unstable=jk.get("share_unstable"),
                         station_trend_rho=trd.get("value"), station_trend_status=trd.get("status"),
                         no_clamp_max_diff_km=rec["no_clamp_max_diff_km"],
                         prerequisites="forward check: production NLL grids time_v6_v0.5.2 fail G6 at the OBS (F1 EL-123 and "
                                       "W2 verifier B: per-station S error -0.44 to +0.24 s plus 0.2-0.6 s varying with source "
                                       "depth in the top 4 km; N1a-D6); no forward_check.json in N1a (N1a-D1); G1 PASS on the "
                                       "field (D-B166)",
                         verdict="not interpretable (model-controlled offshore; grids fail G6 at the OBS; references fail)"))
        log(f"reliability {sname} {arm}: done")
    pd.DataFrame(rows).to_csv(OUT / "depth_reliability.csv", index=False)


if __name__ == "__main__":
    main()
