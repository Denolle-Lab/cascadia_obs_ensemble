"""P2 stage 1 (track P, plan EL-110): calibration of the Ps-P -> tS conversion at the OBS within 10 km of a Zhu 2020
active-source site (independent values; nothing is fitted to them).

Rule (from the P2 plan card, declared before stage 1 ran): a site passes if the Ps-P-derived tS (oceanic map,
sed_convert.oceanic_from_dt, on the station's selected local Ps-P with flag A or B) is within 15 % of Zhu's tS, OR
the measured Ps-P dT is within 0.3 s of Zhu's dT. A station whose selected Ps-P is C, X or none does not pass
("not measured"). The per-band values (1-8 and 2-10 Hz) are reported against Zhu as well, but only the selected
value decides.
Sites with several OBS (re-deployments at one place): the OBS nearest the Zhu site is the decisive one (the 7 OBS
named in P/method_calibration.md); the others are reported as replicates (role "replicate") and do not change the
site count. Declared 2026-12-08 23:15 PST, before any stage-1 stack was computed.
The conversion may be labelled "calibrated" only if >= 5 of the sites pass AND the VP1 verifiers do
not reject it; this script reports the count, it does not set the label.

Input: a p06_table.py output restricted to the stage-1 stations (--table), the P-lit per-site table (--lit).
Output: --dest csv (one row per stage-1 OBS) and <dest>.json (counts).

Usage: python p13_calibration.py --table <stage1_table.csv> --dest <calibration_stage1.csv>
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sed_convert import oceanic_from_dt  # noqa: E402

LIT = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/P/lit/derived/persite_sdelay_cascadia.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--lit", default=LIT)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--tags", default="local_mid,local_hi")
    ap.add_argument("--tol-rel", type=float, default=0.15)
    ap.add_argument("--tol-dt", type=float, default=0.30)
    a = ap.parse_args()
    T = pd.read_csv(a.table)
    L = pd.read_csv(a.lit)
    zh = L[L.source == "zhu2020"].set_index("site_or_station")
    out = []
    for r in T.itertuples():
        if not isinstance(getattr(r, "lit_zhu_site", None), str):
            continue
        z = zh.loc[r.lit_zhu_site]
        o = dict(station=f"{r.station}.{r.network}", setting=r.setting, zhu_site=r.lit_zhu_site,
                 zhu_dist_km=r.lit_zhu_dist_km, zhu_dT_s=z.dT_s, zhu_tS_s=z.tS_vert_s_derived, zhu_H_km=z.H_km,
                 zhu_water_km=z.water_depth_km, obs_water_km=r.water_depth_km)
        for tag in a.tags.split(","):
            v = getattr(r, f"psp_{tag}_s", np.nan)
            o[f"{tag}_dT_s"] = v
            o[f"{tag}_n"] = getattr(r, f"psp_{tag}_n", np.nan)
            o[f"{tag}_flag"] = getattr(r, f"psp_{tag}_flag", "")
            o[f"{tag}_dT_minus_zhu_s"] = v - z.dT_s if np.isfinite(v) else np.nan
            t = oceanic_from_dt(v, 0.12)[0] if np.isfinite(v) else np.nan
            o[f"{tag}_tS_over_zhu"] = t / z.tS_vert_s_derived if np.isfinite(t) else np.nan
        fl = r.psp_flag if isinstance(r.psp_flag, str) else "none"
        o.update(psp_flag=fl, psp_source=getattr(r, "psp_source", ""), psp_dT_s=getattr(r, "psp_s", np.nan),
                 psp_n=getattr(r, "psp_n", np.nan), psp_tS_s=getattr(r, "psp_tS_s", np.nan),
                 psp_tS_lo_s=getattr(r, "psp_tS_lo_s", np.nan), psp_tS_hi_s=getattr(r, "psp_tS_hi_s", np.nan),
                 psp_H_km=getattr(r, "psp_H_km", np.nan))
        if fl in ("A", "B") and np.isfinite(o["psp_tS_s"]):
            rel = o["psp_tS_s"] / z.tS_vert_s_derived - 1.0
            ddt = o["psp_dT_s"] - z.dT_s
            p_rel, p_dt = abs(rel) <= a.tol_rel, abs(ddt) <= a.tol_dt
            o.update(tS_rel_diff=rel, dT_diff_s=ddt, pass_tS_15pct=p_rel, pass_dT_0p3s=p_dt,
                     site_pass=bool(p_rel or p_dt), status="pass" if (p_rel or p_dt) else "fail")
        else:
            o.update(tS_rel_diff=np.nan, dT_diff_s=np.nan, pass_tS_15pct=False, pass_dT_0p3s=False, site_pass=False,
                     status=f"not measured (Ps-P flag {fl})")
        o.update(rychert_dT_s=getattr(r, "lit_rychert_dT_s", np.nan), hv_flag=getattr(r, "hv_flag", ""),
                 f0_med_hz=getattr(r, "f0_med_hz", np.nan), tS_hv_k_s=getattr(r, "tS_hv_k_s", np.nan),
                 tS_hv_k_method=getattr(r, "tS_hv_k_method", ""),
                 v052_tS_2km_s=r.v052_tS_2km_s, term_it0_static_S_s=r.term_it0_static_S_s,
                 res_it2_med_S_s=getattr(r, "res_it2_med_S_s", np.nan))
        out.append(o)
    O = pd.DataFrame(out)
    O["role"] = "replicate"
    O.loc[O.groupby("zhu_site").zhu_dist_km.idxmin().values, "role"] = "decisive"
    O = O.sort_values(["zhu_site", "zhu_dist_km"]).reset_index(drop=True)
    O.to_csv(a.dest, index=False, float_format="%.4f")
    D = O[O.role == "decisive"]
    R = O[O.role == "replicate"]
    n_pass = int(D.site_pass.sum()) if len(D) else 0
    summ = dict(n_sites=len(D), n_pass=n_pass, n_fail=int((D.status == "fail").sum()),
                n_not_measured=int(D.status.str.startswith("not measured").sum()),
                replicates=len(R), replicates_pass=int(R.site_pass.sum()),
                replicates_fail=int((R.status == "fail").sum()),
                replicates_not_measured=int(R.status.str.startswith("not measured").sum()),
                criterion=f"tS within {a.tol_rel:.0%} of Zhu or dT within {a.tol_dt} s; >= 5 of 7 sites to allow "
                          "the label 'calibrated' (and VP1 must not reject the conversion)",
                calibration_count_met=n_pass >= 5,
                passed=D[D.site_pass].station.tolist(), failed=D[D.status == "fail"].station.tolist(),
                not_measured=D[D.status.str.startswith("not measured")].station.tolist())
    json.dump(summ, open(os.path.splitext(a.dest)[0] + ".json", "w"), indent=1)
    show = ["station", "role", "zhu_site", "zhu_dist_km", "zhu_dT_s", "zhu_tS_s", "local_mid_dT_s", "local_mid_n",
            "local_mid_flag", "local_hi_dT_s", "local_hi_n", "local_hi_flag", "psp_flag", "psp_dT_s", "psp_tS_s",
            "tS_rel_diff", "dT_diff_s", "status"]
    print(O[[c for c in show if c in O]].round(3).to_string(index=False))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
