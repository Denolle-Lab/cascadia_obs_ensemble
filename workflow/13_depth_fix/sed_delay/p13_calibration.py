"""P2 stage 1 (track P, plan EL-110): calibration of the Ps-P -> tS conversion at the OBS within 10 km of a Zhu 2020
active-source site (independent values; nothing is fitted to them).

Rule (from the P2 plan card, declared before stage 1 ran): a site passes if the Ps-P-derived tS (oceanic map,
sed_convert.oceanic_interval, on the station's p15_rf_arms.py value with flag A or B) is within 15 % of Zhu's tS,
OR the measured Ps-P dT is within 0.3 s of Zhu's dT.
Added after VP1-B (EL-114), before the stage-1 arms run: the value must come from at least 10 events (psp_n), and
must be the same positive peak in the chain (arm S) and in the independent arm (arm E: per-event P-motion rotation,
iterative time-domain deconvolution) within 0.1 s (p15 flag rule). If the arms disagree the site fails; no arm is
chosen over the other. Every arm-band value (S/E x 1-8/2-10 Hz) is reported against Zhu (arm_* columns and the
--arms-dest long table), but only the station value decides. Status: "pass", "fail" (value outside both
tolerances), "fail: arms disagree" (arm S is the same positive peak in both bands, arm E is valid in at least one band and
differs from arm S by more than 0.1 s in every band where it is valid), "not measured" (n < 10, arm S not valid
in both bands, arm E not valid in either band, or no windows).
Sites with two Zhu Table 1 entries (site 4: lines 1 and 3, dT 2.14 and 2.19 s; the second entry is parsed from the
"second" column of P/lit/derived/zhu2020_table1_derived.csv, tS = twtt/2 + dT as Zhu eq. 1): both entries are
compared (zhu2_* columns) and the site passes if it passes against either (added after VP1-A, EL-113).
Sites with several OBS (re-deployments at one place): the OBS nearest the Zhu site is the decisive one (the 7 OBS
named in P/method_calibration.md); the others are reported as replicates (role "replicate") and do not change the
site count. Declared 2026-12-08 23:15 PST, before any stage-1 stack was computed.
The conversion may be labelled "calibrated" only if >= 5 of the sites pass AND the VP1 verifiers do
not reject it; this script reports the count, it does not set the label.

Input: a p06_table.py --arms output restricted to the stage-1 stations (--table), the P-lit per-site table (--lit).
Output: --dest csv (one row per stage-1 OBS), <dest>.json (counts) and --arms-dest (one row per OBS, arm and band).

Usage: python p13_calibration.py --table <stage1_table.csv> --dest <calibration_stage1.csv>
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sed_convert import oceanic_interval  # noqa: E402

LIT = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/P/lit/derived/persite_sdelay_cascadia.csv"
ZT1 = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/P/lit/derived/zhu2020_table1_derived.csv"


def second_entries(path=ZT1):
    """{zhu2020_site<N>: (dT, tS)} for the Table 1 sites with a second line ("twtt 2.280, dT 2.19, gavg 2.99")."""
    import re
    out = {}
    if not os.path.exists(path):
        return out
    Z = pd.read_csv(path)
    for z in Z[Z.second.notna()].itertuples():
        tw = re.search(r"twtt\s*([0-9.]+)", z.second)
        dt = re.search(r"dT\s*([0-9.]+)", z.second)
        if tw and dt:
            out[f"zhu2020_site{int(z.site)}"] = (float(dt.group(1)), float(tw.group(1)) / 2 + float(dt.group(1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--lit", default=LIT)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--arms-dest", default="", help="long per-arm table (default <dest>_arms.csv)")
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--tol-rel", type=float, default=0.15)
    ap.add_argument("--tol-dt", type=float, default=0.30)
    a = ap.parse_args()
    T = pd.read_csv(a.table)
    L = pd.read_csv(a.lit)
    zh = L[L.source == "zhu2020"].set_index("site_or_station")
    z2 = second_entries()
    out, arows = [], []
    for r in T.itertuples():
        if not isinstance(getattr(r, "lit_zhu_site", None), str):
            continue
        z = zh.loc[r.lit_zhu_site]
        o = dict(station=f"{r.station}.{r.network}", setting=r.setting, zhu_site=r.lit_zhu_site,
                 zhu_dist_km=r.lit_zhu_dist_km, zhu_dT_s=z.dT_s, zhu_tS_s=z.tS_vert_s_derived, zhu_H_km=z.H_km,
                 zhu_water_km=z.water_depth_km, obs_water_km=r.water_depth_km,
                 zhu2_dT_s=z2.get(r.lit_zhu_site, (np.nan, np.nan))[0],
                 zhu2_tS_s=z2.get(r.lit_zhu_site, (np.nan, np.nan))[1])
        for arm in ("S", "E"):
            for bn in ("mid", "hi"):
                g = lambda k: getattr(r, f"arms_{arm}_{bn}_{k}", np.nan)  # noqa: E731
                v = g("lag_s")
                t = oceanic_interval(v, 0.12)[0] if np.isfinite(v) else np.nan
                da = g("dom_amp")
                arows.append(dict(station=o["station"], zhu_site=o["zhu_site"], arm=arm, band=bn,
                                  n=g("n"), lag_s=v, p16_s=g("p16_s"), p84_s=g("p84_s"),
                                  ev_frac_within=g("ev_frac_within"), second_rel=g("second_rel"),
                                  amp_over_preP=g("amp_over_preP"), dom_lag_s=g("dom_lag_s"),
                                  dom_sign=("+" if da > 0 else "-") if np.isfinite(da) else "",
                                  valid=g("valid"), why=g("why"), zhu_dT_s=z.dT_s, zhu2_dT_s=o["zhu2_dT_s"],
                                  dT_minus_zhu_s=v - z.dT_s if np.isfinite(v) else np.nan,
                                  dT_minus_zhu2_s=v - o["zhu2_dT_s"] if np.isfinite(v) else np.nan,
                                  tS_over_zhu=t / z.tS_vert_s_derived if np.isfinite(t) else np.nan))
                o[f"arm_{arm}_{bn}_dT_s"] = v
                o[f"arm_{arm}_{bn}_n"] = g("n")
                o[f"arm_{arm}_{bn}_valid"] = g("valid")
        fl = r.psp_flag if isinstance(r.psp_flag, str) else "none"
        why = getattr(r, "psp_flag_reason", "")
        why = why if isinstance(why, str) else ""
        o.update(psp_flag=fl, psp_flag_reason=why, psp_source=getattr(r, "psp_source", ""),
                 psp_dT_s=getattr(r, "psp_s", np.nan), psp_E_s=getattr(r, "psp_E_s", np.nan),
                 psp_n=getattr(r, "psp_n", np.nan), psp_tS_s=getattr(r, "psp_tS_s", np.nan),
                 psp_tS_lo_s=getattr(r, "psp_tS_lo_s", np.nan), psp_tS_hi_s=getattr(r, "psp_tS_hi_s", np.nan),
                 psp_H_model_km=getattr(r, "psp_H_model_km", np.nan),
                 arms_agree_bands=getattr(r, "arms_arms_agree_bands", ""))
        n_ok = bool(np.isfinite(o["psp_n"]) and o["psp_n"] >= a.min_n)
        isv = lambda arm, bn: str(o[f"arm_{arm}_{bn}_valid"]) == "True"  # noqa: E731
        s_two_band = bool(isv("S", "mid") and isv("S", "hi")
                          and abs(o["arm_S_mid_dT_s"] - o["arm_S_hi_dT_s"]) <= 0.1)
        e_valid = [bn for bn in ("mid", "hi") if isv("E", bn)]
        e_agree = [bn for bn in e_valid if abs(o[f"arm_E_{bn}_dT_s"] - o[f"arm_S_{bn}_dT_s"]) <= 0.1]
        if fl in ("A", "B") and n_ok and np.isfinite(o["psp_tS_s"]):
            ok = []
            for sfx, zdt, zts in (("", z.dT_s, z.tS_vert_s_derived), ("_2", o["zhu2_dT_s"], o["zhu2_tS_s"])):
                if not np.isfinite(zdt):
                    continue
                rel = o["psp_tS_s"] / zts - 1.0
                ddt = o["psp_dT_s"] - zdt
                p_rel, p_dt = abs(rel) <= a.tol_rel, abs(ddt) <= a.tol_dt
                o.update({f"tS_rel_diff{sfx}": rel, f"dT_diff{sfx}_s": ddt, f"pass_tS_15pct{sfx}": p_rel,
                          f"pass_dT_0p3s{sfx}": p_dt})
                ok.append(bool(p_rel or p_dt))
            o.update(site_pass=any(ok), status="pass" if any(ok) else "fail")
        elif s_two_band and e_valid and not e_agree:
            o.update(site_pass=False, status="fail: arms disagree (valid arm E " + ", ".join(
                f"{bn} {o[f'arm_E_{bn}_dT_s']:.2f} s" for bn in e_valid) + f" vs arm S {o['psp_dT_s']:.2f} s)")
        elif s_two_band and not e_valid:
            o.update(site_pass=False, status=f"not measured (arm S {o['psp_dT_s']:.2f} s in both bands; arm E not "
                                             "valid in either band, so the independent arm cannot confirm it)")
        else:
            o.update(site_pass=False,
                     status=f"not measured (flag {fl}; n {o['psp_n']}; {why or 'n<' + str(a.min_n)})")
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
    AR = pd.DataFrame(arows).merge(O[["station", "role"]], on="station")
    AR.to_csv(a.arms_dest or os.path.splitext(a.dest)[0] + "_arms.csv", index=False, float_format="%.4f")
    D = O[O.role == "decisive"]
    R = O[O.role == "replicate"]
    n_pass = int(D.site_pass.sum()) if len(D) else 0
    summ = dict(n_sites=len(D), n_pass=n_pass, n_fail=int(D.status.str.startswith("fail").sum()),
                n_fail_arms_disagree=int(D.status.str.startswith("fail: arms disagree").sum()),
                n_not_measured=int(D.status.str.startswith("not measured").sum()),
                replicates=len(R), replicates_pass=int(R.site_pass.sum()),
                replicates_fail=int(R.status.str.startswith("fail").sum()),
                replicates_not_measured=int(R.status.str.startswith("not measured").sum()),
                criterion=f"p15 flag A/B (arm S same positive peak in both bands within 0.1 s; arm E within 0.1 s), "
                          f"n >= {a.min_n}; tS within {a.tol_rel:.0%} of Zhu or dT within {a.tol_dt} s (either Zhu "
                          "entry); >= 5 of 7 sites to allow the label 'calibrated' (and VP1 must not reject it)",
                calibration_count_met=n_pass >= 5,
                passed=D[D.site_pass].station.tolist(), failed=D[D.status.str.startswith("fail")].station.tolist(),
                not_measured=D[D.status.str.startswith("not measured")].station.tolist())
    json.dump(summ, open(os.path.splitext(a.dest)[0] + ".json", "w"), indent=1)
    show = ["station", "role", "zhu_site", "zhu_dT_s", "zhu2_dT_s", "psp_flag", "psp_n", "psp_dT_s", "psp_E_s",
            "psp_tS_s", "tS_rel_diff", "dT_diff_s", "status"]
    print(O[[c for c in show if c in O]].round(3).to_string(index=False))
    print(AR[["station", "role", "arm", "band", "n", "lag_s", "p16_s", "p84_s", "ev_frac_within", "second_rel",
              "amp_over_preP", "valid", "dT_minus_zhu_s"]].round(3).to_string(index=False))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
