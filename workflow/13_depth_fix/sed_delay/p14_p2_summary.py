"""P2 (track P, plan EL-110): summary statistics of the P2 station table, so that every number in the P2 notes comes
from an output table. PRIVATE run folder only (terms rest on an unpublished association).

Adds to the table (written as --dest-table):
- v052_tS_toH_s, v052_tP_toH_s: v0.5.2 vertical S and P time from the station over the Ps-P-derived sediment
  thickness psp_H_model_km (oceanic A/B rows), through the locator's field_1 (p00_stations.field_column_time), so the
  measured sediment time can be compared with what the model holds over the same depth range;
- d_tS_meas_minus_v052_toH_s = psp_tS_s - v052_tS_toH_s;
- forearc: term_minus_column_tS_s = term_it0_static_S_s - psp_tS_s and term_minus_column_tS_hi_s (against the upper
  end of the whole-column interval).
Writes --dest-json with counts and medians by setting:
- Ps-P flags per band and selected; A/B per class;
- oceanic A/B: tS, H, measured minus v0.5.2 over H and to 2 km, it0 static S term and it2 residual medians;
- forearc A/B: whole-column tS against the it0 static S term (count of OBS with term - tS > 1 s, centre and
  interval upper end), the plan card's shelf prediction;
- Rychert 2018 (long-period, about 0.4 s low against active source per P-lit): my dT minus Rychert dT;
- H/V check: agreement counts (hv_psp_agreement).

Usage: python p14_p2_summary.py --table <sediment_delays.csv> --stations <p00_stations.csv> --dest-table <csv>
       --dest-json <json>
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p00_stations as p0  # noqa: E402


def q(x):
    x = pd.Series(x).dropna()
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), median=round(float(x.median()), 3), q25=round(float(x.quantile(.25)), 3),
                q75=round(float(x.quantile(.75)), 3), min=round(float(x.min()), 3), max=round(float(x.max()), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--dest-table", required=True)
    ap.add_argument("--dest-json", required=True)
    a = ap.parse_args()
    T = pd.read_csv(a.table)
    S = pd.read_csv(a.stations).set_index("sta")
    key = T.station + "." + T.network
    fP = np.memmap(p0.FIELD.format("P"), dtype="<f4", mode="r", shape=(p0.FNX, p0.FNY, p0.FNZ))
    fS = np.memmap(p0.FIELD.format("S"), dtype="<f4", mode="r", shape=(p0.FNX, p0.FNY, p0.FNZ))
    tS, tP = [], []
    for k, r in zip(key, T.itertuples()):
        H = getattr(r, "psp_H_model_km", np.nan)
        if r.setting == "oceanic" and np.isfinite(H) and H > 0 and k in S.index:
            s = S.loc[k]
            tS.append(p0.field_column_time(fS, s.x, s.y, s.z if "z" in s else s.depth_bsl_km, H, "S")[0])
            tP.append(p0.field_column_time(fP, s.x, s.y, s.z if "z" in s else s.depth_bsl_km, H, "P")[0])
        else:
            tS.append(np.nan)
            tP.append(np.nan)
    T["v052_tS_toH_s"], T["v052_tP_toH_s"] = tS, tP
    T["d_tS_meas_minus_v052_toH_s"] = T.psp_tS_s - T.v052_tS_toH_s
    T["d_tS_meas_minus_v052_2km_s"] = T.psp_tS_s - T.v052_tS_2km_s
    fa = T.setting == "forearc"
    T["term_minus_column_tS_s"] = np.where(fa, T.term_it0_static_S_s - T.psp_tS_s, np.nan)
    T["term_minus_column_tS_hi_s"] = np.where(fa, T.term_it0_static_S_s - T.psp_tS_hi_s, np.nan)
    T.to_csv(a.dest_table, index=False, float_format="%.4f")

    out = dict(n_rows=len(T), by_setting=T.setting.value_counts().to_dict())
    if "plate" in T:
        out["by_setting_plate"] = {f"{k[0]} / {k[1]}": int(v) for k, v in T.groupby(["setting", "plate"]).size().items()}
        out["flag_by_plate"] = {f"{k[0]} / {k[1]}": int(v) for k, v in
                                T.groupby(["plate", T.psp_flag.fillna("none")]).size().items()}
    for st, g in T.groupby("setting"):
        d = dict(n=len(g), by_class=g.cls.value_counts().to_dict(),
                 psp_flag=g.psp_flag.fillna("none").value_counts().to_dict())
        for tag in ("local_mid", "local_hi"):
            c = f"psp_{tag}_flag"
            if c in g:
                d[f"{tag}_flag"] = g[c].fillna("none").value_counts().to_dict()
        ab = g[g.psp_flag.isin(["A", "B"])]
        if "psp_flag_reason" in g:
            rs = g[g.psp_flag == "C"].psp_flag_reason.dropna().str.split(r" \| ").explode()
            d["C_reasons"] = rs.str.replace(r"\(.*", "", regex=True).str.strip().value_counts().to_dict()
        if "psp_two_arrivals" in g:
            d["AB_two_arrivals"] = int(ab.psp_two_arrivals.astype(str).eq("True").sum())
        if "psp_dom_sign" in g:
            d["AB_dominant_peak_negative"] = int((ab.psp_dom_sign == "-").sum())
        if "plate" in g:
            d["AB_by_plate"] = ab.plate.value_counts().to_dict()
            if st == "oceanic":
                inc = ab[ab.plate == "Juan de Fuca/Gorda (incoming)"]
                d["incoming_dT_AB"] = q(inc.psp_s)
                d["incoming_tS_AB"] = q(inc.psp_tS_s)
                d["incoming_meas_minus_v052_toH"] = q(inc.d_tS_meas_minus_v052_toH_s)
                d["incoming_meas_minus_v052_2km"] = q(inc.d_tS_meas_minus_v052_2km_s)
                d["incoming_meas_tS_minus_term_it0_S"] = q(inc.psp_tS_s - inc.term_it0_static_S_s)
        d["AB_by_class"] = ab.cls.value_counts().to_dict()
        d["AB_source"] = ab.psp_source.value_counts().to_dict()
        d["dT_AB"] = q(ab.psp_s)
        d["tS_AB"] = q(ab.psp_tS_s)
        d["term_it0_static_S_AB"] = q(ab.term_it0_static_S_s)
        d["res_it2_med_S_AB"] = q(ab.get("res_it2_med_S_s"))
        d["v052_tS_2km_AB"] = q(ab.v052_tS_2km_s)
        if st == "oceanic":
            d["H_AB_km"] = q(ab.psp_H_model_km)
            d["v052_tS_toH_AB"] = q(ab.v052_tS_toH_s)
            d["meas_minus_v052_toH"] = q(ab.d_tS_meas_minus_v052_toH_s)
            d["meas_minus_v052_toH_gt0"] = int((ab.d_tS_meas_minus_v052_toH_s > 0).sum())
            d["meas_minus_v052_2km"] = q(ab.d_tS_meas_minus_v052_2km_s)
            d["meas_tS_minus_term_it0_S"] = q(ab.psp_tS_s - ab.term_it0_static_S_s)
        else:
            m = ab[ab.term_it0_static_S_s.notna()]
            d["term_minus_column"] = q(m.term_minus_column_tS_s)
            d["term_minus_column_gt1s_centre"] = int((m.term_minus_column_tS_s > 1).sum())
            d["term_minus_column_gt1s_interval"] = int((m.term_minus_column_tS_hi_s > 1).sum())
            d["n_AB_with_term"] = len(m)
        ry = g[g.lit_rychert_dT_s.notna()] if "lit_rychert_dT_s" in g else g.iloc[:0]
        rab = ry[ry.psp_flag.isin(["A", "B"])]
        d["rychert_stations"] = len(ry)
        d["rychert_with_my_AB"] = len(rab)
        d["mine_minus_rychert_dT"] = q(rab.psp_s - rab.lit_rychert_dT_s)
        if "hv_psp_agreement" in g:
            d["hv_psp_agreement"] = g.hv_psp_agreement.value_counts().to_dict()
        d["hv_flag"] = g.hv_flag.fillna("none").value_counts().to_dict() if "hv_flag" in g else {}
        out[st] = d
    json.dump(out, open(a.dest_json, "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
