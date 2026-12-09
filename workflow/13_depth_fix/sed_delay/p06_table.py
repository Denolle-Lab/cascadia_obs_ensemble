"""P1 (track P, D-B174): one row per OBS, sediment_delays.csv. PRIVATE run folder only (terms rest on an
unpublished association).

Inputs (all in --out): p00_stations.csv, hv_stations.csv, hv_days.csv, hv/<STA>/*.npz, psp_<tag>.csv for the
--psp-tags, late_s/residual_summary.csv (optional).

Quality rules (declared in the P1 pilot notes before the full run; the consistency rule was written after the
first local stacks were seen, so it is labelled post hoc there):
- hv_flag  A: f0 on >= 75 % of the days, (q75 - q25) / median <= 0.25, and f0 >= 0.15 Hz;
           N: as A but f0 < 0.15 Hz (inside the 0.05-0.15 Hz band between infragravity/compliance and the
              microseism peak, where tilt noise on the horizontals and the vertical noise notch can make an H/V
              peak that is not a resonance);
           C: f0 on fewer days or a wider spread; none: no peak by the rule of p01_hv.py.
- psp_flag A: >= 10 events, bootstrap 16-84 % width <= 0.3 s, radial and envelope picks within 0.3 s;
           B: >= 5 events and radial and envelope within 0.3 s; C: other measured; none.
- consistency (post hoc): Ps-P should lie between 0.5 and 1.1 t_S_hv for a single layer with Vp/Vs >= 2.
- hv_flag suffix -S (post hoc, after NCBC): the day f0 follows the microseism level (|Spearman rho| >= 0.6,
  p <= 0.05, days with f0 within x1.5 of the median), so the peak is shaped by the noise field.
- horizontals: tilt index = median H/V over 0.02-0.05 Hz; h1/h2 = median power ratio of the two horizontals over
  0.5-5 Hz (a dead or unequal horizontal shows as a ratio far from 1).

Usage: python p06_table.py --out <dir> --psp-tags local_hi,local_lo,tele --dest <csv>
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--psp-tags", default="local_hi,local_lo,tele")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--w1", default="/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W/"
                    "s_delay_by_station.csv", help="W1 published-column vertical times (comparison only)")
    a = ap.parse_args()
    S = pd.read_csv(os.path.join(a.out, "p00_stations.csv")).set_index("sta")
    H = pd.read_csv(os.path.join(a.out, "hv_stations.csv")).set_index("sta")
    rows = []
    for sta, s in S.iterrows():
        r = dict(network=s.network, station=s.station, lat=s.lat, lon=s.lon, water_depth_km=s.depth_bsl_km,
                 cls=s.cls)
        # H/V
        if sta in H.index:
            h = H.loc[sta]
            frac = h.n_days_peak / h.n_days if h.n_days else 0
            spread = (h.f0_q75_hz - h.f0_q25_hz) / h.f0_med_hz if np.isfinite(h.f0_med_hz) else np.nan
            if not np.isfinite(h.f0_med_hz):
                flag = "none"
            elif frac >= 0.75 and spread <= 0.25:
                flag = "A" if h.f0_med_hz >= 0.15 else "N"
            else:
                flag = "C"
            r.update(f0_med_hz=h.f0_med_hz, f0_q25_hz=h.f0_q25_hz, f0_q75_hz=h.f0_q75_hz, hv_n_days=h.n_days,
                     hv_n_days_peak=h.n_days_peak, hv_a0_stack=h.a0_stack, hv_peaks_stack=h.peaks_stack,
                     tS_hv_s=h.tS_hv_s, tS_hv_lo_s=h.tS_hv_lo_s, tS_hv_hi_s=h.tS_hv_hi_s, hv_flag=flag,
                     f_water_hz=h.f_water_hz)
            tilt, h12 = [], []
            for f in glob.glob(os.path.join(a.out, "hv", sta, "*.npz")):
                z = np.load(f)
                fq = z["f"]
                tilt.append(np.median(z["hv_gmean"][(fq >= 0.02) & (fq <= 0.05)]))
                h12.append(np.median(z["h1_h2"][(fq >= 0.5) & (fq <= 5)]))
            r.update(tilt_index=np.median(tilt) if tilt else np.nan, h1_over_h2=np.median(h12) if h12 else np.nan)
            # post hoc (written after NCBC was seen): does the day f0 follow the microseism level? Days whose f0 is
            # within a factor 1.5 of the median only (so one peak is followed); Spearman rho with log PSD_Z(0.2 Hz).
            D = pd.read_csv(os.path.join(a.out, "hv_days.csv"))
            d = D[(D.sta == sta) & D.f0_hz.notna()]
            if np.isfinite(h.f0_med_hz):
                d = d[(d.f0_hz / h.f0_med_hz).between(1 / 1.5, 1.5)]
            if len(d) >= 5:
                from scipy.stats import spearmanr
                nz = []
                for day in d.day:
                    z = np.load(os.path.join(a.out, "hv", sta, f"{day}.npz"))
                    nz.append(np.log10(z["psd_Z"][np.argmin(np.abs(z["f"] - 0.2))]))
                rho = spearmanr(nz, d.f0_hz.values)
                r.update(f0_noise_rho=rho.correlation, f0_noise_p=rho.pvalue, f0_noise_n=len(d))
                if abs(rho.correlation) >= 0.6 and rho.pvalue <= 0.05 and r["hv_flag"] in ("A", "N"):
                    r["hv_flag"] += "-S"
        else:
            r.update(hv_flag="none")
        # Ps-P per source
        best = None
        for tag in a.psp_tags.split(","):
            f = os.path.join(a.out, f"psp_{tag}.csv")
            if not os.path.exists(f):
                continue
            P = pd.read_csv(f).set_index("sta")
            if sta not in P.index or P.loc[sta, "status"] != "ok":
                r[f"psp_{tag}_n"] = int(P.loc[sta, "n_snr"]) if sta in P.index else 0
                continue
            p = P.loc[sta]
            w = p.psp_R_p84 - p.psp_R_p16
            agree = abs(p.psp_R_s - p.psp_env_s) <= 0.3
            fl = "A" if (p.n_snr >= 10 and w <= 0.3 and agree) else "B" if (p.n_snr >= 5 and agree) else "C"
            r.update({f"psp_{tag}_s": p.psp_R_s, f"psp_{tag}_p16_s": p.psp_R_p16, f"psp_{tag}_p84_s": p.psp_R_p84,
                      f"psp_{tag}_env_s": p.psp_env_s, f"psp_{tag}_n": int(p.n_snr), f"psp_{tag}_flag": fl,
                      f"psp_{tag}_orient_R": p.orient_R, f"psp_{tag}_T_over_R": p.T_over_R})
            key = ({"A": 0, "B": 1, "C": 2}[fl], -p.n_snr)
            if best is None or key < best[0]:
                best = (key, tag, p, fl)
        if best:
            _, tag, p, fl = best
            r.update(psp_s=p.psp_R_s, psp_p16_s=p.psp_R_p16, psp_p84_s=p.psp_R_p84, psp_n=int(p.n_snr),
                     psp_source=tag, psp_flag=fl)
            if np.isfinite(r.get("tS_hv_s", np.nan)):
                ratio = p.psp_R_s / r["tS_hv_s"]
                r.update(psp_over_tS_hv=ratio,
                         consistency_post_hoc="consistent" if 0.5 <= ratio <= 1.1 else "inconsistent")
        else:
            r.update(psp_flag="none")
        r.update(term_P_s=s.term_P_s, n_P=s.n_P, term_S_s=s.term_S_s, n_S=s.n_S,
                 v052_tP_2km_s=s.v052_tP_2km_s, v052_tS_2km_s=s.v052_tS_2km_s,
                 v052_tP_5km_s=s.v052_tP_5km_s, v052_tS_5km_s=s.v052_tS_5km_s, v052_vs_top_kms=s.vs_top)
        rows.append(r)
    O = pd.DataFrame(rows)
    rs = os.path.join(a.out, "late_s", "residual_summary.csv")
    if os.path.exists(rs):
        R = pd.read_csv(rs)
        for ph in ("P", "S"):
            x = R[R.phase == ph].set_index("sta")
            key = O.station + "." + O.network
            O[f"res_{ph}_med_s"] = key.map(x.res_med)
            O[f"res_{ph}_n"] = key.map(x.n)
    if a.w1 and os.path.exists(a.w1):
        # W1 (literature agent, under verification): vertical S and P times through published wedge/shelf
        # columns ("central" Vs = Vp / gamma_Zhu to 3.5 km then Vp / 1.9; "fast" Vp / 1.9 throughout), to 2 and
        # 5 km below the seafloor and to the wedge base (slab top). Comparison only; nothing here is fitted to it.
        W = pd.read_csv(a.w1).set_index("sta")
        key = O.station + "." + O.network
        for c in ("segment", "setting", "wedge_base_bsf_km", "b_column", "b_tS_2", "b_tS_2_fast", "b_tS_5",
                  "b_tS_5_fast", "b_tS_wb", "b_tS_wb_fast", "b_tP_2", "b_tP_5", "a_tS_2", "a_tS_5", "a_tS_wb",
                  "dS_2", "dS_5", "dS_wb", "dS_2_fast", "dS_5_fast", "dS_wb_fast"):
            if c in W:
                O[f"w1_{c}"] = key.map(W[c])
    O.to_csv(a.dest, index=False, float_format="%.4f")
    show = [c for c in ["station", "cls", "f0_med_hz", "tS_hv_s", "hv_flag", "psp_s", "psp_n", "psp_source",
                        "psp_flag", "term_S_s", "term_P_s", "v052_tS_2km_s", "v052_tS_5km_s"] if c in O]
    print(O[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
