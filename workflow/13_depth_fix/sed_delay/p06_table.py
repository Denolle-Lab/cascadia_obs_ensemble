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
           B: >= 5 events, radial and envelope within 0.3 s and bootstrap 16-84 % width <= 1.0 s (the width
              condition was added post hoc, after a B with a bootstrap wider than 2 s was seen);
           C: other measured; none.
- P2 flag rule (post hoc, after verifier VP1-A, ledger EL-113, refuted the M01C flag A; psp_flag() below): A and B
  also need (a) per-event agreement: >= 50 % of the events' own radial peak lags within 0.15 s of the stack peak
  (psp_<tag>_ev_frac_within; median and IQR reported), and (b) no competing stack peak: the largest other local
  maximum of |radial stack| in 0.25-6 s and more than 0.3 s from the main peak is < 0.7 of it (psp_<tag>_2nd_rel,
  psp_<tag>_2nd_s; sed_quality.py). The P1 flag is kept as psp_<tag>_flag_p1rule, the failed conditions as
  psp_<tag>_flag_reason. A selected A/B value with a second arrival >= 0.5 of the main (psp_two_arrivals): forearc ->
  no single whole-column tS, both arrivals converted (psp_col_tS_main_*, psp_col_tS_2nd_*); oceanic -> the main
  arrival is converted and the second is compared with the main conversion's PpPs (tS + tP) and PpSs (2 tS) times,
  for the record only.
- psp_H_model_km is model-dependent (the Ruan/Bell + Nafe-Drake map gives 14-19 % less thickness than Zhu 2020 at the
  same dT; VP1-A): use tS. v052_label: every v052_* column compares with v0.5.2, which fails the start-model check.
- psp_local_range_s: max - min of the radial Ps-P over the local bands flagged A or B (band dependence). Post hoc
  (after G02B): when it exceeds 0.5 s the station's Ps-P is ambiguous, psp_flag becomes X (bands disagree) and no
  conversion or consistency test is made; the per-band values stay in the table.
- consistency (post hoc): Ps-P should lie between 0.5 and 1.1 t_S for a single layer with Vp/Vs >= 2 (t_S from the
  overtone fit where there is one, else 1/(4 f0)); not tested for a C Ps-P or a -Z or absent H/V peak.
- hv_psp_agreement (post hoc, after the P-lit relations arrived): psp_tS_s / tS_hv_k_s within 0.8-1.25 (about two
  combined sigma of 10-15 %) is "agree", else "disagree"; "not_tested" when either is missing.
- hv_flag suffix -S (post hoc, after NCBC): the day f0 follows the microseism level (|Spearman rho| >= 0.6,
  p <= 0.05, days with f0 within x1.5 of the median), so the peak is shaped by the noise field.
- overtone fit (post hoc, after J61C/J63C were seen): stacked H/V peaks at 1.5-8 x f0_stack, taken in order as the
  first overtones, are matched to the overtone ratios of Vs ~ (z + z0)^nu columns (gradient_factor_fine.csv from
  p07_gradient_factor.py --fine); the row with the lowest rms log misfit gives nu and the factor f0 * t_S, and
  tS_hv_grad_s = factor / f0_med. Needs >= 2 overtones and misfit <= 0.03; the interval spans the rows within
  misfit + 0.01. Only for an f0 outside the 0.05-0.15 Hz band.
- H peak or Z trough (post hoc, after the shelf PSDs were seen): from the day-median PSDs, hv_H_bump_db and
  hv_Z_bump_db = 10 log10 of the PSD at f0_stack over the mean (in log) of the PSDs at f0/1.5 and 1.5 f0. A layer
  resonance raises the horizontals at f0 (H bump > 0 dB); an H/V peak made only by a trough of the vertical has
  H bump <= 0 dB and gets the hv_flag suffix -Z (not a resonance measurement).
- horizontals: tilt index = median H/V over 0.02-0.05 Hz; h1/h2 = median power ratio of the two horizontals over
  0.5-5 Hz (a dead or unequal horizontal shows as a ratio far from 1).
- terms (labelled): term_it0_static_{P,S}_s = the production static terms (f03_terms_by_class.csv, from
  v63/terms/station_terms.csv, computed from it0 residuals: "static terms from it0" in b4_v6_relocate.log);
  res_it2_med_{P,S}_s = median NonLinLoc residual of LOCATED events after the last pass it2 (p11_it_residuals.py),
  i.e. what is left after the SSST passes.
- v0.5.2 vertical times (p00): v052_* through the 1 km field the locator reads (work_time_v6_v0.5.2/field_1);
  v052w_* the earlier wide-grid values, for comparison only; grid_t*_{0,2,5}km_s = the station's own time grid at
  the station and 2 and 5 km below it (what NLLoc predicts for a source right below the station).
- setting: oceanic if the station lies seaward (west) of the deformation front at its latitude
  (deformation_front.csv), else forearc (sed_convert.Setting). setting_note (added after G02B): the front file holds lon_df constant beyond
  its mapped ends; a station in such a constant end run is marked "front held constant beyond <lat> N; setting
  uncertain" (the setting is kept, so the conversions do not change; a reader should not rely on it there).
- conversions (sed_convert.py; relations from P/method_calibration.md, stated assumptions; only for a Ps-P flag A/B):
  oceanic: psp_tS_s, psp_tP_s from the Ruan/Bell Vs + Nafe-Drake Vp curves, interval +-1 sigma with
  sigma = sqrt((r sigma_dT)^2 + (0.035 tS)^2), sigma_dT = max(0.12 s, bootstrap half-width 16-84 %);
  forearc: psp_tS_s = dT g/(g-1) with g 1.95-3.1 (interval adds sigma_dT), labelled "column above the strongest
  converter", not sediment.
  H/V (a check only; only for 0.12 <= f0 < 2 Hz and a flag without -Z): with an overtone fit, tS_hv_k_s = the
  gradient t_S; else oceanic: Ruan/Bell column f0 -> tS (rigid base) with +-10 %; forearc: k 1.0-1.66 in
  k/(4 f0), centre 1.33. An f0 >= 2 Hz is a shallow-layer peak (metres to tens of metres), not the sediment base.
- psp_tS_label (P2): oceanic conversions carry --calib-label ("uncalibrated" until the P2 stage-1 calibration and the
  VP1 verifiers allow "calibrated"); forearc conversions are always a whole-column delay. The raw Ps-P (psp_s and the
  per-band psp_<tag>_s) is always written.
- literature (independent check, not fitted): lit_rychert_* from P/lit/derived/persite_sdelay_cascadia.csv (Rychert
  2018 Table S1, long-period Ps-P, about 0.4 s low against active source); lit_zhu_* = nearest Zhu 2020 active-source
  site within 10 km.

Usage: python p06_table.py --out <dir> --psp-tags local_hi,local_lo,tele --dest <csv>
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def bumps(files, f0):
    out = dict(hv_H_bump_db=np.nan, hv_Z_bump_db=np.nan)
    if not files or not np.isfinite(f0):
        return out
    Z, H = [], []
    for fn in files:
        z = np.load(fn)
        f = z["f"]
        Z.append(np.log10(z["psd_Z"]))
        H.append(np.log10(0.5 * (z["psd_1"] + z["psd_2"])))
    Z, H = np.median(Z, axis=0), np.median(H, axis=0)
    i0, ilo, ihi = (int(np.argmin(np.abs(f - x))) for x in (f0, f0 / 1.5, f0 * 1.5))
    out.update(hv_H_bump_db=10 * (H[i0] - 0.5 * (H[ilo] + H[ihi])), hv_Z_bump_db=10 * (Z[i0] - 0.5 * (Z[ilo] + Z[ihi])))
    return out


def hv_k(r, h, setting):
    """H/V vertical S time with the gradient factor (sed_convert.py); a check only."""
    from sed_convert import oceanic_from_f0
    f0 = h.f0_med_hz
    out = dict(hv_f1_over_f0=np.nan, tS_hv_k_s=np.nan, tS_hv_k_lo_s=np.nan, tS_hv_k_hi_s=np.nan, tS_hv_k_method="")
    if isinstance(h.peaks_stack, str) and np.isfinite(h.f0_stack_hz):
        q = sorted(float(x.split(":")[0]) / h.f0_stack_hz for x in h.peaks_stack.split(";"))
        q = [x for x in q if 1.5 <= x <= 8.0]
        if q:
            out["hv_f1_over_f0"] = q[0]
    if not np.isfinite(f0):
        out["tS_hv_k_method"] = "no peak"
    elif f0 >= 2.0:
        out["tS_hv_k_method"] = "f0 >= 2 Hz: shallow-layer peak, not the sediment base"
    elif f0 < 0.12:
        out["tS_hv_k_method"] = "f0 < 0.12 Hz: tilt/notch band, not used"
    elif "-Z" in r.get("hv_flag", ""):
        out["tS_hv_k_method"] = "-Z: vertical trough, not a resonance"
    elif np.isfinite(r.get("tS_hv_grad_s", np.nan)):
        out.update(tS_hv_k_s=r["tS_hv_grad_s"], tS_hv_k_lo_s=r["tS_hv_grad_lo_s"], tS_hv_k_hi_s=r["tS_hv_grad_hi_s"],
                   tS_hv_k_method=f"overtone fit nu {r['nu_fit']:.3f} (k {4 * r['factor_f0_tS']:.2f})")
    elif setting == "oceanic":
        t, _ = oceanic_from_f0(f0)
        out.update(tS_hv_k_s=t, tS_hv_k_lo_s=0.9 * t, tS_hv_k_hi_s=1.1 * t,
                   tS_hv_k_method="no overtone: Ruan/Bell column f0 -> tS (rigid base), +-10 %")
    else:
        out.update(tS_hv_k_s=1.33 / (4 * f0), tS_hv_k_lo_s=1.0 / (4 * f0), tS_hv_k_hi_s=1.66 / (4 * f0),
                   tS_hv_k_method="no overtone, forearc: k 1.0-1.66")
    return out


def psp_convert(p, setting, dt=None):
    """Vertical S and P times from the Ps-P stack value (sed_convert.py). The oceanic interval maps the dT interval
    endpoints through the nonlinear conversion (sed_convert.oceanic_interval). H is model-dependent."""
    from sed_convert import forearc_from_dt, oceanic_interval
    dt = float(p.psp_R_s) if dt is None else float(dt)
    sig_dt = max(0.12, 0.5 * float(p.psp_R_p84 - p.psp_R_p16))
    if setting == "oceanic":
        tS, tP, H, lo, hi = oceanic_interval(dt, sig_dt)
        return dict(psp_sigma_dT_s=sig_dt, psp_tS_s=tS, psp_tS_lo_s=lo, psp_tS_hi_s=hi, psp_tP_s=tP,
                    psp_H_model_km=H, psp_convert="oceanic: Ruan/Bell Vs + Nafe-Drake Vp map (sediment); interval: "
                    "dT endpoints mapped through the curve, 3.5 % relation scatter added")
    c, lo, hi, tP = forearc_from_dt(dt, sig_dt)
    return dict(psp_sigma_dT_s=sig_dt, psp_tS_s=c, psp_tS_lo_s=lo, psp_tS_hi_s=hi, psp_tP_s=tP,
                psp_H_model_km=np.nan,
                psp_convert="forearc: dT g/(g-1), g 1.95-3.1; column above the strongest converter, not sediment")


def psp_flag(p, q):
    """P2 flag (after VP1-A, EL-113): returns (flag, reason). A and B both need per-event agreement (>= 50 % of the
    events' own radial peaks within 0.15 s of the stack peak) and no competing stack peak (>= 0.7 of the main,
    more than 0.3 s away); the P1 conditions are kept (A: n >= 10, bootstrap 16-84 % width <= 0.3 s, radial and
    envelope within 0.3 s; B: n >= 5, agreement, width <= 1.0 s)."""
    w = p.psp_R_p84 - p.psp_R_p16
    agree = abs(p.psp_R_s - p.psp_env_s) <= 0.3
    evok = np.isfinite(q["ev_frac_within"]) and q["ev_frac_within"] >= 0.5
    pkok = np.isfinite(q["second_rel"]) and q["second_rel"] < 0.7
    why = [x for x, ok in (("n<5", p.n_snr >= 5), ("radial-envelope>0.3s", agree), ("bootstrap>1s", w <= 1.0),
                           ("events<50%within0.15s", evok), ("competing-peak>=0.7", pkok)) if not ok]
    if p.n_snr >= 10 and w <= 0.3 and agree and evok and pkok:
        return "A", ""
    if p.n_snr >= 5 and agree and w <= 1.0 and evok and pkok:
        return "B", "" if p.n_snr >= 10 and w <= 0.3 else "n<10 or bootstrap>0.3s"
    return "C", ";".join(why) if why else "other"


def overtone_fit(h, gf_csv):
    out = dict(hv_n_overtones=0, nu_fit=np.nan, z0_over_H_fit=np.nan, overtone_misfit=np.nan,
               factor_f0_tS=np.nan, tS_hv_grad_s=np.nan, tS_hv_grad_lo_s=np.nan, tS_hv_grad_hi_s=np.nan)
    if not os.path.exists(gf_csv) or not isinstance(h.peaks_stack, str) or not np.isfinite(h.f0_stack_hz):
        return out
    if not 0.15 <= h.f0_stack_hz:
        return out
    fp = sorted(float(x.split(":")[0]) for x in h.peaks_stack.split(";"))
    q = np.array([f / h.f0_stack_hz for f in fp if 1.5 <= f / h.f0_stack_hz <= 8.0])[:3]
    out["hv_n_overtones"] = len(q)
    if len(q) < 2:
        return out
    G = pd.read_csv(gf_csv)
    R = G[["r1", "r2", "r3"]].values[:, :len(q)]
    mis = np.sqrt(np.mean(np.log(q[None, :] / R) ** 2, axis=1))
    i = int(np.argmin(mis))
    if mis[i] > 0.03:
        out.update(overtone_misfit=mis[i])
        return out
    ok = mis <= mis[i] + 0.01
    fac = G.factor_f0_tS.values
    out.update(nu_fit=G.nu.iloc[i], z0_over_H_fit=G.z0_over_H.iloc[i], overtone_misfit=mis[i],
               factor_f0_tS=fac[i], tS_hv_grad_s=fac[i] / h.f0_med_hz,
               tS_hv_grad_lo_s=fac[ok].min() / h.f0_q75_hz, tS_hv_grad_hi_s=fac[ok].max() / h.f0_q25_hz)
    return out


def ps_from_arms(r, sta, setting, ARMS, calib_label):
    """P2 Ps-P from p15_rf_arms.py (polarity-aware, two arms, two bands, water-echo rule): copy its columns and
    convert an A/B value (forearc with a second arrival >= 0.5: both arrivals converted, no single tS)."""
    if sta not in ARMS.index:
        r.update(psp_flag="none", psp_flag_reason="not processed")
        return
    w = ARMS.loc[sta]
    for c, v in w.items():
        r[c if c.startswith("psp_") else f"arms_{c}"] = v
    fl = w.get("psp_flag", "none")
    if fl not in ("A", "B"):
        return

    from types import SimpleNamespace
    _P = SimpleNamespace(psp_R_s=float(w.psp_s), psp_R_p16=float(w.psp_p16_s), psp_R_p84=float(w.psp_p84_s))
    if setting == "forearc" and bool(w.get("psp_two_arrivals", False)):
        c1, c2 = psp_convert(_P, setting), psp_convert(_P, setting, dt=w.psp_2nd_s)
        r.update(psp_sigma_dT_s=c1["psp_sigma_dT_s"], psp_col_tS_main_s=c1["psp_tS_s"],
                 psp_col_tS_main_lo_s=c1["psp_tS_lo_s"], psp_col_tS_main_hi_s=c1["psp_tS_hi_s"],
                 psp_col_tS_2nd_s=c2["psp_tS_s"], psp_col_tS_2nd_lo_s=c2["psp_tS_lo_s"],
                 psp_col_tS_2nd_hi_s=c2["psp_tS_hi_s"], psp_convert=c1["psp_convert"],
                 psp_tS_label="two arrivals (second >= 0.5 of the main): no single whole-column tS")
        return
    r.update(psp_convert(_P, setting))
    r["psp_tS_label"] = (calib_label if setting == "oceanic"
                         else "whole-column (column above the strongest converter, not sediment)")
    if setting == "oceanic" and bool(w.get("psp_two_arrivals", False)):
        r.update(psp_2nd_minus_PpPs_s=w.psp_2nd_s - (r["psp_tS_s"] + r["psp_tP_s"]),
                 psp_2nd_minus_PpSs_s=w.psp_2nd_s - 2.0 * r["psp_tS_s"])
        r["psp_tS_label"] += "; second arrival >= 0.5 of the main reported"


V052_LABEL = ("comparison with v0.5.2, which fails the start-model check (MODEL_START_SANITY: 3040 of 5653 oceanic "
              "columns without an oceanic mantle); not evidence that the model is adequate")


def main():
    from sed_quality import rf_quality
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--psp-tags", default="local_hi,local_lo,tele")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--it2", default="/wd4/mdenolle_depthfix/P/terms/hyp_medres_it2.csv")
    ap.add_argument("--front", default="/wd1/mdenolle_data/catalog_v6/v6.2_staging/model_inputs/deformation_front.csv")
    ap.add_argument("--lit", default="/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/P/lit/"
                    "derived/persite_sdelay_cascadia.csv")
    ap.add_argument("--w1", default="/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W/"
                    "s_delay_by_station.csv", help="W1 published-column vertical times (comparison only)")
    ap.add_argument("--stations-csv", default="", help="optional: only the stations of this csv (column sta)")
    ap.add_argument("--arms", default="", help="P2: Ps-P from p15_rf_arms.py csv (replaces the per-tag psp files)")
    ap.add_argument("--calib-label", default="uncalibrated",
                    help="label of the oceanic Ps-P -> tS conversion (P2: 'calibrated' only after stage 1 passes at "
                         ">= 5 of 7 Zhu sites and VP1 does not reject the conversion)")
    a = ap.parse_args()
    from sed_convert import Plate, Setting
    S = pd.read_csv(os.path.join(a.out, "p00_stations.csv")).set_index("sta")
    if a.stations_csv:                       # restrict the rows to a station subset (P2 stages)
        S = S[S.index.isin(pd.read_csv(a.stations_csv).sta)]
    H = pd.read_csv(os.path.join(a.out, "hv_stations.csv")).set_index("sta") \
        if os.path.exists(os.path.join(a.out, "hv_stations.csv")) else pd.DataFrame(columns=["sta"]).set_index("sta")
    setting_of = Setting(a.front)
    ARMS = pd.read_csv(a.arms).set_index("sta") if a.arms else None
    plate_of = Plate()
    rows = []
    for sta, s in S.iterrows():
        setting, lon_df, note = setting_of(s.lat, s.lon, s.cls)
        r = dict(network=s.network, station=s.station, lat=s.lat, lon=s.lon, water_depth_km=s.depth_bsl_km,
                 cls=s.cls, setting=setting, setting_note=note, lon_deformation_front=lon_df)
        pl, pl_d, pl_note = plate_of(s.lat, s.lon, setting)
        r.update(plate=pl, plate_boundary_dist_km=pl_d, plate_note=pl_note,
                 incoming_plate_evidence=bool(pl == "Juan de Fuca/Gorda (incoming)"))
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
            r.update(bumps(sorted(glob.glob(os.path.join(a.out, "hv", sta, "*.npz"))), h.f0_stack_hz))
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
            if r["hv_flag"] != "none" and np.isfinite(r.get("hv_H_bump_db", np.nan)) and r["hv_H_bump_db"] <= 0:
                r["hv_flag"] += "-Z"
            r.update(overtone_fit(h, os.path.join(a.out, "gradient_factor_fine.csv")))
            r.update(hv_k(r, h, setting))
        else:
            r.update(hv_flag="none")
        if ARMS is not None:
            ps_from_arms(r, sta, setting, ARMS, a.calib_label)
        else:
            # Ps-P per source
            best = None
            local_ab = []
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
                fl_p1 = "A" if (p.n_snr >= 10 and w <= 0.3 and agree) else "B" if (p.n_snr >= 5 and agree and w <= 1.0) \
                    else "C"
                q = rf_quality(os.path.join(a.out, "rf", sta, f"rf_{tag}.npz"))
                fl, why = psp_flag(p, q)
                r.update({f"psp_{tag}_s": p.psp_R_s, f"psp_{tag}_p16_s": p.psp_R_p16, f"psp_{tag}_p84_s": p.psp_R_p84,
                          f"psp_{tag}_env_s": p.psp_env_s, f"psp_{tag}_n": int(p.n_snr), f"psp_{tag}_flag": fl,
                          f"psp_{tag}_flag_reason": why, f"psp_{tag}_flag_p1rule": fl_p1,
                          f"psp_{tag}_ev_frac_within": q["ev_frac_within"], f"psp_{tag}_ev_median_s": q["ev_median_s"],
                          f"psp_{tag}_ev_iqr_s": q["ev_iqr_s"], f"psp_{tag}_2nd_s": q["second_lag_s"],
                          f"psp_{tag}_2nd_rel": q["second_rel"],
                          f"psp_{tag}_orient_R": p.orient_R, f"psp_{tag}_T_over_R": p.T_over_R})
                if tag.startswith("local") and fl in ("A", "B"):
                    local_ab.append(p.psp_R_s)
                key = ({"A": 0, "B": 1, "C": 2}[fl], -p.n_snr)
                if best is None or key < best[0]:
                    best = (key, tag, p, fl, q)
            r["psp_local_n_bands_AB"] = len(local_ab)
            r["psp_local_range_s"] = (max(local_ab) - min(local_ab)) if len(local_ab) >= 2 else np.nan
            band_conflict = len(local_ab) >= 2 and (max(local_ab) - min(local_ab)) > 0.5
            if best:
                _, tag, p, fl, q = best
                if band_conflict:
                    fl = "X"
                two = fl in ("A", "B") and np.isfinite(q["second_rel"]) and q["second_rel"] >= 0.5
                r.update(psp_s=p.psp_R_s, psp_p16_s=p.psp_R_p16, psp_p84_s=p.psp_R_p84, psp_n=int(p.n_snr),
                         psp_source=tag, psp_flag=fl, psp_ev_frac_within=q["ev_frac_within"],
                         psp_ev_iqr_s=q["ev_iqr_s"], psp_2nd_s=q["second_lag_s"], psp_2nd_rel=q["second_rel"],
                         psp_two_arrivals=bool(two))
                if np.isfinite(r.get("tS_hv_s", np.nan)):
                    r["psp_over_tS_hv"] = p.psp_R_s / r["tS_hv_s"]
                if np.isfinite(r.get("tS_hv_grad_s", np.nan)):
                    r["psp_over_tS_hv_grad"] = p.psp_R_s / r["tS_hv_grad_s"]
                # the test uses the gradient t_S where the overtones give one, else the uniform-layer t_S; it is not
                # made for a C Ps-P or an H/V peak that is not a resonance (-Z) or absent
                grad = np.isfinite(r.get("psp_over_tS_hv_grad", np.nan))
                ratio = r.get("psp_over_tS_hv_grad" if grad else "psp_over_tS_hv", np.nan)
                hvf = r.get("hv_flag", "none")
                if fl in ("C", "X"):
                    cons = f"not_tested_psp_{fl}"
                elif hvf == "none" or "-Z" in hvf or not np.isfinite(ratio):
                    cons = "not_tested_hv"
                else:
                    cons = ("consistent" if 0.5 <= ratio <= 1.1 else "inconsistent") + ("_grad" if grad else "_uniform")
                r["consistency_post_hoc"] = cons
                if fl in ("A", "B") and setting == "forearc" and two:
                    # two arrivals on the shelf/slope: several converters are possible, so no single whole-column tS;
                    # both arrivals are converted and reported (VP1-A on J09B)
                    c1, c2 = psp_convert(p, setting), psp_convert(p, setting, dt=q["second_lag_s"])
                    r.update(psp_sigma_dT_s=c1["psp_sigma_dT_s"], psp_col_tS_main_s=c1["psp_tS_s"],
                             psp_col_tS_main_lo_s=c1["psp_tS_lo_s"], psp_col_tS_main_hi_s=c1["psp_tS_hi_s"],
                             psp_col_tS_2nd_s=c2["psp_tS_s"], psp_col_tS_2nd_lo_s=c2["psp_tS_lo_s"],
                             psp_col_tS_2nd_hi_s=c2["psp_tS_hi_s"], psp_convert=c1["psp_convert"],
                             psp_tS_label="two arrivals (second >= 0.5 of the main): no single whole-column tS")
                elif fl in ("A", "B"):
                    r.update(psp_convert(p, setting))
                    r["psp_tS_label"] = (a.calib_label if setting == "oceanic"
                                         else "whole-column (column above the strongest converter, not sediment)")
                    if two and setting == "oceanic":
                        # report only: is the second arrival where the sediment multiples of the main one would be?
                        r.update(psp_2nd_minus_PpPs_s=q["second_lag_s"] - (r["psp_tS_s"] + r["psp_tP_s"]),
                                 psp_2nd_minus_PpSs_s=q["second_lag_s"] - 2.0 * r["psp_tS_s"])
                        r["psp_tS_label"] += "; second arrival >= 0.5 of the main reported"
            else:
                r.update(psp_flag="none")
        r.update(term_it0_static_P_s=s.term_P_s, n_it0_static_P=s.n_P, term_it0_static_S_s=s.term_S_s,
                 n_it0_static_S=s.n_S, v052_label=V052_LABEL,
                 v052_tP_2km_s=s.v052_tP_2km_s, v052_tS_2km_s=s.v052_tS_2km_s,
                 v052_tP_5km_s=s.v052_tP_5km_s, v052_tS_5km_s=s.v052_tS_5km_s, v052_vs_top_kms=s.vs_top,
                 v052_fluid_cells=s.get("v052_fluid_cells", np.nan),
                 v052w_tS_2km_s=s.get("v052w_tS_2km_s", np.nan), v052w_tS_5km_s=s.get("v052w_tS_5km_s", np.nan),
                 **{c: s.get(c, np.nan) for c in ("grid_tP_0km_s", "grid_tP_2km_s", "grid_tP_5km_s",
                                                   "grid_tS_0km_s", "grid_tS_2km_s", "grid_tS_5km_s")})
        rows.append(r)
    O = pd.DataFrame(rows)
    if "psp_tS_s" in O and "tS_hv_k_s" in O:
        rr = O.psp_tS_s / O.tS_hv_k_s
        O["psp_tS_over_tS_hv_k"] = rr
        O["hv_psp_agreement"] = np.where(~np.isfinite(rr), "not_tested",
                                         np.where((rr >= 0.8) & (rr <= 1.25), "agree", "disagree"))
    key = O.station + "." + O.network
    if a.it2 and os.path.exists(a.it2):
        I2 = pd.read_csv(a.it2)
        for ph in ("P", "S"):
            x = I2[I2.phase == ph].set_index("sta")
            O[f"res_it2_med_{ph}_s"] = key.map(x.res_med_s)
            O[f"n_it2_{ph}"] = key.map(x.n)
    if a.lit and os.path.exists(a.lit):
        L = pd.read_csv(a.lit)
        ry = L[L.source == "rychert2018"].set_index("site_or_station")
        net_ok = ry.net.reindex(O.station.values).values == O.network.values
        for c, d in (("dT_s", "lit_rychert_dT_s"), ("std_s", "lit_rychert_std_s"), ("flag", "lit_rychert_flag"),
                     ("tS_vert_s_derived", "lit_rychert_tS_s"), ("tS_lo_s", "lit_rychert_tS_lo_s"),
                     ("tS_hi_s", "lit_rychert_tS_hi_s")):
            O[d] = np.where(net_ok, ry[c].reindex(O.station.values).values, np.nan)
        zh = L[L.source == "zhu2020"]
        from obspy.geodetics import gps2dist_azimuth
        for i, o in O.iterrows():
            dd = [gps2dist_azimuth(o.lat, o.lon, z.lat, z.lon)[0] / 1e3 for z in zh.itertuples()]
            j = int(np.argmin(dd))
            if dd[j] <= 10.0:
                z = zh.iloc[j]
                O.loc[i, ["lit_zhu_site", "lit_zhu_dist_km", "lit_zhu_dT_s", "lit_zhu_tS_s", "lit_zhu_tS_lo_s",
                          "lit_zhu_tS_hi_s", "lit_zhu_H_km"]] = [z.site_or_station, dd[j], z.dT_s,
                                                                 z.tS_vert_s_derived, z.tS_lo_s, z.tS_hi_s, z.H_km]
    rs = os.path.join(a.out, "late_s", "residual_summary.csv")
    if os.path.exists(rs):
        R = pd.read_csv(rs)
        for ph in ("P", "S"):
            x = R[R.phase == ph].set_index("sta")
            O[f"res_v63_noterm_{ph}_med_s"] = key.map(x.res_med)      # p05: pick - (v6.3 origin + grid time)
            O[f"res_v63_noterm_{ph}_n"] = key.map(x.n)
    if a.w1 and os.path.exists(a.w1):
        # W1 (literature agent, under verification): vertical S and P times through published wedge/shelf
        # columns ("central" Vs = Vp / gamma_Zhu to 3.5 km then Vp / 1.9; "fast" Vp / 1.9 throughout), to 2 and
        # 5 km below the seafloor and to the wedge base (slab top). Comparison only; nothing here is fitted to it.
        W = pd.read_csv(a.w1).set_index("sta")
        for c in ("segment", "setting", "wedge_base_bsf_km", "b_column", "b_tS_2", "b_tS_2_fast", "b_tS_5",
                  "b_tS_5_fast", "b_tS_wb", "b_tS_wb_fast", "b_tP_2", "b_tP_5", "a_tS_2", "a_tS_5", "a_tS_wb",
                  "dS_2", "dS_5", "dS_wb", "dS_2_fast", "dS_5_fast", "dS_wb_fast"):
            if c in W:
                O[f"w1_{c}"] = key.map(W[c])
    O.to_csv(a.dest, index=False, float_format="%.4f")
    show = [c for c in ["station", "setting", "f0_med_hz", "hv_flag", "tS_hv_k_s", "psp_s", "psp_flag",
                        "psp_tS_s", "term_it0_static_S_s", "res_it2_med_S_s", "v052_tS_2km_s", "lit_rychert_dT_s",
                        "lit_zhu_tS_s"] if c in O]
    print(O[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
