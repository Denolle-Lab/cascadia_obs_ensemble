"""P1 (track P): stage counts (rows in and out of every step, per station, with the reason for every drop).
PRIVATE run folder only.

Reads the outputs of p01-p05 in --out and writes <dest> (checks/stage_counts.csv layout: stage, station, class,
n_in, n_out, dropped, reason).

P2: --arms <p15_rf_arms.py csv> adds, per OBS, windows -> SNR pass per arm and band and the station flag; the
calibration fetch (win_local_r_log.csv, relaxed selection at the stage-1 OBS) is counted when present.

Usage: python p08_counts.py --out <dir> --dest <csv> [--psp-tags local_lo,local_mid,local_hi,tele_bb,tele_hf]
       [--arms <psp_arms.csv>]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--psp-tags", default="local_lo,local_mid,local_hi,tele_bb,tele_hf")
    ap.add_argument("--arms", default="")
    a = ap.parse_args()
    S = pd.read_csv(os.path.join(a.out, "p00_stations.csv")).set_index("sta")
    rows = []

    def add(stage, sta, n_in, n_out, reason):
        rows.append(dict(stage=stage, station=sta, cls=S.loc[sta, "cls"] if sta in S.index else "",
                         n_in=n_in, n_out=n_out, dropped=(n_in - n_out) if np.isfinite(n_in) else np.nan,
                         reason=reason))
    av = pd.read_csv(os.path.join(a.out, "availability_summary.csv")).set_index("sta")
    hvlog = pd.read_csv(os.path.join(a.out, "hv_run_log.csv"))
    sel = pd.read_csv(os.path.join(a.out, "rf_select_summary.csv")).set_index("sta")
    ev = json.load(open(os.path.join(a.out, "events_local_counts.json")))
    AR = pd.read_csv(a.arms).set_index("sta") if a.arms else None
    for sta in S.index:
        add("availability: days in index -> days with Z + 2 horizontals", sta, av.loc[sta, "days_indexed"],
            av.loc[sta, "days_3c"], "days without a seismometer Z and two horizontals")
        h = hvlog[hvlog.sta == sta]
        add("hv: station-days attempted -> ok", sta, len(h), int((h.status == "ok").sum()),
            ";".join(f"{k}:{v}" for k, v in h[h.status != "ok"].status.value_counts().items()) or "none")
        add("hv: 600 s windows complete -> accepted", sta, int(h.n_win.sum()), int(h.n_acc.sum()),
            "0.5-10 Hz power > 3 x day median on a component (transients)")
        add("picks at station (P+S) -> station-events with a v6.3 event", sta,
            sum(ev["picks_by_station_phase"].get(sta, {}).values()), ev["station_events_by_station"].get(sta, 0),
            "P and S of one event merged into one row")
        if sta in sel.index and "local_with_grid_time" in sel:
            q = sel.loc[sta]
            add("local: catalog events within dmax, M >= mmin, data days -> with a grid time", sta,
                q.local_candidates, q.local_with_grid_time, "event outside the per-station time grid")
            add("local: with a grid time -> predicted S-P >= 7 s", sta, q.local_with_grid_time, q.local_SmP_ge_7s,
                "predicted S-P < 7 s (S would enter the 6 s Ps window)")
            add("local: S-P >= 7 s -> selected", sta, q.local_SmP_ge_7s, q.local_selected,
                "beyond the top 150 by M - 2 log10(d) (by design)")
        elif sta in sel.index:
            add("local: catalog events within dmax, M >= mmin, data days -> selected", sta,
                sel.loc[sta, "local_candidates"], sel.loc[sta, "local_selected"],
                "S-P < 7 s (window), no grid time, or beyond the top 150 by M - 2 log10(d)")
        for kind in ("local", "tele", "local_r"):
            f = os.path.join(a.out, "rf", sta, f"win_{kind}_log.csv")
            if os.path.exists(f):
                lg = pd.read_csv(f)
                lg = lg[lg.ev_id.notna()] if "ev_id" in lg else lg
                add(f"{kind}: selected events -> complete 3-component windows"
                    + (" (calibration fetch: relaxed selection, events not already fetched)" if kind == "local_r"
                       else ""), sta, len(lg),
                    int((lg.status == "ok").sum()),
                    ";".join(f"{k}:{v}" for k, v in lg[lg.status != "ok"].status.value_counts().items()) or "none")
        if AR is not None and sta in AR.index:
            w = AR.loc[sta]
            nw = w.get("n_windows", np.nan)
            for arm in ("S", "E"):
                for bn in ("mid", "hi"):
                    add(f"arms {arm} {bn}: windows -> SNR pass (Z >= 3, H >= 2 in the band)", sta, nw,
                        w.get(f"{arm}_{bn}_n", np.nan), "SNR below threshold in the band")
            add("arms: station -> Ps-P flag A/B (value converted)", sta, 1, int(w.get("psp_flag") in ("A", "B")),
                f"flag {w.get('psp_flag')}: {w.get('psp_flag_reason')}" if w.get("psp_flag") not in ("A", "B")
                else "none")
        for tag in a.psp_tags.split(","):
            f = os.path.join(a.out, f"psp_{tag}.csv")
            if os.path.exists(f):
                P = pd.read_csv(f).set_index("sta")
                if sta in P.index:
                    add(f"rf {tag}: windows -> SNR pass (Z and H)", sta, P.loc[sta, "n_windows"], P.loc[sta, "n_snr"],
                        "SNR below threshold in the band")
    # late-S residuals: picks at the station -> with a v6.3 hypocentre -> with a grid time (event inside the
    # per-station NonLinLoc time grid) -> residual
    el = os.path.join(a.out, "events_local.csv")
    L = pd.read_csv(el) if os.path.exists(el) else None
    for f in sorted(glob.glob(os.path.join(a.out, "late_s", "residuals_*.csv"))):
        sta = os.path.basename(f)[len("residuals_"):-4]
        R = pd.read_csv(f)
        e = L[L.station == sta]
        for ph in ("P", "S"):
            n0 = int(e[f"t_{ph}"].notna().sum())
            n1 = int((e[f"t_{ph}"].notna() & e.time.notna()).sum())
            add(f"late-S: {ph} picks at station -> with a v6.3 hypocentre", sta, n0, n1,
                "v6.3 event without a hypocentre (tier U)")
            r = R[R[f"t_{ph}"].notna()]
            n2 = int(r[f"res_{ph}"].notna().sum())
            add(f"late-S: {ph} picks with a hypocentre -> residual", sta, n1, n2,
                "event outside the per-station time grid (grid time NaN)")
    O = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.dest), exist_ok=True)
    O.to_csv(a.dest, index=False)
    print(O.to_string(index=False, max_colwidth=60))


if __name__ == "__main__":
    main()
