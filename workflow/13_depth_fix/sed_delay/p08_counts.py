"""P1 (track P): stage counts (rows in and out of every step, per station, with the reason for every drop).
PRIVATE run folder only.

Reads the outputs of p01-p05 in --out and writes <dest> (checks/stage_counts.csv layout: stage, station, class,
n_in, n_out, dropped, reason).

Usage: python p08_counts.py --out <dir> --dest <csv> [--psp-tags local_lo,local_mid,local_hi,tele_bb,tele_hf]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--psp-tags", default="local_lo,local_mid,local_hi,tele_bb,tele_hf")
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
        if sta in sel.index:
            add("local: catalog events within dmax, M >= mmin, data days -> selected", sta,
                sel.loc[sta, "local_candidates"], sel.loc[sta, "local_selected"],
                "S-P < 7 s (window), no grid time, or beyond the top 150 by M - 2 log10(d)")
        for kind in ("local", "tele"):
            f = os.path.join(a.out, "rf", sta, f"win_{kind}_log.csv")
            if os.path.exists(f):
                lg = pd.read_csv(f)
                lg = lg[lg.ev_id.notna()] if "ev_id" in lg else lg
                add(f"{kind}: selected events -> complete 3-component windows", sta, len(lg),
                    int((lg.status == "ok").sum()),
                    ";".join(f"{k}:{v}" for k, v in lg[lg.status != "ok"].status.value_counts().items()) or "none")
        for tag in a.psp_tags.split(","):
            f = os.path.join(a.out, f"psp_{tag}.csv")
            if os.path.exists(f):
                P = pd.read_csv(f).set_index("sta")
                if sta in P.index:
                    add(f"rf {tag}: windows -> SNR pass (Z and H)", sta, P.loc[sta, "n_windows"], P.loc[sta, "n_snr"],
                        "SNR below threshold in the band")
    rs = os.path.join(a.out, "late_s", "residual_summary.csv")
    if os.path.exists(rs):
        R = pd.read_csv(rs)
        for r in R.itertuples():
            add(f"late-S: {r.phase} picks with a v6.3 hypocentre -> residual", r.sta, r.n, r.n, "none")
    O = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.dest), exist_ok=True)
    O.to_csv(a.dest, index=False)
    print(O.to_string(index=False, max_colwidth=60))


if __name__ == "__main__":
    main()
