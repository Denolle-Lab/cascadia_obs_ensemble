"""Q9A step 1, sign test of NonLinLoc station delays (RULES_q9a1 section 2). DRAFT/TEST RUN (region config not signed
off). PRIVATE: one tile event's picks and locations stay under <scr>/sign_test (files _PRIVATE); the run folder gets the
residual changes and the verdict only.

Source reading (NLLocLib.c ApplyTimeDelays): obs_time -= delay, so residual = obs - OT - TTpred - delay. Expected:
a delay of -0.1 s at one station-phase raises that arrival's residual by up to +0.1 s (less the part the location and
origin time absorb), +0.1 s lowers it; the hyp Tcorr column shows the delay; the printed arrival time is the pick.

  python q9_sign.py --config <run folder>/config.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

import q9_common as Q


def obs_minus_ot(a, otime):
    """observed travel time (s) of an arrival: pick (HHMM + sec of the hyp phase line) minus the origin time."""
    y, mo, d, hh, mm, ss = otime.split()
    t_ot = int(hh) * 3600 + int(mm) * 60 + float(ss)
    t_a = int(a["hrmn"][:2]) * 3600 + int(a["hrmn"][2:]) * 60 + a["sec"]
    return t_a - t_ot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = Q.load_config(a.config)
    scr, out = Path(cfg["scr"]) / "sign_test", Path(cfg["out"])
    st = cfg["sign_test"]
    c0 = Path(cfg["c0_it0_dir"])
    if Q.md5(c0 / "nlloc.in") != cfg["c0_it0_ctl_md5"] or Q.md5(c0 / "events.obs") != cfg["obs_md5"]:
        raise SystemExit("C0 it0 control or obs md5 differs from the config")
    if Q.md5(cfg["nll"]) != cfg["nll_md5"]:
        raise SystemExit("NLLoc binary md5 differs")
    blocks = Q.read_blocks(c0 / "events.obs")
    cand = [b for b in blocks if (st["station"], st["phase"]) in Q.block_arrivals(b)]
    ev = sorted(cand, key=lambda b: (-len(Q.block_arrivals(b)), Q.block_id(b)))[0]   # rule: most arrivals, then ID
    tmpl = (c0 / "nlloc.in").read_text()
    grid_root = next(l for l in tmpl.splitlines() if l.startswith("LOCFILES")).split()[3]
    runs = {"d0": 0.0}
    runs.update({f"d{d:+.3f}": d for d in st["delay_s"]})
    jobs = []
    t0 = Q.cpu_now()
    for name, d in runs.items():
        wd = scr / name
        ctl = Q.make_control(tmpl, wd / "events.obs", grid_root, wd / "loc", search=cfg["search_tile"],
                             delays={(st["station"], st["phase"]): d} if d else None)
        jobs.append((wd, ctl, ev + "\n\n"))
    res = Q.run_jobs(jobs, 3)
    cpu = Q.cpu_now() - t0
    rows, per = [], {}
    for name in runs:
        f = Q.event_files(scr / name)
        if len(f) != 1:
            raise SystemExit(f"{name}: {len(f)} hyp files")
        e, arr = Q.parse_hyp(f[0])
        per[name] = (e, {(x["sta"], x["phase"]): x for x in arr})
    e0, a0 = per["d0"]
    pick_sec = {(l.split()[0], l.split()[4]): float(l.split()[8]) for l in ev.split("\n")[1:] if l.strip()}
    key = (st["station"], st["phase"])
    verdicts = []
    for name, d in runs.items():
        if name == "d0":
            continue
        e, ar = per[name]
        x, x0 = ar[key], a0[key]
        dres = x["res"] - x0["res"]
        others = [abs(ar[k]["res"] - a0[k]["res"]) for k in ar if k != key and k in a0]
        ident = obs_minus_ot(x, e["otime"]) - x["ttpred"] - x["tcorr"] - x["res"]
        row = dict(run=name, delay_s=d, tcorr_in_hyp=x["tcorr"], dres_station=round(dres, 4),
                   dres_other_max_abs=round(max(others), 4), dres_other_median_abs=round(float(np.median(others)), 4),
                   identity_res_eq_obs_minus_ot_minus_ttpred_minus_tcorr=round(ident, 4),
                   pick_unchanged=abs(x["sec"] - pick_sec[key]) < 5e-5 and abs(x0["sec"] - pick_sec[key]) < 5e-5,
                   dz_km=round(e["z"] - e0["z"], 3), dot_s=round(e["ot"] - e0["ot"], 4), status=e["status"],
                   n_arrivals=len(ar))
        expect_sign = -np.sign(d)
        row["expected"] = (f"Tcorr = {d:+.4f}; residual change of sign {int(expect_sign):+d}, size between 0.5|d| and |d|; "
                           "largest change of all arrivals; Res = obs - OT - TTpred - Tcorr")
        row["pass"] = bool(abs(x["tcorr"] - d) < 5e-5 and np.sign(dres) == expect_sign
                           and 0.5 * abs(d) <= abs(dres) <= abs(d) + 5e-4 and abs(dres) > max(others)
                           and abs(ident) <= 2e-4 and row["pick_unchanged"])
        verdicts.append(row["pass"])
        rows.append(row)
    Q.json_dump(dict(event_rule="tile event with the most arrivals among those with an OZB.CN P arrival, then lowest ID",
                     event_ID=Q.block_id(ev), runs=rows, cpu_s=round(cpu, 1)), scr / "sign_test_PRIVATE.json")
    summ = dict(label="DRAFT/TEST RUN (region config not signed off); Q9A step 1 sign test of LOCDELAY",
                source="NLLocLib.c ApplyTimeDelays: arrival->obs_time -= arrival->delay; residual = obs - OT - TTpred "
                       "- delay (StdDateTime); Loc2ssst.c get_ssst_value adds Tcorr back (residual + delay)",
                convention="delay d > 0 makes the effective prediction later by d; a grid late by +c is corrected by d = -c",
                station=st["station"], phase=st["phase"], search=cfg["search_tile"],
                runs=[{k: v for k, v in r.items() if k not in ("dz_km", "dot_s")} for r in rows],
                n_arrivals_event=rows[0]["n_arrivals"], verdict="PASS" if all(verdicts) else "FAIL",
                cpu_s=round(cpu, 1), wall_s=[round(r[2], 1) for r in res], time=Q.time.strftime("%FT%T%z"))
    Q.json_dump(summ, out / "sign_test.json")
    print(json.dumps(summ, indent=1))
    if not all(verdicts):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
