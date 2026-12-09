"""N1a step 2: NonLinLoc arms on the fixed tile event sets (PRIVATE; outputs in SCR, never git).

  python n1a_run.py prep                      # per-set jobs: obs subsets of the production plan obs, production it0 controls
  python n1a_run.py arm0                      # production it0 recipe on the sets; compare with the production it0 hyps
  python n1a_run.py static SET                # arm 2: static terms (zero-mean per phase, damped), iterated
  python n1a_run.py decomp [--terms FILE]     # arm 4: Nootka pick-set decomposition at it0 and with the converged terms

Every NLLoc job copies the production it0 control of its tile (PROD/v63/it0/<job>/nlloc.in; the controls of the jobs of
one tile are checked to differ only in LOCFILES), with only LOCFILES (obs, output root) changed and, in the static arm,
one INCLUDE line of LOCDELAY terms added. Base grids: PROD/v63/base/<tile> (read only). Each run folder
SCR/runs/<label>/ gets events.parquet (one row per event, true depth = unflattened z') and arrivals.parquet, and run.json
(counts, md5 of the binary, floor and controls, wall time, core-seconds).

Static terms (arm 2). From the LOCATED events of the previous iteration that pass the production term rule
(b4_v6_reloc._phases_terms: nphs >= 8, gap <= 270 deg, rms <= 0.6 s; RULE env to change), arrivals with weight > 0:
raw residual r = Res + Tcorr (relative to the term-free prediction). Per station and phase with n >= NMIN picks:
T = n / (n + LAMBDA) * median(r)   (damping LAMBDA picks, a shrinkage to zero for stations with few picks),
then T -= sum(n T) / sum(n) per phase (zero pick-weighted mean per phase). Iterate until max |T_k - T_k-1| < TOL over
station-phases with n >= 10, or MAXIT iterations. Terms and depths are kept at every iteration.
"""
import argparse
import json
import os
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from n1a_common import (NLL, PROD_ROOT, SCR, block_arrivals, block_id, filter_block, json_dump, log, md5,
                        parse_event_hyp, read_blocks, run_pool, stations, unflatten, floor_height_km, NPROC)

CHUNK = 500
LAMBDA = float(os.environ.get("N1A_LAMBDA", "10"))     # damping, in picks
NMIN = int(os.environ.get("N1A_NMIN", "3"))
TOL = 0.01
MAXIT = 15
RULE = dict(nphs=8, gap=270.0, rms=0.6)               # production static-term event rule (b4_v6_reloc._phases_terms)


# ------------------------------------------------------------------------------------------------------------ prep
def cmd_prep(a):
    sets = pd.read_csv(SCR / "event_sets.csv")
    jobs_prod = json.loads((PROD_ROOT / "plan" / "jobs.json").read_text())
    by_tile = {}
    for name, j in jobs_prod.items():
        by_tile.setdefault(j["tile"], []).append(name)
    out = {}
    for sname, g in sets.groupby("set"):
        jd = SCR / "jobs" / sname
        jd.mkdir(parents=True, exist_ok=True)
        want = set(g.ID)
        for tile, gt in g.groupby("tile"):
            ctl = None
            for pj in sorted(by_tile[tile]):        # the production controls of one tile differ only in LOCFILES
                t = (PROD_ROOT / "it0" / pj / "nlloc.in").read_text()
                t0 = re.sub(r"^LOCFILES .*$", "LOCFILES", t, flags=re.M)
                if ctl is None:
                    ctl, ctl0, src = t, t0, pj
                elif t0 != ctl0:
                    raise SystemExit(f"{tile}: production controls of {src} and {pj} differ outside LOCFILES")
            blocks = []
            for pj in sorted(by_tile[tile]):
                blocks += [b for b in read_blocks(PROD_ROOT / "plan" / "obs" / f"{pj}.obs") if block_id(b) in want]
            if len(blocks) != len(gt):
                raise SystemExit(f"{tile}: {len(blocks)} obs blocks for {len(gt)} selected events")
            for c in range(0, len(blocks), CHUNK):
                name = f"{tile}_c{c // CHUNK:02d}"
                (jd / f"{name}.obs").write_text("\n\n".join(blocks[c:c + CHUNK]) + "\n\n")
                (jd / f"{name}.ctl").write_text(ctl)
                out.setdefault(sname, {})[name] = dict(tile=tile, n=len(blocks[c:c + CHUNK]), prod_ctl=src)
        log(f"prep {sname}: {len(out[sname])} jobs, {len(g)} events")
    json_dump(out, SCR / "jobs" / "jobs.json")
    stations()


def load_jobs(sname):
    return json.loads((SCR / "jobs" / "jobs.json").read_text())[sname]


# ------------------------------------------------------------------------------------------------------------ NLLoc
def control(ctl, obs, out, terms=None):
    m = re.search(r"^LOCFILES +\S+ +NLLOC_OBS +(\S+) +\S+$", ctl, re.M)
    if not m:
        raise SystemExit("production control without the expected LOCFILES line")
    t = ctl.replace(m.group(0), f"LOCFILES {obs} NLLOC_OBS {m.group(1)} {out}")
    if terms:
        t = t.replace("\nLOCGRID ", f"\nINCLUDE {terms}\nLOCGRID ", 1)
        assert t.count("INCLUDE ") == 1
    return t


def _parse_job(wd):
    evs, arrs = [], []
    for f in sorted(Path(wd).glob("loc.*_v4_*.grid0.loc.hyp")):
        e, a = parse_event_hyp(f)
        if "ID" not in e:
            continue
        e["job"] = Path(wd).name
        evs.append(e)
        for x in a:
            x["ID"] = e["ID"]
        arrs += a
    return evs, arrs


def nll_run(label, sname, terms=None, keep=None, prune_scat=True, drop=None):
    """NLLoc on every job of set sname into SCR/runs/label; keep(sta, phase) filters arrivals (decomposition);
    drop = {event ID: set of stations} removes those stations' arrivals from that event only (jackknife)."""
    rd = SCR / "runs" / label
    if (rd / "run.json").exists():
        log(f"{rd} done")
        return rd
    jobs = load_jobs(sname)
    rd.mkdir(parents=True, exist_ok=True)
    tasks, ctls = [], {}
    for name, j in jobs.items():
        wd = rd / name
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True)
        blocks = read_blocks(SCR / "jobs" / sname / f"{name}.obs")
        if keep is not None:
            blocks = [filter_block(b, keep) for b in blocks]
        if drop is not None:
            blocks = [filter_block(b, lambda st_, ph_, d=drop.get(block_id(b), set()): st_ not in d) for b in blocks]
        (wd / "events.obs").write_text("\n\n".join(blocks) + "\n\n")
        ctl = control((SCR / "jobs" / sname / f"{name}.ctl").read_text(), wd / "events.obs", wd / "loc", terms)
        (wd / "nlloc.in").write_text(ctl)
        ctls[name] = ctl
        tasks.append((name, [NLL, "nlloc.in"], wd, wd / "nlloc.log"))
    tasks.sort(key=lambda x: -jobs[x[0]]["n"])
    t0 = time.time()
    rc = run_pool(tasks, NPROC, label)
    bad = sorted(n for n, r in rc.items() if r != 0)
    if bad:
        raise SystemExit(f"{label}: {len(bad)} NLLoc jobs failed, e.g. {bad[:5]}")
    wall = time.time() - t0
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(_parse_job, [rd / n for n in jobs]))
    ev = pd.DataFrame([e for r in res for e in r[0]])
    ar = pd.DataFrame([x for r in res for x in r[1]])
    nin = sum(j["n"] for j in jobs.values())
    ev["depth"] = unflatten(ev.zflat)
    ev["exp_depth"] = unflatten(ev.exp_zflat)
    ev["h_floor"] = floor_height_km(ev.lat, ev.lon, ev.zflat)
    ev.to_parquet(rd / "events.parquet", index=False)
    ar.to_parquet(rd / "arrivals.parquet", index=False)
    # core-seconds: sum of the jobs' user+sys CPU is not logged by NLLoc; wall x min(jobs, NPROC) is an upper bound
    info = dict(label=label, set=sname, events_in=nin, rows=len(ev), status=ev.status.value_counts().to_dict(),
                arrivals_rows=len(ar), terms=str(terms) if terms else None, terms_md5=md5(terms) if terms else None,
                filtered=keep is not None or drop is not None, wall_s=round(wall, 1), procs=min(len(tasks), NPROC),
                core_s_upper=round(wall * min(len(tasks), NPROC), 1), nll_md5=md5(NLL),
                controls_md5=md5_text("".join(ctls[k] for k in sorted(ctls))), utc=time.strftime("%FT%T%z"))
    json_dump(info, rd / "run.json")
    if prune_scat:
        for f in rd.glob("*/loc.*.scat"):
            f.unlink()
    log(f"{label}: {info['rows']}/{nin} events, {info['status']}, wall {wall / 60:.1f} min")
    return rd


def md5_text(t):
    import hashlib
    return hashlib.md5(t.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------------------ arm 0
def cmd_arm0(a):
    sets = pd.read_csv(SCR / "event_sets.csv")
    rows = []
    for sname in ("nootka", "blanco"):
        rd = nll_run(f"it0_{sname}", sname)
        ev = pd.read_parquet(rd / "events.parquet")
        g = sets[sets.set == sname]
        prod = []
        for job, gj in g.groupby("job"):
            for i in gj.ID:
                fs = list((PROD_ROOT / "it0" / job).glob(f"loc.*_v4_{i}.grid0.loc.hyp"))
                if len(fs) != 1:
                    prod.append(dict(ID=i, p_status="missing"))
                    continue
                e, _ = parse_event_hyp(fs[0])
                prod.append(dict(ID=i, p_status=e["status"], p_x=e.get("x"), p_y=e.get("y"), p_zflat=e.get("zflat"),
                                 p_time=e.get("time"), p_rms=e.get("rms"), p_nphs=e.get("nphs")))
        p = pd.DataFrame(prod).merge(ev[["ID", "status", "x", "y", "zflat", "time", "rms", "nphs"]], on="ID", how="outer")
        p["set"] = sname
        rows.append(p)
    c = pd.concat(rows, ignore_index=True)
    c["dz"] = c.zflat - c.p_zflat
    c["dh"] = np.hypot(c.x - c.p_x, c.y - c.p_y)
    c["dt_s"] = (pd.to_datetime(c.time) - pd.to_datetime(c.p_time)).dt.total_seconds()
    c.to_csv(SCR / "arm0_vs_production.csv", index=False)
    summ = {}
    for sname, g in c.groupby("set"):
        both = g[(g.status == "LOCATED") & (g.p_status == "LOCATED")]
        summ[sname] = dict(n=len(g), status_same=int((g.status == g.p_status).sum()), located_both=len(both),
                           max_abs_dz_km=float(both.dz.abs().max()), max_dh_km=float(both.dh.max()),
                           max_abs_dt_s=float(both.dt_s.abs().max()), n_dz_gt_0p01=int((both.dz.abs() > 0.01).sum()),
                           nphs_same=int((both.nphs == both.p_nphs).sum()))
    json_dump(summ, SCR / "arm0_vs_production.json")
    log(f"arm0: {summ}")


# ------------------------------------------------------------------------------------------------------------ static terms
def fit_terms(ev, ar, prev=None, lam=LAMBDA, nmin=NMIN, rule=RULE):
    ok = ev[(ev.status == "LOCATED") & (ev.nphs >= rule["nphs"]) & (ev.gap <= rule["gap"]) & (ev.rms <= rule["rms"])]
    x = ar[ar.ID.isin(ok.ID) & (ar.w > 0) & ar.phase.isin(["P", "S"])].copy()
    x["r"] = x.res + x.tcorr
    st = x.groupby(["sta", "phase"]).agg(n=("r", "size"), med_raw=("r", "median"), mean_raw=("r", "mean"),
                                         med_res=("res", "median"), dist_med=("dist", "median")).reset_index()
    st = st[st.n >= nmin].copy()
    st["T_undamped"] = st.med_raw
    st["T"] = st.n / (st.n + lam) * st.med_raw
    for ph in ("P", "S"):
        m = st.phase == ph
        mu = float((st.n[m] * st["T"][m]).sum() / st.n[m].sum()) if m.any() else 0.0
        st.loc[m, "T"] -= mu
        st.loc[m, "zero_mean_shift"] = -mu
    if prev is not None:
        p = prev.set_index(["sta", "phase"])["T"]
        st["T_prev"] = [p.get((s, ph), 0.0) for s, ph in zip(st.sta, st.phase)]
    else:
        st["T_prev"] = 0.0
    st["dT"] = st["T"] - st.T_prev
    return st, dict(events_rule=len(ok), events_located=int((ev.status == "LOCATED").sum()), arrivals=len(x))


def write_terms(st, path):
    Path(path).write_text("\n".join(f"LOCDELAY {r.sta} {r.phase} {int(r.n)} {r.T:.4f}" for r in st.itertuples()) + "\n")


def cmd_static(a):
    sname = a.set
    lab0 = f"it0_{sname}"
    rd = SCR / "runs" / lab0
    if not (rd / "run.json").exists():
        raise SystemExit(f"{rd}: run arm0 first")
    td = SCR / "static" / sname
    td.mkdir(parents=True, exist_ok=True)
    hist = []
    prev = None
    ev, ar = pd.read_parquet(rd / "events.parquet"), pd.read_parquet(rd / "arrivals.parquet")
    for k in range(1, MAXIT + 1):
        st, info = fit_terms(ev, ar, prev)
        st.to_csv(td / f"terms_it{k}.csv", index=False)
        tf = td / f"terms_it{k}.in"
        write_terms(st, tf)
        big = st[st.n >= 10]
        dmax = float(big.dT.abs().max()) if len(big) else np.nan
        rdk = nll_run(f"static_{sname}_it{k}", sname, terms=tf)
        ev, ar = pd.read_parquet(rdk / "events.parquet"), pd.read_parquet(rdk / "arrivals.parquet")
        hist.append(dict(iteration=k, terms=len(st), terms_n10=len(big), max_abs_dT_n10=dmax, **info,
                         median_depth_located=float(ev.depth[ev.status == "LOCATED"].median())))
        pd.DataFrame(hist).to_csv(td / "history.csv", index=False)
        log(f"static {sname} it{k}: {hist[-1]}")
        prev = st
        if k > 1 and dmax < TOL:
            break
    json_dump(dict(set=sname, iterations=len(hist), converged=bool(hist[-1]["max_abs_dT_n10"] < TOL), tol_s=TOL,
                   maxit=MAXIT, lambda_picks=LAMBDA, nmin=NMIN, rule=RULE, utc=time.strftime("%FT%T%z")),
              td / "static.json")


# ------------------------------------------------------------------------------------------------------------ decomposition
def cmd_decomp(a):
    st = stations()
    cls = st.cls.to_dict()
    var = {"all": lambda s, p: True,
           "obs_only": lambda s, p: cls.get(s, "land") != "land",
           "land_only": lambda s, p: cls.get(s, "land") == "land",
           "no_shelf": lambda s, p: cls.get(s, "land") != "shelf/slope OBS",
           "P_only": lambda s, p: p == "P"}
    for tlab, terms in [("it0", None), ("static", a.terms)]:
        if tlab == "static" and not terms:
            continue
        for v, f in var.items():
            nll_run(f"decomp_{tlab}_{v}", "nootka", terms=terms, keep=f)


# ------------------------------------------------------------------------------------------------------------ jackknife
def cmd_jack(a):
    """nearest-station jackknife (depth-reliability step 4): each event without the station (all its phases) that is
    nearest to its it0 epicentre among the stations it has arrivals at, located with no terms and with the given terms."""
    for sname in a.sets.split(","):
        ar = pd.read_parquet(SCR / "runs" / f"it0_{sname}" / "arrivals.parquet")
        near = ar.sort_values("dist").drop_duplicates("ID").set_index("ID").sta
        drop = {int(i): {s_} for i, s_ in near.items()}
        nll_run(f"jack_it0_{sname}", sname, drop=drop)
        t = getattr(a, f"terms_{sname}", None)
        if t:
            nll_run(f"jack_static_{sname}", sname, terms=t, drop=drop)


def cmd_scat(a):
    """rerun one static iteration of a set with its terms file and keep the .scat files (scatter samples for the
    two-mode PDF count, n1a_bimodal.py); same controls and picks as the original run."""
    nll_run(f"static_{a.set}_it{a.it}_scat", a.set, terms=SCR / "static" / a.set / f"terms_it{a.it}.in", prune_scat=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    sub.add_parser("arm0")
    x = sub.add_parser("static")
    x.add_argument("set")
    x = sub.add_parser("decomp")
    x.add_argument("--terms")
    x = sub.add_parser("jack")
    x.add_argument("--sets", default="nootka,blanco")
    x.add_argument("--terms-nootka")
    x.add_argument("--terms-blanco")
    x = sub.add_parser("scat")
    x.add_argument("set")
    x.add_argument("it", type=int)
    a = ap.parse_args()
    dict(prep=cmd_prep, arm0=cmd_arm0, static=cmd_static, decomp=cmd_decomp, jack=cmd_jack, scat=cmd_scat)[a.cmd](a)


if __name__ == "__main__":
    main()
