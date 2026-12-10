"""Q9 option A step 1 runner (RULES_q9a1.md, registered ead2e4d2). DRAFT/TEST RUN (region config not signed off).
PRIVATE: every location is written under <scr>/arms/<arm> (the scratch folder of the run config); nothing goes to git.

  python q9_run.py --config CFG prep                     # land stations, delay tables, arm roots (plan, base links)
  python q9_run.py --config CFG it0 ARM [ARM ...]        # tile it0, 200,000 nodes, LOCDELAY (no terms)
  python q9_run.py --config CFG halocheck                # gate Q4: halo runner without delays = production it0
  python q9_run.py --config CFG chain ARM                # halo it0 with delays (not base), g0 (Loc2ssst), it1
  python q9_run.py --config CFG cost                     # core-h used and the section 4 projection

Arms: base, M3, N, R1..R5 (RULES section 3). Each pass appends a row to <scr>/cost_log.jsonl (CPU of the NLLoc and
Loc2ssst processes and of this process). Gates Q2 (Tcorr), Q3 (arrival accounting) run after every pass and stop it.
The term chain calls the production functions (b4_v6_reloc: lss_tile_setup, tt_copy, run_pool, lss_tile_check) through
the F2a stage 2 harness (station_leg/sl2_run.production_module), with one change declared in RULES section 4: the
Loc2ssst input copies carry Tcorr = 0, and it1 applies the delays again.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import q9_common as Q

ARMS = ["base", "M3", "N", "R1", "R2", "R3", "R4", "R5"]


_H = {}


def harness(nproc):
    """import the stage 2 harness once per process, with every write redirected to this run (SL2_SCR, SL2_OUT); the
    first call sets the process limit of the production pool (SL2_NPROC)."""
    if "h" in _H:
        return _H["h"]
    cfg = Q.CFG
    os.environ.update(SL2_SCR=cfg["scr"], SL2_OUT=cfg["out"], SL2_NPROC=str(nproc))
    sys.path.insert(0, cfg["station_leg_code"])
    import sl2_common as SC
    import sl2_run as SR
    if str(SC.PROD_ROOT) != cfg["prod_root"] or str(SC.SCR) != cfg["scr"]:
        raise SystemExit(f"harness paths differ from the config: {SC.PROD_ROOT}, {SC.SCR}")
    V = SR.production_module()
    _H["h"] = (SC, SR, V)
    return SC, SR, V


def cost_row(step, arm, cpu_s, wall_s, **kw):
    row = dict(step=step, arm=arm, cpu_s=round(cpu_s, 1), wall_s=round(wall_s, 1), time=time.strftime("%FT%T%z"), **kw)
    with open(Path(Q.CFG["scr"]) / "cost_log.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    Q.log("cost", row)


def land_and_delays():
    p = Path(Q.CFG["scr"]) / "land_delays.json"
    d = json.loads(p.read_text())
    return d["land"], {a: {tuple(k.split("|")): v for k, v in dd.items()} for a, dd in d["delays"].items()}


# ------------------------------------------------------------------------------------------------ prep
def cmd_prep(a):
    cfg = Q.CFG
    out, scr = Path(cfg["out"]), Path(cfg["scr"])
    c0 = Path(cfg["c0_it0_dir"])
    checks = {"c0_ctl_md5": Q.md5(c0 / "nlloc.in") == cfg["c0_it0_ctl_md5"],
              "obs_md5": Q.md5(c0 / "events.obs") == cfg["obs_md5"],
              "nll_md5": Q.md5(cfg["nll"]) == cfg["nll_md5"]}
    t0 = (c0 / "nlloc.in").read_text().splitlines()
    t1 = Path(cfg["thalo_it1_ctl"]).read_text().splitlines()
    diff = [i for i, (x, y) in enumerate(zip(t0, t1)) if x != y]
    checks["it1_ctl_differs_only_in_LOCFILES"] = len(t0) == len(t1) and all(t0[i].startswith("LOCFILES") for i in diff)
    if not all(checks.values()):
        raise SystemExit(f"prep checks failed: {checks}")
    sta = Q.tile_stations(c0 / "events.obs")
    land, rows = Q.land_stations(sta)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(run="DRAFT/TEST RUN, region config not signed off").to_csv(
        out / "tables" / "land_stations.csv", index=False)
    delays = {}
    for arm in ARMS:
        off = Q.arm_offsets(arm, land)
        dl = Q.arm_delays(arm, land)
        delays[arm] = {f"{s}|{p}": v for (s, p), v in dl.items()}
        if arm != "base":
            pd.DataFrame([dict(station=s, phase=p, offset_c_s=round(off[(s, p)], 6), locdelay_s=dl[(s, p)])
                          for (s, p) in sorted(dl)]).to_csv(out / "tables" / f"delays_{arm}.csv", index=False)
    Q.json_dump(dict(land=land, delays=delays, n_stations=len(sta), n_land=len(land)), scr / "land_delays.json")
    SC, SR, V = harness(2)
    for arm in ARMS:
        root = scr / "arms" / arm
        root.mkdir(parents=True, exist_ok=True)
        info = SR.build_plan(root, "all", V)
        SR.build_base(root, "prod")
        b_new = Q.read_blocks(root / "plan" / "obs" / f"{cfg['tile']}.obs")
        if b_new != Q.read_blocks(c0 / "events.obs") or info["arrivals_given"] != 2223:
            raise SystemExit(f"{arm}: plan obs differs from the C0 it0 obs")
    Q.json_dump(dict(checks=checks, n_stations=len(sta), n_land=len(land),
                     land_rule="inventory sensor elevation >= 0 m",
                     differs_from_stage1b_domain_rule=[r["station"] for r in rows if r["land_rule"] != r["stage1b_domain_land"]],
                     n_delays={k: len(v) for k, v in delays.items()}, time=time.strftime("%FT%T%z")),
                out / "checks" / "prep.json")
    Q.log(f"prep: {len(sta)} stations, {len(land)} land; arms {ARMS}")


# ------------------------------------------------------------------------------------------------ pass checks
def check_tcorr(wds, delays):
    """gate Q2: every arrival at a delayed station-phase carries Tcorr = its delay, every other arrival 0."""
    ev, arr = Q.pass_rows(wds, with_arrivals=True)
    bad, n_del = 0, 0
    for x in arr:
        ph = "P" if x["phase"] in ("P", "p", "Pg", "Pn") else ("S" if x["phase"] in ("S", "s", "Sg", "Sn") else x["phase"])
        want = delays.get((x["sta"], ph), 0.0)
        n_del += want != 0.0
        if abs(x["tcorr"] - want) > 5e-5:
            bad += 1
    return dict(arrivals=len(arr), delayed_arrivals=n_del, tcorr_mismatch=bad, events=len(ev))


def account(rd, kind):
    SC, SR, V = harness(4)
    nprob = V.RN.account(rd, kind, 4)
    used = pd.read_csv(rd / "arrivals_used.csv")
    return dict(problems=int(nprob), arrivals_obs=int(used.n_obs.sum()), arrivals_read=int(used.n_used.sum()),
                events=int(len(used)))


def tile_pass(root, k, delays, grid_root, nchunks):
    """jobs of the tile pass it<k> of one arm root (not run)."""
    cfg = Q.CFG
    tmpl = (Path(cfg["c0_it0_dir"]) / "nlloc.in").read_text()
    blocks = Q.read_blocks(root / "plan" / "obs" / f"{cfg['tile']}.obs")
    rd = root / f"it{k}"
    jobs = []
    for i, ch in enumerate(Q.chunk_blocks(blocks, nchunks)):
        wd = rd / f"c{i:02d}"
        ctl = Q.make_control(tmpl, wd / "events.obs", grid_root, wd / "loc", search=cfg["search_tile"], delays=delays)
        jobs.append((wd, ctl, "\n\n".join(ch) + "\n\n"))
    return rd, jobs


def finish_tile_pass(root, k, arm, delays, res, t_wall):
    cfg = Q.CFG
    rd = root / f"it{k}"
    wds = sorted(p for p in rd.iterdir() if p.is_dir() and p.name.startswith("c"))
    n = Q.concat_hyps(wds, rd / "hyp" / f"{cfg['tile']}.hyp")
    tc = check_tcorr(wds, delays)
    ac = account(rd, f"it{k}")
    ok = tc["tcorr_mismatch"] == 0 and ac["problems"] == 0 and ac["arrivals_read"] == ac["arrivals_obs"] == 2223
    rec = dict(arm=arm, k=k, per_event_files=n, tcorr=tc, accounting=ac, gate_Q2=tc["tcorr_mismatch"] == 0,
               gate_Q3=ac["problems"] == 0 and ac["arrivals_read"] == ac["arrivals_obs"] == 2223,
               cpu_s=round(sum(r[3] for r in res), 1), wall_s=round(t_wall, 1), chunks=len(res),
               search=cfg["search_tile"], n_delays=len(delays), time=time.strftime("%FT%T%z"))
    Q.json_dump(rec, rd / "run.json")
    if not ok:
        raise SystemExit(f"{arm} it{k}: gate Q2/Q3 failed: {rec}")
    return rec


# ------------------------------------------------------------------------------------------------ it0
def cmd_it0(a):
    cfg = Q.CFG
    land, D = land_and_delays()
    allj, owner = [], {}
    nch = max(1, int(a.nproc) // len(a.arms))
    for arm in a.arms:
        root = Path(cfg["scr"]) / "arms" / arm
        if (root / "it0" / "run.json").exists():
            Q.log(f"{arm} it0 done before")
            continue
        if (root / "it0").exists():
            shutil.rmtree(root / "it0")
        rd, jobs = tile_pass(root, 0, D[arm], root / "base" / cfg["tile"] / "cascadia3d", nch)
        for j in jobs:
            owner[str(j[0])] = arm
        allj += jobs
    if not allj:
        return
    t0 = time.time()
    res = Q.run_jobs(allj, int(a.nproc))
    wall = time.time() - t0
    for arm in a.arms:
        r = [x for x in res if owner.get(x[0]) == arm]
        if not r:
            continue
        rec = finish_tile_pass(Path(cfg["scr"]) / "arms" / arm, 0, arm, D[arm], r, wall)
        cost_row("it0", arm, rec["cpu_s"], wall, chunks=len(r), parallel_arms=len(a.arms))


# ------------------------------------------------------------------------------------------------ halo
def halo_tiles():
    cfg = Q.CFG
    pst = json.loads((Path(cfg["prod_root"]) / "g0" / cfg["tile"] / "setup.json").read_text())
    if pst.get("tiles_partial"):
        raise SystemExit("production setup used a partial halo")
    return [t for t in pst["tiles_full"] if t != cfg["tile"]], pst


def halo_jobs(out_dir, delays, tiles):
    P = Path(Q.CFG["prod_root"])
    jobs = []
    for t in tiles:
        pd_ = P / "it0" / t
        obs = (P / "plan" / "obs" / f"{t}.obs")
        if Q.md5(obs) != Q.md5(pd_ / "events.obs"):
            raise SystemExit(f"{t}: production plan obs differs from it0 events.obs")
        tmpl = (pd_ / "nlloc.in").read_text()
        groot = next(l for l in tmpl.splitlines() if l.startswith("LOCFILES")).split()[3]
        wd = Path(out_dir) / t
        ctl = Q.make_control(tmpl, wd / "events.obs", groot, wd / "loc", search=None, delays=delays)
        jobs.append((wd, ctl, obs.read_text()))
    return jobs


def cmd_halocheck(a):
    """gate Q4 on the 2 halo tiles with the most events."""
    cfg = Q.CFG
    tiles, _ = halo_tiles()
    P = Path(cfg["prod_root"])
    nev = {t: len(Q.read_blocks(P / "plan" / "obs" / f"{t}.obs")) for t in tiles}
    pick = sorted(tiles, key=lambda t: (-nev[t], t))[:2]
    out = Path(cfg["scr"]) / "halocheck"
    if out.exists():
        shutil.rmtree(out)
    t0, c0 = time.time(), Q.cpu_now()
    res = Q.run_jobs(halo_jobs(out, {}, pick), int(a.nproc))
    rows = []
    for t in pick:
        mine = {e["ID"]: e for e in Q.pass_rows([out / t])}
        prod = {e["ID"]: e for e in Q.pass_rows([P / "it0" / t])}
        for i in sorted(set(mine) | set(prod)):
            m, p = mine.get(i), prod.get(i)
            same = bool(m and p and m["status"] == p["status"] and all(abs(m[k] - p[k]) < 1e-6 for k in ("x", "y", "z", "ot")))
            rows.append(dict(tile=t, ID=i, same=same))
    df = pd.DataFrame(rows)
    rec = dict(tiles=pick, events=len(df), identical=int(df.same.sum()), gate_Q4=bool(df.same.all()),
               cpu_s=round(Q.cpu_now() - c0, 1), time=time.strftime("%FT%T%z"))
    df.to_csv(out / "halocheck_PRIVATE.csv", index=False)
    Q.json_dump(rec, Path(cfg["out"]) / "checks" / "halocheck.json")
    cost_row("halocheck", "base", sum(r[3] for r in res), time.time() - t0)
    Q.log(rec)
    if not rec["gate_Q4"]:
        raise SystemExit(2)


# ------------------------------------------------------------------------------------------------ chain
def cmd_chain(a):
    cfg = Q.CFG
    arm = a.arm
    land, D = land_and_delays()
    delays = D[arm]
    root = Path(cfg["scr"]) / "arms" / arm
    rd = root / "it0"
    if not (rd / "run.json").exists():
        raise SystemExit(f"{arm}: it0 first")
    P = Path(cfg["prod_root"])
    tile = cfg["tile"]
    tiles, pst = halo_tiles()
    SC, SR, V = harness(int(a.nproc))
    t_all, c_all = time.time(), Q.cpu_now()
    # -- halo it0
    hrec = None
    if arm == "base":
        for t in tiles:
            ln = rd / "hyp" / f"{t}.hyp"
            if not ln.exists():
                ln.symlink_to(P / "it0" / "hyp" / f"{t}.hyp")
        hrec = dict(source="production v6.3 it0 hyps (links, as C0_Thalo)")
    else:
        hd = root / "halo"
        if not (hd / "run.json").exists():
            if hd.exists():
                shutil.rmtree(hd)
            t0 = time.time()
            res = Q.run_jobs(halo_jobs(hd, delays, tiles), int(a.nproc))
            for t in tiles:
                Q.concat_hyps([hd / t], rd / "hyp" / f"{t}.hyp")
            tc = check_tcorr([hd / t for t in tiles], delays)
            ac = account(hd, "halo_it0")
            hrec = dict(tiles=len(tiles), tcorr=tc, accounting=ac, gate_Q2=tc["tcorr_mismatch"] == 0,
                        gate_Q3=ac["problems"] == 0 and ac["arrivals_read"] == ac["arrivals_obs"],
                        cpu_s=round(sum(r[3] for r in res), 1), wall_s=round(time.time() - t0, 1),
                        time=time.strftime("%FT%T%z"))
            Q.json_dump(hrec, hd / "run.json")
            cost_row("halo_it0", arm, hrec["cpu_s"], hrec["wall_s"])
            if not (hrec["gate_Q2"] and hrec["gate_Q3"]):
                raise SystemExit(f"{arm} halo: gate Q2/Q3 failed: {hrec}")
        else:
            hrec = json.loads((hd / "run.json").read_text())
    # -- g0 (production Loc2ssst setup, Tcorr zeroed in the input copies, production run and check)
    gd = root / "g0"
    if not (gd / "summary.json").exists():
        c0 = Q.cpu_now()
        t0 = time.time()
        if gd.exists():
            shutil.rmtree(gd)
        tl = pd.read_csv(P / "plan" / "tiles.csv").set_index("tile")
        counts = {tile: {(r.phase, r.sta): int(r.n) for r in pd.read_parquet(root / "plan" / "stph_counts.parquet").itertuples()}}
        pc = pd.read_parquet(P / "plan" / "stph_counts.parquet")
        for t, g in pc[pc.tile.isin(tiles)].groupby("tile"):
            counts[t] = {(r.phase, r.sta): int(r.n) for r in g.itertuples()}
        pos = SR.located_ids(V, rd)
        located = {tile: list(pos)}
        for t in tiles:
            located[t] = sorted(SR.prod_located(rd / "hyp" / f"{t}.hyp"))
        tasks = V.lss_tile_setup(root, 0, tile, tl, counts, {tile: [tile]}, pos, located)
        setup = json.loads((gd / tile / "setup.json").read_text())
        if sorted(setup["tiles_full"]) != sorted(pst["tiles_full"]) or setup.get("tiles_partial"):
            raise SystemExit(f"{arm} g0: halo tiles differ from production's setup")
        zero = {}
        for f in sorted((gd / tile / "lsin").glob("*.hyp")):
            tmp = f.with_suffix(".zero")
            n = Q.zero_tcorr_copy(f, tmp)
            zero[f.name] = n
            if n:
                f.unlink()
                tmp.rename(f)
                V.tt_copy(f, gd / tile / "lsin_tt" / f.name)
            else:
                tmp.unlink()
        env = dict(os.environ, PATH="/usr/bin:/bin")
        rc = V.run_pool(tasks, "g0", int(a.nproc), ramp=0.05, env=env, ctrl=V.CTRL_LSS)
        name, ok, rec = V.lss_tile_check((str(gd / tile), list(rc.values())))
        summ = dict(arm=arm, char_dist_km=V.SCHEDULE[0], ok=ok, events_in=setup["events_in"],
                    arrivals_in=setup["arrivals_in"], production_events_in=pst["events_in"],
                    events_accepted=rec["events_accepted"], corrected_grids=rec["corrected_grids"],
                    kept_previous=rec["kept_previous"], negative_nodes=rec["negative_nodes"],
                    path_scaled_grids=rec.get("path_scaled_grids"), error_examples=rec["error_examples"],
                    tcorr_zeroed_lines=int(sum(zero.values())), tcorr_zeroed_files=int(sum(v > 0 for v in zero.values())),
                    gate_Q5=bool(ok and rec["negative_nodes"] == 0 and (arm != "base" or sum(zero.values()) == 0)),
                    loc2ssst_md5=Q.md5(V.LOC2SSST), cpu_s=round(Q.cpu_now() - c0, 1), wall_s=round(time.time() - t0, 1),
                    time=time.strftime("%FT%T%z"))
        Q.json_dump(summ, gd / "summary.json")
        cost_row("g0", arm, summ["cpu_s"], summ["wall_s"])
        if not summ["gate_Q5"]:
            raise SystemExit(f"{arm} g0: gate Q5 failed: {summ}")
    # -- it1 (tile, 200,000 nodes, g0 grids, LOCDELAY again)
    r1 = root / "it1"
    if not (r1 / "run.json").exists():
        if r1.exists():
            shutil.rmtree(r1)
        _, jobs = tile_pass(root, 1, delays, gd / tile / "cascadia3d", int(a.nproc))
        t0 = time.time()
        res = Q.run_jobs(jobs, int(a.nproc))
        rec = finish_tile_pass(root, 1, arm, delays, res, time.time() - t0)
        cost_row("it1", arm, rec["cpu_s"], rec["wall_s"], chunks=len(res))
    Q.log(f"{arm} chain done in {(time.time() - t_all) / 60:.1f} min")


# ------------------------------------------------------------------------------------------------ cost
def cmd_cost(a):
    cfg = Q.CFG
    f = Path(cfg["scr"]) / "cost_log.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
    df = pd.DataFrame(rows)
    sign = json.loads((Path(cfg["out"]) / "sign_test.json").read_text())["cpu_s"]
    used = (df.cpu_s.sum() if len(df) else 0.0) + sign
    out = dict(sign_test_cpu_s=sign, steps=rows, used_core_h=round(used / 3600, 3), cap_core_h=cfg["cap_core_h"],
               time=time.strftime("%FT%T%z"))
    if len(df):
        it0 = df[df.step == "it0"].cpu_s
        r_it0 = float(it0.mean()) if len(it0) else 700.0
        halo = df[df.step == "halo_it0"].cpu_s
        r_halo = float(halo.mean()) if len(halo) else 530.0
        g0 = df[df.step == "g0"].cpu_s
        r_g0 = float(g0.mean()) if len(g0) else 160.0
        it1 = df[df.step == "it1"].cpu_s
        r_it1 = float(it1.mean()) if len(it1) else r_it0
        done = {(r["step"], r["arm"]) for r in rows}
        rem = 0.0
        for arm in ARMS:
            if ("it0", arm) not in done:
                rem += r_it0
        for arm in ["base", "N", "M3", "R1"]:
            if arm != "base" and ("halo_it0", arm) not in done:
                rem += r_halo
            if ("g0", arm) not in done:
                rem += r_g0
            if ("it1", arm) not in done:
                rem += r_it1
        chain = r_halo + r_g0 + r_it1
        out.update(rates_cpu_s=dict(it0=round(r_it0, 1), halo_it0=round(r_halo, 1), g0=round(r_g0, 1), it1=round(r_it1, 1),
                                    chain=round(chain, 1)),
                   projected_core_set_core_h=round((used + rem) / 3600, 3),
                   projected_with_next_optional_chain_core_h=round((used + rem + chain) / 3600, 3))
    Q.json_dump(out, Path(cfg["out"]) / "cost.json")
    print(json.dumps({k: v for k, v in out.items() if k != "steps"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--nproc", type=int, default=16)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    p = sub.add_parser("it0")
    p.add_argument("arms", nargs="+", choices=ARMS)
    sub.add_parser("halocheck")
    p = sub.add_parser("chain")
    p.add_argument("arm", choices=ARMS)
    sub.add_parser("cost")
    a = ap.parse_args()
    cfg = Q.load_config(a.config)
    if a.nproc > cfg["max_procs"]:
        raise SystemExit(f"--nproc {a.nproc} > {cfg['max_procs']}")
    {"prep": cmd_prep, "it0": cmd_it0, "halocheck": cmd_halocheck, "chain": cmd_chain, "cost": cmd_cost}[a.cmd](a)


if __name__ == "__main__":
    main()
