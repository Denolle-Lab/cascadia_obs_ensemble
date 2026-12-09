"""F2a stage 2 (plan EL-149): NonLinLoc arms on tile t10_45 with the production code. DRAFT/TEST RUN. PRIVATE outputs
in SCR/arms/<ARM> (never git).

  python sl2_run.py ARM --picks all|corrected --grids prod|hung|gap [--chain] [--halo] [--setup-only]

  C0      : --picks all       --grids prod   (phase 2a)      C0_Thalo: C0 + --chain --halo (reproduction control)
  C1      : --picks corrected --grids prod   (phase 2a)
  H1      : --picks all       --grids hung   (phase 2b, "mixed operators")
  H2      : --picks corrected --grids hung   (phase 2b)
  G2      : --picks corrected --grids gap    (phase 2b)
  C0_jack : --picks jack      --grids prod   (depth reliability: C0 it0 without each event's nearest station)

  python sl2_run.py H1 --picks all --grids hung --plumbing   # one event, it0 control, output marked plumbing (not scored)

Every arm root mirrors the production layout (plan/, base/t10_45, it0, g0, it1, g1, it2) and is run by the production
functions b4_v6_reloc.cmd_nll (NLLoc control from the production writer and template) and, for the term chain, the
production Loc2ssst setup and checks (lss_tile_setup, lss_tile_check, D-B128 path scaling), CharDist 9999 then 16 km.
Tile-only chain: the Loc2ssst input is the arm's own tile. --halo (C0 only): the production halo hyps of v6.3 it<k>
(tiles listed in production g<k>/t10_45/setup.json) are linked beside the tile's own, as production did.
Corrected grids (phase 2b only): the 0.25 km node grids of the 11 corrected stations replace the production base links;
the Loc2ssst output grid of those station-phases keeps their 0.25 km nodes (a second LSOUTGRID group); md5 checked
against the F2a info.json before any read. The script refuses --grids hung/gap unless SL2_PHASE2B_CONFIRMED names the
study lead's confirmation that both VF2a verifiers passed (EL-148), except with --setup-only or --plumbing.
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

from sl2_common import (CORRECTED, FLOOR, NPROC, PROD, PROD_ROOT, SCR, TILE, check_corrected, corrected_dir, json_dump,
                        log, md5)


def setup_env():
    r6 = SCR / "r6"
    (r6 / "control").mkdir(parents=True, exist_ok=True)
    for f in ("nproc", "nproc_lss"):
        (r6 / "control" / f).write_text(f"{NPROC}\n")
    os.environ.update(V6_ROOT=str(r6), VERSION="0.5.2", TIME="time_v6_v0.5.2", V6_FINE=str(PROD / "time_v6_v0.5.2"),
                      V6_WIDE=str(PROD / "wide_time_v6_v0.5.2"), V6_GRID_MD5=str(PROD / "grids_time_v6_v0.5.2.md5"),
                      V6_OBS=str(PROD / "obs_tiles_v6"), V6_SCHEDULE="9999,16", V6_MEM_MIN_GB="42",
                      V6_DISK_MIN_GB="500", V6_LSS_SCALE="1", NPROC_NLL=str(NPROC),
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def production_module():
    setup_env()
    import b4_v6_reloc as V
    from concurrent.futures import ProcessPoolExecutor as _PPE
    V.ProcessPoolExecutor = lambda n=None: _PPE(min(n or 2, 2))     # production checks use 16 workers: cap at 2
    acc = V.RN.account
    V.RN.account = lambda rd, kind, n: acc(rd, kind, 2)
    if V.FLOOR != FLOOR:
        raise SystemExit(f"floor {V.FLOOR} differs from the production floor {FLOOR}")
    if V.SCHEDULE != (9999.0, 16.0):
        raise SystemExit(f"schedule {V.SCHEDULE}")
    return V


# ---------------------------------------------------------------------------------------------------------- plan
def nearest_station_drop():
    """jackknife (RULES section 6): for each event, the station (all its phases) nearest to its C0 it0 epicentre among
    the stations it has arrivals at (NLLoc's own epicentral distance column of the C0 it0 hyp, as N1a cmd_jack)."""
    from n1a_common import parse_event_hyp
    drop = {}
    for f in sorted((SCR / "arms" / "C0" / "it0" / TILE).glob("loc.*_v4_*.grid0.loc.hyp")):
        e, a = parse_event_hyp(f)
        if "ID" in e and a:
            drop[e["ID"]] = min(a, key=lambda x: x["dist"])["sta"]
    return drop


def build_plan(root, picks, V):
    P = root / "plan"
    if (P / "plan.json").exists():
        return json.loads((P / "plan.json").read_text())
    (P / "obs").mkdir(parents=True, exist_ok=True)
    blocks = V.read_blocks(PROD_ROOT / "plan" / "obs" / f"{TILE}.obs")
    keep = set(CORRECTED)
    drop = nearest_station_drop() if picks == "jack" else {}
    out, rows, nopick = [], [], []
    for b in blocks:
        lines = b.split("\n")
        eid = int(lines[0].split()[1].split("_")[1])
        arr = [l for l in lines[1:] if l.strip()]
        if picks == "all":
            kept = arr
        elif picks == "jack":
            kept = [l for l in arr if l.split()[0] != drop.get(eid)]
        else:
            kept = [l for l in arr if l.split()[0] in keep]
        rows.append(dict(ID=eid, n_given_all=len(arr), n_given=len(kept), dropped_station=drop.get(eid),
                         n_P=sum(l.split()[4] == "P" for l in kept), n_S=sum(l.split()[4] == "S" for l in kept)))
        if kept:
            out.append("\n".join([lines[0]] + kept))
        else:
            nopick.append(eid)               # an empty observation block is not given to NLLoc: NO_ROW, reason recorded
    (P / "obs" / f"{TILE}.obs").write_text("\n\n".join(out) + "\n\n")
    ev = pd.DataFrame(rows)
    ev.to_csv(P / "pickset.csv", index=False)
    used = json.loads((PROD_ROOT / "base" / TILE / "base.json").read_text())
    sp = {}
    evrows = []
    for b in out:
        eid, arr = V.RN.block_arrivals(b)
        for ph, sta in arr:
            sp[(ph, sta)] = sp.get((ph, sta), 0) + 1
        nf = sum(used.get(f"{ph}.{sta}") == "fine" for ph, sta in arr)
        evrows.append((eid, TILE, TILE, len(arr), nf, len(arr) - nf))
    pd.DataFrame([(TILE, ph, s, n) for (ph, s), n in sorted(sp.items())], columns=["tile", "phase", "sta", "n"]) \
        .to_parquet(P / "stph_counts.parquet", index=False)
    pd.DataFrame(evrows, columns=["ID", "tile", "job", "n_obs", "n_fine_base", "n_wide_base"]) \
        .to_parquet(P / "events.parquet", index=False)
    pt = pd.read_csv(PROD_ROOT / "plan" / "tiles.csv").set_index("tile")
    pt.loc[[TILE]].reset_index().to_csv(P / "tiles.csv", index=False)
    (P / "jobs.json").write_text(json.dumps({TILE: dict(tile=TILE, n=len(out))}, indent=0))
    t = pt.loc[TILE]
    nb = int(int(t.nx) * int(t.ny) * V.RN.NZ * 4 * 2 * len(sp)) * (17 if picks != "all" else 1)
    info = dict(tile=TILE, picks=picks, events_in_tile=len(blocks), events_given=len(out), events_no_pick=nopick,
                arrivals_given=int(ev.n_given.sum()), arrivals_all=int(ev.n_given_all.sum()),
                events_lt5_picks=int((ev.n_given < 5).sum()), corrected_grid_bytes_per_pass=nb,
                obs_source=str(PROD_ROOT / "plan" / "obs" / f"{TILE}.obs"),
                obs_source_md5=md5(PROD_ROOT / "plan" / "obs" / f"{TILE}.obs"), obs_md5=md5(P / "obs" / f"{TILE}.obs"),
                utc=time.strftime("%FT%T%z"))
    json_dump(info, P / "plan.json")
    return info


def build_base(root, grids):
    """base/t10_45: link to the production tile base (prod) or a folder of links with the corrected 0.25 km grids at
    the 11 stations (hung, gap)."""
    b = root / "base" / TILE
    b.parent.mkdir(parents=True, exist_ok=True)
    src = PROD_ROOT / "base" / TILE
    if grids == "prod":
        if not b.is_symlink():
            b.symlink_to(src)
        return dict(grids="prod", base=str(src))
    if b.exists():
        return json.loads((root / "base_corrected.json").read_text())
    rows = check_corrected(grids, verify_md5=True)
    bad = [r for r in rows if not (r["geom_ok"] and r["station_name_ok"] and r["md5_ok"] and r["bytes_ok"])]
    if bad:
        raise SystemExit(f"corrected grids fail the header/md5 check: {bad[:2]}")
    b.mkdir(parents=True)
    n_prod = 0
    for f in sorted(src.glob("cascadia3d.*.time.*")):
        sta = f.name.split(".", 2)[2].rsplit(".time.", 1)[0]
        if sta in CORRECTED:
            continue
        (b / f.name).symlink_to(os.path.realpath(f))
        n_prod += 1
    for sta in CORRECTED:
        for ph in ("P", "S"):
            for ext in ("hdr", "buf"):
                f = corrected_dir(sta, grids) / f"cascadia3d.{ph}.{sta}.time.{ext}"
                (b / f.name).symlink_to(f)
    used = json.loads((src / "base.json").read_text())
    for sta in CORRECTED:
        for ph in ("P", "S"):
            used[f"{ph}.{sta}"] = f"corrected_{grids}_0.25km"
    (b / "base.json").write_text(json.dumps(used, indent=0))
    rec = dict(grids=grids, production_links=n_prod, corrected=rows, utc=time.strftime("%FT%T%z"))
    json_dump(rec, root / "base_corrected.json")
    return rec


# ---------------------------------------------------------------------------------------------------------- Loc2ssst
def located_ids(V, rd):
    s = V.pass_summary(rd)
    return {int(r.ID): (r.x, r.y) for r in s.itertuples() if r.status == "LOCATED"}


def prod_located(hyp):
    """{ID} of LOCATED events in a production concatenated tile hyp file."""
    out = set()
    eid, st = None, None
    for line in open(hyp, errors="replace"):
        if line.startswith("NLLOC "):
            st = line.split('"')[3]
        elif line.startswith("PUBLIC_ID"):
            eid = int(line.split()[1].split("_")[1])
        elif line.startswith("END_NLLOC"):
            if st == "LOCATED" and eid is not None:
                out.add(eid)
            eid, st = None, None
    return out


def corrected_split_setup(V, root, k, tasks, grids):
    """phase 2b: give the corrected station-phases their own Loc2ssst instances whose LSOUTGRID keeps the input's
    0.25 km nodes (the only spacing that passes G6); the production station-phases keep the production LSOUTGRID."""
    d_out = root / f"g{k}" / TILE
    rec = json.loads((d_out / "setup.json").read_text())
    work = d_out / "work"
    t0 = (work / "ssst_0.in").read_text()
    head = [l for l in t0.splitlines() if not l.startswith("LSSTATIONS")]
    prod_sets = [[s for s in st if s not in CORRECTED] for st in rec["station_sets"]]
    prod_sets = [s for s in prod_sets if s]
    corr = [s for st in rec["station_sets"] for s in st if s in CORRECTED]
    for f in list(work.glob("ssst_*.in")):
        f.unlink()
    lso = next(l for l in head if l.startswith("LSOUTGRID"))
    x0, y0 = float(lso.split()[4]), float(lso.split()[5])
    nx, ny = int(lso.split()[1]), int(lso.split()[2])
    lso_c = (f"LSOUTGRID {(nx - 1) * 4 + 1} {(ny - 1) * 4 + 1} {(V.RN.NZ - 1) * 4 + 1} {x0:.1f} {y0:.1f} "
             f"{V.RN.Z0:.1f} 0.25 0.25 0.25 TIME FLOAT")
    groups = [(st, lso) for st in prod_sets] + ([(corr, lso_c)] if corr else [])
    new_tasks, sets = [], []
    for i, (st, lsl) in enumerate(groups):
        body = "\n".join(l if not l.startswith("LSOUTGRID") else lsl for l in head)
        for tag, b2 in (("", body), ("tt_", body.replace(f"LSOUT {d_out}/cascadia3d", f"LSOUT {d_out}/tt/cascadia3d")
                                     .replace(f"LSLOCFILES {d_out}/lsin/*.hyp", f"LSLOCFILES {d_out}/lsin_tt/*.hyp"))):
            (work / f"ssst_{tag}{i}.in").write_text(b2 + "\nLSSTATIONS =" + "=".join(st) + "=\n")
            new_tasks.append((f"{TILE}#{tag or ''}{i}", ["/usr/bin/time", "-f", "maxrss_kb %M", "-o",
                                                          f"ssst_{tag}{i}.time", V.LOC2SSST, f"ssst_{tag}{i}.in"],
                              work, work / f"ssst_{tag}{i}.log", 2.0 if lsl is lso_c else 0.5))
        sets.append(st)
    rec["station_sets"] = sets
    rec["lsoutgrid_corrected"] = lso_c if corr else None
    rec["corrected_station_phases_own_instance"] = corr
    (d_out / "setup.json").write_text(json.dumps(rec, indent=0))
    return new_tasks


def run_lss(V, root, k, halo=False, grids="prod", setup_only=False):
    gd = root / f"g{k}"
    if (gd / "summary.json").exists():
        log(f"{gd} done")
        return
    tiles, jobs = V.load_plan(root)
    jobs_by_tile = {TILE: [TILE]}
    rd = root / f"it{k}"
    pos = located_ids(V, rd)
    located = {TILE: list(pos)}
    counts = {TILE: {(r.phase, r.sta): int(r.n) for r in pd.read_parquet(root / "plan" / "stph_counts.parquet").itertuples()}}
    tl = tiles
    halo_rec = None
    if halo:
        pst = json.loads((PROD_ROOT / f"g{k}" / TILE / "setup.json").read_text())
        want = [t for t in pst["tiles_full"] if t != TILE] + list(pst.get("tiles_partial", {}))
        if pst.get("tiles_partial"):
            raise SystemExit("production setup used a partial halo: not reproduced here")
        tl = pd.read_csv(PROD_ROOT / "plan" / "tiles.csv").set_index("tile")
        pc = pd.read_parquet(PROD_ROOT / "plan" / "stph_counts.parquet")
        for t, g in pc[pc.tile.isin(want)].groupby("tile"):
            counts[t] = {(r.phase, r.sta): int(r.n) for r in g.itertuples()}
        for t in want:
            ln = rd / "hyp" / f"{t}.hyp"
            if not ln.is_symlink():
                ln.symlink_to(PROD_ROOT / f"it{k}" / "hyp" / f"{t}.hyp")
            located[t] = sorted(prod_located(ln))
        halo_rec = dict(production_setup=str(PROD_ROOT / f"g{k}" / TILE / "setup.json"), halo_tiles=want,
                        production_events_in=pst.get("events_in"), production_arrivals_in=pst.get("arrivals_in"))
    tasks = V.lss_tile_setup(root, k, TILE, tl, counts, jobs_by_tile, pos, located)
    if grids != "prod":
        tasks = corrected_split_setup(V, root, k, tasks, grids)
    if halo_rec:
        rec = json.loads((gd / TILE / "setup.json").read_text())
        halo_rec.update(events_in=rec["events_in"], arrivals_in=rec["arrivals_in"], tiles_full=rec["tiles_full"])
        json_dump(halo_rec, gd / "halo.json")
    if setup_only:
        log(f"g{k}: setup only ({len(tasks)} Loc2ssst instances written, not run)")
        return
    env = dict(os.environ, PATH="/usr/bin:/bin")
    t0 = time.time()
    rc = V.run_pool(tasks, f"g{k}", NPROC, ramp=0.05, env=env, ctrl=V.CTRL_LSS)
    name, ok, rec = V.lss_tile_check((str(gd / TILE), list(rc.values())))
    if not ok:
        raise SystemExit(f"g{k}: Loc2ssst failed: {rec['error_examples']}")
    summ = dict(char_dist_km=V.SCHEDULE[k], tiles=1, events_accepted_sum=rec["events_accepted"],
                corrected_grids=rec["corrected_grids"], kept_previous=rec["kept_previous"],
                negative_nodes=rec["negative_nodes"], path_scaled_grids=rec.get("path_scaled_grids"),
                neg_nodes_loc2ssst_unscaled=rec.get("neg_nodes_loc2ssst"), t_min=rec["t_min"], halo=halo,
                wall_min=round((time.time() - t0) / 60, 2), loc2ssst_md5=md5(V.LOC2SSST), utc=time.strftime("%FT%T%z"))
    json_dump(summ, gd / "summary.json")
    log(f"g{k}: {summ}")


# ---------------------------------------------------------------------------------------------------------- plumbing
def plumbing(a):
    """NLLoc plumbing check on the corrected grids (allowed before phase 2b, brief step 6): the arm's base (md5-checked
    0.25 km grids at the 11 stations), the production it0 control, ONE event that has P and S picks at corrected
    stations. Writes SCR/plumbing/<ARM>/ and a PLUMBING_NOT_SCORED marker; nothing here is read by sl2_score.py."""
    import subprocess
    V = production_module()
    root = SCR / "plumbing" / a.arm
    root.mkdir(parents=True, exist_ok=True)
    (root / "PLUMBING_NOT_SCORED").write_text("plumbing check of the corrected grids: not a location, never scored\n")
    info = build_plan(root, a.picks, V)
    rec = build_base(root, a.grids)
    blocks = V.read_blocks(root / "plan" / "obs" / f"{TILE}.obs")

    def ncorr(b):
        ph = [(l.split()[0], l.split()[4]) for l in b.split("\n")[1:] if l.strip()]
        return (len({s for s, p in ph if s in CORRECTED and p == "P"}), len({s for s, p in ph if s in CORRECTED and p == "S"}))
    one = max(blocks, key=lambda b: (min(ncorr(b)), sum(ncorr(b))))
    wd = root / "it0" / TILE
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "events.obs").write_text(one + "\n\n")
    tiles, jobs = V.load_plan(root)
    t = tiles.loc[TILE]
    ctl = V.RN.control((float(t.x0), float(t.y0), int(t.nx), int(t.ny)), wd / "events.obs", wd / "loc", None,
                       V.make_opt((V.grid_root(root, 0, TILE),), V.template_text(octree=False)))
    (wd / "nlloc.in").write_text(ctl)
    r = subprocess.run(["nice", "-n", "15", str(V.NLL), "nlloc.in"], cwd=wd, capture_output=True, text=True)
    (wd / "nlloc.log").write_text(r.stdout + r.stderr)
    out = r.stdout + r.stderr
    hyps = sorted(wd.glob("loc.*_v4_*.grid0.loc.hyp"))
    from n1a_common import parse_event_hyp
    ev, arr = parse_event_hyp(hyps[0]) if hyps else ({}, [])
    corr_arr = [x for x in arr if x["sta"] in CORRECTED]
    opened = sorted({l.split("/")[-1].strip() for l in out.splitlines() if "cascadia3d" in l and l.strip().endswith(".time")
                     and any(s in l for s in CORRECTED)})
    res = dict(label="PLUMBING (not scored, not a result)", arm=a.arm, grids=a.grids, picks=a.picks, rc=r.returncode,
               event_obs_header=one.split("\n")[0], corrected_picks=dict(zip(("P_stations", "S_stations"), ncorr(one))),
               status=ev.get("status"), nphs=ev.get("nphs"), arrivals=len(arr),
               corrected_arrivals=[dict(sta=x["sta"], phase=x["phase"], ttpred=x["ttpred"], w=x["w"]) for x in corr_arr],
               corrected_ttpred_finite=all(np.isfinite(x["ttpred"]) and x["ttpred"] > 0 for x in corr_arr),
               nlloc_log_mentions_corrected_grids=opened[:30],
               base_corrected_md5_ok=all(r_["md5_ok"] for r_ in rec["corrected"]) if "corrected" in rec else None,
               plan=info, nlloc_md5=md5(V.NLL), utc=time.strftime("%FT%T%z"))
    json_dump(res, root / "plumbing.json")
    log(f"plumbing {a.arm}: rc {r.returncode}, status {ev.get('status')}, {len(corr_arr)} corrected-station arrivals")
    return res


# ---------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arm")
    ap.add_argument("--picks", choices=["all", "corrected", "jack"], required=True)
    ap.add_argument("--grids", choices=["prod", "hung", "gap"], required=True)
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--halo", action="store_true")
    ap.add_argument("--setup-only", action="store_true", help="write plan, base and it0 controls only (no NLLoc run)")
    ap.add_argument("--from-it0", help="link it0 of another arm root (same picks and grids) instead of rerunning it")
    ap.add_argument("--plumbing", action="store_true",
                    help="one event, it0 control, in SCR/plumbing/<ARM>; output marked plumbing and never scored")
    a = ap.parse_args()
    if a.plumbing:
        return plumbing(a)
    if a.grids != "prod" and not a.setup_only and not os.environ.get("SL2_PHASE2B_CONFIRMED"):
        raise SystemExit("phase 2b (corrected grids) waits for the study lead's confirmation that both VF2a verifiers "
                         "passed (EL-148): set SL2_PHASE2B_CONFIRMED to that confirmation's reference")
    if a.picks == "jack" and (a.grids != "prod" or a.chain):
        raise SystemExit("--picks jack: C0 it0 jackknife only (production grids, no chain)")
    if a.halo and not (a.grids == "prod" and a.picks == "all"):
        raise SystemExit("--halo is the C0 reproduction control only")
    V = production_module()
    root = SCR / "arms" / a.arm
    root.mkdir(parents=True, exist_ok=True)
    info = build_plan(root, a.picks, V)
    build_base(root, a.grids)
    json_dump(dict(arm=a.arm, picks=a.picks, grids=a.grids, chain=a.chain, halo=a.halo,
                   phase2b_confirmation=os.environ.get("SL2_PHASE2B_CONFIRMED"), argv=sys.argv,
                   utc=time.strftime("%FT%T%z")), root / "arm.json")
    if a.setup_only:
        tiles, jobs = V.load_plan(root)
        t = tiles.loc[TILE]
        ctl = V.RN.control((float(t.x0), float(t.y0), int(t.nx), int(t.ny)), root / "it0" / TILE / "events.obs",
                           root / "it0" / TILE / "loc", None,
                           V.make_opt((V.grid_root(root, 0, TILE),), V.template_text(octree=False)))
        (root / "setup_only_it0_nlloc.in").write_text(ctl)
        log(f"{a.arm}: setup only; plan {info}")
        return
    if a.from_it0:
        src = Path(a.from_it0)
        dst = root / "it0"
        if not dst.exists():
            if json.loads((src.parent / "arm.json").read_text())["picks"] != a.picks:
                raise SystemExit("--from-it0: pick sets differ")
            shutil.copytree(src, dst, symlinks=True)
    V.cmd_nll(argparse.Namespace(root=str(root), k=0, nproc=NPROC))
    if a.chain:
        for k in (0, 1):
            run_lss(V, root, k, halo=a.halo, grids=a.grids)
            V.cmd_nll(argparse.Namespace(root=str(root), k=k + 1, nproc=NPROC))
    log(f"{a.arm}: done")


if __name__ == "__main__":
    main()
