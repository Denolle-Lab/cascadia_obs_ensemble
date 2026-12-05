"""Catalog v6.2, proposed D-B139: station-jackknife depth flag (notes/v62_model.md, workflow/12_cascade_driven).

For every event located in the final NLL-SSST pass it<N> of a b4_v6_reloc.py run, relocate it once without its
nearest station, in the same pass's grids (the SSST corrected grids g<N-1>), the same tile box and the same NLLoc
control (b4_v6_reloc.cmd_nll; no oct-tree files). Then

    dz_jk = | z_true(without the nearest station) - z_true(it<N>) |
    depth_jackknife = "stable"      if dz_jk <= max(DZ_MIN_KM, K_SIG * sig_z)
                      "unstable"    otherwise
                      "not_tested"  (reason in jackknife_reason) if the event was not LOCATED in it<N>, or has fewer
                                    than MIN_PHASES arrivals left, or the jackknife location is not LOCATED

* Nearest station: the station of smallest epicentral distance (SDist of the it<N> phase lines) among the phases
  that carry weight in it<N> (Weight > 0); all its arrivals (P and S) are removed from the event's obs block.
* z_true: NonLinLoc's flattened z' undone (b4_catalog.unflatten), as the catalog does.
* sig_z: sqrt(CovZZ) of the it<N> location (the same location dz_jk is measured from); for events the coherence stage
  moved, the catalog depth is the coherence depth, but the test is on the SSST pass both locations share.
* Events whose catalog row comes from the deep or edge pass (static terms, wider box) are rejected or deep in it<N>:
  "not_tested". The flag never moves or drops an event.

Environment: as b4_v6_reloc.py (V6_ROOT, V6_FINE, V6_WIDE, V6_OBS, V6_GRID_MD5, V6_SCHEDULE); outputs under OUT.
  python b4_v62_jackknife.py plan ROOT OUT      # nearest stations, reduced obs per job
  python b4_v62_jackknife.py nll ROOT OUT [--nproc N]   # NLLoc (control file OUT/control/nproc)
  python b4_v62_jackknife.py flag ROOT OUT      # OUT/jackknife_flags.csv (+ manifest)
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "08_relocation"))
import a2_run_nlloc as RN  # noqa: E402
import b4_v6_reloc as RL  # noqa: E402
from manifest import load_params, write_manifest  # noqa: E402

RE_KM = 6371.0
P = load_params()["v62_jackknife"]
DZ_MIN_KM, K_SIG, MIN_PHASES = float(P["dz_min_km"]), float(P["k_sig"]), int(P["min_phases"])


def unflatten(z):
    return RE_KM * (1 - np.exp(-np.asarray(z, float) / RE_KM))


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def scan_hyp(path):
    """Per event of an NLLoc .hyp file: ID, status, x, y, z, CovZZ, nearest weighted station and its distance."""
    out, cur, inph = [], None, False
    for line in open(path, errors="replace"):
        if line.startswith("NLLOC "):
            q = re.findall(r'"([^"]*)"', line)
            cur = dict(status=q[1], near=None, near_km=np.inf, n_w=0)
            inph = False
        elif cur is None:
            continue
        elif line.startswith("PUBLIC_ID"):
            cur["ID"] = int(line.split()[1].split("_")[1])
        elif line.startswith("HYPOCENTER"):
            t = line.split()
            cur.update(x=float(t[t.index("x") + 1]), y=float(t[t.index("y") + 1]), z=float(t[t.index("z") + 1]))
        elif line.startswith("STATISTICS"):
            t = line.split()
            cur["covzz"] = float(t[t.index("ZZ") + 1])
        elif line.startswith("PHASE ID"):
            inph = True
        elif line.startswith("END_PHASE"):
            inph = False
        elif line.startswith("END_NLLOC"):
            out.append(cur)
            cur, inph = None, False
        elif inph and ">" in line:
            t = line.split()
            i = t.index(">")
            w, sd = float(t[i + 3]), float(t[i + 7])
            if w > 0:
                cur["n_w"] += 1
                if sd < cur["near_km"]:
                    cur["near"], cur["near_km"] = t[0], sd
    return out


def final_pass(root):
    k = RL.NPASS
    rd = root / f"it{k}"
    if not (rd / "run.json").exists():
        raise SystemExit(f"{rd}: final SSST pass not finished")
    return k, rd


def cmd_plan(a):
    root, out = Path(a.root), Path(a.out)
    k, rd = final_pass(root)
    if (out / "plan.json").exists():
        log(f"{out}/plan.json exists")
        return
    tiles, jobs = RL.load_plan(root)
    PD = RL.plan_dir(root)
    rows = []
    for f in sorted((rd / "hyp").glob("*.hyp")):
        rows += scan_hyp(f)
    ref = pd.DataFrame(rows).drop_duplicates("ID").set_index("ID")
    (out / "obs").mkdir(parents=True, exist_ok=True)
    recs, njob = [], {}
    for name, j in jobs.items():
        blocks = RL.read_blocks(PD / "obs" / f"{name}.obs")
        keep = []
        for b in blocks:
            eid, arr = RN.block_arrivals(b)
            r = ref.loc[eid] if eid in ref.index else None
            rec = dict(ID=eid, job=name, tile=j["tile"], n_obs=len(arr))
            if r is None or r.status != "LOCATED" or r.near is None:
                rec.update(reason="not located in the final SSST pass" if r is None or r.status != "LOCATED"
                           else "no weighted phase")
                recs.append(rec)
                continue
            lines = [l for l in b.strip("\n").split("\n") if l.strip()]
            kept = [lines[0]] + [l for l in lines[1:] if l.split()[0] != r.near]
            rec.update(near=r.near, near_km=r.near_km, n_dropped=len(lines) - len(kept), n_left=len(kept) - 1,
                       z_ref=r.z, covzz_ref=r.covzz)
            if len(kept) - 1 < MIN_PHASES:
                rec["reason"] = f"fewer than {MIN_PHASES} arrivals without the nearest station"
            else:
                rec["reason"] = ""
                keep.append("\n".join(kept))
            recs.append(rec)
        if keep:
            (out / "obs" / f"{name}.obs").write_text("\n\n".join(keep) + "\n\n")
            njob[name] = dict(tile=j["tile"], n=len(keep))
    ev = pd.DataFrame(recs)
    ev.to_parquet(out / "events.parquet", index=False)
    (out / "jobs.json").write_text(json.dumps(njob, indent=0))
    meta = dict(root=str(root), final_pass=f"it{k}", grids=f"g{k - 1}", events=len(ev),
                to_relocate=int(ev.reason.eq("").sum()), reasons=ev.reason.value_counts().to_dict(),
                dz_min_km=DZ_MIN_KM, k_sig=K_SIG, min_phases=MIN_PHASES, utc=time.strftime("%FT%T%z"))
    (out / "plan.json").write_text(json.dumps(meta, indent=1))
    log(f"jackknife plan: {meta}")


def cmd_nll(a):
    root, out = Path(a.root), Path(a.out)
    k, _ = final_pass(root)
    rd = out / "jk"
    if (rd / "run.json").exists():
        log(f"{rd} done")
        return
    tiles, _ = RL.load_plan(root)
    jobs = json.loads((out / "jobs.json").read_text())
    tmpl = RL.template_text(octree=False)
    rd.mkdir(parents=True, exist_ok=True)
    tasks = []
    for name, j in jobs.items():
        t = tiles.loc[j["tile"]]
        box = (float(t.x0), float(t.y0), int(t.nx), int(t.ny))
        wd = rd / name
        ctl = RN.control(box, wd / "events.obs", wd / "loc", None, RL.make_opt((RL.grid_root(root, k, j["tile"]),), tmpl))
        if (wd / "done").exists() and (wd / "nlloc.in").exists() and (wd / "nlloc.in").read_text() == ctl:
            continue
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True)
        shutil.copyfile(out / "obs" / f"{name}.obs", wd / "events.obs")
        (wd / "nlloc.in").write_text(ctl)
        tasks.append((name, [RL.NLL, "nlloc.in"], wd, wd / "nlloc.log"))

    def done(name, r):
        if r == 0:
            (rd / name / "done").write_text("")
    tasks.sort(key=lambda x: -jobs[x[0]]["n"])
    ctrl = out / "control" / "nproc"
    ctrl.parent.mkdir(exist_ok=True)
    if not ctrl.exists():
        ctrl.write_text(f"{a.nproc}\n")
    t0 = time.time()
    log(f"jackknife: {len(tasks)} NLLoc jobs ({len(jobs) - len(tasks)} done before)")
    rc = RL.run_pool(tasks, "jk", a.nproc, ramp=0.05, on_done=done, ctrl=ctrl)
    bad = sorted(n for n, r in rc.items() if r != 0)
    if bad:
        raise SystemExit(f"jackknife: {len(bad)} NLLoc jobs failed, e.g. {bad[:5]}")
    nprob = RN.account(rd, "main", 32)
    if nprob:
        raise SystemExit(f"jackknife: {nprob} undocumented arrival drops ({rd}/arrival_problems.csv)")
    (rd / "run.json").write_text(json.dumps(dict(jobs=len(jobs), jobs_run=len(tasks), grids=f"g{k - 1}",
                                                 wall_min=round((time.time() - t0) / 60, 1),
                                                 grid_manifest_md5=RL.grid_manifest_md5(), nll_md5=RL.md5(RL.NLL),
                                                 template_md5=RL.md5_text(tmpl), utc=time.strftime("%FT%T%z")), indent=1))


def cmd_flag(a):
    root, out = Path(a.root), Path(a.out)
    ev = pd.read_parquet(out / "events.parquet")
    rows = []
    for f in sorted((out / "jk").glob("*/loc.*_v4_*.grid0.loc.hyp")):
        rows += scan_hyp(f)
    jk = pd.DataFrame(rows).drop_duplicates("ID").set_index("ID") if rows else pd.DataFrame(columns=["status", "z"])
    ev = ev.set_index("ID")
    ev["jk_status"] = jk.status.reindex(ev.index)
    ev["z_jk"] = jk.z.reindex(ev.index)
    ev["depth_ref_km"] = unflatten(ev.z_ref)
    ev["depth_jk_km"] = unflatten(ev.z_jk)
    ev["sig_z_ref_km"] = np.sqrt(ev.covzz_ref)
    ev["dz_jk_km"] = ev.depth_jk_km - ev.depth_ref_km
    ev["dz_jk_limit_km"] = np.maximum(DZ_MIN_KM, K_SIG * ev.sig_z_ref_km)
    tested = ev.reason.eq("") & ev.jk_status.eq("LOCATED")
    ev.loc[ev.reason.eq("") & ~ev.jk_status.eq("LOCATED"), "reason"] = "not located without the nearest station"
    ev["depth_jackknife"] = np.where(~tested, "not_tested",
                                     np.where(ev.dz_jk_km.abs() <= ev.dz_jk_limit_km, "stable", "unstable"))
    ev = ev.rename(columns={"reason": "jackknife_reason", "near": "jackknife_station", "near_km": "jackknife_station_km"})
    cols = ["depth_jackknife", "jackknife_reason", "jackknife_station", "jackknife_station_km", "n_obs", "n_dropped",
            "n_left", "depth_ref_km", "depth_jk_km", "dz_jk_km", "sig_z_ref_km", "dz_jk_limit_km", "tile"]
    res = ev[cols].reset_index()
    f = out / "jackknife_flags.csv"
    res.to_csv(f, index=False, float_format="%.4f")
    cnt = res.depth_jackknife.value_counts().to_dict()
    cnt["reasons"] = res.jackknife_reason.replace("", "tested").value_counts().to_dict()
    cnt["dz_jk_abs_median_km"] = float(res.dz_jk_km.abs().median())
    write_manifest("b4_v62_jackknife", out, inputs=[out / "plan.json", out / "jk" / "run.json"], outputs=[f],
                   params=dict(dz_min_km=DZ_MIN_KM, k_sig=K_SIG, min_phases=MIN_PHASES, root=str(root),
                               rule=__doc__.split("\n\n")[1]), counts=cnt)
    log(f"jackknife flags {f}: {cnt}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("plan", "nll", "flag"):
        p = sp.add_parser(c)
        p.add_argument("root")
        p.add_argument("out")
        if c == "nll":
            p.add_argument("--nproc", type=int, default=40)
    a = ap.parse_args()
    dict(plan=cmd_plan, nll=cmd_nll, flag=cmd_flag)[a.cmd](a)


if __name__ == "__main__":
    main()
