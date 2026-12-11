"""Stage B3 (PI decision D-B181): one random-start tempering ladder of bayes1d on a real data set, configuration A0 of
stage L1, with the level-parallel driver.

  python tools/run_b3.py --data <dataset.npz> --out <dir> --seed-index s [--n-proc 8]
      [--warm 200 --burn 9800 --samp 20000 --thin 10] [--ckpt-every 500] [--resume] [--time-test N]

Configuration: tools/run_l1.py config() without overrides, arm A0 (every station term free under the hierarchical
prior, s0 0.3 s): the published envelope (Vp/Vs floor 1.60), 40 levels geometric from T = 1 to T = 20, one prior redraw
of the column per sweep at every level with T >= 9, 10 plain and 5 joint column moves per level-sweep, one random
stream per level; hypocentre prior: the data set's box, from the local solid surface down to 40 km below sea level.
Start: every level its own random state (Sampler.random_state), as the L1 random-start ladders. Seed:
SeedSequence([20261211, 181, s]).

Writes <out>/seed<s>/chain.npz (the format of run_l1.py), chain_levels.npz (final state of every level), chain.log,
chain.manifest.json (code commit, sampler and C forward hashes, data md5, seed, settings, priors, CPU of every
process), chain.ckpt.pkl (checkpoints every --ckpt-every sweeps), chain.DONE when finished. --resume continues from
chain.ckpt.pkl (the same chain bit for bit, with any --n-proc). --time-test N: N burn-in sweeps from the random start,
timing only (writes timing_<n_proc>.json, no chain).
Depths: hz is km below sea level (positive down); the column depth axis is km below each station's solid surface.
Private: the data are an unpublished pick set; every output stays on the private data disk and in the private run
folder.
"""
import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from bayes1d import __version__  # noqa: E402
from bayes1d.model import nodes_to_layers  # noqa: E402
import level_parallel as lp  # noqa: E402
from run_b2a import md5  # noqa: E402
from run_chains import DEPTH_GRID, build, load  # noqa: E402
from run_l1 import config  # noqa: E402

SEED_BASE = (20261211, 181)


def box_distance(hp, x, y):
    """Distance (km) from (x, y) to the horizontal box of the hypocentre prior (0 inside)."""
    dx = max(hp.x_lo - x, 0.0, x - hp.x_hi)
    dy = max(hp.y_lo - y, 0.0, y - hp.y_hi)
    return float(np.hypot(dx, dy))


def random_state_b3(sm):
    """Sampler.random_state (L1 random start) with one change for real data: an event whose first-picking station lies
    init_epi_km or more outside the box of the hypocentre prior (the L1 rule, a start within init_epi_km of that
    station, has no point inside the prior and raises) starts at a draw from the prior box instead: epicentre uniform
    in the box, depth init_z below the local surface. Every other event, and the column, use the L1 rule with the same
    random draws in the same order (identical to Sampler.random_state when no event falls back). Returns the state and
    the indices of the events that fell back."""
    s, rng, cp, d, hp = sm.s, sm.rng, sm.cp, sm.d, sm.hp
    if s.fix_column:
        raise ValueError("random_state_b3 is for the free configuration (fix_column False)")
    while True:                                   # the column: Sampler.random_state, unchanged
        k = int(rng.integers(s.init_k[0], s.init_k[1] + 1))
        z = np.sort(rng.uniform(0.0, min(cp.zmax, s.init_zmax), k))
        lo, hi, rlo, rhi = cp.envelope.bounds(z)
        vp = np.sort(rng.uniform(lo, hi))
        vp = np.clip(vp, lo, hi)
        r = rng.uniform(rlo, np.minimum(rhi, 2.5))
        if np.isfinite(cp.log_prior(z, vp, r)):
            try:
                nodes_to_layers(z, vp, r)
                break
            except ValueError:
                continue
    first = np.zeros(d.n_ev, int)
    for i in range(d.n_ev):
        m = np.flatnonzero(d.pk_ev == i)
        first[i] = d.pk_sta[m[np.argmin(d.pk_t[m])]]
    hx, hy, hz = np.empty(d.n_ev), np.empty(d.n_ev), np.empty(d.n_ev)
    fell_back = []
    for i in range(d.n_ev):
        far = box_distance(hp, d.sta_x[first[i]], d.sta_y[first[i]]) >= s.init_epi_km
        if far:
            fell_back.append(i)
        for _ in range(10000):
            if far:
                x = rng.uniform(hp.x_lo, hp.x_hi)
                y = rng.uniform(hp.y_lo, hp.y_hi)
            else:
                rr = s.init_epi_km * np.sqrt(rng.uniform())
                th = rng.uniform(0, 2 * np.pi)
                x = d.sta_x[first[i]] + rr * np.cos(th)
                y = d.sta_y[first[i]] + rr * np.sin(th)
            w = float(hp.surface(x, y))
            ze = w + rng.uniform(*s.init_z)
            if hp.inside(np.array([x]), np.array([y]), np.array([ze]))[0]:
                hx[i], hy[i], hz[i] = x, y, ze
                break
        else:
            raise RuntimeError(f"no start position inside the hypocentre prior for event {i}")
    st = dict(z=z, vp=vp, r=r, hx=hx, hy=hy, hz=hz, tau=np.zeros(sm.nT), mu=np.zeros(sm.nH),
              sig=np.full(sm.nH, s.init_sigma), lam=np.full(2, s.init_lam))
    return st, fell_back


def sh(*cmd):
    return subprocess.run(list(cmd), capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-index", type=int, required=True)
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--burn", type=int, default=9800)
    ap.add_argument("--samp", type=int, default=20000)
    ap.add_argument("--thin", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--block-sizes", default=None, help="comma list of contiguous block sizes from level 0 "
                    "(one process each; overrides --n-proc)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--time-test", type=int, default=0)
    a = ap.parse_args()
    sizes = [int(x) for x in a.block_sizes.split(",")] if a.block_sizes else None
    if sizes:
        a.n_proc = len(sizes)
    started = sh("date", "-Iseconds")
    t_start = time.time()
    run_dir = Path(a.out) / f"seed{a.seed_index}"
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = run_dir / "chain"
    cfg = config(None)
    d, surf, box = load(a.data)
    ss = np.random.SeedSequence([*SEED_BASE, a.seed_index])
    sm = build(cfg, d, surf, box, np.random.default_rng(ss))
    nt = sm.s.n_temps
    states0, fell_back = None, []
    if not a.resume:
        states0 = []
        for _ in range(nt):
            st, fb = random_state_b3(sm)
            states0.append(st)
            fell_back.append(fb)
    tag = "timing" if a.time_test else "chain"
    logf = open(str(stem) + (".log" if not a.time_test else f"_timing_{a.n_proc}.log"), "a")

    def log(msg):
        logf.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
        logf.flush()

    log(f"B3 {tag} seed {a.seed_index}; {nt} levels to T = {sm.s.t_max}; {a.n_proc} processes; pid {os.getpid()} "
        f"pgid {os.getpgid(0)}; data {d.summary()}; resume {a.resume}")
    if fell_back:
        log(f"start: {len(fell_back[0])} events per level start from a draw of the prior box (first-picking station "
            f"{sm.s.init_epi_km} km or more outside it): {[str(d.ev_names[i]) for i in fell_back[0]]}")
        (run_dir / "start_fallback_events.json").write_text(json.dumps(
            dict(rule="first-picking station init_epi_km or more outside the hypocentre box: epicentre uniform in "
                      "the box, depth init_z below the local surface", init_epi_km=sm.s.init_epi_km,
                 events=[str(d.ev_names[i]) for i in fell_back[0]]), indent=1))
    if a.time_test:
        res = lp.run_level_parallel(sm, 0, a.time_test, 0, 1, DEPTH_GRID, states0=states0, n_proc=a.n_proc, log=log,
                                    log_every=max(1, a.time_test // 4), block_sizes=sizes)
        tm = res["timing"]
        rep = dict(sweeps=a.time_test, n_proc=a.n_proc, wall_s=tm["wall_s"], cpu_s=tm["cpu_s_all_processes"],
                   cpu_s_per_block=tm["cpu_s_per_block"], wall_s_per_sweep=tm["wall_s"] / a.time_test,
                   cpu_s_per_level_sweep=tm["cpu_s_all_processes"] / (a.time_test * nt), n_terms=int(sm.nT),
                   n_events=int(d.n_ev), n_picks=int(d.n_pk), started=started, finished=sh("date", "-Iseconds"))
        Path(run_dir / f"timing_{a.n_proc}.json").write_text(json.dumps(rep, indent=1))
        log(json.dumps(rep))
        print(json.dumps(rep))
        return
    ck = Path(str(stem) + ".ckpt.pkl")
    res = lp.run_level_parallel(sm, a.warm, a.burn, a.samp, a.thin, DEPTH_GRID, states0=states0, n_proc=a.n_proc,
                                log=log, log_every=a.log_every, ckpt_every=a.ckpt_every, ckpt_path=ck,
                                resume=ck if a.resume else None, block_sizes=sizes)
    flat = {}
    for k, v in res.items():
        if k == "final_states":
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                flat[f"{k}__{kk}"] = np.asarray(vv)
        else:
            flat[k] = np.asarray(v)
    flat["term_ids"] = sm.term_ids
    flat["depth_grid"] = DEPTH_GRID
    flat["ev_names"] = np.asarray(d.ev_names)
    np.savez_compressed(str(stem) + ".npz", **flat)
    lv = {}
    for j, stj in enumerate(res["final_states"]):
        for k, v in stj.items():
            lv[f"L{j:02d}__{k}"] = np.asarray(v)
    lv["betas"] = res["swap"]["betas"]
    np.savez_compressed(str(stem) + "_levels.npz", **lv)
    git = sh("git", "-C", str(HERE), "rev-parse", "HEAD")
    dirty = sh("git", "-C", str(HERE), "status", "--porcelain", "--", "bayes1d", "tools")
    from bayes1d.cforward import info as cinfo
    finished = sh("date", "-Iseconds")
    timing = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res["timing"].items()}
    r = resource.getrusage(resource.RUSAGE_SELF)
    timing["cpu_s_parent_process"] = r.ru_utime + r.ru_stime
    timing["wall_s_this_call"] = time.time() - t_start
    man = dict(started=started, finished=finished, argv=sys.argv,
               code=dict(package="bayes1d", version=__version__, git_commit=git, git_dirty_code=bool(dirty),
                         git_dirty_files=dirty.splitlines(), cforward=cinfo(), sampler_sha256=lp.sampler_sha256(),
                         driver_sha256=hashlib.sha256(Path(lp.__file__).read_bytes()).hexdigest(),
                         runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
               python=sys.version, numpy=np.__version__, data=dict(path=a.data, md5=md5(a.data)),
               seed=dict(entropy=ss.entropy, spawn_key=list(ss.spawn_key)), seed_index=a.seed_index,
               configuration="L1 A0 (tools/run_l1.py config(), no overrides), random start per level",
               start_rule="random_state_b3: Sampler.random_state, events whose first-picking station is init_epi_km "
                          "or more outside the hypocentre box start from a prior-box draw",
               start_fallback_events=[str(d.ev_names[i]) for i in (fell_back[0] if fell_back else [])],
               warm=a.warm, burn=a.burn, samp=a.samp, thin=a.thin, n_proc=a.n_proc, block_sizes=sizes,
               ckpt_every=a.ckpt_every,
               resumed=a.resume, n_events=int(d.n_ev), n_picks=int(d.n_pk), n_terms=int(sm.nT),
               settings=sm.s.to_dict(), term_prior=sm.tp.to_dict(), column_prior=sm.cp.to_dict(),
               envelope_name=cfg["envelope_name"], hypo_prior=sm.hp.to_dict(), noise_prior=sm.np_.to_dict(),
               timing=timing,
               swap_rate=(res["swap"]["accepted"] / np.maximum(res["swap"]["proposed"], 1)).tolist(),
               round_trips=int(res["round_trips"]["total"]),
               depth_convention="hz km below sea level (positive down); column depth km below each station's solid "
                                "surface (station-hung)",
               privacy="private-unpublished (v6.3 picks and association, a collaborator's unpublished work)",
               draft_test_run="region config signed_off: null")
    Path(str(stem) + ".manifest.json").write_text(json.dumps(man, indent=1, default=str))
    log(f"done; timing {timing}")
    logf.close()
    Path(str(stem) + ".DONE").write_text(finished + "\n")


if __name__ == "__main__":
    main()
