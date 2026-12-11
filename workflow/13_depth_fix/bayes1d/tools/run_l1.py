"""Stage L1 (PI decision D-B180): run one tempering ladder of the repaired sampler on one syn50 noise realisation.

  python tools/run_l1.py --data <dataset.npz> --truth <truth.json> --arm A0|C2 --realisation r --run 0|1 \
      --start truth|random --out <dir> [--config cfg.json] [--warm 200 --burn 2800 --samp 4000 --thin 10]

Repair against B2a stage 1 (tools/run_b2a.py): the ladder, in the form the L1 pilot chose (RULES_l1.md): 40 levels
geometric from T = 1 to T = 20, with one prior redraw of the column per sweep (Sampler.redraw_move, an independence
Metropolis move with the prior as proposal) at every level with T >= 9; and the column prior (published_envelope:
Vp/Vs floor 1.60 in place of 1.45). One random stream per level (Settings.level_rng). Everything else as B2a stage 1:
10 plain column moves and 5 joint column-and-depth moves per level-sweep, 1 hypocentre move, 2 collective shifts, exact
Gibbs draws of the terms and hyper-parameters, the noise move, adjacent swaps after every sweep, samples from T = 1
only.
Arms: A0 everything free; C2 every active term held at its true value by an informative prior N(tau_true, 0.005^2) s.
Starts: truth (every level at the true state) or random (every level its own random state).
Seeds: SeedSequence([20261211, arm, realisation, run, start]) (arm 0 A0, 2 C2; start 0 truth, 1 random).

Writes <out>/<arm>_r<r>_run<a|b>/chain_<i>.npz (the format of run_b2a.py plus the lineage trace and round trips),
chain_<i>_levels.npz (the final state of every level), chain_<i>.log, chain_<i>.manifest.json (code commit, C forward
source hash, data md5, seed, settings, priors, timing with CPU time), and chain_<i>.DONE when finished.
Private: the data carry the geometry of an unpublished pick set; outputs stay on /wd4 and in the private run folder.
"""
import argparse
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
from bayes1d.model import ENVELOPES  # noqa: E402
from run_b2a import copy_state, md5, truth_state  # noqa: E402
from run_chains import DEFAULT_CFG, DEPTH_GRID, build, load  # noqa: E402

ARMS = {"A0": 0, "C2": 2}
SEED_BASE = 20261211
L1_SETTINGS = dict(n_vel=10, n_joint=5, n_temps=40, t_max=20.0, forward="c", level_rng=True, n_redraw=1,
                   redraw_t_min=9.0)


def config(config_path=None):
    """L1 configuration: B1 defaults, s0 = 0.3 s, the published envelope, the L1 ladder; JSON overrides on top."""
    cfg = dict(DEFAULT_CFG)
    cfg["s0"] = 0.3
    cfg["envelope_name"] = "published"
    cfg["settings"] = dict(L1_SETTINGS)
    if config_path:
        over = json.loads(Path(config_path).read_text())
        sett = over.pop("settings", {})
        cfg.update(over)
        cfg["settings"].update(sett)
    if cfg.get("envelope") is None:
        cfg["envelope"] = ENVELOPES[cfg["envelope_name"]]().to_dict()
    return cfg


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--realisation", type=int, required=True)
    ap.add_argument("--run", type=int, required=True, choices=(0, 1))
    ap.add_argument("--start", required=True, choices=("truth", "random"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None, help="JSON overrides of the L1 configuration")
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--burn", type=int, default=2800)
    ap.add_argument("--samp", type=int, default=4000)
    ap.add_argument("--thin", type=int, default=10)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--pilot", action="store_true",
                    help="pilot ladder: seed SeedSequence([20261211, 9, arm, realisation, start]), folder pilot_<arm>_r<r>")
    a = ap.parse_args()
    t_start, c_start = time.time(), cpu_seconds()
    started = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
    name = f"pilot_{a.arm}_r{a.realisation}" if a.pilot else f"{a.arm}_r{a.realisation}_run{'ab'[a.run]}"
    run_dir = Path(a.out) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ci = 0 if a.start == "truth" else 1
    stem = run_dir / f"chain_{ci}"
    cfg = config(a.config)
    t = json.loads(Path(a.truth).read_text())
    d, surf, box = load(a.data)
    ss = np.random.SeedSequence([SEED_BASE, 9, ARMS[a.arm], a.realisation, ci] if a.pilot
                                else [SEED_BASE, ARMS[a.arm], a.realisation, a.run, ci])
    rng = np.random.default_rng(ss)
    if a.arm == "C2":
        tmp = build(cfg, d, surf, box, np.random.default_rng(0))
        tau_true = np.array(t["tau"], float)[tmp.term_ids]
        cfg["informative"] = {str(int(k)): [float(v), 0.005, None] for k, v in zip(tmp.term_ids, tau_true)}
    sm = build(cfg, d, surf, box, rng)
    nt = sm.s.n_temps
    if a.start == "truth":
        st0 = truth_state(sm, t)
        lp = sm.cp.log_prior(st0["z"], st0["vp"], st0["r"])
        if not np.isfinite(lp) or not np.all(sm.hp.inside(st0["hx"], st0["hy"], st0["hz"])):
            raise SystemExit("the true state lies outside the prior")
        states0 = [copy_state(st0) for _ in range(nt)]
    else:
        states0 = [sm.random_state() for _ in range(nt)]
    logf = open(str(stem) + ".log", "w")

    def log(msg):
        logf.write(time.strftime("%H:%M:%S ") + msg + "\n")
        logf.flush()

    log(f"L1 ladder arm {a.arm} realisation {a.realisation} run {'ab'[a.run]} start {a.start}; {nt} levels to "
        f"T = {sm.s.t_max}; data {d.summary()}")
    res = sm.run(a.warm, a.burn, a.samp, a.thin, DEPTH_GRID, log=log, log_every=a.log_every, states0=states0)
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
    np.savez_compressed(str(stem) + ".npz", **flat)
    lv = {}
    for j, stj in enumerate(res["final_states"]):
        for k, v in stj.items():
            lv[f"L{j:02d}__{k}"] = np.asarray(v)
    lv["betas"] = res["swap"]["betas"]
    np.savez_compressed(str(stem) + "_levels.npz", **lv)
    git = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", "bayes1d", "tools"],
                           capture_output=True, text=True).stdout.strip()
    from bayes1d.cforward import info as cinfo
    finished = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
    timing = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res["timing"].items()}
    timing["cpu_s_process"] = cpu_seconds() - c_start
    timing["wall_s_process"] = time.time() - t_start
    man = dict(started=started, finished=finished, argv=sys.argv,
               code=dict(package="bayes1d", version=__version__, git_commit=git, git_dirty_code=bool(dirty),
                         cforward=cinfo()),
               python=sys.version, numpy=np.__version__, data=dict(path=a.data, md5=md5(a.data)),
               truth=dict(path=a.truth, md5=md5(a.truth)),
               seed=dict(entropy=ss.entropy, spawn_key=list(ss.spawn_key)),
               arm=a.arm, realisation=a.realisation, run="ab"[a.run], start=a.start, chain_index=ci, pilot=a.pilot,
               warm=a.warm, burn=a.burn, samp=a.samp, thin=a.thin,
               n_events=int(d.n_ev), n_picks=int(d.n_pk), n_terms=int(sm.nT),
               settings=sm.s.to_dict(), term_prior=sm.tp.to_dict(), column_prior=sm.cp.to_dict(),
               envelope_name=cfg["envelope_name"], hypo_prior=sm.hp.to_dict(), noise_prior=sm.np_.to_dict(),
               timing=timing,
               swap_rate=(res["swap"]["accepted"] / np.maximum(res["swap"]["proposed"], 1)).tolist(),
               round_trips=int(res["round_trips"]["total"]),
               privacy="private-unpublished (synthetic on the geometry of the unpublished v6.3 pick set)",
               draft_test_run="region config signed_off: null")
    Path(str(stem) + ".manifest.json").write_text(json.dumps(man, indent=1, default=str))
    log(f"done; timing {timing}")
    logf.close()
    Path(str(stem) + ".DONE").write_text(finished + "\n")


if __name__ == "__main__":
    main()
