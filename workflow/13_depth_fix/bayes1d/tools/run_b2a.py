"""B2a stage 1: run one tempering ladder (one chain) of one arm on one noise realisation (RULES_b2a.md).

  python tools/run_b2a.py --data <dataset.npz> --truth <truth.json> --arm A0|C1|C2 --realisation r --run 0|1 \
      --start truth|random --out <dir> [--config cfg.json] [--warm 200 --burn 2800 --samp 4000 --thin 10]

Writes <out>/<arm>_r<r>_run<a|b>/chain_<i>.npz (i = 0 truth start, 1 random start; the format of run_chains.py, so
tools/analyze.py reads a run folder), chain_<i>.log, chain_<i>.manifest.json (code commit, C forward source hash, data
md5, seed, settings, timing), and chain_<i>.DONE when finished.
Arms: A0 everything free; C1 column held at the truth (no column or joint moves; random starts keep the true column);
C2 every active term held at its true value by an informative prior N(tau_true, 0.005^2) s.
Seeds: SeedSequence([20261210, arm, realisation, run, start]) (arm 0 A0, 1 C1, 2 C2; start 0 truth, 1 random).
Private: the data carry the geometry of an unpublished pick set; outputs stay on /wd4 and in the private run folder.
"""
import argparse
import hashlib
import json
import os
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
from run_chains import DEFAULT_CFG, DEPTH_GRID, build, load  # noqa: E402

ARMS = {"A0": 0, "C1": 1, "C2": 2}
B2A_SETTINGS = dict(n_vel=10, n_joint=5, n_temps=20, t_max=6.0, forward="c")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def truth_state(sm, t):
    tau_true = np.array(t["tau"], float)[sm.term_ids]
    mu = np.zeros(sm.nH)
    sig = np.full(sm.nH, 0.5)
    for h in range(sm.nH):
        m = sm.a_h == h
        if m.sum() > 1:
            mu[h] = tau_true[m].mean()
            sig[h] = float(np.clip(tau_true[m].std(ddof=1), sm.tp.sig_lo, sm.tp.sig_hi))
    return dict(z=np.array(t["nodes_z"], float), vp=np.array(t["nodes_vp"], float), r=np.array(t["nodes_r"], float),
                hx=np.array(t["ev_x"], float), hy=np.array(t["ev_y"], float), hz=np.array(t["ev_z"], float),
                tau=tau_true.copy(), mu=mu, sig=sig, lam=np.ones(2))


def copy_state(st):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--realisation", type=int, required=True)
    ap.add_argument("--run", type=int, required=True, choices=(0, 1))
    ap.add_argument("--start", required=True, choices=("truth", "random"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None, help="JSON overrides of the B1 defaults and of the B2a settings")
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--burn", type=int, default=2800)
    ap.add_argument("--samp", type=int, default=4000)
    ap.add_argument("--thin", type=int, default=10)
    a = ap.parse_args()
    t_start = time.time()
    started = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
    run_dir = Path(a.out) / f"{a.arm}_r{a.realisation}_run{'ab'[a.run]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ci = 0 if a.start == "truth" else 1
    stem = run_dir / f"chain_{ci}"
    cfg = dict(DEFAULT_CFG)
    cfg["s0"] = 0.3
    cfg["settings"] = dict(B2A_SETTINGS)
    if a.config:
        over = json.loads(Path(a.config).read_text())
        sett = over.pop("settings", {})
        cfg.update(over)
        cfg["settings"].update(sett)
    t = json.loads(Path(a.truth).read_text())
    d, surf, box = load(a.data)
    ss = np.random.SeedSequence([20261210, ARMS[a.arm], a.realisation, a.run, ci])
    rng = np.random.default_rng(ss)
    if a.arm == "C1":
        cfg["settings"]["fix_column"] = True
    if a.arm == "C2":
        tmp = build(cfg, d, surf, box, np.random.default_rng(0))
        tau_true = np.array(t["tau"], float)[tmp.term_ids]
        cfg["informative"] = {str(int(k)): [float(v), 0.005, None] for k, v in zip(tmp.term_ids, tau_true)}
    sm = build(cfg, d, surf, box, rng)
    if a.arm == "C1":
        sm.fixed_column = (np.array(t["nodes_z"], float), np.array(t["nodes_vp"], float),
                           np.array(t["nodes_r"], float))
    nt = sm.s.n_temps
    if a.start == "truth":
        st0 = truth_state(sm, t)
        states0 = [copy_state(st0) for _ in range(nt)]
    else:
        states0 = [sm.random_state() for _ in range(nt)]
    logf = open(str(stem) + ".log", "w")

    def log(msg):
        logf.write(time.strftime("%H:%M:%S ") + msg + "\n")
        logf.flush()

    log(f"B2a ladder arm {a.arm} realisation {a.realisation} run {'ab'[a.run]} start {a.start}; data {d.summary()}")
    res = sm.run(a.warm, a.burn, a.samp, a.thin, DEPTH_GRID, log=log, log_every=100, states0=states0)
    flat = {}
    for k, v in res.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                flat[f"{k}__{kk}"] = np.asarray(vv)
        else:
            flat[k] = np.asarray(v)
    flat["term_ids"] = sm.term_ids
    flat["depth_grid"] = DEPTH_GRID
    np.savez_compressed(str(stem) + ".npz", **flat)
    git = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", "bayes1d", "tools"],
                           capture_output=True, text=True).stdout.strip()
    from bayes1d.cforward import info as cinfo
    finished = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
    man = dict(started=started, finished=finished, wall_s=time.time() - t_start, argv=sys.argv,
               code=dict(package="bayes1d", version=__version__, git_commit=git, git_dirty_code=bool(dirty),
                         cforward=cinfo()),
               python=sys.version, numpy=np.__version__, data=dict(path=a.data, md5=md5(a.data)),
               truth=dict(path=a.truth, md5=md5(a.truth)),
               seed=dict(entropy=ss.entropy, spawn_key=list(ss.spawn_key)),
               arm=a.arm, realisation=a.realisation, run="ab"[a.run], start=a.start, chain_index=ci,
               warm=a.warm, burn=a.burn, samp=a.samp, thin=a.thin,
               settings=sm.s.to_dict(), term_prior=sm.tp.to_dict(), column_prior=sm.cp.to_dict(),
               hypo_prior=sm.hp.to_dict(), noise_prior=sm.np_.to_dict(),
               timing={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res["timing"].items()},
               swap_rate=(res["swap"]["accepted"] / np.maximum(res["swap"]["proposed"], 1)).tolist(),
               privacy="private-unpublished (synthetic on the geometry of the unpublished v6.3 pick set)",
               draft_test_run="region config signed_off: null")
    Path(str(stem) + ".manifest.json").write_text(json.dumps(man, indent=1, default=str))
    log(f"done; timing {res['timing']}")
    logf.close()
    Path(str(stem) + ".DONE").write_text(finished + "\n")


if __name__ == "__main__":
    main()
