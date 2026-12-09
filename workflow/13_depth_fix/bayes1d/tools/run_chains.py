"""Run independent McMC chains on a data set (dataset.npz from make_syn.py or a real-data builder) in parallel.

  python tools/run_chains.py --data <dir>/dataset.npz --out <dir> --chains 8 --nproc 8 \
      --warm 1000 --burn 9000 --samp 10000 --thin 10 --seed 1 [--config overrides.json] [--time-test 50]

Each chain starts from its own random state (random column from the prior, random hypocentres near the first-picking
station, zero terms): no start model and no catalogue hypocentres. Seeds: numpy SeedSequence(seed).spawn(chains);
the entropy and spawn keys are written to manifest.json. BLAS threads are pinned to 1 per process.
Outputs: chain_<i>.npz (thinned samples, trace, acceptance, timing), chain_<i>.log, config.json, manifest.json.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from bayes1d import __version__  # noqa: E402
from bayes1d.data import Dataset, Surface  # noqa: E402
from bayes1d.model import ColumnPrior, Envelope, default_envelope  # noqa: E402
from bayes1d.sampler import HypoPrior, NoisePrior, Sampler, Settings, TermPrior  # noqa: E402

DEPTH_GRID = np.round(np.arange(0.0, 40.0001, 0.05), 4)       # km below the station surface


def load(path):
    z = np.load(path, allow_pickle=False)
    d = Dataset(z["sta_names"], z["sta_x"], z["sta_y"], z["sta_w"], z["sta_group"], tuple(z["group_names"].tolist()),
                z["ev_names"], z["pk_ev"], z["pk_sta"], z["pk_ph"], z["pk_t"], z["pk_err"], float(z["lat0"]),
                float(z["lon0"]))
    surf = Surface(z["surf_x"], z["surf_y"], z["surf_w"])
    return d, surf, z["box"]


def build(cfg, d, surf, box, rng):
    env = Envelope(**cfg["envelope"]) if cfg.get("envelope") else default_envelope()
    cp = ColumnPrior(envelope=env, zmax=cfg["zmax"], kmin=cfg["kmin"], kmax=cfg["kmax"])
    hp = HypoPrior(float(box[0]), float(box[1]), float(box[2]), float(box[3]), cfg["ev_zmax_bsl"], surf,
                   cfg["min_bsf"])
    tp = TermPrior(mu0=cfg["mu0"], s0=cfg["s0"], sig_lo=cfg["sig_lo"], sig_hi=cfg["sig_hi"],
                   informative={int(k): tuple(v) for k, v in cfg.get("informative", {}).items()})
    npr = NoisePrior(lo=cfg["lam_lo"], hi=cfg["lam_hi"])
    st = Settings(**cfg.get("settings", {}))
    return Sampler(d, cp, hp, tp, npr, st, rng)


DEFAULT_CFG = dict(envelope=None, zmax=40.0, kmin=1, kmax=30, ev_zmax_bsl=40.0, min_bsf=0.0, mu0=0.0, s0=2.0,
                   sig_lo=0.01, sig_hi=3.0, lam_lo=0.05, lam_hi=20.0, informative={}, settings={})


def run_one(args):
    i, seed_seq, data, out, cfg, warm, burn, samp, thin = args
    d, surf, box = load(data)
    rng = np.random.default_rng(seed_seq)
    sm = build(cfg, d, surf, box, rng)
    logf = open(Path(out) / f"chain_{i}.log", "w")

    def log(msg):
        logf.write(time.strftime("%H:%M:%S ") + msg + "\n")
        logf.flush()

    log(f"chain {i} start; data {d.summary()}")
    res = sm.run(warm, burn, samp, thin, DEPTH_GRID, log=log, log_every=500)
    flat = {}
    for k, v in res.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                flat[f"{k}__{kk}"] = np.asarray(vv)
        else:
            flat[k] = np.asarray(v)
    flat["term_ids"] = sm.term_ids
    flat["depth_grid"] = DEPTH_GRID
    np.savez_compressed(Path(out) / f"chain_{i}.npz", **flat)
    log(f"done; timing {res['timing']}")
    logf.close()
    return i, res["timing"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chains", type=int, default=8)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--warm", type=int, default=1000)
    ap.add_argument("--burn", type=int, default=9000)
    ap.add_argument("--samp", type=int, default=10000)
    ap.add_argument("--thin", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--config", default=None)
    ap.add_argument("--time-test", type=int, default=0, help="run this many sweeps of one chain, print timing, exit")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(DEFAULT_CFG)
    if a.config:
        cfg.update(json.loads(Path(a.config).read_text()))
    if a.time_test:
        d, surf, box = load(a.data)
        sm = build(cfg, d, surf, box, np.random.default_rng(0))
        t0 = time.perf_counter()
        res = sm.run(0, a.time_test, 0, 1, DEPTH_GRID)
        wall = time.perf_counter() - t0
        tm = res["timing"]
        print(json.dumps(dict(sweeps=a.time_test, wall_s=wall, s_per_sweep=wall / a.time_test,
                              n_forward=tm["n_forward"], s_per_forward=tm["forward_s"] / tm["n_forward"],
                              n_picks=int(d.n_pk), acc=res["acc"]), indent=1))
        return
    ss = np.random.SeedSequence(a.seed)
    kids = ss.spawn(a.chains)
    git = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", "."], capture_output=True,
                           text=True).stdout.strip()
    now = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
    d, surf, box = load(a.data)
    tmp = build(cfg, d, surf, box, np.random.default_rng(0))
    full_cfg = dict(cfg, envelope=tmp.cp.envelope.to_dict(), settings=tmp.s.to_dict(),
                    column_prior=tmp.cp.to_dict(), hypo_prior=tmp.hp.to_dict(), term_prior=tmp.tp.to_dict(),
                    noise_prior=tmp.np_.to_dict())
    (out / "config.json").write_text(json.dumps(full_cfg, indent=1))
    manifest = dict(started=now, argv=sys.argv, code=dict(package="bayes1d", version=__version__, git_commit=git,
                                                          git_dirty_bayes1d=bool(dirty)),
                    python=sys.version, numpy=np.__version__, data=dict(path=a.data, md5=md5(a.data)),
                    seed=dict(entropy=ss.entropy, spawn_keys=[list(k.spawn_key) for k in kids]),
                    chains=a.chains, warm=a.warm, burn=a.burn, samp=a.samp, thin=a.thin, nproc=a.nproc,
                    summary=d.summary(), depth_grid="0-40 km step 0.05 (km below the station surface)")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    jobs = [(i, kids[i], a.data, str(out), cfg, a.warm, a.burn, a.samp, a.thin) for i in range(a.chains)]
    with get_context("fork").Pool(min(a.nproc, a.chains)) as pool:
        timings = dict(pool.map(run_one, jobs))
    manifest["finished"] = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
    manifest["timing"] = timings
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    (out / "DONE").write_text(manifest["finished"] + "\n")


if __name__ == "__main__":
    main()
