"""Stage B3 (D-B181): identity check of the level-parallel driver on syn50 in the L1 configuration A0.

  python tools/identity_b3.py --data <syn50 dataset.npz> --out <json> [--l1-chain <L1 A0 chain_1.npz>]
      [--warm 200 --burn 100 --samp 60 --thin 5 --n-proc 8 --ckpt-every 50 --seed 20261211,0,3,0,1]
      [--block-sizes 6,6,6,5,5,4,4,4]

One random-start ladder in the L1 configuration (tools/run_l1.py config(): published envelope, 40 levels to T = 20,
prior redraws at T >= 9, 10 plain and 5 joint column moves, level streams), seed as an L1 A0 random-start ladder.
Runs it twice from the same start states: Sampler.run (serial) and tools/level_parallel.run_level_parallel with
n_proc processes and periodic checkpoints. Every output but the timing must be equal bit for bit (count of differing
arrays written). With --l1-chain, the per-level log-likelihood trace of the parallel run is also compared with the L1
production ladder of the same seed up to the end of this run's burn-in (after that the two sweep plans differ: L1
burned in longer). Writes one JSON; exit 0 if identical, 2 otherwise.
"""
import argparse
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
import level_parallel as lp  # noqa: E402
from run_b2a import copy_state  # noqa: E402
from run_chains import DEPTH_GRID, build, load  # noqa: E402
from run_l1 import config  # noqa: E402


def flat(res, prefix="", out=None):
    out = {} if out is None else out
    for k, v in res.items():
        if prefix == "" and k == "timing":
            continue
        if isinstance(v, dict):
            flat(v, f"{prefix}{k}__", out)
        elif k == "final_states":
            for j, stj in enumerate(v):
                flat(stj, f"{prefix}final_states__L{j:02d}__", out)
        else:
            out[prefix + k] = np.asarray(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--l1-chain", default=None)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--burn", type=int, default=100)
    ap.add_argument("--samp", type=int, default=60)
    ap.add_argument("--thin", type=int, default=5)
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--seed", default="20261211,0,3,0,1")
    ap.add_argument("--block-sizes", default=None, help="comma list of block sizes (overrides --n-proc)")
    a = ap.parse_args()
    started = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
    entropy = [int(x) for x in a.seed.split(",")]
    cfg = config(None)
    d, surf, box = load(a.data)
    plan = (a.warm, a.burn, a.samp, a.thin)

    def fresh():
        sm = build(cfg, d, surf, box, np.random.default_rng(np.random.SeedSequence(entropy)))
        return sm, [sm.random_state() for _ in range(sm.s.n_temps)]

    sm, st0 = fresh()
    t0 = time.perf_counter()
    ser = sm.run(*plan, DEPTH_GRID, states0=[copy_state(s) for s in st0])
    t_ser = time.perf_counter() - t0
    sm2, st2 = fresh()
    ck = Path(a.out).with_suffix(".ckpt.pkl")
    t0 = time.perf_counter()
    sizes = [int(x) for x in a.block_sizes.split(",")] if a.block_sizes else None
    par = lp.run_level_parallel(sm2, *plan, DEPTH_GRID, states0=st2, n_proc=a.n_proc, ckpt_every=a.ckpt_every,
                                ckpt_path=ck, block_sizes=sizes)
    t_par = time.perf_counter() - t0
    fs, fp = flat(ser), flat(par)
    keys = sorted(set(fs) | set(fp))
    diff = [k for k in keys if k not in fs or k not in fp or fs[k].shape != fp[k].shape
            or not np.array_equal(fs[k], fp[k], equal_nan=fs[k].dtype.kind == "f")]
    rep = dict(started=started, data=a.data, seed_entropy=entropy, plan=dict(zip(("warm", "burn", "samp", "thin"), plan)),
               n_proc=par["timing"]["n_proc"], block_sizes=sizes, ckpt_every=a.ckpt_every,
               sampler_sha256=lp.sampler_sha256(),
               arrays_compared=len(keys), arrays_different=len(diff), different=diff,
               n_forward=dict(serial=int(ser["timing"]["n_forward"]), parallel=int(par["timing"]["n_forward"])),
               swaps_accepted=int(ser["swap"]["accepted"].sum()),
               wall_s=dict(serial=t_ser, parallel=t_par), cpu_s_parallel=par["timing"]["cpu_s_all_processes"])
    if a.l1_chain:
        z = np.load(a.l1_chain)
        m = int(np.searchsorted(z["trace__sweep"], a.warm + a.burn, side="right"))
        mine = par["trace"]["ll_levels"][:m]
        ref = z["trace__ll_levels"][:m]
        rep["l1_trace"] = dict(chain=a.l1_chain, rows_compared=int(m), up_to_sweep=int(z["trace__sweep"][m - 1]),
                               equal=bool(np.array_equal(mine, ref)),
                               max_abs_diff=float(np.max(np.abs(mine - ref))) if m else None,
                               lineage_equal=bool(np.array_equal(par["trace"]["lineage_levels"][:m],
                                                                 z["trace__lineage_levels"][:m])))
    rep["identical"] = (len(diff) == 0 and rep["n_forward"]["serial"] == rep["n_forward"]["parallel"]
                        and (not a.l1_chain or (rep["l1_trace"]["equal"] and rep["l1_trace"]["lineage_equal"])))
    rep["finished"] = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
    rep["draft_test_run"] = "region config signed_off: null"
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("arrays_compared", "arrays_different", "n_forward", "identical")}))
    sys.exit(0 if rep["identical"] else 2)


if __name__ == "__main__":
    main()
