#!/usr/bin/env python3
"""Tests of code fix CF5 (P-10 option 2): one task pool across the settings of an S1 run, progress markers, atomic
JSON writes. Fake data only (the v4B-layout fake of test_s1_v4b.py at tiny Monte Carlo sizes); nothing is read from
catalog v4B. The barrier version is the runner as committed at ef806ae0 (CF4), loaded from git, with K1_mc_plus
shifting the segment run too, as amendment K1 (Q6 option (b), D-B169) requires (with_k1_option_b).
Run: python test_s1_pool.py   (or pytest -q test_s1_pool.py)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

import s1_run as R
import test_s1_v4b as TV

HERE = Path(__file__).resolve().parent
PRE_CF5 = "ef806ae0"                     # the branch head before CF5 (CF4 committed)
SIZES = dict(B1=5, B2=5, N_REFIT2=3, N_CALIB=2, B_CALIB=3)
# K1_mc_plus with n1_min 15: at Mc + 0.3 on both runs (D-B169) this tiny fake keeps 8 uniform segments and the BL
# segment run (16 targets against 31 in the main segment run), so K1 has main and calibration tasks to compare
SETTINGS = (("primary", dict(n1_min=30)), ("K1_mc_plus", dict(n1_min=15, mc_shift=0.3)),
            ("K6_eta_plus", dict(n1_min=30, eta_shift=0.5)))
_FAKE = {}


def fake():
    if "p" not in _FAKE:
        _FAKE["p"] = TV.derived(13)[0]
    return _FAKE["p"]


def outdir(name):
    od = TV.TMP / name
    if od.exists():
        shutil.rmtree(od)
    (od / "inventory").mkdir(parents=True)
    for f in ("epochs.csv", "gaps.csv"):
        shutil.copy(TV.INV / f, od / "inventory" / f)
    return od


def module_at(commit, name):
    """workflow/12_cascade_driven/<name>.py as committed at `commit`; registered in sys.modules before any pool
    forks, so its worker functions unpickle in the workers."""
    src = subprocess.run(["git", "-C", str(HERE), "show", f"{commit}:workflow/12_cascade_driven/{name}.py"],
                         capture_output=True, text=True, check=True).stdout
    src = src.replace("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})")
    mn = f"{name}_{commit}"
    m = types.ModuleType(mn)
    m.__file__ = str(HERE / f"{mn}.py")
    sys.modules[mn] = m
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


def with_k1_option_b(mod):
    """The barrier module with the K1 rule of amendment K1, option (b) of Q6 (D-B169): its Setting.mc_of (CF4 at
    ef806ae0: Mc_C + 0.3 in the uniform run only) also adds the shift to each Mc_s in the segment run. Written here
    from the rule, not copied from s1_run, so the pool is checked against an independent reference."""
    if getattr(mod.Setting, "_k1_option_b", False):
        return mod
    cf4 = mod.Setting.mc_of

    def mc_of(self, run):
        mc = cf4(self, run)
        sh = self.spec.get("mc_shift", 0.0)
        return {s: v + sh for s, v in mc.items()} if run == "segment" and sh else mc
    mod.Setting.mc_of = mc_of
    mod.Setting._k1_option_b = True
    return mod


def run_barrier(mod, od, workers=2):
    """The barrier flow of the runner (one setting after the other, each stage with its own pool)."""
    got = {}
    for i, (nm, spec) in enumerate(SETTINGS):
        Rk, Sk = mod.run_setting(nm, spec, fake(), od, SIZES, workers, None, 10 + 2 * i if i else 0)
        Sb = {run: Sk.segments(run) for run in set(mod.primary_choice(Rk).values()) | {"segment"}}
        cal = mod.calibration_check(Rk[Rk.run.isin(list(Sb))], Sb, od, SIZES, workers, spec,
                                    None if nm == mod.MAIN else nm)
        got[nm] = (Rk, cal)
    return got


def run_pool(od, workers=3):
    """The CF5 flow: every setting's tasks in one pool, calibration queued when the setting's main tasks end."""
    prog = R.Progress(od, workers, [nm for nm, _ in SETTINGS])
    pool = R.TaskPool(workers)
    got = {}

    def runs_done(Rk, Sk, nm, spec):
        Sb = {run: Sk.segments(run) for run in set(R.primary_choice(Rk).values()) | {"segment"}}
        R.queue_calibration(pool, prog, Rk[Rk.run.isin(list(Sb))], Sb, od, SIZES, spec,
                            None if nm == R.MAIN else nm, lambda cal: got.__setitem__(nm, (Rk, cal)))
    try:
        for i, (nm, spec) in enumerate(SETTINGS):
            R.queue_setting(pool, prog, nm, spec, fake(), od, SIZES, None, 10 + 2 * i if i else 0,
                            lambda Rk, Sk, nm=nm, spec=spec: runs_done(Rk, Sk, nm, spec))
        pool.drain(prog.write, timeout=1.0)
    except BaseException:
        pool.close(error=True)
        raise
    pool.close()
    prog.close()
    return got, prog


def same(a, b, keys):
    if a.empty or b.empty:                      # a setting with no task of this kind gives an empty table on both sides
        assert a.empty and b.empty, (len(a), len(b))
        return
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[sorted(a.columns)], b[sorted(b.columns)], check_exact=True)


def _sleep(a):
    tag, dt = a
    time.sleep(dt)
    return tag


def test_cf5_dependencies_without_barrier():
    """A group's follow-up starts only after its own tasks end, while another setting's tasks fill the free worker."""
    log = []
    pool = R.TaskPool(2)

    def rec(res, cpu):
        log.append(res)
    try:
        pool.group([(_sleep, ("A0", 1.0), rec, 9.0), (_sleep, ("A1", 0.05), rec, 1.0)],
                   lambda: pool.group([(_sleep, ("Ac", 0.05), rec, 1.0)], lambda: log.append("A-end")))
        pool.group([(_sleep, (f"B{j}", 0.05), rec, 0.5) for j in range(3)], lambda: log.append("B-end"))
        pool.group([], lambda: log.append("empty-at-once"))
        assert log == ["empty-at-once"], log
        pool.drain()
    finally:
        pool.close()
    assert log.index("Ac") > max(log.index("A0"), log.index("A1")), log
    assert log.index("A-end") == len(log) - 1 and log.index("B-end") < log.index("A0"), log


def test_cf5_start_order_longest_first():
    """Among ready tasks the one with the largest estimate starts first (one worker: completion order = start order)."""
    log = []
    pool = R.TaskPool(1)
    pool.cap = 1
    try:
        for tag, prio in (("p1", 1.0), ("p3", 3.0), ("p2", 2.0)):
            pool.add(_sleep, (tag, 0.01), lambda res, cpu: log.append(res), prio)
        pool.drain()
    finally:
        pool.close()
    assert log == ["p3", "p2", "p1"], log
    assert R.est_cpu("main", "AX", 1000) > R.est_cpu("main", "AX", 500) > 0
    assert R.est_cpu("calib", "JDF", 800) > 0


def test_cf5_pool_equals_barrier():
    """Three settings through one pool give the rows and calibration p-values of the barrier runner at ef806ae0 (with
    the K1 rule of D-B169, with_k1_option_b), value for value (seeds from seed_of); only the row order of the
    calibration table may differ (file-system order, as before)."""
    old = with_k1_option_b(module_at(PRE_CF5, "s1_run"))
    a = run_barrier(old, outdir("cf5_barrier"))
    b, _ = run_pool(outdir("cf5_pool"))
    assert set(a) == set(b) == {nm for nm, _ in SETTINGS}
    for nm in a:
        assert len(a[nm][0]) >= 8 and len(a[nm][1]) > 0, (nm, len(a[nm][0]), len(a[nm][1]))
        same(a[nm][0], b[nm][0], ["run", "seg", "test"])
        same(a[nm][1], b[nm][1], ["run", "seg", "k"])
    # amendment K1 (Q6 option (b)): the K1 segment run sits at Mc_s + 0.3, so it has at most the main run's targets
    # in each segment and fewer in total; its seeds differ from the main setting's
    m, k = b["primary"][0], b["K1_mc_plus"][0]
    ms = m[m.run == "segment"].drop_duplicates("seg").set_index("seg").n_target
    ks = k[k.run == "segment"].drop_duplicates("seg").set_index("seg").n_target
    assert set(ks.index) <= set(ms.index) and (ks <= ms.reindex(ks.index)).all(), (ms, ks)
    assert ks.sum() < ms.reindex(ks.index).sum(), (ms, ks)
    assert not set(m.seed) & set(k.seed)


def test_cf5_resume_after_stop():
    """A run stopped in the middle resumes: finished tasks are read from their files, the rest are run, and the result
    equals an uninterrupted run."""
    full, _ = run_pool(outdir("cf5_full"))
    od = outdir("cf5_stop")
    keep, n = R.save_segment, [0]

    def stop_after_four(name, f, out_):
        n[0] += 1
        if n[0] > 4:
            raise KeyboardInterrupt("stopped")
        keep(name, f, out_)
    R.save_segment = stop_after_four
    try:
        try:
            run_pool(od)
            raise AssertionError("the run did not stop")
        except KeyboardInterrupt:
            pass
    finally:
        R.save_segment = keep
    done = sorted(od.glob("runs/*/*.json"))
    assert len(done) == 4, done
    assert not list(od.rglob("*.tmp")), list(od.rglob("*.tmp"))
    got, prog = run_pool(od)
    assert sum(d["main"]["cached"] for d in prog.S.values()) == 4, prog.S
    for nm in full:
        same(full[nm][0], got[nm][0], ["run", "seg", "test"])
        same(full[nm][1], got[nm][1], ["run", "seg", "k"])


def test_cf5_progress_markers():
    """progress.json gives, per setting and stage, tasks done and total; it is complete at the end and no temporary
    file is left."""
    od = outdir("cf5_progress")
    got, prog = run_pool(od, workers=2)
    pj = json.loads((od / "progress.json").read_text())
    assert pj["finished"] and pj["workers"] == 2, pj
    for nm, _ in SETTINGS:
        for st in ("main", "calib"):
            g = pj["settings"][nm][st]
            if g["total"] == 0:                 # a stage with no task (K1 calibration on the tiny fake): done at once
                assert g["done"] == 0 and g["errors"] == 0 and g["finished"], (nm, st, g)
                continue
            # a calibration catalog of the tiny fake can be "capped or too small" (an error row, as in the runner)
            assert g["done"] == g["total"] > g["errors"] and g["finished"], (nm, st, g)
            assert g["cpu_s"] > 0 and g["est_cpu_s"] > 0, g
    t = pj["totals"]
    assert t["tasks_done"] == t["tasks_known"] == sum(pj["settings"][nm][st]["total"] for nm, _ in SETTINGS
                                                      for st in ("main", "calib")), t
    assert t["cpu_h"] > 0 and t["measured_over_EL031_estimate"] > 0, t
    assert not list(od.rglob("*.tmp"))


def test_cf5_atomic_json():
    """jdump replaces a file in one step: a failed write leaves the old file whole and no temporary file."""
    od = outdir("cf5_atomic")
    f = od / "x.json"
    R.jdump(dict(a=1), f)
    try:
        R.jdump({(1, 2): 3}, f)                         # json.dumps fails: keys must be strings
        raise AssertionError("no error")
    except TypeError:
        pass
    keep = R.os.replace

    def broken(src, dst):
        raise OSError("disk full")
    R.os.replace = broken
    try:
        try:
            R.jdump(dict(a=2), f)
            raise AssertionError("no error")
        except OSError:
            pass
    finally:
        R.os.replace = keep
    assert json.loads(f.read_text()) == dict(a=1)
    assert not list(od.glob(".*tmp")), list(od.glob(".*"))


def test_cf5_segments_built_once():
    """Setting.segments builds a run's segments once per (run, option-D restriction)."""
    od = outdir("cf5_seg")
    S = R.Setting(fake(), dict(n1_min=30), od)
    a, b = S.segments("uniform"), S.segments("uniform")
    assert a is b and len(a) >= 3
    keep = R.ONLY_SEGS
    try:
        R.ONLY_SEGS = R.GO_SEGMENTS["D"]
        assert {s for s, _ in S.segments("uniform")} <= {"AX", "MSH"}
    finally:
        R.ONLY_SEGS = keep
    assert S.segments("uniform") is a
    assert np.all([sg.n_target >= 30 for _, sg in a])


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for t in tests:
        try:
            t()
            print("OK  ", t.__name__)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print("FAIL", t.__name__, repr(e)[:600])
    print("ALL OK" if not bad else f"{bad} FAILED")
    return bad == 0


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
