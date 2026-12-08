#!/usr/bin/env python3
"""Tests of code fix CF6 (s1_runctl.py; review of CF5, verify/CF5 findings F1-F7): stop, kill, lock, resume across
code, quarantine, failure logging, task exceptions and INCOMPLETE, memory. Sleep tasks where possible; otherwise the
tiny v4B-layout fake of test_s1_v4b.py; nothing is read from catalog v4B or from s1_v4b/input/.
Run: python test_s1_runctl.py   (or pytest -q test_s1_runctl.py)
Driver mode, used by the tests: python test_s1_runctl.py --driver CASE OUT
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd

import s1_run as R
import s1_runctl as ctl
import test_s1_pool as TP
import test_s1_v4b as TV

HERE = Path(__file__).resolve().parent
TMP = TV.TMP / "runctl"
TMP.mkdir(parents=True, exist_ok=True)
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
# the marked v4B-layout fake of the dry runs (s1_fake_catalog.py --layout v4b; read only)
DRY_FAKE = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/s1_v4b/dryrun/"
                "fake_v4b_layout.csv")


# ------------------------------------------------------------------ helpers
def fresh(name):
    od = TMP / name
    if od.exists():
        shutil.rmtree(od)
    od.mkdir(parents=True)
    return od


def proc_state(pid):
    """State letter of a process (None if gone)."""
    try:
        s = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return s[s.rindex(")") + 2]


def alive(pid):
    return proc_state(pid) not in (None, "Z", "X")


def group(pgid):
    """Live processes of a process group."""
    out = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                s = (p / "stat").read_text()
            except OSError:
                continue
            w = s[s.rindex(")") + 2:].split()
            if int(w[2]) == pgid and w[0] not in ("Z", "X"):
                out.append(int(p.name))
    return out


def wait_for(cond, timeout, step=0.05):
    t = time.time() + timeout
    while time.time() < t:
        if cond():
            return True
        time.sleep(step)
    return bool(cond())


class Proc:
    """A subprocess in its own session (setsid), its output lines with their arrival times."""

    def __init__(self, cmd, cwd=HERE, env=None):
        self.p = subprocess.Popen(cmd, cwd=cwd, env=env or ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, start_new_session=True)
        self.lines = []
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in self.p.stdout:
            self.lines.append((time.time(), line.rstrip("\n")))

    def text(self):
        return "\n".join(x for _, x in self.lines)

    def find(self, s):
        return next(((t, x) for t, x in self.lines if s in x), None)

    def wait(self, timeout):
        try:
            self.p.wait(timeout)
        except subprocess.TimeoutExpired:
            return None
        self.t.join(5)
        return self.p.returncode


def driver(case):
    return Proc([sys.executable, "-B", str(Path(__file__).resolve()), "--driver", case, str(fresh(case))])


def ready(d, timeout=60):
    assert wait_for(lambda: d.find("READY ") is not None or d.p.poll() is not None, timeout), d.text()[-2000:]
    hit = d.find("READY ")
    assert hit, d.text()[-2000:]
    return json.loads(hit[1].split("READY ", 1)[1])


def progress(out):
    return json.loads((Path(out) / "progress.json").read_text())


# ------------------------------------------------------------------ driver: the runner's control path on sleep tasks
def _nap(a):
    time.sleep(a)
    return a


def _stamp(a):
    t = time.time()
    time.sleep(a)
    return t


def _alloc(mib):
    b = bytearray(int(mib) * 2**20)
    b[::4096] = b"\x01" * len(b[::4096])
    return len(b)


def run_driver(case, out):
    """The structure of s1_run.main(): ctl.begin, one TaskPool with Progress, the loop with ctl.abort, wrapped in
    ctl.guarded. 'sleep': 3 workers on 120 s tasks. 'callback_error': a 60 s task and a 0.3 s task whose callback
    raises."""
    out = Path(out)
    meta_f = out / "run_meta.json"

    def body():
        meta = ctl.read_meta(meta_f)
        ctl.begin(out, meta, meta_f, say=R.say, dump=R.jdump, sha="test-driver", sizes={}, syn=None,
                  inputs=ctl.inputs_of("0" * 32))
        R.jdump(meta, meta_f)
        prog = R.Progress(out, 3, ["S"])
        pool = R.TaskPool(3)
        ctl.attach(pool, prog)
        if case == "sleep":
            prog.stage("S", "main", 3, 0)
            for _ in range(3):
                pool.add(_nap, 120.0, lambda r, c: prog.task("S", "main", c, 1.0), 1)
        else:
            prog.stage("S", "main", 2, 0)

            def bad(r, c):
                print(f"RAISE {time.time():.3f}", flush=True)
                raise RuntimeError("callback failure (CF6 test)")
            pool.add(_nap, 60.0, lambda r, c: prog.task("S", "main", c, 1.0), 9)
            pool.add(_nap, 0.3, bad, 1)
        pool.fill()
        print("READY " + json.dumps(dict(pid=os.getpid(), pgid=os.getpgid(0), workers=sorted(pool.ex._processes))),
              flush=True)
        try:
            while pool.busy():
                pool.step(1.0)
                prog.write()
        except BaseException as e:
            ctl.abort(e)
        pool.close()
        prog.close()
    R.labelled(ctl.guarded(body))


# ------------------------------------------------------------------ F1: failure logged at once
def test_cf6_failure_logged_at_once():
    """F1: a callback raises while a 60 s task runs. The labelled FAILED line comes within 2 s of the raise, progress
    says 'failed', the workers are terminated without waiting and the runner exits 1; no process is left."""
    d = driver("callback_error")
    info = ready(d)
    rc = d.wait(30)
    assert rc == 1, (rc, d.text()[-2000:])
    t_raise = float(d.find("RAISE ")[1].split()[1])
    t_log = d.find("FAILED: RuntimeError")
    assert t_log, d.text()[-2000:]
    assert t_log[0] - t_raise < 2.0, (t_log[0] - t_raise, d.text()[-1500:])
    end = max(t for t, _ in d.lines)
    assert end - t_raise < 10.0, end - t_raise                 # not the 60 s of the running task
    assert "callback failure (CF6 test)" in d.text() and "Traceback" in d.text()
    pj = progress(TMP / "callback_error")
    assert pj["state"] == "failed" and "callback failure" in pj["error"], pj.get("state")
    assert wait_for(lambda: not any(alive(w) for w in info["workers"]), 5)
    assert wait_for(lambda: not group(info["pgid"]), 5), group(info["pgid"])
    assert ctl.probe_lock(TMP / "callback_error") == ""


# ------------------------------------------------------------------ F2: stops and kills
def _stop_case(case_sig, whom):
    d = driver("sleep")
    info = ready(d)
    out = TMP / "sleep"
    pj = progress(out)
    for k in ("pid", "pgid", "host", "state", "MemAvailable_GiB", "run_started", "session_started", "memory",
              "stop_command"):
        assert k in pj, k
    assert pj["state"] == "running" and pj["pid"] == info["pid"] and pj["pgid"] == info["pgid"] == info["pid"]
    lock = json.loads((out / ctl.LOCK).read_text())
    assert lock["pid"] == info["pid"] and lock["pgid"] == info["pgid"] and lock["host"] and lock["start"]
    assert ctl.probe_lock(out), "lock not held"
    t0 = time.time()
    if whom == "main":
        os.kill(info["pid"], case_sig)
    else:
        os.killpg(info["pgid"], case_sig)
    rc = d.wait(30)
    assert rc is not None, "runner still alive"
    gone = wait_for(lambda: not group(info["pgid"]), 5)
    left = group(info["pgid"])
    assert gone, (whom, case_sig, left)
    assert not any(alive(w) for w in info["workers"])
    assert ctl.probe_lock(out) == "", "lock still held"
    return rc, d, progress(out), time.time() - t0


def test_cf6_sigterm_main():
    """F2: SIGTERM of the main process only: logged, progress 'stopped', workers terminated, exit 143."""
    rc, d, pj, dt = _stop_case(signal.SIGTERM, "main")
    assert rc == 143 and pj["state"] == "stopped" and "STOPPED by SIGTERM" in d.text(), (rc, pj["state"])
    assert dt < 15, dt


def test_cf6_sigterm_group():
    """F2: kill -TERM -- -<PGID> (the documented stop): as above."""
    rc, d, pj, dt = _stop_case(signal.SIGTERM, "group")
    assert rc == 143 and pj["state"] == "stopped" and "STOPPED by SIGTERM" in d.text(), (rc, pj["state"], d.text())


def test_cf6_sigint_main():
    """F2: SIGINT of the main process: stopped, exit 130."""
    rc, d, pj, dt = _stop_case(signal.SIGINT, "main")
    assert rc == 130 and pj["state"] == "stopped" and "STOPPED by SIGINT" in d.text(), (rc, pj["state"])


def test_cf6_sigkill_main():
    """F2: SIGKILL of the main process only (as the OOM killer): the workers die with it (PR_SET_PDEATHSIG) and the
    lock is free; progress.json keeps state 'running' with a dead pid."""
    rc, d, pj, dt = _stop_case(signal.SIGKILL, "main")
    assert rc == -9 and pj["state"] == "running", (rc, pj["state"])


def test_cf6_sigkill_group():
    """F2: SIGKILL of the process group: nothing left, lock free."""
    rc, d, pj, dt = _stop_case(signal.SIGKILL, "group")
    assert rc == -9, rc


def test_cf6_lock_refuses_second_runner():
    """F2: while a runner holds OUT, a second runner (its own begin, the run_s1.sh check, an in-process acquire) is
    refused and changes nothing; the first runner goes on."""
    d = driver("sleep")
    info = ready(d)
    out = TMP / "sleep"
    before = (out / "progress.json").read_text()
    second = Proc([sys.executable, "-B", str(Path(__file__).resolve()), "--driver", "sleep", str(out)])
    rc2 = second.wait(60)
    assert rc2 == 1 and "refusing to run (CF6, F2): another runner holds" in second.text(), (rc2, second.text())
    assert str(info["pid"]) in second.text()
    r = subprocess.run([sys.executable, "-B", "s1_runctl.py", "--check", str(out), "--md5", "0" * 32], cwd=HERE,
                       env=ENV, capture_output=True, text=True)
    assert r.returncode == 1 and "another runner holds" in r.stdout, r.stdout + r.stderr
    keep = ctl.RUN.lock_fd
    try:
        ctl.acquire_lock(out)
        raise AssertionError("no refusal")
    except SystemExit as e:
        assert "another runner holds" in str(e.code)
    finally:
        ctl.RUN.lock_fd = keep
    pj = progress(out)
    assert pj["pid"] == info["pid"] and pj["state"] == "running" and alive(info["pid"])
    assert json.loads((out / ctl.LOCK).read_text())["pid"] == info["pid"]
    assert json.loads(before)["pid"] == info["pid"]
    os.killpg(info["pgid"], signal.SIGTERM)
    assert d.wait(30) == 143
    assert wait_for(lambda: not group(info["pgid"]), 5)


# ------------------------------------------------------------------ F3: resume refused after a code change
def _git(*a, cwd):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def _clone_here(dest):
    """A shared, sparse clone of this repository at HEAD (the runner code and the small tables it reads), checked out
    by sha on a branch of its own, so that it works from a clone on a branch or in detached HEAD (re-check N8)."""
    top = Path(_git("rev-parse", "--show-toplevel", cwd=HERE))
    sha = _git("rev-parse", "HEAD", cwd=HERE)
    if dest.exists():
        shutil.rmtree(dest)
    _git("clone", "-q", "--shared", "--no-checkout", str(top), str(dest), cwd=TMP)
    _git("sparse-checkout", "set", "workflow/12_cascade_driven", "workflow/11_paper_plan",
         "data/paper_plan/plate_boundaries", "data/paper_plan/plate_boundaries_v2",
         "data/paper_plan/cascade_driven/s1/inventory", cwd=dest)
    _git("checkout", "-q", "-b", "runctl_test", sha, cwd=dest)
    assert _git("rev-parse", "HEAD", cwd=dest) == sha
    return dest / "workflow/12_cascade_driven"


def _session_then_term(w, fake, out, extra=()):
    p = Proc(["bash", str(w / "run_s1.sh"), "--dry-run", str(fake), str(out), "--dry-run-option", "D",
              "--controls", "K2_n100", "--workers", "2", *extra], cwd=TMP)
    n0 = len(json.loads((out / "run_meta.json").read_text()).get("sessions", [])) if (out / "run_meta.json").exists() \
        else 0

    def started():
        try:
            return len(json.loads((out / "run_meta.json").read_text()).get("sessions", [])) > n0
        except (OSError, ValueError):
            return False
    assert wait_for(started, 120, 0.2), p.text()[-2000:]
    pgid = os.getpgid(p.p.pid)
    os.killpg(pgid, signal.SIGTERM)
    rc = p.wait(60)
    assert wait_for(lambda: not group(pgid), 10), group(pgid)
    return rc, p


def test_cf6_resume_refused_after_commit():
    """F3: a run started at commit X (session 1), stopped by kill -TERM -- -PGID, resumes at X (session 2, the first
    record unchanged); after a commit that changes an S1 code file, run_s1.sh (its check) and s1_run.py itself both
    refuse the resume with a labelled message, and nothing in OUT changes."""
    w = _clone_here(TMP / "repo")
    fake = TV.make_fake("fake_runctl_resume.csv")
    out = TMP / "resume_out"
    if out.exists():
        shutil.rmtree(out)
    rc, p = _session_then_term(w, fake, out)
    assert rc == 143 and "STOPPED by SIGTERM" in p.text(), (rc, p.text()[-2000:])
    assert progress(out)["state"] == "stopped"
    log = (out / "run_s1.log").read_text()
    assert "STOPPED by SIGTERM" in log and "session 1 (CF6)" in log
    m1 = json.loads((out / "run_meta.json").read_text())
    assert len(m1["sessions"]) == 1 and m1["sessions"][0]["git"] == _git("rev-parse", "HEAD", cwd=w)
    rc, p = _session_then_term(w, fake, out)                       # same code: accepted
    assert rc == 143, (rc, p.text()[-2000:])
    m2 = json.loads((out / "run_meta.json").read_text())
    assert len(m2["sessions"]) == 2 and m2["sessions"][0] == m1["sessions"][0]
    assert "session 2 (CF6)" in (out / "run_s1.log").read_text()
    # a commit that changes one S1 code file
    f = w / "s1_cluster.py"
    f.write_text(f.read_text() + "# CF6 test: a code change after the first session\n")
    _git("commit", "-q", "-am", "CF6 test change (temporary clone)", cwd=w)
    snap = {q: q.read_bytes() for q in out.rglob("*") if q.is_file()}
    r = subprocess.run(["bash", str(w / "run_s1.sh"), "--dry-run", str(fake), str(out), "--dry-run-option", "D",
                        "--controls", "K2_n100", "--workers", "2"], cwd=TMP, env=ENV, capture_output=True, text=True)
    txt = r.stdout + r.stderr
    assert r.returncode == 1 and "refused by s1_runctl.py before any output" in txt, txt[-2000:]
    assert "refusing to resume (CF6, F3)" in txt and "s1_cluster.py" in txt and "git:" in txt, txt[-2000:]
    assert txt.splitlines()[-1].startswith(R.C.V4B_LABEL + ": "), txt.splitlines()[-1]
    r = subprocess.run([sys.executable, "-B", "s1_run.py", "--catalog", str(fake), "--md5", R.C.md5(fake), "--out",
                        str(out), "--dry-run", "--dry-run-option", "D", "--controls", "K2_n100", "--workers", "2"],
                       cwd=w, env=ENV, capture_output=True, text=True)
    txt = r.stdout + r.stderr
    assert r.returncode == 1 and (R.C.V4B_LABEL + ": refusing to resume (CF6, F3)") in txt, txt[-2000:]
    assert "s1_cluster.py" in txt
    after = {q: q.read_bytes() for q in out.rglob("*") if q.is_file()}
    assert after == snap, sorted(str(q) for q in set(after) ^ set(snap)) or "a file changed"


def test_cf6_session_differences_and_old_folders():
    """F3 units: each compared key is reported; a folder without a session record, or with an unreadable
    run_meta.json, is refused."""
    a = dict(git="x", code_md5={"s1_run.py": "1", "s1_etas.py": "2"}, kernel_so_md5="k", sizes=dict(B1=50),
             libs=dict(numpy="1.26.4"), input_md5="c")
    b = json.loads(json.dumps(a))
    assert ctl.differences(a, b) == []
    b["code_md5"]["s1_etas.py"] = "3"
    b["kernel_so_md5"] = "k2"
    b["input_md5"] = "d"
    bad = ctl.differences(a, b)
    assert any("s1_etas.py 2 -> 3" in x for x in bad) and any(x.startswith("kernel_so_md5") for x in bad)
    assert any(x.startswith("input_md5") for x in bad) and len(bad) == 3
    od = fresh("old_folder")
    (od / "run_meta.json").write_text(json.dumps(dict(git=dict(sha="x"))))
    ctl.RUN.reset()
    try:
        ctl.begin(od, json.loads((od / "run_meta.json").read_text()), od / "run_meta.json", say=lambda m: None,
                  dump=R.jdump, sha="x", sizes={}, syn=None, inputs=ctl.inputs_of("0"))
        raise AssertionError("no refusal")
    except SystemExit as e:
        assert "started before CF6" in str(e.code)
    finally:
        ctl.RUN.reset()
    (od / "run_meta.json").write_text("")
    try:
        ctl.read_meta(od / "run_meta.json")
        raise AssertionError("no refusal")
    except SystemExit as e:
        assert "unreadable" in str(e.code)
    assert "unreadable" in ctl.check(od, "0", None)[0]


# ------------------------------------------------------------------ F4: disk
def test_cf6_fsync_and_tmp():
    """F4: jdump and wcsv fsync the file and its folder and leave no temporary file."""
    od = fresh("fsync")
    calls = []
    keep = os.fsync

    def counting(fd):
        calls.append(fd)
        return keep(fd)
    os.fsync = counting
    try:
        R.jdump(dict(a=1), od / "x.json")
        n1 = len(calls)
        R.wcsv(pd.DataFrame(dict(a=[1, 2])), od / "x.csv")
        n2 = len(calls) - n1
    finally:
        os.fsync = keep
    assert n1 >= 2 and n2 >= 2, (n1, n2)
    assert json.loads((od / "x.json").read_text()) == dict(a=1) and pd.read_csv(od / "x.csv").a.tolist() == [1, 2]
    assert not list(od.glob(".*tmp"))


def test_cf6_stray_tmp_and_partial_inventory():
    """F4: a temporary file left by SIGKILL and a partial inventory folder go to quarantine, never deleted."""
    od = fresh("stray")
    (od / "runs" / "S").mkdir(parents=True)
    (od / "runs" / "S" / ".uniform_AX.json.123.tmp").write_text("{half")
    (od / "inventory.partial").mkdir()
    (od / "inventory.partial" / "epochs.csv").write_text("a\n")
    ctl.RUN.reset()
    ctl.RUN.out, logs = od, []
    ctl.RUN.say = logs.append
    try:
        ctl._stray_tmp(od)
        part = ctl.partial_dir(od / "inventory")
    finally:
        ctl.RUN.reset()
    q = sorted(str(p.relative_to(od)) for p in (od / ctl.QUARANTINE).rglob("*") if p.is_file())
    assert any(".uniform_AX.json.123.tmp" in x for x in q) and any("inventory.partial" in x for x in q), q
    assert part.is_dir() and not list(part.iterdir()) and len(logs) == 2


def _strip(d):
    return {k: v for k, v in d.items() if k not in ("sec", "fit")}


def test_cf6_corrupt_cache_quarantined():
    """F4: on a resume an empty, an unreadable and a non-object cached result file are moved to quarantine, logged
    and recomputed (same values); a designed outcome row stays cached, an exception result does not."""
    od = TP.outdir("cf6_corrupt")
    ctl.RUN.reset()
    ctl.RUN.out = od
    try:
        TP.run_pool(od, workers=3)
        seg = sorted((od / "runs" / "primary").glob("uniform_*.json"))[0]
        cal = sorted((od / "calibration").glob("*.json"))
        a, b = cal[0], cal[1]
        orig = {p: json.loads(p.read_text()) for p in (seg, a, b)}
        seg.write_text("")
        a.write_text('{"seg": "AX", "k": 0, "T1": 0.')
        b.write_text("[1, 2]")
        logs = []
        ctl.RUN.reset()
        ctl.RUN.out, ctl.RUN.say = od, logs.append
        TP.run_pool(od, workers=3)
    finally:
        ctl.RUN.reset()
    for p, o in orig.items():
        assert _strip(json.loads(p.read_text())) == _strip(o), p
    q = [x for x in (od / ctl.QUARANTINE).rglob("*") if x.is_file()]
    assert len(q) == 3 and sum("quarantine:" in x for x in logs) == 3, (q, logs)
    for why in ("(empty file)", "(not a JSON object)", "(unreadable: JSONDecodeError"):
        assert sum(why in x for x in logs) == 1, (why, logs)
    d = fresh("designed")
    (d / "runs").mkdir()
    ok, exc = d / "a.json", d / "b.json"
    ok.write_text(json.dumps(dict(seg="AX", k=0, error="capped or too small")))
    exc.write_text(json.dumps(dict(seg="AX", k=1, error="Traceback (most recent call last): ValueError")))
    ctl.RUN.reset()
    ctl.RUN.say = lambda m: None
    try:
        assert ctl.cached(ok) and ok.exists()
        assert not ctl.cached(exc) and not exc.exists()
    finally:
        ctl.RUN.reset()


# ------------------------------------------------------------------ F5: task exceptions, INCOMPLETE
def _boom(keep, seg_name, b1=None):
    """analyse() raising for one segment (only for Monte Carlo size b1 if given: 20 = the calibration catalogs of a
    dry run, 50 = its main tasks)."""
    def analyse(seg, spec, rng, b1_, *a, **k):
        if getattr(seg, "name", None) == seg_name and (b1 is None or b1_ == b1):
            raise ValueError("injected CF6 test failure")
        return keep(seg, spec, rng, b1_, *a, **k)
    return analyse


def _one_setting(od):
    """The primary setting only, through the pool (main tasks, then its calibration), as s1_run.main() queues it."""
    prog = R.Progress(od, 3, ["primary"])
    pool = R.TaskPool(3)
    nm, spec = TP.SETTINGS[0]

    def runs_done(Rk, Sk):
        Sb = {run: Sk.segments(run) for run in set(R.primary_choice(Rk).values()) | {"segment"}}
        R.queue_calibration(pool, prog, Rk[Rk.run.isin(list(Sb))], Sb, od, TP.SIZES, spec, None, lambda cal: None)
    R.queue_setting(pool, prog, nm, spec, TP.fake(), od, TP.SIZES, None, 0, runs_done)
    try:
        pool.drain(prog.write, timeout=1.0)
    finally:
        pool.close()
    prog.close()
    return prog


def test_cf6_task_exception_incomplete():
    """F5: a task that raises in the worker is not cached; it goes to errors.jsonl and the log; the setting is flagged
    INCOMPLETE; a resume retries it once; after two failures it is not run again and the flag stays."""
    od = TP.outdir("cf6_incomplete")
    keep = R.analyse
    target = "AX"
    sessions = []
    try:
        for k, patched in enumerate((True, True, False)):
            ctl.RUN.reset()
            logs = []
            ctl.RUN.out, ctl.RUN.say, ctl.RUN.meta = od, logs.append, dict(sessions=[{}] * (k + 1))
            ctl.load_errors(od)
            R.analyse = _boom(keep, target) if patched else keep
            prog = _one_setting(od)
            res = {}
            ctl.flag("primary", res)
            sessions.append((logs, res, prog.S["primary"]["main"], dict(ctl.RUN.meta["settings_incomplete"])))
    finally:
        R.analyse = keep
        ctl.RUN.reset()
    errs = [json.loads(x) for x in (od / ctl.ERRORS).read_text().splitlines()]
    files = {e["file"] for e in errs}
    n = len(files)                      # AX is testable in the uniform run of this fake (and maybe the segment run)
    assert n >= 1 and files <= {f"runs/primary/{run}_{target}.json" for run in ("uniform", "segment")}, files
    assert len(errs) == 2 * n and sorted(e["attempt"] for e in errs) == [1] * n + [2] * n, errs
    assert all("injected CF6 test failure" in e["error"] and e["stage"] == "main" for e in errs)
    for logs, res, st, si in sessions:
        assert res["incomplete"] is True and set(res["incomplete_tasks"]["main"]) == files, res
        assert si["primary"]["main"] == sorted(files)
        assert any(x.startswith("INCOMPLETE: primary") for x in logs)
        assert not any((od / f).exists() for f in files)
    l1, l2, l3 = (s[0] for s in sessions)
    assert sum("ERROR in a task" in x for x in l1) == n and sum("retried once on the next resume" in x for x in l1) == n
    assert sum("retrying task" in x for x in l2) == n and sum("not retried again" in x for x in l2) == n
    assert sum("not run again" in x for x in l3) == n and not any("ERROR in a task" in x for x in l3)
    assert sessions[0][2]["errors"] >= n and sessions[2][2]["total"] == sessions[2][2]["cached"], sessions[2][2]
    # designed outcome rows of the calibration stay cached (results, not exceptions)
    for f in (od / "calibration").glob("*.json"):
        r = json.loads(f.read_text())
        assert "error" not in r or r["error"] in ctl.DESIGNED_ERRORS, r


def test_cf6_incomplete_end_to_end():
    """F5 through s1_run.main(): a v4B dry run (option D, control K2_n100) on the dry-run fake whose AX calibration
    catalogs raise. The main verdict in run_meta.json carries incomplete true, settings_incomplete names the settings,
    the log has the labelled ERROR and INCOMPLETE lines, controls_verdicts.csv has the column, the run ends 'done'."""
    fake = DRY_FAKE                     # the tiny fake has no testable AX or MSH at the runner's n1_min
    if not fake.exists():
        print("SKIP test_cf6_incomplete_end_to_end: no", fake)
        return
    out = fresh("e2e")
    code = ("import sys, s1_run as R, s1_runctl as ctl, test_s1_runctl as T; keep = R.analyse; "
            "R.analyse = T._boom(keep, 'AX', 20); sys.argv = ['s1_run.py'] + sys.argv[1:]; "
            "R.labelled(ctl.guarded(R.main))")
    r = subprocess.run([sys.executable, "-B", "-c", code, "--catalog", str(fake), "--md5", R.C.md5(fake), "--out",
                        str(out), "--dry-run", "--dry-run-option", "D", "--controls", "K2_n100", "--workers", "4"],
                       cwd=HERE, env=ENV, capture_output=True, text=True, timeout=1800)
    txt = r.stdout + r.stderr
    assert r.returncode == 0, txt[-3000:]
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["v4B_main"]["incomplete"] is True and "calib" in meta["v4B_main"]["incomplete_tasks"], meta["v4B_main"]
    assert {"v4B_main", "K2_n100"} <= set(meta["settings_incomplete"]), meta["settings_incomplete"]
    assert set(meta["final"]["incomplete_settings"]) >= {"v4B_main", "K2_n100"}
    lab = R.C.V4B_LABEL + ": "
    assert any(x.startswith("[") and lab + "INCOMPLETE: v4B_main" in x for x in txt.splitlines()), txt[-2000:]
    assert any(lab + "ERROR in a task" in x for x in txt.splitlines())
    K = pd.read_csv(out / "controls_verdicts.csv")
    assert "incomplete" in K and bool(K.set_index("control").incomplete["K2_n100"])
    assert progress(out)["state"] == "done"
    assert len(meta["sessions"]) == 1 and meta["sessions"][0]["kernel_so_md5_workers"] == \
        [meta["sessions"][0]["kernel_so_md5"]]
    errs = [json.loads(x) for x in (out / ctl.ERRORS).read_text().splitlines()]
    assert errs and all(e["setting"] in ("v4B_main", "K2_n100") and "AX" in e["file"] for e in errs)
    assert (out / ctl.TASK_LOG).exists() and not (out / "inventory.partial").exists()


# the marked v61M-layout fake of the A4 dry runs (s1_fake_catalog.py --layout v61m; read only)
DRY_FAKE_V61M = DRY_FAKE.parent / "fake_v61m_layout.csv"


def test_a4r3_exday_incomplete_end_to_end():
    """Re-check N3 through s1_run.main(): a v61M dry run (control K8_largest_out) whose AX excluded-day task raises.
    The setting v4B_AX_ex20150424 is INCOMPLETE in run_meta.json (settings_incomplete, final.incomplete_settings) and
    in the log; its ax_readings.csv row says INCOMPLETE and no label is written; the run ends 'done'. At 2a1f1eee the
    setting was never flagged and the empty reading stopped the run (TypeError in ax_readings)."""
    if not DRY_FAKE_V61M.exists():
        print("SKIP test_a4r3_exday_incomplete_end_to_end: no", DRY_FAKE_V61M)
        return
    out = fresh("e2e_exday")
    code = ("import sys, s1_run as R, s1_runctl as ctl; keep = R.analyse\n"
            "def boom(seg, spec, *a, **k):\n"
            "    if spec.get('t1_only'):\n"
            "        raise ValueError('injected A4 N3 test failure')\n"
            "    return keep(seg, spec, *a, **k)\n"
            "R.analyse = boom; sys.argv = ['s1_run.py'] + sys.argv[1:]; R.labelled(ctl.guarded(R.main))")
    r = subprocess.run([sys.executable, "-B", "-c", code, "--catalog", str(DRY_FAKE_V61M), "--md5",
                        R.C.md5(DRY_FAKE_V61M), "--out", str(out), "--dry-run", "--controls", "K8_largest_out",
                        "--workers", "4"], cwd=HERE, env=ENV, capture_output=True, text=True, timeout=3600)
    txt = r.stdout + r.stderr
    assert r.returncode == 0, txt[-3000:]
    meta = json.loads((out / "run_meta.json").read_text())
    assert R.AX_EXDAY in meta["settings_incomplete"] and R.AX_EXDAY in meta["final"]["incomplete_settings"], meta
    assert "v4B_main" not in meta["settings_incomplete"] and "K8_largest_out" not in meta["settings_incomplete"]
    lab = R.C.V4B_LABEL_V61M + ": "
    assert any(lab + "INCOMPLETE: " + R.AX_EXDAY in x for x in txt.splitlines()), txt[-2000:]
    t = pd.read_csv(out / "ax_readings.csv").set_index("reading")
    ex = t.loc["2015-04-24 excluded (reported, decides nothing)"]
    assert bool(ex.incomplete) and str(ex.note).startswith("INCOMPLETE (CF6)"), t
    assert not t.incomplete.loc[["9.4 (decides)", "K8 AX setting (reported, decides nothing)"]].any(), t
    assert meta["ax_known_answer_label"] == "" and meta["final"]["ax_known_answer_label"] == ""
    assert progress(out)["state"] == "done"

def test_a5_f9_resume_without_syn():
    """Review of A5, F9: a v61M dry run started by run_s1.sh without --syn records the combined study (study_for);
    the same command resumes it (at 22701f6d plus the A5 patch the CF6 check read the A2 study and refused); a start
    that reads a changed study is refused before any output, and the message names --syn."""
    if not DRY_FAKE_V61M.exists():
        print("SKIP test_a5_f9_resume_without_syn: no", DRY_FAKE_V61M)
        return
    if not Path(R.SYN_V61M).exists():
        print("SKIP test_a5_f9_resume_without_syn: no", R.SYN_V61M)
        return
    w = _clone_here(TMP / "repo_f9")
    out = TMP / "f9_out"
    if out.exists():
        shutil.rmtree(out)
    rc, p = _session_then_term(w, DRY_FAKE_V61M, out)                      # 1: started without --syn
    assert rc == 143, (rc, p.text()[-2000:])
    m1 = json.loads((out / "run_meta.json").read_text())
    s1 = m1["sessions"][0]
    assert s1["amendments_md5"] == R.SYN_V61M_MD5["amendments.json"], s1
    assert s1["study_md5"] == R.SYN_V61M_MD5["replicates_partial.jsonl"], s1
    assert f"study (A5): {R.SYN_V61M}" in p.text(), p.text()[-2000:]
    rc, p = _session_then_term(w, DRY_FAKE_V61M, out)                      # 2: the same command resumes
    assert rc == 143, (rc, p.text()[-2000:])
    m2 = json.loads((out / "run_meta.json").read_text())
    assert len(m2["sessions"]) == 2 and m2["sessions"][0] == s1
    changed = fresh("f9_changed_study")                                    # 3: a changed study is refused
    am = json.loads((Path(R.SYN_V61M) / "amendments.json").read_text())
    am["calibrated"] = am["calibrated"][:-1]
    (changed / "amendments.json").write_text(json.dumps(am))
    shutil.copy(Path(R.SYN_V61M) / "replicates_partial.jsonl", changed / "replicates_partial.jsonl")
    snap = {q: q.read_bytes() for q in out.rglob("*") if q.is_file()}
    r = subprocess.run(["bash", str(w / "run_s1.sh"), "--dry-run", str(DRY_FAKE_V61M), str(out), "--dry-run-option",
                        "D", "--controls", "K2_n100", "--workers", "2", "--syn", str(changed)], cwd=TMP, env=ENV,
                       capture_output=True, text=True)
    txt = r.stdout + r.stderr
    assert r.returncode == 1 and "refused by s1_runctl.py before any output" in txt, txt[-2000:]
    assert "amendments_md5: " in txt and "study_md5: " not in txt and "give the --syn of the first session" in txt, \
        txt[-2000:]
    after = {q: q.read_bytes() for q in out.rglob("*") if q.is_file()}
    assert after == snap, sorted(str(q) for q in set(after) ^ set(snap)) or "a file changed"


def test_cf6_kernel_mismatch_stops():
    """F3: a worker that maps another ETAS kernel than the main process stops the run."""
    ctl.RUN.reset()
    ctl.RUN.kernel = ("09:7f:1", "a" * 32)
    try:
        ctl.task_info(dict(pid=1, kernel=["09:7f:1", None]))
        assert ctl.task_done("S", "main", TMP / "x.json", dict(rows=[]))      # same mapped file: fine
        ctl.task_info(dict(pid=2, kernel=["09:7f:2", "b" * 32]))
        try:
            ctl.task_done("S", "main", TMP / "x.json", dict(rows=[]))
            raise AssertionError("no error")
        except RuntimeError as e:
            assert "another ETAS kernel" in str(e)
    finally:
        ctl.RUN.reset()


# ------------------------------------------------------------------ F6: memory
def test_cf6_memory_hold():
    """F6: no task is handed to the pool while MemAvailable is below the threshold; holding and resuming are logged;
    the threshold is max(MEM_FLOOR_GIB, 1.2 x the largest task peak)."""
    ctl.RUN.reset()
    logs = []
    ctl.RUN.say = logs.append
    keep = ctl.mem_available_gib
    release = time.time() + 2.5
    ctl.mem_available_gib = lambda: 10.0 if time.time() < release else 500.0
    got = []
    pool = R.TaskPool(2)
    try:
        for _ in range(3):
            pool.add(_stamp, 0.05, lambda r, c: got.append(r), 1)
        pool.drain(timeout=1.0)
    finally:
        pool.close()
        ctl.mem_available_gib = keep
    assert len(got) == 3 and min(got) >= release, (got, release)
    assert logs[0].startswith("memory: holding task submission") and "40 GiB" in logs[0], logs
    assert logs[-1].startswith("memory: resuming task submission"), logs
    assert ctl.RUN.mem["holds"] == 1 and ctl.RUN.mem["held_s"] >= 2.0
    assert ctl.hold_threshold_gib() == ctl.MEM_FLOOR_GIB == 40.0
    ctl.RUN.mem["largest_MiB"] = 50 * 1024
    assert abs(ctl.hold_threshold_gib() - 60.0) < 1e-9
    ctl.RUN.reset()


def test_cf6_peak_rss_per_task():
    """F6: each task's peak RSS is measured from its own start (clear_refs): a 300 MiB task, then a small task in the
    same worker; progress.json reports the largest task."""
    od = fresh("rss")
    ctl.RUN.reset()
    ctl.RUN.out = od
    infos = []
    prog = R.Progress(od, 1, ["S"])
    prog.stage("S", "main", 2, 0)
    pool = R.TaskPool(1)
    pool.cap = 1

    def cb(r, c):
        infos.append(dict(ctl.RUN.last))
        ctl.task_done("S", "main", od / f"t{len(infos)}.json", dict(rows=[]))
        prog.task("S", "main", c, 1.0)
    try:
        pool.add(_alloc, 300, cb, 2)
        pool.add(_alloc, 0, cb, 1)
        pool.drain(timeout=1.0)
    finally:
        pool.close()
    prog.close()
    a, b = infos
    assert a["pid"] == b["pid"] and a["peak_rss_MiB"] >= 300 and b["peak_rss_MiB"] < a["peak_rss_MiB"] - 250, infos
    pj = progress(od)
    assert pj["memory"]["largest_task_peak_MiB"] == a["peak_rss_MiB"] and len(pj["memory"]["recent_tasks"]) == 2
    assert pj["rate"]["tasks_run_this_session"] == 2 and pj["rate"]["tasks_done_per_h"] > 0
    assert len((od / ctl.TASK_LOG).read_text().splitlines()) == 2
    ctl.RUN.reset()


def main(names=()):
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)
             and (not names or k in names)]
    bad = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f"OK   {t.__name__} ({time.time() - t0:.1f} s)", flush=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print("FAIL", t.__name__, repr(e)[:1500], flush=True)
    print("ALL OK" if not bad else f"{bad} FAILED")
    return bad == 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--driver":
        run_driver(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(0 if main(sys.argv[1:]) else 1)
