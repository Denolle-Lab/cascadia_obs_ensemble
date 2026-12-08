#!/usr/bin/env python3
"""S1 code fix CF6 (RULES 17; review of CF5, verify/CF5 findings F1-F7): run control of the S1 runner (s1_run.py) for a
long detached run. Nothing here changes a computed value. It decides when a run may start or resume, how it stops and
fails, how files reach the disk, which cached files are trusted, and what a monitor can read.

- Sessions (F3). Every start appends a record to run_meta.json["sessions"]: time, host, pid, pgid, git sha, md5 of each
  S1 code file (s1_*.py, run_s1.sh, pb_common.py), of the ETAS kernel source and of the built .so, of the rules, of
  amendments.json, of the synthetic study, of the segment axes and of the inputs, the Monte Carlo sizes, and the Python
  and library versions. A resume whose record differs from the first session's in a compared key (COMPARED) is refused
  with a labelled message; the first record is never changed. The main process loads the kernel before the pool forks;
  the workers report the kernel they have mapped, and another one stops the run.
- Lock (F2). OUT/.s1_run.lock is held with flock for the whole run, with pid, pgid, host and start written in it. A
  second runner on the same folder is refused. The forked workers share the lock, so it is free only when they are gone.
- Stop (F2). SIGTERM and SIGINT in the main process: log, progress state "stopped", workers terminated, exit 128 + the
  signal. Workers die with the main process, SIGKILL included (prctl PR_SET_PDEATHSIG, then a check of os.getppid()).
  Stop a run with: kill -TERM -- -<PGID>   (PGID in progress.json, in the lock file and in the first log line).
- Failure (F1). An exception in the main process is logged at once with the run label; progress.json says "failed";
  pending tasks are dropped and the workers terminated without waiting for running tasks (a resume recomputes them).
- Disk (F4). Result files and tables go to a temporary file, which is fsynced, renamed, and the folder fsynced. On a
  resume every cached result file is parsed; an empty or unreadable one is moved to OUT/quarantine/ (never deleted),
  logged and recomputed. The inventory is built in inventory.partial and renamed when complete.
- Task errors (F5). A task whose exception was caught in the worker is not cached: it goes to OUT/errors.jsonl and to
  the log, and is retried once on the next resume (MAX_ATTEMPTS). A setting decided without such a task is flagged
  INCOMPLETE in run_meta.json and in the log. Designed outcome rows (DESIGNED_ERRORS) are results and are cached.
- Memory (F6). Each task's peak RSS (VmHWM after writing 5 to /proc/self/clear_refs) goes to progress.json and
  OUT/task_log.jsonl. No task is handed to the pool while MemAvailable is below max(MEM_FLOOR_GIB, MEM_PEAK_FACTOR x the
  largest task peak measured in this session); holding and resuming are logged.
- Monitor (F7). progress.json carries state, pid, pgid, host, MemAvailable, run and session start and measured rates.

CLI (run_s1.sh, before the log is touched): python s1_runctl.py --check OUT --md5 MD5 [--syn DIR] [--label L]
refuses a folder held by another runner or a resume at other code or inputs (exit 1).
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEM_FLOOR_GIB = 40.0                # F6: no task is handed to the pool while MemAvailable is below this (GiB) ...
MEM_PEAK_FACTOR = 1.2               # ... or below this factor x the largest task peak RSS measured in the session
HOLD_POLL_S = 5.0                   # seconds between two memory checks while nothing of ours runs
HOLD_LOG_EVERY = 600.0              # seconds between two "still holding" log lines
MAX_ATTEMPTS = 2                    # F5: a task that raised in 2 sessions is not run again (its setting is INCOMPLETE)
DESIGNED_ERRORS = ("ETAS fit failed", "capped or too small", "fit failed")     # outcome rows of the rules, cached
LOCK, ERRORS, TASK_LOG, QUARANTINE = ".s1_run.lock", "errors.jsonl", "task_log.jsonl", "quarantine"
OTHER_CODE = (HERE.parent / "11_paper_plan" / "pb_common.py",)                   # imported by s1_common
# keys of a session record that must equal the first session's for a resume (F3)
COMPARED = ("git", "code_md5", "kernel_src_md5", "kernel_so_md5", "rules_md5", "amendments_md5", "study_md5",
            "segment_axes_md5", "input_md5", "families_md5", "v61_md5", "sizes", "python", "libs")
CHECK_SKIPS = ("sizes", "families_md5", "v61_md5")   # not known to the --check of run_s1.sh; s1_run.py compares them
RECENT = 32                         # tasks listed in progress.json memory.recent_tasks
PR_SET_PDEATHSIG = 1
_exit = os._exit                    # tests replace it


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def _say(msg):
    print(f"[{now()}] {msg}", flush=True)


def md5(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Run:
    """State of the run in the main process (one per process)."""

    def __init__(self):
        self.lock_fd = None
        self.reset()

    def reset(self):
        if self.lock_fd is not None:                    # tests: release the lock of an earlier run in this process
            try:
                os.close(self.lock_fd)
            except OSError:
                pass
        self.lock_fd = None
        self.started = False        # lock held and session accepted
        self.out = self.meta = self.meta_f = self.dump = self.pool = self.prog = None
        self.say, self.label = _say, ""
        self.session = self.first = None
        self.fails = {}             # rel path -> [errors.jsonl entries] (all sessions)
        self.failed = {}            # (setting, stage) -> {rel}: raised in this session
        self.carried = {}           # (setting, stage) -> {rel}: raised MAX_ATTEMPTS times, not run again
        self.quarantined = []
        self.paths = {}             # rel path -> absolute path of a task file that raised
        self.last = None            # info of the task whose callback runs
        self.state, self.error, self.stop_signal, self.aborting = "running", "", None, False
        self.mem = dict(largest_MiB=0.0, largest_task="", by_setting={}, recent=[], holding=False, holds=0,
                        held_s=0.0, hold_since=None, last_hold_log=0.0)
        self.kernel = None          # (dev:inode, md5) of the kernel mapped in the main process
        self.kernel_workers = set()
        self.tasks_run = 0
        self.t0 = time.time()

    def line(self, text):
        """A log line without time stamp (traceback lines), with the run label."""
        print((f"{self.label}: " if self.label else "") + text, flush=True)


RUN = Run()


def attach(pool, prog):
    RUN.pool, RUN.prog = pool, prog


# ------------------------------------------------------------------ disk (F4)
def fsync_dir(d):
    fd = os.open(str(d), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_file(p):
    fd = os.open(str(p), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_atomic(path, data):
    """Write text (or call data(tmp_path)) to a temporary file next to path, fsync it, rename it over path and fsync
    the folder: after a stop or a power loss path is the old file or the new one, whole."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        if callable(data):
            data(tmp)
        else:
            tmp.write_text(data)
        fsync_file(tmp)
        os.replace(tmp, path)
        fsync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _out_of(f: Path) -> Path:
    """The output folder of a result file (RUN.out, else the nearest parent holding runs/ or run_meta.json)."""
    if RUN.out is not None:
        return Path(RUN.out)
    for p in f.parents:
        if (p / "runs").is_dir() or (p / "run_meta.json").exists():
            return p
    return f.parent


def _rel(f) -> str:
    f = Path(f)
    try:
        return str(f.relative_to(_out_of(f)))
    except ValueError:
        return str(f)


def quarantine(p, why):
    """Move a file or folder to OUT/quarantine/ (never deleted), log it."""
    p = Path(p)
    out = _out_of(p)
    rel = _rel(p)
    dest = out / QUARANTINE / f"{rel}.{time.strftime('%Y%m%dT%H%M%S')}.{os.getpid()}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(p, dest)
    fsync_dir(dest.parent)
    fsync_dir(p.parent)
    RUN.quarantined.append(dict(file=rel, to=str(dest.relative_to(out)), why=why, time=now()))
    RUN.say(f"quarantine: {rel} moved to {dest.relative_to(out)} ({why}); it is recomputed (CF6)")
    return dest


def is_exception(res) -> bool:
    """A result dict of a task whose exception was caught in the worker (not a designed outcome row)."""
    return isinstance(res, dict) and "error" in res and str(res["error"]) not in DESIGNED_ERRORS


def cached(f) -> bool:
    """F4: a task result file counts as done only if it parses as a JSON object that is not an exception result;
    otherwise it goes to quarantine and the task is recomputed."""
    f = Path(f)
    if not f.exists():
        return False
    why = ""
    try:
        r = json.loads(f.read_text())
        if not isinstance(r, dict):
            why = "not a JSON object"
        elif is_exception(r):
            why = "an exception result (not a designed outcome)"
    except (ValueError, UnicodeDecodeError, OSError) as e:
        why = f"unreadable: {type(e).__name__}: {str(e)[:120]}" if f.stat().st_size else "empty file"
    if why:
        quarantine(f, why)
        return False
    return True


def partial_dir(final: Path) -> Path:
    """F4: the temporary folder in which a table set is built (an older one goes to quarantine)."""
    final = Path(final)
    part = final.with_name(final.name + ".partial")
    for p, why in ((part, "partial folder of a stopped session"), (final, "folder without its complete tables")):
        if p.exists():
            quarantine(p, why)
    part.mkdir(parents=True)
    return part


def publish_dir(part: Path, final: Path):
    """F4: fsync the tables of a finished partial folder and rename it to its final name."""
    for f in Path(part).iterdir():
        if f.is_file():
            fsync_file(f)
    fsync_dir(part)
    os.rename(part, final)
    fsync_dir(Path(final).parent)


def _stray_tmp(out: Path):
    """Temporary files of a write stopped by SIGKILL or a power loss go to quarantine (never deleted)."""
    for p in sorted(Path(out).rglob(".*.tmp")):
        if QUARANTINE not in p.relative_to(out).parts and p.is_file():
            quarantine(p, "temporary file of an interrupted write")


# ------------------------------------------------------------------ sessions (F3)
def code_md5s() -> dict:
    files = sorted(HERE.glob("s1_*.py")) + [HERE / "run_s1.sh", *OTHER_CODE]
    return {f.name: md5(f) for f in files if f.is_file()}


def _maps_entry(name="s1_etas_kernel"):
    for line in open("/proc/self/maps"):
        w = line.split(maxsplit=5)
        if len(w) == 6 and name in w[5]:
            return w[3], int(w[4]), w[5].strip()
    return None


def mapped_kernel():
    """(dev:inode, md5) of the ETAS kernel mapped in this process; md5 None if the file on disk is no longer that
    inode (replaced after loading). None if no kernel is mapped."""
    e = _maps_entry()
    if e is None:
        return None
    dev, ino, path = e
    key = f"{dev}:{ino}"
    if path.endswith("(deleted)"):
        return key, None
    try:
        st = os.stat(path)
        same = st.st_ino == ino and f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}" == dev
        h = md5(path) if same else None
        if h and os.stat(path).st_ino != ino:
            h = None
    except OSError:
        h = None
    return key, h


def _git_sha():
    return subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _md5_or_none(p):
    return md5(p) if p and Path(p).is_file() else None


def inputs_of(catalog_md5, families=None, v61=None) -> dict:
    """Input md5s of a session: the catalog, and the families file and v6.1 catalog when the run reads them."""
    return dict(input_md5=catalog_md5, families_md5=_md5_or_none(families), v61_md5=_md5_or_none(v61))


def session_record(sha, sizes, syn, inputs) -> dict:
    """The record of this start (F3). Loads the ETAS kernel in this process (built if needed), so that every forked
    worker maps the kernel whose md5 is recorded here."""
    import numpy
    import pandas
    import scipy
    import s1_common as C
    import s1_etas as E
    E.lib()
    so = Path(E._lib._name)
    mk = mapped_kernel()
    syn = Path(syn) if syn else None
    rec = dict(start=now(), host=socket.gethostname(), pid=os.getpid(), pgid=os.getpgid(0), git=sha,
               code_md5=code_md5s(), kernel_src_md5=md5(HERE / "s1_etas_kernel.c"), kernel_so=str(so),
               kernel_so_md5=md5(so), kernel_so_mapped=mk[0] if mk else None,
               kernel_so_md5_mapped=mk[1] if mk else None, kernel_so_md5_workers=[],
               rules_md5=md5(HERE / "RULES_catalog_tests.md"),
               amendments_md5=_md5_or_none(syn / "amendments.json") if syn else None,
               study_md5=_md5_or_none(syn / "replicates_partial.jsonl") if syn else None,
               segment_axes_md5=_md5_or_none(C.PB.AXES_FILE), sizes=sizes, python=sys.version.split()[0],
               libs=dict(numpy=numpy.__version__, scipy=scipy.__version__, pandas=pandas.__version__),
               executable=sys.executable, argv=sys.argv[1:])
    rec.update(inputs)
    return rec


def differences(first, rec, skip=()) -> list:
    bad = []
    for k in COMPARED:
        if k in skip:
            continue
        a, b = first.get(k), rec.get(k)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            ks = sorted(x for x in set(a) | set(b) if a.get(x) != b.get(x))
            bad.append(f"{k}: " + ", ".join(f"{x} {a.get(x)} -> {b.get(x)}" for x in ks))
        else:
            bad.append(f"{k}: {a} -> {b}")
    return bad


def refusal(out, first, bad) -> str:
    syn = ""
    if any(b.startswith(("amendments_md5", "study_md5")) for b in bad):     # A5 (review F9): name the option
        syn = ("; the synthetic study differs from the first session's: give the --syn of the first session (a v61M "
               "input reads the study s1_run.study_for picks, which run_s1.sh hands to this check; the first "
               f"session's options: {' '.join(first.get('argv') or []) or 'none recorded'})")
    return (f"refusing to resume (CF6, F3): {out} holds a run started {first.get('start')} at commit "
            f"{str(first.get('git'))[:8]}, and this start differs from that first session in: " + "; ".join(bad) +
            f". A resume must run the same code and inputs: restart from a clean clone at commit {first.get('git')} "
            "(same S1_BUILD kernel, same inputs), or use a new output folder" + syn)


def read_meta(meta_f) -> dict:
    """run_meta.json of a resumed folder ({} if absent); an unreadable one refuses the run (the session record is lost,
    so the cached results cannot be checked)."""
    meta_f = Path(meta_f)
    if not meta_f.exists():
        return {}
    try:
        meta = json.loads(meta_f.read_text())
        if isinstance(meta, dict):
            return meta
    except (ValueError, UnicodeDecodeError):
        pass
    raise SystemExit(f"refusing to run (CF6, F4): {meta_f} is unreadable, so the session record of the cached results "
                     "is lost; use a new output folder")


# ------------------------------------------------------------------ lock (F2)
def _lock_text(p) -> str:
    try:
        return Path(p).read_text().strip()[:300] or "no holder written"
    except OSError:
        return "unreadable"


def probe_lock(out) -> str:
    """'' if no runner holds OUT, else the holder written in the lock file. Creates nothing."""
    p = Path(out) / LOCK
    if not p.exists():
        return ""
    fd = os.open(str(p), os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return ""
    except OSError:
        return _lock_text(p)
    finally:
        os.close(fd)


def lock_refusal(out, held) -> str:
    return (f"refusing to run (CF6, F2): another runner holds {out} ({held}); one runner per output folder. Stop it "
            "with kill -TERM -- -<PGID> and wait until its processes are gone")


def acquire_lock(out):
    p = Path(out) / LOCK
    fd = os.open(str(p), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise SystemExit(lock_refusal(out, _lock_text(p)))
    RUN.lock_fd = fd


def _write_lock_info(rec):
    fd = RUN.lock_fd
    txt = json.dumps(dict(pid=rec["pid"], pgid=rec["pgid"], host=rec["host"], start=rec["start"],
                          stop=f"kill -TERM -- -{rec['pgid']}"))
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, txt.encode())
    os.fsync(fd)


# ------------------------------------------------------------------ signals (F1, F2)
class RunStopped(BaseException):
    def __init__(self, signum):
        super().__init__(f"signal {signal.Signals(signum).name}")
        self.signum = signum


def _on_signal(signum, frame):
    first = RUN.stop_signal is None
    if first:
        RUN.stop_signal = signum
    if first and not RUN.aborting:
        raise RunStopped(signum)


def install_signals():
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, _on_signal)


def die_with_parent():
    """prctl(PR_SET_PDEATHSIG, SIGKILL): the kernel kills this process when the thread that forked it ends (the main
    thread of the runner forks the workers), SIGKILL of the runner included."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")


def worker_init(parent_pid):
    """Initializer of a pool worker: default SIGTERM (dies at once), SIGINT ignored (the main process stops the run),
    killed with its parent; if the parent is already gone, exit."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    die_with_parent()
    if os.getppid() != parent_pid:
        os._exit(1)
    _K.clear()
    _worker_kernel()


def child_guard():
    """preexec_fn of a subprocess of the main process (s1_epochs.py): killed with the main process."""
    ppid = os.getpid()

    def f():
        die_with_parent()
        if os.getppid() != ppid:
            os._exit(1)
    return f


# ------------------------------------------------------------------ worker side (F6, F3)
_K = {}


def _worker_kernel():
    if "k" not in _K:
        E = sys.modules.get("s1_etas")
        if E is not None and getattr(E, "_lib", None) is not None:
            _K["k"] = mapped_kernel()
    return _K.get("k")


def _clear_refs():
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")                       # resets VmHWM (peak RSS) to the current RSS
    except OSError:
        pass


def _vmhwm_mib():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


def timed(fn, args):
    """Worker side of the pool: the task's result, the CPU seconds spent on it and an info dict (pid, wall seconds,
    peak RSS of the task in MiB, the kernel this worker maps)."""
    _clear_refs()
    c0, w0 = time.process_time(), time.time()
    r = fn(args)
    cpu = time.process_time() - c0
    k = _worker_kernel()
    return r, cpu, dict(pid=os.getpid(), cpu_s=round(cpu, 2), wall_s=round(time.time() - w0, 2),
                        peak_rss_MiB=_vmhwm_mib(), kernel=list(k) if k else None)


# ------------------------------------------------------------------ memory (F6)
def mem_available_gib() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("inf")


def hold_threshold_gib() -> float:
    return max(MEM_FLOOR_GIB, MEM_PEAK_FACTOR * RUN.mem["largest_MiB"] / 1024)


def hold(n_running, n_ready) -> bool:
    """True while no task may be handed to the pool (MemAvailable below the threshold); logs holding and resuming."""
    m = RUN.mem
    avail, thr, t = mem_available_gib(), hold_threshold_gib(), time.time()
    if avail < thr:
        if not m["holding"]:
            m.update(holding=True, holds=m["holds"] + 1, hold_since=t, last_hold_log=t)
            RUN.say(f"memory: holding task submission: MemAvailable {avail:.1f} GiB < {thr:.1f} GiB (max of "
                    f"{MEM_FLOOR_GIB:g} GiB and {MEM_PEAK_FACTOR:g} x the largest task peak, {m['largest_MiB']:.0f} "
                    f"MiB); {n_running} tasks running, {n_ready} ready (CF6)")
        elif t - m["last_hold_log"] >= HOLD_LOG_EVERY:
            m["last_hold_log"] = t
            RUN.say(f"memory: still holding after {t - m['hold_since']:.0f} s: MemAvailable {avail:.1f} GiB < "
                    f"{thr:.1f} GiB; {n_running} tasks running, {n_ready} ready (CF6)")
        return True
    if m["holding"]:
        held = t - m["hold_since"]
        m.update(holding=False, held_s=m["held_s"] + held, hold_since=None)
        RUN.say(f"memory: resuming task submission after {held:.0f} s: MemAvailable {avail:.1f} GiB >= {thr:.1f} GiB "
                f"(CF6)")
    return False


def idle(timeout):
    """Called when no task of ours runs: wait a little while submission is held, so the loop does not spin."""
    if RUN.mem["holding"]:
        time.sleep(min(HOLD_POLL_S, timeout or HOLD_POLL_S))


# ------------------------------------------------------------------ task results (F5, F6, F3)
def task_info(info):
    RUN.last = info


def _append(path, obj, sync=False):
    with open(path, "a") as fh:
        fh.write(json.dumps(obj, default=str) + "\n")
        fh.flush()
        if sync:
            os.fsync(fh.fileno())


def _check_kernel(info):
    k = info.get("kernel")
    if not k or RUN.kernel is None:
        return
    key, h = k
    if key == RUN.kernel[0]:
        h = RUN.kernel[1]                       # the same mapped file as the main process
    if h != RUN.kernel[1]:
        raise RuntimeError(f"worker {info.get('pid')} maps another ETAS kernel ({key}, md5 {h}) than the main process "
                           f"({RUN.kernel[0]}, md5 {RUN.kernel[1]}): two code versions in one run (CF6, F3)")
    if h not in RUN.kernel_workers:
        RUN.kernel_workers.add(h)
        if RUN.session is not None:
            RUN.session["kernel_so_md5_workers"] = sorted(RUN.kernel_workers)
            if RUN.dump and RUN.meta is not None:
                RUN.dump(RUN.meta, RUN.meta_f)


def task_done(setting, stage, f, res) -> bool:
    """Called by the saving callback of every task (main, calib, seed_spread) with the result dict. Records memory and
    the task log line; returns False for an exception result, which is logged and written to errors.jsonl instead of
    being cached (F5)."""
    info, RUN.last = RUN.last or {}, None
    _check_kernel(info)
    rel = _rel(f)
    mib = info.get("peak_rss_MiB")
    m = RUN.mem
    exc = is_exception(res)
    rec = dict(time=now(), setting=setting, stage=stage, file=rel, pid=info.get("pid"), cpu_s=info.get("cpu_s"),
               wall_s=info.get("wall_s"), peak_rss_MiB=mib,
               outcome="exception" if exc else (str(res.get("error")) if isinstance(res, dict) and "error" in res
                                                else "ok"))
    if mib is not None:
        if mib > m["largest_MiB"]:
            m["largest_MiB"], m["largest_task"] = mib, f"{setting} {stage} {rel}"
        bs = m["by_setting"].setdefault(setting, {})
        bs[stage] = max(bs.get(stage, 0.0), mib)
    m["recent"] = (m["recent"] + [rec])[-RECENT:]
    RUN.tasks_run += 1
    if RUN.out is not None:
        _append(Path(RUN.out) / TASK_LOG, rec)
    if exc:
        _failed(setting, stage, f, res)
        return False
    return True


def _failed(setting, stage, f, res):
    rel = _rel(f)
    n = len(RUN.fails.get(rel, [])) + 1
    err = str(res.get("error", ""))
    e = dict(time=now(), session=len((RUN.meta or {}).get("sessions", [])), setting=setting, stage=stage, file=rel,
             attempt=n, error=err[-1500:])
    _append(_out_of(Path(f)) / ERRORS, e, sync=True)
    RUN.fails.setdefault(rel, []).append(e)
    RUN.failed.setdefault((setting, stage), set()).add(rel)
    RUN.paths[rel] = str(Path(f).resolve())
    last = [x for x in err.strip().splitlines() if x.strip()][-1:] or [""]
    RUN.say(f"ERROR in a task (exception, not cached): {setting} {stage} {rel}, attempt {n} of {MAX_ATTEMPTS}: "
            f"{last[0][:200]}; " + ("retried once on the next resume" if n < MAX_ATTEMPTS else
                                    "not retried again: the setting stays INCOMPLETE") + " (errors.jsonl, CF6)")


def load_errors(out):
    RUN.fails = {}
    p = Path(out) / ERRORS
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue                        # a line cut by a power loss
            RUN.fails.setdefault(e["file"], []).append(e)


def runnable(f) -> bool:
    """F5: False for a task that raised in MAX_ATTEMPTS sessions; it is not run again and its setting is INCOMPLETE."""
    rel = _rel(f)
    fl = RUN.fails.get(rel, [])
    RUN.paths[rel] = str(Path(f).resolve())
    if len(fl) >= MAX_ATTEMPTS:
        key = (fl[-1]["setting"], fl[-1]["stage"])
        if rel not in RUN.carried.get(key, set()):
            RUN.carried.setdefault(key, set()).add(rel)
            RUN.say(f"task {key[0]} {key[1]} {rel} raised in {len(fl)} sessions: not run again; the setting is "
                    "INCOMPLETE (CF6)")
        return False
    if fl:
        RUN.say(f"retrying task {fl[-1]['setting']} {fl[-1]['stage']} {rel} (attempt {len(fl) + 1} of "
                f"{MAX_ATTEMPTS}) (CF6)")
    return True


def incomplete(setting) -> dict:
    """{stage: [files]} of the tasks of a setting that raised and have no result file."""
    d = {}
    for (s, st), rels in list(RUN.failed.items()) + list(RUN.carried.items()):
        if s == setting:
            for r in rels:
                p = Path(RUN.paths[r]) if r in RUN.paths else Path(RUN.out or ".") / r
                if not p.exists():
                    d.setdefault(st, set()).add(r)
    return {k: sorted(v) for k, v in sorted(d.items())}


def flag(setting, res=None) -> bool:
    """F5: mark a setting's decision INCOMPLETE when a task of the setting raised (res['incomplete'] and, for every
    setting, run_meta.json settings_incomplete) and log it."""
    inc = incomplete(setting)
    if res is not None:
        res["incomplete"] = bool(inc)
        if inc:
            res["incomplete_tasks"] = inc
    if RUN.meta is not None:
        si = RUN.meta.setdefault("settings_incomplete", {})
        if inc:
            si[setting] = inc
        else:
            si.pop(setting, None)
    if inc:
        n = sum(len(v) for v in inc.values())
        RUN.say(f"INCOMPLETE: {setting} is decided without {n} task(s) that raised an exception "
                f"({', '.join(f'{k} {len(v)}' for k, v in inc.items())}; errors.jsonl): its verdict is not a result "
                "until they are recomputed (CF6)")
    return bool(inc)


def mark_incomplete(K):
    """controls_verdicts.csv: a column 'incomplete' when a control is INCOMPLETE (absent otherwise)."""
    si = (RUN.meta or {}).get("settings_incomplete", {})
    if len(K) and "control" in K and set(si) & set(K.control):
        K = K.copy()
        K["incomplete"] = K.control.isin(list(si))
    return K


def final_flags(fin):
    si = (RUN.meta or {}).get("settings_incomplete", {})
    fin["incomplete_settings"] = sorted(si)
    if si:
        RUN.say(f"INCOMPLETE settings: {', '.join(sorted(si))} (CF6; see run_meta.json settings_incomplete)")


# ------------------------------------------------------------------ progress (F7)
def progress_extra(sm=None, t0=None) -> dict:
    R, m = RUN, RUN.mem
    pgid = os.getpgid(0)
    d = dict(state=R.state, pid=os.getpid(), pgid=pgid, host=socket.gethostname(),
             stop_command=f"kill -TERM -- -{pgid}",
             run_started=(R.first or {}).get("start"), session=len((R.meta or {}).get("sessions", [])) or None,
             session_started=(R.session or {}).get("start"), MemAvailable_GiB=round(mem_available_gib(), 1))
    if R.error:
        d["error"] = R.error
    if sm:
        wh = (time.time() - t0) / 3600 if t0 else (sm.get("wall_h") or 0.0)
        run_tasks = sm["tasks_done"] - sm["tasks_cached"]
        d["rate"] = dict(cpu_h_per_wall_h=round(sm["cpu_h"] / wh, 2) if wh > 0 else None,
                         tasks_done_per_h=round(run_tasks / wh, 1) if wh > 0 else None,
                         tasks_run_this_session=run_tasks, wall_h=round(wh, 4),
                         note="this session's task pool; cached tasks not counted")
    d["memory"] = dict(hold_threshold_GiB=round(hold_threshold_gib(), 1), floor_GiB=MEM_FLOOR_GIB,
                       peak_factor=MEM_PEAK_FACTOR, holding=m["holding"], holds=m["holds"],
                       held_s=round(m["held_s"] + (time.time() - m["hold_since"] if m["holding"] else 0.0), 1),
                       largest_task_peak_MiB=m["largest_MiB"], largest_task=m["largest_task"],
                       peak_MiB_by_setting=m["by_setting"], recent_tasks=m["recent"],
                       note="peak RSS of each task (VmHWM after clear_refs; shared pages counted); all tasks in "
                            + TASK_LOG)
    d["task_errors"] = dict(exceptions_this_session=sum(len(v) for v in R.failed.values()),
                            not_run_again=sum(len(v) for v in R.carried.values()), quarantined=len(R.quarantined),
                            files=[ERRORS, QUARANTINE + "/"])
    d["kernel_so_md5_workers"] = sorted(R.kernel_workers)
    return d


def _write_progress():
    try:
        if RUN.prog is not None:
            RUN.prog.write(force=True)
        elif RUN.out is not None and RUN.dump is not None:
            RUN.dump(dict(progress="S1 run (CF6): no task pool yet", updated=now(), **progress_extra()),
                     Path(RUN.out) / "progress.json")
    except Exception as e:  # noqa: BLE001  (a full disk must not stop the stop)
        RUN.say(f"could not write progress.json: {type(e).__name__}: {e}")


# ------------------------------------------------------------------ start, stop, failure (F1-F3)
def begin(out, meta, meta_f, *, say, dump, sha, sizes, syn, inputs, label=""):
    """Start a session of the runner on OUT (after the runner's own checks; OUT exists). Holds the lock, refuses a
    resume across code or inputs (F3), appends the session record to meta (written by the runner's next jdump),
    installs the stop handlers, moves stray temporary files to quarantine and reads errors.jsonl."""
    R = RUN
    out = Path(out)
    R.out, R.meta, R.meta_f, R.say, R.dump, R.label = out, meta, Path(meta_f), say, dump, label
    acquire_lock(out)
    if meta and "sessions" not in meta:
        raise SystemExit(f"refusing to resume (CF6, F3): {out} was started before CF6 and has no session record, so "
                         "the code of its cached results cannot be checked; use a new output folder")
    rec = session_record(sha, sizes, syn, inputs)
    first = (meta.get("sessions") or [None])[0]
    if first is not None:
        bad = differences(first, rec)
        if bad:
            raise SystemExit(refusal(out, first, bad))
    meta.setdefault("sessions", []).append(rec)
    R.session, R.first = rec, meta["sessions"][0]
    R.kernel = (rec["kernel_so_mapped"], rec["kernel_so_md5_mapped"])
    meta["settings_incomplete"] = {}
    R.started, R.t0 = True, time.time()
    install_signals()
    _write_lock_info(rec)
    _stray_tmp(out)
    load_errors(out)
    say(f"session {len(meta['sessions'])} (CF6): pid {rec['pid']}, pgid {rec['pgid']}, host {rec['host']}; stop with "
        f"kill -TERM -- -{rec['pgid']}; kernel md5 {rec['kernel_so_md5']}" +
        ("" if len(meta["sessions"]) == 1 else f"; resume of the run started {R.first['start']}, same code and inputs"))
    return rec


def kill_pool(pool) -> int:
    """Terminate the pool's worker processes without waiting for their tasks (SIGTERM, SIGKILL after 5 s)."""
    from multiprocessing.connection import wait as mpwait
    ex = getattr(pool, "ex", None)
    if ex is None:
        return 0
    procs = list((getattr(ex, "_processes", None) or {}).values())

    def alive(p):
        try:
            return not mpwait([p.sentinel], 0)
        except (OSError, ValueError):
            return False
    for p in procs:
        if alive(p):
            try:
                p.terminate()
            except OSError:
                pass
    t = time.time() + 5.0
    while time.time() < t and any(alive(p) for p in procs):
        time.sleep(0.05)
    for p in procs:
        if alive(p):
            try:
                p.kill()
            except OSError:
                pass
    pool.ex = None
    return len(procs)


def abort(e):
    """F1, F2: an exception or a stop signal in the main process. Logs at once (run label), writes progress state
    'failed' or 'stopped', terminates the workers without waiting for running tasks, exits (1, or 128 + signal)."""
    R = RUN
    if R.aborting:
        _exit(1)
    R.aborting = True
    from concurrent.futures.process import BrokenProcessPool
    if isinstance(e, BrokenProcessPool) and R.stop_signal is None:
        time.sleep(0.5)                         # a worker killed by a stop of the process group: let the signal in
    stopped = isinstance(e, RunStopped) or R.stop_signal is not None
    t0 = time.time()
    if stopped:
        sig = signal.Signals(R.stop_signal or e.signum).name
        R.state, R.error = "stopped", f"stopped by {sig}"
        R.say(f"STOPPED by {sig}: terminating the workers now; running tasks are lost and a resume (same command) "
              "recomputes them (CF6)")
    else:
        R.state, R.error = "failed", f"{type(e).__name__}: {e}"[:2000]
        R.say(f"FAILED: {type(e).__name__}: {str(e)[:500]}; terminating the workers now, without waiting for running "
              "tasks; a resume recomputes them (CF6)")
        for part in traceback.format_exception(type(e), e, e.__traceback__):
            for x in part.rstrip("\n").splitlines():
                R.line(x)
    _write_progress()
    n = kill_pool(R.pool)
    R.say(f"{R.state}: {n} workers terminated in {time.time() - t0:.1f} s; exit")
    _write_progress()
    code = 128 + int(R.stop_signal or e.signum) if stopped else 1
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        _exit(code)


def guarded(fn):
    """Wrap the runner's main(): after a session has started, any exception or SystemExit ends through abort (or marks
    the run failed); a normal end writes progress state 'done'."""
    def run():
        try:
            fn()
        except SystemExit as e:
            if RUN.started and not RUN.aborting and e.code not in (0, None):
                RUN.aborting = True
                RUN.state, RUN.error = "failed", str(e.code)[:2000]
                RUN.say(f"FAILED: {e.code} (CF6)")
                _write_progress()
                kill_pool(RUN.pool)
            raise
        except BaseException as e:
            if RUN.started and not RUN.aborting:
                abort(e)
            raise
        if RUN.started and not RUN.aborting:
            RUN.state = "done"
            _write_progress()
    return run


# ------------------------------------------------------------------ CLI: the check of run_s1.sh
def check(out, catalog_md5, syn, label="") -> list:
    """Problems of a start on OUT before anything is written: a runner holding OUT, an unreadable run_meta.json, a
    folder started before CF6, or a first session at other code or inputs. Builds the ETAS kernel if needed."""
    out = Path(out)
    held = probe_lock(out)
    if held:
        return [lock_refusal(out, held)]
    meta_f = out / "run_meta.json"
    try:
        meta = read_meta(meta_f)
    except SystemExit as e:
        return [str(e.code)]
    if not meta:
        return []
    if "sessions" not in meta:
        return [f"refusing to resume (CF6, F3): {out} was started before CF6 and has no session record; use a new "
                "output folder"]
    first = meta["sessions"][0]
    rec = session_record(_git_sha(), None, syn, inputs_of(catalog_md5))
    bad = differences(first, rec, skip=CHECK_SKIPS)
    return [refusal(out, first, bad)] if bad else []


def main(argv=None):
    ap = argparse.ArgumentParser(description="CF6 check of run_s1.sh (no output is written)", allow_abbrev=False)
    ap.add_argument("--check", required=True, metavar="OUT")
    ap.add_argument("--md5", required=True)
    ap.add_argument("--syn", default="/wd1/mdenolle_data/paper_plan/cascade_driven/s1/synthetic")
    ap.add_argument("--label", default="")
    a, _ = ap.parse_known_args(argv)
    bad = check(a.check, a.md5, a.syn)
    pre = f"{a.label}: " if a.label else ""
    for b in bad:
        print(pre + b, flush=True)
    if not bad:
        print(pre + "run control check ok (CF6)", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    raise SystemExit(main())
