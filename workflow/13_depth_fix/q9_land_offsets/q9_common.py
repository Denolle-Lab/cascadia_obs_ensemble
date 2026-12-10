"""Q9 option A step 1 (D-B176, plan EL-206): shared helpers. DRAFT/TEST RUN (region config signed_off: null).

PRIVATE: the picks and associations are I. McBrearty's unpublished v6.3. This code reads them only through the F2a
stage 2 harness and the production v0.5.2 grids (read only) and writes locations only under the scratch folder named
in the run folder's config.json. No data path is written in this file: every path comes from --config.

Offsets enter only as NonLinLoc station delays (LOCDELAY label phase n delay). NLLocLib.c ApplyTimeDelays subtracts the
delay from the observed time (obs_time -= delay), so the residual is obs - OT - TTpred - delay: a positive delay makes
the effective prediction later. A grid late by +c is corrected by delay = -c. Picks are never edited.
"""
import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CFG = None


def load_config(path):
    global CFG
    CFG = json.loads(Path(path).read_text())
    CFG["_path"] = str(Path(path).resolve())
    return CFG


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def json_dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str))


def mem_avail_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576.0
    return 1e9


def cpu_now():
    """user + sys seconds of this process and of its waited-for children."""
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


# ------------------------------------------------------------------------------------------------ obs and controls
def read_blocks(path):
    return [b.strip("\n") for b in Path(path).read_text().split("\n\n") if b.strip()]


def block_id(b):
    return int(b.split("\n")[0].split()[1].split("_")[1])


def block_arrivals(b):
    """[(station, phase)] of one NLLOC_OBS block."""
    return [(l.split()[0], l.split()[4]) for l in b.split("\n")[1:] if l.strip()]


def delay_lines(delays):
    """delays: {(station, phase): delay_s}; one LOCDELAY line each, rounded to 0.1 ms (the hyp Tcorr precision)."""
    return [f"LOCDELAY {s} {p} 1 {d:.4f}" for (s, p), d in sorted(delays.items()) if abs(round(d, 4)) > 0]


def make_control(tmpl, obs, grid_root, out_root, search=None, delays=None, seed=None):
    """Production control text with LOCFILES (obs, grid root, output root) replaced, LOCSEARCH replaced if given, the
    CONTROL seed replaced if given, and the LOCDELAY lines inserted just before LOCGRID. Nothing else changes."""
    out, n_files, n_search, n_grid = [], 0, 0, 0
    for l in tmpl.splitlines():
        if l.startswith("LOCFILES"):
            l = f"LOCFILES {obs} NLLOC_OBS {grid_root} {out_root}"
            n_files += 1
        elif l.startswith("LOCSEARCH") and search:
            l = "LOCSEARCH " + search
            n_search += 1
        elif l.startswith("CONTROL") and seed is not None:
            l = f"CONTROL 1 {seed}"
        elif l.startswith("LOCGRID"):
            n_grid += 1
            out += delay_lines(delays or {})
        out.append(l)
    if n_files != 1 or n_grid != 1 or (search and n_search != 1):
        raise ValueError(f"template: LOCFILES {n_files}, LOCGRID {n_grid}, LOCSEARCH {n_search} lines")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ NLLoc runner
_LOCK = threading.Lock()


def _run_one(job):
    """job = (wd, ctl_text, obs_text, nll). Runs NLLoc in wd; returns (wd, rc, wall_s, cpu_s of the NLLoc process)."""
    wd, ctl, obs, nll = job
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "events.obs").write_text(obs)
    (wd / "nlloc.in").write_text(ctl)
    floor = float(CFG.get("mem_floor_gib", 40)) + 3.0
    while mem_avail_gib() < floor:
        time.sleep(10)
    t0 = time.time()
    with open(wd / "nlloc.log", "w") as fh:
        p = subprocess.Popen([nll, "nlloc.in"], cwd=wd, stdout=fh, stderr=subprocess.STDOUT,
                             env=dict(os.environ, OMP_NUM_THREADS="1"))
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
    rc = p.returncode
    if rc == 0:
        (wd / "done").write_text("")
    return str(wd), rc, time.time() - t0, ru.ru_utime + ru.ru_stime


def run_jobs(jobs, nproc):
    """jobs: [(wd, ctl, obs_text)]; at most nproc NLLoc processes. Returns [(wd, rc, wall, cpu)]."""
    nll = CFG["nll"]
    with ThreadPoolExecutor(max(1, nproc)) as ex:
        res = list(ex.map(_run_one, [(w, c, o, nll) for w, c, o in jobs]))
    bad = [r for r in res if r[1] != 0]
    if bad:
        raise SystemExit(f"NLLoc failed in {len(bad)} jobs, e.g. {bad[:2]}")
    return res


def chunk_blocks(blocks, k):
    """k chunks of consecutive events (the ML hypocentre does not depend on the chunking: VOCT)."""
    n = len(blocks)
    k = max(1, min(k, n))
    return [blocks[i * n // k:(i + 1) * n // k] for i in range(k)]


# ------------------------------------------------------------------------------------------------ hyp parsing
def parse_hyp(path):
    """one NLLoc per-event hyp file -> (event dict, [arrival dicts])."""
    r, arr, on = {}, [], False
    for line in Path(path).read_text(errors="replace").splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "NLLOC":
            r["status"] = re.findall(r'"([^"]*)"', line)[1]
        elif w[0] == "PUBLIC_ID":
            r["ID"] = int(w[1].split("_")[1])
        elif w[0] == "HYPOCENTER":
            r["x"], r["y"], r["z"], r["ot"] = float(w[2]), float(w[4]), float(w[6]), float(w[8])
        elif w[0] == "GEOGRAPHIC":
            r["otime"] = " ".join(w[2:8])
        elif w[0] == "QUALITY":
            r["rms"] = float(w[8])
            r["nphs"] = int(w[10])
            r["gap"] = float(w[12])
        elif w[0] == "SEARCH":
            r["n_eval"] = int(w[5])
        elif w[0] == "STATISTICS":
            r["len3"] = float(w[w.index("Len3") + 1]) if "Len3" in w else np.nan
        elif w[0] == "PHASE" and len(w) > 1 and w[1] == "ID":
            on = True
        elif w[0] == "END_PHASE":
            on = False
        elif on and ">" in line:
            head, calc = line.split(">", 1)
            h, c = head.split(), calc.split()
            arr.append(dict(sta=h[0], phase=h[4], hrmn=h[7], sec=float(h[8]), ttpred=float(c[0]), res=float(c[1]),
                            w=float(c[2]), dist=float(c[6]), tcorr=float(c[11])))
    return r, arr


def event_files(d):
    return sorted(p for p in Path(d).glob("loc.*_v4_*.grid0.loc.hyp"))


def pass_rows(wds, with_arrivals=False):
    """events (and optionally arrivals) of the per-event hyp files of a list of workdirs."""
    ev, arr = [], []
    for wd in wds:
        for f in event_files(wd):
            e, a = parse_hyp(f)
            e["file"] = f.name
            ev.append(e)
            if with_arrivals:
                for x in a:
                    x["ID"] = e["ID"]
                arr += a
    return (ev, arr) if with_arrivals else ev


def concat_hyps(wds, out):
    """one concatenated hyp file of the per-event hyp files of several workdirs, sorted by file name (the production
    concat_tile_hyps order for one workdir)."""
    files = sorted((f for wd in wds for f in event_files(wd)), key=lambda f: f.name)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fo:
        for f in files:
            fo.write(f.read_text(errors="replace").rstrip("\n") + "\n\n")
    return len(files)


def zero_tcorr_copy(src, dst):
    """copy of a hyp file in which each arrival's Tcorr (12th value after '>') is 0. Lines with Tcorr already 0 are
    copied byte for byte. Returns the number of lines changed. Used for the Loc2ssst inputs: Loc2ssst adds Tcorr back to
    the residual (Loc2ssst.c get_ssst_value: residual + delay), which would fold the delay into the path-scaled term
    (D-B128) instead of leaving it a constant of every pass."""
    out, on, n = [], False, 0
    for ln in open(src, errors="replace"):
        if ln.startswith("PHASE ID"):
            on = True
        elif ln.startswith("END_PHASE"):
            on = False
        elif on and ">" in ln:
            head, calc = ln.rstrip("\n").split(">", 1)
            t = calc.split()
            if float(t[11]) != 0.0:
                t[11] = "0.0000"
                ln = head + ">  " + "  ".join(t) + "\n"
                n += 1
        out.append(ln)
    Path(dst).write_text("".join(out))
    return n


# ------------------------------------------------------------------------------------------------ stations, delays
def tile_stations(obs_path):
    return sorted({s for b in read_blocks(obs_path) for s, _ in block_arrivals(b)})


def land_stations(stations):
    """RULES_q9a1 section 3: land = inventory sensor elevation >= 0 m (the inventory stage 1b reads,
    station_leg/sl_common.inventory). Returns (land list, table rows)."""
    sys.path.insert(0, CFG["station_leg_code"])
    import sl_common as C
    inv = C.inventory()
    rows = []
    for s in stations:
        e = inv.loc[inv.sta == s, "elev_m"].astype(float).unique()
        if len(e) != 1:
            raise SystemExit(f"{s}: {len(e)} distinct inventory elevations")
        st = C.station(s)
        rows.append(dict(station=s, elev_m=float(e[0]), land_rule=bool(e[0] >= 0.0), stage1b_domain_land=bool(st.land)))
    return [r["station"] for r in rows if r["land_rule"]], rows


def arm_offsets(arm, land):
    """{(station, phase): grid offset c in s, positive = grid late} of an arm (RULES_q9a1 section 3)."""
    if arm == "base":
        return {}
    if arm == "M3":
        return {(s, p): float(v) for s, d in CFG["measured_offsets_s"].items() if not s.startswith("_")
                for p, v in d.items()}
    dr = CFG["draw"]
    rng = np.random.default_rng(int(dr["seeds"][arm]))
    u = rng.uniform(-1.0, 1.0, len(land))
    sp, ss = (dr["null_scale_s"], dr["null_scale_s"]) if arm == "N" else (dr["P_scale_s"], dr["S_scale_s"])
    out = {}
    for s, x in zip(sorted(land), u):
        out[(s, "P")] = float(sp * x)
        out[(s, "S")] = float(ss * x)
    return out


def arm_delays(arm, land):
    """LOCDELAY values that correct the arm's offsets: delay = -c (rounded to 0.1 ms)."""
    return {k: round(-v, 4) for k, v in arm_offsets(arm, land).items()}
