"""N1a (depth-fix study, D-B173, plan EL-093): shared paths and helpers for the NonLinLoc station-term tile tests.

PRIVATE: reads the v6.3 production run (I. McBrearty's unpublished GENIE association of our ELEP picks) and writes only to
the scratch root /wd4/mdenolle_depthfix/N and the study folder .../20261208-depth-fix/N. Never to git (data, picks,
catalogs, depths stay out of the repository).

Production pieces reused read-only (no new grids, no new forward code):
  * the tile base grids of the v6.3 run (PROD/v63/base/<tile>: fine 1 km grids cut to the tile box, or links to the wide
    2 km grids), the floor, the template (b4_v6_reloc.template_text), the control writer (a2_run_nlloc.control);
  * the per-tile NLLoc control of production it0 (PROD/v63/it0/<job>/nlloc.in) is copied with only the obs path, the
    output root and (static arm) one INCLUDE line changed;
  * Loc2ssst through b4_v6_reloc (path-scaled corrections, D-B128) for the SSST arm.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TOMO = REPO / "workflow" / "10_tomography"
TA = REPO / "workflow" / "08_relocation"
for p in (str(TOMO), str(TA)):
    if p not in sys.path:
        sys.path.insert(0, p)

PROD = Path("/wd4/mdenolle_v63_v052/run")                 # v6.3 production run root (read only)
PROD_ROOT = PROD / "v63"
FINE = PROD / "time_v6_v0.5.2"
WIDE = PROD / "wide_time_v6_v0.5.2"
GRID_MD5 = PROD / "grids_time_v6_v0.5.2.md5"
SCR = Path(os.environ.get("N1A_SCR", "/wd4/mdenolle_depthfix/N"))        # scratch (large files)
OUT = Path(os.environ.get("N1A_OUT", "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/N"))
TAB = OUT / "tables"
NLL_BIN = Path("/wd1/mdenolle_data/reloc_v5/src/NonLinLoc/src/bin")
NLL = NLL_BIN / "NLLoc"
LOC2SSST = NLL_BIN / "Loc2ssst"
CAT63 = PROD / "catalog" / "catalog_b4_v6.3.csv"
MASTER = Path("/home/mdenolle/cascadia_obs_ensemble/data/catalog_v4B/compare/master.parquet")
SHELF_KM = 2.0                                               # shelf/slope OBS: 0.1 < station depth < 2.0 km bsl (NOTES.md)
LAND_KM = 0.1                                                # land: station depth <= 0.1 km bsl (f03)
NPROC = int(os.environ.get("N1A_NPROC", "16"))               # D-B174 (EL-096): at most 16 processes for track N
NICE = 15                                                    # D-B174: nice -n 15 for every process
MEM_MIN_GB = 40.0                                            # D-B174: keep >= 40 GiB available


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def stations():
    """station table from the second line of each P time-grid header (f03 rule): x, y (km, model frame), z (km below sea
    level, positive down), lat, lon, cls (land / shelf/slope OBS / deep OBS)."""
    from pyproj import Proj
    f = SCR / "stations.csv"
    if f.exists():
        return pd.read_csv(f).set_index("sta")
    st = []
    for h in sorted(FINE.glob("cascadia3d.P.*.time.hdr")):
        l = h.read_text().splitlines()[1].split()
        st.append(dict(sta=l[0], x=float(l[1]), y=float(l[2]), z=float(l[3])))
    st = pd.DataFrame(st).set_index("sta")
    pr = Proj(proj="lcc", lat_0=45, lon_0=-125.8, lat_1=41, lat_2=49, ellps="WGS84")
    st["lon"], st["lat"] = pr(st.x.values * 1000, st.y.values * 1000, inverse=True)
    st["cls"] = np.where(st.z <= LAND_KM, "land", np.where(st.z < SHELF_KM, "shelf/slope OBS", "deep OBS"))
    SCR.mkdir(parents=True, exist_ok=True)
    st.to_csv(f)
    return st


def read_blocks(path):
    return [b.strip("\n") for b in Path(path).read_text().split("\n\n") if b.strip()]


def block_id(b):
    return int(b.split("\n", 1)[0].split()[1].split("_")[1])


def block_arrivals(b):
    """[(sta, phase)] of an NLLOC_OBS block (a2_make_obs.py layout)."""
    return [(l.split()[0], l.split()[4]) for l in b.split("\n")[1:] if l.strip()]


def filter_block(b, keep):
    """block with only the arrival lines for which keep(sta, phase) is true."""
    lines = b.split("\n")
    return "\n".join([lines[0]] + [l for l in lines[1:] if l.strip() and keep(l.split()[0], l.split()[4])])


def mem_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576.0
    return 0.0


def run_pool(tasks, nproc=NPROC, label="pool", nice=NICE):
    """tasks: [(name, argv, cwd, logfile)]; returns {name: rc}. At most nproc at a time, each under nice; a task starts
    only while MemAvailable >= MEM_MIN_GB + 2 GB (D-B174)."""
    q = list(tasks)
    running, rc = {}, {}
    t0, last = time.time(), 0.0
    while q or running:
        for n in list(running):
            p, fh = running[n]
            r = p.poll()
            if r is not None:
                fh.close()
                rc[n] = r
                del running[n]
        while q and len(running) < nproc and mem_gb() >= MEM_MIN_GB + 2.0:
            n, argv, cwd, lf = q.pop(0)
            fh = open(lf, "w")
            running[n] = (subprocess.Popen(["nice", "-n", str(nice)] + [str(x) for x in argv], cwd=cwd, stdout=fh,
                                           stderr=subprocess.STDOUT), fh)
        if time.time() - last > 300:
            log(f"{label}: {len(rc)}/{len(tasks)} done, {len(running)} running, {(time.time() - t0) / 60:.1f} min")
            last = time.time()
        time.sleep(0.05)
    log(f"{label}: {len(rc)} tasks in {(time.time() - t0) / 60:.1f} min, {sum(r != 0 for r in rc.values())} failed")
    return rc


# ---------------------------------------------------------------------------------------------------- hyp parsing
def parse_event_hyp(path):
    """one per-event NLLoc hyp file -> (event dict, [arrival dicts]). Depth fields are in the run frame (z' flattened);
    arrivals: sta, phase, res, w (weight), ttpred, tcorr (delay applied), dist (km), and whether the arrival had weight."""
    ev, arr, on = {}, [], False
    for line in open(path, errors="replace"):
        tok = line.split()
        if not tok:
            continue
        k = tok[0]
        if k == "NLLOC":
            q = re.findall(r'"([^"]*)"', line)
            ev["status"] = q[1]
            ev["comment"] = q[2] if len(q) > 2 else ""
        elif k == "PUBLIC_ID":
            ev["ID"] = int(tok[1].split("_")[1])
        elif k == "HYPOCENTER":
            ev.update(x=float(tok[tok.index("x") + 1]), y=float(tok[tok.index("y") + 1]), z=float(tok[tok.index("z") + 1]))
        elif k == "GEOGRAPHIC":
            ev["time"] = f"{tok[2]}-{tok[3]}-{tok[4]}T{tok[5]}:{tok[6]}:{float(tok[7]):09.6f}"
            d = dict(zip(tok[8::2], tok[9::2]))
            ev.update(lat=float(d["Lat"]), lon=float(d["Long"]), zflat=float(d["Depth"]))
        elif k == "QUALITY":
            d = dict(zip(tok[1::2], tok[2::2]))
            ev.update(rms=float(d["RMS"]), nphs=int(d["Nphs"]), gap=float(d["Gap"]), dist_min=float(d["Dist"]))
        elif k == "STATISTICS":
            d = dict(zip(tok[1::2], tok[2::2]))
            ev.update(sig_z=float(np.sqrt(float(d["ZZ"]))), len3=float(d["Len3"]))
        elif k == "STAT_GEOG":
            d = dict(zip(tok[1::2], tok[2::2]))
            ev["exp_zflat"] = float(d["Depth"])
        elif k == "SEARCH" and tok[1] == "OCTREE":
            d = dict(zip(tok[2::2], tok[3::2]))
            ev["ns_z"] = float(d["smallestNodeSide"].split("/")[2])
        elif k == "PHASE":
            on = True
        elif k == "END_PHASE":
            on = False
        elif on and ">" in line:
            a, b = line.split(">", 1)
            t, u = a.split(), b.split()
            arr.append(dict(sta=t[0], phase=t[4], ttpred=float(u[0]), res=float(u[1]), w=float(u[2]),
                            dist=float(u[6]), tcorr=float(u[11])))
    return ev, arr


def parse_run(rd, with_arrivals=True):
    """all per-event hyp files of a run folder (rd/<job>/loc.*_v4_*.grid0.loc.hyp) -> (events, arrivals) DataFrames."""
    evs, arrs = [], []
    for f in sorted(Path(rd).glob("*/loc.*_v4_*.grid0.loc.hyp")):
        e, a = parse_event_hyp(f)
        if "ID" not in e:
            continue
        e["job"] = f.parent.name
        evs.append(e)
        if with_arrivals:
            for x in a:
                x["ID"] = e["ID"]
            arrs += a
    return pd.DataFrame(evs), pd.DataFrame(arrs)


def unflatten(z):
    return 6371.0 * (1 - np.exp(-np.asarray(z, float) / 6371.0))


_FLOOR = {}


def floor_height_km(lat, lon, zflat):
    """height (km) of the ML point above the NLLoc floor (production floor, run frame); b4_catalog.floor_at rule."""
    import b4_catalog as BC
    import b4_v6_ssst as S
    if "fl" not in _FLOOR:
        _FLOOR["fl"] = BC.read_floor(S.FLOOR)
    return np.asarray(zflat, float) + BC.floor_at(_FLOOR["fl"], np.asarray(lat), np.asarray(lon)) / 1e3


def surface_km(lat, lon):
    import b4_catalog as BC
    return BC.surface_km(lat, lon)


def json_dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str))
