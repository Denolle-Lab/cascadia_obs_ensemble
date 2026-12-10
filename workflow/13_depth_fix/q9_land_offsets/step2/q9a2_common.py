"""Q9 option A step 2, stage a (D-B176, plan EL-212): shared helpers. DRAFT/TEST RUN (region config signed_off: null).

PRIVATE: the tile hypocentres are I. McBrearty's unpublished v6.3 (read from the stage 1b row table named in the
config); rows with hypocentres are written only under the scratch folder of the config, with _PRIVATE in the name.
No data path is written in this file: every path comes from --config (the run folder's config.json).

The ray-shooting code is VF2b-C's (vfc_field, vfc_shoot, vfc_real), imported unchanged from the folder the config
names; its sha256 is checked against the config before any use. Its module-level data paths (vfc_field.WORK, RUN) are
overridden here from the config.
"""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

CFG = None
F = S = VR = None


def load_config(path):
    global CFG
    CFG = json.loads(Path(path).read_text())
    CFG["_path"] = str(Path(path).resolve())
    return CFG


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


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


def cpu_self():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def maxrss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


def import_vfc():
    """Import VF2b-C's modules unchanged (sha256 asserted) and point their data paths at the config's."""
    global F, S, VR
    d = Path(CFG["vfc_code"])
    for name, want in CFG["vfc_sha256"].items():
        got = sha256(d / name)
        if got != want:
            raise SystemExit(f"vfc code changed: {name} sha256 {got} != {want}")
    sys.path.insert(0, str(d))
    import vfc_field as F_  # noqa: E402
    import vfc_shoot as S_  # noqa: E402
    import vfc_real as VR_  # noqa: E402
    F_.WORK = Path(CFG["work_fields"])
    F_.RUN = Path(CFG["prod_run"])
    F, S, VR = F_, S_, VR_
    return F, S, VR


def tile_pick_counts():
    """Tile pick counts per station and phase from the tile obs file (md5 checked)."""
    if md5(CFG["tile_obs"]) != CFG["tile_obs_md5"]:
        raise SystemExit("tile obs md5 changed")
    cnt = {}
    for line in open(CFG["tile_obs"]):
        if line.startswith("PUBLIC_ID"):
            continue
        p = line.split()
        if len(p) > 5:
            cnt.setdefault(p[0], {"P": 0, "S": 0})
            cnt[p[0]][p[4]] = cnt[p[0]].get(p[4], 0) + 1
    return cnt


def served_grids(sta):
    """Per phase: the grid root the tile's NLLoc reads (base folder link target or cropped copy), and its kind."""
    import os
    base = Path(CFG["tile_base"])
    out = {}
    for ph in "PS":
        hdr = base / f"cascadia3d.{ph}.{sta}.time.hdr"
        buf = base / f"cascadia3d.{ph}.{sta}.time.buf"
        if hdr.is_symlink():
            tgt = Path(os.readlink(hdr))
            kind = "wide" if Path(CFG["wide_dir"]) in tgt.parents else ("fine" if Path(CFG["fine_dir"]) in tgt.parents else "other")
        else:
            kind = "fine_crop"
        out[ph] = dict(root=str(base / f"cascadia3d.{ph}.{sta}.time"), kind=kind,
                       hdr_link=str(os.readlink(hdr)) if hdr.is_symlink() else None,
                       buf_link=str(os.readlink(buf)) if buf.is_symlink() else None)
    return out


def tile_events():
    """The 8 tile hypocentres of VF2b-C (events8), from the stage 1b row table (PRIVATE)."""
    import pandas as pd
    if md5(CFG["events_csv"]) != CFG["events_csv_md5"]:
        raise SystemExit("events csv md5 changed")
    pk = pd.read_csv(CFG["events_csv"])
    ev = pk.drop_duplicates("pid").set_index("pid").loc[CFG["vfc_events8"], ["x", "y", "zf", "z_true"]].reset_index()
    return ev


def profile_H(dist_c):
    P = CFG["profile"]
    hmax = max(300.0, dist_c + P["H_tile_pad"])
    H = set(float(h) for h in P["H_base"])
    h = 300.0 + P["H_step_beyond_300"]
    while h < hmax - 1e-6:
        H.add(h)
        h += P["H_step_beyond_300"]
    H.add(round(hmax, 1))
    for q in (dist_c - P["H_tile_pad"], dist_c, dist_c + P["H_tile_pad"]):   # DEV-001: d + 20 added
        if q > 10:
            H.add(round(q, 1))
    return sorted(H)
