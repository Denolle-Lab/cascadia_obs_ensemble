"""F2a stage 2 (depth-fix study, plan EL-149): shared paths and helpers. DRAFT/TEST RUN (region config not signed off).

PRIVATE: reads the v6.3 production run (I. McBrearty's unpublished association of our picks) read only, and writes only
to SCR (/wd4/mdenolle_depthfix/F/F2a/stage2) and OUT (the study folder F/F2a/stage2). Never to git.

Reuses N1a's infrastructure (workflow/13_depth_fix/nll_terms: hyp parsing, grid sampling) and calls the production
relocation code (workflow/10_tomography/b4_v6_reloc.py: cmd_nll, cmd_lss, lss_tile_setup, lss_tile_check) on roots that
hold only tile t10_45, so every pass uses the production control writer, template, Loc2ssst recipe and D-B128 path
scaling.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NT = HERE.parent / "nll_terms"
for p in (str(REPO / "workflow" / "10_tomography"), str(REPO / "workflow" / "08_relocation"), str(NT)):
    if p not in sys.path:
        sys.path.insert(0, p)

PROD = Path("/wd4/mdenolle_v63_v052/run")
PROD_ROOT = PROD / "v63"
TILE = "t10_45"
SCR = Path(os.environ.get("SL2_SCR", "/wd4/mdenolle_depthfix/F/F2a/stage2"))
OUT = Path(os.environ.get("SL2_OUT", "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/F/F2a/stage2"))
TAB, CHK = OUT / "tables", OUT / "checks"
F2A = Path("/wd4/mdenolle_depthfix/F/F2a")
F2A_OUT = OUT.parent
CORRECTED = ["J61A.7D", "J61C.7D", "J63A.7D", "J63B.7D", "J63C.7D", "J68A.7D", "J68C.7D", "J69C.7D", "KEMF.NV",
             "NCHR.NV", "OZB.CN"]
NPROC = int(os.environ.get("SL2_NPROC", "6"))          # brief: at most 6 processes
NICE = 15
FLOOR = "/wd1/mdenolle_data/reloc_v5/topo/topo_15s_cons_merged_eft.bin"
CAT63 = PROD / "catalog" / "catalog_b4_v6.3.csv"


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


def corrected_dir(sta, column):
    """0.25 km node grids of the corrected station leg (F2a stage 1). column 'hung' or 'gap'. Never the 0.5/1 km ones."""
    d = "dx0.25_d0" if sta == "OZB.CN" else "dx0.25_d2"
    base = F2A / "hung" / "real" if column == "hung" else F2A / "real"
    return base / d / sta / "out" / "0.25km"


def corrected_info(sta, column):
    d = "dx0.25_d0" if sta == "OZB.CN" else "dx0.25_d2"
    base = F2A / "hung" / "real" if column == "hung" else F2A / "real"
    return json.loads((base / d / sta / "info.json").read_text())


def check_corrected(column, verify_md5=True):
    """header, station line and md5 (against info.json) of the 22 corrected 0.25 km grids; raises on any mismatch."""
    rows = []
    for sta in CORRECTED:
        info = corrected_info(sta, column)
        for ph in ("P", "S"):
            d = corrected_dir(sta, column)
            hdr = (d / f"cascadia3d.{ph}.{sta}.time.hdr").read_text().splitlines()
            h0 = hdr[0].split()
            st = hdr[1].split()
            want = info["phases"][ph]["0.25km"]
            sp = want["spec"]
            ok_geom = (int(h0[0]), int(h0[1]), int(h0[2])) == (sp["nx"], sp["ny"], sp["nz"]) and \
                abs(float(h0[3]) - sp["x0"]) < 1e-6 and abs(float(h0[4]) - sp["y0"]) < 1e-6 and \
                abs(float(h0[5]) - sp["z0"]) < 1e-6 and abs(float(h0[6]) - 0.25) < 1e-9 and h0[9] == "TIME"
            buf = d / f"cascadia3d.{ph}.{sta}.time.buf"
            m = md5(buf) if verify_md5 else None
            rows.append(dict(column=column, sta=sta, phase=ph, dir=str(d), nx=int(h0[0]), ny=int(h0[1]), nz=int(h0[2]),
                             x0=float(h0[3]), y0=float(h0[4]), z0=float(h0[5]), dx=float(h0[6]), geom_ok=ok_geom,
                             station_line=" ".join(st), station_name_ok=st[0] == sta,
                             md5=m, md5_info=want["md5"], md5_ok=(m == want["md5"]) if verify_md5 else None,
                             bytes=buf.stat().st_size, bytes_ok=buf.stat().st_size == 4 * sp["nx"] * sp["ny"] * sp["nz"]))
    return rows
