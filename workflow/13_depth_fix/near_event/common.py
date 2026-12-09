"""D1 near-event lateness (depth-fix study, plan EL-106). Shared helpers.

Private inputs (unpublished picks and associations) are read from the study folders on /wd1 and /wd4; nothing here
holds data or derived numbers. Paths are set below; every script writes to the scratch WORK folder or the study
result folder RES.
"""
from pathlib import Path

import numpy as np

# ---- paths (read-only inputs)
VB = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W/verify_B")
SHELF = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/depth_support_1208/shelf_regions")
MASTER = Path("/home/mdenolle/cascadia_obs_ensemble/data/catalog_v4B/compare/master.parquet")
OPASSIGNED = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/depth_support_1208/references/out/comcat_operator_assigned.csv")
FINE = Path("/wd4/mdenolle_v63_v052/run/time_v6_v0.5.2")
WIDE = Path("/wd4/mdenolle_v63_v052/run/wide_time_v6_v0.5.2")
FIELD = Path("/wd4/mdenolle_v63_v052/run/work_time_v6_v0.5.2")       # 1 km production fields (flattened slowness)
FIELD_SHAPE = (971, 1434, 86)
FIELD_ORIG = (-513.0, -709.0, -5.0)
LIT = Path("/home/mdenolle/wt_depth_fix/workflow/10_tomography/start_model/literature")
# ---- outputs
WORK = Path("/wd4/mdenolle_depthfix/D/work")
RES = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/D")

RE = 6371.0
SIG = {"P": 0.20, "S": 0.35}          # L1 misfit scale per phase (s); S = P x 1.75

# Region labels by latitude band (revision 2, VLD2-B EL-138). d01_build.py names the regions after region-config units;
# d15_relabel_tables.py writes these labels into the result tables and keeps the d01 name in "<column>_d1v1". The
# latitude extents of each set are written by d14 to the private result folder, not here.
REGION_LABEL = {
    "Gorda/Mendocino": "MG 40.2-40.7 N",                # Gorda and Mendocino units
    "WA/OR margin": "MOF 40.4-40.7 N",                  # Mendocino offshore forearc: Offshore forearc + JdF units < 48.5 N
    "Nootka-Explorer": "Nootka-Explorer 48.7-49.8 N",
    "Blanco": "Blanco 43.2-44.4 N",
    "Gorda": "Gorda unit (MG 40.2-40.7 N)",
    "Mendocino": "Mendocino unit (MG 40.2-40.7 N)",
}


def eft(z):
    """Earth-flattening transform of true depth (km) to the flattened grid coordinate (as the production grids)."""
    return RE * np.log(RE / (RE - np.asarray(z, float)))


def proj():
    from pyproj import Proj
    return Proj(proj="lcc", lat_0=45, lon_0=-125.8, lat_1=41, lat_2=49, ellps="WGS84")


class GridSampler:
    """Vectorised trilinear lookup in the production NonLinLoc time grids: fine 1 km grid where it holds the point,
    else the 2 km wide grid (same rule as the production lookup and as VW1-B v03)."""

    def __init__(self):
        self._g = {}

    def _grid(self, d, ph, sta):
        k = (str(d), ph, sta)
        if k not in self._g:
            f = d / f"cascadia3d.{ph}.{sta}.time"
            if not Path(str(f) + ".hdr").exists():
                self._g[k] = None
            else:
                hd = open(str(f) + ".hdr").readline().split()
                n = tuple(map(int, hd[:3])); o = tuple(map(float, hd[3:6])); dd = float(hd[6])
                self._g[k] = (np.memmap(str(f) + ".buf", dtype="<f4", mode="r", shape=n), np.array(o), dd, np.array(n))
        return self._g[k]

    def sample(self, ph, sta, x, y, zf):
        """x, y (km, LCC), zf (flattened depth, km) arrays -> times (s), NaN outside both grids; source code 1 fine, 2 wide."""
        x = np.asarray(x, float); y = np.asarray(y, float); zf = np.asarray(zf, float)
        out = np.full(x.shape, np.nan); src = np.zeros(x.shape, np.int8)
        todo = np.ones(x.shape, bool)
        for code, d in ((1, FINE), (2, WIDE)):
            g = self._grid(d, ph, sta)
            if g is None or not todo.any():
                continue
            a, o, dd, n = g
            f = np.stack([(x - o[0]) / dd, (y - o[1]) / dd, (zf - o[2]) / dd], -1)
            ins = todo & np.all((f >= 0) & (f <= (n - 1)), -1)
            if not ins.any():
                continue
            fi = f[ins]
            i = np.minimum(np.floor(fi).astype(int), n - 2)
            w = fi - i
            acc = np.zeros(len(fi))
            for dx in (0, 1):
                wx = w[:, 0] if dx else 1 - w[:, 0]
                for dy in (0, 1):
                    wy = w[:, 1] if dy else 1 - w[:, 1]
                    for dz in (0, 1):
                        wz = w[:, 2] if dz else 1 - w[:, 2]
                        acc += wx * wy * wz * a[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
            out[ins] = acc; src[ins] = code; todo &= ~ins
        return out, src


def field_columns(x, y):
    """v0.5.2 1 km production field: true Vp, Vs columns (cell centres) at points x, y (km). Returns z_true (86,),
    vp (N, 86), vs (N, 86) and the solid top (first cell with Vp >= 1.6 km/s, true depth of its top)."""
    fp = np.memmap(FIELD / "field_1.P.buf", dtype="<f4", mode="r", shape=FIELD_SHAPE)
    fs = np.memmap(FIELD / "field_1.S.buf", dtype="<f4", mode="r", shape=FIELD_SHAPE)
    ztop_f = FIELD_ORIG[2] + np.arange(FIELD_SHAPE[2])
    zmid_t = RE * (1 - np.exp(-(ztop_f + 0.5) / RE))
    i = np.floor(np.asarray(x) - FIELD_ORIG[0]).astype(int); j = np.floor(np.asarray(y) - FIELD_ORIG[1]).astype(int)
    sc = np.exp((ztop_f + 0.5) / RE)
    vp = 1.0 / (np.asarray(fp[i, j, :], "f8") * sc); vs = 1.0 / (np.asarray(fs[i, j, :], "f8") * sc)
    k0 = np.argmax(vp >= 1.6, axis=1)
    ztop_t = RE * (1 - np.exp(-ztop_f / RE))
    return zmid_t, vp, vs, ztop_t[k0]


def l1_ot(r, w):
    """Weighted median of r with weights w (the L1 origin time)."""
    o = np.argsort(r); c = np.cumsum(w[o])
    return float(r[o][np.searchsorted(c, 0.5 * c[-1])])
