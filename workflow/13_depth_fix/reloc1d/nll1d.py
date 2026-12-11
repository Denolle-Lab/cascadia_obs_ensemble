"""1-D NonLinLoc recipe for the depth-fix relocation in bayes1d columns (stage R1a; draft/test run, region config not
signed off). Code only: every path comes from the caller.

Station-hung column (bayes1d DESIGN.md section 4). For the path from an event at depth z (km below sea level) to a
station whose solid surface is at w_s (km bsl; here the sensor depth of the metadata, P-DF8 (a)), the column is read at
d = z - w_s, with the receiver at d = 0 and the top layer continued upward for d < 0. The travel time is the same
function T(column, phase, epicentral distance, d) for every station, so one Grid2Time GRID2D grid per column and
phase, computed in the d frame with the source at d = 0, serves every station: each station gets its own grid header
whose z origin is the grid's d origin plus w_s (NLLoc reads a 2-D time grid at (epicentral distance, z - origz); see
NLLocLib.c, ReadAbsInterpGrid2d in GridLib.c), and its buffer is a symbolic link to the shared buffer.

Velocity grid: slowness averaged exactly over each cell [d_k, d_k + h] and stored at node k (NonLinLoc applies the
value of node k to the cell below it; bayes1d tools/fwdcheck.py), SLOW_LEN = h x slowness.

Frame: transverse Mercator on WGS-84, k = 1, centred on (lat0, lon0) of the bayes1d dataset (bayes1d.data.tm_proj),
NonLinLoc TRANS TRANS_MERC with no false easting; flat Earth, no Earth flattening (as bayes1d).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VPVS_PNSN = 1.78


# ----------------------------------------------------------------------------------------------------------- columns
@dataclass
class Column:
    """Flat homogeneous layers in the station-hung frame: tops (km below the station surface, tops[0] = 0, the top
    layer continued upward), vp and vs per layer; the last layer is a half-space."""

    name: str
    tops: np.ndarray
    vp: np.ndarray
    vs: np.ndarray

    def __post_init__(self):
        self.tops = np.asarray(self.tops, float)
        self.vp = np.asarray(self.vp, float)
        self.vs = np.asarray(self.vs, float)
        if not (self.tops.size == self.vp.size == self.vs.size and self.tops.size >= 1):
            raise ValueError("tops, vp and vs must have the same length")
        if self.tops[0] != 0.0 or np.any(np.diff(self.tops) <= 0):
            raise ValueError("tops must start at 0 and increase")
        if np.any(self.vp <= 0) or np.any(self.vs <= 0):
            raise ValueError("velocities must be positive")

    def v(self, phase):
        return self.vp if phase == "P" else self.vs

    def cell_slowness(self, phase, d0, h, n):
        """Mean slowness of the n cells [d0 + k h, d0 + (k + 1) h], exact for homogeneous layers."""
        v = self.v(phase)
        a = d0 + h * np.arange(n)
        b = a + h
        lo = np.r_[-np.inf, self.tops[1:]]
        hi = np.r_[self.tops[1:], np.inf]
        ov = np.clip(np.minimum(hi[None, :], b[:, None]) - np.maximum(lo[None, :], a[:, None]), 0.0, None)
        s = (ov / v[None, :]).sum(1) / h
        return s

    def to_dict(self):
        return dict(name=self.name, tops_km_below_station_surface=self.tops.tolist(), vp=self.vp.tolist(),
                    vs=self.vs.tolist())


def j1_column(vpvs=VPVS_PNSN):
    """PNSN_JdF ('J1'), Stone et al. 2018 ds03: Vp 6.5 km/s from the surface to 5 km, 8.0 below; Vs = Vp / 1.78
    (D-B157 arm C, params v62_sens_c.pnsn.vpvs)."""
    vp = np.array([6.5, 8.0])
    return Column("J1_PNSN_JdF", [0.0, 5.0], vp, vp / vpvs)


def column_from_layer_table(name, rows):
    """rows: iterable of (top_km, vp) as in ds03 for one model; Vs = Vp / 1.78."""
    t = np.array([r[0] for r in rows], float)
    vp = np.array([r[1] for r in rows], float)
    return Column(name, t, vp, vp / VPVS_PNSN)


def column_from_nodes(name, z, vp, r):
    """bayes1d Voronoi nodes -> layers (bayes1d.model.nodes_to_layers semantics, re-implemented to keep this module
    importable without bayes1d; the caller checks equality with bayes1d when it is available)."""
    z, vp, r = (np.asarray(a, float) for a in (z, vp, r))
    o = np.argsort(z, kind="stable")
    z, vp, r = z[o], vp[o], r[o]
    tops = np.r_[0.0, 0.5 * (z[1:] + z[:-1])] if z.size > 1 else np.array([0.0])
    return Column(name, tops, vp, vp / r)


# -------------------------------------------------------------------------------------------------------------- frame
def tm_proj(lat0, lon0):
    from pyproj import Proj
    return Proj(proj="tmerc", lat_0=lat0, lon_0=lon0, k=1.0, ellps="WGS84", units="m")


def trans_line(lat0, lon0):
    """NonLinLoc TRANS statement of the bayes1d frame (no false easting, scale factor 1)."""
    return f"TRANS TRANS_MERC WGS-84 {lat0:.10f} {lon0:.10f} 0.0 0 500000 1.0"


# ---------------------------------------------------------------------------------------------------------- grids
@dataclass
class GridSpec:
    """2-D time grid in the d frame: distance 0..ymax (km), d from dmin to dmax (km), spacing h (km)."""

    h: float
    dmin: float
    dmax: float
    ymax: float

    @property
    def ny(self):
        return int(round(self.ymax / self.h)) + 1

    @property
    def nz(self):
        return int(round((self.dmax - self.dmin) / self.h)) + 1

    def to_dict(self):
        return dict(h_km=self.h, d_min_km=self.dmin, d_max_km=self.dmax, y_max_km=self.ymax, ny=self.ny, nz=self.nz)


def run(cmd, cwd, log):
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def build_column_grid(col: Column, phase: str, g: GridSpec, wd: Path, nllbin: Path, trans: str):
    """Grid2Time GRID2D for one column and phase, source (the station) at d = 0. Returns dict with the buffer path,
    the header lines and timing. Fails on any negative or non-finite node."""
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    buf = wd / f"t.{phase}.STA.time.buf"
    meta = wd / f"grid_{phase}.json"
    if buf.exists() and meta.exists():
        return json.loads(meta.read_text())
    ny, nz = g.ny, g.nz
    sl = (g.h * col.cell_slowness(phase, g.dmin, g.h, nz)).astype("<f4")
    a = np.broadcast_to(sl[None, None, :], (2, ny, nz)).copy()
    a.tofile(wd / f"mod.{phase}.mod.buf")
    del a
    (wd / f"mod.{phase}.mod.hdr").write_text(
        f"2 {ny} {nz}  0.000000 0.000000 {g.dmin:f}  {g.h:f} {g.h:f} {g.h:f} SLOW_LEN FLOAT\nTRANSFORM  NONE\n")
    (wd / f"g2t_{phase}.in").write_text(
        f"CONTROL 1 54321\n{trans}\nGTFILES mod t {phase}\nGTMODE GRID2D ANGLES_NO\n"
        "GTSRCE STA XYZ 0.0 0.0 0.0 0.0\nGT_PLFD 1.0e-3 0\n")
    t0 = time.time()
    rc = run([str(Path(nllbin) / "Grid2Time"), f"g2t_{phase}.in"], wd, wd / f"g2t_{phase}.log")
    secs = time.time() - t0
    if rc != 0 or not buf.exists():
        raise RuntimeError(f"Grid2Time failed in {wd} (rc {rc})")
    hdr = (wd / f"t.{phase}.STA.time.hdr").read_text().splitlines()
    f0 = hdr[0].split()
    if int(f0[1]) != ny or int(f0[2]) != nz:
        raise RuntimeError(f"unexpected grid size in {wd}: {hdr[0]}")
    tt = np.fromfile(buf, "<f4")
    if not np.all(np.isfinite(tt)) or tt.min() < 0:
        raise RuntimeError(f"negative or non-finite time node in {wd} (min {np.nanmin(tt)})")
    (wd / f"mod.{phase}.mod.buf").unlink()
    info = dict(column=col.name, phase=phase, buf=str(buf), hdr_lines=hdr, grid=g.to_dict(), seconds=secs,
                n_nodes=int(tt.size), t_min=float(tt.min()), t_max=float(tt.max()))
    meta.write_text(json.dumps(info, indent=1))
    return info


def write_station_grids(info: dict, stations, root: Path, sea_level_datum=False):
    """Per-station headers (z origin shifted by w_s) and links to the shared buffer.

    stations: iterable of (label, x_km, y_km, w_km_bsl). sea_level_datum=True writes the alternative convention
    (column hung from sea level for every station, z origin not shifted, station placed at its depth): used only to
    measure what a wrong datum would do (gate G6_station_datum)."""
    root = Path(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    f0 = info["hdr_lines"][0].split()
    ph = info["phase"]
    tl = [ln for ln in info["hdr_lines"] if ln.startswith("TRANSFORM")]
    if len(tl) != 1:
        raise RuntimeError("time grid header without one TRANSFORM line")
    n = 0
    for lab, x, y, w in stations:
        oz = float(f0[5]) + (0.0 if sea_level_datum else float(w))
        line1 = " ".join(f0[:5] + [f"{oz:.6f}"] + f0[6:])
        hdr = Path(f"{root}.{ph}.{lab}.time.hdr")
        hdr.write_text(f"{line1}\n{lab} {x:.6f} {y:.6f} {w:.6f}\n{tl[0]}\n")
        b = Path(f"{root}.{ph}.{lab}.time.buf")
        if b.is_symlink() or b.exists():
            b.unlink()
        os.symlink(os.path.abspath(info["buf"]), b)
        n += 1
    return n


# ------------------------------------------------------------------------------------------------------- NLLoc i/o
def control(trans, obs, grid_root, out_root, locgrid, search, topo=None, extra=()):
    """NLLoc control: production location statements (v6.3 / arm C it0) with the 1-D grids."""
    lines = ["CONTROL 1 54321", trans,
             "LOCSIG depth-fix R1a 1-D recipe (draft/test run, region config not signed off)",
             f"LOCFILES {obs} NLLOC_OBS {grid_root} {out_root}",
             "LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2 FILENAME_PUBLIC_ID",
             "LOCMETH EDT_OT_WT 9999.0 5 -1 -1 -1 20 -1.0 1",
             "LOCGAU 0.2 0.0",
             "LOCPHASEID P P p Pg Pn",
             "LOCPHASEID S S s Sg Sn",
             "LOCQUAL2ERR 0.05 0.1 0.15 0.3 99999.9",
             "LOCPHSTAT 9999.0 -1 9999.0 1.0 1.0 9999.9 -9999.9 9999.9",
             "LOCANGLES ANGLES_NO 5"]
    if topo:
        lines.append(f"LOCTOPO_SURFACE {topo} 0")
    lines += [locgrid, search, *extra]
    return "\n".join(lines) + "\n"


def obs_lines(eid, picks, t_ref):
    """NLLOC_OBS block. picks: iterable of (sta, phase, t_abs numpy datetime64[ns] or seconds after t_ref, err)."""
    out = [f"PUBLIC_ID {eid}"]
    for sta, ph, t, err in picks:
        if not isinstance(t, np.datetime64):
            t = t_ref + np.timedelta64(int(round(float(t) * 1e9)), "ns")
        s = str(np.datetime64(t, "ns"))
        day, tod = s.split("T")
        hh, mm, ss = tod.split(":")
        out.append(f"{sta:<10s} ?    ?    ? {ph:<6s} ? {day.replace('-', '')} {hh}{mm} {float(ss):7.4f} GAU "
                   f"{err:9.2e} -1.00e+00 -1.00e+00 -1.00e+00 1.0")
    return "\n".join(out) + "\n\n"


def read_obs(path):
    """NLLOC_OBS file with PUBLIC_ID blocks -> list of (eid, [(sta, phase, datetime64, err, line)])."""
    evs, cur, eid = [], None, None
    for ln in Path(path).read_text().splitlines():
        if ln.startswith("PUBLIC_ID"):
            if cur is not None:
                evs.append((eid, cur))
            eid, cur = ln.split()[1], []
        elif ln.strip() and not ln.startswith("#"):
            f = ln.split()
            ymd, hm, sec = f[6], f[7], float(f[8])
            t = (np.datetime64(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}T{hm[:2]}:{hm[2:4]}:00", "ns")
                 + np.timedelta64(int(round(sec * 1e9)), "ns"))
            cur.append((f[0], f[4], t, float(f[10]), ln))
    if cur is not None:
        evs.append((eid, cur))
    return evs


_num = r"[-+0-9.eE]+"


def parse_hyp(path):
    """One NLLoc .hyp file (NLL_FORMAT_VER_2) -> dict with status, ML hypocentre (x, y, z km; lat, lon, depth),
    origin time, quality and the PHASE block (TTpred, Res, Weight, station xyz, SDist)."""
    txt = Path(path).read_text().splitlines()
    out = dict(file=str(path), phases=[])
    inph = False
    for ln in txt:
        if ln.startswith("NLLOC "):
            m = re.match(r'NLLOC "([^"]*)" "([^"]*)" "([^"]*)"', ln)
            out["status"], out["message"] = m.group(2), m.group(3)
        elif ln.startswith("PUBLIC_ID"):
            out["public_id"] = ln.split()[1]
        elif ln.startswith("HYPOCENTER"):
            f = ln.split()
            out.update(x=float(f[2]), y=float(f[4]), z=float(f[6]), ot_s=float(f[8]))
        elif ln.startswith("GEOGRAPHIC"):
            f = ln.split()
            out.update(ot=f"{f[2]}-{f[3]}-{f[4]}T{f[5]}:{f[6]}:{float(f[7]):09.6f}", lat=float(f[9]),
                       lon=float(f[11]), depth=float(f[13]))
        elif ln.startswith("QUALITY"):
            f = ln.split()
            d = {f[i]: f[i + 1] for i in range(1, len(f) - 1, 2)}
            out.update(rms=float(d.get("RMS", "nan")), nphs=int(d.get("Nphs", -1)), gap=float(d.get("Gap", "nan")),
                       dist=float(d.get("Dist", "nan")))
        elif ln.startswith("STATISTICS"):
            f = ln.split()
            d = {f[i]: f[i + 1] for i in range(1, len(f) - 1, 2)}
            out.update(expect_z=float(d.get("ExpectZ", "nan")), cov_zz=float(d.get("CovZZ", "nan")))
        elif ln.startswith("PHASE "):
            inph = True
        elif ln.startswith("END_PHASE"):
            inph = False
        elif inph and ">" in ln:
            a, b = ln.split(">", 1)
            fa, fb = a.split(), b.split()
            out["phases"].append(dict(sta=fa[0], phase=fa[4], tt_pred=float(fb[0]), res=float(fb[1]),
                                      weight=float(fb[2]), sta_x=float(fb[3]), sta_y=float(fb[4]),
                                      sta_z=float(fb[5]), sdist=float(fb[6])))
    return out


def locgrid_box(x0, x1, y0, y1, z0=-5.0, z1=80.0, dx=1.0):
    nx = int(np.ceil((x1 - x0) / dx)) + 1
    ny = int(np.ceil((y1 - y0) / dx)) + 1
    nz = int(round((z1 - z0) / dx)) + 1
    return f"LOCGRID {nx} {ny} {nz} {x0:.4f} {y0:.4f} {z0:.4f} {dx} {dx} {dx} PROB_DENSITY SAVE"


def octree(nodes=200000, init=(6, 6, 9), min_size=0.02, nscat=2000):
    """P-DF16: 200,000 nodes for every depth-comparison arm."""
    return f"LOCSEARCH OCT {init[0]} {init[1]} {init[2]} {min_size} {nodes} {nscat} 0 1"


# ------------------------------------------------------------------------------------------------- production tiles
# v6.3 tiles (b4 relocation chain): Lambert conformal conic WGS-84, origin 45.0 N 125.8 W, standard parallels 41 and 49;
# tile tIX_IY covers x0 = -533 + 25 IX, y0 = -729 + 25 IY, 65 km x 65 km, z -5 to 80 km (LOCGRID 66 66 86, 1 km).
LAMBERT = dict(proj="lcc", lat_0=45.0, lon_0=-125.8, lat_1=41.0, lat_2=49.0, ellps="WGS84", units="m")


def tile_box_lambert(tile):
    m = re.match(r"t(\d+)_(\d+)", tile)
    ix, iy = int(m.group(1)), int(m.group(2))
    x0, y0 = -533.0 + 25.0 * ix, -729.0 + 25.0 * iy
    return x0, x0 + 65.0, y0, y0 + 65.0


def tile_box_tm(tile, proj_tm, n=21):
    """Bounding box in the TM frame of the production tile's Lambert box (edges sampled at n points)."""
    from pyproj import Proj
    lam = Proj(**LAMBERT)
    x0, x1, y0, y1 = tile_box_lambert(tile)
    s = np.linspace(0, 1, n)
    ex = np.r_[x0 + (x1 - x0) * s, np.full(n, x1), x1 - (x1 - x0) * s, np.full(n, x0)]
    ey = np.r_[np.full(n, y0), y0 + (y1 - y0) * s, np.full(n, y1), y1 - (y1 - y0) * s]
    lon, lat = lam(ex * 1e3, ey * 1e3, inverse=True)
    tx, ty = proj_tm(lon, lat)
    tx, ty = np.asarray(tx) / 1e3, np.asarray(ty) / 1e3
    return float(np.floor(tx.min())), float(np.ceil(tx.max())), float(np.floor(ty.min())), float(np.ceil(ty.max()))
