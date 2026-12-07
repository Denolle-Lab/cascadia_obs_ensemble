#!/usr/bin/env python
"""G1 literature model gate (D-B164 a; protocol distill/consolidate/literature_gate.md, priors priors_cascadia.csv).

Input: a velocity model in the cascadia_obs_tomo product format (<store>/cascadia_obs_tomo/v<VERSION>.nc), or a
published 1D model of the depth_lit tables (--published-selftest), or an existing 1 km NonLinLoc field (--field).
Output: gate/<label>/g1_table.csv (one row per model prior and column), g1_sites.csv (verdict per sub-region),
g1.json (summary and provenance) and g1.md (the report).

What is sampled ("exactly as the locator samples it"):
  The locator (NLLoc in the v6 chain) reads time grids computed by Grid2Time (Podvin-Lecomte) from the 1 km
  cell-centred, Earth-flattened SLOW_LEN field that b4_time_grids.build_field writes (field_1.<P|S>.buf: merged surface
  mask, station source columns, D-B073 shallow-crust rule, oceanic plate rule for v0.5.x). The runner builds that
  field with the chain's own code (default: the model/start-v051 worktree, which s6-s8 run) on the product, exactly as
  b4_v62_model.py --nll and the chain's grids stage do (MODEL_STORE = the product's store, open_model, build_field at
  1 km), then reads the column of the cell holding each prior's site. It checks the field's md5 against the model's
  registered/staged NLL field (v<VERSION>_nll/reference.json) or a given reference field: the chain's grids stage makes
  the same identity check, so a mismatch here means s7 would stop.
  Sampling variants per column (skeptic rule, priors_verify.md section 6; literature_gate.md section 2):
    A  cells as built (PRIMARY): the field as Grid2Time reads it for every station that does not sit in this column,
       i.e. what the rays of the events under a site cross, including a fluid (water) cell whose centre is above the
       seafloor but which straddles it, so part of the "rock" column below the seafloor is read as water;
    B  first rock cell: such fluid cells at and below the seafloor take the first rock cell below;
    C  station column: the rock-everywhere field of the same build (field_1.<P|S>.rock.buf: the values a station
       source column takes, rock from the station's cell down: only the grid of a station sitting in this column);
    D  linear: velocity linear in true depth between the rock cell centres of C (or B).
  The Moho proxy is also read on A at 7.45 and 7.55 km/s (threshold knife-edge: a column peaking at 7.46 km/s has
  no proxy at 7.50); those readings enter the spread like a variant.
  Vertical times of A-C are integrated over flattened depth exactly as Grid2Time does (sum of overlap x slowness), from
  the merged solid surface at the column centre (the field builder's seafloor) to 10 km below it; point values (Vp at
  0.5 and 10 km below the seafloor, first Vp >= 7.5 km/s below 2 km) are the cell-centre velocities the builder
  sampled. Sensitivity of a metric = max(floor, spread of A-D); a FAIL whose distance to the hard window is within
  the sensitivity is MARGINAL, never FAIL (literature_gate.md section 2, "Sampling sensitivity").

Verdict rules (literature_gate.md section 2): S2 a STOP-class prior FAILs; S3 two or more STOP-class priors MARGINAL at
the same site in the same direction (both too fast or both too slow); S4 a model-column prior FAILs at a site where
most events have no picked station within 15 km; S5 (with --parent) a STOP-class prior the parent passed now fails or
turns marginal; otherwise EXPLAIN when a STOP- or EXPLAIN-class prior is MARGINAL or an EXPLAIN-class prior FAILs
(E1 low/medium confidence or L4/L5 sources, E2 conflicting sources); DIAGNOSTIC priors are reported and never decide.
The overall verdict is STOP if any sub-region stops (a STOP blocks the version), else EXPLAIN if any sub-region needs
an explanation, else PASS.

Fixes against priors_tools/gate_eval.py and model_cols.py (recorded in g1.md):
  F1 windows read from the corrected priors_cascadia.csv (gate_eval.py hard-coded the pre-fold single-source Explorer
     windows: tP 2.237-2.389 s, tS 3.869-4.133 s, Moho 11.85-12.65 km);
  F2 S3 counts two MARGINALs only in the same direction (gate_eval.py counted any two);
  F3 the sampling-sensitivity rule (FAIL within the metric's sampling spread -> MARGINAL) was not applied;
  F4 the column is the cell holding the site (floor of (x - x0) / dx for the cell-centred field); model_cols.py used
     round(), i.e. the neighbouring cell when the site lies in the upper half of a cell;
  F5 the seafloor is the merged solid surface at the column centre, the surface the field builder used; model_cols.py
     used a per-site value from why_model/our_columns_chain.csv;
  F6 the straddling cell: model_cols.py integrated the nearest cell at 0.1 km steps, so a part-water cell entered the
     rock column (v0.5.0 Explorer tS 5.40 s, skeptic R16); here variants A-D and the sensitivity rule;
  F7 Earth flattening: vertical times integrated in flattened depth as Grid2Time does (model_cols.py ignored it; < 0.2 %);
  F8 v0.4.4 and v0.5.1 fields are built with the chain's own build_field (oceanic rule cells, D-B073 rule, station
     columns), not read from a node model, in the Python environment the grids stage will use for that model (a
     different numpy changes a few cells by 1 ULP and so the md5), and md5-checked against the model's reference field;
  F9 class and rules from the CSV (STOP / EXPLAIN / DIAGNOSTIC), EXPLAIN tags E1/E2, S4 and S5 implemented;
  F10 (skeptic notes, gate/skeptic/notes.md item 1) the primary value is A, the field as built, not the station
     column C: away from a station the locator's rays cross the straddling water cell (Blanco ridge: 0.19 km of rock
     read as water; v0.5.0 tS 3.52 s as built, 3.17 s station column; both PASS);
  F11 (skeptic item 2) Moho proxy threshold knife-edge: read at 7.45 and 7.55 km/s too (v0.4.2 Gorda Ridge peaks at
     7.46 km/s: FAIL at 7.50 alone, MARGINAL with the knife-edge; the site still stops by S3);
  F12 the field is built in the Python environment of the chain's grids stage for that model (auto; see F8), and
     --priors runs the same model against another window table (the skeptic's own-parameterisation readings,
     gate/skeptic/priors_skeptic_readings.csv) as a sensitivity run that does not replace the consolidated gate.

Usage (pixi python; LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib):
  g1_runner.py /wd1/mdenolle_data/tomo_v1/staging_v0.4.4/cascadia_obs_tomo/v0.4.4.nc [--parent gate/v0.4.2/g1_table.csv]
  g1_runner.py <S051>/models/cascadia_obs_tomo/v0.5.1.nc --parent gate/v0.5.0/g1_table.csv
  g1_runner.py <nc> --field <R63>/work_time_v6_v<VERSION> --label <label>   (gate the chain's own grid field before s8)
  g1_runner.py --published-selftest
Exit status: 0 PASS, 2 EXPLAIN, 3 STOP, 1 error (or a published model failing its own priors in the self-test).
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True          # never leave __pycache__ in a code worktree the chain checks with git status

GATE = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/gate")
PRIORS = Path("/wd1/mdenolle_data/paper_plan/distill/consolidate/priors_cascadia.csv")
LIT = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/depth_lit")
CODE_DEFAULT = Path("/home/mdenolle/wt_model051/workflow/10_tomography")   # model/start-v051: the code s6-s8 run
# Interpreter that builds the field. "models" = $MPY of b4_v6_relocate.sh (numpy 2.5); "default" = s6, b4_v62_model.py
# --nll (numpy 1.26). The two builds differ by 1 float32 ULP in a few tens of 120 million cells (env_check/, 2026-12-07),
# enough to change the md5 the grids stage checks: a model is gated in the environment its grids will be built in.
FIELD_PY = {
    "models": ("/home/mdenolle/wt_tomo_res/.pixi/envs/models/bin/python", "/home/mdenolle/wt_tomo_res/.pixi/envs/models/lib"),
    "default": ("/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python",
                "/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib")}
RE = 6371.0                                                               # km (b2_fwd_common.RE)
WATER = {"P": 1.5, "S": 0.4}                                              # km/s (b4_time_grids.fluid_velocities)
FLUID_VP = 1.6                                                            # km/s (b4_time_grids.FLUID_VP)

# Sites: coordinates given in the priors' metric or subregion text (checked against the CSV at run time).
SITES = {
    "Axial": (45.95, -130.00), "Endeavour": (47.95, -129.10),
    "Blanco west": (44.05, -129.40), "Blanco ridge": (43.30, -127.20),
    "Explorer": (49.60, -128.60), "Nootka (seaward)": (49.30, -127.70),
    "JdF plate": (46.50, -128.00), "Gorda plate": (41.00, -125.80), "Gorda Ridge": (42.00, -127.10),
    "Forearc OR shelf": (44.60, -124.60),
}
PRIOR_SITES = {
    "MP-AX": ["Axial"], "MP-EN": ["Endeavour"], "MP-BL": ["Blanco west", "Blanco ridge"],
    "MP-NE-tP-EX": ["Explorer"], "MP-NE-tS-EX": ["Explorer"], "MP-NE-moho-EX": ["Explorer"],
    "MP-NE-tP-NO": ["Nootka (seaward)"], "MP-NE-tS-NO": ["Nootka (seaward)"], "MP-NE-moho-NO": ["Nootka (seaward)"],
    "MP-NE-top": ["Explorer", "Nootka (seaward)"], "MP-JDF": ["JdF plate"], "MP-GO": ["Gorda plate", "Gorda Ridge"],
    "MP-FA": ["Forearc OR shelf"],
}
# S4: does most of the sub-region's seismicity lack a picked station within 15 km? From
# distill/consolidate/priors_tools/cat_near.csv (v6.1: events with nearest picked station <= 15 km vs > 30 km):
# Blanco 8,069 vs 12,093; Gorda 2,140 vs 5,870; Explorer 19 vs 1,435; Endeavour 44 vs 76; JdF 69 vs 1,863.
# Axial: OOI cabled-array stations on the caldera (near). Nootka and the Oregon shelf are not in that table: taken as
# far-station sites (conservative). S4 only adds to S2 for EXPLAIN-class model priors (here MP-AX-moho, a near site).
FAR_MAJORITY = {"Axial": False, "Endeavour": True, "Blanco west": True, "Blanco ridge": True, "Explorer": True,
                "Nootka (seaward)": True, "JdF plate": True, "Gorda plate": True, "Gorda Ridge": True,
                "Forearc OR shelf": True}
# metric of each prior quantity; MP-OBS-S (station terms after location) and METH-2 (method) are G2-time checks
METRIC = [("vertical one-way P time", "tP"), ("vertical one-way S time", "tS"), ("depth of first Vp >= 7.5", "z75"),
          ("Vp at 10 km bsf", "vp10"), ("Vp 0.5 km below the seafloor", "vp05")]
UNITS = {"tP": "s", "tS": "s", "z75": "km bsf", "vp10": "km/s", "vp05": "km/s", "vpvs_top15": "", "vpvs05": ""}
LABEL = {"tP": "vertical P time, seafloor to 10 km bsf", "tS": "vertical S time, seafloor to 10 km bsf",
         "z75": "first Vp >= 7.5 km/s below 2 km bsf", "vp10": "Vp at 10 km bsf", "vp05": "Vp at 0.5 km bsf",
         "vpvs_top15": "Vp/Vs over the top 1.5 km (tS/tP)", "vpvs05": "Vp/Vs at 0.5 km bsf"}
# sampling-sensitivity floors (literature_gate.md section 2: about 0.05 s for P, 0.3 km for the Moho proxy; the S, Vp
# and Vp/Vs floors are this runner's choice, about the P floor scaled by Vp/Vs, and one Vp step of 0.05-0.1 km/s)
FLOOR = {"tP": 0.05, "tS": 0.10, "z75": 0.3, "vp10": 0.05, "vp05": 0.10, "vpvs05": 0.05, "vpvs_top15": 0.05}
# direction of a value below / above the window (S3 "same direction")
DIRECTION = {"tP": ("fast", "slow"), "tS": ("fast", "slow"), "z75": ("fast", "slow"), "vp10": ("slow", "fast"),
             "vp05": ("slow", "fast"), "vpvs05": ("S fast", "S slow"), "vpvs_top15": ("S fast", "S slow")}
VARIANTS = ("A", "B", "C", "D")
VNAME = {"A": "cells as built", "B": "first rock cell", "C": "station column (rock field)", "D": "linear between cells",
         "exact": "published layers as given", "exact_linear": "published layers, linear between tops"}

# published local models (depth_lit tables), the sites where each is a source of a prior (model_cols.py pubs)
PUBLISHED = {  # key: (file, paper_key, region substring or None, sites, modes)
    "wilcock2016_axial_HI": ("axial_endeavour_models.csv", "wilcock2016_axial_HI", None, ["Axial"]),
    "weekly2013_endeavour": ("axial_endeavour_models.csv", "weekly2013_endeavour", None, ["Endeavour"]),
    "wilcock2002_endeavour": ("axial_endeavour_models.csv", "wilcock2002_endeavour", None, ["Endeavour"]),
    "kuna2019": ("blanco_models.csv", "kuna2019", None, ["Blanco west", "Blanco ridge"]),
    "ren2023": ("blanco_models.csv", "ren2023", None, ["Blanco west", "Blanco ridge"]),
    "christeson2010_BL302": ("blanco_models.csv", "christeson2010_BL302", None, ["Blanco west"]),
    "braunmiller2008": ("blanco_models.csv", "braunmiller2008", None, ["Blanco ridge"]),
    "hutchinson2023_seajade_start": ("nootka_explorer_models.csv", "hutchinson2023_seajade_start", None,
                                     ["Explorer", "Nootka (seaward)"]),
    "au1984_EX2": ("nootka_explorer_models.csv", "au1984_EX2", None, ["Explorer", "Nootka (seaward)"]),
    "au1984_EX3": ("nootka_explorer_models.csv", "au1984_EX3", None, ["Explorer", "Nootka (seaward)"]),
    "trehu2018_OR3": ("jdf_forearc_models.csv", "trehu2018", "OR3", ["Forearc OR shelf"]),
    "stone2018_Oregon_Shelf": ("jdf_forearc_models.csv", "stone2018", "Oregon_Shelf", ["Forearc OR shelf"]),
}


def now():
    return time.strftime("%Y-%m-%d %H:%M %Z")


def eft(z):
    """Earth-flattening transform of true depth (km bsl) -> flattened depth (b2_fwd_common.eft_depth)."""
    return RE * np.log(RE / (RE - np.asarray(z, float)))


def ieft(zf):
    return RE * (1.0 - np.exp(-np.asarray(zf, float) / RE))


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ columns
class CellColumn:
    """One column of a cell-centred, Earth-flattened SLOW_LEN field (dx = dz = 1 km): s[k] = slowness' of the cell
    spanning flattened depth [z0 + k dz, z0 + (k + 1) dz]; the builder's true velocity at the cell centre is
    1 / (s exp(zc' / Re)). z_sf: true depth (km bsl) of the solid surface used by the builder at this column."""

    def __init__(self, s, z0, dz, z_sf):
        self.s = {ph: np.asarray(v, "f8") for ph, v in s.items()}
        self.z0, self.dz, self.z_sf = float(z0), float(dz), float(z_sf)
        n = len(self.s["P"])
        self.edges = self.z0 + self.dz * np.arange(n + 1)                 # flattened
        self.cent = self.z0 + self.dz * (np.arange(n) + 0.5)
        self.vt = {ph: 1.0 / (v * np.exp(self.cent / RE)) for ph, v in self.s.items()}   # true velocity at centres

    def k(self, z_true):
        return np.clip(np.floor((eft(z_true) - self.z0) / self.dz).astype(int), 0, len(self.cent) - 1)

    def v(self, ph, z_bsf):
        return float(self.vt[ph][self.k(self.z_sf + z_bsf)])

    def t(self, ph, a_bsf, b_bsf):
        """vertical time between a and b km below the seafloor, as Grid2Time integrates it (flattened depth)."""
        za, zb = eft(self.z_sf + a_bsf), eft(self.z_sf + b_bsf)
        ov = np.clip(np.minimum(self.edges[1:], zb) - np.maximum(self.edges[:-1], za), 0.0, None)
        return float(np.sum(ov * self.s[ph]))

    def first_ge(self, ph, thr, from_bsf, to_bsf=40.0):
        for kk in range(self.k(self.z_sf + from_bsf), len(self.cent)):
            top = ieft(self.edges[kk]) - self.z_sf
            if top > to_bsf:
                break
            if self.vt[ph][kk] >= thr:
                return float(max(top, from_bsf))
        return None

    def vmax(self, ph, a_bsf, b_bsf):
        ka, kb = self.k(self.z_sf + a_bsf), self.k(self.z_sf + b_bsf)
        return float(np.max(self.vt[ph][ka:kb + 1]))

    def fluid_below_seafloor(self):
        """indices of fluid cells (P < 1.6 km/s) that overlap the column below the seafloor"""
        ksf = int(self.k(self.z_sf + 1e-6))
        return [kk for kk in range(ksf, len(self.cent)) if self.vt["P"][kk] < FLUID_VP]


class FuncColumn:
    """A column given as true velocity functions of depth below the seafloor (linear variant D, published models);
    times by midpoint integration at 1 m (true depth, no flattening: published 1D models are flat-earth tables)."""
    STEP = 0.001

    def __init__(self, fP, fS, z_sf):
        self.f = {"P": fP, "S": fS}
        self.z_sf = float(z_sf)

    def v(self, ph, z_bsf):
        return float(self.f[ph](np.array([z_bsf]))[0])

    def t(self, ph, a_bsf, b_bsf):
        z = np.arange(a_bsf + self.STEP / 2, b_bsf, self.STEP)
        return float(np.sum(self.STEP / self.f[ph](z)))

    def first_ge(self, ph, thr, from_bsf, to_bsf=40.0):
        z = np.arange(from_bsf, to_bsf, 0.005)
        k = np.where(self.f[ph](z) >= thr - 1e-9)[0]
        return float(z[k[0]]) if len(k) else None

    def vmax(self, ph, a_bsf, b_bsf):
        return float(np.max(self.f[ph](np.arange(a_bsf, b_bsf + 1e-9, 0.005))))


_MCACHE = {}


def cached_metrics(col):
    k = id(col)
    if k not in _MCACHE:
        _MCACHE[k] = (col, metrics(col))       # keep the column alive so its id is not reused
    return _MCACHE[k][1]


def metrics(col):
    r = {"tP": col.t("P", 0.0, 10.0), "tS": col.t("S", 0.0, 10.0), "vp10": col.v("P", 10.0), "vp05": col.v("P", 0.5)}
    r["vpvs05"] = r["vp05"] / col.v("S", 0.5)
    r["vpvs_top15"] = col.t("S", 0.0, 1.5) / col.t("P", 0.0, 1.5)
    r["z75"] = col.first_ge("P", 7.5, 2.0)
    r["z75_745"] = col.first_ge("P", 7.45, 2.0)      # threshold knife-edge readings of the Moho proxy (F11)
    r["z75_755"] = col.first_ge("P", 7.55, 2.0)
    r["vpmax_2_20"] = col.vmax("P", 2.0, 20.0)
    return r


def cell_variants(sA, sR, z0, dz, z_sf):
    """variants A-D of one field column (module docstring). sA: {'P','S'} slowness' as built; sR: rock field or None."""
    out = {}
    A = CellColumn(sA, z0, dz, z_sf)
    out["A"] = A
    # B: fluid cells at and below the seafloor take the first rock cell below (P's fluid mask for both phases)
    sB = {ph: A.s[ph].copy() for ph in ("P", "S")}
    fl = A.fluid_below_seafloor()
    for kk in fl:
        kr = next((q for q in range(kk + 1, len(A.cent)) if A.vt["P"][q] >= FLUID_VP), None)
        if kr is not None:
            for ph in ("P", "S"):            # the rock velocity of cell kr, re-flattened at cell kk
                sB[ph][kk] = 1.0 / (A.vt[ph][kr] * np.exp(A.cent[kk] / RE))
    out["B"] = CellColumn(sB, z0, dz, z_sf)
    base = out["B"]
    if sR is not None:
        out["C"] = CellColumn(sR, z0, dz, z_sf)
        base = out["C"]
    # D: linear in true depth between the rock cell centres of C (or B), from the first cell holding the seafloor down
    zc = ieft(base.cent)
    ksf = int(base.k(z_sf + 1e-6))
    keep = np.arange(len(zc)) >= ksf
    keep &= base.vt["P"] >= FLUID_VP
    zz = zc[keep] - z_sf
    fP = (lambda z, zz=zz, v=base.vt["P"][keep]: np.interp(z, zz, v))
    fS = (lambda z, zz=zz, v=base.vt["S"][keep]: np.interp(z, zz, v))
    out["D"] = FuncColumn(fP, fS, z_sf)
    return out, fl


# ------------------------------------------------------------------ published models
def published_table(key):
    f, pk, sub, sites = PUBLISHED[key]
    d = pd.read_csv(LIT / f)
    d = d[d.paper_key == pk]
    if sub:
        d = d[d.region.astype(str).str.contains(sub)]
    num = lambda x: pd.to_numeric(x, errors="coerce")  # noqa: E731
    d = d.assign(top=num(d.layer_top_km), vp=num(d.vp_kms), vs=num(d.vs_kms), vpvs=num(d.vpvs))
    d = d.dropna(subset=["top", "vp"]).sort_values("top")
    d["vs"] = d.vs.where(d.vs.notna(), d.vp / d.vpvs)       # Vs from Vp/Vs where the table gives only the ratio
    datums = set(d.datum.astype(str))
    assert len(datums) == 1, (key, datums)
    return d, datums.pop(), sites


def published_column(key, site, z_sf, mode):
    """exact column of a published 1D model at a site: 'step' (layers as given) or 'linear' (between layer tops), the
    depth datum converted to below the seafloor as model_cols.py does (bsl minus the site's seafloor; 'elev' and 'bsf'
    tables are read as below the seafloor: offshore the station datum is the seafloor or sea level within 0.25 km)."""
    d, datum, _ = published_table(key)
    top = d.top.values - (z_sf if datum == "bsl" else 0.0)
    vp, vs = d.vp.values, d.vs.values
    if mode == "step":
        def f(v):
            return lambda z: v[np.clip(np.searchsorted(top, z, side="right") - 1, 0, len(top) - 1)]
    else:
        def f(v):
            return lambda z: np.interp(z, top, v)
    return FuncColumn(f(vp), f(vs) if np.isfinite(vs).all() else (lambda z: np.full(np.shape(z), np.nan)), z_sf), datum


def published_raster(key, z_sf, mode, z0, dz, nz):
    """the published model as the locator's field would hold it: cell-centred 1 km cells in flattened depth, the
    model's value at each cell centre (true depth below the seafloor), water where the centre lies above the seafloor
    (variant A), rock-everywhere (variant C: the value at the seafloor above it)."""
    col, _ = published_column(key, "", z_sf, mode)
    cent = z0 + dz * (np.arange(nz) + 0.5)
    zt = ieft(cent)
    zb = zt - z_sf
    sA, sR = {}, {}
    for ph in ("P", "S"):
        v = col.f[ph](np.clip(zb, 0.0, None))
        sR[ph] = 1.0 / (v * np.exp(cent / RE))
        vA = np.where(zb < 0, WATER[ph], v)
        sA[ph] = 1.0 / (vA * np.exp(cent / RE))
    return sA, sR


# ------------------------------------------------------------------ priors and windows
def parse_range(s):
    s = str(s)
    m = re.search(r">=\s*([0-9.]+)", s)
    if m and not re.search(r"[0-9.]+\s*-\s*[0-9.]+", s.split(">=")[0]):
        return (float(m.group(1)), math.inf)
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*-\s*([0-9]+(?:\.[0-9]+)?)", s)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    raise ValueError(f"cannot parse window {s!r}")


def windows(row, site):
    """[(metric, pass (lo, hi), hard (lo, hi), note)] of a prior at a site, from the corrected CSV windows."""
    pid, pw, hw = row.prior_id, str(row.pass_window), str(row.hard_window)
    if pid == "MP-BL-top":       # "Vp 3.7-5.5 km/s; Vp/Vs >= 2.0" / "Vp 3.2-6.0 km/s"
        return [("vp05", parse_range(pw.split(";")[0]), parse_range(hw), ""),
                ("vpvs_top15", parse_range(pw.split(";")[1]), parse_range(pw.split(";")[1]),
                 "no hard window given for Vp/Vs: hard = pass (diagnostic)")]
    if pid == "MP-NE-top":       # "Explorer 1.8-2.8; Nootka 1.3-3.75 km/s" / "+-1.0 km/s"
        part = [p for p in pw.split(";") if p.strip().split()[0] == site.split()[0]][0]
        lo, hi = parse_range(part)
        tol = float(re.search(r"([0-9.]+)", hw).group(1))
        return [("vp05", (lo, hi), (lo - tol, hi + tol), "")]
    met = next((m for q, m in METRIC if row.quantity.startswith(q)), None)
    if met is None:
        return []
    note = ""
    if pid == "MP-GO-moho":
        note = "no Vp >= 7.5 km/s above 20 km is a FAIL (CSV hard window)"
    return [(met, parse_range(pw), parse_range(hw), note)]


def check_sites(pri):
    """the site coordinates of this runner against the prior text (the CSV is the source of the coordinates)"""
    bad = []
    for _, r in pri.iterrows():
        txt = f"{r.subregion} {r.metric} {r.reference_value}"
        for (lat, lon) in [(float(a), -float(b)) for a, b in re.findall(r"([0-9]{2}\.[0-9]+)N\s+([0-9]{3}\.[0-9]+)W", txt)]:
            if not any(abs(lat - la) < 1e-6 and abs(lon - lo) < 1e-6 for la, lo in SITES.values()):
                bad.append(f"{r.prior_id}: {lat}N {lon}E not in SITES")
    return bad


def sites_of(pid):
    for pre in sorted(PRIOR_SITES, key=len, reverse=True):
        if pid.startswith(pre):
            return PRIOR_SITES[pre]
    return []


def band(v, pw, hw):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "FAIL", "none"
    if pw[0] <= v <= pw[1]:
        return "PASS", ""
    side = "low" if v < pw[0] else "high"
    if hw[0] <= v <= hw[1]:
        return "MARGINAL", side
    return "FAIL", side


def dist_out(v, hw):
    return max(hw[0] - v, v - hw[1], 0.0)


# ------------------------------------------------------------------ the model's field
def load_btg(code, store):
    os.environ["MODEL_STORE"] = str(store)
    sys.path.insert(0, str(code))
    import b4_time_grids as btg              # noqa: E402  (reads MODEL_STORE and params at import)
    btg.STORE = Path(store)                   # as b4_v62_model.py --nll does
    return btg


def git_head(code):
    try:
        h = subprocess.run(["git", "-C", str(code), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        br = subprocess.run(["git", "-C", str(code), "branch", "--show-current"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(code), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return dict(commit=h, branch=br, dirty=bool(dirty))
    except Exception as e:                    # noqa: BLE001
        return dict(error=str(e))


def field_columns(args, out, rec):
    """build (or read) the 1 km field and return the raw columns of every site: dict site -> dict(i, j, lon_c, lat_c,
    z_sf, sA, sR, lateral[(di, dj)] = (sA, sR, z_sf))."""
    nc = Path(args.model).resolve()
    m = re.match(r"v(.+)\.nc$", nc.name)
    assert m and nc.parent.name == "cascadia_obs_tomo", f"{nc}: expected <store>/cascadia_obs_tomo/v<VERSION>.nc"
    version, store = m.group(1), nc.parent.parent
    btg = load_btg(Path(args.code), store)
    G = btg.G
    assert G["dx"] == 1.0
    nx, ny, nz = btg.field_shape(1.0)
    rec.update(version=version, store=str(store), nc=str(nc), nc_sha256=sha256(nc), code=str(args.code),
               code_git=git_head(args.code), lattice=dict(nx=nx, ny=ny, nz=nz, x0=G["x0"], y0=G["y0"], z0=G["z0"], dx=1.0),
               params_mask=btg.MASK, params_shallow_crust=btg.SC)
    work = None
    if args.field:
        fd = Path(args.field)
        cand = [("field_1.{}.buf", "field_1.{}.rock.buf"), ("model.{}.mod.buf", None)]
        for a, b in cand:
            if (fd / a.format("P")).exists():
                files = {ph: fd / a.format(ph) for ph in ("P", "S")}
                rock = {ph: fd / b.format(ph) for ph in ("P", "S")} if b and (fd / b.format("P")).exists() else None
                break
        else:
            raise SystemExit(f"{fd}: no field_1.<P|S>.buf or model.<P|S>.mod.buf")
        rec["field_source"] = f"given field {fd}"
    else:
        # the field is built in a child process with the interpreter of the chain's grids stage (default: the pixi
        # "models" environment, $MPY of b4_v6_relocate.sh); b4_v62_model.py --nll (s6) runs in the default environment
        work = out / "_work"
        work.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        fp = args.field_python
        if fp == "auto":     # the environment the chain's grids stage builds this model's field in (see FIELD_PY)
            fp = "default" if (store / "cascadia_obs_tomo" / f"v{version}_nll" / "model.P.mod.buf").exists() else "models"
        py, lib = FIELD_PY[fp]
        env = dict(os.environ, LD_LIBRARY_PATH=lib, PYTHONDONTWRITEBYTECODE="1", MODEL_STORE=str(store))
        cp = subprocess.run([py, str(Path(__file__).with_name("build_field.py")), str(args.code), str(store), version,
                             str(work)], env=env, capture_output=True, text=True)
        print(cp.stdout[-2000:], cp.stderr[-4000:], flush=True)
        if cp.returncode:
            raise SystemExit(f"field build failed (exit {cp.returncode}) with {py}")
        bj = json.loads((work / "build_field.json").read_text())
        files = {ph: Path(bj["files"][ph]) for ph in ("P", "S")}
        rock = {ph: Path(bj["files"][f"rock_{ph}"]) for ph in ("P", "S")} if "rock_P" in bj["files"] else None
        rec["field_source"] = (f"built by {args.code}/b4_time_grids.build_field(open_model('{version}'), 1.0) with "
                               f"MODEL_STORE={store} (model vars {bj['model_vars']}) under {py} (numpy {bj['numpy']}, "
                               f"xarray {bj['xarray']}); {time.time() - t0:.0f} s")
        rec["field_python"] = fp if args.field_python == fp else f"{fp} ({args.field_python})"
        mj = {ph: json.loads((work / f"field_1.{ph}.mask.json").read_text()) for ph in ("P", "S")
              if (work / f"field_1.{ph}.mask.json").exists()}
        rec["field_mask_json"] = {ph: {k: v for k, v in j.items() if k in ("cells", "shallow_crust_cells")} |
                                  {"oceanic_rule_cells": (j.get("oceanic_rule") or {}).get("cells")} for ph, j in mj.items()}
    rec["field_md5"] = {ph: md5(files[ph]) for ph in ("P", "S")}
    rec["rock_field"] = bool(rock)
    # identity against the model's registered / staged NLL field and any given reference
    refs = []
    nll = store / "cascadia_obs_tomo" / f"v{version}_nll" / "reference.json"
    if nll.exists():
        refs.append(nll)
    if args.reference_field:
        refs.append(Path(args.reference_field) / "reference.json")
    rec["identity"] = []
    for r in refs:
        j = json.loads(r.read_text())
        same = all(j["md5"][ph] == rec["field_md5"][ph] for ph in ("P", "S"))
        rec["identity"].append(dict(reference=str(r), md5=j["md5"], identical=same))
    mm = {ph: np.memmap(files[ph], dtype="<f4", mode="r", shape=(nx, ny, nz)) for ph in ("P", "S")}
    mr = {ph: np.memmap(rock[ph], dtype="<f4", mode="r", shape=(nx, ny, nz)) for ph in ("P", "S")} if rock else None
    from b4_surface import surface_m          # the merged surface the builder used
    proj = btg.proj()
    cols = {}
    for site, (lat, lon) in SITES.items():
        x, y = proj(lon, lat)
        fi, fj = (x / 1e3 - G["x0"]) / 1.0, (y / 1e3 - G["y0"]) / 1.0
        i, j = int(math.floor(fi)), int(math.floor(fj))
        i_round, j_round = int(round(fi)), int(round(fj))
        c = dict(i=i, j=j, frac=(fi - i, fj - j), i_round_model_cols=i_round, j_round_model_cols=j_round, lateral={})
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii, jj = i + di, j + dj
                xc, yc = G["x0"] + ii + 0.5, G["y0"] + jj + 0.5
                lo_c, la_c = proj(xc * 1e3, yc * 1e3, inverse=True)
                zsf = -float(surface_m(np.array([lo_c]), np.array([la_c]))[0]) / 1e3
                sA = {ph: np.asarray(mm[ph][ii, jj, :], "f8") / 1.0 for ph in ("P", "S")}   # SLOW_LEN / dx
                sR = {ph: np.asarray(mr[ph][ii, jj, :], "f8") / 1.0 for ph in ("P", "S")} if mr else None
                c["lateral"][(di, dj)] = (sA, sR, zsf)
                if di == 0 and dj == 0:
                    c.update(lon_c=float(lo_c), lat_c=float(la_c), z_sf=zsf, sA=sA, sR=sR)
        c["z_sf_site_point"] = -float(surface_m(np.array([lon]), np.array([lat]))[0]) / 1e3
        cols[site] = c
    np.savez_compressed(out / "columns.npz", **{f"{s}|{k}|{ph}": v for s, c in cols.items()
                                                for k, d in (("A", c["sA"]), ("C", c["sR"] or {})) for ph, v in d.items()})
    del mm, mr
    if work is not None and not args.keep_field:
        shutil.rmtree(work)
        rec["field_kept"] = False
    else:
        rec["field_kept"] = str(work) if work else False
    return cols, (G["z0"], 1.0, nz)


# ------------------------------------------------------------------ evaluation
def evaluate(pri, colvar, label, published_values=None, only_priors=None):
    """rows of the verdict table for every model prior at every site. colvar: site -> (dict variant -> column, info)"""
    rows = []
    for _, r in pri.iterrows():
        if only_priors is not None and r.prior_id not in only_priors:
            continue
        sites = sites_of(r.prior_id)
        base = dict(model=label, prior_id=r.prior_id, cls=r.gate, quantity=r.quantity, confidence=r.confidence,
                    source_level=r.source_level, verify=str(r.verify)[:80], sources=str(r.sources)[:160],
                    conflict_noted="conflict" in f"{r.notes} {r.verify}".lower())
        if not sites:
            rows.append(dict(base, site="", metric="", verdict="n/a",
                             rule_note=("post-location prior (median OBS S station term): scored at G2 from the SSST "
                                        "terms" if r.prior_id == "MP-OBS-S" else "method prior: no column metric")))
            continue
        for site in sites:
            if site not in colvar:
                continue
            cols, info = colvar[site]
            for met, pw, hw, wnote in windows(r, site):
                vals = {k: cached_metrics(c)[met] for k, c in cols.items()}
                prim = "A" if "A" in vals else next(iter(vals))
                v = vals[prim]
                allv = dict(vals)
                if met == "z75":                     # F11: threshold knife-edge readings of the primary
                    mp = cached_metrics(cols[prim])
                    allv.update({"thr7.45": mp["z75_745"], "thr7.55": mp["z75_755"]})
                finite = [x for x in allv.values() if x is not None and np.isfinite(x)]
                if len(finite) == len(allv):
                    spread = max(finite) - min(finite)
                else:
                    spread = math.inf if finite else 0.0
                sens = max(FLOOR[met], spread)
                raw, side = band(v, pw, hw)
                verdict, note = raw, wnote
                if raw == "FAIL" and side != "none" and dist_out(v, hw) <= sens:
                    verdict = "MARGINAL"
                    note = (note + "; " if note else "") + (f"FAIL by {dist_out(v, hw):.3g} {UNITS[met]} <= sampling "
                                                            f"sensitivity {sens:.3g}: MARGINAL (gate rule)")
                if raw == "FAIL" and side == "none" and any(x is not None and hw[0] <= x <= hw[1] for x in allv.values()):
                    verdict = "MARGINAL"
                    note = (note + "; " if note else "") + ("no value in the primary variant but one inside the hard "
                                                            "window in another reading (" + ", ".join(
                                                                f"{k} {fmt(x)}" for k, x in allv.items() if x is not None
                                                                and hw[0] <= x <= hw[1]) + "): MARGINAL")
                dirn = ""
                if verdict in ("MARGINAL", "FAIL"):
                    dirn = DIRECTION[met][0] if side == "low" else (DIRECTION[met][1] if side == "high" else "slow")
                pv = (published_values or {}).get((site, met), "")
                rows.append(dict(base, site=site, lat=SITES[site][0], lon=SITES[site][1], **info, metric=met,
                                 value=v, primary_variant=prim, **{f"value_{k}": vals.get(k) for k in
                                                                   ("A", "B", "C", "D", "exact", "exact_linear")},
                                 value_thr745=allv.get("thr7.45"), value_thr755=allv.get("thr7.55"),
                                 sensitivity=sens, pass_lo=pw[0], pass_hi=pw[1], hard_lo=hw[0], hard_hi=hw[1],
                                 band_raw=raw, verdict=verdict, direction=dirn, rule_note=note, published=pv))
    return pd.DataFrame(rows)


def decide(tab, parent=None):
    """site verdicts by S2-S5 and E1-E2; returns (site table, overall)"""
    out = []
    par = None
    if parent is not None:
        par = {(r.prior_id, r.site, r.metric): r.verdict for r in parent.itertuples()}
    for site in [s for s in SITES if s in set(tab.site)]:
        g = tab[(tab.site == site)]
        fired, why, expl = [], [], []
        stop_rows = g[g.cls == "STOP"]
        for r in stop_rows.itertuples():
            if r.verdict == "FAIL":
                fired.append("S2"); why.append(f"S2: {r.prior_id} {r.metric} {fmt(r.value)} FAIL ({r.direction})")
        mg = stop_rows[stop_rows.verdict == "MARGINAL"]
        for d, gg in mg.groupby("direction"):
            if len(gg) >= 2:
                fired.append("S3")
                why.append(f"S3: {len(gg)} STOP-class priors MARGINAL and too {d} ("
                           + ", ".join(f"{x.prior_id} {x.metric} {fmt(x.value)}" for x in gg.itertuples()) + ")")
        if FAR_MAJORITY.get(site):
            for r in g[(g.cls.isin(["STOP", "EXPLAIN"])) & (g.verdict == "FAIL")].itertuples():
                fired.append("S4"); why.append(f"S4: {r.prior_id} {r.metric} FAIL at a far-station site (depth follows the model)")
        if par is not None:
            for r in stop_rows.itertuples():
                pv = par.get((r.prior_id, r.site, r.metric))
                if pv == "PASS" and r.verdict in ("MARGINAL", "FAIL"):
                    fired.append("S5"); why.append(f"S5: {r.prior_id} {r.metric} PASS in the parent, now {r.verdict}")
        for r in g[g.cls.isin(["STOP", "EXPLAIN"]) & g.verdict.isin(["MARGINAL", "FAIL"])].itertuples():
            tags = []
            if str(r.confidence) != "high" or re.search(r"L4|L5|abstract", str(r.source_level)):
                tags.append("E1")
            if bool(r.conflict_noted):
                tags.append("E2")
            expl.append(f"{r.prior_id} {r.metric} {fmt(r.value)} {r.verdict} ({r.direction}"
                        + (f"; {'/'.join(tags)}" if tags else "") + ")")
        diag = [f"{r.prior_id} {r.metric} {fmt(r.value)} {r.verdict}" for r in
                g[(g.cls == "DIAGNOSTIC") & (g.verdict != "PASS")].itertuples()]
        if fired:
            v = "STOP"
        elif expl:
            v = "EXPLAIN"
        else:
            v = "PASS"
        out.append(dict(site=site, verdict=v, rules=",".join(sorted(set(fired))), stop_reasons=" | ".join(why),
                        to_explain=" | ".join(expl) if v != "STOP" else " | ".join(expl),
                        diagnostics=" | ".join(diag), far_station_majority=FAR_MAJORITY.get(site)))
    st = pd.DataFrame(out)
    overall = "STOP" if (st.verdict == "STOP").any() else ("EXPLAIN" if (st.verdict == "EXPLAIN").any() else "PASS")
    return st, overall


def fmt(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "none"
    return f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"


# ------------------------------------------------------------------ published values at each site (comparison)
def published_values(z_sf_of):
    pv = {}
    for key, (_, _, _, sites) in PUBLISHED.items():
        for site in sites:
            for mode in ("step", "linear"):
                col, _ = published_column(key, site, z_sf_of[site], mode)
                mm = metrics(col)
                for met, v in mm.items():
                    if v is None or not np.isfinite(v):
                        continue
                    pv.setdefault((site, met), []).append(f"{key} {mode} {v:.2f}")
    return {k: "; ".join(v) for k, v in pv.items()}


# ------------------------------------------------------------------ report
def write_md(out, label, rec, tab, st, overall, title_note=""):
    L = []
    L.append(f"# G1 model gate: {label}\n")
    L.append(f"Written {rec['written']} (date command) by gate/g1_runner.py (D-B164 a). Protocol "
             "distill/consolidate/literature_gate.md; priors "
             + (f"{rec['priors']} (the consolidated table, corrected after the skeptic fold" if rec["priors"] == str(PRIORS)
                else f"{rec['priors']} (SENSITIVITY RUN on another window table, not the gate of record")
             + f"; md5 {rec['priors_md5']}). {title_note}\n")
    L.append(f"## Verdict: **{overall}**\n")
    L.append("| sub-region | verdict | rules | why (STOP) or what needs a tested explanation | diagnostics (never decide) |")
    L.append("|---|---|---|---|---|")
    for r in st.itertuples():
        why = r.stop_reasons if r.verdict == "STOP" else r.to_explain
        L.append(f"| {r.site} | {r.verdict} | {r.rules or '-'} | {why or '-'} | {r.diagnostics or '-'} |")
    L.append("")
    L.append("A STOP blocks the version (no relocation, registration, upload, figure or downstream build); only the PI "
             "overrides it, by a recorded decision naming each failing prior. EXPLAIN lets acceptance go ahead only "
             "with a tested explanation for each listed row in the product README (literature_gate.md section 6).\n")
    L.append("## Model and field\n")
    for k in ("nc", "nc_sha256", "version", "store", "field_source", "field_md5", "rock_field", "identity", "code_git",
              "lattice", "params_mask", "params_shallow_crust", "field_mask_json", "field_kept", "parent"):
        if k in rec:
            L.append(f"- {k}: `{json.dumps(rec[k], default=str)}`")
    L.append("")
    L.append("## Columns\n")
    L.append("| site | site lat, lon | cell (i, j) | model_cols.py cell (round) | seafloor at cell centre (merged surface, km bsl) "
             "| seafloor at the site point | fluid cells below the seafloor (A) |")
    L.append("|---|---|---|---|---|---|---|")
    for site, info in rec.get("columns", {}).items():
        L.append(f"| {site} | {SITES[site][0]:.2f}, {SITES[site][1]:.2f} | {info.get('i')}, {info.get('j')} | "
                 f"{info.get('i_round')}, {info.get('j_round')} | {info.get('z_sf', float('nan')):.3f} | "
                 f"{info.get('z_sf_site', float('nan')):.3f} | {info.get('fluid_cells', '')} |")
    L.append("")
    L.append("## Prior by prior\n")
    L.append("Primary value = variant A, the field as built (what the locator's rays cross away from a station). "
             "B first rock cell, C station column (rock field), D linear between cells; the Moho proxy is also read on "
             "A at 7.45 and 7.55 km/s (thr). Lateral = range of A over the 3 x 3 cells around the site (information "
             "only). Sensitivity = max(floor, spread of A-D and thr).\n")
    L.append("| prior | class | site | metric | value | A | B | C | D | thr 7.45 / 7.55 | lateral | sens. | pass | hard | verdict | dir | note |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in tab.itertuples():
        if r.verdict == "n/a":
            L.append(f"| {r.prior_id} | {r.cls} | all | - | - | - | - | - | - | - | - | - | - | - | n/a | | {r.rule_note} |")
            continue
        g = lambda k: fmt(getattr(r, k)) if getattr(r, k, None) is not None and not (isinstance(getattr(r, k), float) and np.isnan(getattr(r, k))) else "-"  # noqa: E731,E501
        lat = f"{fmt(r.lateral_min)}-{fmt(r.lateral_max)}" if hasattr(r, "lateral_min") and r.lateral_min == r.lateral_min else "-"
        thr = f"{g('value_thr745')} / {g('value_thr755')}" if r.metric == "z75" else ""
        L.append(f"| {r.prior_id} | {r.cls} | {r.site} | {r.metric} | {fmt(r.value)} | {g('value_A')} | {g('value_B')} | "
                 f"{g('value_C')} | {g('value_D')} | {thr} | {lat} | {r.sensitivity:.3g} | {fmt(r.pass_lo)}-{fmt(r.pass_hi)} | "
                 f"{fmt(r.hard_lo)}-{fmt(r.hard_hi)} | {r.verdict} | {r.direction} | {r.rule_note} |")
    L.append("")
    if "published" in tab and tab.published.astype(str).str.len().gt(0).any():
        L.append("## Published local models at the same sites (exact layers; step and linear)\n")
        L.append("| site | metric | this model | published |")
        L.append("|---|---|---|---|")
        for r in tab[tab.published.astype(str).str.len() > 0].drop_duplicates(["site", "metric"]).itertuples():
            L.append(f"| {r.site} | {r.metric} | {fmt(r.value)} | {r.published} |")
        L.append("")
    L.append("## Fixes against priors_tools/gate_eval.py and model_cols.py\n")
    L.append(__doc__.split("Fixes against priors_tools/gate_eval.py and model_cols.py (recorded in g1.md):")[1]
             .split("Usage")[0].strip().replace("\n     ", " ").replace("\n  ", "\n- "))
    L.append("")
    L.append("## Limits\n")
    L.append("- Column priors test the model under the events, not along the paths (literature_gate.md section 8); "
             "a passing column does not clear a forward-code error or a station-term double count (MP-OBS-S, scored at G2).")
    L.append("- Gorda priors are STOP class by analogy with L1 Juan de Fuca plate studies (sources L4); the Gorda Ridge "
             "column needs a ridge-specific prior (priors CSV notes).")
    L.append("- S4 site flags come from v6.1 near/far station counts (cat_near.csv); Nootka and the Oregon shelf are taken "
             "as far-station sites.")
    (out / "g1.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ main
def run_model(args):
    label = args.label or re.match(r"(v.+)\.nc$", Path(args.model).name).group(1)
    out = Path(args.out or GATE / label)
    out.mkdir(parents=True, exist_ok=True)
    priors = Path(args.priors)
    rec = dict(label=label, written=None, started=now(), priors=str(priors), priors_md5=md5(priors), argv=sys.argv)
    pri = pd.read_csv(priors)
    pri = pri[pri.stage == "model"]
    bad = check_sites(pri)
    if bad:
        raise SystemExit("site coordinates differ from the priors: " + "; ".join(bad))
    cols, (z0, dz, nz) = field_columns(args, out, rec)
    colvar, rec["columns"] = {}, {}
    lateral = {}
    for site, c in cols.items():
        var, fl = cell_variants(c["sA"], c["sR"], z0, dz, c["z_sf"])
        info = dict(column_i=c["i"], column_j=c["j"], seafloor_bsl=c["z_sf"], seafloor_site_point_bsl=c["z_sf_site_point"],
                    fluid_cells_below_seafloor=len(fl))
        colvar[site] = (var, info)
        rec["columns"][site] = dict(i=c["i"], j=c["j"], i_round=c["i_round_model_cols"], j_round=c["j_round_model_cols"],
                                    z_sf=c["z_sf"], z_sf_site=c["z_sf_site_point"], fluid_cells=len(fl),
                                    lon_c=c["lon_c"], lat_c=c["lat_c"])
        lat = []
        for (di, dj), (sA, sR, zsf) in c["lateral"].items():
            v2, _ = cell_variants(sA, sR, z0, dz, zsf)
            lat.append(metrics(v2["A"]))
        lateral[site] = lat
        # physical checks: finite, positive velocities in the sampled columns (S1: impossible values stop the gate)
        for k, col in var.items():
            if isinstance(col, CellColumn):
                for ph in ("P", "S"):
                    if not np.all(np.isfinite(col.vt[ph])) or np.any(col.vt[ph] <= 0):
                        raise SystemExit(f"{site} variant {k} {ph}: non-finite or non-positive velocity in the field")
    pv = published_values({s: c["z_sf"] for s, c in cols.items()})
    tab = evaluate(pri, colvar, label, pv)
    lmin, lmax = [], []
    for r in tab.itertuples():
        if r.verdict == "n/a":
            lmin.append(np.nan); lmax.append(np.nan); continue
        xs = [m[r.metric] for m in lateral[r.site] if m[r.metric] is not None and np.isfinite(m[r.metric])]
        lmin.append(min(xs) if xs else np.nan); lmax.append(max(xs) if xs else np.nan)
    tab["lateral_min"], tab["lateral_max"] = lmin, lmax
    parent = None
    if args.parent:
        parent = pd.read_csv(args.parent)
        rec["parent"] = args.parent
    st, overall = decide(tab, parent)
    rec["overall"] = overall
    rec["written"] = now()
    rec["identity_all_ok"] = all(x["identical"] for x in rec.get("identity", [])) if rec.get("identity") else None
    tab.to_csv(out / "g1_table.csv", index=False)
    st.to_csv(out / "g1_sites.csv", index=False)
    (out / "g1.json").write_text(json.dumps(rec | {"sites": st.to_dict("records")}, indent=1, default=str))
    note = ""
    if rec.get("identity") and not rec["identity_all_ok"]:
        note = ("WARNING: the field built here differs from the model's reference field (identity section); the chain's "
                "grids stage would stop on the same check.")
    write_md(out, label, rec, tab, st, overall, note)
    print(f"{label}: {overall}; " + "; ".join(f"{r.site} {r.verdict}{' (' + r.rules + ')' if r.rules else ''}"
                                               for r in st.itertuples()))
    print(f"wrote {out}/g1_table.csv, g1_sites.csv, g1.json, g1.md")
    return {"PASS": 0, "EXPLAIN": 2, "STOP": 3}[overall]


def run_selftest(args):
    """every published local model evaluated on the priors it is a source of, at its sites: exact (step and linear,
    as model_cols.py built the reference ranges) and rasterised as the locator's field would hold it (variants A-D).
    A published model that does not PASS its own priors with exact sampling means the runner is wrong (exit 1)."""
    out = Path(args.out or GATE / "published_selftest")
    out.mkdir(parents=True, exist_ok=True)
    pri = pd.read_csv(args.priors)
    pri = pri[pri.stage == "model"]
    # the seafloor at each site: the merged surface at the field cell holding the site (as for the models)
    sys.path.insert(0, str(args.code))
    os.environ.setdefault("MODEL_STORE", "/wd1/mdenolle_data/tomo_v1/models")
    import b4_time_grids as btg               # noqa: E402
    from b4_surface import surface_m          # noqa: E402
    G, proj = btg.G, btg.proj()
    z0, dz, nz = G["z0"], 1.0, btg.field_shape(1.0)[2]
    zsf = {}
    for site, (lat, lon) in SITES.items():
        x, y = proj(lon, lat)
        i, j = math.floor(x / 1e3 - G["x0"]), math.floor(y / 1e3 - G["y0"])
        lo_c, la_c = proj((G["x0"] + i + 0.5) * 1e3, (G["y0"] + j + 0.5) * 1e3, inverse=True)
        zsf[site] = -float(surface_m(np.array([lo_c]), np.array([la_c]))[0]) / 1e3
    tabs, rows = [], []
    src_map = {"MP-AX": ["wilcock2016_axial_HI"], "MP-EN": ["weekly2013_endeavour", "wilcock2002_endeavour"],
               "MP-BL": ["kuna2019", "ren2023", "christeson2010_BL302", "braunmiller2008"],
               "MP-NE": ["hutchinson2023_seajade_start", "au1984_EX2", "au1984_EX3"],
               "MP-FA": ["trehu2018_OR3", "stone2018_Oregon_Shelf"]}
    for key, (_, _, _, sites) in PUBLISHED.items():
        own = [r.prior_id for r in pri.itertuples() if any(r.prior_id.startswith(p) and key in ks for p, ks in src_map.items())]
        for mode in ("step", "linear"):
            colvar = {}
            for site in sites:
                ex, datum = published_column(key, site, zsf[site], mode)
                colvar[site] = ({"exact": ex}, dict(seafloor_bsl=zsf[site], datum=datum, mode=mode))
            t = evaluate(pri, colvar, f"{key} exact {mode}", only_priors=own)
            t["kind"], t["key"], t["mode"] = "exact", key, mode
            tabs.append(t)
            colvar = {}
            for site in sites:
                sA, sR = published_raster(key, zsf[site], mode, z0, dz, nz)
                var, fl = cell_variants(sA, sR, z0, dz, zsf[site])
                colvar[site] = (var, dict(seafloor_bsl=zsf[site], mode=mode, fluid_cells_below_seafloor=len(fl)))
            t = evaluate(pri, colvar, f"{key} raster {mode}", only_priors=own)
            t["kind"], t["key"], t["mode"] = "raster", key, mode
            tabs.append(t)
    tab = pd.concat([t.dropna(axis=1, how="all") for t in tabs], ignore_index=True)
    tab = tab[tab.verdict != "n/a"]
    # the published model's own S time is undefined where the table has no Vs: those rows are n/a, not FAIL
    nan_s = tab.metric.isin(["tS", "vpvs05", "vpvs_top15"]) & tab.value.isna()
    tab.loc[nan_s, ["verdict", "rule_note"]] = ["n/a", "no Vs in the published table"]
    tab.to_csv(out / "g1_table.csv", index=False)
    ex = tab[(tab.kind == "exact") & (tab.verdict != "n/a") & (tab.cls != "DIAGNOSTIC")]
    # (1) a published model must PASS each of its own STOP / EXPLAIN priors in at least one exact reading (layers as
    # given, or linear between layer tops); a reading that misses is a window-construction finding, not a runner error
    grp = ex.groupby(["key", "prior_id", "site", "metric"]).verdict.apply(lambda v: (v == "PASS").any())
    bad_ex = grp[~grp].reset_index()
    findings = ex[ex.verdict != "PASS"]
    # (2) the runner's exact metrics reproduce priors_tools/model_cols.csv PUBLISHED rows (independent code, 0.1 km
    # midpoint sampling): tolerances = that sampling (0.04 s, 0.1 km, 0.01 km/s); a layer boundary exactly at the
    # sampled depth (Vp at 10 km) is reported, not failed
    mc = pd.read_csv("/wd1/mdenolle_data/paper_plan/distill/consolidate/priors_tools/model_cols.csv")
    mc = mc[mc.model.str.startswith("PUBLISHED")].copy()
    mc["key"] = mc.model.str.replace("PUBLISHED ", "", regex=False).str.replace(" ", "_", regex=False)
    mc["mode"] = np.where(mc.source.str.contains("step"), "step", "linear")
    mcol = {"tP": ("tP_0_10", 0.04), "tS": ("tS_0_10", 0.04), "z75": ("z_vp7.5", 0.105), "vp05": ("vp_0.5", 0.01),
            "vp10": ("vp_10", 0.01)}
    cmp_rows = []
    for r in tab[tab.kind == "exact"].drop_duplicates(["key", "mode", "site", "metric"]).itertuples():
        if r.metric not in mcol or not np.isfinite(r.value if r.value is not None else np.nan):
            continue
        q = mc[(mc.key == r.key) & (mc["mode"] == r.mode) & (mc.site == r.site)]
        if q.empty:
            continue
        ref = float(q.iloc[0][mcol[r.metric][0]])
        d_, tol = float(r.value) - ref, mcol[r.metric][1]
        col, _ = published_column(r.key, r.site, zsf[r.site], r.mode)
        boundary = r.metric == "vp10" and abs(col.v("P", 9.95) - col.v("P", 10.05)) > 1e-6
        cmp_rows.append(dict(key=r.key, mode=r.mode, site=r.site, metric=r.metric, runner=float(r.value), model_cols=ref,
                             diff=d_, tol=tol, ok=abs(d_) <= tol or boundary,
                             note="layer boundary at 10 km bsf (step reading)" if boundary and abs(d_) > tol else ""))
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(out / "model_cols_agreement.csv", index=False)
    cmp_bad = cmp[~cmp.ok]
    ok = bad_ex.empty and cmp_bad.empty
    rs = tab[(tab.kind == "raster") & (tab.verdict != "n/a")]
    rs_nd = rs[rs.cls != "DIAGNOSTIC"]
    L = [f"# G1 runner self-test on the published local models\n",
         f"Written {now()} (date command) by gate/g1_runner.py --published-selftest. Each published local 1D model on disk "
         "(depth_lit tables) is evaluated on the model priors it is a source of, at the prior's sites, (1) exactly, in "
         "the two readings model_cols.py used to build the reference ranges (layers as given = step; linear between "
         "layer tops), and (2) rasterised as the locator's 1 km cell-centred, Earth-flattened field would hold it at the "
         "site (seafloor = merged surface at the cell centre), through the same variants A-D and sensitivity rule as a "
         "model. Criteria: a published model must PASS each of its own STOP- or EXPLAIN-class priors in at least one "
         "exact reading, and the runner's exact metrics must reproduce the independent priors_tools/model_cols.csv "
         "PUBLISHED rows within that script's 0.1 km sampling. Either failing means the runner is wrong.\n",
         f"## Result: {'RUNNER OK' if ok else 'RUNNER WRONG'}\n",
         f"- Own priors, exact: {grp.size} published-model x prior x site x metric cases (STOP / EXPLAIN class), "
         f"{int(grp.sum())} pass in at least one reading, {len(bad_ex)} pass in none.",
         f"- Agreement with model_cols.csv: {len(cmp)} values, {int(cmp.ok.sum())} within tolerance "
         f"(max |diff| tP {cmp[cmp.metric == 'tP']['diff'].abs().max():.3f} s, tS {cmp[cmp.metric == 'tS']['diff'].abs().max():.3f} s, "
         f"Moho proxy {cmp[cmp.metric == 'z75']['diff'].abs().max():.3f} km, Vp(0.5) {cmp[cmp.metric == 'vp05']['diff'].abs().max():.3f} km/s); "
         + ("; ".join(f"{r.key} {r.mode} {r.site} {r.metric}: {r.runner:.3f} vs {r.model_cols:.3f} ({r.note})"
                      for r in cmp[cmp.note != ""].itertuples()) or "no exception") + ".",
         f"- Rasterised as the locator holds them: {len(rs_nd)} STOP / EXPLAIN rows: "
         + ", ".join(f"{k} {v}" for k, v in rs_nd.verdict.value_counts().items())
         + f"; diagnostic rows: " + ", ".join(f"{k} {v}" for k, v in rs[rs.cls == 'DIAGNOSTIC'].verdict.value_counts().items()) + ".",
         ""]
    if not findings.empty:
        L.append("### Window-construction findings (a reading of a published model outside its own window)\n")
        for r in findings.itertuples():
            L.append(f"- {r.key} ({r.mode} reading) {r.prior_id} at {r.site}: {r.metric} {fmt(r.value)} against pass "
                     f"{fmt(r.pass_lo)}-{fmt(r.pass_hi)} ({r.verdict}). "
                     + ("The fold stage built the Explorer union window from the Au & Clowes step reading only "
                        "(2.06-2.08 s), while the Nootka window used both readings (1.71-2.36 s); Au & Clowes give the "
                        "velocity at the top of each layer, so both readings are approximations of the same model. "
                        "Consequence: the Explorer vertical-P pass window may be about 0.04 s too narrow at its fast "
                        "end; reported to the priors owner, the CSV is not changed here."
                        if r.key == "au1984_EX3" and r.prior_id == "MP-NE-tP-EX" else ""))
        L.append("")
    L.append("| published model | mode | sampling | prior | class | site | metric | value | A | B | C | D | pass | hard | verdict | note |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in tab.sort_values(["key", "prior_id", "site", "kind", "mode"]).itertuples():
        g = lambda k: fmt(getattr(r, k)) if getattr(r, k, None) is not None and np.isfinite(getattr(r, k)) else "-"  # noqa: E731
        L.append(f"| {r.key} | {r.mode} | {r.kind} | {r.prior_id} | {r.cls} | {r.site} | {r.metric} | {fmt(r.value)} | "
                 f"{g('value_A')} | {g('value_B')} | {g('value_C')} | {g('value_D')} | "
                 f"{fmt(r.pass_lo)}-{fmt(r.pass_hi)} | {fmt(r.hard_lo)}-{fmt(r.hard_hi)} | {r.verdict} | "
                 f"{r.rule_note if isinstance(r.rule_note, str) else ''} |")
    L.append("")
    L.append("Datums: bsl tables (SeaJade) converted with the seafloor at the site's cell; bsf tables as given; 'elev' "
             "tables (Stone 2018, Tréhu 2018 OR3) read as below the seafloor, as model_cols.py did (shelf seafloor "
             f"{zsf['Forearc OR shelf']:.2f} km bsl). Seafloor per site (merged surface at the cell centre, km bsl): "
             + ", ".join(f"{s} {v:.3f}" for s, v in zsf.items()) + ".")
    (out / "g1.md").write_text("\n".join(L) + "\n")
    print(f"self-test: {'RUNNER OK' if ok else 'RUNNER WRONG'}; own-prior cases {grp.size}, none passing {len(bad_ex)}; "
          f"model_cols agreement {int(cmp.ok.sum())}/{len(cmp)}; raster STOP/EXPLAIN rows {rs_nd.verdict.value_counts().to_dict()}; "
          f"window findings {len(findings)}")
    if not ok:
        print(bad_ex.to_string()); print(cmp_bad.to_string())
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", nargs="?", help="<store>/cascadia_obs_tomo/v<VERSION>.nc")
    ap.add_argument("--label", help="output label (default v<VERSION>)")
    ap.add_argument("--out", help="output folder (default gate/<label>)")
    ap.add_argument("--code", default=str(CODE_DEFAULT), help="workflow/10_tomography of the chain's code (b4_time_grids)")
    ap.add_argument("--field", help="read an existing field folder (field_1.<P|S>.buf [+ .rock.buf] or model.<P|S>.mod.buf) "
                                    "instead of building it")
    ap.add_argument("--reference-field", help="also compare the field md5 with <DIR>/reference.json")
    ap.add_argument("--parent", help="g1_table.csv of the parent version (rule S5)")
    ap.add_argument("--field-python", choices=sorted(FIELD_PY) + ["auto"], default="auto",
                    help="environment that builds the field; auto (default) = the one the chain's grids stage uses for "
                         "this model: 'default' when the store holds v<VERSION>_nll (written by b4_v62_model.py --nll in "
                         "the default env; the V63_MODEL driver patch then runs the grids stage there, MENV=$ENV), "
                         "else 'models' (the grids stage builds the reference field itself in $MPY)")
    ap.add_argument("--priors", default=str(PRIORS), help="window table (default: the consolidated priors_cascadia.csv; "
                                                         "another table = a sensitivity run, F12)")
    ap.add_argument("--keep-field", action="store_true", help="keep the built field (about 1.9 GB) in <out>/_work")
    ap.add_argument("--published-selftest", action="store_true")
    a = ap.parse_args()
    if a.published_selftest:
        sys.exit(run_selftest(a))
    if not a.model:
        ap.error("model netcdf required")
    sys.exit(run_model(a))


if __name__ == "__main__":
    main()
