"""Common inputs of the along-ridge style scoping study (D-B119 study 2, branch science/ridge-styles).

Read-only inputs: catalog v6.1, its segment join (D-B117 v2 boundaries), picks v4.1tc, the v6.1 NonLinLoc run outputs,
adopted boundaries v2, external catalogs under /wd1/mdenolle_data/external_geo/. Nothing here edits, moves, drops or
clamps an event. Outputs go to OUT. Scoping only: counts, coverage, location quality, time windows, overlaps.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

WD1 = Path("/wd1/mdenolle_data")
CAT = WD1 / "catalog_v6/v6.1/cascadia_catalog_v6.1.csv"
SEG = WD1 / "paper_plan/v6.1/events_segments_v61.parquet"
PICKS = WD1 / "catalog_v6/v6.1/Cascadia_picks_catalog_v4.1tc.csv.gz"
TERMS = WD1 / "catalog_v6/v6.1/station_terms_v6.1.in"
STATIONS = WD1 / "picks_share/stations/stations_ver5_v6.csv"
BOUNDS = WD1 / "paper_plan/plate_boundaries_v2/adopted_boundaries_v2.geojson"
Q2_EVENTS = WD1 / "paper_plan/q2_depth_limit/events_q2_main.parquet"
RUN = WD1 / "reloc_v61/run/v61"
MODEL = WD1 / "tomo_v1/models/cascadia_obs_tomo/v0.4.2.nc"
EXT = WD1 / "external_geo"
OUT = Path(os.environ.get("RIDGE_OUT", WD1 / "paper_plan/ridge_styles"))
WORK = Path(os.environ.get("RIDGE_WORK", OUT / "work"))
KM = 111.195

# Along-axis segments for COUNTING ONLY (approximate latitude bands within 15 km of a v2 spreading axis; to be fixed
# from bathymetry before any registered statistic). Axial and Endeavour also by the catalog's region boxes (pb_common).
SEGMENTS = [  # name, code, lat_min, lat_max, axis feature section codes
    ("Gorda Ridge, south (incl. Escanaba)", "GR_S", 40.3, 41.75, ("GR",)),
    ("Gorda Ridge, north", "GR_N", 41.75, 43.0, ("GR",)),
    ("Cleft", "CLEFT", 44.4, 44.95, ("JRS",)),
    ("Vance", "VANCE", 44.95, 45.6, ("JRS",)),
    ("Axial segment (Axial Seamount)", "AXIAL", 45.6, 46.2, ("JRS", "JRN")),
    ("CoAxial", "COAX", 46.2, 46.65, ("JRN",)),
    ("Northern Symmetric", "NSYM", 46.65, 47.5, ("JRN",)),
    ("Endeavour", "ENDV", 47.5, 48.35, ("JRN",)),
    ("West Valley / Explorer (PB2002 axes)", "EXPL", 48.35, 50.5, ("PB2002NOSR",)),
]
SEG_CODES = [s[1] for s in SEGMENTS]
SEG_NAMES = {s[1]: s[0] for s in SEGMENTS}
D_AXIS_KM = 15.0


def env_py():
    return "/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python"


@lru_cache(maxsize=1)
def axes():
    """Spreading-ridge polylines of the adopted v2 boundaries: list of (section_code, lon array, lat array)."""
    g = json.load(open(BOUNDS))
    out = []
    for f in g["features"]:
        p = f["properties"]
        if str(p.get("type", "")).startswith("spreading ridge") and "alternative" not in str(p.get("type")):
            xy = np.asarray(f["geometry"]["coordinates"], float)
            out.append((p.get("section_code"), xy[:, 0], xy[:, 1]))
    return out


@lru_cache(maxsize=1)
def transforms():
    g = json.load(open(BOUNDS))
    out = []
    for f in g["features"]:
        p = f["properties"]
        t = str(p.get("type", ""))
        if t.startswith("transform") and "alternative" not in t and "strand" not in t:
            xy = np.asarray(f["geometry"]["coordinates"], float)
            out.append((p.get("section_code"), xy[:, 0], xy[:, 1]))
    return out


def _seg_dist(lon, lat, x, y):
    """Distance (km) from points to a polyline (local equirectangular about each point)."""
    lon = np.asarray(lon, float)[:, None]
    lat = np.asarray(lat, float)[:, None]
    c = np.cos(np.radians(lat))
    ax, ay = (x[:-1][None, :] - lon) * c * KM, (y[:-1][None, :] - lat) * KM
    bx, by = (x[1:][None, :] - lon) * c * KM, (y[1:][None, :] - lat) * KM
    dx, dy = bx - ax, by - ay
    L2 = np.maximum(dx * dx + dy * dy, 1e-12)
    t = np.clip(-(ax * dx + ay * dy) / L2, 0, 1)
    px, py = ax + t * dx, ay + t * dy
    return np.sqrt(px * px + py * py).min(axis=1)


def dist_to_axis(lon, lat, codes=None, chunk=20000):
    """Distance (km) to the nearest v2 spreading axis (optionally of given section codes) and that axis' code."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    best = np.full(lon.size, np.inf)
    code = np.full(lon.size, "", dtype=object)
    for sc, x, y in axes():
        if codes and sc not in codes:
            continue
        for i in range(0, lon.size, chunk):
            d = _seg_dist(lon[i:i + chunk], lat[i:i + chunk], x, y)
            m = d < best[i:i + chunk]
            best[i:i + chunk][m] = d[m]
            code[i:i + chunk][m] = sc
    return best, code


def dist_to_transform(lon, lat, chunk=20000):
    """Distance (km) to the nearest v2 transform or step-over trace."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    best = np.full(lon.size, np.inf)
    for _, x, y in transforms():
        for i in range(0, lon.size, chunk):
            best[i:i + chunk] = np.minimum(best[i:i + chunk], _seg_dist(lon[i:i + chunk], lat[i:i + chunk], x, y))
    return best


def along_segment(lon, lat, d_axis=None, d_km=D_AXIS_KM):
    """Counting label: along-axis segment code when within d_km of a v2 spreading axis and closer to it than to any
    transform or step-over trace (transform priority as in pb_common's MFZ rule), else ''."""
    if d_axis is None:
        d_axis, _ = dist_to_axis(lon, lat)
    lat = np.asarray(lat, float)
    lab = np.full(lat.size, "", dtype=object)
    near = (d_axis <= d_km) & (d_axis < dist_to_transform(lon, lat))
    for _, code, a, b, _ in SEGMENTS:
        lab[near & (lat >= a) & (lat < b)] = code
    return lab


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def load_catalog():
    """v6.1 catalog joined with the v2 segment table (read only)."""
    cat = pd.read_csv(CAT, low_memory=False)
    seg = pd.read_parquet(SEG)[["ID", "seg", "seg_type", "d_osr", "abc", "is_eq", "review_P1", "bsf"]]
    c = cat.merge(seg, on="ID", how="left")
    c["t"] = pd.to_datetime(c.time, errors="coerce")
    return c


def stations():
    st = pd.read_csv(STATIONS)
    st["sid"] = st.station + "." + st.network
    return st
