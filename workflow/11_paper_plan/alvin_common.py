"""D-B119 scoping study (3): Alvin Canyon fault and the central Oregon 'seamount' cluster. Shared paths and loaders.

SCOPING ONLY. Allowed here: counts, coverage, location quality, literature, external geometry, power from counts, and a
map of epicentres. NOT computed here (reserved for the registered test): depth relative to the plate interface,
mechanism class shares and cluster-orientation fits for the clusters below.

Depths: km below sea level, positive down (v6.1 convention).
External data are untrusted: read only through these loaders (Python run with -I from this directory).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BIG = Path("/wd1/mdenolle_data/paper_plan/alvin_canyon")
EXT = Path("/wd1/mdenolle_data/external_geo")
V61 = Path("/wd1/mdenolle_data/catalog_v6/v6.1")
CAT = V61 / "cascadia_catalog_v6.1.csv"
PICKS = V61 / "Cascadia_picks_catalog_v4.1tc.csv.gz"
STA = ROOT / "data/station_coverage_review_2026-09-30.csv"
SLAB2 = Path("/home/mdenolle/cascadia_obs_ensemble/data/slab2/cas_slab2_dep.xyz")
PB2002 = ROOT / "data/tectonics/PB2002_steps.json"
QFAULTS = EXT / "pbv2_usgs_qfaults/Qfaults_GIS.zip"
WATT = EXT / "pbv2_usgs_watt2026_cascadia_offshore/cascadia_offshore_qfaults.zip"
DS633 = EXT / "alvin_mccrory2012_ds633/DS633_Data.zip"
EMAG = EXT / "alvin_emag2v3/emag2v3_sealevel_box.tif"
GRAV = EXT / "alvin_sandwell_grav_v33.1/grav_v33.1_43-46N_126.5-123.5W.xyz"
GEBCO = EXT / "gebco_2026/gebco_2026_n90.0_s0.0_w-180.0_e-90.0_geotiff.tif"
COMCAT = EXT / "alvin_comcat_central_or/comcat_43.5-45.5N_126-123.6W_1970-2026.csv"
COMCAT_MT = EXT / "alvin_comcat_central_or/comcat_mt_43.5-45.5N_126-123.6W.geojson"
COMCAT_FM = EXT / "alvin_comcat_central_or/comcat_fm_43.5-45.5N_126-123.6W.geojson"
MORTON = EXT / "alvin_morton2018_gsa2018361/2018361.pdf"
TREHU08 = EXT / "alvin_trehu2008_gsa2008032/2008032.pdf"
NZ = EXT / "pbv2_niksejel2026_offcasc/cascadia_catalog_Niksejel_Zhang_2026.csv"
TRACKA_CLU = Path("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters")
TRACKA_FLT = Path("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/faults")
GEOM = BIG / "alvin_geometry_frozen.json"

KM = 111.195
BOX = (-126.0, -123.6, 43.6, 45.4)           # lon0, lon1, lat0, lat1: map and inventory box
W0, W1 = pd.Timestamp("2010-01-01", tz="UTC"), pd.Timestamp("2017-01-01", tz="UTC")

# ---------------------------------------------------------------- study zones, fixed before any discriminating statistic
# Circles (no orientation bias). Centres S and N: medians of the two clusters of Morton, Bilek & Rowe (2018, Table S1,
# independent CI catalog); W: the PI's coarse-grid group (v6.1 epicentres, 44.5 N 125.2 W). Radius 12 km for all three.
# T: the zone around the landward (SE) tip of the Alvin Canyon fault trace (USGS Qfault 797), radius 15 km.
ZONES = {
    "S": dict(lat=44.367, lon=-124.436, r_km=12.0,
              label="S: southern ('seamount') cluster, Morton et al. 2018 median; Trehu et al. 2012 southern cluster"),
    "N": dict(lat=44.582, lon=-124.292, r_km=12.0,
              label="N: northern cluster over gravity low G2 (Trehu et al. 2012); Morton et al. 2018 median"),
    "W": dict(lat=44.50, lon=-125.20, r_km=12.0,
              label="W: group near the deformation front on the Alvin Canyon trace (PI coarse grid)"),
}
TIP_R_KM = 15.0


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def hav(lat1, lon1, lat2, lon2):
    """Great-circle distance (km)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def xy_km(lon, lat, lon0, lat0):
    """Local east/north km about (lon0, lat0)."""
    return ((np.asarray(lon) - lon0) * KM * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * KM)


# ---------------------------------------------------------------- catalog
CAT_COLS = ["ID", "time", "lat", "lon", "depth", "tier", "nphs", "n_sta", "gap", "rms", "h_min", "h_max", "sig_z",
            "ell_len3", "dist_min", "dist_med", "region", "depth_quality", "floor_limited", "far_only", "five_phase",
            "event_flag", "review_depth_unreliable", "v4_lat", "v4_lon", "v4_depth", "shift_h_km", "shift_z_km",
            "shift_z_v51_km", "M", "M_type", "Mw_mt", "comcat_id", "loc_source", "above_surface"]


def catalog_box(box=BOX):
    c = pd.read_csv(CAT, usecols=CAT_COLS, low_memory=False)
    c = c[c.lat.between(box[2], box[3]) & c.lon.between(box[0], box[1])].copy()
    c["t"] = pd.to_datetime(c.time, utc=True, format="ISO8601")
    c["year"] = c.t.dt.year
    c["dep_year"] = np.where(c.t.dt.month >= 8, c.year, c.year - 1)    # CI deployment year Aug Y - Jul Y+1
    return c.reset_index(drop=True)


def zone_of(lat, lon):
    """Zone label per event (S, N, W or ''), nearest centre if several overlap (they do not at r = 12 km)."""
    lab = np.full(len(lat), "", dtype=object)
    best = np.full(len(lat), np.inf)
    for k, z in ZONES.items():
        d = hav(lat, lon, z["lat"], z["lon"])
        m = (d <= z["r_km"]) & (d < best)
        lab[m], best[m] = k, d[m]
    return lab


# ---------------------------------------------------------------- stations
def stations():
    st = pd.read_csv(STA)
    st["s0"] = pd.to_datetime(st.start, utc=True)
    st["s1"] = pd.to_datetime(st.end.fillna("2030-01-01"), utc=True) + pd.Timedelta(days=1)   # open-ended = still on
    st["code"] = st.station + "." + st.network
    st["obs"] = st.elev < 0
    return st


def nearest_station(t, lat, lon, st, which="any"):
    """Horizontal km to the nearest station operating at time t; which = any | obs | land."""
    s = st if which == "any" else st[st.obs] if which == "obs" else st[~st.obs]
    out = np.full(len(t), np.nan)
    tv = pd.to_datetime(pd.Series(t), utc=True).values
    s0, s1 = s.s0.values, s.s1.values
    for i in range(len(tv)):
        on = (s0 <= tv[i]) & (s1 >= tv[i])
        if on.any():
            out[i] = hav(lat[i], lon[i], s.lat.values[on], s.lon.values[on]).min()
    return out


# ---------------------------------------------------------------- frozen geometry
def geometry():
    return json.loads(GEOM.read_text())


def slab2_fn():
    from scipy.interpolate import RegularGridInterpolator
    s = pd.read_csv(SLAB2, header=None, names=["lon", "lat", "z"])
    s["lon"] = np.where(s.lon > 180, s.lon - 360, s.lon)
    lo, la = np.sort(s.lon.unique()), np.sort(s.lat.unique())
    g = s.pivot_table(index="lat", columns="lon", values="z", dropna=False).reindex(index=la, columns=lo).values
    f = RegularGridInterpolator((la, lo), -g, bounds_error=False, fill_value=np.nan)
    return lambda lon, lat: f(np.c_[np.asarray(lat, float), np.asarray(lon, float)])


def mccrory_grid():
    """McCrory et al. (2012) modelled slab-top grid (DS 633 v1.2): lon, lat, depth km positive down."""
    import zipfile
    with zipfile.ZipFile(DS633) as z:
        with z.open("DS633_Data/DS633_ASCII_GIS_Data/Modeled_slab_XYZ_Grid_GCS_WGS84.txt") as f:
            raw = f.read().decode("latin-1").splitlines()
    rows = []
    for ln in raw:
        p = ln.replace(",", " ").split()
        if len(p) >= 3:
            try:
                rows.append((float(p[0]), float(p[1]), float(p[2])))
            except ValueError:
                continue
    g = pd.DataFrame(rows, columns=["lon", "lat", "z"])
    g["lon"] = np.where(g.lon > 180, g.lon - 360, g.lon)
    g["depth"] = np.abs(g.z)                     # file gives depth as negative elevation (km); checked in geometry
    return g


def mccrory_fn():
    from scipy.interpolate import griddata
    g = mccrory_grid()
    pts = g[["lon", "lat"]].values
    return lambda lon, lat: griddata(pts, g.depth.values, np.c_[np.asarray(lon, float), np.asarray(lat, float)],
                                     method="linear")


def log(*a):
    print(pd.Timestamp.now(tz="America/Los_Angeles").strftime("%H:%M:%S"), *a, flush=True)
