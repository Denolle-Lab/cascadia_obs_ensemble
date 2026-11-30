"""Plate ends scoping (D-B119 study 1): Gorda against the Endeavour side of the Juan de Fuca plate. Shared paths,
domains and loaders.

SCOPING ONLY. Allowed: counts, coverage, location quality, station geometry, time windows, catalog overlap, thermal-model
inputs, power from counts. Not allowed: any candidate test statistic for the northern plate or the comparison (D90 minus
an isotherm, depth percentiles, b-value contrasts, rate contrasts). Nothing here returns a depth percentile of a
northern unit; plate_ends_inventory.py only counts.

Depths: km below sea level (bsl), positive down, as in pb_common and q2_common.
Python: LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib
/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python -I (scripts read downloaded files).
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pb_common as P          # noqa: E402
import q2_common as Q          # noqa: E402

ROOT = HERE.parents[1]
WD1 = Path("/wd1/mdenolle_data")
OUT = WD1 / "paper_plan/plate_ends"           # report, figures, tables
WORK = OUT / "work"
GIT_OUT = ROOT / "data/paper_plan/plate_ends"  # small tables + RULES_draft.md (git)
EXT = WD1 / "external_geo"
CAT = WD1 / "catalog_v6/v6.1/cascadia_catalog_v6.1.csv"
SEGTAB = WD1 / "paper_plan/v6.1/events_segments_v61.parquet"
SEG_MD5 = "cc5e6918962fe73be3e91ae72da92f9d"
PICKS = WD1 / "catalog_v6/v6.1/Cascadia_picks_catalog_v4.1tc.csv.gz"
STA = ROOT / "data/station_coverage_review_2026-09-30.csv"
BOUNDS = WD1 / "paper_plan/plate_boundaries_v2/adopted_boundaries_v2.geojson"
COMCAT_MT = Path("/home/mdenolle/wt_figs2/data/focal/comcat_mt.csv")

# external downloads of this study (each in its own directory; read-only after download)
D_KRAUSS = EXT / "plates_krauss2023_endeavour"
KRAUSS_V1 = D_KRAUSS / "extract/MGDS_Download/JdF:Endeavour_Wilcock/JdF_Endeavour_earthquake_catalog_v1.txt.gz"
KRAUSS_V2 = D_KRAUSS / "extract/MGDS_Download/JdF:Endeavour_Wilcock/JdF_Endeavour_earthquake_catalog_v2.txt.gz"
D_NRCAN = EXT / "plates_nrcan_north"
D_ISC = EXT / "plates_isc_bulletin"
D_COMCAT = EXT / "plates_comcat_events"
D_GCMT = EXT / "plates_gcmt"
D_EHB = EXT / "plates_isc_ehb"
# downloads of other sessions used read-only (provenance in PROVENANCE.csv)
KEMF_SS = (EXT / "ridge_krauss2025_endeavour_kemf/MGDS_Download/JdF:Endeavour_Wilcock/"
           "Data_JdF_Endeavour_20112017_SingleStation_earthquake_catalog.txt")
NIKSEJEL = EXT / "pbv2_niksejel2026_offcasc/cascadia_catalog_Niksejel_Zhang_2026.csv"
GONG = EXT / "pbv2_gong2025_mtj/growclust_catalog.txt"
SAVARD = EXT / "pbv2_savard2020_nvi/nvi_final_model_relocations.dat"
HF = EXT / "ghfdb_r2024/extract/IHFC_2024_GHFDB_v.2026.03.txt"
AGE = EXT / "agegrid_seton2020/age.2020.1.GTS2012.1m.nc"

# download boxes (lon0, lon1, lat0, lat1)
BOX = {"north": (-131.5, -124.5, 46.0, 51.5), "south": (-128.5, -123.5, 39.5, 43.0)}
T_CAT = ("2010-01-01", "2017-01-01")          # catalog v6.1 span

# scoping units: v6.1 segment codes (pb_common, PB_AXES v2) split by latitude where needed
#   north end: young JdF plate east of Endeavour (JP north of 46.5 N), Endeavour axis (EN), JdF ridge north of
#   46.5 N (JR), Explorer plate / Nootka (EXP), Explorer ridge (EXR), Sovanco (SOV)
#   south end: Gorda plate interior (GP), Mendocino fault zone (MFZ), Gorda Ridge (GR), triple junction (MTJ)
#   middle control: JdF plate interior 43-46.5 N (JP central: the rigid part of the plate)
LAT_SPLIT = 46.5
UNITS = {
    "N-JP": ("JdF plate interior north of 46.5 N (Endeavour side)", "north", "intraplate"),
    "N-EXP": ("Explorer plate and Nootka fault zone", "north", "intraplate / plate edge"),
    "N-EN": ("Endeavour segment (ridge axis)", "north", "ridge"),
    "N-JR": ("JdF ridge north of 46.5 N, outside the Endeavour box", "north", "ridge"),
    "N-EXR": ("Explorer ridge", "north", "ridge"),
    "N-SOV": ("Sovanco transform", "north", "transform"),
    "S-GP": ("Gorda plate interior", "south", "intraplate"),
    "S-MFZ": ("Mendocino fault zone", "south", "transform"),
    "S-GR": ("Gorda Ridge", "south", "ridge"),
    "S-MTJ": ("Mendocino triple junction", "south", "triple junction"),
    "C-JP": ("JdF plate interior 43-46.5 N (central control)", "middle", "intraplate"),
}
SEED = 2026113021
log = P.log


def unit_of(seg, lat):
    seg = np.asarray(seg, dtype=object)
    lat = np.asarray(lat, float)
    u = np.full(len(seg), "", dtype=object)
    u[(seg == "JP") & (lat >= LAT_SPLIT)] = "N-JP"
    u[(seg == "JP") & (lat < LAT_SPLIT)] = "C-JP"
    u[seg == "EXP"] = "N-EXP"
    u[seg == "EN"] = "N-EN"
    u[(seg == "JR") & (lat >= LAT_SPLIT)] = "N-JR"
    u[seg == "EXR"] = "N-EXR"
    u[seg == "SOV"] = "N-SOV"
    u[seg == "GP"] = "S-GP"
    u[seg == "MFZ"] = "S-MFZ"
    u[seg == "GR"] = "S-GR"
    u[seg == "MTJ"] = "S-MTJ"
    return u


def md5(path, n=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def git_head():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def now():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M:%S %Z"], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------ v6.1
CAT_EXTRA = ["ID", "n_sta", "dist_min", "dist_med", "ell_len3", "review_depth_unreliable", "coherence_relocated",
             "loc_pass", "rms"]


def ours():
    """v6.1 located events joined to the v2 segment table (md5 checked) and the scoping unit. Depth columns are kept
    for the catalog record but no function in this study summarises them for a northern unit."""
    m = md5(SEGTAB)
    assert m == SEG_MD5, f"segment table md5 {m} != {SEG_MD5}"
    s = pd.read_parquet(SEGTAB)
    c = pd.read_csv(CAT, usecols=CAT_EXTRA, low_memory=False)
    s = s.merge(c, on="ID", how="left", validate="one_to_one")
    s["unit"] = unit_of(s.seg.values, s.lat.values)
    s["te"] = s.t.astype("int64").to_numpy() / 1e9
    s["year"] = s.t.dt.year
    return s


def stations():
    st = pd.read_csv(STA)
    st["s0"] = pd.to_datetime(st.start).astype("int64").to_numpy() / 1e9
    st["s1"] = pd.to_datetime(st.end.fillna("2030-01-01")).astype("int64").to_numpy() / 1e9 + 86400.0
    st["code"] = st.station + "." + st.network
    return st


def picked_stations():
    """Stations with at least one pick in the v6.1 picks file, with pick counts and first/last pick time."""
    f = WORK / "picks_slim.parquet"
    if f.exists():
        p = pd.read_parquet(f)
    else:
        p = pd.read_csv(PICKS, skipinitialspace=True, usecols=["event_ID", "pick_datetime", "station", "phase"])
        WORK.mkdir(parents=True, exist_ok=True)
        p.to_parquet(f)
    return p


# ------------------------------------------------------------------ external catalogs (read with python -I)
def krauss(version=2):
    f = KRAUSS_V2 if version == 2 else KRAUSS_V1
    if version == 2:
        k = pd.read_csv(f, sep="\t")
        k["t"] = pd.to_datetime(k.time, utc=True, format="ISO8601")
    else:
        k = pd.read_csv(f, sep=r"\s+", comment="#")
        k["t"] = pd.to_datetime(k.time, format="%Y%m%d:%H%M%S.%f", utc=True)
    k["te"] = k.t.astype("int64").to_numpy() / 1e9
    return k


def kemf_single_station():
    k = pd.read_csv(KEMF_SS, sep="\t")
    k = k.loc[:, ~k.columns.str.startswith("Unnamed")]
    k.columns = ["time", "range_km", "moment", "mw"]
    k["t"] = pd.to_datetime(k.time, utc=True)
    k["te"] = k.t.astype("int64").to_numpy() / 1e9
    return k


def fdsn_text(path):
    d = pd.read_csv(path, sep="|")
    d.columns = [c.strip().lstrip("#") for c in d.columns]
    d = d[~d.iloc[:, 0].astype(str).str.startswith("#")].copy()      # ISC appends '# Agencies ...' footer lines
    for k in ("Latitude", "Longitude", "Depth/km", "Magnitude"):
        if k in d:
            d[k] = pd.to_numeric(d[k], errors="coerce")
    d = d[d.Latitude.notna() & d.Longitude.notna()].copy()
    d["t"] = pd.to_datetime(d.Time, utc=True, format="ISO8601")
    d["te"] = d.t.astype("int64").to_numpy() / 1e9
    return d


def nrcan():
    fs = sorted(D_NRCAN.glob("nrcan_north_*.txt"))
    return pd.concat([fdsn_text(f) for f in fs if f.stat().st_size > 100], ignore_index=True)


def isc(box):
    fs = sorted(D_ISC.glob(f"isc_{box}_*.txt"))
    return pd.concat([fdsn_text(f) for f in fs if f.stat().st_size > 100], ignore_index=True)


def comcat(box):
    fs = sorted(D_COMCAT.glob(f"comcat_{box}_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs if f.stat().st_size > 100], ignore_index=True)
    d["t"] = pd.to_datetime(d.time, utc=True, format="ISO8601")
    d["te"] = d.t.astype("int64").to_numpy() / 1e9
    return d.drop_duplicates("id")


def gcmt(box):
    rows = []
    for f in sorted(D_GCMT.glob(f"gcmt_{box}_*.txt")):
        for ln in open(f):
            p = ln.split()
            if len(p) == 13 and p[-1].endswith("A") and p[0].lstrip("-").replace(".", "").isdigit():
                rows.append(dict(lon=float(p[0]), lat=float(p[1]), depth=float(p[2]), mrr=float(p[3]),
                                 mtt=float(p[4]), mpp=float(p[5]), mrt=float(p[6]), mrp=float(p[7]),
                                 mtp=float(p[8]), iexp=int(p[9]), name=p[12]))
    g = pd.DataFrame(rows).drop_duplicates("name")
    m0 = np.sqrt((g.mrr ** 2 + g.mtt ** 2 + g.mpp ** 2 + 2 * (g.mrt ** 2 + g.mrp ** 2 + g.mtp ** 2)) / 2) * 10.0 ** g.iexp
    g["mw"] = 2 / 3 * (np.log10(m0) - 16.1)
    def when(n):
        s = n.lstrip("BCMS")
        if len(s) >= 13:                                    # YYYYMMDDhhmmA (2004 onward)
            return pd.Timestamp(f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}:{s[10:12]}", tz="UTC")
        y = int(s[4:6])                                     # MMDDYYA (1976-2004)
        return pd.Timestamp(f"{1900 + y if y >= 76 else 2000 + y}-{s[:2]}-{s[2:4]}", tz="UTC")
    g["t"] = [when(n) for n in g.name]
    return g


def ehb(box):
    """ISC-EHB CATCSV rows from the saved search page: EVENTID, DATE, TIME, LAT, LON, DEPTH, DEPFIX, DEPQUAL, mags."""
    import html as H
    import re
    txt = (D_EHB / f"ehb_{box}_1964_2022.html").read_text(errors="replace")
    txt = H.unescape(re.sub(r"<[^>]+>", "", txt))
    rows = []
    for ln in txt.splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 10 and p[0].isdigit() and p[2] == "ISC-EHB":
            rows.append(dict(eventid=p[0], type=p[1], date=p[3], time=p[4], lat=float(p[5]), lon=float(p[6]),
                             depth=float(p[7]) if p[7] else np.nan, depfix=p[8] == "TRUE", depqual=p[9],
                             mag=float(p[12]) if len(p) > 12 and p[12] else np.nan,
                             magtype=p[11] if len(p) > 11 else ""))
    e = pd.DataFrame(rows)
    e["t"] = pd.to_datetime(e.date + "T" + e.time, utc=True, format="ISO8601")
    e["te"] = e.t.astype("int64").to_numpy() / 1e9
    return e


def boundaries():
    import json
    return json.loads(BOUNDS.read_text())
