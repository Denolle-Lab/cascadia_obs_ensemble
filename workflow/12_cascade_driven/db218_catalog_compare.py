#!/usr/bin/env python
"""db218_catalog_compare.py: D-B218 (2) comparison of v4B (primary) and v6.3 with the other earthquake catalogs of the
Cascadia / Juan de Fuca plate region (plan EL-361, brief FINAL_DB218/BRIEF_CATALOGS.md).

- Inventory: every catalog file on disk (external_geo, FINAL_DB213 external, literature data releases) and the public
  downloads of FINAL_DB218/external (NRCan for the full v4B area, the Wilcock-group OOI Axial catalog), with method,
  period, area, rows, magnitude type and range, published completeness (source named) and the boundary types inside
  the overlap. Catalogs that cannot be matched (no time, no epicentre, no time overlap, subset of another row,
  moment-tensor list under 50 events in the overlap) are listed with the reason.
- Overlap per catalog: time = intersection of their period (first to last valid origin time) with 2010-01-01 to
  2017-01-01; area = union over query parts of the convex hull of their events buffered by 10 km (Albers equal area),
  intersected with the convex hull of all v4B events.
- Matching (paper rule, McBrearty's matcher): match_catalogs(ours, theirs, temporal_win=10.0, spatial_win=50e3,
  distance="epicentral", solver="lsa") with arrays (lat, lon, 0, t in s), once per pair, on the full catalogs inside
  the overlap period (+-10 s), then counted by subset. The call is made per time chunk cut only at gaps longer than
  10 s in the merged origin times; no candidate pair can cross such a gap, so the assignment equals one call on the
  whole period (checked on two catalogs, checks.csv).
- Counts: theirs in overlap, matched in v4B (and how many partners are in the v4B analysis set: is_earthquake_v4b and
  spatial_sigma_km <= p80), missed with their median magnitude and the number at or above our Mc (maximum curvature +
  0.2 of v4B M inside the overlap, s1_common.mc_maxc); ours in overlap, ours not in theirs and how many of those sit
  at or above their published completeness (scales differ, stated); the same for v6.3; median epicentral and time
  offsets of matched pairs. accounting.csv accounts for every row.
- Figure F1: overlap areas over the v4B epicentre density with GEBCO 2026, the 0 m contour and PB2002; matched and
  missed fractions per catalog.

Epicentres and origin times only (no depth, D-B211); counts and percentages only (no p-values, D-B187). Per-event
match tables stay on /wd1 (matches/*.parquet). Code only, no data in git.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s1_common import mc_maxc  # noqa: E402

sys.path.insert(0, "/wd1/mdenolle_data/paper_plan/tools/event_matching")
from event_matching import match_catalogs  # noqa: E402

MATCHER = Path("/wd1/mdenolle_data/paper_plan/tools/event_matching/event_matching.py")
RUN = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
OUT = RUN / "FINAL_DB218/catalog_compare"
MDIR = OUT / "matches"
FIGD = RUN / "figs_DB218"
EXTD = RUN / "FINAL_DB218/external"
EG = Path("/wd1/mdenolle_data/external_geo")
JDF = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/depth_lit/sources/jdf_forearc")
V4B = RUN / "ingest/v4B_events.parquet"
V63 = Path("/wd1/mdenolle_data/catalog_v6/v6.3_staging/catalog_b4_v6.3.csv")
ANSS = Path("/wd1/mdenolle_data/catalog_v6/v6.3_staging/magnitudes/anss_2010-16.csv")
NCDD = RUN / "FINAL_DB213/mfz_offset/external/NCAeqDD.v201112.1.gz"
NRC_DB213 = RUN / "FINAL_DB213/mag_probe/ext_nrcan/nrcan_2010_2016.txt"
NRC_FULL = EXTD / "nrcan_2010_2016_full"
OOI = EXTD / "axial_ooi_wilcock/hypo71.dat"
PB2002 = "/home/mdenolle/wt_v4b_ds/data/tectonics/PB2002_boundaries.json"
GEBCO = "/wd1/mdenolle_data/external_geo/derived/gebco_subset/gebco_2026_cascadia.bil"

T0 = pd.Timestamp("2010-01-01", tz="UTC")
T1 = pd.Timestamp("2017-01-01", tz="UTC")
EPOCH = T0
TW, SW = 10.0, 50e3          # matcher windows (s, m): the paper rule
BUF = 10e3                   # hull buffer (m)
CHUNK = 3000                 # events per matcher call (cut only at gaps > TW)
P80_BRIEF = 22.0417          # brief: 80th percentile of v4B spatial_sigma_km
N_P80_BRIEF = 134054
MT_MIN = 50                  # moment-tensor lists with fewer events in the overlap are not matched (brief)
AEA = pyproj.CRS.from_proj4("+proj=aea +lat_1=40 +lat_2=50 +lat_0=45 +lon_0=-126 +datum=WGS84 +units=m +no_defs")
FWD = pyproj.Transformer.from_crs("EPSG:4326", AEA, always_xy=True)
INV = pyproj.Transformer.from_crs(AEA, "EPSG:4326", always_xy=True)
SEGTYPE = {"ridge": "ridge", "transform": "transform", "triple junction": "triple junction",
           "subduction": "slab and forearc", "intraplate": "plate interior", "arc": "arc",
           "crustal": "upper-plate crust (Puget)", "other": "other (NAPA, OC)"}
V4B_SCALE = "v4B M (GENIE magnitude, scale not documented; read as Mw in A3.3)"
M_LARGE = 4.5                # catalog-build A3: every network event of M >= 4.5 is looked for
NEAR = (60.0, 150.0)         # a missed large event 'has a v4B event nearby' within 60 s and 150 km
G = {}                       # v4B KD-tree and segment labels, set in main()
SEG_ROWS, LARGE_ROWS = [], []
COMMENT_LINES = {}           # FDSN text trailer lines starting with '#' (agency lists), skipped and counted
NO_SEG = "no v4B event within 50 km"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc(s, fmt="ISO8601"):
    return pd.to_datetime(s, utc=True, format=fmt, errors="coerce")


def hms(date, clock):
    """Date plus HH:MM:SS.ss with the seconds added as a duration (keeps rows written with 60.00 s)."""
    c = pd.Series(clock, dtype=str).str.strip()
    hm = c.str.extract(r"^(\d{1,2}):(\d{1,2}):([\d.]+)$")
    base = utc(pd.Series(date, dtype=str).str.replace("/", "-").str.strip() + "T" + hm[0].str.zfill(2) + ":"
               + hm[1].str.zfill(2), "%Y-%m-%dT%H:%M")
    return base + pd.to_timedelta(pd.to_numeric(hm[2], errors="coerce"), unit="s")


def tsec(t):
    return (t - EPOCH).dt.total_seconds().to_numpy(float)


def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.deg2rad, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def frame(id_, t, lat, lon, mag=np.nan, mtype="", etype="", part="all"):
    d = pd.DataFrame(dict(id=np.asarray(id_).astype(str), t=t, lat=pd.to_numeric(lat, errors="coerce"),
                          lon=pd.to_numeric(lon, errors="coerce")))
    d["mag"] = pd.to_numeric(pd.Series(mag, index=d.index) if np.ndim(mag) else mag, errors="coerce")
    d["mtype"] = mtype
    d["etype"] = etype
    d["part"] = part
    return d.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ loaders
def ld_anss():
    a = pd.read_csv(ANSS, index_col=0, low_memory=False)
    return frame(a["id"], utc(a.time), a.latitude, a.longitude, a.mag.to_numpy(), a.magType.fillna("").to_numpy(),
                 a["type"].fillna("").to_numpy())


def read_fdsn_text(paths):
    out = []
    for p in paths:
        txt = Path(p).read_text(errors="replace")
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        if not lines or not lines[0].startswith("#"):
            raise RuntimeError(f"unexpected FDSN text header in {p}")
        skip = [ln for ln in lines[1:] if ln.startswith("#")]
        COMMENT_LINES[str(Path(p).parent.name)] = COMMENT_LINES.get(str(Path(p).parent.name), 0) + len(skip)
        lines = [lines[0]] + [ln for ln in lines[1:] if not ln.startswith("#")]
        out.append(pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str).assign(_file=Path(p).name))
    d = pd.concat(out, ignore_index=True)
    d.columns = [c.lstrip("#").strip() for c in d.columns]
    return d


def ld_nrcan():
    d = read_fdsn_text(sorted(NRC_FULL.glob("nrcan_20*.txt")))
    return frame(d.EventID, utc(d.Time), d.Latitude, d.Longitude, d.Magnitude.to_numpy(), d.MagType.fillna("").to_numpy())


def ld_ncdd():
    d = pd.read_csv(NCDD, sep=r"\s+", skiprows=79, header=None, compression="gzip",
                    names=["yr", "mo", "dy", "hr", "mi", "sec", "lat", "lon", "dep", "eh1", "eh2", "az", "ez", "mag",
                           "id"])
    t = pd.to_datetime(dict(year=d.yr, month=d.mo, day=d.dy, hour=d.hr, minute=d.mi), utc=True, errors="coerce") + \
        pd.to_timedelta(d.sec, unit="s")
    return frame(d.id, t, d.lat, d.lon, d.mag.to_numpy(), "ML (NCSN, README)")


def ld_isc():
    fs = sorted((EG / "plates_isc_bulletin").glob("isc_*_201[0-6].txt"))
    d = read_fdsn_text(fs)
    part = d._file.str.extract(r"isc_(north|south)_")[0].to_numpy()
    return frame(d.EventID, utc(d.Time), d.Latitude, d.Longitude, d.Magnitude.to_numpy(), d.MagType.fillna("").to_numpy(),
                 d.EventType.fillna("").to_numpy(), part)


def ld_ehb():
    rows = []
    rx = re.compile(r"^\s*(\d{6,})\s*,\s*(\w+)\s*,\s*ISC-EHB\s*,\s*(\d{4}-\d\d-\d\d)\s*,\s*(\d\d:\d\d:[\d.]+)\s*,\s*"
                    r"([-\d.]+)\s*,\s*([-\d.]+)\s*,[^,]*,[^,]*,[^,]*,\s*(\w+)?\s*,\s*(\w+)?\s*,\s*([-\d.]+)?")
    for part in ("north", "south"):
        for ln in (EG / f"plates_isc_ehb/ehb_{part}_1964_2022.html").read_text(errors="replace").splitlines():
            m = rx.match(ln)
            if m:
                rows.append((m[1], f"{m[3]}T{m[4]}", m[5], m[6], m[9], m[8] or "", part))
    d = pd.DataFrame(rows, columns=["id", "t", "lat", "lon", "mag", "mtype", "part"])
    return frame(d.id, utc(d.t), d.lat, d.lon, d.mag.to_numpy(), d.mtype.to_numpy(), "", d.part.to_numpy())


def ld_gcmt():
    rows = []
    rx = re.compile(r"^(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(\d+)\s+((?:-?[\d.]+\s+){6})(\d+)\s+X\s+Y\s+\D?(\d{12})\w*")
    for p in sorted((EG / "plates_gcmt").glob("gcmt_*.txt")):
        part = "north" if "north" in p.name else "south"
        for ln in p.read_text(errors="replace").splitlines():
            m = rx.match(ln.strip())
            if m:
                mt = np.array(m[4].split(), float)
                m0 = np.sqrt(np.sum(mt[:3] ** 2) + 2 * np.sum(mt[3:] ** 2)) / np.sqrt(2) * 10.0 ** int(m[5])
                rows.append((m[6], m[2], m[1], 2.0 / 3.0 * np.log10(m0) - 10.7, part))
    d = pd.DataFrame(rows, columns=["name", "lat", "lon", "mw", "part"])
    return frame(d.name, utc(d.name, "%Y%m%d%H%M"), d.lat, d.lon, d.mw.to_numpy(), "Mw (from the tensor)", "",
                 d.part.to_numpy())


def ld_morton23():
    x = pd.read_excel(JDF / "morton2023_zenodo_ds01.xlsx")
    t = pd.to_datetime(dict(year=x.YEAR, month=x.MONTH, day=x.DAY, hour=x.HOUR, minute=x.MINUTE), utc=True,
                       errors="coerce") + pd.to_timedelta(x.SECOND, unit="s")
    return frame(np.arange(len(x)), t, x.LAT, x.LON, x.Md.to_numpy(), "Md")


def ld_morton18():
    rx = re.compile(r"(\d\d)/(\d\d)/(\d\d)\s+(\d\d):(\d\d):(\d\d\.\d+)\s+(\d+\.\d+)\s+(-\d+\.\d+)\s+([-\d.]+)\s+(-?[\d.]+)")
    lines = [ln for ln in (JDF / "morton2018_supp.txt").read_text(errors="replace").splitlines()
             if re.search(r"\d\d/\d\d/\d\d\s+\d\d:\d\d", ln)]
    rows = []
    for ln in lines:
        m = rx.search(ln)
        if m:
            rows.append((f"20{m[3]}-{m[1]}-{m[2]}", f"{m[4]}:{m[5]}:{m[6]}", m[7], m[8], m[10]))
        else:
            rows.append(("", "", None, None, None))
    d = pd.DataFrame(rows, columns=["d", "c", "lat", "lon", "md"])
    md_ = pd.to_numeric(d.md, errors="coerce")
    md_ = md_.where(md_ != -9)                                       # -9 = no magnitude (table convention)
    return frame(np.arange(len(d)), hms(d.d, d.c), d.lat, d.lon, md_.to_numpy(), "Md")


def ld_niksejel():
    d = pd.read_csv(EG / "pbv2_niksejel2026_offcasc/cascadia_catalog_Niksejel_Zhang_2026.csv", dtype=str)
    t = hms(d["Date"], d["Time"])
    return frame(np.arange(len(d)), t, d["Latitude (deg)"], d["Longitude (deg)"], d["Magnitude"].to_numpy(),
                 d["Mag type"].fillna("").to_numpy())


def lange_text():
    z = zipfile.ZipFile(EG / "ngeo_lange2026_blanco/ZENODO-DATASUBMISSION-BLANCO-SEISMICITY.zip")
    return z.read("ZENODO-DATASUBMISSION-BLANCO-SEISMICITY/HYPOCENTERS-BLANCO/"
                  "BLANCO-DLANGE-ETAL-2025-ABSOLUTE-LOCATIONS.dat").decode(errors="replace")


def ld_lange():
    rows = [ln.split() for ln in lange_text().splitlines() if ln.strip() and not ln.startswith("#")]
    d = pd.DataFrame([r[:12] if len(r) >= 12 else r + [None] * (12 - len(r)) for r in rows],
                     columns=["d", "t", "lat", "lon", "dep", "ex", "ey", "ez", "ml", "nsta", "rms", "mw"])
    return frame(np.arange(len(d)), hms(d.d, d.t), d.lat, d.lon, d.ml.to_numpy(), "Ml (Hutton & Boore)")


def ld_zhou():
    d = pd.read_csv(EG / "pbv2_zhou2024_blanco/Blanco_EQ_2012to2013.csv", dtype=str)
    return frame(np.arange(len(d)), hms(d.Date, d.time), d.latitude, d.longitude,
                 d["local magnitude"].to_numpy(), "local magnitude")


def ld_gong():
    d = pd.read_csv(EG / "pbv2_gong2025_mtj/growclust_catalog.txt", dtype=str)
    return frame(d.EVID, utc(d.Time), d.Lat, d.Lon, np.nan, "not in the release")


def ld_liu(which):
    p = EG / f"pbv2_liu2026_mendocino_otf/Dataset_{which}.dat"
    if which == "S3":
        d = pd.read_csv(p, sep=r"\s+", dtype=str)
        return frame(d.ID, utc(d.Time), d.LAT, d.LON, d.MAG.to_numpy(), "ML (NCSN IDs)")
    d = pd.read_csv(p, sep=r"\s+", skiprows=1, header=None, names=["t", "lat", "lon", "dep", "mag"], dtype=str)
    return frame(np.arange(len(d)), utc(d.t.str.replace("/", "-")), d.lat, d.lon, d.mag.to_numpy(), "ML (Liu et al.)")


def ld_wilcock():
    p = EG / "ridge_wilcock2016_axial/x_data/MGDS_Download/JdF:Axial_Wilcock/Axial_HI_n8.dat.gz"
    import gzip
    rows = [ln[1:].split() for ln in gzip.open(p, "rt") if ln.startswith("#")]
    d = pd.DataFrame([r[:14] for r in rows], columns=["yr", "mo", "dy", "hr", "mi", "sec", "lat", "lon", "dep", "mag",
                                                      "eh", "ez", "rms", "id"])
    n = {c: pd.to_numeric(d[c], errors="coerce") for c in ["yr", "mo", "dy", "hr", "mi", "sec"]}
    t = pd.to_datetime(dict(year=n["yr"], month=n["mo"], day=n["dy"], hour=n["hr"], minute=n["mi"]), utc=True,
                       errors="coerce") + pd.to_timedelta(n["sec"], unit="s")
    return frame(d.id, t, d.lat, d.lon, d.mag.to_numpy(), "Mw (README: moment magnitude)")


def ld_ooi():
    rows = []
    with open(OOI) as f:
        next(f)
        for ln in f:
            r = ln.split()
            rows.append(r[:16] if len(r) >= 16 else [None] * 16)
    d = pd.DataFrame(rows, columns=["d", "hm", "s", "lad", "lam", "lod", "lom", "dep", "mw", "nwr", "gap", "dmin", "rms",
                                    "erh", "erz", "id"]).fillna("")
    t = utc(d.d + d.hm.str.zfill(4), "%Y%m%d%H%M") + pd.to_timedelta(pd.to_numeric(d.s, errors="coerce"), unit="s")
    lat = pd.to_numeric(d.lad, errors="coerce") + pd.to_numeric(d.lam, errors="coerce") / 60.0
    lon = -(pd.to_numeric(d.lod, errors="coerce") + pd.to_numeric(d.lom, errors="coerce") / 60.0)   # degrees west
    return frame(d.id, t, lat, lon, d.mw.to_numpy(), "MW (file header)")


def ld_mldd():
    rx = re.compile(r"^\s*\d{4}\s+\d{1,2}\s+\d{1,2}\s+")
    rows = [ln.split()[:15] for ln in open(EG / "ridge_axialdd_ldeo/Axial.MLDD.v202112.2") if rx.match(ln)]
    d = pd.DataFrame(rows, columns=["yr", "mo", "dy", "hr", "mi", "sec", "lat", "lon", "dep", "eh1", "eh2", "az", "ez",
                                    "mag", "id"])
    n = {c: pd.to_numeric(d[c], errors="coerce") for c in ["yr", "mo", "dy", "hr", "mi", "sec"]}
    t = pd.to_datetime(dict(year=n["yr"], month=n["mo"], day=n["dy"], hour=n["hr"], minute=n["mi"]), utc=True,
                       errors="coerce") + pd.to_timedelta(n["sec"], unit="s")
    return frame(d.id, t, d.lat, d.lon, d.mag.to_numpy(), "ML (README)")


def ld_krauss():
    t_ = tarfile.open(EG / "ridge_krauss2023_endeavour/MGDS_Download_3055357_v2.tar")
    m = [x for x in t_.getnames() if x.endswith(".txt.gz")][0]
    d = pd.read_csv(t_.extractfile(m), sep="\t", compression="gzip", dtype=str)
    return frame(np.arange(len(d)), utc(d.time), d.lat, d.lon, d.moment_mag.to_numpy(), "Mw (README)")


def ld_kemf():
    t_ = tarfile.open(EG / "ridge_krauss2025_endeavour_kemf/MGDS_Download_3055356.tar")
    m = [x for x in t_.getnames() if x.endswith(".txt.gz")][0]
    d = pd.read_csv(t_.extractfile(m), sep="\t", compression="gzip", dtype=str)
    return frame(np.arange(len(d)), utc(d.eventTime), np.nan, np.nan, d.eventMomentMagnitude.to_numpy(), "Mw (header)")


def ld_weekly():
    t_ = tarfile.open(EG / "ridge_weekly2013_endeavour_keck/MGDS_Download_862150.tar")
    m = [x for x in t_.getnames() if x.endswith(".txt.gz")][0]
    d = pd.read_csv(t_.extractfile(m), sep=r"\s+", compression="gzip", dtype=str)
    d.columns = [c.lstrip("#") for c in d.columns]
    t = utc(d.Year + d.Day.str.zfill(3) + d.Hour.str.zfill(2) + d.Min.str.zfill(2), "%Y%j%H%M") + \
        pd.to_timedelta(pd.to_numeric(d.Sec, errors="coerce"), unit="s")
    return frame(d.EQ_ID, t, d.Lat, d.Lon, d.Mag.to_numpy(), "Mag (header; moment-based per Weekly 2013)")


def ld_savard():
    d = pd.read_csv(EG / "pbv2_savard2020_nvi/nvi_final_model_relocations.dat", sep=r"\s+")
    return frame(np.arange(len(d)), pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns, UTC]"), d.latitude,
                 d.longitude, np.nan, "not in the release", d.event_type.to_numpy())


def ld_mlddrt():
    rx = re.compile(r"^\s*\d{4}\s+\d{1,2}\s+\d{1,2}\s+")
    rows = [ln.split()[:15] for ln in open(EG / "ridge_axialdd_ldeo/Axial.MLDDRT.v202201") if rx.match(ln)]
    d = pd.DataFrame(rows).iloc[:, :15]
    d.columns = ["yr", "mo", "dy", "hr", "mi", "sec", "lat", "lon", "dep", "eh1", "eh2", "az", "ez", "rms", "id"]
    n = {c: pd.to_numeric(d[c], errors="coerce") for c in ["yr", "mo", "dy", "hr", "mi", "sec"]}
    t = pd.to_datetime(dict(year=n["yr"], month=n["mo"], day=n["dy"], hour=n["hr"], minute=n["mi"]), utc=True,
                       errors="coerce") + pd.to_timedelta(n["sec"], unit="s")
    return frame(d.id, t, d.lat, d.lon, np.nan, "ML (README)")


# ------------------------------------------------------------------------------------------------ registry
LIC_MGDS = "CC BY-NC-SA 3.0 US (MGDS; share-alike carries to derived products)"
CATS = [
    dict(key="comcat", name="ANSS ComCat", ref="10.5066/F7MS3QZH (ComCat)", load=ld_anss, files=[ANSS],
         method="network catalog: detection, association and location by the contributing networks (net column)",
         area_pub="file 38.0-51.4 N, 131.1-119.0 W (query box not recorded beside the file)",
         mc_pub="no single published value for the area (varies by network and year)", mc=None,
         lic="US public domain (USGS)", btypes_pub="all land and near-coast boundary types"),
    dict(key="nrcan", name="NRCan (Earthquakes Canada)", ref="no DOI (FDSN event service)", load=ld_nrcan,
         files=sorted(NRC_FULL.glob("nrcan_20*.txt")),
         method="national network catalog (CNSN): analyst-reviewed detection, association and location",
         area_pub="query 38.3-51.7 N, 132.4-120.2 W (downloaded 2026-12-17)",
         mc_pub="not found in the project record", mc=None, lic="Open Government Licence - Canada",
         btypes_pub="Explorer, northern Juan de Fuca, Vancouver Island"),
    dict(key="ncdd", name="NCAeqDD v201112.1", ref="10.1029/2007JB005479", load=ld_ncdd, files=[NCDD],
         method="NCSN events relocated by double difference (catalog and cross-correlation differential times)",
         area_pub="northern California, 1984-2011 (README)", mc_pub="not found in the project record", mc=None,
         lic="no licence in the file (LDEO web page)", btypes_pub="triple junction, transform (land side)"),
    dict(key="isc", name="ISC Bulletin (two boxes)", ref="10.31905/D808B830", load=ld_isc,
         files=sorted((EG / "plates_isc_bulletin").glob("isc_*_201[0-6].txt")),
         method="global compilation of agency reports, ISC-reviewed; prime hypocentre per event",
         area_pub="north box 46-51.5 N, 131.5-124.5 W; south box 39.5-43 N, 128.5-123.5 W",
         mc_pub="no published value for the area", mc=None, lic="citation required (ISC)",
         btypes_pub="ridges, transforms, triple junction, plate interiors in the two boxes"),
    dict(key="ehb", name="ISC-EHB", ref="10.31905/PY08W6S3", load=ld_ehb,
         files=sorted((EG / "plates_isc_ehb").glob("ehb_*.html")),
         method="teleseismic relocation of ISC events (EHB groomed bulletin)",
         area_pub="the two boxes of the ISC Bulletin row", mc_pub="no published value for the area", mc=None,
         lic="citation required (ISC)", btypes_pub="as ISC Bulletin"),
    dict(key="gcmt", name="Global CMT", ref="10.1016/j.pepi.2012.04.002", load=ld_gcmt,
         files=sorted((EG / "plates_gcmt").glob("gcmt_*.txt")), mt_only=True,
         no_match="the on-disk psmeca output gives the time only as the event name (to the minute), coarser than "
                  "the 10 s window, and centroid times differ from origin times",
         method="centroid moment tensors from long-period waveforms (centroid time and place)",
         area_pub="the two boxes of the ISC Bulletin row", mc_pub="no published value for the area", mc=None,
         lic="no licence stated; cite the GCMT project", btypes_pub="as ISC Bulletin"),
    dict(key="morton23", name="Morton et al. 2023", ref="10.1029/2023JB026607; data 10.5281/zenodo.7877487",
         load=ld_morton23, files=[JDF / "morton2023_zenodo_ds01.xlsx"],
         method="subspace (template) detection on Cascadia Initiative OBS and land stations; relocated hypocentres",
         area_pub="Cascadia forearc and slab, 40-48 N (CI footprint)", mc_pub="Mc about 1.9 (Md; P-SEQ-69)", mc=1.9,
         lic="Zenodo record (licence as on the record; not re-read here)", btypes_pub="slab and forearc"),
    dict(key="morton18", name="Morton et al. 2018 (Table S1)", ref="10.1130/G45354.1", load=ld_morton18,
         files=[JDF / "morton2018_supp.txt"], selection=True,
         method="template matching on CI OBS and land stations; table of newly detected events in target areas",
         area_pub="central Oregon margin (seamount and upper-plate targets)", mc_pub="not stated", mc=None,
         lic="GSA Data Repository (publisher terms)", btypes_pub="slab and forearc"),
    dict(key="niksejel", name="Niksejel & Zhang 2026", ref="10.5281/zenodo.19003903", load=ld_niksejel,
         files=[EG / "pbv2_niksejel2026_offcasc/cascadia_catalog_Niksejel_Zhang_2026.csv"],
         method="deep-learning picking and association on offshore and coastal stations (record title)",
         area_pub="offshore Cascadia", mc_pub="paper not on disk; not found in the project record", mc=None,
         lic="CC-BY-4.0", btypes_pub="offshore boundaries of the CI footprint"),
    dict(key="lange", name="Lange et al. 2026 (absolute)", ref="10.1029/2025JB031584; data 10.5281/zenodo.16879726",
         load=ld_lange, files=[EG / "ngeo_lange2026_blanco/ZENODO-DATASUBMISSION-BLANCO-SEISMICITY.zip"],
         method="machine-learning picks on the Blanco OBS array (X9), absolute locations (the relative file is a "
                "relocation of it)", area_pub="Blanco transform fault system", mc_pub="Mc 2.1 (Ml; P-SEQ-04)", mc=2.1,
         lic="CC-BY-4.0", btypes_pub="transform"),
    dict(key="zhou", name="Zhou et al. 2024", ref="10.5281/zenodo.12569791", load=ld_zhou,
         files=[EG / "pbv2_zhou2024_blanco/Blanco_EQ_2012to2013.csv"],
         method="Blanco OBS array catalog (method not stated in the file; record title only)",
         area_pub="Blanco transform fault zone", mc_pub="paper not on disk; not found in the project record",
         mc=None, lic="CC-BY-4.0", btypes_pub="transform"),
    dict(key="gong", name="Gong & Lee 2025", ref="10.5281/zenodo.16996036", load=ld_gong,
         files=[EG / "pbv2_gong2025_mtj/growclust_catalog.txt"],
         method="land-station catalog near the Mendocino triple junction relocated with GrowClust (file name)",
         area_pub="Mendocino triple junction, 2008-2023", mc_pub="paper not on disk; not found in the project record",
         mc=None, lic="CC-BY-4.0", btypes_pub="triple junction, transform, slab"),
    dict(key="liu_s2", name="Liu et al. 2026 (2016 sequence)", ref="10.1016/j.epsl.2026.120421; data "
         "10.5281/zenodo.18974108", load=lambda: ld_liu("S2"),
         files=[EG / "pbv2_liu2026_mendocino_otf/Dataset_S2.dat"],
         method="GPU match-and-locate (template matching) for the 2016 Mendocino transform sequence",
         area_pub="Mendocino transform", mc_pub="Mc 1.9 for 2016 (ML; P-SEQ-59)", mc=1.9, lic="CC-BY-4.0",
         btypes_pub="transform"),
    dict(key="liu_s3", name="Liu et al. 2026 (repeaters)", ref="10.1016/j.epsl.2026.120421; data "
         "10.5281/zenodo.18974108", load=lambda: ld_liu("S3"),
         files=[EG / "pbv2_liu2026_mendocino_otf/Dataset_S3.dat"], selection=True,
         method="repeating-earthquake families selected from NCSN events (NCSN IDs)",
         area_pub="Mendocino transform", mc_pub="selection, not a complete catalog", mc=None, lic="CC-BY-4.0",
         btypes_pub="transform"),
    dict(key="wilcock16", name="Wilcock et al. 2016 (Axial, HI n8)", ref="10.1126/science.aah5563; data "
         "10.1594/IEDA/323843", load=ld_wilcock,
         files=[EG / "ridge_wilcock2016_axial/MGDS_Download_23843.tar"],
         method="OOI cabled array at Axial: automated picks, Hypoinverse locations (>= 8 phase times)",
         area_pub="Axial Seamount summit, 2015-01-22 to 2015-11-30 (README)",
         mc_pub="Mc 0.1 (Mw) for 2015-01-22 to 2015-04-23 (Tan et al. 2019 on this catalog; P-SEQ-80)", mc=0.1,
         lic=LIC_MGDS, btypes_pub="ridge (Axial)"),
    dict(key="ooi", name="OOI Axial catalog (Wilcock group)", ref="cited as 10.1126/science.aah5563 (page)",
         load=ld_ooi, files=[OOI],
         method="OOI cabled array at Axial: real-time automated detection and location (hypo71 format)",
         area_pub="Axial Seamount, 2015-01-22 to 2026-12-16 (downloaded 2026-12-17)",
         mc_pub="not published for the live catalog; Tan et al. 2019 Mc 0.1 (Mw) for its early-2015 part", mc=None,
         lic="no licence stated on the page", btypes_pub="ridge (Axial)"),
    dict(key="mldd", name="Axial MLDD v202112.2", ref="10.1785/0220240086", load=ld_mldd,
         files=[EG / "ridge_axialdd_ldeo/Axial.MLDD.v202112.2"],
         method="OOI cabled array: machine-learning picks and association, grid-search locations, double-difference "
                "relocation with cross-correlation", area_pub="Axial Seamount, 2014-11-04 to 2021-12-31 (README)",
         mc_pub="not found in the project record", mc=None, lic="no licence stated (README)",
         btypes_pub="ridge (Axial)"),
    dict(key="krauss23", name="Krauss et al. 2023 v2 (Endeavour)", ref="10.1029/2022JB025662; data "
         "10.26022/IEDA/330498", load=ld_krauss,
         files=[EG / "ridge_krauss2023_endeavour/MGDS_Download_3055357_v2.tar"],
         method="NEPTUNE cabled OBS at Endeavour: NonLinLoc locations in 3-D models",
         area_pub="Endeavour segment (file from 2016-07-01)", mc_pub="not found in the project record", mc=None,
         lic=LIC_MGDS, btypes_pub="ridge (Endeavour)"),
    # catalogs read but not matched (reason in the table)
    dict(key="kemf", name="Krauss et al. 2025 (single station)", ref="10.1785/0220240427; data 10.60521/331527",
         load=ld_kemf, files=[EG / "ridge_krauss2025_endeavour_kemf/MGDS_Download_3055356.tar"],
         method="single-station catalog (origin time, range and Mw)", area_pub="Endeavour, 2011-2017",
         mc_pub="not used", mc=None, lic=LIC_MGDS, btypes_pub="ridge (Endeavour)"),
    dict(key="weekly", name="Weekly et al. 2013 (KECK)", ref="10.1002/ggge.20105; data 10.1594/IEDA/321736",
         load=ld_weekly, files=[EG / "ridge_weekly2013_endeavour_keck/MGDS_Download_862150.tar"],
         method="Endeavour OBS array 2003-2006", area_pub="Endeavour", mc_pub="not used", mc=None, lic=LIC_MGDS,
         btypes_pub="ridge (Endeavour)"),
    dict(key="savard", name="Savard et al. 2020 (NVI relocations)", ref="10.5281/zenodo.3600534", load=ld_savard,
         files=[EG / "pbv2_savard2020_nvi/nvi_final_model_relocations.dat"],
         method="relocated hypocentres beneath northern Vancouver Island", area_pub="northern Vancouver Island",
         mc_pub="not used", mc=None, lic="CC-BY-4.0", btypes_pub="slab edge, plate interior"),
    dict(key="mlddrt", name="Axial MLDD-RT v202201", ref="10.1785/0220240086", load=ld_mlddrt,
         files=[EG / "ridge_axialdd_ldeo/Axial.MLDDRT.v202201"], method="real-time MLDD (2022 onward)",
         area_pub="Axial Seamount", mc_pub="not used", mc=None, lic="no licence stated", btypes_pub="ridge (Axial)"),
    dict(key="liu_s1", name="Liu et al. 2026 (2024 sequence)", ref="10.1016/j.epsl.2026.120421; data "
         "10.5281/zenodo.18974108", load=lambda: ld_liu("S1"),
         files=[EG / "pbv2_liu2026_mendocino_otf/Dataset_S1.dat"], method="GPU match-and-locate, 2024 sequence",
         area_pub="Mendocino transform", mc_pub="Mc 1.4 for 2024 (P-SEQ-59)", mc=None, lic="CC-BY-4.0",
         btypes_pub="transform"),
]

# rows without a readable event table, or duplicates of a matched row (inventory only)
NOT_READ = [
    ("Stone et al. 2018", "10.1002/2017JB014966", "CI OBS catalog of offshore seismicity",
     "paper on disk (jdf_forearc/stone2018.pdf); the catalog is in Supporting Information S1 (Wiley), not on disk and "
     "not a listed download source"),
    ("Chen & McGuire 2016", "10.1016/j.epsl.2016.08.022", "CI MTJ array catalog Sep 2012-Feb 2013, Mc 1.5 (Ml)",
     "paper only on disk; no event file found"),
    ("Journeau et al. 2026", "10.1029/2025JB032982", "PickBlue, PyOcto and NonLinLoc-SSST on the X9 Blanco data",
     "paper not read (download blocked, literature.csv); catalog repository not fetched (not a listed source)"),
    ("Hirao et al. 2025", "10.1029/2025JB031278", "Mount St. Helens 2008-2023 catalog (PNSN and CC)",
     "paper only on disk; no event file found"),
    ("Hutchinson 2020 (thesis)", "no DOI (UVicSpace)", "SeaJade I/II OBS catalogs (Explorer, Nootka)",
     "thesis tables only; no event file found"),
    ("Hutchinson et al. 2023", "10.1038/s41598-023-33310-z", "Nootka relocations",
     "supplement is text, figures and a station table; no catalog (PROVENANCE.csv)"),
    ("Kuna et al. 2019 / Kuna 2020", "10.1029/2018GL081281 not resolved here", "Blanco X9 OBS catalog (Antelope)",
     "SI tables of swarms only on disk; no event file found"),
    ("Krauss 2024 (thesis)", "no DOI", "single-station Endeavour catalog", "same as the Krauss et al. 2025 row"),
    ("Trehu et al. 2008 (GSA DR 2008032)", "10.1130/G24145A.1", "low-angle thrust events (regional, teleseismic)",
     "supplement figures and text; no event table"),
    ("Trehu et al. 2012 (GSA DR 2012042)", "not resolved here", "subducted seamounts, central Oregon",
     "supplement figures; no event table"),
    ("Trehu et al. 2023", "not resolved here", "Juan de Fuca plate beneath central Oregon",
     "paper only on disk; no event file"),
    ("McCrory et al. 2012 (USGS DS 633)", "10.3133/ds633", "ANSS and CNSN hypocentres sorted by slab position",
     "compilation of the ANSS and CNSN network catalogs (rows ComCat and NRCan); not matched again"),
    ("ComCat queries in external_geo", "10.5066/F7MS3QZH", "plates_comcat_events, alvin_comcat_central_or, "
     "ngeo_comcat_mainshocks_gorda", "queries of the ComCat row source; not matched again"),
    ("NRCan files on disk", "no DOI", "FINAL_DB213 ext_nrcan (offshore box) and plates_nrcan_north",
     "subsets of the full-area NRCan download (EventID containment in checks.csv)"),
    ("Lange et al. 2026 (relative)", "10.5281/zenodo.16879726", "relocation of the absolute file",
     "subset of the absolute row (README)"),
    ("Wilcock et al. 2016 HI n12, DD n8, DD n12", "10.1594/IEDA/323843", "subsets of HI n8 by phase count and DD",
     "subsets of the HI n8 row (README)"),
    ("Krauss et al. 2023 v1", "10.26022/IEDA/330498", "first version of the v2 file", "superseded by v2"),
    ("PNSN and NCSN network catalogs", "see ComCat", "contributors uw and nc of ComCat", "in the ComCat row"),
]


# ------------------------------------------------------------------------------------------------ ours
def load_ours():
    v = pd.read_parquet(V4B, columns=["event_id", "time", "lat", "lon", "magnitude", "is_earthquake_v4b",
                                      "spatial_sigma_km", "seg_type", "seg"])
    v["t"] = utc(v.time)
    p80 = float(v.spatial_sigma_km.quantile(0.8))
    v["iseq"] = v.is_earthquake_v4b.astype(bool)
    v["sel"] = v.iseq & (v.spatial_sigma_km <= p80)
    assert abs(p80 - P80_BRIEF) < 1e-3 and int(v.sel.sum()) == N_P80_BRIEF, (p80, int(v.sel.sum()))
    v = v.rename(columns={"event_id": "id", "magnitude": "mag"})
    w = pd.read_csv(V63, usecols=["ID", "time", "lat", "lon", "M", "M_type", "event_flag"], low_memory=False)
    w["t"] = utc(w.time)
    w = w.rename(columns={"ID": "id", "M": "mag"})
    w["flagged"] = w.event_flag.notna()
    return v, w, p80


def valid(d):
    return (d.t.notna() & d.lat.between(-90, 90) & d.lon.between(-180, 180)).to_numpy()


def proj(d):
    x, y = FWD.transform(d.lon.to_numpy(float), d.lat.to_numpy(float))
    return np.asarray(x), np.asarray(y)


def hull(x, y):
    return shapely.convex_hull(shapely.multipoints(np.c_[x, y]))


# ------------------------------------------------------------------------------------------------ matching
def match_pair(o, th, chunk=CHUNK):
    """Matched (our row, their row, dt ours - theirs) by match_catalogs; calls cut only at gaps > TW."""
    e = (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
    if len(o) == 0 or len(th) == 0:
        return e
    ts = np.r_[o.ts.to_numpy(), th.ts.to_numpy()]
    side = np.r_[np.zeros(len(o), bool), np.ones(len(th), bool)]
    idx = np.r_[np.arange(len(o)), np.arange(len(th))]
    order = np.argsort(ts, kind="stable")
    cut = np.nonzero(np.diff(ts[order]) > TW)[0] + 1
    bounds = [0]
    for c in cut:
        if c - bounds[-1] >= chunk:
            bounds.append(c)
    bounds.append(len(ts))
    olat, olon, ots = o.lat.to_numpy(float), o.lon.to_numpy(float), o.ts.to_numpy(float)
    tlat, tlon, tts = th.lat.to_numpy(float), th.lon.to_numpy(float), th.ts.to_numpy(float)
    I, J, DT = [], [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        s = order[a:b]
        oi, ti = idx[s[~side[s]]], idx[s[side[s]]]
        if len(oi) == 0 or len(ti) == 0:
            continue
        cat = np.c_[olat[oi], olon[oi], np.zeros(len(oi)), ots[oi]]
        src = np.c_[tlat[ti], tlon[ti], np.zeros(len(ti)), tts[ti]]
        mm, res = match_catalogs(cat, src, temporal_win=TW, spatial_win=SW, distance="epicentral", solver="lsa")
        if len(mm):
            I.append(oi[mm[:, 0]]); J.append(ti[mm[:, 1]]); DT.append(res[:, 3])
    if not I:
        return e
    return np.concatenate(I), np.concatenate(J), np.concatenate(DT)


def pct(a, b):
    return round(100.0 * a / b, 1) if b else np.nan


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return round(float(np.median(x)), 2) if len(x) else np.nan


def mag_range(d):
    m = d.mag[np.isfinite(d.mag)]
    if not len(m):
        return "no magnitudes"
    return f"{m.min():.1f} to {m.max():.1f} (n {len(m)})"


def mtypes(d):
    vc = d.mtype.replace("", "unnamed").value_counts()
    return "; ".join(f"{k} {v}" for k, v in vc.head(6).items()) + ("; ..." if len(vc) > 6 else "")


def save_parquet(df, p):
    df.to_parquet(p, index=False)
    os.chmod(p, 0o600)


# ------------------------------------------------------------------------------------------------ per catalog
def compare(c, d, v, w, vx, vy, v_hull, seg_counts_fn):
    ok = valid(d)
    row = dict(catalog=c["name"], key=c["key"], reference=c["ref"], method=c["method"], area=c["area_pub"],
               n_rows=len(d), n_valid=int(ok.sum()), mag_types=mtypes(d), mag_range=mag_range(d[ok]),
               completeness_published=c["mc_pub"], licence=c["lic"])
    acc = dict(catalog=c["name"], key=c["key"], rows_read=len(d), rows_no_time_or_place=int((~ok).sum()))
    if (~ok).any():
        if d.t.isna().all():
            acc["no_time_or_place_reason"] = "no origin time in the release"
        elif d.lat.isna().all():
            acc["no_time_or_place_reason"] = "no epicentre in the release (single station: time and range)"
        else:
            acc["no_time_or_place_reason"] = "time or coordinates missing or unparsable in the file"
    if not ok.any():
        row.update(period="no valid time or place", match_status="not matched: " + acc["no_time_or_place_reason"])
        acc.update(rows_outside_period=0, rows_in_period_outside_area=0, rows_in_overlap=0)
        return row, acc, None
    dv = d[ok].copy()
    tmin, tmax = dv.t.min(), dv.t.max()
    row["period"] = f"{tmin:%Y-%m-%d} to {tmax:%Y-%m-%d}"
    ta, tb = max(T0, tmin), min(T1, tmax)
    if ta >= tb:
        row.update(match_status="not matched: no time overlap with 2010-2016")
        acc.update(rows_outside_period=len(dv), rows_in_period_outside_area=0, rows_in_overlap=0)
        return row, acc, None
    x, y = proj(dv)
    parts = [hull(x[dv.part.to_numpy() == p], y[dv.part.to_numpy() == p]).buffer(BUF) for p in dv.part.unique()]
    area = unary_union(parts).intersection(v_hull)
    inper = ((dv.t >= ta) & (dv.t <= tb)).to_numpy()
    inarea = shapely.contains_xy(area, x, y)
    their_in = inper & inarea
    row.update(overlap_start=f"{ta:%Y-%m-%d}", overlap_end=f"{tb:%Y-%m-%d}", overlap_area_km2=round(area.area / 1e6),
               n_theirs_in_overlap=int(their_in.sum()))
    acc.update(rows_outside_period=int((~inper).sum()), rows_in_period_outside_area=int((inper & ~inarea).sum()),
               rows_in_overlap=int(their_in.sum()))
    tnoneq = (dv.etype != "") & (dv.etype.str.lower() != "earthquake")
    row["n_theirs_in_overlap_typed_not_earthquake"] = int((tnoneq.to_numpy() & their_in).sum())
    # ours inside the overlap
    vin_per = ((v.t >= ta) & (v.t <= tb)).to_numpy()
    v_in = vin_per & shapely.contains_xy(area, vx, vy)
    row["boundary_types_in_overlap"] = seg_counts_fn(v_in)
    mc = mc_maxc(v.mag.to_numpy()[v_in])
    row["our_Mc_v4B"] = round(mc, 2) if np.isfinite(mc) else np.nan
    if c.get("mt_only") and their_in.sum() < MT_MIN:
        row["match_status"] = f"not matched: moment-tensor list with {int(their_in.sum())} events in the overlap (< {MT_MIN})"
        return row, acc, area
    if c.get("no_match"):
        row["match_status"] = f"not matched: {c['no_match']} ({int(their_in.sum())} events in the overlap)"
        return row, acc, area
    row["match_status"] = "matched" + (" (selection catalog: ours-not-in-theirs not meaningful)" if c.get("selection")
                                       else "")
    pad = pd.Timedelta(seconds=TW)
    tw = ((dv.t >= ta - pad) & (dv.t <= tb + pad)).to_numpy()
    th = dv[tw].assign(ts=lambda q: tsec(q.t)).reset_index(drop=True)
    th_in = their_in[tw]
    out = {}
    for lab, ours, extra in (("v4B", v, "sel"), ("v6.3", w, "flagged")):
        ok_o = valid(ours)
        ow = ok_o & ((ours.t >= ta - pad) & (ours.t <= tb + pad)).to_numpy()
        o = ours[ow].assign(ts=lambda q: tsec(q.t)).reset_index(drop=True)
        if lab == "v4B":
            o_in = v_in[ow]
        else:
            ox, oy = proj(o)
            o_in = ((o.t >= ta) & (o.t <= tb)).to_numpy() & shapely.contains_xy(area, ox, oy)
        t0 = time.time()
        I, J, DT = match_pair(o, th)
        dist = hav(o.lat.to_numpy()[I], o.lon.to_numpy()[I], th.lat.to_numpy()[J], th.lon.to_numpy()[J])
        assert (np.abs(DT) <= TW + 1e-6).all() and (dist <= 50.5).all(), "pair outside the matcher windows"
        assert len(np.unique(I)) == len(I) and len(np.unique(J)) == len(J), "matching not one-to-one"
        tm = np.zeros(len(th), bool); tm[J] = True
        om = np.zeros(len(o), bool); om[I] = True
        pin = th_in[J]
        miss = th_in & ~tm
        only = o_in & ~om
        r = {f"{lab}_theirs_matched": int((th_in & tm).sum()), f"{lab}_theirs_matched_pct": pct((th_in & tm).sum(), th_in.sum()),
             f"{lab}_theirs_missed": int(miss.sum()), f"{lab}_ours_in_overlap": int(o_in.sum()),
             f"{lab}_ours_not_in_theirs": int(only.sum()), f"{lab}_ours_not_in_theirs_pct": pct(only.sum(), o_in.sum())}
        if lab == "v4B":
            sel_p = o.sel.to_numpy()[I]
            r["v4B_theirs_matched_partner_in_analysis_set"] = int((pin & sel_p).sum())
            mm_ = th.mag.to_numpy()[miss]
            r["v4B_missed_median_mag"] = med(mm_)
            r["v4B_missed_with_mag"] = int(np.isfinite(mm_).sum())
            r["v4B_missed_at_or_above_our_Mc"] = (int((mm_ >= mc).sum()) if np.isfinite(mc) and
                                                   np.isfinite(mm_).any() else np.nan)
            seg_breakdown(c, th, th_in, tm, mc, o, o_in, om)
            large_events(c, th, th_in, tm, J, o, I)
            for k_, v_ in LARGE_ROWS[-1].items():
                if k_ not in ("catalog", "key"):
                    r[k_] = v_
            if c["mc"] is not None:
                r["v4B_ours_not_in_theirs_at_or_above_their_Mc"] = int((o.mag.to_numpy()[only] >= c["mc"]).sum())
            r["v4B_ours_not_in_theirs_flagged_not_earthquake"] = int((only & ~o.iseq.to_numpy()).sum())
            r["median_epicentral_offset_km"] = med(dist[pin])
            r["median_time_offset_s"] = med(DT[pin])
            r["median_abs_time_offset_s"] = med(np.abs(DT[pin]))
            acc.update(v4B_rows_in_overlap=int(o_in.sum()), v4B_ours_only=int(only.sum()),
                       v4B_ours_only_flagged_not_earthquake=r["v4B_ours_not_in_theirs_flagged_not_earthquake"])
        else:
            r["v6.3_ours_not_in_theirs_flagged"] = int((only & o.flagged.to_numpy()).sum())
            acc.update(v63_rows_in_overlap=int(o_in.sum()), v63_ours_only=int(only.sum()),
                       v63_ours_only_flagged=r["v6.3_ours_not_in_theirs_flagged"])
        acc.update({f"matched_{lab}": r[f"{lab}_theirs_matched"], f"missed_{lab}": r[f"{lab}_theirs_missed"]})
        row.update(r)
        out[lab] = (o, I, J, DT, dist, om, o_in)
        # per-event tables (private, /wd1 only)
        mt = pd.DataFrame(dict(their_id=th.id, their_t=th.t, their_in_overlap=th_in, matched=tm))
        mt["our_id"] = pd.Series(pd.NA, index=mt.index, dtype="object")
        mt.loc[J, "our_id"] = o.id.to_numpy()[I].astype(str)
        mt["dt_s"] = np.nan; mt.loc[J, "dt_s"] = DT
        mt["dist_km"] = np.nan; mt.loc[J, "dist_km"] = dist
        save_parquet(mt, MDIR / f"{c['key']}__{lab}_theirs.parquet")
        save_parquet(pd.DataFrame(dict(our_id=o.id.astype(str), our_in_overlap=o_in, matched=om)),
                     MDIR / f"{c['key']}__{lab}_ours.parquet")
        log(f"  {c['key']} {lab}: theirs in {int(th_in.sum())}, matched {r[f'{lab}_theirs_matched']}, ours in "
            f"{int(o_in.sum())}, ours only {int(only.sum())} ({time.time() - t0:.0f} s)")
    acc["accounting_closes"] = bool(acc["rows_read"] == acc["rows_no_time_or_place"] + acc["rows_outside_period"]
                                    + acc["rows_in_period_outside_area"] + acc["rows_in_overlap"]
                                    and acc["rows_in_overlap"] == acc["matched_v4B"] + acc["missed_v4B"]
                                    and acc["rows_in_overlap"] == acc["matched_v6.3"] + acc["missed_v6.3"])
    return row, acc, area


def seg_breakdown(c, th, th_in, tm, mc, o, o_in, om):
    """Their in-overlap events by the v4B segment of the nearest v4B event (<= 50 km), and v4B by its own segment."""
    x, y = proj(th)
    dd, ii = G["tree"].query(np.c_[x, y])
    seg = np.where(dd <= SW, G["seg"][ii], NO_SEG)
    t = pd.DataFrame(dict(seg=seg, inn=th_in, m=tm, mag=th.mag.to_numpy()))[th_in]
    oseg = pd.Series(G["seg_by_id"].reindex(o.id.to_numpy()).to_numpy())
    for sname in sorted(set(t.seg) | set(oseg[o_in].dropna())):
        g = t[t.seg == sname]
        miss = g[~g.m]
        ok_ = o_in & (oseg.to_numpy() == sname)
        SEG_ROWS.append(dict(catalog=c["name"], key=c["key"], segment=sname, theirs_in_overlap=len(g),
                             theirs_matched_v4B=int(g.m.sum()), theirs_missed_v4B=len(miss),
                             missed_median_mag=med(miss.mag), missed_at_or_above_our_Mc=(int((miss.mag >= mc).sum())
                             if np.isfinite(mc) and miss.mag.notna().any() else np.nan),
                             v4B_in_overlap=int(ok_.sum()), v4B_not_in_theirs=int((ok_ & ~om).sum())))


def large_events(c, th, th_in, tm, J, o, I):
    """Their events of M >= 4.5 (their scale) in the overlap: matched or not; nearest v4B event in time for the missed."""
    big = th_in & (th.mag.to_numpy() >= M_LARGE)
    bx, by = proj(th[big])
    dd, ii = G["tree"].query(np.c_[bx, by]) if big.any() else (np.zeros(0), np.zeros(0, int))
    bseg = dict(zip(np.nonzero(big)[0], np.where(dd <= SW, G["seg"][ii], NO_SEG)))
    ots = o.ts.to_numpy()
    order = np.argsort(ots)
    rows = []
    for k in np.nonzero(big)[0]:
        rec = dict(catalog=c["key"], their_id=th.id.iat[k], their_time=str(th.t.iat[k]), their_mag=th.mag.iat[k],
                   their_mtype=th.mtype.iat[k], their_lat=th.lat.iat[k], their_lon=th.lon.iat[k],
                   segment_of_nearest_v4B_event=bseg[k], matched=bool(tm[k]))
        lo, hi = np.searchsorted(ots[order], [th.ts.iat[k] - 120, th.ts.iat[k] + 120])
        cand = order[lo:hi]
        if len(cand):
            dist = hav(o.lat.to_numpy()[cand], o.lon.to_numpy()[cand], th.lat.iat[k], th.lon.iat[k])
            j = int(np.argmin(np.abs(ots[cand] - th.ts.iat[k]) / 60.0 + dist / 150.0))
            rec.update(nearest_v4B_id=str(o.id.iat[cand[j]]), nearest_dt_s=float(ots[cand[j]] - th.ts.iat[k]),
                       nearest_dist_km=float(dist[j]), nearest_v4B_mag=float(o.mag.iat[cand[j]]))
        rows.append(rec)
    df = pd.DataFrame(rows)
    if len(df):
        save_parquet(df, MDIR / f"{c['key']}__v4B_large_events.parquet")
    miss = df[~df.matched] if len(df) else df
    near = 0
    if len(miss) and "nearest_dt_s" in miss:
        near = int(((miss.nearest_dt_s.abs() <= NEAR[0]) & (miss.nearest_dist_km <= NEAR[1])).sum())
    LARGE_ROWS.append({"catalog": c["name"], "key": c["key"], "theirs_M4.5_in_overlap": int(big.sum()),
                       "v4B_M4.5_matched": int(df.matched.sum()) if len(df) else 0, "v4B_M4.5_missed": len(miss),
                       "v4B_M4.5_missed_with_v4B_event_within_60s_150km": near,
                       "v4B_M4.5_missed_by_segment": ("; ".join(f"{k_} {n_}" for k_, n_ in
                                                      miss.segment_of_nearest_v4B_event.value_counts().items())
                                                      if len(miss) else ""),
                       "v4B_M4.5_missed_largest": (f"{miss.their_mag.max():.1f} on {miss.loc[miss.their_mag.idxmax(), 'their_time'][:10]}"
                                                   if len(miss) else "")})


# ------------------------------------------------------------------------------------------------ checks
def chunk_equivalence(v, d, key):
    """One match_catalogs call on the whole overlap period against the chunked calls: same pairs."""
    ok = valid(d)
    dv = d[ok]
    ta, tb = max(T0, dv.t.min()), min(T1, dv.t.max())
    pad = pd.Timedelta(seconds=TW)
    th = dv[(dv.t >= ta - pad) & (dv.t <= tb + pad)].assign(ts=lambda q: tsec(q.t)).reset_index(drop=True)
    o = v[(v.t >= ta - pad) & (v.t <= tb + pad)].assign(ts=lambda q: tsec(q.t)).reset_index(drop=True)
    I, J, _ = match_pair(o, th)
    cat = np.c_[o.lat, o.lon, np.zeros(len(o)), o.ts].astype(float)
    src = np.c_[th.lat, th.lon, np.zeros(len(th)), th.ts].astype(float)
    mm, _ = match_catalogs(cat, src, temporal_win=TW, spatial_win=SW, distance="epicentral", solver="lsa")
    a = set(zip(I.tolist(), J.tolist()))
    b = set(zip(mm[:, 0].tolist(), mm[:, 1].tolist()))
    return dict(check=f"chunked matcher calls equal one call ({key} vs v4B)", n_pairs_chunked=len(a),
                n_pairs_one_call=len(b), status="pass" if a == b else "fail")


def nrcan_containment():
    full = set(read_fdsn_text(sorted(NRC_FULL.glob("nrcan_20*.txt"))).EventID)
    rows = []
    a = read_fdsn_text([NRC_DB213])
    rows.append(dict(check="FINAL_DB213 NRCan file EventIDs inside the full-area download", n=len(a),
                     n_contained=int(a.EventID.isin(full).sum())))
    b = read_fdsn_text(sorted((EG / "plates_nrcan_north").glob("nrcan_north_201[0-6].txt")))
    rows.append(dict(check="plates_nrcan_north 2010-2016 EventIDs inside the full-area download", n=len(b),
                     n_contained=int(b.EventID.isin(full).sum())))
    for r in rows:
        r["status"] = "pass" if r["n"] == r["n_contained"] else "warn"
    return rows


# ------------------------------------------------------------------------------------------------ figure
def figure(tab, areas, v):
    import json as _j
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, LogNorm
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "legend.fontsize": 14, "savefig.dpi": 150})
    bbox = (-132.6, -119.4, 38.3, 51.9)
    n = 3840
    z = np.fromfile(GEBCO, dtype="<i2").reshape(n, n)
    lon = -133.997916666667 + np.arange(n) * 0.00416666666666667
    lat = 53.4979166666667 - np.arange(n) * 0.00416666666666667
    j = np.where((lon >= bbox[0]) & (lon <= bbox[1]))[0]
    i = np.where((lat >= bbox[2]) & (lat <= bbox[3]))[0]
    st = 4
    zz = z[i[0]:i[-1] + 1:st, j[0]:j[-1] + 1:st].astype(float)
    zz[zz == -32767] = np.nan
    lo, la = lon[j[0]:j[-1] + 1:st], lat[i[0]:i[-1] + 1:st]
    m = tab[tab.match_status.str.startswith("matched")].reset_index(drop=True)
    fig = plt.figure(figsize=(13.2, 9.6))
    ax = fig.add_axes([0.04, 0.08, 0.46, 0.86])
    ls = LightSource(azdeg=315, altdeg=45)
    rgb = ls.shade(np.clip(zz, -5000, 2000), cmap=plt.get_cmap("Blues_r"), vmin=-4500, vmax=1500, blend_mode="soft",
                   dx=111e3 * np.cos(np.deg2rad(45)) * (lo[1] - lo[0]), dy=111e3 * abs(la[1] - la[0]), vert_exag=8)
    land = zz >= 0
    rgb[land, :3] = 0.82 + 0.10 * (rgb[land, :3] - rgb[land, :3].mean())
    ax.imshow(rgb, extent=[lo[0], lo[-1], la[-1], la[0]], origin="upper", aspect="auto", zorder=0)
    ax.contour(lo, la, zz, levels=[0], colors="k", linewidths=0.6, zorder=1)
    H, xe, ye = np.histogram2d(v.lon, v.lat, bins=[np.arange(bbox[0], bbox[1], 0.05), np.arange(bbox[2], bbox[3], 0.05)])
    H = np.ma.masked_less(H.T, 1)
    pm = ax.pcolormesh(xe, ye, H, cmap="inferno_r", norm=LogNorm(1, H.max()), alpha=0.75, zorder=2, rasterized=True)
    g = _j.load(open(PB2002))
    for f in g["features"]:
        cc = np.array(f["geometry"]["coordinates"])
        cc[:, 0] = np.where(cc[:, 0] > 180, cc[:, 0] - 360, cc[:, 0])
        if ((cc[:, 0] > bbox[0] - 1) & (cc[:, 0] < bbox[1] + 1) & (cc[:, 1] > bbox[2] - 1) & (cc[:, 1] < bbox[3] + 1)).any():
            ax.plot(cc[:, 0], cc[:, 1], color="#c00000", lw=1.4, zorder=3)
    placed = []
    cols = ["#1f77b4", "#000000", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#ff7f0e",
            "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173", "#3182bd", "#31a354", "#756bb1", "#636363"]
    for k, r in m.iterrows():
        a = areas[r.key]
        geoms = getattr(a, "geoms", [a])
        for gg in geoms:
            if gg.is_empty:
                continue
            xs, ys = INV.transform(*np.asarray(gg.exterior.coords).T)
            ax.plot(xs, ys, color=cols[k % len(cols)], lw=2.0, ls="--" if r.area_km2_rank > 3 else "-", zorder=4)
        p = INV.transform(*np.asarray(a.representative_point().coords)[0])
        px, py = min(max(p[0], bbox[0] + 0.4), bbox[1] - 0.6), min(max(p[1], bbox[2] + 0.3), bbox[3] - 0.4)
        while any(abs(px - qx) < 0.9 and abs(py - qy) < 0.5 for qx, qy in placed):
            py -= 0.55
        placed.append((px, py))
        ax.text(px, py,
                str(k + 1), fontsize=14, weight="bold", color="k", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=cols[k % len(cols)], lw=2.0, alpha=0.9))
    ax.set_xlim(bbox[0], bbox[1]); ax.set_ylim(bbox[2], bbox[3])
    ax.set_aspect(1.0 / np.cos(np.deg2rad(45)))
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title("(a) Overlaps over v4B epicentres")
    cb = fig.colorbar(pm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.07)
    cb.set_label("v4B events per 0.05 deg cell")
    ax2 = fig.add_axes([0.70, 0.08, 0.28, 0.86])
    yy = np.arange(len(m))[::-1]
    fm = m["v4B_theirs_matched_pct"].to_numpy(float)
    ax2.barh(yy, fm, color="#1a9850", label="theirs matched in v4B")
    ax2.barh(yy, 100 - fm, left=fm, color="#fdae61", label="theirs missed by v4B")
    ax2.plot(m["v4B_ours_not_in_theirs_pct"].to_numpy(float), yy, "kD", ms=7, label="v4B not in theirs (% of v4B)")
    ax2.set_yticks(yy)
    ax2.set_yticklabels([f"{k + 1} {s}" for k, s in enumerate(m.short)], fontsize=14)
    for yv, nn in zip(yy, m.n_theirs_in_overlap.to_numpy()):
        ax2.text(102, yv, f"{int(nn):,}", va="center", fontsize=14)
    ax2.text(102, len(m) - 0.2, "n theirs", fontsize=14, va="bottom")
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("% inside the overlap")
    ax2.set_title("(b) Matched and missed")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.3, -0.07), ncol=1, frameon=False)
    FIGD.mkdir(parents=True, exist_ok=True)
    os.chmod(FIGD, 0o700)
    p = FIGD / "F1_catalog_overlaps.png"
    fig.savefig(p, bbox_inches="tight")
    os.chmod(p, 0o600)
    plt.close(fig)
    log("wrote", p)


SHORT = {"comcat": "ComCat", "nrcan": "NRCan", "ncdd": "NCAeqDD", "isc": "ISC", "ehb": "ISC-EHB", "gcmt": "GCMT",
         "morton23": "Morton 2023", "morton18": "Morton 2018", "niksejel": "Niksejel 2026", "lange": "Lange 2026",
         "zhou": "Zhou 2024", "gong": "Gong 2025", "liu_s2": "Liu 2026 (2016)", "liu_s3": "Liu 2026 (rep.)",
         "wilcock16": "Wilcock 2016", "ooi": "OOI Axial", "mldd": "Axial MLDD", "krauss23": "Krauss 2023"}


# ------------------------------------------------------------------------------------------------ main
def md_table(df, cols, heads):
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            x = r.get(c, "")
            if isinstance(x, float) and not np.isfinite(x):
                x = ""
            elif isinstance(x, float) and x == int(x) and not c.endswith(("pct", "km", "_s", "Mc_v4B", "mag")):
                x = int(x)
            cells.append(str(x).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="catalog keys to run (default all)")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    for p in (OUT, MDIR):
        p.mkdir(parents=True, exist_ok=True)
        os.chmod(p, 0o700)
    v, w, p80 = load_ours()
    log(f"v4B {len(v)} rows (analysis set {int(v.sel.sum())}, p80 {p80:.4f} km); v6.3 {len(w)} rows, "
        f"{int((~valid(w)).sum())} without time or place")
    assert valid(v).all(), "v4B rows without time or place"
    vx, vy = proj(v)
    v_hull = hull(vx, vy)
    from scipy.spatial import cKDTree
    G.update(tree=cKDTree(np.c_[vx, vy]), seg=v.seg.fillna("unassigned").to_numpy().astype(str),
             seg_by_id=pd.Series(v.seg.fillna("unassigned").to_numpy().astype(str), index=v.id.to_numpy()))
    st = v.seg_type.map(SEGTYPE).fillna("unassigned").to_numpy()

    def seg_counts(mask):
        s = pd.Series(st[mask]).value_counts()
        if not len(s):
            return "no v4B events"
        s = s[s >= max(50, 0.05 * s.sum())]
        return "; ".join(f"{k} {v_}" for k, v_ in s.items())

    rows, accs, areas, checks = [], [], {}, []
    for c in CATS:
        if args.only and c["key"] not in args.only:
            continue
        t0 = time.time()
        d = c["load"]()
        log(f"{c['key']}: {len(d)} rows read ({time.time() - t0:.0f} s)")
        r, a, area = compare(c, d, v, w, vx, vy, v_hull, seg_counts)
        r["short"] = SHORT.get(c["key"], c["key"])
        r["boundary_types_published_area"] = c["btypes_pub"]
        r["files_md5"] = "; ".join(f"{Path(f).name} {md5(f)}" for f in c["files"])
        rows.append(r); accs.append(a)
        if area is not None:
            areas[c["key"]] = area
        if c["key"] in ("lange", "morton23"):
            checks.append(chunk_equivalence(v, d, c["key"]))
    tab = pd.DataFrame(rows)
    acc = pd.DataFrame(accs)
    for k_, n_ in {"isc": "plates_isc_bulletin", "nrcan": "nrcan_2010_2016_full"}.items():
        acc.loc[acc.key == k_, "comment_lines_skipped_not_events"] = COMMENT_LINES.get(n_, 0)
    # our own rows
    acc = pd.concat([acc, pd.DataFrame([
        dict(catalog="v4B (ours)", key="v4B", rows_read=len(v), rows_no_time_or_place=int((~valid(v)).sum()),
             note=f"all rows matched against every catalog; non-earthquake flag {int((~v.iseq).sum())} rows "
                  f"(counted among ours-only, never dropped); analysis set {int(v.sel.sum())}"),
        dict(catalog="v6.3 (ours)", key="v6.3", rows_read=len(w), rows_no_time_or_place=int((~valid(w)).sum()),
             no_time_or_place_reason="time, lat and lon empty in catalog_b4_v6.3.csv",
             note=f"event_flag set on {int(w.flagged.sum())} rows (counted, never dropped)")])], ignore_index=True)
    inv_rows = pd.DataFrame([dict(catalog=n, reference=r_, method=m_, match_status="not matched: " + why)
                             for n, r_, m_, why in NOT_READ])
    ours_rows = pd.DataFrame([
        dict(catalog="v4B (ours, primary)", reference="this study (private until release)",
             method="GENIE (McBrearty) association and location on the amphibious array picks", n_rows=len(v),
             n_valid=int(valid(v).sum()), period=f"{v.t.min():%Y-%m-%d} to {v.t.max():%Y-%m-%d}",
             mag_types=V4B_SCALE, mag_range=mag_range(v), completeness_published="Mc per overlap in this table",
             boundary_types_in_overlap=seg_counts(np.ones(len(v), bool)), match_status="reference"),
        dict(catalog="v6.3 (ours, beside)", reference="this study (staging, private)",
             method="v6.x chain: picks, association, NonLinLoc 3-D location with station terms", n_rows=len(w),
             n_valid=int(valid(w).sum()), period=f"{w.t.min():%Y-%m-%d} to {w.t.max():%Y-%m-%d}",
             mag_types="; ".join(f"{k} {n_}" for k, n_ in w.M_type.value_counts().items()),
             mag_range=f"{w.mag.min():.1f} to {w.mag.max():.1f} (n {int(w.mag.notna().sum())})",
             completeness_published="not published", match_status="reference")])
    if not args.only:
        tab["area_km2_rank"] = tab.overlap_area_km2.rank(ascending=False, method="first").fillna(99)
        full = pd.concat([ours_rows, tab, inv_rows], ignore_index=True)
        full.drop(columns=["area_km2_rank"]).to_csv(OUT / "comparison_table.csv", index=False)
        acc.to_csv(OUT / "accounting.csv", index=False)
        pd.DataFrame(SEG_ROWS).to_csv(OUT / "segment_breakdown.csv", index=False)
        pd.DataFrame(LARGE_ROWS).to_csv(OUT / "large_events_summary.csv", index=False)
        checks += nrcan_containment()
        checks.append(dict(check="accounting closes for every matched catalog (read = invalid + outside period + "
                                 "outside area + in overlap; in overlap = matched + missed, v4B and v6.3)",
                           n=int(acc.accounting_closes.notna().sum()),
                           n_contained=int(acc.accounting_closes.fillna(False).astype(bool).sum()),
                           status="pass" if acc.accounting_closes.dropna().astype(bool).all() else "fail"))
        pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
        write_md(full, tab)
        if not args.no_fig:
            figure(tab, areas, v)
        head = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        ins = [V4B, V63, MATCHER] + [f for c in CATS for f in c["files"]]
        man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), code=str(Path(__file__).resolve()),
                   code_md5=md5(__file__), git_head_at_run=head, plan="EL-361", decision="D-B218",
                   privacy="private-unpublished (v4B and v6.3 per-event rows stay on /wd1)",
                   inputs={str(p): md5(p) for p in ins},
                   downloads={str(p): str(p / "fetch_log.tsv") for p in [NRC_FULL, OOI.parent]},
                   parameters=dict(matcher="match_catalogs lsa epicentral 10 s 50 km (McBrearty)", hull_buffer_km=10,
                                   projection=AEA.to_proj4(), chunk_events=CHUNK, mt_min=MT_MIN, p80_km=p80,
                                   mc="s1_common.mc_maxc (maximum curvature + 0.2, n >= 50)"),
                   runtime_s=round(time.time() - t_start))
        (OUT / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
        for f in OUT.glob("*.*"):
            os.chmod(f, 0o600)
    else:
        print(tab.T.to_string())
        print(acc.T.to_string())
        if checks:
            print(pd.DataFrame(checks).to_string())
    log(f"done in {time.time() - t_start:.0f} s")


def write_md(full, tab):
    m = tab[tab.match_status.str.startswith("matched")]
    t1 = md_table(full, ["catalog", "reference", "method", "period", "n_rows", "mag_types", "mag_range",
                         "completeness_published", "boundary_types_in_overlap", "match_status"],
                  ["catalog", "reference (DOI)", "method", "period (file)", "rows", "magnitude type(s)", "M range",
                   "completeness as published", "boundary types in overlap (v4B events)", "status"])
    t2 = md_table(m, ["short", "overlap_start", "overlap_end", "overlap_area_km2", "n_theirs_in_overlap",
                      "v4B_theirs_matched", "v4B_theirs_matched_pct", "v4B_theirs_matched_partner_in_analysis_set",
                      "v4B_theirs_missed", "v4B_missed_median_mag", "our_Mc_v4B", "v4B_missed_at_or_above_our_Mc",
                      "v4B_ours_in_overlap", "v4B_ours_not_in_theirs", "v4B_ours_not_in_theirs_pct",
                      "v4B_ours_not_in_theirs_at_or_above_their_Mc"],
                  ["catalog", "overlap from", "to", "area km2", "theirs in overlap", "matched in v4B", "%",
                   "partner in v4B analysis set", "missed by v4B", "missed median M (their scale)", "our Mc (v4B M)",
                   "missed at or above our Mc", "v4B in overlap", "v4B not in theirs", "%",
                   "of those at or above their Mc"])
    t3 = md_table(m, ["short", "v6.3_theirs_matched", "v6.3_theirs_matched_pct", "v6.3_theirs_missed",
                      "v6.3_ours_in_overlap", "v6.3_ours_not_in_theirs", "v6.3_ours_not_in_theirs_pct",
                      "median_epicentral_offset_km", "median_time_offset_s", "median_abs_time_offset_s"],
                  ["catalog", "matched in v6.3", "%", "missed by v6.3", "v6.3 in overlap", "v6.3 not in theirs", "%",
                   "median epicentral offset v4B pairs (km)", "median dt v4B - theirs (s)", "median abs dt (s)"])
    txt = ("# D-B218 (2): v4B and v6.3 against the other catalogs of the region\n\n"
           f"- Written by db218_catalog_compare.py on {time.strftime('%Y-%m-%d %H:%M %Z')}; source of the numbers: "
           "comparison_table.csv and accounting.csv in this folder.\n"
           "- Matcher: McBrearty match_catalogs, lsa, epicentral, 10 s, 50 km; overlap = common period and the 10 km "
           "buffered hull of their events inside the v4B hull.\n"
           f"- Scales: their medians are on their own scale (column magnitude type); our Mc is on the {V4B_SCALE} scale; "
           "the at-or-above counts compare numbers on different scales.\n\n"
           "## Inventory\n\n" + t1 + "\n\n## Matched and missed (v4B)\n\n" + t2 + "\n\n## v6.3 and offsets\n\n" + t3
           + "\n")
    (OUT / "comparison_table.md").write_text(txt)


if __name__ == "__main__":
    main()
