"""Readers of the external ridge catalogs (untrusted data: parsed as text, nothing executed; run with python -I).

Each reader returns a DataFrame with columns t (UTC), lat, lon, depth (km, datum as given), mag, mag_type, plus
uncertainty columns when present. Files and licences: PROVENANCE.csv rows tagged 'ridge-styles scoping'.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

EXT = Path("/wd1/mdenolle_data/external_geo")
F = dict(
    krauss2023_v1=EXT / "ridge_krauss2023_endeavour/x_v1/MGDS_Download/JdF:Endeavour_Wilcock/JdF_Endeavour_earthquake_catalog_v1.txt",
    krauss2023_v2=EXT / "ridge_krauss2023_endeavour/x_v2/MGDS_Download/JdF:Endeavour_Wilcock/JdF_Endeavour_earthquake_catalog_v2.txt",
    krauss2025_kemf=EXT / "ridge_krauss2025_endeavour_kemf/MGDS_Download/JdF:Endeavour_Wilcock/Data_JdF_Endeavour_20112017_SingleStation_earthquake_catalog.txt",
    axial_mldd=EXT / "ridge_axialdd_ldeo/Axial.MLDD.v202112.2",
    axial_mlddrt=EXT / "ridge_axialdd_ldeo/Axial.MLDDRT.v202201",
    wilcock2016_dd8=EXT / "ridge_wilcock2016_axial/x_data/MGDS_Download/JdF:Axial_Wilcock/Axial_DD_n8.dat",
    weekly2013=EXT / "ridge_weekly2013_endeavour_keck/MGDS_Download/JdF:Endeavour_Wilcock/2012GC004249-text03.txt",
    niksejel2026=EXT / "pbv2_niksejel2026_offcasc/cascadia_catalog_Niksejel_Zhang_2026.csv",
)


def mw_from_m0(m0_dyne_cm):
    m0 = np.asarray(m0_dyne_cm, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(m0 > 1e10, 2.0 / 3.0 * np.log10(m0) - 10.7, np.nan)


def krauss2023_v1():
    d = pd.read_csv(F["krauss2023_v1"], comment="#", sep=r"\s+", header=0, dtype={"time": str, "network": str})
    d["t"] = pd.to_datetime(d.time, format="%Y%m%d:%H%M%S.%f", errors="coerce")
    d["mag"] = mw_from_m0(d.moment)
    d["mag_type"] = "Mw(moment)"
    d["depth_fixed"] = d.dtype.eq(1)
    return d.rename(columns={"network": "net"})


def krauss2023_v2():
    d = pd.read_csv(F["krauss2023_v2"], sep="\t")
    d["t"] = pd.to_datetime(d.time, errors="coerce", utc=True).dt.tz_localize(None)
    d["mag"] = d.moment_mag
    d["mag_type"] = "Mw(moment)"
    d["depth_fixed"] = d.dtype.eq(1)
    return d


def krauss2025_kemf():
    d = pd.read_csv(F["krauss2025_kemf"], sep="\t")
    d.columns = [c.strip() for c in d.columns]
    d = d.loc[:, [c for c in d.columns if c]]
    d["t"] = pd.to_datetime(d.eventTime, errors="coerce")
    d["mag"] = pd.to_numeric(d.eventMomentMagnitude, errors="coerce").replace([np.inf, -np.inf], np.nan)
    d["mag_type"] = "Mw(moment), single station"
    d["range_km"] = d["eventRange(km)"]
    d["lat"] = np.nan
    d["lon"] = np.nan
    d["depth"] = np.nan
    return d


def _ldeo(path, rt=False):
    rows = []
    for line in open(path, errors="replace"):
        t = line.split()
        if len(t) >= 15 and t[0].isdigit() and len(t[0]) == 4 and t[0].startswith("20"):
            rows.append(t[:17])
    if rt:
        cols = ["yr", "mo", "dy", "hr", "mi", "sc", "lat", "lon", "depth", "ex", "ey", "ez", "mag", "ID", "ver", "base", "meth"]
    else:
        cols = ["yr", "mo", "dy", "hr", "mi", "sc", "lat", "lon", "depth", "eh1", "eh2", "az", "ez", "mag", "ID"]
    d = pd.DataFrame([r[:len(cols)] for r in rows], columns=cols[:max(len(r) for r in rows)] if rows else cols)
    for c in d.columns:
        if c not in ("ver", "base", "meth"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["t"] = pd.to_datetime(dict(year=d.yr, month=d.mo, day=d.dy, hour=d.hr, minute=d.mi)) + pd.to_timedelta(d.sc, unit="s")
    d.loc[d.mag <= -9, "mag"] = np.nan
    d["mag"] = d.mag.replace([np.inf, -np.inf], np.nan)
    d["mag_type"] = "ML (LDEO)"
    return d


def axial_mldd():
    return _ldeo(F["axial_mldd"])


def axial_mlddrt():
    return _ldeo(F["axial_mlddrt"], rt=True)


def wilcock2016_dd8():
    d = pd.read_csv(F["wilcock2016_dd8"], sep=r"\s+", skiprows=2, header=None,
                    names=["yr", "mo", "dy", "hr", "mi", "sc", "lat", "lon", "depth", "eh1", "eh2", "az", "ez", "mag", "ID"])
    d["t"] = pd.to_datetime(dict(year=d.yr, month=d.mo, day=d.dy, hour=d.hr, minute=d.mi)) + pd.to_timedelta(d.sc, unit="s")
    d["mag_type"] = "Mw (Wilcock 2016)"
    return d


def weekly2013():
    d = pd.read_csv(F["weekly2013"], sep=r"\s+", comment=None, header=0)
    d.columns = [c.lstrip("#") for c in d.columns]
    d["t"] = pd.to_datetime(d.Year.astype(int).astype(str), format="%Y") + pd.to_timedelta(d.Day - 1, unit="D") + \
        pd.to_timedelta(d.Hour, unit="h") + pd.to_timedelta(d.Min, unit="m") + pd.to_timedelta(d.Sec, unit="s")
    d = d.rename(columns={"Lat": "lat", "Lon": "lon", "Depth(km)": "depth", "Mag": "mag"})
    d["mag_type"] = "Mw (Weekly 2013)"
    return d


def niksejel2026():
    d = pd.read_csv(F["niksejel2026"])
    d.columns = ["date", "time", "lat", "lon", "depth", "mag_type", "mag"]
    d["t"] = pd.to_datetime(d.date + " " + d.time, format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
    return d


READERS = dict(krauss2023_v1=krauss2023_v1, krauss2023_v2=krauss2023_v2, krauss2025_kemf=krauss2025_kemf,
               axial_mldd=axial_mldd, axial_mlddrt=axial_mlddrt, wilcock2016_dd8=wilcock2016_dd8,
               weekly2013=weekly2013, niksejel2026=niksejel2026)
