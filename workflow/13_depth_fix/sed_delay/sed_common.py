"""Shared helpers for the P1 sediment-delay measurements (track P, D-B174).

Waveforms are read read-only from the pnwstore archive (index first, then the day files of one sensor), as the
project reader workflow/05_magnitude/route_a_day_amplitudes.py does. No FDSN request carries a private event time:
the archive is local, and the only outside query (p02_events.py) asks USGS for public M >= 6 teleseisms.
"""
import os
import sqlite3

import numpy as np

INV_FULL = "/home/mdenolle/cascadia_obs_ensemble/workflow/05_magnitude/station_inventory_v5_slim.xml"
FS = 25.0                  # working sampling rate (Hz); every band used here is below 10 Hz
SEIS_BANDS = ("HH", "BH", "EH", "SH")   # seismometer channels, in order of preference (no accelerometers)


def ko_matrix(f_in, f_out, b=40.0):
    """Konno-Ohmachi smoothing weights W[j, i] (rows normalised) from a linear grid f_in to centre freqs f_out."""
    W = np.zeros((len(f_out), len(f_in)))
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, fc in enumerate(f_out):
            x = b * np.log10(f_in / fc)
            w = (np.sin(x) / x) ** 4
            w[x == 0] = 1.0
            w[~np.isfinite(w)] = 0.0
            w[np.abs(x) > np.pi * 6] = 0.0
            W[j] = w / w.sum() if w.sum() > 0 else 0.0
    return W


def day_index(net, sta, year):
    """{doy: set(channel)} for one station-year from the pnwstore sqlite index (read-only)."""
    from pnwstore.utils import dbs_mapper
    db = sqlite3.connect("file:" + dbs_mapper(year) + "?mode=ro", uri=True)
    rows = db.execute("select substr(starttime,1,10), channel from tsindex where network=? and station=?",
                      (net, sta)).fetchall()
    db.close()
    out = {}
    for d, ch in rows:
        out.setdefault(d, set()).add(ch)
    return out


def choose_band(chans):
    """Seismometer band code with Z and two horizontals present, in SEIS_BANDS order; None if none."""
    for b in SEIS_BANDS:
        have = {c[2] for c in chans if c[:2] == b}
        if "Z" in have and (({"1", "2"} <= have) or ({"N", "E"} <= have)):
            return b
    return None


def read_day(client, net, sta, band, day):
    """Stream of one station-day (UTCDateTime day start), one band, all locations (first location kept)."""
    st = client.get_waveforms(network=net, station=sta, location="*", channel=f"{band}?",
                              year=day.year, doy=day.julday)
    if len(st) == 0:
        return st
    locs = sorted({tr.stats.location for tr in st})
    st = st.select(location=locs[0])
    for tr in st:
        sr = tr.stats.sampling_rate
        r = round(sr, 3)
        if sr != r and abs(sr - r) / r < 1e-6:
            tr.stats.sampling_rate = r
        tr.data = tr.data.astype(np.float64)
    return st


def to_fs(tr, fs=FS):
    """Low-pass (zero-phase, 0.4 fs) and decimate to fs when the rate is an integer multiple; else resample."""
    sr = tr.stats.sampling_rate
    if abs(sr - fs) < 1e-6:
        return tr
    q = sr / fs
    tr.detrend("demean")
    if abs(q - round(q)) < 1e-6 and round(q) >= 1:
        tr.filter("lowpass", freq=0.4 * fs, corners=8, zerophase=True)
        tr.decimate(int(round(q)), no_filter=True)
    else:
        tr.resample(fs)
    return tr


def comp_of(ch):
    c = ch[-1]
    return {"Z": "Z", "1": "1", "2": "2", "N": "1", "E": "2"}.get(c)


def resp_amp(inv, seed_id, t, f):
    """|instrument response| (counts per m/s) at frequencies f, or None when no epoch covers t."""
    try:
        r = inv.get_response(seed_id, t)
    except Exception:
        return None
    a = np.abs(r.get_evalresp_response_for_frequencies(np.maximum(f, 1e-4), output="VEL"))
    return a


def channel_meta(inv, seed_id, t):
    """azimuth, dip, sensor description of a channel at time t (None if absent)."""
    net, sta, loc, cha = seed_id.split(".")
    sub = inv.select(network=net, station=sta, location=loc, channel=cha, time=t)
    for n in sub:
        for s in n:
            for c in s:
                return dict(azimuth=c.azimuth, dip=c.dip,
                            sensor=(c.sensor.description if c.sensor else ""), sample_rate=c.sample_rate)
    return None


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def subset_inventory(stations_csv, out):
    """Write the inventory of the stations in stations_csv (columns network, station) to out (StationXML)."""
    import pandas as pd
    from obspy import Inventory, read_inventory
    inv = read_inventory(INV_FULL)
    S = pd.read_csv(stations_csv)
    sub = Inventory(networks=[], source=inv.source)
    for r in S.itertuples():
        sub += inv.select(network=r.network, station=r.station)
    sub.write(out, format="STATIONXML")
    return len(sub.get_contents()["stations"])


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 4 and sys.argv[1] == "subset-inv":
        print(subset_inventory(sys.argv[2], sys.argv[3]))


# ---------------------------------------------------------------- production NonLinLoc travel-time grids (v0.5.2)
TIME_DIR = "/wd4/mdenolle_v63_v052/run/time_v6_v0.5.2/"
RE = 6371.0


def lcc():
    from pyproj import Proj
    return Proj(proj="lcc", lat_0=45, lon_0=-125.8, lat_1=41, lat_2=49, ellps="WGS84")


class TimeGrid:
    """Travel times of one station and phase from the production grid (cascadia3d.<PH>.<STA.NET>.time.*),
    trilinear, at true depth (km bsl, converted to the grids' Earth-flattened depth)."""

    def __init__(self, sta_net, phase):
        base = f"{TIME_DIR}cascadia3d.{phase}.{sta_net}.time"
        h = open(base + ".hdr").read().splitlines()
        p = h[0].split()
        self.n = tuple(int(v) for v in p[:3])
        self.o = np.array([float(v) for v in p[3:6]])
        self.d = np.array([float(v) for v in p[6:9]])
        self.buf = np.memmap(base + ".buf", dtype="<f4", mode="r", shape=self.n)
        self.proj = lcc()

    def __call__(self, lat, lon, depth_km):
        from scipy.ndimage import map_coordinates
        x, y = self.proj(np.atleast_1d(lon), np.atleast_1d(lat))
        z = np.atleast_1d(depth_km).astype(float)
        zf = np.where(z < RE, RE * np.log(RE / (RE - z)), np.nan)
        c = np.vstack([(x / 1000.0 - self.o[0]) / self.d[0], (y / 1000.0 - self.o[1]) / self.d[1],
                       (zf - self.o[2]) / self.d[2]])
        inside = np.all((c >= 0) & (c <= (np.array(self.n)[:, None] - 1)), axis=0)
        t = np.full(c.shape[1], np.nan)
        if inside.any():
            t[inside] = map_coordinates(np.asarray(self.buf), c[:, inside], order=1)
        return t
