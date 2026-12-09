"""Data container: stations, picks and the local map frame.

Datums (every depth carries one):
  * station surface depth w_s: km below sea level of the solid surface the sensor sits on (OBS: seafloor, w_s > 0;
    land: ground, w_s = -elevation < 0). The sensor is taken to be on that surface (burial depth ignored).
  * event depth z: km below sea level (bsl).
  * column depth d: km below the station's solid surface; for the path from event i to station s, the source sits at
    d = z_i - w_s in the column hung from station s (receiver at d = 0).
  * event surface depth w(x, y): km bsl of the solid surface at the epicentre (bathymetry or topography); the prior
    keeps z > w(x, y) (events in the solid Earth). A depth below the local seafloor is z - w(x, y).
Map frame: transverse Mercator on WGS-84 with scale 1 on a central meridian through the sub-region (pyproj), x east
and y north in km. Scale error at 100 km from the central meridian: 1.2e-4 (0.02 km at 150 km). Distances are
Euclidean in this frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PHASES = ("P", "S")


def tm_proj(lat0, lon0):
    from pyproj import Proj
    return Proj(proj="tmerc", lat_0=lat0, lon_0=lon0, k=1.0, ellps="WGS84", units="m")


@dataclass
class Dataset:
    sta_names: np.ndarray       # (S,)
    sta_x: np.ndarray           # km
    sta_y: np.ndarray           # km
    sta_w: np.ndarray           # km bsl of the station's solid surface (OBS seafloor > 0, land < 0)
    sta_group: np.ndarray       # (S,) int: hierarchical group of the station terms
    group_names: tuple
    ev_names: np.ndarray        # (E,)
    pk_ev: np.ndarray           # (N,) event index
    pk_sta: np.ndarray          # (N,) station index
    pk_ph: np.ndarray           # (N,) 0 = P, 1 = S
    pk_t: np.ndarray            # (N,) observed arrival time, s, relative to the event's reference time
    pk_err: np.ndarray          # (N,) a-priori pick error (s); the noise is lambda_phase * pk_err
    lat0: float = np.nan
    lon0: float = np.nan

    def __post_init__(self):
        self.sta_names = np.asarray(self.sta_names)
        self.ev_names = np.asarray(self.ev_names)
        for f in ("sta_x", "sta_y", "sta_w", "pk_t", "pk_err"):
            setattr(self, f, np.asarray(getattr(self, f), float))
        for f in ("sta_group", "pk_ev", "pk_sta", "pk_ph"):
            setattr(self, f, np.asarray(getattr(self, f), int))
        o = np.lexsort((self.pk_ph, self.pk_sta, self.pk_ev))      # picks grouped by event
        for f in ("pk_ev", "pk_sta", "pk_ph", "pk_t", "pk_err"):
            setattr(self, f, getattr(self, f)[o])
        self.validate()

    @property
    def n_sta(self):
        return self.sta_names.size

    @property
    def n_ev(self):
        return self.ev_names.size

    @property
    def n_pk(self):
        return self.pk_t.size

    @property
    def pk_term(self):
        """term index of each pick: station * 2 + phase."""
        return self.pk_sta * 2 + self.pk_ph

    def validate(self):
        if not (np.all(np.isfinite(self.pk_t)) and np.all(self.pk_err > 0)):
            raise ValueError("pick times must be finite and errors positive")
        if np.any(self.pk_ev < 0) or np.any(self.pk_ev >= self.n_ev):
            raise ValueError("pick event index out of range")
        if np.any(self.pk_sta < 0) or np.any(self.pk_sta >= self.n_sta):
            raise ValueError("pick station index out of range")
        if not np.isin(self.pk_ph, (0, 1)).all():
            raise ValueError("phase must be 0 (P) or 1 (S)")
        key = (self.pk_ev.astype(np.int64) * (2 * self.n_sta + 2)) + self.pk_term
        if np.unique(key).size != key.size:
            raise ValueError("one pick per event, station and phase")
        if np.bincount(self.pk_ev, minlength=self.n_ev).min() < 1:
            raise ValueError("every event needs at least one pick")
        if np.any(self.sta_group < 0) or np.any(self.sta_group >= len(self.group_names)):
            raise ValueError("station group out of range")

    def summary(self):
        n_ev_pk = np.bincount(self.pk_ev, minlength=self.n_ev)
        return dict(n_sta=int(self.n_sta), n_ev=int(self.n_ev), n_pk=int(self.n_pk),
                    n_P=int((self.pk_ph == 0).sum()), n_S=int((self.pk_ph == 1).sum()),
                    picks_per_event_median=float(np.median(n_ev_pk)),
                    stations_used=int(np.unique(self.pk_sta).size),
                    groups={g: int((self.sta_group == i).sum()) for i, g in enumerate(self.group_names)})


class Surface:
    """Solid-surface depth (km bsl, positive down) at map points, bilinear on a regular x-y grid (km)."""

    def __init__(self, x, y, w):
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)
        self.w = np.asarray(w, float)          # (ny, nx)
        if self.w.shape != (self.y.size, self.x.size):
            raise ValueError("surface grid shape must be (ny, nx)")
        if not np.all(np.isfinite(self.w)):
            raise ValueError("surface grid has non-finite values")

    @classmethod
    def constant(cls, w0, half=500.0):
        return cls([-half, half], [-half, half], np.full((2, 2), float(w0)))

    def __call__(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        fx = np.interp(x, self.x, np.arange(self.x.size))
        fy = np.interp(y, self.y, np.arange(self.y.size))
        i = np.clip(np.floor(fx).astype(int), 0, max(self.x.size - 2, 0))
        j = np.clip(np.floor(fy).astype(int), 0, max(self.y.size - 2, 0))
        ax = np.clip(fx - i, 0, 1)
        ay = np.clip(fy - j, 0, 1)
        i1 = np.minimum(i + 1, self.x.size - 1)
        j1 = np.minimum(j + 1, self.y.size - 1)
        w = self.w
        return ((1 - ax) * (1 - ay) * w[j, i] + ax * (1 - ay) * w[j, i1] + (1 - ax) * ay * w[j1, i]
                + ax * ay * w[j1, i1])
