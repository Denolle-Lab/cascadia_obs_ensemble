"""P1 (track P): convert a measured Ps-P time or H/V f0 into a vertical sediment S (and P) time.

Written from the relations stated in P/method_calibration.md (track P-lit, ledger EL-104), not from its code.
These are stated assumptions; the verifiers check them.

Oceanic plate (seaward of the deformation front):
- Vs(z) = (a z^2 + b z + c V0) / (z + c), with a 0.15608, b 1.2198, c 0.49473 and V0 0.1 km/s (Ruan et al. 2014
  via Agius 2018, the "Ruan/Bell" law);
- Vp(z) = 1.83 + 0.43 z km/s (the Nafe-Drake form as typed by P-lit, still to be checked against Agius 2018 p. 4).
  tS(H), tP(H) and dT(H) = tS - tP are integrals over 0..H; a measured dT is mapped to tS and tP on that curve.
  sigma_tS = sqrt((r sigma_dT)^2 + (0.035 tS)^2), with r = tS / dT.
  H/V without an overtone: f0(H) of the same Vs column (SH, free top, rigid base; p07_gradient_factor.modes), and
  tS(f0) is read on that curve with +-10 % for the profile shape.
Forearc (shelf/slope, landward of the front): tS = dT g / (g - 1) with g = Vp/Vs in 1.95-3.1 (P-lit, from Audet 2016
  and Gong 2021). This is the column above the strongest converter (wedge base or plate top possible), NOT a
  sediment delay. H/V without an overtone: k in 1.0-1.66 in tS = k / (4 f0).
"""
import functools

import numpy as np

A_, B_, C_, V0 = 0.15608, 1.2198, 0.49473, 0.1
G_LO, G_HI = 1.95, 3.1


def vs_rb(z):
    return (A_ * z * z + B_ * z + C_ * V0) / (z + C_)


def vp_nd(z):
    return 1.83 + 0.43 * z


@functools.lru_cache(maxsize=1)
def curves():
    """H (km), tS, tP on a fine grid (cumulative trapezoid on a sqrt-spaced depth grid to resolve the slow top)."""
    s = np.linspace(0.0, 1.0, 200001)
    z = 4.5 * s * s
    ts = np.concatenate([[0.0], np.cumsum(0.5 * (1 / vs_rb(z[1:]) + 1 / vs_rb(z[:-1])) * np.diff(z))])
    tp = np.concatenate([[0.0], np.cumsum(0.5 * (1 / vp_nd(z[1:]) + 1 / vp_nd(z[:-1])) * np.diff(z))])
    return z, ts, tp


def oceanic_from_dt(dt, sig_dt):
    """(tS, tP, H, sigma_tS) from Ps-P dT on the Ruan/Bell + Nafe-Drake curves."""
    z, ts, tp = curves()
    d = ts - tp
    if not np.isfinite(dt) or dt <= 0 or dt > d[-1]:
        return (np.nan,) * 4
    tS = float(np.interp(dt, d, ts))
    tP = float(np.interp(dt, d, tp))
    H = float(np.interp(dt, d, z))
    r = tS / dt
    sig = float(np.hypot(r * sig_dt, 0.035 * tS))
    return tS, tP, H, sig


def forearc_from_dt(dt, sig_dt):
    """(tS centre, tS lo, tS hi, tP centre): g in G_LO..G_HI, pick sigma added at the ends."""
    if not np.isfinite(dt) or dt <= 0:
        return (np.nan,) * 4
    r_lo, r_hi = G_HI / (G_HI - 1), G_LO / (G_LO - 1)
    lo, hi = r_lo * max(dt - sig_dt, 0.0), r_hi * (dt + sig_dt)
    c = 0.5 * (r_lo + r_hi) * dt
    return c, lo, hi, c - dt


FRONT = "/wd1/mdenolle_data/catalog_v6/v6.2_staging/model_inputs/deformation_front.csv"


class Setting:
    """Oceanic (seaward of the deformation front at the station latitude) or forearc; outside the front file's
    latitude range the f03 class decides (deep OBS -> oceanic). The front file holds lon_df constant beyond its
    mapped ends: a station in such a constant end run gets a note "setting uncertain" (the setting is kept)."""

    def __init__(self, front_csv=FRONT):
        import pandas as pd
        Fr = pd.read_csv(front_csv).sort_values("lat").reset_index(drop=True)
        self.lat, self.lon = Fr.lat.values, Fr.lon_df.values
        chg = np.flatnonzero(np.diff(self.lon) != 0)
        self.lat_s_end = self.lat[chg[0]] if len(chg) else np.nan       # last lat of the southern constant run
        self.lat_n_end = self.lat[chg[-1] + 1] if len(chg) else np.nan  # first lat of the northern constant run

    def __call__(self, lat, lon, cls):
        """(setting, lon_df, note)."""
        lon_df = float(np.interp(lat, self.lat, self.lon)) if self.lat.min() <= lat <= self.lat.max() else np.nan
        setting = ("oceanic" if lon < lon_df else "forearc") if np.isfinite(lon_df) else \
            ("oceanic" if cls == "deep OBS" else "forearc")
        note = ""
        if np.isfinite(self.lat_s_end) and lat < self.lat_s_end:
            note = f"front held constant south of {self.lat_s_end:.2f} N; setting uncertain"
        elif np.isfinite(self.lat_n_end) and lat > self.lat_n_end:
            note = f"front held constant north of {self.lat_n_end:.2f} N; setting uncertain"
        return setting, lon_df, note


@functools.lru_cache(maxsize=1)
def f0_curve():
    """H (km), f0 (Hz), tS (s) of the Ruan/Bell column over a rigid base."""
    from p07_gradient_factor import modes
    Hs = np.concatenate([np.linspace(0.02, 0.2, 19), np.linspace(0.25, 4.0, 76)])
    f0, tS = [], []
    for H in Hs:
        zz = np.linspace(0.0, H, 4001)
        f, t = modes(vs_rb(zz), zz, nm=2)
        f0.append(f[0])
        tS.append(t)
    return Hs, np.array(f0), np.array(tS)


def oceanic_from_f0(f0):
    """(tS, H) for f0 on the Ruan/Bell column; NaN outside the tabulated range."""
    Hs, f, t = f0_curve()
    if not np.isfinite(f0) or f0 > f[0] or f0 < f[-1]:
        return np.nan, np.nan
    o = np.argsort(f)
    return float(np.interp(f0, f[o], t[o])), float(np.interp(f0, f[o], Hs[o]))


if __name__ == "__main__":
    # self-check against the bin ratios quoted by P-lit (tS/dT 1.10 below 0.6 s ... 1.51 at 2.0-2.5 s)
    for dt in (0.3, 0.8, 1.25, 1.75, 2.25):
        tS, tP, H, sig = oceanic_from_dt(dt, 0.12)
        print(f"dT {dt:.2f}: tS {tS:.3f} tP {tP:.3f} H {H:.3f} km  tS/dT {tS / dt:.2f}  sigma {sig:.3f}")
    Hs, f, t = f0_curve()
    for H in (0.1, 0.3, 0.5, 1.0, 2.0, 3.0):
        i = int(np.argmin(np.abs(Hs - H)))
        print(f"H {Hs[i]:.2f} km: f0 {f[i]:.3f} Hz, tS {t[i]:.3f} s, k = 4 f0 tS {4 * f[i] * t[i]:.2f}")
