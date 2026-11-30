"""Inputs of the Nature Geoscience figure set, storyline Gorda ("A young oceanic plate breaks below its thermal limit").

Every path comes from ngeo_gorda.yaml. Three kinds of input:

  outcome-independent  catalog v6.1 with the D-B117 v2 segments, stations, plate traces, plate age (Seton et al. 2020),
                       ComCat moment tensors, and the Q2 (D-B115) event and unit tables with their isotherms
  Q2 code              q2_common.py and q2_analysis.py of science/q2-depth-limit, loaded from the git object store
                       by blob hash (the hashes the gate test asserts), so the isotherms drawn here are computed by the
                       same code the test uses; nothing is copied or edited
  gate outputs         tables of the Gorda depth gate test (D-B118, RULES.md section 15), read only; a table that
                       does not exist yet gives None and the panel draws a placeholder

Nothing here computes a gate statistic.
"""
from __future__ import annotations

import io
import subprocess
import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))                     # paper_style, scm_palettes, paper_v2
sys.path.insert(0, str(ROOT / "workflow/11_paper_plan"))  # pb_common (same blob as the gate test asserts)
sys.dont_write_bytecode = True

from paper_v2 import data as D  # noqa: E402

KM = 111.195
GP_MFZ = ("GP", "MFZ")


def load_config(path):
    return D.load_config(path)


# ------------------------------------------------------------------ git-object inputs
def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def read_git_csv(ref_path):
    """CSV from 'ref:path' in the shared object store (e.g. science/q2-depth-limit:data/.../units_main.csv)."""
    return pd.read_csv(io.StringIO(git("show", ref_path)))


def git_blob_hash_of(ref_path):
    return git("rev-parse", ref_path).strip()


_MODS = {}


def load_blob_module(name, blob, expect_path=None):
    """Import a module from a git blob (hash-checked); it sees pb_common of this tree (same blob as asserted)."""
    if name in _MODS:
        return _MODS[name]
    src = git("cat-file", "-p", blob)
    m = types.ModuleType(name)
    m.__file__ = str(ROOT / "workflow/11_paper_plan" / f"{name}.py")   # parent dir holds pb_common
    m.__dict__["__blob__"] = blob
    sys.modules[name] = m
    exec(compile(src, f"<git blob {blob[:10]} {name}.py>", "exec"), m.__dict__)
    _MODS[name] = m
    return m


def q2(cfg):
    """(q2_common, q2_analysis) of science/q2-depth-limit, by blob hash."""
    import pb_common as P
    hp = git("hash-object", str(ROOT / "workflow/11_paper_plan/pb_common.py")).strip()
    assert hp == cfg["pb_common_blob"], f"pb_common.py blob {hp} != {cfg['pb_common_blob']}"
    assert P.AXES == "v2", P.AXES
    Q = load_blob_module("q2_common", cfg["q2_common_blob"])
    A = load_blob_module("q2_analysis", cfg["q2_analysis_blob"])
    return Q, A


# ------------------------------------------------------------------ thermal helpers (Q2 functions, nominal parameters)
def z_iso(cfg, model, T, age1, age2=None):
    """Isotherm depth below the thermal top (km) for plate age(s) in Myr: q2_analysis.z_below_top (nominal kappa, Tm);
    with age2: the mean of the two geotherms (transform, Boettcher & Jordan 2004), as in Q2."""
    _, A = q2(cfg)
    return A.z_below_top(model, T, age1, age2)


def equiv_age(cfg, model, young, old, T=600.0):
    """Single-side age whose isotherm T lies at the depth of the mean geotherm of (young, old): Q2's equiv_age."""
    z = z_iso(cfg, model, T, young, old)
    tt = np.geomspace(0.005, 200, 4000)
    return np.interp(z, z_iso(cfg, model, T, tt), tt)


@lru_cache(maxsize=1)
def _age_grid(path):
    import xarray as xr
    ds = xr.open_dataset(path)
    sub = ds.z.sel(lon=slice(-131.0, -121.0), lat=slice(37.5, 46.5))
    return sub.lon.values.astype(float), sub.lat.values.astype(float), sub.values.astype(float)


class AgeGrid:
    """Seton et al. (2020) 1' age grid in the study box; bilinear sampling identical to q2_common.Grid."""

    def __init__(self, cfg):
        self.lon, self.lat, self.v = _age_grid(str(cfg.path("age_grid")))
        self.dlon, self.dlat = self.lon[1] - self.lon[0], self.lat[1] - self.lat[0]

    def __call__(self, lon, lat):
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        x = (lon - self.lon[0]) / self.dlon
        y = (lat - self.lat[0]) / self.dlat
        i = np.clip(np.floor(x).astype(int), 0, len(self.lon) - 2)
        j = np.clip(np.floor(y).astype(int), 0, len(self.lat) - 2)
        fx, fy = x - i, y - j
        v = self.v
        out = (v[j, i] * (1 - fx) * (1 - fy) + v[j, i + 1] * fx * (1 - fy) + v[j + 1, i] * (1 - fx) * fy
               + v[j + 1, i + 1] * fx * fy)
        bad = (x < 0) | (y < 0) | (x > len(self.lon) - 1) | (y > len(self.lat) - 1)
        return np.where(bad, np.nan, out)


@lru_cache(maxsize=1)
def _surface_mod():
    sys.path.insert(0, str(ROOT / "workflow/10_tomography"))
    import b4_surface
    return b4_surface


def surface_km(lon, lat):
    """Merged solid surface (D-B068, b4_surface.surface_m) in km, positive up: the surface the gate test uses."""
    return _surface_mod().surface_m(lon, lat) / 1000.0


# ------------------------------------------------------------------ catalog, Q2 tables
@lru_cache(maxsize=1)
def _segments(path):
    return pd.read_parquet(path)


def events_abc(cfg):
    """Tier A-C earthquakes with their v2 segment (flagged events and the review P1 set left out): the paper set."""
    c = _segments(str(cfg.path("events_segments")))
    return c[c.is_eq & c.abc & ~c.review_P1].copy()


@lru_cache(maxsize=1)
def _q2_events(path):
    return pd.read_parquet(path)


def events_E(cfg):
    """Q2 depth-reliable set E (tiers A-B, depth_quality ok, sig_z <= 3 km, flags clear) with Q2's per-event
    predictors: plate age, transform side ages, isotherm depths bsl (HSC_800_seg, GDH1_800_seg, ...)."""
    return _q2_events(str(cfg.path("q2_events"))).copy()


def q2_table(cfg, name):
    return read_git_csv(f"{cfg['q2_ref']}:data/paper_plan/q2_depth_limit/{name}.csv")


def plate_axes(cfg):
    return pd.read_csv(cfg.path("plate_axes"))


def mfz_trace(cfg):
    """The Mendocino transform trace of plate boundaries v2 (OTF sections MFZ*, west to east, step-overs included as
    drawn), as (N, 2) lon/lat."""
    a = plate_axes(cfg)
    m = a[(a.kind == "OTF") & a.section.astype(str).str.startswith("MFZ")]
    xy = m[["lon", "lat"]].to_numpy(float)
    return xy[np.argsort(xy[:, 0])]


def stations(cfg):
    return D.stations(cfg)


def moment_tensors(cfg):
    m = pd.read_csv(cfg.path("focal"))
    m["time"] = pd.to_datetime(m.time, utc=True, format="ISO8601")
    m["Mw"] = m.mag
    return m


def mainshocks(cfg):
    p = cfg.opt("mainshocks")
    if p is None:
        return None
    m = pd.read_csv(p)
    m["time"] = pd.to_datetime(m.time, utc=True, format="ISO8601")
    return m


# ------------------------------------------------------------------ gate outputs (read only; never recomputed)
class Gate:
    """Gorda depth gate (D-B118) outputs. table(name) -> DataFrame or None; status() -> dict for the review page."""

    TABLES = ["checks", "false_match", "spikes", "pairs_summary", "offsets", "offsets_K10000", "calibration_blanco",
              "decisive_runs", "decisive_runs_K10000", "controls", "mt_offsets", "mt_steps", "secondary", "verdict"]

    def __init__(self, cfg):
        self.tab = Path(cfg["gate_tables"])
        self.big = Path(cfg["gate_big"])
        self.rules = self.tab / "RULES.md"
        self.branch = cfg.get("gate_branch", "science/ngeo-gorda-depths")
        self.repo_path = cfg.get("gate_repo_path", "data/paper_plan/ngeo_gates/gorda_depths")

    def path(self, name):
        return self.tab / f"{name}.csv"

    def table(self, name):
        p = self.path(name)
        if not p.exists():
            return None
        try:
            return pd.read_csv(p)
        except Exception:  # noqa: BLE001
            return None

    def big_parquet(self, name):
        p = self.big / f"{name}.parquet"
        return pd.read_parquet(p) if p.exists() else None

    def big_npz(self, name):
        p = self.big / f"{name}.npz"
        return np.load(p) if p.exists() else None

    def committed(self, name):
        """True when <name>.csv is committed on the gate branch with the same content as the file read here."""
        p = self.path(name)
        if not p.exists():
            return False
        try:
            want = git("rev-parse", f"{self.branch}:{self.repo_path}/{name}.csv").strip()
            have = git("hash-object", str(p)).strip()
            return want == have
        except subprocess.CalledProcessError:
            return False

    @property
    def final(self):
        """The verdict is final when verdict.csv exists AND is committed on the gate branch with this content (a
        written but uncommitted verdict can still change, e.g. after the 10,000-draw precision reruns)."""
        return self.committed("verdict")

    def flagged_10000(self):
        """Runs whose 10,000-draw precision rerun decides (verdict.csv 'flagged_10000', RULES 14)."""
        v = self.verdict_rows()
        if v is None or "flagged_10000" not in v.columns:
            return []
        out = []
        for x in v.flagged_10000.dropna().astype(str):
            out += [t.strip() for t in x.split(",") if t.strip()]
        return out

    def decisive(self):
        """decisive_runs.csv with the rows of the flagged runs replaced by decisive_runs_K10000.csv (the rerun decides,
        RULES 14); attribute .attrs['k10000'] lists the replaced runs."""
        d = self.table("decisive_runs")
        k = self.table("decisive_runs_K10000")
        fl = self.flagged_10000()
        if d is None or k is None or not fl:
            if d is not None:
                d.attrs["k10000"] = []
            return d
        d = pd.concat([d[~d.run.isin(fl)], k[k.run.isin(fl)]], ignore_index=True)
        d.attrs["k10000"] = fl
        return d

    def offsets(self):
        """offsets_K10000.csv (10,000 offset draws; decides for the flagged runs) when written, else offsets.csv."""
        k = self.table("offsets_K10000")
        if k is not None and self.flagged_10000():
            k.attrs["k10000"] = True
            return k
        t = self.table("offsets")
        if t is not None:
            t.attrs["k10000"] = False
        return t

    def verdict_rows(self):
        v = self.table("verdict")
        return None if v is None or not len(v) else v

    def status(self):
        out = {}
        for n in self.TABLES:
            p = self.path(n)
            out[n] = ((pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC").tz_convert("US/Pacific")
                       .strftime("%Y-%m-%d %H:%M %Z")) + (" committed" if self.committed(n) else " uncommitted")
                      if p.exists() else None)
        return out

    def verdict(self):
        """verdict.csv as {key: value} when it has key/value columns, else the first row as a dict; None if absent."""
        v = self.table("verdict")
        if v is None or not len(v):
            return None
        cols = [c.lower() for c in v.columns]
        if {"item", "value"} <= set(cols) or {"key", "value"} <= set(cols):
            k = v.columns[cols.index("item" if "item" in cols else "key")]
            return dict(zip(v[k].astype(str), v[v.columns[cols.index("value")]].astype(str)))
        return {str(c): str(x) for c, x in v.iloc[0].items()}


def pick(df, *names):
    """First column of df whose lower-case name is in names (None if none)."""
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


# ------------------------------------------------------------------ geometry
def local_xy(lon, lat, lon0, lat0):
    return ((np.asarray(lon, float) - lon0) * KM * np.cos(np.radians(lat0)), (np.asarray(lat, float) - lat0) * KM)


class Line:
    """Straight section A-B on a local flat projection: along (km from A), normal (km, + to the left of A->B)."""

    def __init__(self, a, b):
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.lon0, self.lat0 = 0.5 * (self.a + self.b)
        ax, ay = local_xy(self.a[0], self.a[1], self.lon0, self.lat0)
        bx, by = local_xy(self.b[0], self.b[1], self.lon0, self.lat0)
        self.o = np.array([ax, ay])
        d = np.array([bx - ax, by - ay])
        self.L = float(np.hypot(*d))
        self.u = d / self.L
        self.n = np.array([-self.u[1], self.u[0]])

    def coords(self, lon, lat):
        x, y = local_xy(lon, lat, self.lon0, self.lat0)
        px, py = x - self.o[0], y - self.o[1]
        return px * self.u[0] + py * self.u[1], px * self.n[0] + py * self.n[1]

    def points(self, s):
        s = np.asarray(s, float)
        x = self.o[0] + s * self.u[0]
        y = self.o[1] + s * self.u[1]
        return self.lon0 + x / (KM * np.cos(np.radians(self.lat0))), self.lat0 + y / KM

    @property
    def azimuth(self):
        return float(np.degrees(np.arctan2(self.u[0], self.u[1])) % 360)


class Polyline:
    """Section along a polyline (e.g. the MFZ trace): along (km from its first point), normal (km, + left)."""

    def __init__(self, xy, step_km=0.5):
        xy = np.asarray(xy, float)
        self.lon0, self.lat0 = xy[:, 0].mean(), xy[:, 1].mean()
        x, y = local_xy(xy[:, 0], xy[:, 1], self.lon0, self.lat0)
        s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        q = np.arange(0, s[-1] + 1e-9, step_km)
        self.x, self.y, self.s = np.interp(q, s, x), np.interp(q, s, y), q
        dx, dy = np.gradient(self.x), np.gradient(self.y)
        nn = np.hypot(dx, dy)
        self.dx, self.dy = dx / nn, dy / nn
        from scipy.spatial import cKDTree
        self.tree = cKDTree(np.c_[self.x, self.y])
        self.L = float(q[-1])

    def coords(self, lon, lat):
        px, py = local_xy(lon, lat, self.lon0, self.lat0)
        _, i = self.tree.query(np.c_[np.ravel(px), np.ravel(py)])
        vx, vy = np.ravel(px) - self.x[i], np.ravel(py) - self.y[i]
        along = self.s[i] + vx * self.dx[i] + vy * self.dy[i]
        normal = -vx * self.dy[i] + vy * self.dx[i]
        return along, normal

    def points(self, s):
        s = np.asarray(s, float)
        x, y = np.interp(s, self.s, self.x), np.interp(s, self.s, self.y)
        return self.lon0 + x / (KM * np.cos(np.radians(self.lat0))), self.lat0 + y / KM

    def normal_az(self, s):
        """Azimuth (deg) of the + normal at along-distance s."""
        dx, dy = np.interp(s, self.s, self.dx), np.interp(s, self.s, self.dy)
        return np.degrees(np.arctan2(-dy, dx)) % 360


# ------------------------------------------------------------------ moment-tensor axes
def mt_axes(mrr, mtt, mpp, mrt, mrp, mtp):
    """P, T, B axes (trend, plunge in degrees) of a moment tensor in USE (r, t, p) = (up, south, east) components."""
    M = np.array([[mrr, mrt, mrp], [mrt, mtt, mtp], [mrp, mtp, mpp]], float)
    w, v = np.linalg.eigh(M)
    out = {}
    for name, k in (("P", 0), ("B", 1), ("T", 2)):
        up, south, east = v[:, k]
        n, e, d = -south, east, -up
        if d < 0:
            n, e, d = -n, -e, -d
        trend = np.degrees(np.arctan2(e, n)) % 360
        plunge = np.degrees(np.arcsin(np.clip(d / np.linalg.norm([n, e, d]), -1, 1)))
        out[name] = (float(trend), float(plunge))
    return out


def faulting_style(p_pl, t_pl, b_pl):
    """Frohlich (1992) ternary class from axis plunges: thrust (T >= 50), normal (P >= 60), strike-slip (B >= 60),
    else odd."""
    if t_pl >= 50:
        return "thrust"
    if p_pl >= 60:
        return "normal"
    if b_pl >= 60:
        return "strike-slip"
    return "oblique"


def segments_epicentre(lon, lat):
    """Segment of an epicentre with the adopted v2 rule (pb_common.assign_segments, regions of a2_parse_hyp), depth
    unknown: as the gate inventory does for independent catalogs (GP, MFZ, GR, MTJ and BL do not depend on depth)."""
    import pb_common as P
    sys.path.insert(0, str(ROOT / "workflow/08_relocation"))
    import a2_parse_hyp as A2
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    reg = np.array([A2.region(a, b) for a, b in zip(lat, lon)], dtype=object)
    df = pd.DataFrame({"lon": lon, "lat": lat, "depth": np.nan, "region": reg})
    return P.assign_segments(df).seg.values


# ------------------------------------------------------------------ isotherm per event and isotherm uncertainty bands
def z_iso_events(cfg, lon, lat, srf_km, kind, model="HSC", T=800.0):
    """Isotherm depth below sea level (km) at each epicentre, Q2's iso_event rule for the oceanic and transform thermal
    types: oceanic = one-sided geotherm at the local age; transform = mean of the two geotherms 20 km either side of
    the trace (q2_common.transform_side_ages). srf_km: solid-surface elevation at the epicentre (km, positive up)."""
    Q, A = q2(cfg)
    lon, lat, srf = (np.asarray(v, float) for v in (lon, lat, srf_km))
    out = np.full(len(lon), np.nan)
    if kind == "oceanic":
        age = AgeGrid(cfg)(lon, lat)
        ok = np.isfinite(age)
        out[ok] = A.z_below_top(model, T, age[ok]) - srf[ok]
    else:
        import pb_common as P
        pts, _, _ = P.pb2002()
        y, o, _, _, _ = Q.transform_side_ages(Q.Grid(Q.AGE_GRID), pts["OTF"], lon, lat)
        ok = np.isfinite(y) & np.isfinite(o)
        out[ok] = A.z_below_top(model, T, y[ok], o[ok]) - srf[ok]
    return out


def iso_band(cfg, model, T, age1, age2=None, K=500, seed=20261130, q=(2.5, 97.5)):
    """2.5-97.5 % of the isotherm depth below the thermal top over the Q2 thermal draws (kappa x U(0.8, 1.2), mantle
    temperature U(Tm_lo, Tm_hi), age x exp(0.15 N(0, 1)); q2_analysis.run_config): arrays (lo, hi) like age1."""
    Q, A = q2(cfg)
    p = Q.THERMAL[model]
    rng = np.random.default_rng(seed)
    kf = rng.uniform(0.8, 1.2, K)
    Tm = rng.uniform(p["Tm_lo"], p["Tm_hi"], K)
    af = np.exp(0.15 * rng.standard_normal(K))
    a1 = np.atleast_1d(np.asarray(age1, float))
    a2 = None if age2 is None else np.atleast_1d(np.asarray(age2, float))
    Z = np.full((K, len(a1)), np.nan)
    ok = np.isfinite(a1) & (np.ones_like(a1, bool) if a2 is None else np.isfinite(a2))
    for k in range(K):
        Z[k, ok] = A.z_below_top(model, T, a1[ok], None if a2 is None else a2[ok], kf[k], Tm[k], af[k])
    return np.nanpercentile(Z, q[0], axis=0), np.nanpercentile(Z, q[1], axis=0)


# ------------------------------------------------------------------ the gate verdict in plain words
OUTCOME_WORDS = {"BELOW": "below", "WITHIN": "within", "MARGINAL": "marginal", "INCONCLUSIVE": "inconclusive",
                 "NOT COMPUTABLE": "not computable", "ABOVE": "above"}


def verdict_words(gate):
    """{'GP': 'below', 'MFZ': 'marginal', 'overall': ..., 'final': bool} from verdict.csv (None values if absent)."""
    out = {"GP": None, "MFZ": None, "overall": None, "final": bool(gate.final)}
    v = gate.verdict_rows()
    if v is None or not {"level", "seg", "outcome"} <= set(v.columns):
        return out
    for _, r in v.iterrows():
        w = OUTCOME_WORDS.get(str(r.outcome).upper(), str(r.outcome).lower())
        if r.level == "segment" and r.seg in ("GP", "MFZ"):
            out[r.seg] = w
        elif r.level == "overall":
            out["overall"] = w
    return out
