"""Blanco bends gate (D-B118): shared constants, geometry, class maps, event sets and the circular-shift null.

Everything here follows data/paper_plan/ngeo_gates/blanco_bends/RULES.md (sections 4-9). The class maps depend only
on bathymetry, the v2 trace, MAPRIDGES strands and published longitudes; they never read seismicity labels.
`event_window(labels=False)` reads no cls, family or type column; `labels=True` is used only after the RULES commit
(and, for the real cls column, only after the power commit, RULES section 13).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import pbv2_common as C  # noqa: E402
import pb_common as P  # noqa: E402

WD1 = Path("/wd1/mdenolle_data")
BIG = WD1 / "paper_plan/ngeo_gates/blanco_bends"
OUT = ROOT / "data/paper_plan/ngeo_gates/blanco_bends"
GEOM = OUT / "prereg_geometry"
SEED = 20261130
B = C.SECTIONS["BL"]
L = 351.64                      # km, s of the Cleft corner on the v2 trace
BIN = 5.0
BUF = 2.5                       # zone buffer (km)
D_AXIS = 15.0                   # across-strike window (km, distance to the v2 trace)
NMIN = 30                       # eligibility, primary and same-event-set controls
NMIN_SUB = 15                   # eligibility, subset controls (RULES 9)
MC_U = 2.15
T_OBS = ("2012-09-01", "2015-10-01")     # primary window [start, end): both OBS deployments
T_X9 = ("2012-09-01", "2013-11-01")
T_Z5 = ("2013-11-01", "2015-10-01")
AXES = ROOT / "data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv"
CATS = {"v61": dict(csv=WD1 / "catalog_v6/v6.1/cascadia_catalog_v6.1.csv",
                    clu=WD1 / "catalog_v6/v6.1_analysis/clusters", mcmap=WD1 / "magnitude_converged/mc_maps_v61"),
        "v60": dict(csv=WD1 / "catalog_v6/v6.0/cascadia_catalog_v6.0.csv",
                    clu=WD1 / "catalog_v6/v6.0_analysis/clusters", mcmap=WD1 / "magnitude_converged/mc_maps_v60")}
Q1NUL = WD1 / "paper_plan/q1_slip_style/nulls"
VARIANTS = ["d3", "d3q", "df1.3", "df2.0", "df_est", "eta0_shuf5", "mc+0.3", "mc_best", "mc_year", "noM_floor",
            "storedM", "tierABC"]

# basin extents (GMRT half relief, RULES 4.3) and MAPRIDGES right-step gaps (RULES 4.2)
_E = pd.read_csv(GEOM / "basin_extents.csv").set_index("basin")
EXTENT = {k: (float(_E.loc[k, "s_lo"]), float(_E.loc[k, "s_hi"])) for k in _E.index}
GAPS = {"ED": (78.592, 89.773), "CAS": (185.500, 193.744), "SUR": (226.511, 228.923), "EBD": (275.466, 284.326)}
# B&N 2008 longitudes (RULES 4.3, published-extent variant V4): GD basin from the Gorda Ridge intersection (126.6 W)
# to 127.2 W (section 3.5.1); Cascadia-Surveyor normal-faulting segment 128.5-129.2 W (section 3.5.3)
PUB_LON = {"GD": (-126.6, -127.2), "CASSUR": (-128.5, -129.2)}


def md5(path, n=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def tobool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().eq("true")


# ------------------------------------------------------------------ geometry
def trace():
    ax = pd.read_csv(AXES)
    bl = ax[ax.section.str.startswith("BL")]
    return np.vstack([P._densify(g[["lon", "lat"]].values) for _, g in bl.groupby("section", sort=False)])


def trace_su():
    ax = pd.read_csv(AXES)
    t = ax[ax.section.str.startswith("BL") & ~ax.section.str.contains("step")].copy()
    t["s"], t["u"] = B.su(t.lon.values, t.lat.values)
    return t.sort_values("s")


def lon_to_s(lon: float) -> float:
    """s of the point where the v2 trace (non-step sections, ordered by s) crosses a given longitude.

    Explicit crossing search (verification stage, Mon Nov 30 2026, post-hoc implementation fix; RULES 17 item 7): the
    trace is not strictly monotonic in longitude (longitude increases with s at 3 section junctions, by up to
    0.07 deg), so np.interp on it was fragile. Raises if the longitude is crossed more than once or not at all. Returns
    the same s as the former np.interp at every longitude used in this gate (checked to 1e-9 km)."""
    t = trace_su()
    x, s = t.lon.values.astype(float), t.s.values.astype(float)
    a, b = x[:-1] - lon, x[1:] - lon
    hits = [s[i] + (s[i + 1] - s[i]) * a[i] / (a[i] - b[i]) for i in np.where(a * b < 0)[0]]
    hits += list(s[x == lon])
    hits = np.unique(np.round(hits, 9))
    if len(hits) != 1:
        raise ValueError(f"lon_to_s: longitude {lon} crosses the v2 Blanco trace {len(hits)} times: {hits}")
    return float(hits[0])


def edges(w: float = BIN) -> np.ndarray:
    return np.r_[np.arange(0, 350, w), L]        # last bin absorbs the remainder (5 km: 345-351.64)


def centres(w: float = BIN) -> np.ndarray:
    e = edges(w)
    return (e[:-1] + e[1:]) / 2


def bin_of(s, w: float = BIN) -> np.ndarray:
    e = edges(w)
    return np.clip(np.searchsorted(e, np.asarray(s), side="right") - 1, 0, len(e) - 2)


# ------------------------------------------------------------------ class maps (RULES 4.4)
def zones(name: str = "primary", base: str = "primary") -> dict:
    """zone -> (lo, hi, label) with lo/hi already buffered; label R (releasing) or X (excluded). Unlisted = N.
    base = "primary" (option (a): EBD = X) or "ebdR" (option (b) base map: EBD = R in every derived map)."""
    buf = {"buffer0": 0.0, "buffer5": 5.0}.get(name, BUF)
    ebd = "R" if base == "ebdR" else "X"
    ext = dict(EXTENT)
    if name == "steplim":
        for k in ("CAS", "SUR", "EBD"):
            g0, g1 = GAPS[k]
            ext[k] = (max(ext[k][0], g0 - 5), min(ext[k][1], g1 + 5))
    z = lambda k, lab: (ext[k][0] - buf, ext[k][1] + buf, lab)  # noqa: E731
    if name in ("primary", "buffer0", "buffer5", "steplim", "edgex"):
        return {"GD": z("GD", "R"), "CAS": z("CAS", "R"), "SUR": z("SUR", "R"), "EBD": z("EBD", ebd)}
    if name == "ebdR":                                   # draft primary (option b's base map)
        return {"GD": z("GD", "R"), "CAS": z("CAS", "R"), "SUR": z("SUR", "R"), "EBD": z("EBD", "R")}
    if name == "ebdN":                                   # V1
        return {"GD": z("GD", "R"), "CAS": z("CAS", "R"), "SUR": z("SUR", "R")}
    if name == "V2":                                     # all five named depressions
        return {k: z(k, "R") for k in ("GD", "CAS", "SUR", "EBD", "WBD")}
    if name == "V3":                                     # MAPRIDGES right-step gaps +- 5 km, no basin rule
        return {k: (a - 5, b + 5, "R") for k, (a, b) in GAPS.items()}
    if name == "V4":                                     # published longitudes (B&N 2008), EBD excluded
        gd = sorted(lon_to_s(x) for x in PUB_LON["GD"])
        cs = sorted(lon_to_s(x) for x in PUB_LON["CASSUR"])
        return {"GD": (gd[0], gd[1], "R"), "CASSUR": (cs[0], cs[1], "R"), "EBD": z("EBD", "X")}
    if name.startswith("lozo_"):                         # leave one zone out: that zone -> X
        d = zones("primary", base)
        k = name[5:]
        d[k] = (d[k][0], d[k][1], "X")
        return d
    if name == "surebd":                                 # R8 wording rule: SUR + EBD vs N
        return {"GD": z("GD", "X"), "CAS": z("CAS", "X"), "SUR": z("SUR", "R"), "EBD": z("EBD", "R")}
    raise KeyError(name)


def class_vector(name: str = "primary", w: float = BIN, base: str = "primary") -> np.ndarray:
    """Per-bin label R / N / X (X = excluded from both classes; '-' = bin dropped, edge exclusion)."""
    c = centres(w)
    lab = np.array(["N"] * len(c), dtype=object)
    zs = zones(name, base)
    for k, (lo, hi, l_) in zs.items():
        m = (c >= lo) & (c <= hi) & (lab == "N")
        lab[m] = l_
    if name == "edgex":                                  # drop bins with centre within 5 km of any zone edge
        for k, (lo, hi, l_) in zs.items():
            lab[(np.abs(c - lo) < 5.0) | (np.abs(c - hi) < 5.0)] = "-"
    return lab


def class_vector_ctl(name: str, w: float = BIN, base: str = "primary") -> np.ndarray:
    """Class vector of a control map: the maps of zones() plus 'nortis' (primary without the bins whose centre lies
    within 10 km of either ridge-transform intersection)."""
    if name == "nortis":
        lab = class_vector("primary", w, base)
        c = centres(w)
        lab[(c < 10.0) | (c > L - 10.0)] = "-"
        return lab
    return class_vector(name, w, base)


def zone_of_bin(name: str = "primary", w: float = BIN) -> np.ndarray:
    c = centres(w)
    out = np.array([""] * len(c), dtype=object)
    for k, (lo, hi, _) in zones(name).items():
        out[(c >= lo) & (c <= hi) & (out == "")] = k
    return out


# ------------------------------------------------------------------ circular-shift null (RULES 6)
def configurations(lab: np.ndarray) -> list[np.ndarray]:
    """The circular shifts of the class vector and of its reversal (2 x n configurations, observed first)."""
    n = len(lab)
    r = lab[::-1]
    return [np.roll(lab, k) for k in range(n)] + [np.roll(r, k) for k in range(n)]


def delta(m1: np.ndarray, elig: np.ndarray, lab: np.ndarray):
    """Equal-weight mean over eligible R bins minus over eligible N bins; also the eligible counts."""
    r, n = elig & (lab == "R"), elig & (lab == "N")
    if r.sum() == 0 or n.sum() == 0:
        return np.nan, int(r.sum()), int(n.sum())
    return float(np.nanmean(m1[r]) - np.nanmean(m1[n])), int(r.sum()), int(n.sum())


def shift_null(m1, elig, lab, min_r, min_n):
    """Delta for each valid configuration (observed = index 0 of the returned list when valid) and p values."""
    out = []
    for k, cfg in enumerate(configurations(lab)):
        d, nr, nn = delta(m1, elig, cfg)
        out.append((k, d, nr, nn, nr >= min_r and nn >= min_n))
    T = pd.DataFrame(out, columns=["config", "delta", "n_R", "n_N", "valid"])
    v = T[T.valid & T.delta.notna()]
    d0 = T.delta.iloc[0]
    p_hi = float((v.delta >= d0 - 1e-12).mean()) if len(v) else np.nan
    p_lo = float((v.delta <= d0 + 1e-12).mean()) if len(v) else np.nan
    return T, dict(delta=d0, n_valid=len(v), p_one=p_hi, p_lower=p_lo,
                   p_two=min(1.0, 2 * min(p_hi, p_lo)) if len(v) else np.nan)


def overlap_frac(lab: np.ndarray) -> np.ndarray:
    """Per configuration: share of the observed R bins that stay R (for the null sensitivity, RULES 6)."""
    r0 = lab == "R"
    return np.array([(cfg[r0] == "R").mean() for cfg in configurations(lab)])


# ------------------------------------------------------------------ events
CAT_COLS = ["ID", "time", "lat", "lon", "depth", "loc_source", "tier", "region", "h_max", "depth_quality", "event_flag",
            "floor_limited", "far_only", "deep_pass", "surface_km", "M", "review_problems"]


def load_catalog(tag="v61") -> pd.DataFrame:
    c = pd.read_csv(CATS[tag]["csv"], usecols=lambda x: x in CAT_COLS, low_memory=False)
    c = c[c.loc_source.ne("none")].copy()
    for f in ("floor_limited", "far_only", "deep_pass"):
        c[f] = tobool(c[f])
    c["t"] = pd.to_datetime(c.time, utc=True, format="ISO8601")
    c["is_eq"] = c.event_flag.isna()
    c["abc"] = c.tier.isin(["A", "B", "C"])
    c["review_P1"] = c.review_problems.fillna("").str.contains("P1")
    c["depth_good"] = c.abc & c.depth_quality.eq("ok") & ~c.floor_limited & ~c.far_only & ~c.deep_pass
    near = (c.lon > -131.5) & (c.lon < -125.8) & (c.lat > 42.2) & (c.lat < 45.2)
    c = c[near].copy()
    c["s"], c["u"] = B.su(c.lon.values, c.lat.values)
    c["d_bl"] = P.dist_to_trace(c.lon.values, c.lat.values, trace())
    c["inside"] = (c.s >= 0) & (c.s <= L)
    c["bin"] = bin_of(c.s.values)
    c["bin10"] = bin_of(c.s.values, 10.0)
    return c.reset_index(drop=True)


def mc_map_values(lon, lat, tag="v61"):
    g = pd.read_csv(CATS[tag]["mcmap"] / "mc_grid.csv")
    g = g[np.isfinite(g.mc_best)]
    key = lambda lo, la: np.round(np.asarray(lo) * 10).astype(int) * 100000 + np.round(np.asarray(la) * 10).astype(int)  # noqa: E731
    s = pd.Series(g.mc_best.values, index=key(g.lon.values, g.lat.values))
    s = s[~s.index.duplicated()]
    return pd.Series(key(lon, lat)).map(s).values


def zbz_table(tag="v61", variant=None, labels=False) -> pd.DataFrame:
    """Clustering events. labels=False: ID, in_analysis. labels="struct": also family_id, linked, M_zbz, parent_id,
    zbz_region (no cls, no family_type). labels=True: also cls and family_type (real labels; analysis stage only)."""
    if variant == "mcu":
        f = Q1NUL / "recluster_mcu/events.csv.gz"
    elif variant:
        f = CATS[tag]["clu"] / "variants" / f"events_{variant}.csv.gz"
    else:
        f = CATS[tag]["clu"] / f"events_zbz_{tag}.csv.gz"
    keep = ["event_id", "in_analysis"]
    if labels:
        keep += ["family_id", "linked", "M", "parent_id", "region"]
    if labels is True:
        keep += ["family_type", "cls"]
    z = pd.read_csv(f, usecols=lambda x: x in keep, low_memory=False)
    z = z.rename(columns={"event_id": "ID", "M": "M_zbz", "region": "zbz_region"})
    z["in_analysis"] = tobool(z.in_analysis)
    if labels:
        z["linked"] = tobool(z.linked)
    if labels is True:
        z["family_type"] = z.family_type.fillna("")
        if "cls" not in z.columns:
            z["cls"] = np.where(z.family_id > 0, z.family_type, np.where(z.linked, "linked_to_single", "background"))
        z["cls"] = z.cls.fillna("background")
    return z


def event_window(tag="v61", variant=None, labels=False, cat=None) -> pd.DataFrame:
    """Events of the Blanco window with the Q1 event-set flag (E0 = event_set & d_bl <= 15 & 0 <= s <= L) and the
    primary flag (E0 and the OBS window). One row per located catalog event near the Blanco."""
    c = load_catalog(tag) if cat is None else cat.copy()
    z = zbz_table(tag, variant, labels)
    e = c.merge(z, on="ID", how="left", validate="1:1")
    e["in_analysis"] = e.in_analysis.fillna(False).astype(bool)
    e["event_set"] = e.is_eq & e.abc & ~e.review_P1 & e.in_analysis
    e["E0"] = e.event_set & (e.d_bl <= D_AXIS) & e.inside
    t0, t1 = (pd.Timestamp(x, tz="UTC") for x in T_OBS)
    e["obs"] = (e.t >= t0) & (e.t < t1)
    e["primary"] = e.E0 & e.obs
    if labels:
        e["family_id"] = e.family_id.fillna(-1).astype(int)
        e["linked"] = e.linked.fillna(False).astype(bool)
    if labels is True:
        e["cls"] = e.cls.fillna("background")
    return e


# ------------------------------------------------------------------ controls (RULES 9): id, label, class map, event
# filter, label source, bin width (km), eligibility (events per bin), validity (min eligible R, min eligible N bins)
NECESSARY = [
    ("N1", "X9 window only (2012-09-01 to 2013-10-31)", "primary", "x9", "main", 5.0, NMIN_SUB, 5, 15),
    ("N2", "uniform-Mc reclustering (Mc 2.15 everywhere)", "primary", "mcu", "mcu", 5.0, NMIN_SUB, 5, 15),
    ("N3", "leave out zone GD", "lozo_GD", "primary", "main", 5.0, NMIN, 2, 20),
    ("N4", "leave out zone CAS", "lozo_CAS", "primary", "main", 5.0, NMIN, 2, 20),
    ("N5", "leave out zone SUR", "lozo_SUR", "primary", "main", 5.0, NMIN, 2, 20),
    ("N11", "step-limited zones", "steplim", "primary", "main", 5.0, NMIN, 5, 20),
    ("N12", "edge-bin exclusion (centres within 5 km of a zone edge dropped)", "edgex", "primary", "main", 5.0, NMIN,
     2, 15),
]
# N6-N10: leave-one-family-out for the 5 largest families (primary set members), eligibility fixed from the primary
COUNTED = [
    ("C1", "uniform Mc count (M >= 2.15)", "primary", "mu", "main", 5.0, NMIN_SUB, 5, 15),
    ("C2", "local Mc (M >= mc_best of the 0.1 degree node)", "primary", "mcl", "main", 5.0, NMIN_SUB, 5, 15),
    ("C3", "Z5 window only (2013-11-01 to 2015-09-30)", "primary", "z5", "main", 5.0, NMIN_SUB, 5, 15),
    ("C4", "all years 2010-2016", "primary", "all", "main", 5.0, NMIN, 5, 15),
] + [(f"C{5 + i}", f"clustering variant {v}", "primary", "primary", f"var_{v}", 5.0, NMIN_SUB, 5, 15)
     for i, v in enumerate(VARIANTS)] + [
    ("C17", "10 km bins", "primary", "primary", "main", 10.0, NMIN, 3, 10),
    ("C18", "zone buffer 0 km", "buffer0", "primary", "main", 5.0, NMIN, 5, 15),
    ("C19", "zone buffer 5 km", "buffer5", "primary", "main", 5.0, NMIN, 5, 15),
    ("C20", "eligibility N >= 50", "primary", "primary", "main", 5.0, 50, 5, 15),
    ("C21", "event-pooled Delta (all R events vs all N events of eligible bins)", "primary", "primary", "main", 5.0,
     NMIN, 5, 15),
    ("C22", "across-strike window 7.5 km", "primary", "d75", "main", 5.0, NMIN_SUB, 5, 15),
    ("C23", "ridge-transform intersections removed (bins within 10 km of either end)", "nortis", "primary", "main",
     5.0, NMIN, 5, 15),
    ("C24", "catalog v6.0 with its own clustering", "primary", "primary", "v60", 5.0, NMIN, 5, 15),
    ("C25", "h_max <= 2 km (location tier control)", "primary", "hmax2", "main", 5.0, NMIN_SUB, 5, 15),
]


def event_filter(e: pd.DataFrame, key: str) -> pd.Series:
    if key in ("primary", "mcu"):
        return e.primary
    if key == "x9":
        return e.E0 & in_window(e, T_X9)
    if key == "z5":
        return e.E0 & in_window(e, T_Z5)
    if key == "all":
        return e.E0
    if key == "mu":
        return e.primary & (e.M >= MC_U - 1e-9)
    if key == "mcl":
        return e.primary & (e.M >= e.mc_map - 1e-9)
    if key == "d75":
        return e.primary & (e.d_bl <= 7.5)
    if key == "hmax2":
        return e.primary & (e.h_max <= 2.0)
    raise KeyError(key)


def in_window(e, w):
    t0, t1 = (pd.Timestamp(x, tz="UTC") for x in w)
    return (e.t >= t0) & (e.t < t1)
