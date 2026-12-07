#!/usr/bin/env python
"""Validation gates for earthquake catalogs and velocity models (skill catalog-validate).

Each command prints one JSON object: {"checks": [...], "summary": {...}, "verdict": ...}. Exit code 0: ran
and passed or warned; 2: a check failed; 1: could not run. A check that cannot run reports `error`, never
`pass`. Thresholds marked (proposed) are this skill's defaults, not PI decisions; record any override in
gates.yaml with a reason.

Commands
  physical-deep  lower-side physical bounds per unit: D90 below the solid surface, and the share of events
                 below a limit surface such as an isotherm or a published seismogenic limit     (gate B1)
  floor-share    share of events pinned at the solid surface (a locator topography floor)       (gate B1)
  ttgrid-scan    negative or non-finite nodes in travel-time grids (NonLinLoc .hdr/.buf, NetCDF, .npy)
                                                                                                (gate B1)
  model-sanity   model nodes under the events: Vp/Vs bounds, mantle-like Vp just below the solid surface,
                 nodes sitting at a code's hard bound                                           (gates B1, C3)
  model-columns  model columns at named sites against published local columns: vertical P and S times from
                 the seafloor to 10 km below it, first depth of Vp 7.5 km/s, Vp at 10 km and 0.5 km below the
                 seafloor; several sampling variants; STOP rules S2-S3                         (gate M1)
  fwdcheck       production forward times against exact 1D or independent-code times, by phase and
                 distance, raw (no station corrections)                                         (gate B2)
  origin         per-event median residual in the run's own model: origin times that need a refit (gate B3)
  stability      two-sided start test or nearest-station jackknife: depths held by the start or by one
                 station                                                                        (gate B4)
  sp-depth       depth from S-P at the nearest picked station in a published local 1D model; a model-light
                 reference for the scorecard                                                    (gate B5c)
  scorecard      fixed events through every chain step against fixed references, by region and stratum;
                 absolute bands, chain regression, network-1D baseline, reference coverage     (gates B5, B6)
  collect        merge every saved check output (this script, `seismo`, `seismo battery`) into
                 outputs/acceptance.csv and one verdict per gate and per product use          (gate B8)
  selftest       planted-truth tests of every command

Run inside the plugin environment (PYTHONPATH must reach <plugin>/lib; pixi sets it):
  VG="pixi run --quiet --manifest-path <plugin>/pixi.toml python <plugin>/skills/catalog-validate/scripts/validate_gates.py"
  $VG scorecard --steps steps.csv --refs refs.csv --out-dir outputs/
  $VG selftest --keep /tmp/vg_examples      # also writes example input files of every format
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

_LIB = Path(__file__).resolve().parents[3] / "lib"
if _LIB.is_dir() and str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

from seismo_agents._common import CheckResult, summarize, verdict  # noqa: E402
from seismo_agents.depth import (attach_details, datum_of, load_grid2d, read_table,  # noqa: E402
                                 sample_bilinear, surface_elevation, to_jsonable)

EXIT_OK, EXIT_ERROR, EXIT_FAIL = 0, 1, 2
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
BAND_ORDER = {"pass": 0, "insufficient": 1, "marginal": 2, "fail": 3}


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def emit(results: list[CheckResult], extra: dict | None = None, do_exit: bool = True) -> int:
    payload = {"checks": [], "summary": summarize(results), "verdict": verdict(results)}
    for r in results:
        d = r.to_dict()
        if getattr(r, "details", None) is not None:
            d["details"] = r.details  # type: ignore[attr-defined]
        payload["checks"].append(d)
    if extra:
        payload.update(extra)
    print(json.dumps(to_jsonable(payload), indent=2))
    code = EXIT_ERROR if any(r.status == "error" for r in results) else (
        EXIT_FAIL if any(r.status == "fail" for r in results) else EXIT_OK)
    if do_exit:
        sys.exit(code)
    return code


def band(value: float, pass_max: float, hard_max: float) -> str:
    """pass if value <= pass_max, marginal if <= hard_max, else fail (value already oriented)."""
    if value is None or not np.isfinite(value):
        return "insufficient"
    if value <= pass_max:
        return "pass"
    if value <= hard_max:
        return "marginal"
    return "fail"


def status_from_bands(bands) -> str:
    bands = list(bands)
    if any(b == "fail" for b in bands):
        return "fail"
    if any(b in ("marginal", "insufficient", "no_bound") for b in bands):
        return "warn"
    return "pass"


def load_surface(args, cat: pd.DataFrame | None = None):
    if getattr(args, "surface", None):
        bbox = None
        if cat is not None and {"lat", "lon"} <= set(cat.columns) and len(cat):
            bbox = (float(cat["lat"].min()), float(cat["lat"].max()), float(cat["lon"].min()), float(cat["lon"].max()))
        return load_grid2d(args.surface, args.surface_var, units=args.surface_units, bbox=bbox)
    return None


def depth_below_surface(cat: pd.DataFrame, surface, surface_col: str | None, datum: str | None):
    """Depth below the solid surface (km) for each event, and the datum array used.

    depth_km below sea level -> d_bsf = d_bsl + e (e = surface elevation, km, positive up). An unknown datum
    is read both ways and the shallower depth below the surface is kept (benefit of the doubt for a
    lower-side bound); the count of such rows is reported."""
    dat = datum_of(cat, datum)
    z = cat["depth_km"].to_numpy(float)
    e = surface_elevation(cat, surface, surface_col)
    d_from_sl = z + e
    d_bsf = np.where(dat == "surface", z, np.where(dat == "sea_level", d_from_sl, np.fmin(z, d_from_sl)))
    return d_bsf, dat, e


def unit_series(cat: pd.DataFrame, col: str | None) -> pd.Series:
    if col and col in cat.columns:
        return cat[col].astype(str).fillna("none")
    return pd.Series(["all"] * len(cat), index=cat.index)


def dist_class(d: np.ndarray, edges: list[float]) -> np.ndarray:
    labels = [f"<{edges[0]:g}km"] + [f"{a:g}-{b:g}km" for a, b in zip(edges[:-1], edges[1:])] + [f">={edges[-1]:g}km"]
    idx = np.searchsorted(np.asarray(edges, float), d, side="right")
    out = np.array([labels[i] for i in idx], dtype=object)
    out[~np.isfinite(d)] = "unknown"
    return out


def parse_edges(s: str | None) -> list[float]:
    return [float(x) for x in s.split(",")] if s else []


def add_surface_args(p, required: bool = False):
    p.add_argument("--surface", help="solid-surface grid (elevation, positive up; NetCDF / GMT netCDF)")
    p.add_argument("--surface-var")
    p.add_argument("--surface-units", default="auto", choices=["auto", "m", "km"])
    p.add_argument("--surface-col", help="catalog column with surface elevation in km (instead of a grid)")
    p.add_argument("--datum", choices=["sea_level", "surface", "unknown"], help="override the catalog depth_datum")


# ----------------------------------------------------------------------------------------------
# B1 physical-deep
# ----------------------------------------------------------------------------------------------
def physical_deep(cat: pd.DataFrame, *, surface=None, surface_col=None, datum=None, unit_col="unit",
                  bounds: pd.DataFrame | None = None, limit=None, limit_datum="sea_level",
                  share_pass=0.05, share_hard=0.10, n_min=30, out_dir=None) -> list[CheckResult]:
    les = ["EXP-211", "EXP-157", "EXP-062", "D-B055"]
    miss = [c for c in ("event_id", "lat", "lon", "depth_km") if c not in cat.columns]
    if miss:
        return [CheckResult("PHYS_DEEP_D90", "error", les, "critical", message=f"catalog lacks {miss}")]
    d_bsf, dat, e = depth_below_surface(cat, surface, surface_col, datum)
    if np.all(~np.isfinite(d_bsf)):
        return [CheckResult("PHYS_DEEP_D90", "error", les, "critical",
                            message="no depth below the surface could be computed: give --surface or --surface-col "
                                    "(depths below sea level need the surface elevation)")]
    units = unit_series(cat, unit_col)
    res = []
    rows = []
    bmap = {}
    if bounds is not None and len(bounds):
        for _, b in bounds.iterrows():
            bmap[str(b["unit"])] = b
    for u in sorted(units.unique()):
        m = (units == u).to_numpy() & np.isfinite(d_bsf)
        n = int(m.sum())
        d90 = float(np.percentile(d_bsf[m], 90)) if n else np.nan
        row = dict(unit=u, n=n, d90_bsf_km=d90, n_unknown_datum=int((dat[m] == "unknown").sum()))
        if u in bmap and pd.notna(bmap[u].get("d90_bsf_pass_km")) and pd.notna(bmap[u].get("d90_bsf_hard_km")):
            b = bmap[u]
            row.update(pass_max=float(b["d90_bsf_pass_km"]), hard_max=float(b["d90_bsf_hard_km"]),
                       source=str(b.get("source", "")))
            row["band"] = "insufficient" if n < n_min else band(d90, row["pass_max"], row["hard_max"])
        else:
            row["band"] = "no_bound"
        rows.append(row)
    tab = pd.DataFrame(rows)
    evid = []
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(out_dir) / "physical_deep_d90.csv"
        tab.to_csv(p, index=False)
        evid.append(str(p))
    failing = tab[tab["band"].isin(["fail", "marginal"])]
    nobound = tab.loc[tab["band"] == "no_bound", "unit"].tolist()
    st = status_from_bands(tab["band"]) if bmap else "warn"
    msg = []
    if len(failing):
        msg.append("Units beyond their deep bound (D90 below the solid surface): " + ", ".join(
            f"{r.unit} {r.d90_bsf_km:.1f} km ({r.band}; pass <= {r.pass_max:g}, hard <= {r.hard_max:g})"
            for r in failing.itertuples()) + ". An impossible depth is a computation or model error: trace it "
            "(near-only vs far-only scans, mantle swap, start-model columns); never clamp.")
    if nobound:
        msg.append(f"No deep bound given for units {nobound}: they are unvalidated on the deep side, not passed.")
    if not msg:
        msg.append("Every unit with a bound lies within it.")
    r = CheckResult("PHYS_DEEP_D90", st, les, "critical", value=len(failing),
                    threshold="D90 below the solid surface within each unit's published or thermal bound",
                    unit="units", message=" ".join(msg), evidence=evid)
    res.append(attach_details(r, {"per_unit": tab.to_dict("records")}))

    les2 = ["EXP-211", "EXP-157", "EXP-151"]
    if limit is None:
        res.append(CheckResult("PHYS_DEEP_LIMIT", "not_applicable", les2, "critical",
                               message="no limit grid given (e.g. the 600-800 C isotherm, the oceanic Moho plus a "
                                       "margin, or the slab top plus a margin); give one for oceanic units"))
        return res
    lim = sample_bilinear(limit, cat["lat"].to_numpy(float), cat["lon"].to_numpy(float))
    lim_bsf = lim + e if limit_datum == "sea_level" else lim
    below = d_bsf > lim_bsf
    rows = []
    for u in sorted(units.unique()):
        m = (units == u).to_numpy() & np.isfinite(d_bsf) & np.isfinite(lim_bsf)
        n = int(m.sum())
        share = float(below[m].mean()) if n else np.nan
        b = "insufficient" if n < n_min else band(share, share_pass, share_hard)
        rows.append(dict(unit=u, n=n, n_below_limit=int(below[m].sum()), share_below=share, band=b))
    tab2 = pd.DataFrame(rows)
    evid2 = []
    if out_dir:
        p = Path(out_dir) / "physical_deep_limit.csv"
        tab2.to_csv(p, index=False)
        evid2.append(str(p))
    bad = tab2[tab2["band"].isin(["fail", "marginal"])]
    msg2 = ("Units with too many events below the limit surface: " + ", ".join(
        f"{r.unit} {r.share_below:.1%} ({r.band})" for r in bad.itertuples()) + ". Convert to temperature or "
        "depth below the Moho and treat as a location-chain error until shown otherwise.") if len(bad) else \
        "Share below the limit surface within bounds in every unit with enough events."
    r2 = CheckResult("PHYS_DEEP_LIMIT", status_from_bands(tab2["band"]), les2, "critical", value=len(bad),
                     threshold=f"share below limit <= {share_pass:g} (pass), <= {share_hard:g} (hard) (proposed)",
                     unit="units", message=msg2, evidence=evid2)
    res.append(attach_details(r2, {"per_unit": tab2.to_dict("records")}))
    return res


# ----------------------------------------------------------------------------------------------
# B1 floor-share
# ----------------------------------------------------------------------------------------------
def floor_share(cat: pd.DataFrame, *, surface=None, surface_col=None, datum=None, unit_col="unit",
                tol_km=0.05, pass_max=0.01, hard_max=0.03, out_dir=None) -> list[CheckResult]:
    les = ["EXP-035", "D-B055", "D-B056"]
    d_bsf, dat, e = depth_below_surface(cat, surface, surface_col, datum)
    ok = np.isfinite(d_bsf)
    if not ok.any():
        return [CheckResult("PHYS_FLOOR_SHARE", "error", les, "critical",
                            message="no depth below the surface could be computed; give --surface or --surface-col")]
    pinned = ok & (np.abs(d_bsf) <= tol_km)
    units = unit_series(cat, unit_col)
    rows = []
    for u in sorted(units.unique()):
        m = (units == u).to_numpy() & ok
        n = int(m.sum())
        s = float(pinned[m].mean()) if n else np.nan
        rows.append(dict(unit=u, n=n, n_pinned=int(pinned[m].sum()), share_pinned=s, band=band(s, pass_max, hard_max)))
    tab = pd.DataFrame(rows)
    total = float(pinned[ok].mean())
    evid = []
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(out_dir) / "floor_share.csv"
        tab.to_csv(p, index=False)
        evid.append(str(p))
    st = status_from_bands([band(total, pass_max, hard_max)] + tab["band"].tolist())
    msg = (f"{int(pinned.sum())} of {int(ok.sum())} events ({total:.1%}) sit within {tol_km:g} km of the solid "
           "surface. Once a locator has a topography floor the above-surface count cannot fail; events piled at "
           "the floor are the same error. Trace the datum, the model top and the surface sampling.")
    r = CheckResult("PHYS_FLOOR_SHARE", st, les, "critical", value=total,
                    threshold=f"share pinned at the floor <= {pass_max:g} (pass), <= {hard_max:g} (hard) (proposed)",
                    unit="share", message=msg, evidence=evid)
    return [attach_details(r, {"per_unit": tab.to_dict("records")})]


# ----------------------------------------------------------------------------------------------
# B1 ttgrid-scan
# ----------------------------------------------------------------------------------------------
def _read_grid_values(path: Path, var: str | None):
    suf = path.suffix.lower()
    if suf == ".buf":
        hdr = path.with_suffix(".hdr")
        if not hdr.exists():
            raise ValueError(f"no header {hdr.name} next to {path.name}")
        first = hdr.read_text().splitlines()[0].split()
        nx, ny, nz = (int(first[0]), int(first[1]), int(first[2]))
        gtype = first[9].upper() if len(first) > 9 else ""
        if "ANGLE" in gtype:
            return None, f"skipped: {gtype} grid"
        vals = np.fromfile(path, dtype="<f4")
        if vals.size != nx * ny * nz:
            vals = np.fromfile(path, dtype=">f4")
        if vals.size != nx * ny * nz:
            raise ValueError(f"{path.name}: {vals.size} values, header says {nx}x{ny}x{nz}")
        return vals, gtype
    if suf == ".npy":
        return np.load(path).ravel(), "npy"
    if suf in (".nc", ".nc4", ".grd"):
        import xarray as xr
        ds = xr.open_dataset(path)
        v = var or next(iter(ds.data_vars))
        return np.asarray(ds[v].values, float).ravel(), f"netcdf:{v}"
    raise ValueError(f"unknown grid format {suf}")


def ttgrid_scan(patterns: list[str], var: str | None = None, tol: float = 0.0, out_dir=None) -> list[CheckResult]:
    les = ["EXP-116", "D-B128", "D-B052"]
    files = sorted({Path(f) for pat in patterns for f in glob.glob(pat, recursive=True)})
    files = [f for f in files if f.suffix.lower() in (".buf", ".npy", ".nc", ".nc4", ".grd")]
    if not files:
        return [CheckResult("TTGRID_NEGATIVE", "error", les, "critical", message=f"no grid matched {patterns}")]
    rows, errors = [], []
    for f in files:
        try:
            vals, kind = _read_grid_values(f, var)
        except Exception as ex:  # unreadable grid: report, never pass
            errors.append(f"{f}: {ex}")
            continue
        if vals is None:
            rows.append(dict(file=str(f), kind=kind, n=0, n_negative=0, n_nonfinite=0, min=np.nan))
            continue
        fin = np.isfinite(vals)
        rows.append(dict(file=str(f), kind=kind, n=int(vals.size), n_negative=int((vals[fin] < -tol).sum()),
                         n_nonfinite=int((~fin).sum()), min=float(vals[fin].min()) if fin.any() else np.nan))
    tab = pd.DataFrame(rows)
    evid = []
    if out_dir and len(tab):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(out_dir) / "ttgrid_scan.csv"
        tab.to_csv(p, index=False)
        evid.append(str(p))
    nneg = int(tab["n_negative"].sum()) if len(tab) else 0
    nbad_files = int((tab["n_negative"] > 0).sum()) if len(tab) else 0
    nnf = int(tab["n_nonfinite"].sum()) if len(tab) else 0
    if errors:
        st = "error"
    elif nneg:
        st = "fail"
    elif nnf:
        st = "warn"
    else:
        st = "pass"
    msg = [f"{len(tab)} grids read; {nneg} negative nodes in {nbad_files} grids; {nnf} non-finite nodes."]
    if nneg:
        msg.append("A negative travel time is impossible: find where it arises (term sign or size against the "
                   "near-station time, smoothing radius, interpolation, cell sampling of thin layers) and fix it "
                   "there. Never clamp, drop nodes or drop stations.")
    if errors:
        msg.append(f"{len(errors)} grids could not be read: " + "; ".join(errors[:5]))
    r = CheckResult("TTGRID_NEGATIVE", st, les, "critical", value=nneg,
                    threshold=("no negative node" if tol == 0 else f"no node below {-tol:g} s")
                    + " in any grid (raw and corrected, P and S, every pass)",
                    unit="nodes", message=" ".join(msg), evidence=evid)
    worst = tab.sort_values("min").head(10).to_dict("records") if len(tab) else []
    return [attach_details(r, {"worst_grids": worst, "errors": errors})]


# ----------------------------------------------------------------------------------------------
# B1 / C3 model-sanity
# ----------------------------------------------------------------------------------------------
def model_sanity(model_path, *, vp_var="Vp", vs_var=None, vpvs_var=None, surface=None, catalog=None,
                 depth_margin_km=5.0, vpvs_warn=1.5, vpvs_fail=float(np.sqrt(2.0)), shallow_km=3.0,
                 shallow_vp=7.0, clips: dict | None = None, clip_tol=1e-3, res_var=None, res_threshold=None,
                 out_dir=None, shallow_fail_share=0.01, warn_unit_types=("transform",),
                 unit_type_col="unit_type") -> list[CheckResult]:
    from seismo_agents.model import load_var
    import xarray as xr

    les_vpvs, les_fast, les_clip = ["EXP-109", "EXP-126"], ["EXP-126", "D-B161"], ["EXP-093"]
    try:
        vp = load_var(model_path, vp_var)
    except Exception as ex:
        return [CheckResult("MODEL_VPVS_BOUNDS", "error", les_vpvs, "critical", message=f"cannot read Vp: {ex}")]
    z = vp["depth"].values
    la = vp["latitude"].values
    lo = vp["longitude"].values
    VP = vp.values
    vpvs = None
    try:
        if vpvs_var:
            vpvs = load_var(model_path, vpvs_var).values
        elif vs_var:
            vs = load_var(model_path, vs_var).values
            with np.errstate(divide="ignore", invalid="ignore"):
                vpvs = VP / vs
    except Exception as ex:
        return [CheckResult("MODEL_VPVS_BOUNDS", "error", les_vpvs, "critical", message=f"cannot read Vs: {ex}")]
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    if surface is not None:
        elev = sample_bilinear(surface, LA.ravel(), LO.ravel()).reshape(LA.shape)
    else:
        elev = np.full(LA.shape, np.nan)
    solid = z[:, None, None] >= -elev[None, :, :] if surface is not None else np.ones(VP.shape, bool)
    dbsf = z[:, None, None] + elev[None, :, :]
    mask = solid.copy()
    scope = "all solid nodes"
    if catalog is not None and len(catalog):
        i = np.clip(np.searchsorted(la, catalog["lat"].to_numpy(float)), 0, len(la) - 1)
        j = np.clip(np.searchsorted(lo, catalog["lon"].to_numpy(float)), 0, len(lo) - 1)
        i = np.where((i > 0) & (np.abs(la[i - 1] - catalog["lat"].to_numpy(float)) < np.abs(la[i] - catalog["lat"].to_numpy(float))), i - 1, i)
        j = np.where((j > 0) & (np.abs(lo[j - 1] - catalog["lon"].to_numpy(float)) < np.abs(lo[j] - catalog["lon"].to_numpy(float))), j - 1, j)
        cols = np.zeros(LA.shape, bool)
        cols[i, j] = True
        # columns under events of unit types where shallow fast nodes can be real (thin crust in transform valleys,
        # fracture zones): those nodes only warn
        warn_cols = np.zeros(LA.shape, bool)
        if unit_type_col in catalog.columns and warn_unit_types:
            wt = catalog[unit_type_col].astype(str).isin(list(warn_unit_types)).to_numpy()
            warn_cols[i[wt], j[wt]] = True
        zmax = float(np.nanmax(catalog["depth_km"].to_numpy(float))) + depth_margin_km
        mask &= cols[None, :, :] & (z[:, None, None] <= zmax)
        scope = f"columns under the events, down to {zmax:g} km"
    if catalog is None or not len(catalog):
        warn_cols = np.zeros(LA.shape, bool)
    resolved = None
    if res_var:
        try:
            rv = load_var(model_path, res_var).values
            resolved = rv >= res_threshold if res_threshold is not None else rv > 0
        except Exception:
            resolved = None
    res = []
    evid = []
    # Vp/Vs bounds
    if vpvs is None:
        res.append(CheckResult("MODEL_VPVS_BOUNDS", "not_applicable", les_vpvs, "critical",
                               message="no Vs or Vp/Vs variable given; give --vs or --vpvs"))
    else:
        m = mask & np.isfinite(vpvs)
        n_fail = int((m & (vpvs < vpvs_fail)).sum())
        n_warn = int((m & (vpvs < vpvs_warn)).sum())
        st = "fail" if n_fail else ("warn" if n_warn else "pass")
        r = CheckResult("MODEL_VPVS_BOUNDS", st, les_vpvs, "critical", value=n_warn,
                        threshold=f"Vp/Vs >= {vpvs_warn:g} (warn below), >= {vpvs_fail:.3f} (fail below)",
                        unit="nodes", message=f"{n_warn} nodes below Vp/Vs {vpvs_warn:g} and {n_fail} below "
                        f"{vpvs_fail:.3f} in {scope}. Low Vp/Vs at nodes the data barely sample comes from joint "
                        "updates moving Vp and Vs apart, or from an absorbed origin-time error; trace it before "
                        "locating in this model.")
        res.append(attach_details(r, {"min_vpvs": float(np.nanmin(np.where(m, vpvs, np.nan))) if m.any() else None}))
    # mantle-like Vp just below the surface
    if surface is None:
        res.append(CheckResult("MODEL_SHALLOW_FAST", "error", les_fast, "critical",
                               message="needs --surface to measure depth below the solid surface"))
    else:
        m = mask & (dbsf >= 0) & (dbsf <= shallow_km) & np.isfinite(VP)
        bad = m & (VP >= shallow_vp)
        warn_only = bad & warn_cols[None, :, :]
        counted = bad & ~warn_cols[None, :, :]
        n_m = int((m & ~warn_cols[None, :, :]).sum())
        nb = int(counted.sum())
        share = nb / n_m if n_m else 0.0
        st = "fail" if share > shallow_fail_share else ("warn" if nb or int(warn_only.sum()) else "pass")
        r = CheckResult("MODEL_SHALLOW_FAST", st, les_fast, "critical", value=nb,
                        threshold=f"share of nodes with Vp >= {shallow_vp:g} km/s within {shallow_km:g} km below the "
                                  f"solid surface <= {shallow_fail_share:g} (fail above; any warns; proposed)",
                        unit="nodes", message=f"{nb} of {n_m} nodes ({share:.2%}) with Vp >= {shallow_vp:g} km/s within "
                        f"{shallow_km:g} km below the solid surface ({scope}); {int(warn_only.sum())} more under "
                        f"{list(warn_unit_types)} events (warn only: thin crust can be real there). After a joint run "
                        "widespread fast nodes are the signature of an origin-time error absorbed into velocity; refit "
                        "origin times in this model and rerun. A few nodes can be real (exposed ultramafic rock) or "
                        "come from interpolation across a steep escarpment: look before acting.")
        res.append(r)
    # code bounds
    if not clips:
        res.append(CheckResult("MODEL_CODE_BOUND", "not_applicable", les_clip, "major",
                               message="no code bounds given; read the code for hard bounds (e.g. a Vp ceiling or a "
                                       "Vs floor) and pass them with --clip Vp=..,Vs=.."))
    else:
        counts = {}
        n_res_at = 0
        for name, val in clips.items():
            try:
                arr = VP if name == vp_var else load_var(model_path, name).values
            except Exception as ex:
                res.append(CheckResult("MODEL_CODE_BOUND", "error", les_clip, "major", message=f"{name}: {ex}"))
                break
            at = mask & np.isfinite(arr) & (np.abs(arr - val) <= clip_tol)
            counts[name] = int(at.sum())
            if resolved is not None:
                n_res_at += int((at & resolved).sum())
        else:
            tot = sum(counts.values())
            if resolved is not None:
                st = "fail" if n_res_at else ("warn" if tot else "pass")
            else:
                st = "warn" if tot else "pass"
            r = CheckResult("MODEL_CODE_BOUND", st, les_clip, "major", value=tot,
                            threshold="no resolved node at a code bound (fail); any node at a bound (warn)",
                            unit="nodes", message=f"nodes at code bounds: {counts}; resolved among them: "
                            f"{n_res_at if resolved is not None else 'unknown (no resolution variable)'}. A velocity "
                            "sitting exactly on a round value is a code bound, not geology.")
            res.append(attach_details(r, {"counts": counts}))
    return res


# ----------------------------------------------------------------------------------------------
# M1 model-columns
# ----------------------------------------------------------------------------------------------
QUANTITIES = ("tP10", "tS10", "moho75", "vp10", "top05")
SLOW_IF_HIGH = {"tP10": True, "tS10": True, "moho75": True, "vp10": False, "top05": False}


def _column_profile(z, vcol, zsf, variant, water_max):
    """Velocity on a 10 m grid from the seafloor (zsf, km below sea level) to 40 km below it.

    nearest: cell values; linear: linear between nodes; top_as_rock: nearest, with water-like values below the
    seafloor (<= water_max, a cell straddling the seafloor) replaced by the first rock value."""
    zz = np.arange(zsf, zsf + 40.0 + 1e-9, 0.01)
    ok = np.isfinite(vcol)
    zn, vn = z[ok], vcol[ok]
    if variant == "linear":
        v = np.interp(zz, zn, vn)
    else:
        idx = np.clip(np.searchsorted((zn[:-1] + zn[1:]) / 2.0, zz), 0, len(zn) - 1)
        v = vn[idx]
    if variant == "top_as_rock":
        rock = vn[(zn >= zsf) & (vn > water_max)]
        v = np.where(v <= water_max, rock[0] if len(rock) else np.nan, v)
    return zz - zsf, v


def _column_values(z, vp_col, vs_col, zsf, variant):
    out = {}
    d, vp = _column_profile(z, vp_col, zsf, variant, 1.6)
    m10 = d <= 10.0 + 1e-9
    out["tP10"] = float(_trapz(1.0 / vp[m10], d[m10])) if np.all(vp[m10] > 0) else np.inf
    if vs_col is not None:
        _, vs = _column_profile(z, vs_col, zsf, variant, 0.01)
        out["tS10"] = float(_trapz(1.0 / vs[m10], d[m10])) if np.all(vs[m10] > 0.01) else np.inf
    k = np.nonzero(vp >= 7.5)[0]
    out["moho75"] = float(d[k[0]]) if len(k) else np.inf     # deeper than the 40 km profile
    out["vp10"] = float(np.interp(10.0, d, vp))
    out["top05"] = float(np.interp(0.5, d, vp))
    return out


def _window_band(v, lo, hi, hlo, hhi):
    def inside(x, a, b):
        return (pd.isna(a) or x >= a) and (pd.isna(b) or x <= b)
    if v is not None and np.isposinf(v):     # deeper than the profile: beyond any finite upper window
        if pd.notna(hhi):
            return "fail", "high"
        return ("marginal", "high") if pd.notna(hi) else ("insufficient", None)
    if v is None or not np.isfinite(v):
        return "insufficient", None
    if inside(v, lo, hi):
        return "pass", None
    side = "high" if (pd.notna(hi) and v > hi) else "low"
    return ("marginal" if inside(v, hlo, hhi) else "fail"), side


def model_columns(model_path, sites: pd.DataFrame, *, vp_var="Vp", vs_var=None, surface=None,
                  variants=("nearest", "linear", "top_as_rock"), out_dir=None) -> list[CheckResult]:
    from seismo_agents.model import load_var

    les = ["EXP-076", "EXP-124", "EXP-187", "EXP-127"]
    need = ["site", "lat", "lon", "quantity", "pass_lo", "pass_hi", "hard_lo", "hard_hi", "class"]
    miss = [c for c in need if c not in sites.columns]
    if miss:
        return [CheckResult("MODEL_COLUMNS", "error", les, "critical", message=f"sites table lacks {miss}")]
    if surface is None:
        return [CheckResult("MODEL_COLUMNS", "error", les, "critical",
                            message="needs --surface: columns are measured from the seafloor or ground")]
    try:
        vp = load_var(model_path, vp_var)
        vs = load_var(model_path, vs_var) if vs_var else None
    except Exception as ex:
        return [CheckResult("MODEL_COLUMNS", "error", les, "critical", message=f"cannot read the model: {ex}")]
    z, la, lo = vp["depth"].values, vp["latitude"].values, vp["longitude"].values
    bad_q = sorted(set(sites["quantity"]) - set(QUANTITIES))
    if bad_q:
        return [CheckResult("MODEL_COLUMNS", "error", les, "critical",
                            message=f"unknown quantities {bad_q}; use {list(QUANTITIES)}")]
    rows = []
    outside = []
    lo360 = float(np.nanmax(lo)) > 180.0
    dla = float(np.nanmax(np.abs(np.diff(la)))) if len(la) > 1 else 0.0
    dlo = float(np.nanmax(np.abs(np.diff(lo)))) if len(lo) > 1 else 0.0
    for (site, slat, slon), g in sites.groupby(["site", "lat", "lon"]):
        mlon = slon + 360.0 if (lo360 and slon < 0) else (slon - 360.0 if (not lo360 and slon > 180) else slon)
        if not (la.min() - dla / 2 <= slat <= la.max() + dla / 2 and lo.min() - dlo / 2 <= mlon <= lo.max() + dlo / 2):
            outside.append(f"{site} ({slat:g}, {slon:g})")
            continue
        i = int(np.argmin(np.abs(la - slat)))
        j = int(np.argmin(np.abs(lo - mlon)))
        elev = float(sample_bilinear(surface, [slat], [slon])[0])
        zsf = -elev
        vals = {}
        for var in variants:
            vals[var] = _column_values(z, vp.values[:, i, j], vs.values[:, i, j] if vs is not None else None, zsf, var)
        for r in g.to_dict("records"):
            q = r["quantity"]
            per = {var: vals[var].get(q, np.nan) for var in variants}
            bands = {var: _window_band(per[var], r["pass_lo"], r["pass_hi"], r["hard_lo"], r["hard_hi"])
                     for var in variants}
            bl = [b_ for b_, _ in bands.values()]
            if all(b_ == "insufficient" for b_ in bl):
                verdict_ = "insufficient"   # the metric is not reached in the profile (e.g. no Vp 7.5 above 40 km)
            elif all(b_ == "pass" for b_ in bl):
                verdict_ = "pass"
            elif all(b_ == "fail" for b_ in bl):
                verdict_ = "fail"
            else:
                verdict_ = "marginal"        # variants disagree, or within the hard window: never FAIL
            sides = [sd for _, sd in bands.values() if sd]
            side = max(set(sides), key=sides.count) if sides else None
            slow = None if side is None else ((side == "high") == SLOW_IF_HIGH[q])
            rows.append(dict(site=site, quantity=q, cls=str(r["class"]).upper(), source=str(r.get("source", "")),
                             seafloor_km_bsl=zsf, **{f"value_{v}": per[v] for v in variants},
                             verdict=verdict_, direction=("slow" if slow else "fast") if slow is not None else ""))
    if outside:
        return [CheckResult("MODEL_COLUMNS", "error", les, "critical", value=len(outside),
                            message="sites outside the model grid (lat %.2f..%.2f, lon %.2f..%.2f): %s. A site outside "
                                    "the grid would be scored on the edge column; give sites of this model's region "
                                    "(the template ships none)" % (la.min(), la.max(), lo.min(), lo.max(),
                                                                  ", ".join(outside)))]
    T = pd.DataFrame(rows)
    stop = T[T["cls"] == "STOP"]
    s2 = stop[stop["verdict"] == "fail"]
    s3 = []
    for (site, dirn), g in stop[(stop["verdict"] == "marginal") & (stop["direction"] != "")].groupby(["site", "direction"]):
        if len(g) >= 2:
            s3.append(f"{site} ({len(g)} STOP priors marginal, {dirn})")
    expl = T[(T["cls"] == "EXPLAIN") & (T["verdict"] != "pass")]
    diag = T[(T["cls"] == "DIAGNOSTIC") & (T["verdict"] != "pass")]
    evid = []
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(out_dir) / "model_columns.csv"
        T.to_csv(p, index=False)
        evid.append(str(p))
    if len(s2) or s3:
        st = "fail"
    elif len(stop[stop["verdict"] == "marginal"]) or len(expl):
        st = "warn"
    else:
        st = "pass"
    msg = []
    if len(s2):
        msg.append("STOP priors failed (S2): " + ", ".join(f"{r.site} {r.quantity}" for r in s2.itertuples()) + ".")
    if s3:
        msg.append("Two or more STOP priors marginal in the same direction (S3): " + "; ".join(s3) + ".")
    if len(expl):
        msg.append(f"{len(expl)} EXPLAIN priors not passed: write a tested explanation for each.")
    if len(diag):
        msg.append(f"{len(diag)} DIAGNOSTIC priors off (they point to a cause; they never stop alone).")
    insuff = T[T["verdict"] == "insufficient"]
    if len(insuff):
        msg.append(f"{len(insuff)} priors not measurable in the 40 km profile (e.g. no Vp 7.5 km/s; continental or "
                   "arc columns): use `seismo litpriors columns` with z= and zmax= for those: "
                   + ", ".join(f"{r.site} {r.quantity}" for r in insuff.itertuples()) + ".")
        if st == "pass":
            st = "warn"
    if st == "fail":
        msg.append("Do not locate in this model: replace the failing columns with the published local model, "
                   "then rerun this gate.")
    if not msg:
        msg.append(f"All {len(T)} column priors pass in every sampling variant.")
    r = CheckResult("MODEL_COLUMNS", st, les, "critical", value=int(len(s2) + len(s3)),
                    threshold="no STOP prior fails in every sampling variant (S2); no two STOP priors marginal in the "
                              "same direction at one site (S3); a margin below the sampling sensitivity is marginal",
                    unit="stops", message=" ".join(msg), evidence=evid)
    return [attach_details(r, {"rows": T.to_dict("records")})]


# ----------------------------------------------------------------------------------------------
# B2 fwdcheck
# ----------------------------------------------------------------------------------------------
def fwdcheck(tab: pd.DataFrame, *, dist_edges=(0, 10, 25, 50, 100, 200, 400), tol_p_median=0.02, tol_p_p95=0.05,
             s_factor=1.75, n_min=20, ref_kind="exact_1d", out_dir=None) -> list[CheckResult]:
    les = ["EXP-081", "EXP-128", "EXP-080", "D-B162", "D-B015"]
    miss = [c for c in ("phase", "distance_km", "t_code", "t_ref") if c not in tab.columns]
    if miss:
        return [CheckResult("FWD_TIMES", "error", les, "critical", message=f"table lacks {miss}")]
    if "corrected" in tab.columns and tab["corrected"].astype(str).str.lower().isin(["true", "1", "yes"]).any():
        return [CheckResult("FWD_TIMES", "error", les, "critical",
                            message="rows carry station corrections; compare raw forward times (no statics, no "
                                    "station terms), otherwise a code error hides inside the corrections")]
    t = tab.copy()
    t["ph"] = t["phase"].astype(str).str.upper().str[0]
    t = t[t["ph"].isin(["P", "S"])]
    t["diff"] = t["t_code"].astype(float) - t["t_ref"].astype(float)
    t = t[np.isfinite(t["diff"]) & np.isfinite(t["distance_km"].astype(float))]
    if not len(t):
        return [CheckResult("FWD_TIMES", "error", les, "critical", message="no finite P or S rows")]
    edges = list(dist_edges)
    rows, trend = [], {}
    from scipy.stats import theilslopes
    for ph, g in t.groupby("ph"):
        tm = tol_p_median * (s_factor if ph == "S" else 1.0)
        t95 = tol_p_p95 * (s_factor if ph == "S" else 1.0)
        d = g["distance_km"].to_numpy(float)
        x = g["diff"].to_numpy(float)
        bins = pd.cut(d, bins=edges + [np.inf], right=False)
        for b, gg in g.groupby(bins, observed=True):
            xx = gg["diff"].to_numpy(float)
            n = len(xx)
            med = float(np.median(xx))
            p95 = float(np.percentile(np.abs(xx), 95))
            if n < n_min:
                bd = "insufficient"
            elif abs(med) <= tm and p95 <= t95:
                bd = "pass"
            else:
                bd = "fail"
            rows.append(dict(phase=ph, distance_bin=str(b), n=n, median_diff_s=med, p95_abs_diff_s=p95,
                             tol_median_s=tm, tol_p95_s=t95, band=bd))
        if len(x) >= 10 and np.ptp(d) > 0:
            idx = np.arange(len(x))
            if len(x) > 20000:
                idx = np.random.default_rng(0).choice(len(x), 20000, replace=False)
            sl, ic, lo_, hi_ = theilslopes(x[idx], d[idx])
            span = float(np.percentile(d, 95) - np.percentile(d, 5))
            drift = float(sl * span)
            trend[ph] = dict(slope_s_per_100km=float(sl * 100), drift_over_range_s=drift, range_km=span,
                             tol_s=tm, band="fail" if (abs(drift) > tm and not (lo_ <= 0 <= hi_)) else "pass")
    tabr = pd.DataFrame(rows)
    evid = []
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(out_dir) / "fwdcheck_bins.csv"
        tabr.to_csv(p, index=False)
        evid.append(str(p))
    bands = tabr["band"].tolist() + [v["band"] for v in trend.values()]
    st = status_from_bands(bands)
    fails = tabr[tabr["band"] == "fail"]
    msg = [f"{len(t)} source-receiver times compared with {ref_kind} references."]
    if len(fails):
        msg.append("Bins beyond tolerance: " + ", ".join(f"{r.phase} {r.distance_bin} median {r.median_diff_s:+.3f} s"
                                                         for r in fails.itertuples()) + ".")
    for ph, v in trend.items():
        if v["band"] == "fail":
            msg.append(f"{ph} difference trends with distance ({v['slope_s_per_100km']:+.3f} s per 100 km): a "
                       "path-dependent code error, not a station constant.")
    if st == "fail":
        msg.append("Fix the code (step length, grid spacing, segment floors, implicit types), then rebuild every "
                   "correction derived with the old code. Never absorb the difference into station terms.")
    r = CheckResult("FWD_TIMES", st, les, "critical", value=len(fails),
                    threshold=f"|median| <= {tol_p_median:g} s and p95 <= {tol_p_p95:g} s for P per distance bin "
                              f"(D-B015, proposed there); S x{s_factor:g} (proposed); no drift with distance",
                    unit="bins", message=" ".join(msg), evidence=evid)
    return [attach_details(r, {"bins": tabr.to_dict("records"), "trend": trend})]


# ----------------------------------------------------------------------------------------------
# B3 origin
# ----------------------------------------------------------------------------------------------
def origin_check(res_tab: pd.DataFrame, *, tol_s=0.1, max_share=0.05, n_min_picks=4, unit_col="unit",
                 shifts: pd.DataFrame | None = None, out_dir=None) -> list[CheckResult]:
    les = ["EXP-126", "D-B161"]
    miss = [c for c in ("event_id", "residual_s") if c not in res_tab.columns]
    if miss:
        return [CheckResult("ORIGIN_TIME", "error", les, "critical", message=f"residual table lacks {miss}")]
    g = res_tab.groupby("event_id")
    ev = pd.DataFrame({"n_picks": g.size(), "median_residual_s": g["residual_s"].median()})
    if unit_col in res_tab.columns:
        ev["unit"] = g[unit_col].first()
    else:
        ev["unit"] = "all"
    ev = ev[ev["n_picks"] >= n_min_picks]
    if not len(ev):
        return [CheckResult("ORIGIN_TIME", "error", les, "critical",
                            message=f"no event with at least {n_min_picks} picks")]
    ev["needs_refit"] = ev["median_residual_s"].abs() > tol_s
    per = ev.groupby("unit").agg(n=("needs_refit", "size"), n_refit=("needs_refit", "sum"),
                                 median_abs_shift_s=("median_residual_s", lambda s: float(np.median(np.abs(s)))))
    per["share"] = per["n_refit"] / per["n"]
    share = float(ev["needs_refit"].mean())
    evid = []
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(out_dir) / "origin_per_event.csv"
        ev.reset_index().to_csv(p, index=False)
        evid.append(str(p))
    st = "fail" if share > max_share else ("warn" if share > 0 else "pass")
    msg = (f"{int(ev['needs_refit'].sum())} of {len(ev)} events ({share:.1%}) have a median residual beyond "
           f"{tol_s:g} s in this model: their origin times do not belong to this model. Refit origin times to the "
           "picks in the run's own model before any run (especially origin times taken from another catalog); a "
           "joint inversion would otherwise turn the timing error into velocity.")
    det = {"per_unit": per.reset_index().to_dict("records")}
    if shifts is not None and {"event_id", "ot_shift_s"} <= set(shifts.columns):
        s = shifts["ot_shift_s"].astype(float)
        det["source_catalog_shift"] = dict(n=int(s.notna().sum()), median_s=float(s.median()),
                                           p90_abs_s=float(np.percentile(np.abs(s.dropna()), 90)) if s.notna().any() else None)
    r = CheckResult("ORIGIN_TIME", st, les, "critical", value=share,
                    threshold=f"share of events with |median residual| > {tol_s:g} s <= {max_share:g} (proposed)",
                    unit="share", message=msg, evidence=evid)
    return [attach_details(r, det)]


# ----------------------------------------------------------------------------------------------
# B4 stability
# ----------------------------------------------------------------------------------------------
def stability(tab: pd.DataFrame, *, kind="start", min_km=2.0, k_sigma=2.0, retain_max=0.5, unit_col="unit",
              dist_edges=(15.0, 30.0), fail_share=None, n_min=20, out_dir=None) -> list[CheckResult]:
    cid = "DEPTH_START_DEPENDENCE" if kind == "start" else "DEPTH_JACKKNIFE"
    les = ["EXP-070", "EXP-130", "EXP-063", "D-B161"] if kind == "start" else ["EXP-063", "EXP-070", "D-B139"]
    need = ["event_id", "depth_km", "base_depth_km"] + (["start_offset_km"] if kind == "start" else [])
    miss = [c for c in need if c not in tab.columns]
    if miss:
        return [CheckResult(cid, "error", les, "critical", message=f"table lacks {miss}")]
    t = tab.copy()
    t["dz"] = t["depth_km"].astype(float) - t["base_depth_km"].astype(float)
    sig = t["sig_z_km"].astype(float) if "sig_z_km" in t.columns else pd.Series(0.0, index=t.index)
    t["thr"] = np.maximum(min_km, k_sigma * sig.fillna(0.0))
    rows = []
    one_sided = []
    for eid, g in t.groupby("event_id"):
        row = dict(event_id=eid, n_variants=len(g), max_abs_dz_km=float(np.abs(g["dz"]).max()),
                   thr_km=float(g["thr"].max()))
        row["moved"] = bool(row["max_abs_dz_km"] > row["thr_km"])
        if kind == "start":
            off = g["start_offset_km"].astype(float).to_numpy()
            if not ((off < 0).any() and (off > 0).any()):
                one_sided.append(eid)
            x = np.concatenate([[0.0], off])
            y = np.concatenate([[float(g["base_depth_km"].iloc[0])], g["depth_km"].astype(float).to_numpy()])
            row["retained_share"] = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else np.nan
            row["start_held"] = bool(np.isfinite(row["retained_share"]) and row["retained_share"] > retain_max)
            row["unstable"] = row["moved"] or row["start_held"]
        else:
            row["unstable"] = row["moved"]
        for c in (unit_col, "dist_min_km"):
            if c in g.columns:
                row[c] = g[c].iloc[0]
        rows.append(row)
    ev = pd.DataFrame(rows)
    if one_sided:
        return [attach_details(CheckResult(cid, "error", les, "critical", value=len(one_sided),
                                           message=f"{len(one_sided)} events have starts on one side only. A start test "
                                           "is informative only if starts bracket the solution on both sides; check the "
                                           "start builder and the realised start distribution (EXP-130)."),
                               {"one_sided_ids": [str(x) for x in one_sided[:50]]})]
    ev["unit"] = ev[unit_col].astype(str) if unit_col in ev.columns else "all"
    if "dist_min_km" in ev.columns:
        ev["dist_class"] = dist_class(ev["dist_min_km"].to_numpy(float), list(dist_edges))
    else:
        ev["dist_class"] = "unknown"
    per = ev.groupby(["unit", "dist_class"]).agg(n=("unstable", "size"), n_unstable=("unstable", "sum")).reset_index()
    per["share"] = per["n_unstable"] / per["n"]
    per_u = ev.groupby("unit").agg(n=("unstable", "size"), n_unstable=("unstable", "sum")).reset_index()
    per_u["share"] = per_u["n_unstable"] / per_u["n"]
    evid = []
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(out_dir) / f"{kind}_per_event.csv"
        ev.to_csv(p, index=False)
        p2 = Path(out_dir) / f"{kind}_per_unit.csv"
        per.to_csv(p2, index=False)
        evid += [str(p), str(p2)]
    nu = int(ev["unstable"].sum())
    st = "pass" if nu == 0 else "warn"
    if fail_share is not None and ((per_u["n"] >= n_min) & (per_u["share"] > fail_share)).any():
        st = "fail"
    what = "follow the start" if kind == "start" else "move without one station"
    msg = (f"{nu} of {len(ev)} events ({nu / len(ev):.1%}) {what} (move > max({min_km:g} km, {k_sigma:g} sigma_z)"
           + (f", or keep > {retain_max:.0%} of the start shift" if kind == "start" else "") + "). They carry no depth "
           "claim. This test is not an accuracy test: an offset shared by every station or every start passes it.")
    r = CheckResult(cid, st, les, "critical", value=nu / len(ev),
                    threshold=f"flag events moving > max({min_km:g} km, {k_sigma:g} sigma_z)"
                              + (f" or retaining > {retain_max:g} of the start shift (proposed)" if kind == "start" else ""),
                    unit="share", message=msg, evidence=evid)
    return [attach_details(r, {"per_unit": per_u.to_dict("records"), "per_unit_distance": per.to_dict("records")})]


# ----------------------------------------------------------------------------------------------
# B5c sp-depth
# ----------------------------------------------------------------------------------------------
def sp_depth(tab: pd.DataFrame, model_df: pd.DataFrame, *, model_datum="sea_level", max_dist_km=5.0,
             tol_km=2.0, z_max_km=40.0, dz=0.05, catalog: pd.DataFrame | None = None, unit_col="unit",
             out_dir=None) -> list[CheckResult]:
    """Invert S-P at the nearest picked station for depth in a 1-D model (km below sea level)."""
    from seismo_agents.locate1d import model_from_frame, tt_table

    les = ["EXP-067", "EXP-062", "EXP-127"]
    need = ["event_id", "s_minus_p_s", "epi_dist_km", "station_depth_km"]
    miss = [c for c in need if c not in tab.columns]
    if miss:
        return [CheckResult("SP_DEPTH", "error", les, "critical", message=f"S-P table lacks {miss}")]
    t = tab.copy()
    t["event_id"] = t["event_id"].astype(str)
    t = t[t["epi_dist_km"].astype(float) <= max_dist_km]
    t = t.sort_values("epi_dist_km").drop_duplicates("event_id")
    if not len(t):
        return [CheckResult("SP_DEPTH", "not_applicable", les, "critical",
                            message=f"no event within {max_dist_km:g} km of a station with an S-P time")]
    out = []
    cache = {}
    for zr, g in t.groupby(t["station_depth_km"].astype(float).round(2)):
        md = model_df.copy()
        if model_datum == "surface":
            md["depth_km"] = md["depth_km"].astype(float) + zr
        key = (zr, model_datum)
        if key not in cache:
            mp, ms = model_from_frame(md, "P"), model_from_frame(md, "S")
            zg = np.arange(zr + dz, z_max_km, dz)
            xg = np.round(np.arange(0.0, max_dist_km + 0.05, 0.05), 3)
            cache[key] = (zg, xg, tt_table(ms, zg, zr, xg) - tt_table(mp, zg, zr, xg))
        zg, xg, SP = cache[key]
        for r in g.itertuples():
            j = int(np.argmin(np.abs(xg - float(r.epi_dist_km))))
            curve = SP[:, j]
            sp = float(r.s_minus_p_s)
            ok = np.isfinite(curve)
            z, ambiguous = np.nan, False
            if ok.any():
                zz, cc = zg[ok], curve[ok]
                kmin = int(np.argmin(cc))
                # S-P first falls (slow top, near-horizontal paths) then grows with depth: solve on the growing
                # branch below the minimum; a second, shallower solution is reported as ambiguous
                br_z, br_c = zz[kmin:], cc[kmin:]
                if br_c[0] <= sp <= br_c[-1]:
                    k = int(np.argmax(br_c >= sp))
                    z = float(br_z[k])
                    ambiguous = bool(kmin > 0 and (cc[:kmin] >= sp).any())
            out.append(dict(event_id=r.event_id, station=getattr(r, "station", ""), epi_dist_km=r.epi_dist_km,
                            station_depth_km=zr, s_minus_p_s=sp, sp_depth_km=z, ambiguous=ambiguous))
    E = pd.DataFrame(out)
    det = {"n_events": len(E), "n_no_solution": int(E["sp_depth_km"].isna().sum()),
           "n_ambiguous": int(E["ambiguous"].sum())}
    evid = []
    st, msg, val = "pass", f"{len(E)} S-P depths within {max_dist_km:g} km of a station.", None
    if catalog is not None and {"event_id", "depth_km"} <= set(catalog.columns):
        c = catalog.copy()
        c["event_id"] = c["event_id"].astype(str)
        if "depth_datum" in c.columns and (c["depth_datum"].astype(str) != "sea_level").any():
            return [CheckResult("SP_DEPTH", "error", les, "critical",
                                message="catalog depths must be below sea level for this comparison")]
        E = E.merge(c[["event_id", "depth_km"] + ([unit_col] if unit_col in c.columns else [])], on="event_id", how="left")
        E["diff_km"] = E["depth_km"] - E["sp_depth_km"]
        d = E["diff_km"].dropna()
        if len(d):
            val = float(np.median(np.abs(d)))
            det.update(median_diff_km=float(np.median(d)), median_abs_diff_km=val,
                       share_beyond_tol=float((np.abs(d) > tol_km).mean()))
            if unit_col in E.columns:
                det["per_unit"] = E.groupby(unit_col)["diff_km"].agg(["count", "median"]).reset_index().to_dict("records")
            st = "fail" if val > tol_km else "pass"
            msg = (f"{len(d)} events within {max_dist_km:g} km of a station: catalog minus S-P depth median "
                   f"{np.median(d):+.2f} km, median |diff| {val:.2f} km (tolerance {tol_km:g} km). S-P depths near a "
                   "station depend little on the deep model but strongly on the shallow Vp/Vs: use the published "
                   "local model with its slow top, and check its S delay against the station statics.")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(out_dir) / "sp_depth.csv"
        E.to_csv(p, index=False)
        p2 = Path(out_dir) / "sp_reference.csv"
        E[["event_id", "sp_depth_km"]].rename(columns={"sp_depth_km": "ref_depth_km"}).dropna().to_csv(p2, index=False)
        evid += [str(p), str(p2)]
    r = CheckResult("SP_DEPTH", st, les, "critical", value=val,
                    threshold=f"median |catalog - S-P depth| <= {tol_km:g} km for events within {max_dist_km:g} km of a station",
                    unit="km", message=msg, evidence=evid)
    return [attach_details(r, det)]


# ----------------------------------------------------------------------------------------------
# B5 / B6 scorecard
# ----------------------------------------------------------------------------------------------
def _to_bsl(depth, datum: str, elev):
    if datum == "sea_level":
        return depth
    if datum == "surface":
        return depth - elev
    return np.full(len(depth), np.nan)


def _truthy(x) -> bool:
    return str(x).strip().lower() in ("1", "true", "yes", "y")


def scorecard(steps: pd.DataFrame, refs: pd.DataFrame, *, base_dir: Path = Path("."), unit_col="unit",
              dist_edges=(15.0, 30.0), mag_col=None, mag_edges=None, prov_col=None, surface=None,
              surface_col="surface_km", our_datum=None, n_min=10, n_min_stratum=20, k_pass=2.0, k_hard=4.0,
              regress_pass=3.0, regress_hard=6.0, common_only=True, fail_unvalidated_events=1000,
              out_dir=None) -> list[CheckResult]:
    les_abs = ["EXP-041", "EXP-055", "EXP-061", "EXP-069", "EXP-043"]
    les_chain = ["EXP-042", "EXP-011", "EXP-050"]
    les_base = ["EXP-065", "EXP-030", "D-B157"]
    les_cov = ["EXP-051", "EXP-061", "EXP-056", "EXP-069"]
    for need, df, name in ((["step_order", "step", "path"], steps, "steps"),
                           (["ref_id", "ref_type", "path", "datum", "sigma_km", "independent"], refs, "refs")):
        miss = [c for c in need if c not in df.columns]
        if miss:
            return [CheckResult("SCORE_ABSOLUTE", "error", les_abs, "critical", message=f"{name} table lacks {miss}")]
    steps = steps.copy()
    steps["role"] = steps["role"].fillna("chain") if "role" in steps.columns else "chain"
    steps = steps.sort_values("step_order")
    cats = {}
    for s in steps.itertuples():
        p = Path(s.path)
        p = p if p.is_absolute() else base_dir / p
        c = read_table(p)
        miss = [x for x in ("event_id", "depth_km") if x not in c.columns]
        if miss:
            return [CheckResult("SCORE_ABSOLUTE", "error", les_abs, "critical", message=f"step {s.step}: lacks {miss}")]
        c = c.copy()
        c["event_id"] = c["event_id"].astype(str)
        dat = datum_of(c, our_datum)
        if surface is not None and {"lat", "lon"} <= set(c.columns):
            e = sample_bilinear(surface, c["lat"].to_numpy(float), c["lon"].to_numpy(float))
        elif surface_col in c.columns:
            e = c[surface_col].to_numpy(float)
        else:
            e = np.full(len(c), np.nan)
        c["_elev"] = e
        c["_z_bsl"] = np.where(dat == "sea_level", c["depth_km"].astype(float),
                               np.where(dat == "surface", c["depth_km"].astype(float) - e, np.nan))
        if np.isnan(c["_z_bsl"]).all():
            return [CheckResult("SCORE_ABSOLUTE", "error", les_abs, "critical",
                                message=f"step {s.step}: depth datum unknown or no surface elevation; settle the datum")]
        cats[s.step] = c
    chain = steps[steps["role"] == "chain"]
    if not len(chain):
        return [CheckResult("SCORE_CHAIN", "error", les_chain, "critical", message="no chain step")]
    last = cats[chain["step"].iloc[-1]]
    fixed = None
    if common_only:
        for s in chain["step"]:
            ids = set(cats[s].loc[np.isfinite(cats[s]["_z_bsl"]), "event_id"])
            fixed = ids if fixed is None else fixed & ids
    # strata from the last chain step
    strata = pd.DataFrame({"event_id": last["event_id"]})
    strata["region"] = last[unit_col].astype(str).to_numpy() if unit_col in last.columns else "all"
    if "dist_min_km" in last.columns:
        strata["dist"] = dist_class(last["dist_min_km"].to_numpy(float), list(dist_edges))
    if mag_col and mag_col in last.columns and mag_edges:
        strata["mag"] = dist_class(last[mag_col].to_numpy(float), list(mag_edges))
        strata["mag"] = strata["mag"].str.replace("km", "", regex=False)
    if prov_col and prov_col in last.columns:
        strata["prov"] = last[prov_col].astype(str).to_numpy()
    strata = strata.drop_duplicates("event_id")
    kinds = [k for k in ("dist", "mag", "prov") if k in strata.columns]
    region_n = strata.groupby("region").size()
    rows = []
    ref_notes = []
    for rf in refs.itertuples():
        p = Path(rf.path)
        p = p if p.is_absolute() else base_dir / p
        R = read_table(p).copy()
        id_col = getattr(rf, "id_col", None) if hasattr(rf, "id_col") and isinstance(getattr(rf, "id_col"), str) else "event_id"
        dcol = getattr(rf, "depth_col", None) if hasattr(rf, "depth_col") and isinstance(getattr(rf, "depth_col"), str) else "ref_depth_km"
        if id_col not in R.columns or dcol not in R.columns:
            return [CheckResult("SCORE_ABSOLUTE", "error", les_abs, "critical",
                                message=f"reference {rf.ref_id}: needs columns {id_col} and {dcol}")]
        R = R.rename(columns={id_col: "event_id", dcol: "_ref_z"})
        R["event_id"] = R["event_id"].astype(str)
        indep = _truthy(rf.independent)
        sigma = float(rf.sigma_km) if pd.notna(rf.sigma_km) else np.nan
        datum = str(rf.datum).strip().lower()
        if datum not in ("sea_level", "surface"):
            ref_notes.append(f"{rf.ref_id}: datum '{datum}' is not settled; not scored (settle it from the full text)")
        if not np.isfinite(sigma) or sigma <= 0:
            ref_notes.append(f"{rf.ref_id}: no 68 % depth error given; not scored")
        for s in steps.itertuples():
            c = cats[s.step]
            if fixed is not None and s.role == "chain":
                c = c[c["event_id"].isin(fixed)]
            m = c.merge(R[["event_id", "_ref_z"] + (["surface_km"] if "surface_km" in R.columns else [])],
                        on="event_id", how="inner").merge(strata, on="event_id", how="left")
            if not len(m):
                continue
            elev = m["surface_km"].to_numpy(float) if "surface_km" in m.columns else m["_elev"].to_numpy(float)
            zr = _to_bsl(m["_ref_z"].to_numpy(float), datum, elev)
            m["_off"] = m["_z_bsl"].to_numpy(float) - zr
            m = m[np.isfinite(m["_off"])]
            m["region"] = m["region"].fillna("outside_strata")
            groups = [("all", "all", m.groupby("region"))]
            for k in kinds:
                groups.append((k, None, m.groupby(["region", k])))
            for kind, lab, gb in groups:
                for key, g in gb:
                    region = key if kind == "all" else key[0]
                    label = "all" if kind == "all" else key[1]
                    off = g["_off"].to_numpy(float)
                    n = len(off)
                    med = float(np.median(off)) if n else np.nan
                    nmin = n_min if kind == "all" else n_min_stratum
                    ok = np.isfinite(sigma) and sigma > 0 and datum in ("sea_level", "surface")
                    bd = ("insufficient" if n < nmin else band(abs(med), k_pass * sigma, k_hard * sigma)) if ok else "not_scored"
                    rows.append(dict(step_order=s.step_order, step=s.step, role=s.role, ref_id=rf.ref_id,
                                     ref_type=rf.ref_type, independent=indep, sigma_km=sigma, region=region,
                                     stratum_kind=kind, stratum=label, n=n, median_offset_km=med,
                                     median_abs_km=float(np.median(np.abs(off))) if n else np.nan,
                                     p90_abs_km=float(np.percentile(np.abs(off), 90)) if n else np.nan,
                                     band_abs=bd))
    sc = pd.DataFrame(rows)
    if not len(sc):
        return [CheckResult("SCORE_ABSOLUTE", "error", les_abs, "critical",
                            message="no reference matched any step (check event ids)")]
    # chain regression
    sc["delta_abs_median_km"] = np.nan
    sc["band_regress"] = ""
    sc["beyond_sigma"] = False
    ch = sc[sc["role"] == "chain"].sort_values("step_order")
    key = ["ref_id", "region", "stratum_kind", "stratum"]
    for _, g in ch.groupby(key):
        g = g.sort_values("step_order")
        prev = None
        for idx, r in g.iterrows():
            if prev is not None and r["band_abs"] not in ("not_scored",) and r["n"] >= n_min:
                dlt = abs(r["median_offset_km"]) - abs(prev["median_offset_km"])
                sc.loc[idx, "delta_abs_median_km"] = dlt
                sc.loc[idx, "band_regress"] = band(dlt, regress_pass, regress_hard)
                sc.loc[idx, "beyond_sigma"] = bool(dlt > r["sigma_km"])
            prev = r
    last_order = chain["step_order"].iloc[-1]
    scored = sc[(sc["independent"]) & (sc["band_abs"] != "not_scored")]
    # SCORE_ABSOLUTE on the last chain step
    L = scored[(scored["role"] == "chain") & (scored["step_order"] == last_order)]
    bad = L[L["band_abs"].isin(["fail", "marginal"])]
    st_abs = "fail" if (L["band_abs"] == "fail").any() else ("warn" if len(bad) else ("pass" if len(L) else "error"))
    msg_abs = (f"Product '{chain['step'].iloc[-1]}': " + ("; ".join(
        f"{r.region}/{r.stratum_kind}={r.stratum} vs {r.ref_id}: median {r.median_offset_km:+.1f} km (n {r.n}, {r.band_abs})"
        for r in bad.sort_values("median_abs_km", ascending=False).head(12).itertuples())
        if len(bad) else "every scored region and stratum within its reference tolerance") +
        (". Notes: " + "; ".join(ref_notes) if ref_notes else ""))
    # SCORE_CHAIN
    C = scored[(scored["role"] == "chain") & (scored["band_regress"] != "")]
    flag = C[(C["band_regress"].isin(["marginal", "fail"])) | (C["beyond_sigma"])]
    first = None
    if len(flag):
        fo = int(flag["step_order"].min())
        first = dict(step_order=fo, step=str(flag.loc[flag["step_order"] == fo, "step"].iloc[0]),
                     rows=flag[flag["step_order"] == fo][key + ["delta_abs_median_km", "band_regress"]].to_dict("records"))
    st_chain = "fail" if (C["band_regress"] == "fail").any() else ("warn" if len(flag) else ("pass" if len(C) else "not_applicable"))
    msg_chain = (f"First step that moves away from the references: '{first['step']}' (order {first['step_order']}). "
                 "Repair it before anything is built on it." if first else
                 ("No chain step moves away from the references." if len(C) else "Fewer than two chain steps share references."))
    # SCORE_BASELINE
    base_rows = []
    for b in steps[steps["role"] == "baseline"]["step"]:
        A = scored[(scored["step"] == b) & (scored["stratum_kind"] == "all") & (scored["n"] >= n_min)]
        for r in A.itertuples():
            P = L[(L["ref_id"] == r.ref_id) & (L["region"] == r.region) & (L["stratum_kind"] == "all")]
            if not len(P):
                continue
            p_ = P.iloc[0]
            gap = float(p_["median_abs_km"] - r.median_abs_km)
            base_rows.append(dict(baseline=b, ref_id=r.ref_id, region=r.region, product_median_abs_km=p_["median_abs_km"],
                                  baseline_median_abs_km=r.median_abs_km, gap_km=gap, sigma_km=r.sigma_km,
                                  baseline_beats_product=bool(gap > r.sigma_km)))
    BT = pd.DataFrame(base_rows)
    if len(BT):
        beat = BT[BT["baseline_beats_product"]]
        st_base = "fail" if len(beat) else "pass"
        msg_base = ("Baseline beats the product by more than the reference error in: " + "; ".join(
            f"{r.region} vs {r.ref_id} ({r.product_median_abs_km:.1f} vs {r.baseline_median_abs_km:.1f} km)"
            for r in beat.itertuples()) + ". The product is wrong there; check whether the baseline agrees by "
            "construction (same model family as the reference)." if len(beat) else
            "No baseline beats the product by more than the reference error.")
    else:
        st_base, msg_base = "not_applicable", "No baseline step (role=baseline) was given; add a network-1D baseline."
    # SCORE_COVERAGE
    cov = []
    for reg, nev in region_n.items():
        R_ = L[(L["region"] == reg) & (L["stratum_kind"] == "all") & (L["n"] >= n_min)]
        types = sorted(set(R_["ref_type"]))
        status = "unvalidated" if not len(R_) else ("single_reference_type" if len(types) < 2 else "covered")
        cov.append(dict(region=reg, n_events=int(nev), n_refs=len(R_), ref_types=";".join(types), coverage=status))
    CV = pd.DataFrame(cov)
    unval = CV[CV["coverage"] == "unvalidated"]
    st_cov = "fail" if (unval["n_events"] >= fail_unvalidated_events).any() else (
        "warn" if (CV["coverage"] != "covered").any() else "pass")
    msg_cov = ("Regions with no independent reference (unvalidated, not passed): " + ", ".join(
        f"{r.region} ({r.n_events} events)" for r in unval.itertuples()) + ". " if len(unval) else "") + (
        "Regions with one reference type only: " + ", ".join(CV.loc[CV["coverage"] == "single_reference_type", "region"])
        + "." if (CV["coverage"] == "single_reference_type").any() else "")
    msg_cov = msg_cov or "Every region has at least two independent reference types."
    # region verdicts
    reg_rows = []
    for reg in region_n.index:
        LA_ = L[L["region"] == reg]
        worst_abs = max(LA_["band_abs"], key=lambda b: BAND_ORDER.get(b, 0)) if len(LA_) else "none"
        CR = C[C["region"] == reg]
        worst_reg = max(CR["band_regress"], key=lambda b: BAND_ORDER.get(b, 0)) if len(CR) else "none"
        beats = bool(len(BT) and BT[(BT["region"] == reg) & BT["baseline_beats_product"]].shape[0])
        covs = CV.loc[CV["region"] == reg, "coverage"].iloc[0]
        if covs == "unvalidated":
            v = "unvalidated"
        elif worst_abs == "fail" or worst_reg == "fail" or beats:
            v = "candidate_failing"
        elif worst_abs == "marginal" or worst_reg == "marginal":
            v = "explain_required"
        else:
            v = "passes_references"
        reg_rows.append(dict(region=reg, n_events=int(region_n[reg]), coverage=covs, worst_abs_band=worst_abs,
                             worst_regress_band=worst_reg, baseline_beats_product=beats, verdict=v))
    RV = pd.DataFrame(reg_rows)
    evid = []
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        for name, df in (("scorecard.csv", sc), ("regions.csv", RV), ("baseline.csv", BT), ("coverage.csv", CV)):
            p = Path(out_dir) / name
            df.to_csv(p, index=False)
            evid.append(str(p))
    out = [
        attach_details(CheckResult("SCORE_ABSOLUTE", st_abs, les_abs, "critical", value=len(bad),
                                   threshold=f"|median offset| <= {k_pass:g} x reference sigma (pass), <= {k_hard:g} x "
                                             f"(hard), per region and stratum (n >= {n_min} region, >= {n_min_stratum} stratum)",
                                   unit="rows", message=msg_abs, evidence=evid),
                       {"fixed_events": len(fixed) if fixed is not None else None, "notes": ref_notes}),
        attach_details(CheckResult("SCORE_CHAIN", st_chain, les_chain, "critical", value=first["step"] if first else None,
                                   threshold=f"no step moves |median offset| farther by > reference sigma (flag), "
                                             f"> {regress_pass:g} km (marginal), > {regress_hard:g} km (fail)",
                                   message=msg_chain, evidence=evid), {"first_step_moving_away": first}),
        CheckResult("SCORE_BASELINE", st_base, les_base, "critical", value=int(BT["baseline_beats_product"].sum()) if len(BT) else None,
                    threshold="product median |offset| <= baseline + reference sigma, per region and reference",
                    message=msg_base, evidence=evid),
        attach_details(CheckResult("SCORE_COVERAGE", st_cov, les_cov, "critical", value=len(unval),
                                   threshold=f">= 2 independent reference types per region with n >= {n_min}; a region "
                                             f"with >= {fail_unvalidated_events} events and none fails",
                                   unit="regions", message=msg_cov, evidence=evid),
                       {"regions": RV.to_dict("records")}),
    ]
    return out


# ----------------------------------------------------------------------------------------------
# B8 collect
# ----------------------------------------------------------------------------------------------
GATE_OF = {
    "DEPTH_ABOVE_SURFACE": "B1", "DEPTH_NO_CLAMP": "B1", "PHYS_DEEP_D90": "B1", "PHYS_DEEP_LIMIT": "B1",
    "PHYS_FLOOR_SHARE": "B1", "TTGRID_NEGATIVE": "B1", "MODEL_VPVS_BOUNDS": "B1", "MODEL_SHALLOW_FAST": "B1",
    "MODEL_CODE_BOUND": "B2", "FWD_TIMES": "B2", "ORIGIN_TIME": "B3",
    "DEPTH_START_DEPENDENCE": "B4", "DEPTH_JACKKNIFE": "B4", "LOCATE1D_JACKKNIFE": "B4",
    "LOCATE1D_SWAP_TEST": "B4", "DEPTH_MODEL_CONTROLLED": "B4",
    "SP_DEPTH": "B5", "SCORE_ABSOLUTE": "B5", "SCORE_BASELINE": "B5", "SCORE_COVERAGE": "B5",
    "DEPTH_STATION_TREND": "B5", "DEPTH_BIMODAL_OFFSET": "B5", "SCORE_CHAIN": "B6",
    "MODEL_START_SANITY": "M1", "MODEL_COLUMNS": "M1", "MODEL_HYPOCENTRE_SUPPORT": "M4",
}
# Check ids written by other skills carry a prefix: forward compare (method-selection) writes FORWARD_*,
# litpriors score --checks-json writes LITPRIOR_<check_id>. Model priors (MP-*) belong to M1, physical
# priors (P-PHYS*) to B1, catalog priors (CP-* and the rest) to B5.
GATE_PREFIX = [("FORWARD_", "B2"), ("LITPRIOR_MP-", "M1"), ("LITPRIOR_P-PHYS", "B1"), ("LITPRIOR_", "B5")]


def gate_of(check_id: str) -> str:
    """Gate for a check id: exact match first, then the longest matching prefix, else 'other'."""
    if check_id in GATE_OF:
        return GATE_OF[check_id]
    for pre, g in GATE_PREFIX:
        if check_id.startswith(pre):
            return g
    return "other"


GATE_ORDER = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "M1", "M4", "other"]
DEPTH_GATES = {"B1", "B2", "B3", "B4", "B5", "B6", "B7", "M1", "M4"}
EPICENTRE_GATES = {"B2", "B3", "B7"}


def collect(checks_dir, gates_yaml=None, out_dir=None) -> list[CheckResult]:
    """Merge saved JSON outputs into one acceptance table; a gate is blocking unless gates.yaml says otherwise."""
    les = ["EXP-058", "EXP-262", "EXP-244"]
    # sub-folders too: forward compare writes checks/forward/forward_check.json
    files = sorted(Path(checks_dir).rglob("*.json"))
    if not files:
        return [CheckResult("ACCEPTANCE", "error", les, "critical", message=f"no JSON outputs in {checks_dir}")]
    blocking = {}
    declared = False
    if gates_yaml and Path(gates_yaml).exists():
        import yaml
        g = yaml.safe_load(Path(gates_yaml).read_text()) or {}
        declared = bool(g.get("declared_at"))
        for k, v in (g.get("gates") or {}).items():
            blocking[str(k).split("_")[0]] = bool((v or {}).get("blocking", True))
    rows = []
    for f in files:
        try:
            obj = json.loads(f.read_text())
        except Exception as ex:
            rows.append(dict(file=str(f.relative_to(checks_dir)), gate="other", check_id="UNREADABLE", status="error",
                             message=str(ex)))
            continue
        checks = obj.get("checks") if isinstance(obj, dict) and "checks" in obj else [obj]
        for c in checks:
            if not isinstance(c, dict) or "status" not in c:
                continue
            cid = str(c.get("check_id", "?"))
            gate = gate_of(cid)
            rows.append(dict(file=str(f.relative_to(checks_dir)), gate=gate, check_id=cid, status=c.get("status"),
                             severity=c.get("severity", ""), value=json.dumps(to_jsonable(c.get("value"))),
                             threshold=c.get("threshold", ""), lessons=";".join(c.get("lesson_ids", []) or []),
                             blocking=blocking.get(gate, True), message=str(c.get("message", ""))[:400]))
    T = pd.DataFrame(rows)
    present = set(T["gate"])
    missing = [g for g in ("B1", "B2", "B3", "B4", "B5", "B6") if g not in present]
    gv = []
    for gname in GATE_ORDER:
        sub = T[T["gate"] == gname]
        if not len(sub):
            continue
        if (sub["status"] == "error").any():
            v = "error"
        elif (sub["status"] == "fail").any():
            v = "fail"
        elif (sub["status"] == "warn").any():
            v = "warn"
        else:
            v = "pass"
        gv.append(dict(gate=gname, verdict=v, blocking=bool(sub["blocking"].iloc[0]), n_checks=len(sub)))
    GV = pd.DataFrame(gv)
    blocked = GV[(GV["blocking"]) & (GV["verdict"].isin(["fail", "error"]))]["gate"].tolist() if len(GV) else []
    depth_ok = not any(g in DEPTH_GATES for g in blocked) and not any(g in missing for g in ("B1", "B4", "B5", "B6"))
    epi_ok = not any(g in EPICENTRE_GATES for g in blocked) and not any(g in missing for g in ("B2", "B3"))
    if not declared:
        product = "candidate"
        note = "gates.yaml missing or without declared_at: gates were not declared before scoring (B0)"
    elif blocked or missing:
        product = "candidate"
        note = f"blocking gates failed or errored: {blocked}; gates with no saved output: {missing}"
    else:
        product = "acceptable_for_named_uses_pending_skeptic_and_PI"
        note = "all blocking gates have outputs and none failed; B7 skeptic and the PI registration remain"
    uses = {"epicentre_time": "candidate" if not epi_ok or not declared else "may_proceed",
            "depth": "candidate" if not depth_ok or not declared else "per_region_see_scorecard"}
    evid = []
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(out_dir) / "acceptance.csv"
        T.to_csv(p, index=False)
        p2 = Path(out_dir) / "gate_verdicts.csv"
        GV.to_csv(p2, index=False)
        evid += [str(p), str(p2)]
    st = "pass" if product.startswith("acceptable") else "fail"
    r = CheckResult("ACCEPTANCE", st, les, "critical", value=product,
                    threshold="every blocking gate has outputs and none failed or errored; gates declared first",
                    message=f"{product}. {note}. Uses: {uses}. A failed blocking gate keeps the product a candidate; "
                            "only a recorded PI decision can make an exception.", evidence=evid)
    return [attach_details(r, {"gates": GV.to_dict("records") if len(GV) else [], "missing_gates": missing,
                               "blocked_gates": blocked, "uses": uses})]


# ----------------------------------------------------------------------------------------------
# selftest (planted truth)
# ----------------------------------------------------------------------------------------------
def selftest(keep: str | None = None) -> int:
    """Planted-truth tests. With keep=<dir>, the synthetic inputs stay there as format examples."""
    import xarray as xr

    rng = np.random.default_rng(1)
    failures = []

    def check(name, cond, info=""):
        if not cond:
            failures.append(f"{name}: {info}")

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(keep) if keep else Path(tmp)
        td.mkdir(parents=True, exist_ok=True)
        # surface: seafloor at -3 km west of -126, land at +0.5 km east
        lat = np.linspace(40, 50, 41)
        lon = np.linspace(-132, -120, 49)
        Z = np.where(lon[None, :] < -126, -3.0, 0.5) * np.ones((len(lat), 1))
        xr.Dataset({"elevation": (("lat", "lon"), Z * 1000.0)}, coords={"lat": lat, "lon": lon}).to_netcdf(td / "surf.nc")
        surf = load_grid2d(td / "surf.nc", "elevation", units="m")
        # catalog: ridge unit with events 9-15 km bsf (planted too deep), plate unit 3-8 km bsf, land 5-15
        n = 300
        def mk(unit, lo_, hi_, lonc, dmin):
            d_bsf = rng.uniform(lo_, hi_, n)
            e = -3.0 if lonc < -126 else 0.5
            return pd.DataFrame(dict(event_id=[f"{unit}{i}" for i in range(n)], lat=rng.uniform(44, 46, n),
                                     lon=np.full(n, lonc) + rng.uniform(-0.5, 0.5, n), depth_km=d_bsf - e,
                                     depth_datum="sea_level", unit=unit, dist_min_km=dmin(n)))
        cat = pd.concat([mk("ridge", 9, 15, -130, lambda k: rng.uniform(2, 10, k)),
                         mk("plate", 3, 8, -128, lambda k: rng.uniform(5, 60, k)),
                         mk("land", 5, 15, -122, lambda k: rng.uniform(2, 20, k))], ignore_index=True)
        bounds = pd.DataFrame([dict(unit="ridge", d90_bsf_pass_km=6, d90_bsf_hard_km=8, source="test"),
                               dict(unit="plate", d90_bsf_pass_km=12, d90_bsf_hard_km=15, source="test")])
        r = physical_deep(cat, surface=surf, bounds=bounds)
        check("physical-deep ridge fails", r[0].status == "fail", r[0].message)
        rec = {x["unit"]: x["band"] for x in r[0].details["per_unit"]}
        check("physical-deep plate passes", rec.get("plate") == "pass", rec)
        check("physical-deep land no bound", rec.get("land") == "no_bound", rec)
        # floor share: pin 5 % at the surface
        cat2 = cat.copy()
        k = int(0.05 * len(cat2))
        e = np.where(cat2["lon"] < -126, -3.0, 0.5)
        cat2.loc[: k - 1, "depth_km"] = -e[:k]
        r = floor_share(cat2, surface=surf)
        check("floor-share fails at 5 %", r[0].status == "fail", r[0].message)
        r = floor_share(cat, surface=surf)
        check("floor-share passes clean", r[0].status == "pass", r[0].message)
        # ttgrid-scan: NonLinLoc-like grid with one negative node
        g = rng.uniform(0.1, 30, 4 * 5 * 6).astype("<f4")
        g.tofile(td / "a.P.STA.time.buf")
        (td / "a.P.STA.time.hdr").write_text("4 5 6 0 0 0 1 1 1 TIME FLOAT\nSTA 0 0 0\n")
        g2 = g.copy()
        g2[7] = -0.12
        g2.tofile(td / "b.S.STA.time.buf")
        (td / "b.S.STA.time.hdr").write_text("4 5 6 0 0 0 1 1 1 TIME FLOAT\nSTA 0 0 0\n")
        r = ttgrid_scan([str(td / "*.buf")])
        check("ttgrid-scan finds the negative node", r[0].status == "fail" and r[0].value == 1, r[0].message)
        r = ttgrid_scan([str(td / "a.*.buf")])
        check("ttgrid-scan clean grid passes", r[0].status == "pass", r[0].message)
        # model-sanity
        z = np.arange(-4, 40, 1.0)
        mla = np.linspace(43, 47, 9)
        mlo = np.linspace(-131, -121, 21)
        vp = np.broadcast_to(np.interp(z, [-4, 0, 10, 40], [1.5, 4.0, 7.0, 8.0])[:, None, None], (len(z), 9, 21)).copy()
        vs = vp / 1.8
        vp[8, 4, 2] = 7.6      # z = 4 km bsl under a seafloor at 3 km bsl: mantle-like Vp 1 km below it
        vs[10, 4, 10] = vp[10, 4, 10] / 1.3
        vp[30, 4, 15] = 8.7
        xr.Dataset({"Vp": (("depth", "latitude", "longitude"), vp), "Vs": (("depth", "latitude", "longitude"), vs)},
                   coords={"depth": z, "latitude": mla, "longitude": mlo}).to_netcdf(td / "m.nc")
        r = model_sanity(td / "m.nc", vs_var="Vs", surface=surf, clips={"Vp": 8.7})
        d = {x.check_id: x for x in r}
        check("model-sanity Vp/Vs fails", d["MODEL_VPVS_BOUNDS"].status == "fail", d["MODEL_VPVS_BOUNDS"].message)
        check("model-sanity one shallow fast node warns", d["MODEL_SHALLOW_FAST"].status == "warn",
              d["MODEL_SHALLOW_FAST"].message)
        check("model-sanity clip warns", d["MODEL_CODE_BOUND"].status == "warn", d["MODEL_CODE_BOUND"].message)
        vp2 = vp.copy()
        vp2[4:12, :, :12] = 7.6          # a fast top over half the grid: an absorbed origin-time error
        xr.Dataset({"Vp": (("depth", "latitude", "longitude"), vp2), "Vs": (("depth", "latitude", "longitude"), vs)},
                   coords={"depth": z, "latitude": mla, "longitude": mlo}).to_netcdf(td / "m2.nc")
        r = model_sanity(td / "m2.nc", vs_var="Vs", surface=surf)
        d2 = {x.check_id: x for x in r}
        check("model-sanity widespread shallow fast fails", d2["MODEL_SHALLOW_FAST"].status == "fail",
              d2["MODEL_SHALLOW_FAST"].message)
        cat_tr = pd.DataFrame({"lat": mla[:, None].repeat(12, 1).ravel(), "lon": np.tile(mlo[:12], 9),
                               "depth_km": 5.0, "unit_type": "transform"})
        r = model_sanity(td / "m2.nc", vs_var="Vs", surface=surf, catalog=cat_tr)
        d3 = {x.check_id: x for x in r}
        check("model-sanity shallow fast under transform events warns", d3["MODEL_SHALLOW_FAST"].status == "warn",
              d3["MODEL_SHALLOW_FAST"].message)
        # model-columns: an oceanic column with a slow top and a Moho passes; a continental-rule column fails
        zc = np.arange(-1.0, 45.0, 0.5)
        good_vp = np.interp(zc, [-1, 2.99, 3.0, 3.5, 3.51, 5.0, 9.49, 9.5, 45], [1.5, 1.5, 1.8, 2.2, 4.5, 6.0, 6.9, 8.0, 8.2])
        good_vs = np.where(zc < 3.0, 0.0, np.interp(zc, [3.0, 3.5, 3.51, 9.49, 9.5, 45], [0.4, 0.7, 2.5, 3.9, 4.6, 4.7]))
        bad_vp = np.interp(zc, [-1, 2.99, 3.0, 20.0, 20.5, 45], [1.5, 1.5, 5.6, 7.0, 7.6, 8.0])
        bad_vs = np.where(zc < 3.0, 0.0, bad_vp / 1.76)
        VPc = np.stack([np.tile(good_vp[:, None], (1, 3)), np.tile(bad_vp[:, None], (1, 3))], axis=1)
        VSc = np.stack([np.tile(good_vs[:, None], (1, 3)), np.tile(bad_vs[:, None], (1, 3))], axis=1)
        xr.Dataset({"Vp": (("depth", "latitude", "longitude"), VPc), "Vs": (("depth", "latitude", "longitude"), VSc)},
                   coords={"depth": zc, "latitude": [45.0, 46.0], "longitude": [-130.0, -129.5, -129.0]}
                   ).to_netcdf(td / "cols.nc")
        ref = _column_values(zc, good_vp, good_vs, 3.0, "linear")
        site_rows = []
        for site, la_ in (("good", 45.0), ("bad", 46.0)):
            for q in ("tP10", "tS10"):
                v = ref[q]
                site_rows.append(dict(site=site, lat=la_, lon=-129.5, quantity=q, pass_lo=0.85 * v, pass_hi=1.15 * v,
                                      hard_lo=0.7 * v, hard_hi=1.3 * v, **{"class": "STOP"}, source="test"))
            site_rows.append(dict(site=site, lat=la_, lon=-129.5, quantity="moho75", pass_lo=3.6, pass_hi=11.1,
                                  hard_lo=1.1, hard_hi=13.6, **{"class": "STOP"}, source="test"))
            site_rows.append(dict(site=site, lat=la_, lon=-129.5, quantity="vp10", pass_lo=7.55, pass_hi=np.nan,
                                  hard_lo=7.25, hard_hi=np.nan, **{"class": "STOP"}, source="test"))
        pd.DataFrame(site_rows).to_csv(td / "sites.csv", index=False)
        r = model_columns(td / "cols.nc", pd.read_csv(td / "sites.csv"), vs_var="Vs", surface=surf)
        verd = {(x["site"], x["quantity"]): x["verdict"] for x in r[0].details["rows"]}
        check("model-columns fails the continental column", r[0].status == "fail"
              and verd[("bad", "moho75")] == "fail", verd)
        check("model-columns passes the oceanic column", all(verd[("good", q)] in ("pass", "marginal")
              for q in ("tP10", "tS10", "moho75", "vp10")) and verd[("good", "moho75")] == "pass", verd)
        far = pd.read_csv(td / "sites.csv")
        far.loc[far["site"] == "bad", "lat"] = 58.0          # a site of another region: never scored on the edge column
        r = model_columns(td / "cols.nc", far, vs_var="Vs", surface=surf)
        check("model-columns refuses a site outside the grid", r[0].status == "error" and "outside" in r[0].message,
              r[0].message)
        lon360 = xr.open_dataset(td / "cols.nc")
        lon360 = lon360.assign_coords(longitude=lon360["longitude"].values + 360.0)
        lon360.to_netcdf(td / "cols360.nc")
        r = model_columns(td / "cols360.nc", pd.read_csv(td / "sites.csv"), vs_var="Vs", surface=surf)
        check("model-columns reads a 0-360 longitude grid", r[0].status == "fail"
              and {x["site"] for x in r[0].details["rows"]} == {"good", "bad"}, r[0].message)
        # fwdcheck: S error growing with distance (segment-floor-like), P clean
        dist = rng.uniform(1, 300, 4000)
        ph = np.where(np.arange(4000) % 2 == 0, "P", "S")
        tref = dist / np.where(ph == "P", 6.5, 3.7)
        noise = rng.normal(0, 0.004, 4000)
        tcode = tref + noise + np.where(ph == "S", 0.0025 * dist, 0.0)
        pd.DataFrame(dict(phase=ph, distance_km=dist, t_code=tcode, t_ref=tref)).to_csv(td / "fwd_times.csv", index=False)
        r = fwdcheck(pd.DataFrame(dict(phase=ph, distance_km=dist, t_code=tcode, t_ref=tref)))
        check("fwdcheck flags the S drift", r[0].status == "fail" and r[0].details["trend"]["S"]["band"] == "fail", r[0].message)
        r = fwdcheck(pd.DataFrame(dict(phase=ph, distance_km=dist, t_code=tref + noise, t_ref=tref)))
        check("fwdcheck clean passes", r[0].status == "pass", r[0].message)
        # origin: half the events carry a 1.8 s origin error
        ev = np.repeat(np.arange(200), 8)
        resid = rng.normal(0, 0.05, len(ev)) + np.where(ev < 100, 1.8, 0.0)
        pd.DataFrame(dict(event_id=ev, residual_s=resid)).to_csv(td / "residuals.csv", index=False)
        r = origin_check(pd.DataFrame(dict(event_id=ev, residual_s=resid)))
        check("origin flags absorbed timing", r[0].status == "fail" and abs(r[0].value - 0.5) < 0.05, r[0].message)
        # stability: start test, 30 % of events keep 70 % of the shift
        rows = []
        for i in range(200):
            base = 8.0
            keep = 0.7 if i < 60 else 0.05
            for o in (-5.0, 5.0):
                rows.append(dict(event_id=i, start_offset_km=o, depth_km=base + keep * o, base_depth_km=base,
                                 sig_z_km=0.5, unit="plate" if i % 2 else "ridge", dist_min_km=40 if i < 60 else 5))
        st = pd.DataFrame(rows)
        st.to_csv(td / "starts.csv", index=False)
        r = stability(st, kind="start", fail_share=0.2)
        check("stability flags start-held events", r[0].status == "fail" and abs(r[0].value - 0.3) < 0.01, r[0].message)
        r = stability(st[st["start_offset_km"] > 0], kind="start")
        check("stability refuses one-sided starts", r[0].status == "error", r[0].message)
        # sp-depth: synthetic S-P from a slow-top model; catalog 6 km too deep for half the events
        from seismo_agents.locate1d import model_from_frame, first_arrival
        mdf = pd.DataFrame(dict(depth_km=[0.0, 3.0, 3.5, 5.0, 9.5], vp=[1.5, 2.2, 5.0, 6.8, 8.0],
                                vs=[0.0, 0.6, 2.7, 3.8, 4.5]))
        mp, ms = model_from_frame(mdf, "P"), model_from_frame(mdf, "S")
        rows_sp, rows_cat = [], []
        for i in range(60):
            zt = 4.0 + (i % 6)
            x = 0.5 + (i % 9) * 0.5
            sp = float(first_arrival(ms, zt, 3.0, [x])[0][0] - first_arrival(mp, zt, 3.0, [x])[0][0])
            rows_sp.append(dict(event_id=f"e{i}", station="OBS1", s_minus_p_s=sp, epi_dist_km=x, station_depth_km=3.0))
            rows_cat.append(dict(event_id=f"e{i}", depth_km=zt + (6.0 if i % 4 else 0.0), depth_datum="sea_level"))
        pd.DataFrame(rows_sp).to_csv(td / "sp_times.csv", index=False)
        mdf.to_csv(td / "local_1d.csv", index=False)
        pd.DataFrame(rows_cat).to_csv(td / "sp_catalog.csv", index=False)
        r = sp_depth(pd.DataFrame(rows_sp), mdf, catalog=pd.DataFrame(rows_cat))
        check("sp-depth recovers depths and flags the deep catalog", r[0].status == "fail"
              and r[0].details["median_abs_diff_km"] > 2.0, r[0].message)
        cat_ok = pd.DataFrame(rows_cat).assign(depth_km=lambda d: [4.0 + (i % 6) for i in range(60)])
        r = sp_depth(pd.DataFrame(rows_sp), mdf, catalog=cat_ok)
        check("sp-depth exact catalog passes", r[0].status == "pass" and r[0].value < 0.1, r[0].message)
        # scorecard: chain parent -> step1 deepens plate far events by 10 km -> step2 similar; baseline good;
        # land has only a non-independent reference
        base_cat = cat[["event_id", "lat", "lon", "depth_km", "depth_datum", "unit", "dist_min_km"]].copy()
        truth = base_cat["depth_km"].to_numpy()
        steps_rows = []
        for order, name, role, shift_far in ((1, "parent", "chain", 0.0), (2, "first_3d", "chain", 10.0),
                                             (3, "model_v2", "chain", 10.5), (4, "network_1d", "baseline", 0.5)):
            c = base_cat.copy()
            far = (c["unit"] == "plate") & (c["dist_min_km"] > 20)
            c["depth_km"] = truth + rng.normal(0, 0.5, len(c)) + np.where(far, shift_far, 0.0)
            c.to_csv(td / f"{name}.csv", index=False)
            steps_rows.append(dict(step_order=order, step=name, path=f"{name}.csv", role=role))
        pd.DataFrame(steps_rows).to_csv(td / "steps.csv", index=False)
        sea = base_cat["unit"] != "land"
        obs = pd.DataFrame(dict(event_id=base_cat.loc[sea, "event_id"], ref_depth_km=truth[sea] + rng.normal(0, 0.8, sea.sum())))
        obs.to_csv(td / "obs.csv", index=False)
        mt_idx = base_cat.index[(base_cat["unit"] == "plate")][:120]
        mt = pd.DataFrame(dict(event_id=base_cat.loc[mt_idx, "event_id"], ref_depth_km=truth[mt_idx] + rng.normal(0, 2, len(mt_idx))))
        mt.to_csv(td / "mt.csv", index=False)
        rid = base_cat.index[(base_cat["unit"] == "ridge")][:100]
        sp = pd.DataFrame(dict(event_id=base_cat.loc[rid, "event_id"], ref_depth_km=truth[rid] + rng.normal(0, 0.7, len(rid))))
        sp.to_csv(td / "sp.csv", index=False)
        land = base_cat.index[base_cat["unit"] == "land"]
        net = pd.DataFrame(dict(event_id=base_cat.loc[land, "event_id"], ref_depth_km=truth[land]))
        net.to_csv(td / "net.csv", index=False)
        pd.DataFrame([dict(ref_id="obs_local", ref_type="obs_catalog", path="obs.csv", datum="sea_level", sigma_km=1.0, independent=True),
                      dict(ref_id="mt", ref_type="mt_centroid", path="mt.csv", datum="sea_level", sigma_km=3.0, independent=True),
                      dict(ref_id="sp", ref_type="sp_depth", path="sp.csv", datum="sea_level", sigma_km=1.0, independent=True),
                      dict(ref_id="netcat", ref_type="network", path="net.csv", datum="sea_level", sigma_km=2.0, independent=False)]
                     ).to_csv(td / "refs.csv", index=False)
        r = scorecard(pd.read_csv(td / "steps.csv"), pd.read_csv(td / "refs.csv"), base_dir=td, out_dir=td / "out")
        d = {x.check_id: x for x in r}
        check("scorecard absolute fails on plate", d["SCORE_ABSOLUTE"].status == "fail", d["SCORE_ABSOLUTE"].message)
        fs = d["SCORE_CHAIN"].details["first_step_moving_away"]
        check("scorecard names first_3d", fs is not None and fs["step"] == "first_3d", d["SCORE_CHAIN"].message)
        check("scorecard baseline beats product", d["SCORE_BASELINE"].status == "fail", d["SCORE_BASELINE"].message)
        regs = {x["region"]: x["verdict"] for x in d["SCORE_COVERAGE"].details["regions"]}
        check("scorecard land unvalidated", regs.get("land") == "unvalidated", regs)
        check("scorecard plate candidate_failing", regs.get("plate") == "candidate_failing", regs)
        check("scorecard ridge passes", regs.get("ridge") == "passes_references", regs)
        # collect: scorecard failures keep the product a candidate; undeclared gates too
        cdir = td / "checks"
        cdir.mkdir(exist_ok=True)
        payload = {"checks": [dict(x.to_dict(), details=None) for x in r]}
        (cdir / "scorecard.json").write_text(json.dumps(to_jsonable(payload)))
        (td / "gates.yaml").write_text("declared_at: '2026-01-01T00:00:00-08:00'\ngates:\n  B5_references: {blocking: true}\n")
        rc = collect(cdir, td / "gates.yaml")
        check("collect keeps a failing product a candidate", rc[0].value == "candidate", rc[0].message)
        rc = collect(cdir, None)
        check("collect refuses undeclared gates", rc[0].value == "candidate" and "B0" in rc[0].message, rc[0].message)
        # collect reads sub-folders and maps prefixed ids: a failing forward check in checks/forward/ fails B2
        (cdir / "forward").mkdir(exist_ok=True)
        (cdir / "forward" / "forward_check.json").write_text(json.dumps({"checks": [
            dict(check_id="FORWARD_BIAS_S", status="fail", severity="critical", lesson_ids=["EXP-212"]),
            dict(check_id="FORWARD_BIAS_P", status="pass", severity="critical", lesson_ids=["EXP-212"])]}))
        (cdir / "literature_checks.json").write_text(json.dumps({"checks": [
            dict(check_id="LITPRIOR_MP-JDF-moho", status="pass", severity="critical"),
            dict(check_id="LITPRIOR_P-PHYS-02@axial", status="pass", severity="critical"),
            dict(check_id="LITPRIOR_CP-GO-1", status="warn", severity="major")]}))
        rc = collect(cdir, td / "gates.yaml")
        gv = {g["gate"]: g["verdict"] for g in rc[0].details["gates"]}
        check("collect maps checks/forward/ FORWARD_BIAS_S to a failing B2", gv.get("B2") == "fail", gv)
        check("collect maps LITPRIOR ids to M1, B1 and B5",
              gate_of("LITPRIOR_MP-JDF-moho") == "M1" and gate_of("LITPRIOR_P-PHYS-02@axial") == "B1"
              and gate_of("LITPRIOR_CP-GO-1") == "B5" and "B2" in rc[0].details["blocked_gates"], gv)
    out = {"selftest": "pass" if not failures else "fail", "failures": failures}
    print(json.dumps(out, indent=2))
    return EXIT_OK if not failures else EXIT_FAIL


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def _clips(s: str | None) -> dict | None:
    if not s:
        return None
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="validate_gates", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("physical-deep", help="lower-side physical bounds per unit (B1)")
    p.add_argument("catalog")
    add_surface_args(p)
    p.add_argument("--unit-col", default="unit")
    p.add_argument("--bounds", help="CSV: unit, d90_bsf_pass_km, d90_bsf_hard_km, source")
    p.add_argument("--limit-grid", help="2-D grid of a limit depth (km, positive down), e.g. an isotherm")
    p.add_argument("--limit-var")
    p.add_argument("--limit-datum", default="sea_level", choices=["sea_level", "surface"])
    p.add_argument("--share-pass", type=float, default=0.05)
    p.add_argument("--share-hard", type=float, default=0.10)
    p.add_argument("--n-min", type=int, default=30)
    p.add_argument("--out-dir")

    p = sub.add_parser("floor-share", help="events pinned at the solid surface (B1)")
    p.add_argument("catalog")
    add_surface_args(p)
    p.add_argument("--unit-col", default="unit")
    p.add_argument("--tol", type=float, default=0.05, help="km")
    p.add_argument("--pass-max", type=float, default=0.01)
    p.add_argument("--hard-max", type=float, default=0.03)
    p.add_argument("--out-dir")

    p = sub.add_parser("ttgrid-scan", help="negative nodes in travel-time grids (B1)")
    p.add_argument("grids", nargs="+", help="glob patterns (quote them)")
    p.add_argument("--var")
    p.add_argument("--tol", type=float, default=0.0, help="s")
    p.add_argument("--out-dir")

    p = sub.add_parser("model-sanity", help="model nodes under the events (B1, C3)")
    p.add_argument("--model", required=True)
    p.add_argument("--vp", default="Vp")
    p.add_argument("--vs")
    p.add_argument("--vpvs")
    p.add_argument("--surface")
    p.add_argument("--surface-var")
    p.add_argument("--surface-units", default="auto", choices=["auto", "m", "km"])
    p.add_argument("--catalog", help="restrict to columns under these events")
    p.add_argument("--vpvs-warn", type=float, default=1.5)
    p.add_argument("--vpvs-fail", type=float, default=float(np.sqrt(2.0)))
    p.add_argument("--shallow-km", type=float, default=3.0)
    p.add_argument("--shallow-vp", type=float, default=7.0)
    p.add_argument("--shallow-fail-share", type=float, default=0.01,
                   help="fail when more than this share of the checked shallow nodes is fast (proposed)")
    p.add_argument("--warn-units", default="transform",
                   help="comma list of unit types whose columns only warn (catalog column unit_type)")
    p.add_argument("--clip", help="code bounds, e.g. Vp=8.7,Vs=0.8")
    p.add_argument("--res-var")
    p.add_argument("--res-threshold", type=float)
    p.add_argument("--out-dir")

    p = sub.add_parser("model-columns", help="model columns at sites against published local columns (M1)")
    p.add_argument("--model", required=True)
    p.add_argument("--sites", required=True,
                   help="CSV: site, lat, lon, quantity (tP10|tS10|moho75|vp10|top05), pass_lo, pass_hi, hard_lo, "
                        "hard_hi, class (STOP|EXPLAIN|DIAGNOSTIC|CONTEXT), source")
    p.add_argument("--vp", default="Vp")
    p.add_argument("--vs")
    p.add_argument("--surface", required=True)
    p.add_argument("--surface-var")
    p.add_argument("--surface-units", default="auto", choices=["auto", "m", "km"])
    p.add_argument("--out-dir")

    p = sub.add_parser("fwdcheck", help="forward times against exact or independent times (B2)")
    p.add_argument("table", help="CSV: phase, distance_km, t_code, t_ref [station, event_id, source_depth_km]")
    p.add_argument("--dist-edges", default="0,10,25,50,100,200,400")
    p.add_argument("--tol-p-median", type=float, default=0.02)
    p.add_argument("--tol-p-p95", type=float, default=0.05)
    p.add_argument("--s-factor", type=float, default=1.75)
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--ref-kind", default="exact_1d", help="exact_1d | independent_code | refined_grid")
    p.add_argument("--out-dir")

    p = sub.add_parser("origin", help="origin times that do not belong to the model (B3)")
    p.add_argument("residuals", help="CSV: event_id, residual_s [unit]")
    p.add_argument("--shifts", help="CSV: event_id, ot_shift_s (refit minus source origin)")
    p.add_argument("--tol", type=float, default=0.1)
    p.add_argument("--max-share", type=float, default=0.05)
    p.add_argument("--n-min-picks", type=int, default=4)
    p.add_argument("--unit-col", default="unit")
    p.add_argument("--out-dir")

    p = sub.add_parser("stability", help="start test or nearest-station jackknife (B4)")
    p.add_argument("table", help="CSV: event_id, depth_km, base_depth_km [start_offset_km, sig_z_km, unit, dist_min_km]")
    p.add_argument("--kind", choices=["start", "jackknife"], default="start")
    p.add_argument("--min-km", type=float, default=2.0)
    p.add_argument("--k-sigma", type=float, default=2.0)
    p.add_argument("--retain-max", type=float, default=0.5)
    p.add_argument("--unit-col", default="unit")
    p.add_argument("--dist-edges", default="15,30")
    p.add_argument("--fail-share", type=float)
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--out-dir")

    p = sub.add_parser("sp-depth", help="depth from S-P at the nearest station in a local 1-D model (B5c)")
    p.add_argument("table", help="CSV: event_id, station, s_minus_p_s, epi_dist_km, station_depth_km (bsl)")
    p.add_argument("--model", required=True, help="CSV: depth_km, vp, vs (published local model)")
    p.add_argument("--model-datum", default="sea_level", choices=["sea_level", "surface"])
    p.add_argument("--catalog", help="catalog to compare (event_id, depth_km below sea level)")
    p.add_argument("--max-dist", type=float, default=5.0)
    p.add_argument("--tol", type=float, default=2.0)
    p.add_argument("--unit-col", default="unit")
    p.add_argument("--out-dir")

    p = sub.add_parser("scorecard", help="chain steps against fixed references by region (B5, B6)")
    p.add_argument("--steps", required=True, help="CSV: step_order, step, path, role (chain|baseline)")
    p.add_argument("--refs", required=True, help="CSV: ref_id, ref_type, path, datum, sigma_km, independent [id_col, depth_col]")
    p.add_argument("--unit-col", default="unit")
    p.add_argument("--dist-edges", default="15,30")
    p.add_argument("--mag-col")
    p.add_argument("--mag-edges")
    p.add_argument("--prov-col", help="velocity-model provenance label column (strata by model source)")
    p.add_argument("--surface")
    p.add_argument("--surface-var")
    p.add_argument("--surface-units", default="auto", choices=["auto", "m", "km"])
    p.add_argument("--surface-col", default="surface_km")
    p.add_argument("--datum", choices=["sea_level", "surface"], help="override our catalogs' depth_datum")
    p.add_argument("--n-min", type=int, default=10)
    p.add_argument("--n-min-stratum", type=int, default=20)
    p.add_argument("--k-pass", type=float, default=2.0)
    p.add_argument("--k-hard", type=float, default=4.0)
    p.add_argument("--regress-pass", type=float, default=3.0)
    p.add_argument("--regress-hard", type=float, default=6.0)
    p.add_argument("--all-events", action="store_true", help="do not restrict chain steps to common events")
    p.add_argument("--fail-unvalidated-events", type=int, default=1000)
    p.add_argument("--out-dir")

    p = sub.add_parser("collect", help="merge saved check outputs into acceptance.csv and gate verdicts (B8)")
    p.add_argument("checks_dir", help="folder of saved JSON outputs (one per command)")
    p.add_argument("--gates", help="gates.yaml (blocking flags, declared_at)")
    p.add_argument("--out-dir")

    p = sub.add_parser("selftest", help="planted-truth tests")
    p.add_argument("--keep", help="write the synthetic inputs (format examples) to this directory")
    a = ap.parse_args(argv)

    try:
        if a.cmd == "selftest":
            sys.exit(selftest(a.keep))
        if a.cmd == "physical-deep":
            cat = read_table(a.catalog)
            surf = load_surface(a, cat)
            lim = load_grid2d(a.limit_grid, a.limit_var, units="km", positive="up") if a.limit_grid else None
            emit(physical_deep(cat, surface=surf, surface_col=a.surface_col, datum=a.datum, unit_col=a.unit_col,
                               bounds=read_table(a.bounds) if a.bounds else None, limit=lim, limit_datum=a.limit_datum,
                               share_pass=a.share_pass, share_hard=a.share_hard, n_min=a.n_min, out_dir=a.out_dir))
        if a.cmd == "floor-share":
            cat = read_table(a.catalog)
            emit(floor_share(cat, surface=load_surface(a, cat), surface_col=a.surface_col, datum=a.datum,
                             unit_col=a.unit_col, tol_km=a.tol, pass_max=a.pass_max, hard_max=a.hard_max,
                             out_dir=a.out_dir))
        if a.cmd == "ttgrid-scan":
            emit(ttgrid_scan(a.grids, a.var, a.tol, a.out_dir))
        if a.cmd == "model-sanity":
            cat = read_table(a.catalog) if a.catalog else None
            surf = load_grid2d(a.surface, a.surface_var, units=a.surface_units) if a.surface else None
            emit(model_sanity(a.model, vp_var=a.vp, vs_var=a.vs, vpvs_var=a.vpvs, surface=surf, catalog=cat,
                              vpvs_warn=a.vpvs_warn, vpvs_fail=a.vpvs_fail, shallow_km=a.shallow_km,
                              shallow_vp=a.shallow_vp, clips=_clips(a.clip), res_var=a.res_var,
                              res_threshold=a.res_threshold, out_dir=a.out_dir,
                              shallow_fail_share=a.shallow_fail_share,
                              warn_unit_types=tuple(u for u in (a.warn_units or "").split(",") if u)))
        if a.cmd == "model-columns":
            emit(model_columns(a.model, read_table(a.sites), vp_var=a.vp, vs_var=a.vs,
                               surface=load_grid2d(a.surface, a.surface_var, units=a.surface_units),
                               out_dir=a.out_dir))
        if a.cmd == "fwdcheck":
            emit(fwdcheck(read_table(a.table), dist_edges=parse_edges(a.dist_edges), tol_p_median=a.tol_p_median,
                          tol_p_p95=a.tol_p_p95, s_factor=a.s_factor, n_min=a.n_min, ref_kind=a.ref_kind,
                          out_dir=a.out_dir))
        if a.cmd == "origin":
            emit(origin_check(read_table(a.residuals), tol_s=a.tol, max_share=a.max_share,
                              n_min_picks=a.n_min_picks, unit_col=a.unit_col,
                              shifts=read_table(a.shifts) if a.shifts else None, out_dir=a.out_dir))
        if a.cmd == "stability":
            emit(stability(read_table(a.table), kind=a.kind, min_km=a.min_km, k_sigma=a.k_sigma,
                           retain_max=a.retain_max, unit_col=a.unit_col, dist_edges=parse_edges(a.dist_edges),
                           fail_share=a.fail_share, n_min=a.n_min, out_dir=a.out_dir))
        if a.cmd == "sp-depth":
            emit(sp_depth(read_table(a.table), pd.read_csv(a.model), model_datum=a.model_datum,
                          max_dist_km=a.max_dist, tol_km=a.tol, unit_col=a.unit_col,
                          catalog=read_table(a.catalog) if a.catalog else None, out_dir=a.out_dir))
        if a.cmd == "collect":
            emit(collect(a.checks_dir, a.gates, a.out_dir))
        if a.cmd == "scorecard":
            sp = Path(a.steps)
            surf = load_grid2d(a.surface, a.surface_var, units=a.surface_units) if a.surface else None
            emit(scorecard(read_table(sp), read_table(a.refs), base_dir=sp.parent, unit_col=a.unit_col,
                           dist_edges=parse_edges(a.dist_edges), mag_col=a.mag_col,
                           mag_edges=parse_edges(a.mag_edges) if a.mag_edges else None, prov_col=a.prov_col,
                           surface=surf, surface_col=a.surface_col, our_datum=a.datum, n_min=a.n_min,
                           n_min_stratum=a.n_min_stratum, k_pass=a.k_pass, k_hard=a.k_hard,
                           regress_pass=a.regress_pass, regress_hard=a.regress_hard, common_only=not a.all_events,
                           fail_unvalidated_events=a.fail_unvalidated_events, out_dir=a.out_dir))
    except SystemExit:
        raise
    except Exception as ex:  # could not run: error, never pass
        print(json.dumps({"checks": [{"check_id": a.cmd, "status": "error", "message": f"{type(ex).__name__}: {ex}"}],
                          "verdict": "block"}, indent=2))
        sys.exit(EXIT_ERROR)


if __name__ == "__main__":
    main()
