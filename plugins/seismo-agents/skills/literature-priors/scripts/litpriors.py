#!/usr/bin/env python3
"""Literature-priors gate tools (skill `literature-priors`).

Score a velocity model and a catalog against numbers taken from full-text publications.

Commands (each prints one JSON object; exit 0: ran, nothing blocks; 2: ran and a STOP fired, a
check could not be evaluated (WAIT) or the input table is invalid; 1: could not run):

  validate <priors.csv> [--checks checks.csv]
      Schema and evidence checks of a priors table (and of its machine-readable checks table):
      ids, classes, datum, locator, source level (never memory), windows that parse.
  debt <priors.csv> --bib refs.bib [--bib more.bib]
      Bibliography entries whose first author and year appear in no priors row: cited, never
      extracted (ledger EXP-184).
  columns <model.nc> --checks checks.csv --out metrics_model.csv [--surface topo.nc]
          [--vp Vp] [--vs Vs]
      Model-column metrics at the sites of the `model` checks: vertical one-way P and S times
      from the seafloor, depth of the first Vp >= v, Vp at a depth below the seafloor, mean Vp/Vs
      of the top. Reports the spread over sampling variants (column: bilinear or nearest;
      seafloor: surface grid or the model's first rock node; top cell: linear, step, or as rock).
  catalog <catalog.csv|parquet> --checks checks.csv --out metrics_catalog.csv
          [--surface topo.nc] [--pairs CHECK_ID=pairs.csv ...] [--context context.csv]
      Catalog metrics of the `catalog` checks: median, 90th percentile, share deeper than a
      limit, share inside a band, median paired offset; per selection and station stratum.
      --context writes the share of events with no picked station within 15 km per site (rule S4).
  score --checks checks.csv --metrics m.csv [m2.csv ...] --out verdicts.csv
        [--parent parent_metrics.csv ...] [--context context.csv] [--e4-confirmed SITE,...]
        [--checks-json checks.json]
      Bands (PASS, MARGINAL, FAIL), then rules S2-S5 and E4, then one verdict:
      STOP > WAIT > EXPLAIN > PASS. --checks-json writes the seismo-agents/checks/1 format.

Depths: catalog `depth_km` is positive down below sea level (`depth_datum` sea_level) or below the
surface (`surface`); `unknown` stops the conversion (the gate cannot run, rule S1). Surface grids are
elevations, positive up. Model grids follow docs/DESIGN.md 3.5 (depth km below sea level).

Run in the plugin's environment: PYTHONPATH=<plugin>/lib python <this file> <command> ...
It reuses seismo_agents.model (load_var, model_moho, infer_water_depth) and seismo_agents.depth
(read_table, load_grid2d, sample_bilinear, datum_of).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_LIB = Path(__file__).resolve().parents[3] / "lib"
if _LIB.is_dir() and str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

from seismo_agents._common import now_iso  # noqa: E402
from seismo_agents.depth import datum_of, load_grid2d, read_table, sample_bilinear  # noqa: E402
from seismo_agents.model import WATER_VP, infer_water_depth, load_var, model_moho  # noqa: E402

EXIT_OK, EXIT_ERROR, EXIT_FAIL = 0, 1, 2
GATES = ("STOP", "EXPLAIN", "DIAGNOSTIC", "CONTEXT")
STAGES = ("model", "catalog", "interpretation", "reference")
BOUNDS = ("range", "max", "min")
CONFIDENCE = ("high", "medium", "low")
MODEL_KINDS = ("tP_vert", "tS_vert", "z_vp", "vp_at", "vpvs_mean")
CATALOG_KINDS = ("median_depth", "p90_depth", "share_deeper", "share_within", "paired_median_offset")
OTHER_KINDS = ("manual",)
# Physical reading of a value above (+) or below (-) its window, used by rule S3 ("same direction").
DIRECTION = {
    "tP_vert": ("slow", "fast"), "tS_vert": ("slow", "fast"), "z_vp": ("slow", "fast"),
    "vp_at": ("fast", "slow"), "vpvs_mean": ("high Vp/Vs", "low Vp/Vs"),
    "median_depth": ("deep", "shallow"), "p90_depth": ("deep", "shallow"),
    "share_deeper": ("deep", "shallow"), "share_within": ("shallow-share high", "shallow-share low"),
    "paired_median_offset": ("deep", "shallow"), "manual": ("high", "low"),
}
# Default sampling sensitivity (literature gate section 2): below it a FAIL is only MARGINAL.
DEFAULT_SENSITIVITY = {"tP_vert": 0.05, "z_vp": 0.3}   # S times: use the computed spread (up to 1 s)
CHECK_COLUMNS = ["check_id", "prior_id", "gate", "stage", "site", "model_sites", "metric", "param", "lat", "lon",
                 "selection", "stratum", "datum", "bound", "pass_lo", "pass_hi", "hard_lo", "hard_hi",
                 "units", "sensitivity", "if_missing", "min_n", "confidence", "source_level", "notes"]
PRIOR_REQUIRED = ["prior_id", "gate", "stage", "subregion", "quantity", "metric", "reference_value",
                  "datum", "pass_window", "hard_window", "sources", "paper_locators", "source_level",
                  "confidence"]
LOCATOR_RE = re.compile(r"(fig|table|p\.\s*\d|page|section|sec\.|data set|supp|\bSI\b|archive|mgds|zenodo|"
                        r"osf|\bch\.|chapter|\[\d+\]|abstract|text|caption|doi|\bS\d)", re.I)
MEMORY_RE = re.compile(r"(\bL6\b|memory|model knowledge|from recall)", re.I)
WEAK_LEVEL_RE = re.compile(r"(\bL4\b|\bL5\b|abstract|secondary)", re.I)
STRONG_LEVEL_RE = re.compile(r"(\bL1\b|\bL2\b|\bL3\b|full text|data release|supplement|\bSI\b|thesis|"
                             r"dissertation)", re.I)
BASIS_RE = re.compile(r"(analogy|basis)", re.I)
VERDICT_ORDER = {"PASS": 0, "EXPLAIN": 1, "WAIT": 2, "STOP": 3}


# ------------------------------------------------------------------------------------- helpers
def _out(obj: dict[str, Any], code: int) -> None:
    print(json.dumps(obj, indent=2, default=_jsonable))
    sys.exit(code)


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _f(x: Any) -> float:
    """Float or NaN."""
    try:
        if x is None or (isinstance(x, str) and not x.strip()):
            return float("nan")
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _s(x: Any) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x).strip()


def parse_param(text: Any) -> dict[str, float]:
    """'z=10;zmin=2' -> {'z': 10.0, 'zmin': 2.0}."""
    out: dict[str, float] = {}
    for part in _s(text).split(";"):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"param clause {part!r} is not key=value")
        k, v = part.split("=", 1)
        out[k.strip()] = float(v)
    return out


def read_checks(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    miss = [c for c in CHECK_COLUMNS if c not in df.columns]
    if miss:
        raise ValueError(f"{path}: checks table lacks columns {miss}")
    return df


# --------------------------------------------------------------------------------- validate
def validate(priors_path: str, checks_path: str | None = None) -> tuple[dict[str, Any], int]:
    errors: list[str] = []
    warnings: list[str] = []
    pri = pd.read_csv(priors_path, dtype=str, keep_default_na=False)
    miss = [c for c in PRIOR_REQUIRED if c not in pri.columns]
    if miss:
        return {"status": "fail", "errors": [f"priors table lacks columns {miss}"]}, EXIT_FAIL
    dup = pri["prior_id"][pri["prior_id"].duplicated()].tolist()
    if dup:
        errors.append(f"duplicate prior_id: {dup}")
    for _, r in pri.iterrows():
        pid, gate, stage = r["prior_id"], r["gate"].strip(), r["stage"].strip()
        if gate not in GATES:
            errors.append(f"{pid}: gate {gate!r} not in {GATES}")
        if stage not in STAGES:
            errors.append(f"{pid}: stage {stage!r} not in {STAGES}")
        if r["confidence"].strip() not in CONFIDENCE:
            errors.append(f"{pid}: confidence {r['confidence']!r} not in {CONFIDENCE}")
        if not r["sources"].strip():
            errors.append(f"{pid}: no source")
        level = r["source_level"]
        if MEMORY_RE.search(level):
            errors.append(f"{pid}: source level is memory or model knowledge (L6); a number needs full text, "
                          "a supplement or a data release (EXP-186)")
        if gate in ("STOP", "EXPLAIN", "DIAGNOSTIC") and not LOCATOR_RE.search(r["sources"] + " " + r["paper_locators"]):
            warnings.append(f"{pid}: no figure, table, page, section or archive locator found")
        if gate == "STOP":
            if WEAK_LEVEL_RE.search(level) and not STRONG_LEVEL_RE.search(level) and not BASIS_RE.search(level):
                errors.append(f"{pid}: STOP class on abstract or secondary sources only; make it EXPLAIN or "
                              "state the L1-L3 basis (rule E1)")
            elif WEAK_LEVEL_RE.search(level) and not BASIS_RE.search(level) and STRONG_LEVEL_RE.search(level):
                warnings.append(f"{pid}: STOP class mixes abstract or secondary sources; check the STOP rests "
                                "on the full-text part")
            if r["confidence"].strip() == "low":
                warnings.append(f"{pid}: STOP class with low confidence; rule E1 makes it EXPLAIN")
        if stage in ("model", "catalog") and gate != "CONTEXT" and not pid.startswith("METH"):
            d = r["datum"].strip().lower()
            depthlike = re.search(r"(depth|bsf|bsl|d90|offset|moho|km)", r["quantity"] + " " + r["metric"], re.I)
            if (not d or d in ("nan", "n/a")) and depthlike:
                warnings.append(f"{pid}: datum empty for a {stage} prior that involves depth")
            elif "unknown" in d:
                warnings.append(f"{pid}: datum unknown ({r['datum']!r}): the prior cannot stop a version on its own "
                                "and acceptance waits until the datum is settled (rule S1, METH-3)")
            elif "not stated" in d or "presumed" in d:
                warnings.append(f"{pid}: datum partly inferred ({r['datum']!r}): keep the reason in the row and "
                                "settle it from the source when possible (METH-3)")
    summary: dict[str, Any] = {"priors": len(pri),
                               "by_gate": pri["gate"].value_counts().to_dict(),
                               "by_stage": pri["stage"].value_counts().to_dict()}
    if checks_path:
        try:
            chk = read_checks(checks_path)
        except ValueError as e:
            errors.append(str(e))
            chk = None
        if chk is not None:
            e2, w2 = _validate_checks(chk, pri)
            errors += e2
            warnings += w2
            summary["checks"] = len(chk)
            summary["priors_without_checks"] = sorted(
                set(pri.loc[pri["gate"].isin(["STOP", "EXPLAIN", "DIAGNOSTIC"]), "prior_id"]) - set(chk["prior_id"]))
    status = "fail" if errors else ("warn" if warnings else "pass")
    return ({"status": status, "summary": summary, "errors": errors, "warnings": warnings},
            EXIT_FAIL if errors else EXIT_OK)


def _validate_checks(chk: pd.DataFrame, pri: pd.DataFrame | None) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    dup = chk["check_id"][chk["check_id"].duplicated()].tolist()
    if dup:
        errors.append(f"duplicate check_id: {dup}")
    gates = dict(zip(pri["prior_id"], pri["gate"])) if pri is not None else {}
    for _, r in chk.iterrows():
        cid, kind, stage = r["check_id"], r["metric"], r["stage"]
        if pri is not None and r["prior_id"] not in gates:
            errors.append(f"{cid}: prior_id {r['prior_id']!r} not in the priors table")
        elif pri is not None and gates[r["prior_id"]].strip() != r["gate"].strip():
            strength = {"STOP": 3, "EXPLAIN": 2, "DIAGNOSTIC": 1, "CONTEXT": 0}
            pg, cg = gates[r["prior_id"]].strip(), r["gate"].strip()
            if strength.get(cg, 9) < strength.get(pg, 0) and str(r.get("notes", "")).strip():
                # a check may be weaker than its prior where the prior does not transfer (reason in notes)
                warnings.append(f"{cid}: gate {cg!r} demoted from its prior ({pg!r}): {str(r['notes'])[:120]}")
            else:
                errors.append(f"{cid}: gate {r['gate']!r} differs from its prior ({gates[r['prior_id']]!r}); "
                              "a check may only be demoted, with the reason in notes")
        if r["gate"] not in GATES or r["gate"] == "CONTEXT":
            errors.append(f"{cid}: gate must be STOP, EXPLAIN or DIAGNOSTIC (CONTEXT rows are not scored)")
        if kind not in MODEL_KINDS + CATALOG_KINDS + OTHER_KINDS:
            errors.append(f"{cid}: metric {kind!r} unknown")
        if r["bound"] not in BOUNDS:
            errors.append(f"{cid}: bound {r['bound']!r} not in {BOUNDS}")
        try:
            parse_param(r["param"])
        except ValueError as e:
            errors.append(f"{cid}: {e}")
        pl, ph, hl, hh = (_f(r[c]) for c in ("pass_lo", "pass_hi", "hard_lo", "hard_hi"))
        b = r["bound"]
        if b == "range" and not all(np.isfinite([pl, ph, hl, hh])):
            errors.append(f"{cid}: a range needs pass_lo, pass_hi, hard_lo, hard_hi")
        if b == "max" and not np.isfinite([ph, hh]).all():
            errors.append(f"{cid}: a max bound needs pass_hi and hard_hi")
        if b == "min" and not np.isfinite([pl, hl]).all():
            errors.append(f"{cid}: a min bound needs pass_lo and hard_lo")
        if np.isfinite([pl, hl]).all() and hl > pl:
            errors.append(f"{cid}: hard_lo {hl} above pass_lo {pl}")
        if np.isfinite([ph, hh]).all() and hh < ph:
            errors.append(f"{cid}: hard_hi {hh} below pass_hi {ph}")
        if np.isfinite([pl, ph]).all() and pl > ph:
            errors.append(f"{cid}: pass_lo above pass_hi")
        if stage == "model" and kind in MODEL_KINDS and not np.isfinite([_f(r["lat"]), _f(r["lon"])]).all():
            errors.append(f"{cid}: a model check needs lat and lon")
        if stage == "catalog" and kind in CATALOG_KINDS:
            if r["selection"].upper().startswith("TODO"):
                warnings.append(f"{cid}: selection not defined yet ({r['selection']}); it will not run")
            if r["stratum"] not in ("all", "near15", "far30"):
                errors.append(f"{cid}: stratum {r['stratum']!r} not in all, near15, far30")
            if r["datum"] not in ("bsf", "bsl", "station"):
                warnings.append(f"{cid}: datum {r['datum']!r}: the catalog command cannot convert to it")
        if r["if_missing"] not in ("", "FAIL", "ERROR"):
            errors.append(f"{cid}: if_missing must be FAIL or ERROR")
    return errors, warnings


# ------------------------------------------------------------------------------------- debt
_BIB_ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)(?=\n@|\Z)", re.S)


def _bib_field(body: str, name: str) -> str:
    m = re.search(rf"\b{name}\s*=\s*[{{\"](.+?)[}}\"]\s*,?\s*\n", body, re.S | re.I)
    return re.sub(r"[{}\s]+", " ", m.group(1)).strip() if m else ""


def debt(priors_path: str, bibs: list[str]) -> tuple[dict[str, Any], int]:
    pri = pd.read_csv(priors_path, dtype=str, keep_default_na=False)
    text = " ".join((pri.get("sources", pd.Series(dtype=str)) + " " +
                     pri.get("paper_locators", pd.Series(dtype=str))).tolist()).lower()
    rows = []
    for bib in bibs:
        for m in _BIB_ENTRY.finditer(Path(bib).read_text(errors="replace")):
            kind, key, body = m.group(1).lower(), m.group(2), m.group(3)
            if kind in ("comment", "string", "preamble"):
                continue
            author, year, doi = _bib_field(body, "author"), _bib_field(body, "year"), _bib_field(body, "doi")
            first = author.split(" and ")[0].strip()
            surname = first.split(",")[0].strip() if "," in first else (first.split()[-1] if first else "")
            surname = re.sub(r"[^\w\- ]", "", surname)
            covered = bool(doi and doi.lower() in text) or bool(
                surname and year and re.search(rf"\b{re.escape(surname.lower())}\b[^;|]{{0,60}}{year}", text))
            rows.append({"bib": Path(bib).name, "key": key, "first_author": surname, "year": year,
                         "doi": doi, "has_prior_row": covered})
    df = pd.DataFrame(rows)
    open_ = df[~df["has_prior_row"]] if len(df) else df
    return ({"status": "warn" if len(open_) else "pass", "entries": len(df), "without_prior_row": len(open_),
             "note": "Review each: a paper about the study region with a velocity model or hypocentre depths "
                     "is a debt until its numbers are in the priors table (EXP-184). Methods-only papers may "
                     "stay without a row; say why in the priors table notes.",
             "open": open_.to_dict(orient="records")}, EXIT_OK)


# ---------------------------------------------------------------------------------- columns
def _column(vp, lat: float, lon: float, how: str) -> tuple[np.ndarray, np.ndarray]:
    la, lo = vp["latitude"].values, vp["longitude"].values
    if not (la[0] <= lat <= la[-1] and lo[0] <= lon <= lo[-1]):
        raise ValueError(f"site {lat:.3f}, {lon:.3f} outside the model grid")
    col = vp.sel(latitude=lat, longitude=lon, method="nearest") if how == "nearest" else \
        vp.interp(latitude=lat, longitude=lon)
    return np.asarray(vp["depth"].values, float), np.asarray(col.values, float)


def _profile(z: np.ndarray, v: np.ndarray, zq: np.ndarray, how: str) -> np.ndarray:
    ok = np.isfinite(v)
    z, v = z[ok], v[ok]
    if how == "step":
        i = np.clip(np.searchsorted(z, zq), 1, len(z) - 1)
        i = np.where(np.abs(z[i - 1] - zq) <= np.abs(z[i] - zq), i - 1, i)
        return v[i]
    return np.interp(zq, z, v)


def _top_as_rock(z: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Replace water nodes above the first rock node by that node's velocity."""
    v = v.copy()
    rock = np.nonzero(np.isfinite(v) & (v > WATER_VP))[0]
    if rock.size:
        v[: rock[0]] = v[rock[0]]
    return v


def column_metric(kind: str, prm: dict[str, float], z: np.ndarray, vp: np.ndarray, vs: np.ndarray | None,
                  seafloor: float, how: str, dz: float = 0.01) -> float:
    if kind in ("tP_vert", "tS_vert"):
        v = vp if kind == "tP_vert" else vs
        if v is None:
            return float("nan")
        depth = prm.get("z", 10.0)
        zq = seafloor + np.arange(dz / 2, depth, dz)
        vq = _profile(z, v, zq, how)
        if np.any(~np.isfinite(vq)) or np.any(vq <= 0):
            return float("nan")
        return float(np.sum(dz / vq))
    if kind == "z_vp":
        zmin, zmax = prm.get("zmin", 0.0), prm.get("zmax", 20.0)
        zq = seafloor + np.arange(zmin, zmax + dz / 2, dz)
        m = model_moho(zq - seafloor, _profile(z, vp, zq, how), moho_vp=prm.get("vp", 7.5))
        return float("nan") if m is None else float(m)
    if kind == "vp_at":
        if "below_moho" in prm:
            # uppermost mantle: sample below the column's own Moho proxy, not at a fixed depth that is still
            # crust where the Moho is deep (thick or continental crust)
            m = column_metric("z_vp", {"vp": prm.get("vp", 7.5), "zmin": prm.get("zmin", 0.0),
                                       "zmax": prm.get("zmax", 20.0)}, z, vp, vs, seafloor, how, dz)
            if not np.isfinite(m):
                return float("nan")
            return float(_profile(z, vp, np.array([seafloor + m + prm["below_moho"]]), how)[0])
        return float(_profile(z, vp, np.array([seafloor + prm.get("z", 10.0)]), how)[0])
    if kind == "vpvs_mean":
        if vs is None:
            return float("nan")
        zq = seafloor + np.arange(dz / 2, prm.get("top", 1.0), dz)
        p, s = _profile(z, vp, zq, how), _profile(z, vs, zq, how)
        r = np.where(s > 0, p / np.where(s > 0, s, 1.0), np.nan)
        return float(np.nanmean(r)) if np.isfinite(r).any() else float("nan")
    raise ValueError(f"metric {kind!r} is not a model-column metric")


def columns(model_path: str, checks_path: str, out: str, surface_path: str | None = None,
            vp_name: str = "Vp", vs_name: str = "Vs", surface_var: str | None = "auto") -> tuple[dict[str, Any], int]:
    """Model-column metrics at the model checks' sites, with sampling variants.

    Seafloor candidates: the surface grid (--surface), the model's own surface variable (default
    `surface_elevation` when present; km, positive up) and, only for columns that hold water nodes,
    the first node faster than water. Variants: column bilinear or nearest; top linear, step, or
    'rock' (water nodes above the first rock node take its velocity, so no water speed enters the
    rock column). Primary: bilinear column, the first available seafloor in that order, 'rock' top."""
    import xarray as xr

    chk = read_checks(checks_path)
    chk = chk[(chk["stage"] == "model") & chk["metric"].isin(MODEL_KINDS)]
    if chk.empty:
        return {"status": "error", "message": "no model checks in the checks table"}, EXIT_ERROR
    ds = xr.open_dataset(model_path)
    vp = load_var(ds, vp_name)
    vs = load_var(ds, vs_name) if vs_name in ds.variables else None
    surf = None
    if surface_path:
        la, lo = chk["lat"].astype(float), chk["lon"].astype(float)
        surf = load_grid2d(surface_path, bbox=(la.min(), la.max(), lo.min(), lo.max()))
    msurf = None
    sv = "surface_elevation" if surface_var == "auto" else surface_var
    if sv and sv.lower() != "none" and sv in ds.variables:
        da = ds[sv].squeeze(drop=True)
        units = str(da.attrs.get("units", "km")).lower()
        msurf = {"lat": np.asarray(da["latitude"].values, float), "lon": np.asarray(da["longitude"].values, float),
                 "values": np.asarray(da.transpose("latitude", "longitude").values, float) *
                 (1e-3 if units in ("m", "meter", "meters", "metre", "metres") else 1.0)}
        if msurf["lat"][0] > msurf["lat"][-1]:
            msurf["lat"], msurf["values"] = msurf["lat"][::-1], msurf["values"][::-1, :]
        if msurf["lon"][0] > msurf["lon"][-1]:
            msurf["lon"], msurf["values"] = msurf["lon"][::-1], msurf["values"][:, ::-1]
    elif surface_var not in ("auto", None, "none"):
        return {"status": "error", "message": f"surface variable {surface_var!r} not in the model"}, EXIT_ERROR
    rows = []
    for _, r in chk.iterrows():
        lat, lon, prm, kind = float(r["lat"]), float(r["lon"]), parse_param(r["param"]), r["metric"]
        rec: dict[str, Any] = {"check_id": r["check_id"], "value": float("nan"), "n": 1, "spread": float("nan"),
                               "value_min": float("nan"), "value_max": float("nan"), "status": "ok", "note": ""}
        try:
            seafloors: dict[str, float] = {}
            # solid surface, km below sea level: the seafloor offshore, negative (above sea level) on land.
            # Clamping it at sea level would start an onshore column at 0 km and hide a fast top.
            if surf is not None:
                e = float(sample_bilinear(surf, [lat], [lon])[0])
                if np.isfinite(e):
                    seafloors["grid"] = -e
            if msurf is not None:
                e = float(sample_bilinear(msurf, [lat], [lon])[0])
                if np.isfinite(e):
                    seafloors["model_surface"] = -e
            variants: dict[str, float] = {}
            first = None
            z_top = float("nan")
            for col_how in ("bilinear", "nearest"):
                z, cp = _column(vp, lat, lon, col_how)
                if col_how == "bilinear" and np.any(np.isfinite(cp)):
                    z_top = float(np.asarray(z)[np.isfinite(cp)].min())
                cs = _column(vs, lat, lon, col_how)[1] if vs is not None else None
                sfs = dict(seafloors)
                if np.any(np.isfinite(cp) & (cp <= WATER_VP)):
                    sfs["model_water"] = infer_water_depth(z, cp)
                if col_how == "bilinear":
                    rec["seafloors_km"] = json.dumps({k: round(v, 3) for k, v in sfs.items()})
                    first = next(iter(sfs), None)
                for sf_name, sf in sfs.items():
                    if not np.isfinite(sf):
                        continue
                    for top in ("rock", "linear", "step"):
                        if top == "rock":
                            csr = _top_as_rock(z, cs) if cs is not None else None
                            val = column_metric(kind, prm, z, _top_as_rock(z, cp), csr, sf, "linear")
                        else:
                            val = column_metric(kind, prm, z, cp, cs, sf, top)
                        variants[f"{col_how}/{sf_name}/{top}"] = val
            if first is None:
                raise ValueError("no seafloor for this column: give --surface, a model surface variable, or a "
                                 "model with water nodes")
            primary = f"bilinear/{first}/rock"
            vals = np.array([v for v in variants.values() if np.isfinite(v)])
            rec["value"] = variants.get(primary, float("nan"))
            if vals.size:
                rec["value_min"], rec["value_max"] = float(vals.min()), float(vals.max())
                rec["spread"] = rec["value_max"] - rec["value_min"]
            rec["primary_variant"] = primary
            rec["n_variants"], rec["n_variants_finite"] = len(variants), int(vals.size)
            sfv = [v for v in json.loads(rec["seafloors_km"]).values() if np.isfinite(v)]
            if len(sfv) > 1 and max(sfv) - min(sfv) > 0.5:
                rec["note"] = (f"seafloor sources differ by {max(sfv) - min(sfv):.2f} km: part of the rock column "
                               "may be water in the locator grid (or the reverse); see value_min, value_max")
            sf0 = json.loads(rec["seafloors_km"]).get(first) if first else None
            if sf0 is not None and np.isfinite(z_top) and sf0 < z_top - 0.05:
                rec["note"] = (rec["note"] + "; " if rec["note"] else "") + (
                    f"the solid surface ({sf0:.2f} km) lies {z_top - sf0:.2f} km above the model top ({z_top:.2f} km): "
                    "the top node was extended up to the surface")
            if kind in ("tS_vert", "vpvs_mean") and vs is None:
                rec["status"], rec["note"] = "error", f"model has no {vs_name}"
            elif not np.isfinite(rec["value"]):
                rec["status"] = "missing"
                rec["note"] = (rec["note"] + "; " if rec["note"] else "") + \
                    ("threshold not reached in the search depth" if kind == "z_vp" else "metric not computable")
        except ValueError as e:
            rec["status"], rec["note"] = "error", str(e)
        rows.append(rec)
    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    n_err = int((df["status"] == "error").sum())
    return ({"status": "error" if n_err == len(df) else "ok", "model": model_path, "out": out,
             "checks": len(df), "errors": n_err, "generated_at": now_iso(),
             "metrics": df.to_dict(orient="records")}, EXIT_ERROR if n_err == len(df) else EXIT_OK)


# ---------------------------------------------------------------------------------- catalog
_CLAUSE = re.compile(r"^\s*([A-Za-z_][\w]*)\s*(<=|>=|!=|=|<|>|\s+in\s+|\s+notin\s+)\s*(.+?)\s*$")


def apply_selection(df: pd.DataFrame, selection: str) -> pd.Series:
    """'unit=blanco_transform;lon<-128.6;tier in A,B' -> boolean mask (AND of clauses)."""
    mask = pd.Series(True, index=df.index)
    for clause in _s(selection).split(";"):
        if not clause.strip() or clause.strip().lower() == "all":
            continue
        m = _CLAUSE.match(clause)
        if not m:
            raise ValueError(f"selection clause {clause!r} not understood")
        col, op, val = m.group(1), m.group(2).strip(), m.group(3)
        if col not in df.columns:
            raise ValueError(f"selection needs column {col!r}, which the table lacks")
        s = df[col]
        if op in ("in", "notin"):
            vals = [v.strip() for v in val.split(",")]
            hit = s.astype(str).str.strip().isin(vals)
            mask &= hit if op == "in" else ~hit
            continue
        num = _f(val)
        if np.isfinite(num) and op != "=" and op != "!=":
            x = pd.to_numeric(s, errors="coerce")
            mask &= {"<": x < num, ">": x > num, "<=": x <= num, ">=": x >= num}[op]
        elif op in ("=", "!="):
            hit = (pd.to_numeric(s, errors="coerce") == num) if np.isfinite(num) and \
                pd.api.types.is_numeric_dtype(s) else (s.astype(str).str.strip() == val)
            mask &= hit if op == "=" else ~hit
        else:
            raise ValueError(f"clause {clause!r}: {op} needs a number")
    return mask.fillna(False)


def _stratum_mask(df: pd.DataFrame, stratum: str) -> pd.Series:
    if stratum in ("", "all"):
        return pd.Series(True, index=df.index)
    if "dist_min_km" not in df.columns:
        raise ValueError(f"stratum {stratum} needs dist_min_km (nearest picked station)")
    d = pd.to_numeric(df["dist_min_km"], errors="coerce")
    if stratum == "near15":
        return d <= 15.0
    if stratum == "far30":
        return d > 30.0
    raise ValueError(f"stratum {stratum!r} unknown")


def _depth_columns(cat: pd.DataFrame, surface_path: str | None) -> pd.DataFrame:
    cat = cat.copy()
    elev_col = next((c for c in ("surface_km", "surface_elev_km", "surface_elevation") if c in cat.columns), None)
    if elev_col is not None:
        elev = pd.to_numeric(cat[elev_col], errors="coerce").to_numpy(float)
    elif surface_path:
        la, lo = cat["lat"].astype(float), cat["lon"].astype(float)
        grid = load_grid2d(surface_path, bbox=(la.min(), la.max(), lo.min(), lo.max()))
        elev = sample_bilinear(grid, la.to_numpy(), lo.to_numpy())
    else:
        elev = np.full(len(cat), np.nan)
    cat["surface_km"] = elev
    dat = datum_of(cat)
    z = pd.to_numeric(cat["depth_km"], errors="coerce").to_numpy(float)
    cat["bsl"] = np.where(dat == "sea_level", z, np.where(dat == "surface", z - elev, np.nan))
    cat["bsf"] = np.where(dat == "surface", z, np.where(dat == "sea_level", z + elev, np.nan))
    cat["_datum"] = dat
    return cat


def catalog_metric(kind: str, prm: dict[str, float], x: np.ndarray) -> float:
    if x.size == 0:
        return float("nan")
    if kind in ("median_depth", "paired_median_offset"):
        return float(np.median(x))
    if kind == "p90_depth":
        return float(np.percentile(x, 90))
    if kind == "share_deeper":
        return float(100.0 * np.mean(x > prm["limit"]))
    if kind == "share_within":
        return float(100.0 * np.mean((x >= prm["lo"]) & (x <= prm["hi"])))
    raise ValueError(f"metric {kind!r} is not a catalog metric")


def _dist_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    p1, p2 = np.radians(lat), np.radians(lat0)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon0 - lon) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def station_context(cat: pd.DataFrame, allchk: pd.DataFrame, radius_km: float = 50.0) -> pd.DataFrame:
    """Share of events with no picked station within 15 km, per site (rule S4).

    Catalog sites use the selection of their first all-stratum, unpaired check; model sites use the
    events within radius_km of their columns. A site in both keeps the catalog selection."""
    rows: dict[str, dict[str, Any]] = {}
    d = pd.to_numeric(cat["dist_min_km"], errors="coerce") if "dist_min_km" in cat.columns else None

    def row(site: str, sel: pd.Series, how: str) -> dict[str, Any]:
        n = int(sel.sum())
        share = float((d[sel] > 15).mean()) if (d is not None and n and d[sel].notna().any()) else float("nan")
        return {"site": site, "n_events": n, "share_no_station_15km": share, "selected_by": how}

    cchk = allchk[(allchk["stage"] == "catalog") & allchk["stratum"].isin(["all", ""]) &
                  allchk["metric"].isin(CATALOG_KINDS) & (allchk["metric"] != "paired_median_offset")]
    for site, g in cchk.groupby("site"):
        for sel_text in g["selection"]:
            if sel_text.upper().startswith("TODO"):
                continue
            try:
                rows[site] = row(site, apply_selection(cat, sel_text), "selection: " + sel_text)
                break
            except ValueError:
                continue
    mchk = allchk[(allchk["stage"] == "model") & allchk["metric"].isin(MODEL_KINDS)]
    la, lo = cat["lat"].astype(float).to_numpy(), cat["lon"].astype(float).to_numpy()
    for site, g in mchk.groupby("site"):
        if site in rows:
            continue
        sel = np.zeros(len(cat), bool)
        for (lat0, lon0) in {(float(a), float(b)) for a, b in zip(g["lat"], g["lon"])}:
            sel |= _dist_km(la, lo, lat0, lon0) <= radius_km
        rows[site] = row(site, pd.Series(sel, index=cat.index), f"within {radius_km:g} km of the column")
    return pd.DataFrame(list(rows.values()), columns=["site", "n_events", "share_no_station_15km", "selected_by"])


def catalog(cat_path: str, checks_path: str, out: str, surface_path: str | None = None,
            pairs: list[str] | None = None, context_out: str | None = None,
            context_radius_km: float = 50.0) -> tuple[dict[str, Any], int]:
    allchk = read_checks(checks_path)
    chk = allchk[(allchk["stage"] == "catalog") & allchk["metric"].isin(CATALOG_KINDS)]
    if chk.empty:
        return {"status": "error", "message": "no catalog checks in the checks table"}, EXIT_ERROR
    raw = read_table(cat_path)
    miss = [c for c in ("event_id", "lat", "lon", "depth_km") if c not in raw.columns]
    if miss:
        return {"status": "error", "message": f"catalog lacks columns {miss}"}, EXIT_ERROR
    cat = _depth_columns(raw, surface_path)
    pair_files: dict[str, str] = {}
    for p in pairs or []:
        if "=" not in p:
            return {"status": "error", "message": f"--pairs {p!r}: use CHECK_ID=path"}, EXIT_ERROR
        k, v = p.split("=", 1)
        pair_files[k.strip()] = v.strip()
    rows = []
    for _, r in chk.iterrows():
        cid, kind, prm = r["check_id"], r["metric"], parse_param(r["param"])
        min_n = int(_f(r["min_n"])) if np.isfinite(_f(r["min_n"])) else 10
        rec: dict[str, Any] = {"check_id": cid, "value": float("nan"), "n": 0, "n_missing": 0,
                               "spread": float("nan"), "status": "ok", "note": ""}
        try:
            if r["selection"].upper().startswith("TODO"):
                raise ValueError(f"selection not defined: {r['selection']}")
            if kind == "paired_median_offset":
                if cid not in pair_files:
                    raise ValueError("paired check needs --pairs CHECK_ID=pairs.csv (columns depth_ours_km, "
                                     "depth_ref_km in the check's datum)")
                pr = read_table(pair_files[cid])
                for c in ("depth_ours_km", "depth_ref_km"):
                    if c not in pr.columns:
                        raise ValueError(f"pairs file lacks {c}")
                if "datum" in pr.columns:
                    ds_ = set(pr["datum"].astype(str).str.strip())
                    if ds_ != {r["datum"]}:
                        raise ValueError(f"pairs datum {sorted(ds_)} differs from the check's {r['datum']!r}")
                sel = apply_selection(pr, r["selection"]) & _stratum_mask(pr, r["stratum"])
                x = (pd.to_numeric(pr["depth_ours_km"], errors="coerce") -
                     pd.to_numeric(pr["depth_ref_km"], errors="coerce"))[sel].to_numpy(float)
            else:
                if r["datum"] not in ("bsf", "bsl"):
                    raise ValueError(f"check datum {r['datum']!r}: convert the catalog yourself and use a "
                                     "manual metric")
                sel = apply_selection(cat, r["selection"]) & _stratum_mask(cat, r["stratum"])
                x = cat.loc[sel, r["datum"]].to_numpy(float)
                n_unknown = int((cat.loc[sel, "_datum"] == "unknown").sum())
                if n_unknown:
                    rec["note"] = f"{n_unknown} events with an unknown depth datum were not converted (rule S1)"
            rec["n_missing"] = int((~np.isfinite(x)).sum())
            x = x[np.isfinite(x)]
            rec["n"] = int(x.size)
            if x.size < min_n:
                rec["status"] = "insufficient"
                rec["note"] = (rec["note"] + "; " if rec["note"] else "") + \
                    f"{x.size} events (< {min_n}): unvalidated, not passed"
            else:
                rec["value"] = catalog_metric(kind, prm, x)
            if rec["n_missing"] and r["datum"] == "bsf" and kind != "paired_median_offset":
                rec["note"] = (rec["note"] + "; " if rec["note"] else "") + \
                    f"{rec['n_missing']} events without a seafloor elevation or datum"
        except ValueError as e:
            rec["status"], rec["note"] = "error", str(e)
        rows.append(rec)
    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    ctx = None
    if context_out:
        ctx = station_context(cat, allchk, context_radius_km)
        Path(context_out).parent.mkdir(parents=True, exist_ok=True)
        ctx.to_csv(context_out, index=False)
    n_err = int((df["status"] == "error").sum())
    return ({"status": "error" if n_err == len(df) else "ok", "catalog": cat_path, "out": out, "checks": len(df),
             "errors": n_err, "insufficient": int((df["status"] == "insufficient").sum()),
             "unknown_datum_events": int((cat["_datum"] == "unknown").sum()), "generated_at": now_iso(),
             "context": None if ctx is None else ctx.to_dict(orient="records"),
             "metrics": df.to_dict(orient="records")}, EXIT_ERROR if n_err == len(df) else EXIT_OK)


# ------------------------------------------------------------------------------------ score
def band(value: float, bound: str, pl: float, ph: float, hl: float, hh: float) -> tuple[str, str, float]:
    """(band, side, excess beyond the hard bound or 0). side is 'high', 'low' or ''."""
    if bound in ("range", "max") and value > ph:
        if value > hh:
            return "FAIL", "high", value - hh
        return "MARGINAL", "high", 0.0
    if bound in ("range", "min") and value < pl:
        if value < hl:
            return "FAIL", "low", hl - value
        return "MARGINAL", "low", 0.0
    return "PASS", "", 0.0


def _metrics_table(paths: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype={"check_id": str}) for p in paths]
    m = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["check_id", "value"])
    for c, d in (("n", np.nan), ("spread", np.nan), ("value_min", np.nan), ("value_max", np.nan), ("status", "ok"),
                 ("note", "")):
        if c not in m.columns:
            m[c] = d
    dup = m["check_id"][m["check_id"].duplicated()].tolist()
    if dup:
        raise ValueError(f"metric rows given twice: {dup}")
    return m.set_index("check_id")


def _score_rows(chk: pd.DataFrame, met: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in chk.iterrows():
        cid = r["check_id"]
        pl, ph, hl, hh = (_f(r[c]) for c in ("pass_lo", "pass_hi", "hard_lo", "hard_hi"))
        rec = {"check_id": cid, "prior_id": r["prior_id"], "gate": r["gate"], "stage": r["stage"],
               "site": r["site"], "metric": r["metric"], "units": r["units"], "bound": r["bound"],
               "pass_window": _window_text(r["bound"], pl, ph), "hard_window": _window_text(r["bound"], hl, hh),
               "value": float("nan"), "n": float("nan"), "spread": float("nan"),
               "band": "", "side": "", "direction": "", "note": ""}
        if cid not in met.index:
            rec["band"], rec["note"] = "NOT_RUN", "no metric row: the check did not run"
            rows.append(rec)
            continue
        m = met.loc[cid]
        rec["value"], rec["n"], rec["spread"] = _f(m["value"]), _f(m["n"]), _f(m["spread"])
        st = _s(m["status"]) or "ok"
        rec["note"] = _s(m["note"])
        if _s(r["datum"]).lower() == "unknown":
            rec["band"] = "ERROR"
            rec["note"] = "reference datum unknown: settle it before scoring (rules S1, METH-3)"
        elif st == "error":
            rec["band"] = "ERROR"
        elif st == "insufficient":
            rec["band"] = "UNVALIDATED"
        elif not np.isfinite(rec["value"]):
            if r["if_missing"] == "FAIL":
                rec["band"], rec["side"] = "FAIL", "high"
                rec["note"] = (rec["note"] + "; " if rec["note"] else "") + "missing value counts as FAIL"
            else:
                rec["band"] = "ERROR"
        else:
            b, side, excess = band(rec["value"], r["bound"], pl, ph, hl, hh)
            vmin, vmax = _f(m.get("value_min")), _f(m.get("value_max"))
            if not np.isfinite([vmin, vmax]).all():
                cand = [x for x in (_f(r["sensitivity"]), DEFAULT_SENSITIVITY.get(r["metric"], np.nan))
                        if np.isfinite(x)]
                sens = max(cand) if cand else 0.0
                vmin, vmax = rec["value"] - sens, rec["value"] + sens
            if b == "FAIL" and band(vmax if side == "low" else vmin, r["bound"], pl, ph, hl, hh)[0] != "FAIL":
                b = "MARGINAL"
                rec["note"] = (rec["note"] + "; " if rec["note"] else "") + \
                    f"beyond the hard window by {excess:.3g}, but a sampling variant ({vmin:.3g} to {vmax:.3g}) is inside it"
            rec["band"], rec["side"] = b, side
        if rec["side"]:
            hi, lo = DIRECTION.get(r["metric"], ("high", "low"))
            rec["direction"] = hi if rec["side"] == "high" else lo
        rows.append(rec)
    return pd.DataFrame(rows)


def _window_text(bound: str, lo: float, hi: float) -> str:
    if bound == "max":
        return f"<= {hi:g}"
    if bound == "min":
        return f">= {lo:g}"
    return f"{lo:g} to {hi:g}" if np.isfinite([lo, hi]).all() else ""


def score(checks_path: str, metrics: list[str], out: str, parent: list[str] | None = None,
          context: str | None = None, e4_confirmed: str | None = None,
          checks_json: str | None = None) -> tuple[dict[str, Any], int]:
    chk = read_checks(checks_path)
    try:
        met = _metrics_table(metrics)
    except ValueError as e:
        return {"status": "error", "message": str(e)}, EXIT_ERROR
    t = _score_rows(chk, met)
    t["rule"], t["outcome"] = "", ""
    ctx = pd.read_csv(context).set_index("site") if context else None
    confirmed = {s.strip() for s in _s(e4_confirmed).split(",") if s.strip()}
    if parent:
        pt = _score_rows(chk, _metrics_table(parent)).set_index("check_id")
        t["parent_value"] = t["check_id"].map(pt["value"])
        t["parent_band"] = t["check_id"].map(pt["band"])
    else:
        t["parent_value"], t["parent_band"] = np.nan, ""

    def add(i: int, rule: str, outcome: str, note: str = "") -> None:
        t.at[i, "rule"] = ";".join([x for x in (t.at[i, "rule"], rule) if x])
        if VERDICT_ORDER.get(outcome, 0) >= VERDICT_ORDER.get(t.at[i, "outcome"] or "PASS", 0):
            t.at[i, "outcome"] = outcome
        if note:
            t.at[i, "note"] = (t.at[i, "note"] + "; " if t.at[i, "note"] else "") + note

    strata = dict(zip(chk["check_id"], chk["stratum"]))
    msites = {c: [x.strip() for x in ms.split(";") if x.strip()] or [st]
              for c, ms, st in zip(chk["check_id"], chk["model_sites"], chk["site"])}
    pass_lo = dict(zip(chk["check_id"], chk["pass_lo"].map(_f)))
    pass_hi = dict(zip(chk["check_id"], chk["pass_hi"].map(_f)))
    model_bad = {site for site, g in t[(t["stage"] == "model") & t["gate"].isin(["STOP", "EXPLAIN"])].groupby("site")
                 if g["band"].isin(["FAIL", "MARGINAL", "ERROR", "NOT_RUN"]).any()}
    model_sites = set(t.loc[t["stage"] == "model", "site"])
    for i, r in t.iterrows():
        b, g = r["band"], r["gate"]
        if b in ("ERROR", "NOT_RUN"):
            add(i, "cannot-run", "WAIT", "a check that cannot run never passes; acceptance waits")
            continue
        if b == "UNVALIDATED":
            add(i, "unvalidated", "EXPLAIN", "too few events: the sub-region is unvalidated, not passed; "
                "keep it out of depth claims")
            continue
        if b == "PASS":
            add(i, "", "PASS")
        if g == "DIAGNOSTIC":
            if b in ("FAIL", "MARGINAL"):
                add(i, "diagnostic", "PASS", f"diagnostic {b}: points to a cause, never stops or explains on its own")
            continue
        if g == "EXPLAIN" and b in ("FAIL", "MARGINAL"):
            add(i, "E1-E3", "EXPLAIN", "write a tested explanation (name the test and its result)")
        if g == "STOP" and b == "FAIL":
            # E4: far-only failure with a passing near-station subset and a passing model gate.
            sib = t[(t["prior_id"] == r["prior_id"]) & (t["site"] == r["site"]) & (t["check_id"] != r["check_id"])]
            near_pass = (r["stage"] == "catalog" and strata[r["check_id"]] in ("all", "far30") and
                         any(strata[c] == "near15" and bb == "PASS" for c, bb in zip(sib["check_id"], sib["band"])))
            need = msites[r["check_id"]]
            if near_pass and set(need) <= model_sites and not set(need) & model_bad:
                if r["site"] in confirmed:
                    add(i, "E4", "EXPLAIN", "far-only failure, near-station subset passes, model gate passes: "
                        "label the far events model-controlled and keep them out of every depth claim")
                    continue
                add(i, "S2", "STOP", f"E4 candidate: confirm that the neighbouring columns the paths cross pass, "
                    f"then rerun with --e4-confirmed {r['site']}")
                continue
            if near_pass and not set(need) <= model_sites:
                add(i, "S2", "STOP", f"E4 closed: no model-column check for {sorted(set(need) - model_sites)}")
                continue
            if near_pass and set(need) & model_bad:
                add(i, "S2", "STOP", "E4 closed: the model gate fails at this site; a model-controlled label "
                    "would be a flag in place of a fix (EXP-046)")
                continue
            add(i, "S2", "STOP")
        if g == "STOP" and b == "MARGINAL":
            add(i, "single-marginal", "EXPLAIN", "one STOP-class prior marginal: explain with a test")
        if r["stage"] == "model" and g in ("STOP", "EXPLAIN") and b == "FAIL":
            if ctx is not None and r["site"] in ctx.index:
                share = _f(ctx.at[r["site"], "share_no_station_15km"])
                if np.isfinite(share) and share > 0.5:
                    add(i, "S4", "STOP", f"{share:.0%} of events here have no picked station within 15 km: "
                        "depth follows this column")
            elif ctx is not None:
                t.at[i, "note"] = (t.at[i, "note"] + "; " if t.at[i, "note"] else "") + \
                    "S4 not evaluated: no station context for this site"
        if parent and g == "STOP" and r["parent_band"] == "PASS" and b in ("FAIL", "MARGINAL"):
            add(i, "S5", "STOP", f"regression: the parent passed ({r['parent_value']:.3g})")
        if parent and r["units"] == "km" and r["bound"] == "range" and np.isfinite(r["parent_value"]) \
                and np.isfinite(r["value"]):
            mid = 0.5 * (pass_lo[r["check_id"]] + pass_hi[r["check_id"]])
            worse = abs(r["value"] - mid) - abs(r["parent_value"] - mid)
            if worse > 6.0:
                add(i, "S5-km", "STOP" if g == "STOP" else "EXPLAIN",
                    f"{worse:.1f} km farther from the reference than the parent (hard 6 km)")
            elif worse > 3.0:
                add(i, "S5-km", "EXPLAIN", f"{worse:.1f} km farther from the reference than the parent (pass 3 km)")
    # S3: two or more STOP-class priors marginal at the same site in the same direction.
    marg = t[(t["gate"] == "STOP") & (t["band"] == "MARGINAL") & (t["direction"] != "")]
    for (site, direction), g in marg.groupby(["site", "direction"]):
        if g["prior_id"].nunique() >= 2:
            for i in g.index:
                add(i, "S3", "STOP", f"{g['prior_id'].nunique()} STOP-class priors marginal at {site}, all {direction}")
    t.loc[t["outcome"] == "", "outcome"] = "PASS"
    verdict = max(t["outcome"], key=lambda o: VERDICT_ORDER[o]) if len(t) else "WAIT"
    unvalidated = sorted(set(t.loc[t["band"] == "UNVALIDATED", "site"]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    if checks_json:
        _write_checks_json(t, checks_json)
    stops = t[t["outcome"] == "STOP"]
    res = {"status": "ok", "verdict": verdict, "generated_at": now_iso(), "out": out,
           "counts": {"checks": len(t), **t["band"].value_counts().to_dict()},
           "outcomes": t["outcome"].value_counts().to_dict(),
           "stop": stops[["check_id", "site", "band", "rule", "value", "pass_window", "hard_window"]].to_dict(orient="records"),
           "wait": t.loc[t["outcome"] == "WAIT", "check_id"].tolist(),
           "explain": t.loc[t["outcome"] == "EXPLAIN", "check_id"].tolist(),
           "unvalidated_sites": unvalidated,
           "diagnostic_flags": t.loc[t["rule"].str.contains("diagnostic"), "check_id"].tolist(),
           "meaning": {"STOP": "no registration, upload, figure, paper use or downstream build; only a PI decision "
                               "naming each failing prior overrides it",
                       "WAIT": "a check could not run (missing metric, unknown datum): acceptance waits",
                       "EXPLAIN": "acceptance may go ahead only with a tested explanation for each listed check "
                                  "in the product README",
                       "PASS": "record the table with the version"}}
    return res, (EXIT_FAIL if verdict in ("STOP", "WAIT") else EXIT_OK)


def _write_checks_json(t: pd.DataFrame, path: str) -> None:
    sev = {"STOP": "critical", "EXPLAIN": "major", "DIAGNOSTIC": "minor"}
    status_of = {"PASS": "pass", "MARGINAL": "warn", "FAIL": "fail", "ERROR": "error", "NOT_RUN": "error",
                 "UNVALIDATED": "warn"}
    checks = []
    for _, r in t.iterrows():
        st = "fail" if r["outcome"] == "STOP" else status_of.get(r["band"], "error")
        checks.append({"check_id": f"LITPRIOR_{r['check_id']}", "lesson_ids": ["EXP-187", "EXP-184"],
                       "status": st, "severity": sev.get(r["gate"], "major"),
                       "value": None if not np.isfinite(_f(r["value"])) else float(r["value"]),
                       "threshold": f"pass {r['pass_window']}; hard {r['hard_window']}", "unit": r["units"],
                       "message": f"{r['site']}: {r['band']} -> {r['outcome']} ({r['rule'] or 'no rule'}). {r['note']}".strip(),
                       "evidence": [str(Path(path).with_name('literature_verdicts.csv'))]})
    summ = {s: sum(c["status"] == s for c in checks) for s in ("pass", "warn", "fail", "not_applicable", "error")}
    verdict = "block" if any(c["severity"] == "critical" and c["status"] in ("fail", "error") for c in checks) \
        else ("caution" if any(c["status"] in ("fail", "warn", "error") for c in checks) else "clear")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"schema": "seismo-agents/checks/1", "generated_at": now_iso(),
                                      "checks": checks, "summary": summ, "verdict": verdict}, indent=2))


# -------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="litpriors", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("priors")
    v.add_argument("--checks")
    d = sub.add_parser("debt")
    d.add_argument("priors")
    d.add_argument("--bib", action="append", required=True)
    c = sub.add_parser("columns")
    c.add_argument("model")
    c.add_argument("--checks", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--surface")
    c.add_argument("--vp", default="Vp")
    c.add_argument("--vs", default="Vs")
    c.add_argument("--surface-var", default="auto", help="model surface variable (km, up); 'none' to ignore")
    k = sub.add_parser("catalog")
    k.add_argument("catalog")
    k.add_argument("--checks", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--surface")
    k.add_argument("--pairs", action="append", default=[])
    k.add_argument("--context")
    k.add_argument("--context-radius-km", type=float, default=50.0)
    s = sub.add_parser("score")
    s.add_argument("--checks", required=True)
    s.add_argument("--metrics", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--parent", nargs="+")
    s.add_argument("--context")
    s.add_argument("--e4-confirmed")
    s.add_argument("--checks-json")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "validate":
            res, code = validate(a.priors, a.checks)
        elif a.cmd == "debt":
            res, code = debt(a.priors, a.bib)
        elif a.cmd == "columns":
            res, code = columns(a.model, a.checks, a.out, a.surface, a.vp, a.vs, a.surface_var)
        elif a.cmd == "catalog":
            res, code = catalog(a.catalog, a.checks, a.out, a.surface, a.pairs, a.context, a.context_radius_km)
        else:
            res, code = score(a.checks, a.metrics, a.out, a.parent, a.context, a.e4_confirmed, a.checks_json)
    except (OSError, ValueError, KeyError) as e:
        _out({"status": "error", "message": f"{type(e).__name__}: {e}"}, EXIT_ERROR)
    _out(res, code)


if __name__ == "__main__":
    main()
