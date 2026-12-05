"""Catalog tools: map a source catalog to the canonical table (DESIGN 3.4) and summarize it.

Commands
  python -m seismo_agents.catalog normalize <config> <source> <out> [--catalog-id ID]
  python -m seismo_agents.catalog summary <catalog>

Lessons: L009 and L011 (know each catalog's depth datum; an undocumented datum stays "unknown"
and both readings are carried), L010 (never write coordinates or ids with too few significant
digits), L127 (never drop rows).

The `<config>` of `normalize` is either a region config (top-level `catalogs:` list, one entry
chosen with --catalog-id, by matching the source file name against the entry's `path`, or as the
only entry) or a small YAML holding one catalog entry. Keys read from the entry:

  columns:        {canonical_name: source_column}  (the inverse direction is also accepted)
                  canonical names as in DESIGN 3.4, plus year/month/day/hour/minute/second when
                  the source has no single time column
  depth_datum:    sea_level | surface | unknown   (default unknown, with a warning)
  depth_unit:     km | m                           (default km; also applies to raw_depth_km, sig_z_km)
  depth_positive: down | up                        (default down; "up" means elevation-style values)
  distance_unit:  km | m | deg                     (for dist_min_km, default km)
  time_format:    strptime format | epoch | epoch_ms  (default: ISO 8601, then pandas "mixed")
  time_zone:      zone of naive times              (default UTC)
  mag_type:       constant magnitude label when the source has no mag_type column
  sep, names, skiprows: CSV reading options ("whitespace" for blank-separated text)

The region schema allows only `columns` and `depth_datum` of these keys in a catalog entry; give
the others with `--set KEY=VALUE` (repeatable, values parsed as YAML), e.g. `--set depth_unit=m`,
or put the whole entry in a small YAML.
"""
from __future__ import annotations

import argparse
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from seismo_agents._common import (EXIT_ERROR, EXIT_FAIL, EXIT_OK, CheckResult, exit_code_for, emit, summarize,
                                   verdict)

CANONICAL = ["event_id", "time", "lat", "lon", "depth_km", "depth_datum", "raw_depth_km",
             "sig_z_km", "tier", "n_sta", "n_phase", "gap_deg", "dist_min_km", "magnitude",
             "mag_type", "unit", "flags"]
REQUIRED = ["event_id", "time", "lat", "lon", "depth_km", "depth_datum"]
TIME_PARTS = ["year", "month", "day", "hour", "minute", "second"]
DATUMS = ("sea_level", "surface", "unknown")
DATUM_ALIASES = {
    "sea_level": "sea_level", "sealevel": "sea_level", "sea level": "sea_level", "msl": "sea_level",
    "bsl": "sea_level", "below_sea_level": "sea_level", "geoid": "sea_level",
    "surface": "surface", "ground": "surface", "ground_surface": "surface", "seafloor": "surface",
    "below_surface": "surface", "local_surface": "surface",
    "unknown": "unknown", "": "unknown", "none": "unknown", "null": "unknown", "nan": "unknown",
}
INT_COLUMNS = ["n_sta", "n_phase"]
FLOAT_COLUMNS = ["lat", "lon", "depth_km", "raw_depth_km", "sig_z_km", "gap_deg", "dist_min_km",
                 "magnitude"]
TEXT_COLUMNS = ["tier", "mag_type", "unit", "flags"]
BLANKS = {"", "nan", "NaN", "NA", "N/A", "None", "none", "null", "NULL"}
DEFAULT_DEPTHS_KM = (0.0, 1.0, 5.0, 6.0, 8.0, 10.0, 33.0)


_exit_code = exit_code_for


# ----------------------------------------------------------------------------- config
def load_catalog_spec(config: str | Path | dict, catalog_id: str | None = None,
                      source: str | Path | None = None) -> dict[str, Any]:
    """Return the catalog entry (with a `columns` mapping) from a region config or a small YAML."""
    if isinstance(config, dict):
        cfg = config
    else:
        with open(config) as f:
            cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"config {config} is not a mapping")
    if "catalogs" in cfg:
        entries = cfg["catalogs"]
        if isinstance(entries, dict):        # {id: entry} form
            entries = [dict(v, id=k) for k, v in entries.items()]
        if not entries:
            raise ValueError("config has an empty `catalogs` list")
        if catalog_id is not None:
            hits = [e for e in entries if str(e.get("id")) == str(catalog_id)]
            if not hits:
                raise ValueError(f"no catalog with id {catalog_id!r}; ids: {[e.get('id') for e in entries]}")
            return hits[0]
        if source is not None:
            name = Path(source).name
            hits = [e for e in entries if e.get("path") and Path(str(e["path"])).name == name]
            if len(hits) == 1:
                return hits[0]
        if len(entries) == 1:
            return entries[0]
        raise ValueError(f"several catalogs in config; pass --catalog-id (ids: {[e.get('id') for e in entries]})")
    if isinstance(cfg.get("catalog"), dict):
        return cfg["catalog"]
    if "columns" in cfg:
        return cfg
    raise ValueError("config has no `catalogs`, `catalog` or `columns` key")


def canonical_mapping(columns: dict[str, Any]) -> dict[str, str]:
    """{canonical_or_time_part: source_column}; accepts either direction of the mapping."""
    if not isinstance(columns, dict) or not columns:
        raise ValueError("catalog entry needs a non-empty `columns` mapping")
    known = set(CANONICAL) | set(TIME_PARTS)
    cols = {str(k): v for k, v in columns.items() if v not in (None, "")}
    if all(k in known for k in cols):
        return {k: str(v) for k, v in cols.items()}
    if all(str(v) in known for v in cols.values()):
        inverted: dict[str, str] = {}
        for k, v in cols.items():
            if str(v) in inverted:
                raise ValueError(f"two source columns map to {v!r}")
            inverted[str(v)] = k
        return inverted
    bad = sorted(k for k in cols if k not in known)
    raise ValueError(f"`columns` keys must be canonical names {sorted(known)}; unknown: {bad}")


# ----------------------------------------------------------------------------- reading
def read_source_text(path: str | Path, spec: dict[str, Any] | None = None) -> pd.DataFrame:
    """Read a source catalog with every value as text (so written precision can be inspected)."""
    spec = spec or {}
    p = Path(path)
    if p.suffix.lower() in (".parquet", ".pq") or spec.get("format") == "parquet":
        try:
            df = pd.read_parquet(p)
        except ImportError as exc:
            raise RuntimeError("reading Parquet needs pyarrow (not installed); give a CSV") from exc
        out = pd.DataFrame(index=df.index)
        for c in df.columns:
            if pd.api.types.is_float_dtype(df[c]):
                out[str(c)] = df[c].map(lambda v: "" if pd.isna(v) else repr(float(v)))
            else:
                out[str(c)] = df[c].map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
        return out.astype(object)
    sep = spec.get("sep", ",")
    if sep in ("whitespace", "space", " ", r"\s+"):
        sep = r"\s+"
    kw: dict[str, Any] = dict(sep=sep, dtype=str, keep_default_na=False, na_values=[],
                              skipinitialspace=True)
    if sep == r"\s+":
        kw.pop("skipinitialspace")
        kw["engine"] = "python"
    if spec.get("names"):
        kw["header"] = None
        kw["names"] = list(spec["names"])
    if spec.get("skiprows"):
        kw["skiprows"] = int(spec["skiprows"])
    df = pd.read_csv(p, **kw)
    df.columns = [str(c).strip() for c in df.columns]
    return df.apply(lambda s: s.astype(str).str.strip()).astype(object)


def _blank(text: pd.Series) -> pd.Series:
    return text.astype(str).str.strip().isin(BLANKS)


def _to_num(text: pd.Series) -> tuple[pd.Series, int]:
    t = text.astype(str).str.strip()
    blank = t.isin(BLANKS)
    num = pd.to_numeric(t.where(~blank, None), errors="coerce").astype(float)
    return num, int((num.isna() & ~blank).sum())


def _parse_time(text: pd.Series, fmt: str | None, tz: str | None) -> pd.Series:
    t = text.astype(str).str.strip()
    blank = t.isin(BLANKS)
    t = t.where(~blank, None)
    if fmt in ("epoch", "epoch_s", "unix"):
        return pd.to_datetime(pd.to_numeric(t, errors="coerce"), unit="s", utc=True)
    if fmt in ("epoch_ms", "unix_ms"):
        return pd.to_datetime(pd.to_numeric(t, errors="coerce"), unit="ms", utc=True)
    utc = tz in (None, "", "UTC", "utc", "Z")
    if fmt:
        parsed = pd.to_datetime(t, format=fmt, errors="coerce", utc=utc)
    else:
        parsed = pd.to_datetime(t, format="ISO8601", errors="coerce", utc=utc)
        n_bad = int((parsed.isna() & ~blank).sum())
        if n_bad:
            alt = pd.to_datetime(t, format="mixed", errors="coerce", utc=utc)
            if int((alt.isna() & ~blank).sum()) < n_bad:
                parsed = alt
    if not utc:
        if getattr(parsed.dt, "tz", None) is None:
            parsed = parsed.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
        parsed = parsed.dt.tz_convert("UTC")
    return parsed


def _time_from_parts(src: pd.DataFrame, mapping: dict[str, str]) -> tuple[pd.Series, int]:
    parts, bad = {}, 0
    for p in TIME_PARTS:
        if p in mapping:
            parts[p], b = _to_num(src[mapping[p]])
            bad += b
        else:
            parts[p] = pd.Series(0.0, index=src.index)
    base = pd.to_datetime(pd.DataFrame({"year": parts["year"], "month": parts["month"],
                                        "day": parts["day"]}), errors="coerce", utc=True)
    t = (base + pd.to_timedelta(parts["hour"], unit="h") + pd.to_timedelta(parts["minute"], unit="m")
         + pd.to_timedelta(parts["second"], unit="s"))
    return t, bad


# ----------------------------------------------------------------------------- precision (L010)
def decimals_and_digits(text: pd.Series) -> pd.DataFrame:
    """Decimal places and significant digits of numbers as written (trailing zeros count)."""
    dps, sds = [], []
    for v in text.astype(str):
        v = v.strip()
        try:
            d = Decimal(v)
        except (InvalidOperation, ValueError):
            dps.append(np.nan)
            sds.append(np.nan)
            continue
        if not d.is_finite():
            dps.append(np.nan)
            sds.append(np.nan)
            continue
        tup = d.as_tuple()
        dps.append(max(0, -int(tup.exponent)))
        digits = list(tup.digits)
        while len(digits) > 1 and digits[0] == 0:
            digits.pop(0)
        sds.append(len(digits))
    return pd.DataFrame({"decimals": dps, "sig_digits": sds}, index=text.index)


def check_coord_precision(src_text: pd.DataFrame, lat_col: str, lon_col: str, *,
                          fail_decimals: int = 2, warn_decimals: int = 3,
                          max_coarse_share: float = 0.10, dup_warn_share: float = 0.20,
                          ) -> tuple[CheckResult, dict[str, Any]]:
    """Fail when coordinates were written with too few decimals (e.g. %.4g: -125.1, 11 km).

    A value is coarse when it has fewer than `fail_decimals` decimal places as written; the check
    fails when more than `max_coarse_share` of a column is coarse, warns at `warn_decimals`, and
    also warns when many rows share an identical written (lat, lon) pair (repeated rounded values).
    """
    details: dict[str, Any] = {}
    status, msgs = "pass", []
    worst_share = 0.0
    for name, col in (("lat", lat_col), ("lon", lon_col)):
        t = src_text[col]
        keep = ~_blank(t)
        dd = decimals_and_digits(t[keep]).dropna()
        if dd.empty:
            details[name] = {"n": 0}
            continue
        share_fail = float((dd["decimals"] < fail_decimals).mean())
        share_warn = float((dd["decimals"] < warn_decimals).mean())
        details[name] = {"column": col, "n": int(len(dd)),
                         "median_decimals": float(dd["decimals"].median()),
                         "max_decimals": int(dd["decimals"].max()),
                         "median_sig_digits": float(dd["sig_digits"].median()),
                         f"share_below_{fail_decimals}_decimals": round(share_fail, 4),
                         f"share_below_{warn_decimals}_decimals": round(share_warn, 4)}
        worst_share = max(worst_share, share_fail)
        if share_fail > max_coarse_share:
            status = "fail"
            msgs.append(f"{name} ({col}): {share_fail:.0%} of values have fewer than {fail_decimals} "
                        f"decimals (median {details[name]['median_decimals']:.0f}); likely %g-style "
                        "truncation")
        elif share_warn > max_coarse_share:
            if status == "pass":
                status = "warn"
            msgs.append(f"{name} ({col}): {share_warn:.0%} of values have fewer than {warn_decimals} decimals")
    pair = src_text[lat_col].astype(str) + "|" + src_text[lon_col].astype(str)
    pair = pair[~(_blank(src_text[lat_col]) | _blank(src_text[lon_col]))]
    dup_share = float(pair.duplicated(keep=False).mean()) if len(pair) else 0.0
    details["repeated_latlon_share"] = round(dup_share, 4)
    if len(pair) >= 20 and dup_share > dup_warn_share:
        if status == "pass":
            status = "warn"
        msgs.append(f"{dup_share:.0%} of rows share an identical written (lat, lon) with another row "
                    "(rounded or fixed epicentres)")
    res = CheckResult(
        check_id="CATALOG_COORD_PRECISION", status=status, lesson_ids=["L010"], severity="critical",
        value=round(worst_share, 4),
        threshold=(f"share of values with < {fail_decimals} decimals <= {max_coarse_share}; "
                   f"warn below {warn_decimals} decimals"),
        message="; ".join(msgs) if msgs else "Coordinates are written with enough decimals.")
    return res, details


def check_id_precision(ids_text: pd.Series) -> CheckResult:
    """Fail on ids written in scientific notation (lossy); warn on float-like ids ('123.0')."""
    t = ids_text.astype(str).str.strip()
    sci = t.str.fullmatch(r"[+-]?\d+(\.\d+)?[eE][+-]?\d+")
    flt = t.str.fullmatch(r"[+-]?\d+\.0+")
    n_sci, n_flt = int(sci.sum()), int(flt.sum())
    if n_sci:
        status = "fail"
        msg = (f"{n_sci} event ids are written in scientific notation (e.g. {t[sci].iloc[0]!r}); "
               "digits were lost")
    elif n_flt:
        status = "warn"
        msg = f"{n_flt} event ids look like floats (e.g. {t[flt].iloc[0]!r}); write ids as text"
    else:
        status, msg = "pass", "Event ids are written as text without lost digits."
    return CheckResult(check_id="CATALOG_ID_PRECISION", status=status, lesson_ids=["L010"],
                       severity="critical", value=n_sci, threshold="0 ids in scientific notation",
                       message=msg)


# ----------------------------------------------------------------------------- shared checks
def check_depth_datum(datum: pd.Series) -> CheckResult:
    vc = datum.astype(str).value_counts().to_dict()
    n_unknown = int(vc.get("unknown", 0))
    if n_unknown:
        return CheckResult(
            check_id="CATALOG_DEPTH_DATUM", status="warn", lesson_ids=["L009", "L011"],
            severity="major", value=n_unknown, threshold="0 rows with unknown datum",
            message=(f"{n_unknown} of {len(datum)} rows have an unknown depth datum. Do not assume "
                     "one: carry both readings (below sea level and below the surface) through the "
                     "analysis, or document the datum in the config."))
    return CheckResult(check_id="CATALOG_DEPTH_DATUM", status="pass", lesson_ids=["L009", "L011"],
                       severity="major", value=0, threshold="0 rows with unknown datum",
                       message=f"Depth datum known for every row: {vc}.")


def check_duplicate_ids(ids: pd.Series, max_list: int = 20) -> tuple[CheckResult, list[str]]:
    s = ids.astype(str).str.strip()
    dup = s[s.duplicated(keep=False) & ~s.isin(BLANKS)]
    uniq = sorted(dup.unique().tolist())
    status = "fail" if uniq else "pass"
    msg = (f"{len(uniq)} event ids occur more than once ({len(dup)} rows), e.g. {uniq[:5]}"
           if uniq else "Event ids are unique.")
    return (CheckResult(check_id="CATALOG_DUPLICATE_IDS", status=status, lesson_ids=["L010"],
                        severity="major", value=len(uniq), threshold="0 duplicated ids",
                        message=msg), uniq[:max_list])


def check_coord_range(lat: pd.Series, lon: pd.Series) -> CheckResult:
    bad = ((lat < -90) | (lat > 90) | (lon < -180) | (lon > 360)).fillna(False)
    n = int(bad.sum())
    return CheckResult(check_id="CATALOG_COORD_RANGE", status="fail" if n else "pass",
                       severity="major", value=n,
                       threshold="lat in [-90, 90], lon in [-180, 360]",
                       message=(f"{n} rows have coordinates out of range (kept, not dropped)" if n
                                else "Coordinates are within range."))


def fixed_depth_values(depth: pd.Series, min_count: int = 5, spike_ratio: float = 5.0,
                       window_km: float = 1.0,
                       defaults: tuple[float, ...] = DEFAULT_DEPTHS_KM) -> dict[str, Any]:
    """Depth values repeated far more often than their neighbours (fixed or default depths)."""
    d = depth.dropna().astype(float).round(6)
    n = int(len(d))
    out: dict[str, Any] = {"n": n, "fixed_values": [], "share_fixed": 0.0, "defaults": {}}
    if n == 0:
        return out
    vc = d.value_counts()
    vals = vc.index.to_numpy(dtype=float)
    cnts = vc.to_numpy(dtype=float)
    flagged = []
    for v, c in zip(vals, cnts):
        if c < min_count:
            continue
        near = (np.abs(vals - v) <= window_km) & (vals != v)
        ref = float(cnts[near].mean()) if near.any() else 0.0
        ratio = c / ref if ref > 0 else float("inf")
        if ratio >= spike_ratio:
            flagged.append({"depth_km": float(v), "count": int(c), "share": round(c / n, 4),
                            "spike_ratio": None if ratio == float("inf") else round(ratio, 1)})
    flagged.sort(key=lambda r: -r["count"])
    out["fixed_values"] = flagged
    out["share_fixed"] = round(sum(r["count"] for r in flagged) / n, 4)
    out["defaults"] = {f"{v:g}": int((d == v).sum()) for v in defaults}
    return out


def check_fixed_depths(depth: pd.Series, warn_share: float = 0.01, **kw: Any) -> tuple[CheckResult, dict]:
    info = fixed_depth_values(depth, **kw)
    share = info["share_fixed"]
    status = "warn" if share > warn_share else "pass"
    vals = ", ".join(f"{r['depth_km']:g} km (n={r['count']})" for r in info["fixed_values"][:5])
    msg = (f"{share:.1%} of events sit on repeated identical depths ({vals}); flag them as fixed "
           "depths and keep them out of depth interpretation" if status == "warn"
           else "No repeated fixed or default depths above the threshold.")
    return (CheckResult(check_id="CATALOG_FIXED_DEPTHS", status=status, lesson_ids=["L036"],
                        severity="major", value=share, threshold=f"share of fixed depths <= {warn_share}",
                        message=msg), info)


# ----------------------------------------------------------------------------- normalize
def _datum_from_text(values: pd.Series) -> tuple[pd.Series, list[str]]:
    low = values.astype(str).str.strip().str.lower()
    mapped = low.map(lambda v: DATUM_ALIASES.get(v))
    bad = sorted(set(values[mapped.isna()].astype(str)))
    return mapped, bad


def normalize(config: str | Path | dict, source: str | Path, out: str | Path,
              catalog_id: str | None = None, keep_extra: bool = True,
              overrides: dict[str, Any] | None = None,
              **precision_kw: Any) -> tuple[dict[str, Any], list[CheckResult]]:
    """Map a source catalog to the canonical table and write it. Never drops a row."""
    spec = dict(load_catalog_spec(config, catalog_id=catalog_id, source=source))
    spec.update(overrides or {})
    mapping = canonical_mapping(spec.get("columns", {}))
    src = read_source_text(source, spec)
    n_in = int(len(src))
    missing_src = sorted({c for c in mapping.values() if c not in src.columns})
    if missing_src:
        raise ValueError(f"source lacks mapped columns {missing_src}; it has {list(src.columns)}")
    need = [c for c in ("event_id", "lat", "lon", "depth_km") if c not in mapping]
    if "time" not in mapping and not {"year", "month", "day"} <= set(mapping):
        need.append("time (or year/month/day)")
    if need:
        raise ValueError(f"`columns` mapping lacks required canonical columns: {need}")

    checks: list[CheckResult] = []
    conversions: list[str] = []
    parse_bad: dict[str, int] = {}
    out_df = pd.DataFrame(index=src.index)
    keep_raw_text: set[str] = set()

    out_df["event_id"] = src[mapping["event_id"]].astype(str).str.strip()

    if "time" in mapping:
        t = _parse_time(src[mapping["time"]], spec.get("time_format"), spec.get("time_zone"))
        bad = int((t.isna() & ~_blank(src[mapping["time"]])).sum())
        if bad:
            keep_raw_text.add(mapping["time"])
    else:
        t, bad = _time_from_parts(src, mapping)
        conversions.append("time assembled from year/month/day/hour/minute/second")
    parse_bad["time"] = bad
    out_df["time"] = t.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ").astype(object).where(t.notna(), "")

    depth_unit = str(spec.get("depth_unit", spec.get("depth_units", "km"))).lower()
    if depth_unit not in ("km", "m"):
        raise ValueError(f"depth_unit must be km or m, got {depth_unit!r}")
    ddiv = 1.0 if depth_unit == "km" else 1000.0     # m -> km; result rounded to source precision below
    positive = str(spec.get("depth_positive", spec.get("depth_sign", "down"))).lower()
    if positive in ("down", "positive_down", "depth"):
        dsign = 1.0
    elif positive in ("up", "positive_up", "elevation"):
        dsign = -1.0
    else:
        raise ValueError(f"depth_positive must be down or up, got {positive!r}")
    if ddiv != 1.0:
        conversions.append("depth m -> km")
    if dsign < 0:
        conversions.append("depth sign flipped (source positive up)")
    dist_unit = str(spec.get("distance_unit", "km")).lower()
    distconv = {"km": lambda x: x, "m": lambda x: x / 1000.0,
                "deg": lambda x: x * 111.19492664455873}.get(dist_unit)
    if distconv is None:
        raise ValueError(f"distance_unit must be km, m or deg, got {dist_unit!r}")

    for col in FLOAT_COLUMNS + INT_COLUMNS:
        if col not in mapping:
            out_df[col] = np.nan if col in FLOAT_COLUMNS else pd.Series(pd.NA, index=src.index, dtype="Int64")
            continue
        num, bad = _to_num(src[mapping[col]])
        parse_bad[col] = bad
        if bad:
            keep_raw_text.add(mapping[col])
        if col in ("depth_km", "raw_depth_km", "sig_z_km") and ddiv != 1.0:
            # m -> km: round to the written decimals + 3 so 38504.6 m gives 38.5046, not 38.50459999
            dp = decimals_and_digits(src[mapping[col]][num.notna()])["decimals"].max()
            num = (num / ddiv).round(int(dp) + 3 if pd.notna(dp) else 9)
        if col in ("depth_km", "raw_depth_km"):
            num = dsign * num
        elif col == "dist_min_km":
            num = distconv(num)
        if col in INT_COLUMNS:
            integral = num.dropna()
            if len(integral) and bool((integral == integral.round()).all()):
                num = num.astype("Int64")
        out_df[col] = num
    if dist_unit != "km" and "dist_min_km" in mapping:
        conversions.append(f"dist_min {dist_unit} -> km")

    # depth datum (L009/L011): never assumed
    const_datum = spec.get("depth_datum")
    const_mapped = None
    if const_datum is not None:
        const_mapped = DATUM_ALIASES.get(str(const_datum).strip().lower())
        if const_mapped is None:
            raise ValueError(f"depth_datum {const_datum!r} is not one of {DATUMS}")
    if "depth_datum" in mapping:
        datum, bad_vals = _datum_from_text(src[mapping["depth_datum"]])
        if bad_vals:
            raise ValueError(f"unrecognised depth_datum values {bad_vals[:5]}; use {DATUMS}")
        if const_mapped is not None:
            datum = datum.where(datum != "unknown", const_mapped)
    else:
        datum = pd.Series(const_mapped or "unknown", index=src.index)
    out_df["depth_datum"] = datum.astype(object)

    for col in TEXT_COLUMNS:
        if col in mapping:
            out_df[col] = src[mapping[col]].astype(str).str.strip().where(~_blank(src[mapping[col]]), "")
        elif col == "mag_type" and spec.get("mag_type"):
            out_df[col] = str(spec["mag_type"])
        else:
            out_df[col] = ""

    out_df = out_df[CANONICAL]
    if keep_extra:
        used = set(mapping.values()) - keep_raw_text
        for c in src.columns:
            if c not in used:
                name = f"src_{c}"
                while name in out_df.columns:
                    name = "src_" + name
                out_df[name] = src[c].values

    # ---- checks
    if len(out_df) != n_in:
        raise RuntimeError(f"row count changed in normalize: {n_in} in, {len(out_df)} out")
    prec, prec_details = check_coord_precision(src, mapping["lat"], mapping["lon"], **precision_kw)
    checks.append(prec)
    checks.append(check_id_precision(src[mapping["event_id"]]))
    checks.append(check_depth_datum(out_df["depth_datum"]))
    n_bad = sum(parse_bad.values())
    checks.append(CheckResult(
        check_id="CATALOG_PARSE", status="fail" if n_bad else "pass", severity="major",
        value=n_bad, threshold="0 unparseable values",
        message=(f"Values that could not be parsed (rows kept, source text kept in src_ columns): "
                 f"{ {k: v for k, v in parse_bad.items() if v} }" if n_bad
                 else "Every mapped value parsed.")))
    miss = {c: int((out_df[c].isna() | (out_df[c].astype(str) == "")).sum())
            for c in ("event_id", "time", "lat", "lon", "depth_km")}
    n_miss = sum(miss.values())
    checks.append(CheckResult(
        check_id="CATALOG_REQUIRED_VALUES", status="fail" if n_miss else "pass", severity="major",
        value=n_miss, threshold="0 blank required values",
        message=(f"Blank required values (rows kept): { {k: v for k, v in miss.items() if v} }"
                 if n_miss else "Every required value is present.")))
    checks.append(check_coord_range(out_df["lat"], out_df["lon"]))
    dup, dup_list = check_duplicate_ids(out_df["event_id"])
    checks.append(dup)

    # ---- write
    out = Path(out)
    csv_path = out.with_suffix(".csv") if out.suffix.lower() in (".parquet", ".pq") else out
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(csv_path, index=False)
    n_back = len(pd.read_csv(csv_path, dtype=str, keep_default_na=False, usecols=["event_id"]))
    if n_back != n_in:
        raise RuntimeError(f"written CSV has {n_back} rows, source had {n_in}")
    checks.insert(0, CheckResult(
        check_id="CATALOG_ROWS_PRESERVED", status="pass", lesson_ids=["L127"], severity="critical",
        value=n_in, threshold="rows out == rows in", message=f"{n_in} rows in, {n_back} rows written."))
    pq_path = None
    try:
        import pyarrow  # noqa: F401
        pq_path = csv_path.with_suffix(".parquet")
        out_df.to_parquet(pq_path, index=False)
    except ImportError:
        pq_path = None

    payload = {
        "command": "normalize", "source": str(source), "catalog_id": spec.get("id"),
        "out_csv": str(csv_path), "out_parquet": str(pq_path) if pq_path else None,
        "rows_in": n_in, "rows_out": n_back, "mapping": mapping,
        "depth_datum": sorted(set(out_df["depth_datum"])), "conversions": conversions,
        "precision": prec_details, "duplicate_ids": dup_list,
        "extra_columns": [c for c in out_df.columns if c.startswith("src_")],
    }
    return payload, checks


# ----------------------------------------------------------------------------- summary
def load_catalog(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(p)
    df = pd.read_csv(p, dtype={"event_id": str, "tier": str, "unit": str, "flags": str,
                               "depth_datum": str, "mag_type": str, "time": str},
                     keep_default_na=False, na_values=[""])
    return df


def summarize_catalog(df: pd.DataFrame, fixed_warn_share: float = 0.01,
                      ) -> tuple[dict[str, Any], list[CheckResult]]:
    checks: list[CheckResult] = []
    missing = [c for c in REQUIRED if c not in df.columns]
    checks.append(CheckResult(
        check_id="CATALOG_SCHEMA", status="fail" if missing else "pass", severity="major",
        value=len(missing), threshold="all required canonical columns present",
        message=(f"Missing required columns: {missing}" if missing
                 else "All required canonical columns present.")))

    def counts(col: str) -> dict[str, int] | None:
        if col not in df.columns:
            return None
        s = df[col].astype(object).where(df[col].notna(), "").astype(str).replace("", "(blank)")
        return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}

    def rng(col: str) -> dict[str, Any] | None:
        if col not in df.columns:
            return None
        x = pd.to_numeric(df[col], errors="coerce").dropna()
        if x.empty:
            return {"n": 0}
        q = x.quantile([0.05, 0.5, 0.95])
        return {"n": int(len(x)), "min": float(x.min()), "p05": float(q.iloc[0]),
                "median": float(q.iloc[1]), "p95": float(q.iloc[2]), "max": float(x.max())}

    out: dict[str, Any] = {"command": "summary", "n_events": int(len(df)),
                           "by_tier": counts("tier"), "by_unit": counts("unit"),
                           "by_depth_datum": counts("depth_datum"), "by_mag_type": counts("mag_type")}
    if "time" in df.columns:
        t = pd.to_datetime(df["time"], utc=True, errors="coerce", format="ISO8601")
        out["time_range"] = [str(t.min()), str(t.max())] if t.notna().any() else None
        out["by_year"] = {str(int(k)): int(v) for k, v in t.dt.year.value_counts().sort_index().items()}
        out["n_bad_time"] = int(t.isna().sum())
    out["depth_km"] = rng("depth_km")
    if "depth_km" in df.columns:
        d = pd.to_numeric(df["depth_km"], errors="coerce")
        out["n_depth_negative"] = int((d < 0).sum())
        fx, info = check_fixed_depths(d, warn_share=fixed_warn_share)
        out["fixed_depths"] = info
        checks.append(fx)
    out["magnitude"] = rng("magnitude")
    if "flags" in df.columns:
        fl = df["flags"].dropna().astype(str)
        exploded = fl[fl != ""].str.split(";").explode().str.strip()
        out["by_flag"] = {str(k): int(v) for k, v in exploded[exploded != ""].value_counts().items()}
    if "depth_datum" in df.columns:
        checks.append(check_depth_datum(df["depth_datum"].fillna("unknown")))
    if "event_id" in df.columns:
        dup, dup_list = check_duplicate_ids(df["event_id"].astype(str))
        out["duplicate_ids"] = dup_list
        checks.append(dup)
    return out, checks


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.catalog", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("normalize", help="map a source catalog to the canonical table")
    n.add_argument("config")
    n.add_argument("source")
    n.add_argument("out", help="output CSV path (Parquet written next to it if pyarrow exists)")
    n.add_argument("--catalog-id", default=None)
    n.add_argument("--no-extra", action="store_true", help="do not keep unmapped source columns")
    n.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a catalog-entry key, e.g. depth_unit=m (repeatable)")
    n.add_argument("--fail-decimals", type=int, default=2)
    n.add_argument("--warn-decimals", type=int, default=3)
    n.add_argument("--max-coarse-share", type=float, default=0.10)
    s = sub.add_parser("summary", help="counts, ranges, fixed depths, datum and duplicate ids")
    s.add_argument("catalog")
    s.add_argument("--fixed-warn-share", type=float, default=0.01)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "normalize":
            overrides = {}
            for kv in args.set:
                if "=" not in kv:
                    raise ValueError(f"--set needs KEY=VALUE, got {kv!r}")
                k, v = kv.split("=", 1)
                overrides[k.strip()] = yaml.safe_load(v)
            payload, checks = normalize(args.config, args.source, args.out, catalog_id=args.catalog_id,
                                        keep_extra=not args.no_extra, overrides=overrides,
                                        fail_decimals=args.fail_decimals,
                                        warn_decimals=args.warn_decimals,
                                        max_coarse_share=args.max_coarse_share)
        else:
            payload, checks = summarize_catalog(load_catalog(args.catalog), args.fixed_warn_share)
            payload["catalog"] = str(args.catalog)
    except Exception as exc:  # could not run: report error, never pass (A4)
        res = CheckResult(check_id=f"CATALOG_{args.cmd.upper()}", status="error", severity="critical",
                          message=f"{type(exc).__name__}: {exc}")
        emit({"command": args.cmd, "checks": [res.to_dict()], "summary": summarize([res]),
              "verdict": verdict([res])}, EXIT_ERROR)
        return
    payload.update(checks=[c.to_dict() for c in checks], summary=summarize(checks), verdict=verdict(checks))
    emit(payload, _exit_code(checks))


if __name__ == "__main__":
    main(sys.argv[1:])
