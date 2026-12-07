"""Statistics guards: seed stability, effective number of independent blocks, self-pairs.

Commands
  python -m seismo_agents.stats seed-spread --cmd "<command with {seed}>" --seeds N --key a.b
        [--category-key k] [--spread-tol X] [--spread-tol-rel R] [--flip-tol 0.0]
  python -m seismo_agents.stats block-n <csv> --x lon --y lat (--length-km L | --adjacent-corr --value v)
  python -m seismo_agents.stats self-pairs <pairs_file> [--id1 c --id2 c] [--catalog cat.csv]

Lessons: L091 (a Monte Carlo answer flipped with the seed; EXP-159), L090 (p-values on units closer than
the correlation length), L034 (self-pairs in nearest-neighbour results).
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from seismo_agents._common import (EXIT_ERROR, EXIT_FAIL, EXIT_OK, CheckResult, exit_code_for, emit, summarize,
                                   verdict)

KM_PER_DEG = 111.19492664455873


_exit_code = exit_code_for


# ----------------------------------------------------------------------------- seed-spread (L091, EXP-159)
def get_key(obj: Any, path: str) -> Any:
    """Value at a dotted key path ('a.b.0.c'); integer parts index lists."""
    cur = obj
    for part in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            if part not in cur:
                raise KeyError(f"key {part!r} not found (path {path!r})")
            cur = cur[part]
        else:
            raise KeyError(f"cannot descend into {type(cur).__name__} at {part!r} (path {path!r})")
    return cur


def _parse_json_stdout(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for line in reversed(text.splitlines()):          # last JSON line
        line = line.strip()
        if line.startswith(("{", "[")):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    start = text.find("{")                             # last resort: from the first brace
    if start >= 0:
        return json.loads(text[start:])
    raise ValueError("command output is not JSON")


def run_seeds(cmd: str, seeds: list[int], timeout: float | None = None,
              ok_codes: tuple[int, ...] = (0, 2)) -> list[dict[str, Any]]:
    """Run `cmd` once per seed (shell-free; '{seed}' replaced in every argument)."""
    tokens = shlex.split(cmd)
    if not any("{seed}" in t for t in tokens):
        raise ValueError("the command must contain the placeholder {seed}")
    runs = []
    for seed in seeds:
        args = [t.replace("{seed}", str(seed)) for t in tokens]
        rec: dict[str, Any] = {"seed": seed}
        try:
            p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
            rec["returncode"] = p.returncode
            if p.returncode not in ok_codes:
                rec["error"] = f"exit code {p.returncode}: {p.stderr.strip()[-300:]}"
            else:
                rec["output"] = _parse_json_stdout(p.stdout)
        except (subprocess.TimeoutExpired, FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        runs.append(rec)
    return runs


def seed_spread_stats(values: list[Any] | None = None, categories: list[Any] | None = None,
                      ) -> dict[str, Any]:
    """Mean, spread (max - min), std, min, max of numeric values; modal category and flip share."""
    out: dict[str, Any] = {}
    if values is not None:
        arr = np.asarray(values, dtype=float)
        n = arr.shape[0]
        out["n"] = int(n)
        out["values"] = arr.tolist()
        out["mean"] = np.mean(arr, axis=0).tolist()
        out["std"] = (np.std(arr, axis=0, ddof=1) if n > 1 else np.zeros(arr.shape[1:])).tolist()
        out["min"] = np.min(arr, axis=0).tolist()
        out["max"] = np.max(arr, axis=0).tolist()
        spread = np.max(arr, axis=0) - np.min(arr, axis=0)
        out["spread"] = spread.tolist()
        out["max_spread"] = float(np.max(spread))
        rel = spread / np.maximum(np.abs(np.mean(arr, axis=0)), np.finfo(float).tiny)
        out["max_rel_spread"] = float(np.max(rel))
        signs = np.sign(arr)
        out["sign_flip"] = bool(np.any((signs > 0).any(axis=0) & (signs < 0).any(axis=0)))
    if categories is not None:
        labels = [json.dumps(c, sort_keys=True) if not isinstance(c, str) else c for c in categories]
        vc = pd.Series(labels).value_counts()
        mode = vc.index[0]
        out["categories"] = {str(k): int(v) for k, v in vc.items()}
        out["modal_category"] = mode
        out["flip_share"] = float(1.0 - vc.iloc[0] / len(labels))
        out["category_changes"] = bool(len(vc) > 1)
    return out


def seed_spread_check(stats: dict[str, Any], spread_tol: float | None = None,
                      spread_tol_rel: float | None = None, flip_tol: float = 0.0,
                      n_errors: int = 0) -> CheckResult:
    """Fail if the category flips in more than `flip_tol` of seeds or the spread exceeds a tolerance."""
    if n_errors:
        return CheckResult(check_id="STATS_SEED_SPREAD", status="error", lesson_ids=["L091", "EXP-159"],
                           severity="critical", value=n_errors,
                           message=f"{n_errors} seed runs failed; the spread cannot be judged.")
    fails, warns = [], []
    thr = []
    if "flip_share" in stats:
        thr.append(f"category flip share <= {flip_tol}")
        if stats["flip_share"] > flip_tol:
            fails.append(f"the answer changes with the seed: {stats['categories']} "
                         f"(flip share {stats['flip_share']:.2f})")
    if "max_spread" in stats:
        if spread_tol is not None:
            thr.append(f"spread (max - min) <= {spread_tol}")
            if stats["max_spread"] > spread_tol:
                fails.append(f"spread {stats['max_spread']:.4g} exceeds {spread_tol}")
        if spread_tol_rel is not None:
            thr.append(f"spread / |mean| <= {spread_tol_rel}")
            if stats["max_rel_spread"] > spread_tol_rel:
                fails.append(f"relative spread {stats['max_rel_spread']:.3g} exceeds {spread_tol_rel}")
        if stats.get("sign_flip"):
            warns.append("the value changes sign across seeds")
    status = "fail" if fails else ("warn" if warns else "pass")
    value = stats.get("flip_share", stats.get("max_spread"))
    desc = []
    if "mean" in stats:
        m = stats["mean"]
        desc.append(f"mean {m if isinstance(m, list) else round(m, 6)}, spread {stats['max_spread']:.4g}")
    if "modal_category" in stats:
        desc.append(f"modal answer {stats['modal_category']!r}")
    msg = "; ".join(fails + warns) if (fails or warns) else "Stable across seeds: " + ", ".join(desc)
    return CheckResult(check_id="STATS_SEED_SPREAD", status=status, lesson_ids=["L091", "EXP-159"],
                       severity="critical", value=value, threshold="; ".join(thr), message=msg)


def seed_spread(cmd: str, n_seeds: int, key: str | None = None, category_key: str | None = None,
                seed_start: int = 0, spread_tol: float | None = None,
                spread_tol_rel: float | None = None, flip_tol: float = 0.0,
                timeout: float | None = None) -> tuple[CheckResult, dict[str, Any]]:
    if key is None and category_key is None:
        raise ValueError("give --key and/or --category-key")
    if n_seeds < 2:
        raise ValueError("need at least 2 seeds")
    runs = run_seeds(cmd, list(range(seed_start, seed_start + n_seeds)), timeout=timeout)
    vals, cats, errors = [], [], []
    for r in runs:
        if "error" in r:
            errors.append({"seed": r["seed"], "error": r["error"]})
            continue
        try:
            if key is not None:
                v = get_key(r["output"], key)
                vals.append(v)
                r["value"] = v
            if category_key is not None:
                c = get_key(r["output"], category_key)
                cats.append(c)
                r["category"] = c
        except (KeyError, IndexError, ValueError) as exc:
            errors.append({"seed": r["seed"], "error": str(exc)})
    stats: dict[str, Any] = {}
    if not errors:
        try:
            stats = seed_spread_stats(vals if key is not None else None,
                                      cats if category_key is not None else None)
        except (TypeError, ValueError) as exc:
            errors.append({"seed": None, "error": f"values are not numeric: {exc}"})
    check = seed_spread_check(stats, spread_tol, spread_tol_rel, flip_tol, n_errors=len(errors))
    details = {"command": "seed-spread", "cmd": cmd, "seeds": [r["seed"] for r in runs], "key": key,
               "category_key": category_key, "stats": stats, "errors": errors,
               "per_seed": [{k: r.get(k) for k in ("seed", "returncode", "value", "category")}
                            for r in runs]}
    return check, details


# ----------------------------------------------------------------------------- block-n (L090)
def to_km(x: np.ndarray, y: np.ndarray, coords: str = "deg") -> tuple[np.ndarray, np.ndarray]:
    """Local equirectangular projection (km) about the mean latitude; identity for km input."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if coords == "km":
        return x, y
    lat0 = np.nanmean(y)
    lon0 = math.degrees(math.atan2(np.nanmean(np.sin(np.radians(x))), np.nanmean(np.cos(np.radians(x)))))
    dlon = (x - lon0 + 180.0) % 360.0 - 180.0
    return dlon * KM_PER_DEG * math.cos(math.radians(lat0)), (y - lat0) * KM_PER_DEG


def n_eff_blocks(x_km: np.ndarray, y_km: np.ndarray, length_km: float) -> dict[str, Any]:
    """Occupied grid blocks of size L (min over four grid offsets) and nearest-neighbour distances."""
    if length_km <= 0:
        raise ValueError("length must be positive")
    ok = np.isfinite(x_km) & np.isfinite(y_km)
    x, y = x_km[ok], y_km[ok]
    n = int(len(x))
    counts = {}
    per_block = None
    for ox in (0.0, 0.5):
        for oy in (0.0, 0.5):
            ix = np.floor((x - x.min()) / length_km + ox).astype(np.int64)
            iy = np.floor((y - y.min()) / length_km + oy).astype(np.int64)
            keys = pd.Series(list(zip(ix.tolist(), iy.tolist())))
            vc = keys.value_counts()
            counts[f"offset_{ox}_{oy}"] = int(len(vc))
            if ox == 0.0 and oy == 0.0:
                per_block = vc
    n_eff = min(counts.values()) if counts else 0
    nn = np.array([])
    if n >= 2:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)
        nn = d[:, 1]
    return {"n_units": n, "length_km": float(length_km), "n_eff": int(n_eff),
            "n_blocks_by_offset": counts,
            "units_per_block": ({"min": int(per_block.min()), "median": float(per_block.median()),
                                 "max": int(per_block.max())} if per_block is not None and len(per_block) else None),
            "nn_dist_km": ({"min": float(nn.min()), "median": float(np.median(nn))} if nn.size else None),
            "share_units_with_neighbour_closer_than_L": float((nn < length_km).mean()) if nn.size else 0.0}


def lag1_autocorr(values: np.ndarray) -> float:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        raise ValueError("need at least 3 values for a lag-1 autocorrelation")
    a = v - v.mean()
    den = float(np.sum(a * a))
    if den == 0:
        raise ValueError("series is constant")
    return float(np.sum(a[:-1] * a[1:]) / den)


def n_eff_ar1(values: np.ndarray) -> dict[str, Any]:
    """n_eff = n (1 - r) / (1 + r) with r the lag-1 autocorrelation (capped at n when r < 0)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = int(len(v))
    r = lag1_autocorr(v)
    raw = n * (1.0 - r) / (1.0 + r) if r > -1 else float("inf")
    return {"n_units": n, "lag1_r": r, "n_eff_raw": float(raw), "n_eff": float(min(raw, n))}


def block_n_check(info: dict[str, Any], min_blocks: int = 10) -> CheckResult:
    """Warn when units are closer than L (p-values must use n_eff) or n_eff < min_blocks."""
    warns = []
    n_eff, n = info["n_eff"], info["n_units"]
    if info.get("share_units_with_neighbour_closer_than_L", 0) > 0:
        warns.append(f"{info['share_units_with_neighbour_closer_than_L']:.0%} of the {n} units have a "
                     f"neighbour closer than L = {info['length_km']:g} km; compute p-values with "
                     f"n_eff = {n_eff}, not n = {n}")
    if "lag1_r" in info and info["lag1_r"] > 0 and n_eff < n:
        warns.append(f"lag-1 autocorrelation r = {info['lag1_r']:.3f}; units are not independent "
                     f"(n_eff = {n_eff:.1f} of n = {n})")
    if n_eff < min_blocks:
        warns.append(f"n_eff = {n_eff:.1f} < {min_blocks}: too few independent blocks for a "
                     "meaningful p-value")
    return CheckResult(check_id="STATS_BLOCK_N", status="warn" if warns else "pass",
                       lesson_ids=["L090"], severity="major", value=n_eff,
                       threshold=f"n_eff >= {min_blocks}; no units closer than L",
                       message="; ".join(warns) if warns else f"n_eff = {n_eff} independent units.")


# ----------------------------------------------------------------------------- self-pairs (L034)
ID_FALLBACKS = (("id1", "id2"), ("evid1", "evid2"), ("event_id1", "event_id2"),
                ("event_id_1", "event_id_2"), ("ev1", "ev2"), ("id_1", "id_2"))


def _norm_id(v: Any) -> str:
    s = str(v).strip()
    if s.isdigit():
        return str(int(s))
    return s


def read_pairs(path: str | Path, id1: str | None = None, id2: str | None = None) -> pd.DataFrame:
    """Pairs from a hypoDD/GrowClust dt.cc/dt.ct file ('# id1 id2 ...' headers) or a CSV."""
    p = Path(path)
    with open(p) as f:
        first = ""
        for line in f:
            if line.strip():
                first = line.strip()
                break
    if first.startswith("#"):
        rows = []
        with open(p) as f:
            for lineno, line in enumerate(f, 1):
                s = line.strip()
                if not s.startswith("#"):
                    continue
                parts = s[1:].split()
                if len(parts) < 2:
                    raise ValueError(f"{p}:{lineno}: pair header needs two ids: {s!r}")
                rows.append({"id1": parts[0], "id2": parts[1], "line": lineno})
        return pd.DataFrame(rows, columns=["id1", "id2", "line"])
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    if id1 is None or id2 is None:
        for a, b in ID_FALLBACKS:
            if a in df.columns and b in df.columns:
                id1, id2 = a, b
                break
        else:
            raise ValueError(f"cannot find id columns in {list(df.columns)}; pass --id1/--id2")
    for c in (id1, id2):
        if c not in df.columns:
            raise ValueError(f"column {c!r} not in {list(df.columns)}")
    out = df.rename(columns={id1: "id1", id2: "id2"}).copy()
    out["line"] = np.arange(2, len(out) + 2)
    return out


def self_pairs_checks(pairs: pd.DataFrame, coords: pd.DataFrame | None = None,
                      max_list: int = 20) -> tuple[list[CheckResult], dict[str, Any]]:
    """Self-pairs and duplicate pairs (either order); coincident hypocentres if coordinates given.

    `coords` (optional) is indexed by normalised event id with columns lat, lon, depth_km.
    """
    a = pairs["id1"].map(_norm_id)
    b = pairs["id2"].map(_norm_id)
    self_mask = a == b
    key = pd.Series([tuple(sorted(t)) for t in zip(a, b)], index=pairs.index)
    dup_mask = key.duplicated(keep=False) & ~self_mask
    details: dict[str, Any] = {"n_pairs": int(len(pairs)), "n_self_pairs": int(self_mask.sum()),
                               "n_duplicate_rows": int(dup_mask.sum()),
                               "self_pairs": pairs.loc[self_mask, ["id1", "id2", "line"]].head(max_list).to_dict("records"),
                               "duplicate_pairs": pairs.loc[dup_mask, ["id1", "id2", "line"]].head(max_list).to_dict("records")}
    checks = [
        CheckResult(check_id="STATS_SELF_PAIRS", status="fail" if self_mask.any() else "pass",
                    lesson_ids=["L034"], severity="critical", value=int(self_mask.sum()),
                    threshold="0 pairs with id1 == id2",
                    message=(f"{int(self_mask.sum())} self-pairs (id1 == id2), e.g. lines "
                             f"{pairs.loc[self_mask, 'line'].head(5).tolist()}" if self_mask.any()
                             else "No self-pairs.")),
        CheckResult(check_id="STATS_DUPLICATE_PAIRS", status="fail" if dup_mask.any() else "pass",
                    lesson_ids=["L034"], severity="critical",
                    value=int(key[dup_mask].nunique()), threshold="0 duplicate pairs in either order",
                    message=(f"{int(key[dup_mask].nunique())} pairs appear more than once "
                             f"(either order), e.g. lines {pairs.loc[dup_mask, 'line'].head(5).tolist()}"
                             if dup_mask.any() else "No duplicate pairs.")),
    ]
    if coords is None:
        checks.append(CheckResult(check_id="STATS_COINCIDENT_PAIRS", status="not_applicable",
                                  lesson_ids=["L034"], severity="major",
                                  message="No coordinates given."))
    else:
        c1 = coords.reindex(a.values)
        c2 = coords.reindex(b.values)
        have = c1.notna().all(axis=1).values & c2.notna().all(axis=1).values
        same = have & (c1.values == c2.values).all(axis=1) & ~self_mask.values
        n_same = int(same.sum())
        details["n_pairs_without_coords"] = int((~have).sum())
        details["coincident_pairs"] = pairs.loc[same, ["id1", "id2", "line"]].head(max_list).to_dict("records")
        checks.append(CheckResult(
            check_id="STATS_COINCIDENT_PAIRS", status="warn" if n_same else "pass",
            lesson_ids=["L034"], severity="major", value=n_same,
            threshold="0 pairs of different ids with identical hypocentres",
            message=(f"{n_same} pairs of different ids have identical hypocentres (duplicate events?)"
                     if n_same else "No pairs with identical hypocentres.")))
    return checks, details


def _coords_from_catalog(path: str | Path) -> pd.DataFrame:
    cat = pd.read_csv(path, dtype={"event_id": str}, keep_default_na=False, na_values=[""])
    for c in ("event_id", "lat", "lon", "depth_km"):
        if c not in cat.columns:
            raise ValueError(f"catalog {path} lacks column {c!r}")
    cat["event_id"] = cat["event_id"].map(_norm_id)
    return cat.drop_duplicates("event_id").set_index("event_id")[["lat", "lon", "depth_km"]].astype(float)


def _coords_from_pair_columns(path: str | Path, pairs: pd.DataFrame, xyz1: str, xyz2: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    c1, c2 = xyz1.split(","), xyz2.split(",")
    if len(c1) != 3 or len(c2) != 3:
        raise ValueError("--xyz1/--xyz2 need three comma-separated column names")
    frames = []
    for ids, cols in ((pairs["id1"], c1), (pairs["id2"], c2)):
        f = df[cols].apply(pd.to_numeric, errors="coerce")
        f.columns = ["lat", "lon", "depth_km"]
        f.index = ids.map(_norm_id).values
        frames.append(f)
    allc = pd.concat(frames)
    return allc[~allc.index.duplicated()]


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.stats", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("seed-spread", help="rerun a command over seeds; spread and answer flips")
    s.add_argument("--cmd", dest="cmd_text", required=True,
                   help="command printing JSON, with {seed} placeholder")
    s.add_argument("--seeds", type=int, required=True)
    s.add_argument("--seed-start", type=int, default=0)
    s.add_argument("--key", default=None, help="dotted JSON key path of the numeric answer")
    s.add_argument("--category-key", default=None, help="dotted JSON key path of the categorical answer")
    s.add_argument("--spread-tol", type=float, default=None, help="max allowed (max - min)")
    s.add_argument("--spread-tol-rel", type=float, default=None, help="max allowed (max - min)/|mean|")
    s.add_argument("--flip-tol", type=float, default=0.0, help="max share of seeds off the modal category")
    s.add_argument("--timeout", type=float, default=None, help="seconds per run")
    b = sub.add_parser("block-n", help="effective number of independent blocks")
    b.add_argument("csv")
    b.add_argument("--x", default="lon")
    b.add_argument("--y", default="lat")
    b.add_argument("--coords", choices=("deg", "km"), default="deg")
    g = b.add_mutually_exclusive_group(required=True)
    g.add_argument("--length-km", type=float)
    g.add_argument("--adjacent-corr", action="store_true")
    b.add_argument("--value", default=None, help="series column for --adjacent-corr")
    b.add_argument("--order", default=None, help="column to order the series by (default file order)")
    b.add_argument("--min-blocks", type=int, default=10)
    p = sub.add_parser("self-pairs", help="self-pairs and duplicate pairs in a pair list")
    p.add_argument("pairs_file")
    p.add_argument("--id1", default=None)
    p.add_argument("--id2", default=None)
    p.add_argument("--catalog", default=None, help="canonical catalog for hypocentres (event_id, lat, lon, depth_km)")
    p.add_argument("--xyz1", default=None, help="CSV pair file: 'lat1,lon1,depth1' columns")
    p.add_argument("--xyz2", default=None, help="CSV pair file: 'lat2,lon2,depth2' columns")
    args = ap.parse_args(argv)

    try:
        if args.command == "seed-spread":
            check, payload = seed_spread(args.cmd_text, args.seeds, args.key, args.category_key, args.seed_start,
                                         args.spread_tol, args.spread_tol_rel, args.flip_tol, args.timeout)
            checks = [check]
        elif args.command == "block-n":
            df = pd.read_csv(args.csv)
            if args.adjacent_corr:
                if not args.value:
                    raise ValueError("--adjacent-corr needs --value <column>")
                if args.order:
                    df = df.sort_values(args.order, kind="mergesort")
                info = n_eff_ar1(df[args.value].to_numpy())
                info["mode"] = "adjacent-corr"
            else:
                xk, yk = to_km(df[args.x].to_numpy(), df[args.y].to_numpy(), args.coords)
                info = n_eff_blocks(xk, yk, args.length_km)
                info["mode"] = "grid"
            checks = [block_n_check(info, args.min_blocks)]
            payload = {"command": "block-n", "csv": args.csv, **info}
        else:
            pairs = read_pairs(args.pairs_file, args.id1, args.id2)
            coords = None
            if args.catalog:
                coords = _coords_from_catalog(args.catalog)
            elif args.xyz1 and args.xyz2:
                coords = _coords_from_pair_columns(args.pairs_file, pairs, args.xyz1, args.xyz2)
            checks, details = self_pairs_checks(pairs, coords)
            payload = {"command": "self-pairs", "pairs_file": args.pairs_file, **details}
    except Exception as exc:
        res = CheckResult(check_id=f"STATS_{args.command.upper().replace('-', '_')}", status="error",
                          severity="critical", message=f"{type(exc).__name__}: {exc}")
        emit({"command": args.command, "checks": [res.to_dict()], "summary": summarize([res]),
              "verdict": verdict([res])}, EXIT_ERROR)
        return
    payload.update(checks=[c.to_dict() for c in checks], summary=summarize(checks), verdict=verdict(checks))
    emit(payload, _exit_code(checks))


if __name__ == "__main__":
    main(sys.argv[1:])
