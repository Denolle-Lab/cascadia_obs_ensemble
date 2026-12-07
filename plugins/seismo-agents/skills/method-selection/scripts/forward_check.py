#!/usr/bin/env python3
"""Forward-operator check: compare a code's travel times with an exact or an independent reference.

Lesson (EXP-081, EXP-084, EXP-128, EXP-296): a ray tracer that was close to exact in a smooth model made
times too slow by up to 0.13 s (P) and 0.71 s (S) once the model had a thin slow seafloor layer (D-B162).
The error grew with distance, so station terms could not absorb it, and every test that used the same
tracer passed. Only a second, independent forward code found it. Run this check on the production model,
for P and S, by distance, before trusting any code that predicts travel times, and again after every change
of model class, grid spacing, node layout, build or ray-tracing parameter.

Commands
  stress-model  Thin-slow-top oceanic model from the plugin's prior registry, written as flat layers
                (depth_km = layer top, km below sea level; vp, vs in km/s; vs = 0 in water).
  geometry      Source-receiver table: phase, source_depth_km, receiver_depth_km, distance_km. Shallow
                sources just below a seafloor receiver are sampled densely: that is where tracers fail.
  reference     Exact first-arrival times (direct and head waves) in a flat layered model, through
                seismo_agents.locate1d (the same code as `seismo locate1d tt`).
  compare       Candidate times against reference times: coverage, bias (median), p95 and max of |dt| by
                phase and distance bin, and the trend of dt with distance and with source depth. Prints a
                JSON object with checks in the seismo-agents format; writes evidence tables with --out-dir.

Exit codes: 0 every check passed (or produced output), 2 a check failed, 1 could not run.

Defaults: P median |bias| <= 0.02 s and p95 |dt| <= 0.05 s (D-B015, a proposed forward-grid accuracy rule; its
status in the decision log is proposed). S: 0.035 s and 0.0875 s, the P rule scaled by Vp/Vs = 1.75 (proposed;
the same values as `validate_gates.py fwdcheck`); a region may override with --tol.
Trend: the spread of the per-bin median dt must stay within the phase's bias tolerance; a difference that
trends with distance or depth cannot be a station constant (EXP-084).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_LIB = Path(__file__).resolve().parents[3] / "lib"
if _LIB.is_dir() and str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

from seismo_agents import locate1d as L1D  # noqa: E402
from seismo_agents._common import CheckResult, exit_code_for, now_iso, summarize, verdict  # noqa: E402

LESSONS = ["EXP-081", "EXP-084", "EXP-128", "EXP-296"]
DEFAULT_TOL = {"P": (0.02, 0.05), "S": (0.035, 0.0875)}   # S = P x 1.75 (proposed)
DIST_EDGES = [0.0, 5.0, 10.0, 20.0, 50.0, 100.0, 150.0, 200.0, 300.0, np.inf]
DEPTH_EDGES = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, np.inf]       # km below the receiver
KEYS = ["event_id", "station", "phase", "source_depth_km", "receiver_depth_km", "distance_km"]
FLOAT_KEYS = {"source_depth_km", "receiver_depth_km", "distance_km"}


def _floats(s: str) -> np.ndarray:
    s = s.strip()
    if ":" in s:
        a, b, c = (float(v) for v in s.split(":"))
        return np.arange(a, b + c / 2, c)
    return np.array([float(v) for v in s.split(",") if v.strip()])


def _emit(payload: dict, results: list[CheckResult] | None = None, code: int | None = None) -> None:
    if results is not None:
        payload["checks"] = [r.to_dict() for r in results]
        payload["summary"] = summarize(results)
        payload["verdict"] = verdict(results)
        code = exit_code_for(results) if code is None else code
    print(json.dumps(payload, indent=2, default=str))
    sys.exit(0 if code is None else code)


# ------------------------------------------------------------------------------------------ fixtures
def stress_model(water_km: float = 2.8, sediment_km: float = 1.0, age_myr: float = 5.0, dz: float = 0.05,
                 max_depth_km: float = 60.0) -> pd.DataFrame:
    """Oceanic prior (registry oceanic_plate) with a slow sediment top, rendered as flat layers of
    thickness dz (velocities averaged at layer mid-points). A stress test, not a model of any region."""
    from seismo_agents.priors import reference_profile

    prof = reference_profile("oceanic_plate", age_myr, water_km,
                             overrides={"sediment_km": sediment_km, "dz_km": 0.25, "max_depth_km": max_depth_km})
    prof = prof.assign(vs=prof["vs"].fillna(0.0))
    zb = float(prof["depth_km"].max())
    mp = L1D.model_from_frame(prof, "P", interp="linear", dz=dz, z_bottom=zb)
    ms = L1D.model_from_frame(prof, "S", interp="linear", dz=dz, z_bottom=zb)
    out = pd.DataFrame({"depth_km": np.round(mp.z_top, 6), "vp": np.round(mp.v, 6), "vs": np.round(ms.v, 6)})
    out.loc[out["depth_km"] < water_km - 1e-9, "vs"] = 0.0          # water: no S
    out.attrs.update({"prior_id": prof.attrs.get("prior_id"), "dois": prof.attrs.get("dois", [])})
    return out


def geometry(receiver_depth_km: float, source_offsets_km, distances_km, phases=("P", "S")) -> pd.DataFrame:
    rows = [dict(phase=ph, source_depth_km=round(receiver_depth_km + float(dz), 6),
                 receiver_depth_km=receiver_depth_km, distance_km=float(x))
            for ph in phases for dz in source_offsets_km for x in distances_km]
    return pd.DataFrame(rows)


def reference_times(model: dict, geom: pd.DataFrame, flatten: bool = False) -> pd.DataFrame:
    """Exact first-arrival time for every row of geom (columns phase, source_depth_km, receiver_depth_km,
    distance_km). Rows that no ray can reach (S through water) get NaN."""
    need = {"phase", "source_depth_km", "receiver_depth_km", "distance_km"} - set(geom.columns)
    if need:
        raise ValueError(f"geometry table lacks columns {sorted(need)}")
    g = geom.copy()
    g["time_s"] = np.nan
    g["wave"] = ""
    ph1 = g["phase"].astype(str).str.upper().str[0]
    for (ph, zs, zr), idx in g.groupby([ph1, "source_depth_km", "receiver_depth_km"]).groups.items():
        x = g.loc[idx, "distance_km"].to_numpy(float)
        t, lab = L1D.first_arrival(model[ph], float(zs), float(zr), x, flatten=flatten)
        g.loc[idx, "time_s"] = np.where(np.isfinite(t), np.round(t, 6), np.nan)
        g.loc[idx, "wave"] = lab
    return g


# ------------------------------------------------------------------------------------------ compare
def _key_cols(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    keys = [k for k in KEYS if k in a.columns and k in b.columns]
    if "phase" not in keys:
        raise ValueError("both tables need a 'phase' column")
    if not ({"event_id", "station"} <= set(keys) or {"source_depth_km", "distance_km"} <= set(keys)):
        raise ValueError("join keys: (event_id, station, phase) or (phase, source_depth_km, distance_km)")
    return keys


def _prep(df: pd.DataFrame, keys: list[str], tcol: str) -> pd.DataFrame:
    if tcol not in df.columns:
        raise ValueError(f"time column {tcol!r} missing")
    out = df[keys + [tcol]].copy()
    out["phase"] = out["phase"].astype(str).str.upper().str[0]
    for k in keys:
        if k in FLOAT_KEYS:
            out[k] = out[k].astype(float).round(4)
        elif k != "phase":
            out[k] = out[k].astype(str)
    out[tcol] = pd.to_numeric(out[tcol], errors="coerce")
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 5 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def _binned(d: pd.DataFrame, col: str, edges, min_n: int) -> pd.DataFrame:
    cut = pd.cut(d[col], edges, right=False)
    rows = []
    for iv, g in d.groupby(cut, observed=True):
        r = g["dt"].to_numpy()
        rows.append(dict(bin=f"[{iv.left:g}, {iv.right:g})", n=len(r), median_dt=float(np.median(r)),
                         p95_abs_dt=float(np.percentile(np.abs(r), 95)), max_abs_dt=float(np.max(np.abs(r))),
                         used_for_trend=len(r) >= min_n))
    return pd.DataFrame(rows)


def compare(cand: pd.DataFrame, ref: pd.DataFrame, tol: dict, cand_col: str = "time_s", ref_col: str = "time_s",
            allow_missing: bool = False, min_bin_n: int = 5, out_dir: str | None = None):
    keys = _key_cols(cand, ref)
    c = _prep(cand, keys, cand_col).rename(columns={cand_col: "t_cand"})
    r = _prep(ref, keys, ref_col).rename(columns={ref_col: "t_ref"})
    if r.duplicated(keys).any() or c.duplicated(keys).any():
        raise ValueError(f"duplicate rows for keys {keys}")
    not_computable = int((~np.isfinite(r["t_ref"])).sum())
    r = r[np.isfinite(r["t_ref"])]
    m = r.merge(c, on=keys, how="left")
    missing = m[~np.isfinite(m["t_cand"].astype(float))]
    d = m[np.isfinite(m["t_cand"].astype(float))].copy()
    d["dt"] = d["t_cand"] - d["t_ref"]
    if "source_depth_km" in d.columns:
        zr = d["receiver_depth_km"] if "receiver_depth_km" in d.columns else 0.0
        d["depth_below_receiver_km"] = d["source_depth_km"] - zr

    results: list[CheckResult] = []
    evidence: list[str] = []
    bins_all = []
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        d.to_csv(Path(out_dir) / "forward_check_residuals.csv", index=False)
        missing.to_csv(Path(out_dir) / "forward_check_missing.csv", index=False)
        evidence = [str(Path(out_dir) / "forward_check_residuals.csv"), str(Path(out_dir) / "forward_check_bins.csv")]

    status = "pass" if len(missing) == 0 else ("warn" if allow_missing else "fail")
    results.append(CheckResult(
        "FORWARD_COVERAGE", status, LESSONS, "critical", value=int(len(missing)), threshold="0 missing", unit="rows",
        message=(f"{len(missing)} of {len(m)} computable reference rows have no finite candidate time"
                 + (f"; {not_computable} reference rows are not computable (no ray, e.g. S in water)"
                    if not_computable else "")
                 + (" (allowed by --allow-missing)" if allow_missing and len(missing) else "")),
        evidence=[str(Path(out_dir) / "forward_check_missing.csv")] if out_dir else []))

    stats = {}
    for ph in ("P", "S"):
        g = d[d["phase"] == ph]
        bias_tol, p95_tol = tol.get(ph, DEFAULT_TOL.get(ph, (0.02, 0.05)))
        if g.empty:
            for cid in ("BIAS", "P95", "DISTANCE_TREND", "DEPTH_TREND"):
                results.append(CheckResult(f"FORWARD_{cid}_{ph}", "not_applicable", LESSONS, "critical",
                                           message=f"no {ph} rows to compare"))
            continue
        dt = g["dt"].to_numpy()
        med, p95, mx = float(np.median(dt)), float(np.percentile(np.abs(dt), 95)), float(np.max(np.abs(dt)))
        stats[ph] = dict(n=int(len(dt)), median_dt=med, p95_abs_dt=p95, max_abs_dt=mx)
        results.append(CheckResult(f"FORWARD_BIAS_{ph}", "pass" if abs(med) <= bias_tol else "fail", LESSONS,
                                   "critical", value=round(med, 5), threshold=f"|median dt| <= {bias_tol} s", unit="s",
                                   message=f"{ph}: median candidate minus reference {med:+.4f} s (n {len(dt)})",
                                   evidence=evidence))
        results.append(CheckResult(f"FORWARD_P95_{ph}", "pass" if p95 <= p95_tol else "fail", LESSONS, "critical",
                                   value=round(p95, 5), threshold=f"p95 |dt| <= {p95_tol} s", unit="s",
                                   message=f"{ph}: p95 |dt| {p95:.4f} s, max {mx:.4f} s", evidence=evidence))
        for col, edges, cid, sev in (("distance_km", DIST_EDGES, "DISTANCE_TREND", "critical"),
                                     ("depth_below_receiver_km", DEPTH_EDGES, "DEPTH_TREND", "major")):
            if col not in g.columns:
                results.append(CheckResult(f"FORWARD_{cid}_{ph}", "not_applicable", LESSONS, sev,
                                           message=f"no {col} column"))
                continue
            b = _binned(g, col, edges, min_bin_n)
            b.insert(0, "phase", ph)
            b.insert(1, "binned_by", col)
            bins_all.append(b)
            used = b[b["used_for_trend"]]
            rho = _spearman(g[col].to_numpy(float), g["dt"].to_numpy(float))
            if len(used) < 2:
                results.append(CheckResult(f"FORWARD_{cid}_{ph}", "warn", LESSONS, sev,
                                           message=f"fewer than two {col} bins with >= {min_bin_n} rows: "
                                                   "trend not testable; extend the geometry", evidence=evidence))
                continue
            spread = float(used["median_dt"].max() - used["median_dt"].min())
            stats[ph][f"{cid.lower()}_spread_s"] = spread
            stats[ph][f"{cid.lower()}_spearman"] = rho
            results.append(CheckResult(
                f"FORWARD_{cid}_{ph}", "pass" if spread <= bias_tol else "fail", LESSONS, sev,
                value=round(spread, 5), threshold=f"spread of bin medians <= {bias_tol} s", unit="s",
                message=(f"{ph}: bin medians of dt span {spread:.4f} s across {col}"
                         + (f" (Spearman rho {rho:+.2f})" if rho is not None else "")
                         + ("; a trending difference is a code or model error, never a station term"
                            if spread > bias_tol else "")),
                evidence=evidence))
    if out_dir and bins_all:
        pd.concat(bins_all, ignore_index=True).to_csv(Path(out_dir) / "forward_check_bins.csv", index=False)
    return results, stats, dict(keys=keys, n_reference=int(len(m)), n_compared=int(len(d)), n_missing=int(len(missing)),
                                n_not_computable=not_computable)


def _parse_tol(items: list[str]) -> dict:
    tol = dict(DEFAULT_TOL)
    for it in items or []:
        ph, a, b = it.split(":")
        tol[ph.strip().upper()[0]] = (float(a), float(b))
    return tol


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="forward_check.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stress-model", help="thin-slow-top oceanic model as flat layers")
    s.add_argument("--water", type=float, default=2.8, help="seafloor depth, km below sea level")
    s.add_argument("--sediment", type=float, default=1.0, help="sediment thickness, km")
    s.add_argument("--age", type=float, default=5.0, help="plate age, Myr")
    s.add_argument("--dz", type=float, default=0.05, help="layer thickness, km")
    s.add_argument("--max-depth", type=float, default=60.0)
    s.add_argument("--out", required=True)
    g = sub.add_parser("geometry", help="source-receiver grid")
    g.add_argument("--receiver-depth", type=float, required=True, help="km below sea level (seafloor for an OBS)")
    g.add_argument("--source-offsets", default="0.25,0.5,1,1.5,2,3,5,7.5,10,15,20,30",
                   help="source depths below the receiver, km")
    g.add_argument("--distances", default="0,1,2,5,10,15,20,30,40,60,80,100,150,200,250", help="km")
    g.add_argument("--phases", default="P,S")
    g.add_argument("--out", required=True)
    r = sub.add_parser("reference", help="exact layered-model first arrivals for a geometry table")
    r.add_argument("--model", required=True, help="CSV depth_km, vp, vs (locate1d format)")
    r.add_argument("--geometry", required=True)
    r.add_argument("--interp", choices=["step", "linear"], default="step")
    r.add_argument("--layer-dz", type=float, default=0.25)
    r.add_argument("--flatten", action="store_true", help="Earth-flattening transform (match the candidate code)")
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare", help="candidate against reference times")
    c.add_argument("--candidate", required=True)
    c.add_argument("--reference", required=True)
    c.add_argument("--candidate-col", default="time_s")
    c.add_argument("--reference-col", default="time_s")
    c.add_argument("--tol", action="append", default=[], metavar="PHASE:BIAS:P95", help="e.g. P:0.02:0.05")
    c.add_argument("--min-bin-n", type=int, default=5)
    c.add_argument("--allow-missing", action="store_true", help="missing candidate rows warn instead of fail")
    c.add_argument("--out-dir")
    c.add_argument("--label", default="", help="what is compared, e.g. 'tomoDD mins 1 vs exact 1D, model X'")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "stress-model":
            df = stress_model(a.water, a.sediment, a.age, a.dz, a.max_depth)
            df.to_csv(a.out, index=False)
            _emit({"command": "stress-model", "out": a.out, "n_layers": int(len(df)), "prior_id": df.attrs["prior_id"],
                   "dois": df.attrs["dois"], "seafloor_km": a.water, "sediment_km": a.sediment,
                   "note": "a stress test with a thin slow top, not a model of any region"}, code=0)
        elif a.cmd == "geometry":
            df = geometry(a.receiver_depth, _floats(a.source_offsets), _floats(a.distances),
                          tuple(p.strip().upper() for p in a.phases.split(",")))
            df.to_csv(a.out, index=False)
            _emit({"command": "geometry", "out": a.out, "rows": int(len(df))}, code=0)
        elif a.cmd == "reference":
            model = L1D.read_model(a.model, interp=a.interp, dz=a.layer_dz)
            df = reference_times(model, pd.read_csv(a.geometry), flatten=a.flatten)
            df.to_csv(a.out, index=False)
            _emit({"command": "reference", "out": a.out, "rows": int(len(df)),
                   "not_computable": int(df["time_s"].isna().sum()), "flatten": a.flatten, "model": a.model}, code=0)
        else:
            res, stats, info = compare(pd.read_csv(a.candidate), pd.read_csv(a.reference), _parse_tol(a.tol),
                                       a.candidate_col, a.reference_col, a.allow_missing, a.min_bin_n, a.out_dir)
            payload = {"command": "compare", "label": a.label, "generated_at": now_iso(),
                       "candidate": a.candidate, "reference": a.reference, "info": info, "stats": stats}
            if a.out_dir:
                Path(a.out_dir, "forward_check.json").write_text(json.dumps(
                    {**payload, "checks": [x.to_dict() for x in res], "summary": summarize(res),
                     "verdict": verdict(res)}, indent=2, default=str))
            _emit(payload, res)
    except SystemExit:
        raise
    except Exception as exc:  # could not run: an error, never a pass
        err = CheckResult(f"FORWARD_{a.cmd.upper().replace('-', '_')}", "error", LESSONS, "critical",
                          message=f"could not run: {type(exc).__name__}: {exc}")
        _emit({"command": a.cmd}, [err])


if __name__ == "__main__":
    main(sys.argv[1:])
