"""catalog-interpret tools: claim register, report lint, thermal plausibility, depth-bias sensitivity.

Commands (each prints one JSON object; exit 0 = ran and passed, 2 = a check failed, 1 = could not run):

  claims-check <register.csv> [--versions v6.1,v6.3]
      Vocabulary, gates per input (a claim may not be 'known' on an input whose gate has not passed),
      sources for known claims, every claim on every listed catalog version.          EXP-142 EXP-181
  claims-downgrade <register.csv> --version V [--input depth] --reason "..." --out <new.csv>
      Downgrade at once every claim built on a withdrawn version or input; writes a new file.   EXP-142
  lint <file> [<file> ...]
      Universal quantifiers without a count; novelty words; 'negative' wording.   EXP-149 EXP-240 EXP-181 EXP-190
  thermal-point --age-myr A --depth-bsf-km Z [--model hsc|gdh1|both]
      Conductive-cooling temperature at a depth below the seafloor.
  thermal-d90 <catalog.csv> --age-col C --seafloor-col C (--unit-type T | --unit-type-col C |
        --region-config R --group-col unit) [--sediment-col C] [--bounds bounds.csv] [--datum sea_level|surface|both]
      Depth of the 90th percentile of seismicity, below the seafloor (or basement), converted to temperature with
      plate cooling, for oceanic_plate units only; ridge, transform, slab and crustal units are not_applicable
      with the test to use instead. A published D90 bound, where given, sets the band.   EXP-157 EXP-211 EXP-165
  depth-sensitivity <catalog.csv> --cmd "<command with {catalog}>" --category-key K --work-dir D
        [--shifts=-6,-3,3,6] [--offsets offsets.csv --group-cols unit,dist_class --dist-edges 15,30]
        [--sigma-col sig_z_km --random-draws 20] [--validated-error-km 3]
      Rerun a registered statistic on scratch copies of the catalog with depths shifted by the measured
      offsets against independent references (median and worst case), by a grid of uniform shifts, and by
      random draws; report the depth shift that flips the verdict.          EXP-173 EXP-250 EXP-262 (rule C5)

The input catalog is never changed. Shifted catalogs are scratch copies for a sensitivity test, never
products (constitution rule A1).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import erf, erfinv

_LIB = Path(__file__).resolve().parents[3] / "lib"
if _LIB.is_dir() and str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

from seismo_agents._common import (EXIT_ERROR, CheckResult, emit, exit_code_for, now_iso,  # noqa: E402
                                   summarize, verdict)
from seismo_agents.stats import _parse_json_stdout, get_key  # noqa: E402

# ----------------------------------------------------------------------------- vocabulary
INPUTS = ("epicentre", "time", "depth", "magnitude", "velocity", "mechanism", "waveform", "external")
GATED_INPUTS = ("depth", "magnitude", "velocity")
GATE_VALUES = ("passed", "failed", "pending", "unknown", "not_needed")
VERDICTS = ("supports", "rejects", "not_rejected", "inconclusive", "not_testable", "invalidated_by_input",
            "pending", "descriptive")
CONFIRMATORY = ("supports", "rejects", "not_rejected")
STATUSES = ("known", "pending")
REQUIRED = ("claim_id", "statement", "inputs", "catalog_version", "test", "verdict", "status", "source",
            "depth_gate", "magnitude_gate", "velocity_gate")


def _s(x: Any) -> str:
    """String value of a cell; empty for NaN."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x).strip()


def _inputs(cell: Any) -> list[str]:
    return [t.strip().lower() for t in re.split(r"[;,]", _s(cell)) if t.strip()]


# ----------------------------------------------------------------------------- claims-check
def claims_check(df: pd.DataFrame, versions: list[str] | None = None) -> tuple[list[CheckResult], dict[str, Any]]:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return [CheckResult("CLAIMS_SCHEMA", "error", ["EXP-142"], "critical", value=missing,
                            message=f"register lacks columns {missing}; template: templates/claims_register.csv")], {}
    checks: list[CheckResult] = []
    vocab_err, gate_fail, src_fail, logic_fail, warns = [], [], [], [], []
    for i, r in df.iterrows():
        cid = _s(r["claim_id"]) or f"row{i + 2}"
        ver = _s(r["catalog_version"])
        tag = f"{cid}@{ver}"
        ins = _inputs(r["inputs"])
        bad = [x for x in ins if x not in INPUTS]
        if not ins or bad:
            vocab_err.append(f"{tag}: inputs {ins or 'empty'} (allowed {INPUTS})")
        v, st = _s(r["verdict"]).lower(), _s(r["status"]).lower()
        if v not in VERDICTS:
            vocab_err.append(f"{tag}: verdict {v!r} (allowed {VERDICTS})")
        if st not in STATUSES:
            vocab_err.append(f"{tag}: status {st!r} (allowed {STATUSES})")
        for g in GATED_INPUTS:
            gv = _s(r[f"{g}_gate"]).lower()
            if gv not in GATE_VALUES:
                vocab_err.append(f"{tag}: {g}_gate {gv!r} (allowed {GATE_VALUES})")
                continue
            if g not in ins:
                continue
            if gv == "not_needed":
                if g == "magnitude":
                    if not _s(r.get("notes", "")):
                        warns.append(f"{tag}: magnitude used with magnitude_gate not_needed; state the "
                                     "within-segment limitation in notes (Tree E3)")
                else:
                    gate_fail.append(f"{tag}: uses {g} but {g}_gate is not_needed")
            elif gv != "passed" and st == "known":
                gate_fail.append(f"{tag}: status known but uses {g} whose gate is {gv}")
            elif gv != "passed" and v in CONFIRMATORY:
                gate_fail.append(f"{tag}: verdict {v} rests on {g} whose gate is {gv}; use pending, "
                                 "invalidated_by_input or descriptive")
        if st == "known" and not _s(r["source"]):
            src_fail.append(f"{tag}: known claim without a source table or report")
        test = _s(r["test"]).lower()
        if v == "supports" and (not test or test == "descriptive"):
            logic_fail.append(f"{tag}: 'supports' needs a registered test, not {test or 'nothing'}")
    dup = df.assign(_k=df["claim_id"].astype(str) + "@" + df["catalog_version"].astype(str))["_k"]
    dups = sorted(dup[dup.duplicated()].unique().tolist())
    if dups:
        vocab_err.append(f"duplicate claim_id@catalog_version: {dups}")

    checks.append(CheckResult("CLAIMS_VOCAB", "fail" if vocab_err else "pass", ["EXP-142"], "major",
                              value=len(vocab_err), message="; ".join(vocab_err[:20]) or "vocabulary valid"))
    checks.append(CheckResult("CLAIMS_INPUT_GATES", "fail" if gate_fail else ("warn" if warns else "pass"),
                              ["EXP-142", "EXP-262", "EXP-181"], "critical", value=len(gate_fail),
                              threshold="no known or confirmatory claim on an input whose gate has not passed",
                              message="; ".join((gate_fail + warns)[:20]) or "every claim's inputs passed their gates"))
    checks.append(CheckResult("CLAIMS_SOURCES", "fail" if src_fail else "pass", ["EXP-181", "EXP-188"], "major",
                              value=len(src_fail), message="; ".join(src_fail[:20]) or "every known claim has a source"))
    checks.append(CheckResult("CLAIMS_LOGIC", "fail" if logic_fail else "pass", ["EXP-179", "EXP-162"], "major",
                              value=len(logic_fail), message="; ".join(logic_fail[:20]) or "verdicts match tests"))

    present = sorted(df["catalog_version"].astype(str).unique().tolist())
    want = versions or present
    missing_v = {}
    if len(want) > 1:
        for cid, g in df.groupby(df["claim_id"].astype(str)):
            have = set(g["catalog_version"].astype(str))
            lack = [w for w in want if w not in have]
            if lack:
                missing_v[cid] = lack
    checks.append(CheckResult("CLAIMS_EVERY_VERSION", "warn" if missing_v else "pass", ["EXP-204", "EXP-142"],
                              "minor", value=len(missing_v),
                              message=(f"claims not run on every version {want}: {dict(list(missing_v.items())[:20])}"
                                       if missing_v else f"every claim is on every version {want}")))
    dep = df["inputs"].map(lambda c: "depth" in _inputs(c))
    summary = {"n_rows": int(len(df)), "versions": present,
               "depth_free": int((~dep).sum()), "depth_based": int(dep.sum()),
               "by_verdict": {k: int(v) for k, v in df["verdict"].astype(str).str.lower().value_counts().items()},
               "by_status": {k: int(v) for k, v in df["status"].astype(str).str.lower().value_counts().items()}}
    return checks, summary


# ----------------------------------------------------------------------------- claims-downgrade
def claims_downgrade(df: pd.DataFrame, version: str, input_: str | None, reason: str,
                     to: str = "pending") -> tuple[pd.DataFrame, list[str]]:
    if to not in ("pending", "invalidated_by_input"):
        raise ValueError("--to must be pending or invalidated_by_input")
    if input_ is not None and input_ not in INPUTS:
        raise ValueError(f"--input must be one of {INPUTS}")
    out = df.copy()
    for c in ("previous_verdict", "previous_status", "downgraded_at", "downgrade_reason"):
        if c not in out.columns:
            out[c] = ""
        out[c] = out[c].astype(object)
    sel = out["catalog_version"].astype(str) == str(version)
    if input_ is not None:
        sel &= out["inputs"].map(lambda c: input_ in _inputs(c))
    stamp = now_iso()
    ids = out.loc[sel, "claim_id"].astype(str).tolist()
    out.loc[sel, "previous_verdict"] = out.loc[sel, "verdict"]
    out.loc[sel, "previous_status"] = out.loc[sel, "status"]
    out.loc[sel, "verdict"] = to
    out.loc[sel, "status"] = "pending"
    if input_ in GATED_INPUTS:
        out[f"{input_}_gate"] = out[f"{input_}_gate"].astype(object)
        out.loc[sel, f"{input_}_gate"] = "failed"
    out.loc[sel, "downgraded_at"] = stamp
    out.loc[sel, "downgrade_reason"] = reason
    return out, ids


# ----------------------------------------------------------------------------- lint
QUANT = re.compile(r"\b(all|every|everywhere|none|never|always|mostly|entirely|without exception|"
                   r"universally|invariably|in each)\b", re.I)
COUNT = re.compile(r"(\b\d[\d,]*\s*(of|out of|/)\s*\d[\d,]*\b)|(\d+(\.\d+)?\s*%)|(\bn\s*=\s*\d)", re.I)
NOVEL = re.compile(r"(\bfor the first time\b|\bfirst[- ]ever\b|\bthe first (study|catalog|model|observation|"
                   r"evidence|detection|image|tomograph\w*|demonstration)\b|\bnovel\b|\bunprecedented\b)", re.I)
NEGATIVE = re.compile(r"(\bno (effect|evidence|difference|relation|correlation)\b|\brules? out\b|\bruled out\b|"
                      r"\bnegative result\b|\bdoes not (exist|occur|depend)\b)", re.I)
_SENT = re.compile(r"(?<=[.!?;])\s+")


def lint_text(text: str) -> list[dict[str, Any]]:
    hits = []
    in_code = False
    for ln, line in enumerate(text.splitlines(), start=1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        for sent in _SENT.split(line):
            m = QUANT.search(sent)
            if m and not COUNT.search(sent):
                hits.append({"line": ln, "kind": "quantifier", "word": m.group(0), "text": sent.strip()[:200],
                             "fix": "replace with a count n of N computed by code, and list exceptions (EXP-149, EXP-240)"})
            m = NOVEL.search(sent)
            if m:
                hits.append({"line": ln, "kind": "novelty", "word": m.group(0), "text": sent.strip()[:200],
                             "fix": "needs a literature search record and resolved DOIs (EXP-190, EXP-096; rule E1)"})
            m = NEGATIVE.search(sent)
            if m:
                hits.append({"line": ln, "kind": "negative", "word": m.group(0), "text": sent.strip()[:200],
                             "fix": "check the verdict was not inconclusive or underpowered; state the power (EXP-181, EXP-179)"})
    return hits


def lint_check(paths: list[str]) -> tuple[list[CheckResult], dict[str, Any]]:
    per_file = {}
    for p in paths:
        txt = Path(p).read_text(errors="replace")
        if p.lower().endswith((".html", ".htm")):
            txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", txt, flags=re.S | re.I)
            txt = re.sub(r"<[^>]+>", "\n", txt)
        per_file[p] = lint_text(txt)
    q = sum(h["kind"] == "quantifier" for hs in per_file.values() for h in hs)
    n = sum(h["kind"] == "novelty" for hs in per_file.values() for h in hs)
    g = sum(h["kind"] == "negative" for hs in per_file.values() for h in hs)
    checks = [
        CheckResult("LINT_QUANTIFIERS", "fail" if q else "pass", ["EXP-149", "EXP-240"], "major", value=q,
                    threshold="no universal quantifier without a count in the same sentence",
                    message=f"{q} universal quantifiers without a count" if q else "no uncounted quantifiers"),
        CheckResult("LINT_NOVELTY", "warn" if n else "pass", ["EXP-190", "EXP-096"], "major", value=n,
                    message=f"{n} novelty words: attach the search record" if n else "no novelty words"),
        CheckResult("LINT_NEGATIVE", "warn" if g else "pass", ["EXP-181", "EXP-179"], "minor", value=g,
                    message=f"{g} negative statements: confirm the verdicts" if g else "no negative wording"),
    ]
    return checks, {"hits": per_file}


# ----------------------------------------------------------------------------- thermal
SEC_PER_MYR = 3.15576e13
MODELS = {
    # half-space cooling, Tm 1350 C, kappa 1e-6 m2/s (the project's HSC variant; Turcotte & Schubert, Geodynamics)
    "hsc": {"kind": "halfspace", "Tm": 1350.0, "kappa": 1.0e-6},
    # plate model GDH1 (Stein & Stein 1992): 95 km plate, Tm 1450 C, kappa 8.04e-7 m2/s
    "gdh1": {"kind": "plate", "Tm": 1450.0, "kappa": 8.04e-7, "a_km": 95.0},
}


def temperature(z_bsf_km: Any, age_myr: Any, model: str = "hsc", Ts: float = 0.0,
                params: dict[str, float] | None = None, nterms: int = 400) -> np.ndarray:
    """Conductive temperature (C) at depth below the seafloor for a plate of a given age."""
    p = dict(MODELS[model])
    p.update(params or {})
    z = np.asarray(z_bsf_km, dtype=float) * 1e3
    t = np.maximum(np.asarray(age_myr, dtype=float), 1e-6) * SEC_PER_MYR
    z, t = np.broadcast_arrays(z, t)
    zc = np.clip(z, 0.0, None)
    theta = erf(zc / (2.0 * np.sqrt(p["kappa"] * t)))          # half-space solution
    if p["kind"] == "plate":
        a = p["a_km"] * 1e3
        zz = np.clip(zc, 0.0, a).ravel()
        tt = t.ravel()
        th = theta.ravel().copy()
        # Where kappa*t/a^2 < 0.005 the plate base is not felt above a/2 and the series converges slowly:
        # keep the half-space value there (identical within 1e-20 for z <= a/2).
        old = np.flatnonzero(p["kappa"] * tt / a ** 2 >= 0.005)
        n = np.arange(1, nterms + 1)[:, None]
        for i0 in range(0, len(old), 20000):                     # chunks keep memory small
            idx = old[i0:i0 + 20000]
            series = (2.0 / (n * np.pi) * np.exp(-(n ** 2) * np.pi ** 2 * p["kappa"] * tt[idx][None, :] / a ** 2)
                      * np.sin(n * np.pi * zz[idx][None, :] / a)).sum(axis=0)
            th[idx] = zz[idx] / a + series
        theta = np.clip(th, 0.0, 1.0).reshape(z.shape)
    return Ts + (p["Tm"] - Ts) * theta


def isotherm_depth(T: float, age_myr: float, model: str = "hsc", Ts: float = 0.0) -> float:
    """Depth (km below the seafloor) of the T isotherm."""
    p = MODELS[model]
    frac = (T - Ts) / (p["Tm"] - Ts)
    if not 0.0 < frac < 1.0:
        raise ValueError("isotherm outside (Ts, Tm)")
    if p["kind"] == "halfspace":
        return float(2.0 * math.sqrt(p["kappa"] * age_myr * SEC_PER_MYR) * erfinv(frac) / 1e3)
    lo, hi = 0.0, p["a_km"]
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if temperature(mid, age_myr, model, Ts) < T:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _band(T: float, pass_c: float, hard_c: float) -> str:
    if not np.isfinite(T):
        return "unknown"
    return "PASS" if T <= pass_c else ("MARGINAL" if T <= hard_c else "FAIL")


# Plate cooling (half-space or GDH1) describes an oceanic plate cooling from a ridge. It does not describe a ridge
# axis (hydrothermal cooling, magma lens), a transform (two plate ages, warm near ridge-transform intersections,
# hydrothermal cooling to depth: Roland et al. 2010), a subducting slab (depth below the slab top in a slab thermal
# model) or a crustal unit (crustal limit near 350-450 C from a geotherm). Those units get not_applicable with the
# test to use instead; only oceanic_plate units are converted (plugin-v1 review: the generic conversion called the
# published Blanco and Gorda limits, ridge-axis events and intraslab events "impossible").
THERMAL_UNIT_POLICY: dict[str, str | None] = {
    "oceanic_plate": None,
    "transform": "use a transform thermal model (ages of both plates, the zone near ridge-transform intersections "
                 "excluded, hydrothermal cooling as in Roland et al. 2010) or the unit's published D90 prior",
    "ridge_axis": "use the published D90 window of this ridge (it depends on spreading rate and on whether a magma "
                  "lens is imaged), not plate cooling",
    "slab": "needs depth below the slab top in a slab thermal model; compare with a published intraslab depth range",
    "forearc": "crustal unit: compare with a crustal limit (about 350-450 C from a published geotherm) or local D90 priors",
    "volcanic_arc": "crustal unit: compare with a crustal limit (about 350-450 C from a published geotherm) or local "
                    "D90 priors",
    "continental_crust": "crustal unit: compare with a crustal limit (about 350-450 C from a published geotherm) or "
                         "local D90 priors",
    "plateau": "no default thermal model; use local D90 priors",
    "other": "no default thermal model; use local D90 priors",
}


def unit_types_from_region(path: str) -> dict[str, str]:
    """{unit id: unit type} from a region config's tectonic_units."""
    import yaml
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    return {str(u.get("id")): str(u.get("type")) for u in cfg.get("tectonic_units") or [] if u.get("id")}


def _read_bounds(path: str | None) -> dict[str, tuple[float | None, float | None, str]]:
    """bounds.csv (catalog-validate template): unit, d90_bsf_pass_km, d90_bsf_hard_km, source."""
    if not path:
        return {}
    b = pd.read_csv(path, dtype={"unit": str})
    out = {}
    for r in b.to_dict("records"):
        lo = pd.to_numeric(r.get("d90_bsf_pass_km"), errors="coerce")
        hi = pd.to_numeric(r.get("d90_bsf_hard_km"), errors="coerce")
        if pd.notna(lo) or pd.notna(hi):
            out[str(r["unit"])] = (None if pd.isna(lo) else float(lo), None if pd.isna(hi) else float(hi),
                                   str(r.get("source", "")))
    return out


def thermal_d90(df: pd.DataFrame, age_col: str, seafloor_col: str | None, depth_col: str = "depth_km",
                group_col: str | None = None, datum: str = "sea_level", pct: float = 90.0,
                pass_c: float = 700.0, hard_c: float = 800.0, impossible_c: float = 1000.0,
                near_km: float | None = None, dist_col: str = "dist_min_km", min_n: int = 20,
                models: tuple[str, ...] = ("hsc", "gdh1"), unit_type: str | None = None,
                unit_type_col: str | None = None, unit_types: dict[str, str] | None = None,
                sediment_col: str | None = None, bounds: dict[str, tuple] | None = None,
                min_age_myr: float = 1.0) -> tuple[list[CheckResult], dict[str, Any]]:
    """Temperature at the D90 depth of oceanic-plate units; other unit types are not_applicable.

    Unit type, in this order: unit_type_col (per event), unit_types[group] (a region config's tectonic_units keyed by
    the group column), unit_type (one type for the whole catalog). With none, the tool refuses to run.
    sediment_col: sediment thickness in km; depths become depths below basement (the plate cools from its basement).
    bounds: {group: (pass_km, hard_km, source)} published D90 limits; where one exists it sets the band and the
    model temperature is reported for information (the thermal limit is model-dependent)."""
    readings = {"sea_level": ["sea_level"], "surface": ["surface"], "both": ["sea_level", "surface"]}[datum]
    if "sea_level" in readings and not seafloor_col:
        raise ValueError("depths below sea level need --seafloor-col (water depth, km, positive down)")
    if unit_type_col is None and unit_types is None and unit_type is None:
        raise ValueError("give the unit type (--unit-type, --unit-type-col, or --region-config with --group-col "
                         "holding unit ids): plate cooling applies to oceanic_plate units only")
    if unit_type is not None and unit_type not in THERMAL_UNIT_POLICY:
        raise ValueError(f"unknown unit type {unit_type!r}; use one of {sorted(THERMAL_UNIT_POLICY)}")
    bounds = bounds or {}
    df = df.copy()
    if unit_type_col is not None:
        if unit_type_col not in df.columns:
            raise ValueError(f"catalog lacks {unit_type_col}")
        df["_utype"] = df[unit_type_col].astype(str)
    elif unit_types is not None:
        if not group_col:
            raise ValueError("--region-config needs --group-col holding the unit id of each event")
        df["_utype"] = df[group_col].astype(str).map(unit_types).fillna(unit_type or "unknown")
    else:
        df["_utype"] = unit_type
    rows = []
    groups = [("all", df)] if not group_col else list(df.groupby(group_col))
    for gname, g0 in groups:
        for utype, g in g0.groupby("_utype"):
            policy = THERMAL_UNIT_POLICY.get(utype, "unit type unknown: not converted")
            if policy is not None:
                rows.append({"group": str(gname), "unit_type": utype, "subset": "all_events", "depth_reading": "-",
                             "n": int(len(g)), "band": "not_applicable", "impossible": False,
                             "note": f"{utype}: plate cooling does not apply; {policy}"})
                continue
            subsets = [("all_events", g)]
            if near_km is not None:
                if dist_col not in g.columns:
                    raise ValueError(f"--near-km needs column {dist_col}")
                subsets.append((f"nearest_station<={near_km:g}km",
                                g[pd.to_numeric(g[dist_col], errors="coerce") <= near_km]))
            bnd = bounds.get(str(gname))
            for sname, s in subsets:
                for rd in readings:
                    z = pd.to_numeric(s[depth_col], errors="coerce")
                    if rd == "sea_level":
                        z = z - pd.to_numeric(s[seafloor_col], errors="coerce")
                    if sediment_col:
                        z = z - pd.to_numeric(s[sediment_col], errors="coerce").fillna(0.0)
                    age = pd.to_numeric(s[age_col], errors="coerce")
                    ok = z.notna() & age.notna()
                    z, age = z[ok].to_numpy(), age[ok].to_numpy()
                    rec: dict[str, Any] = {"group": str(gname), "unit_type": utype, "subset": sname,
                                           "depth_reading": rd, "n": int(len(z)),
                                           "depth_below": "basement" if sediment_col else "seafloor"}
                    if len(z) == 0:
                        rec.update(band="unknown", impossible=False, note="no events")
                        rows.append(rec)
                        continue
                    d90 = float(np.percentile(z, pct))
                    med_age = float(np.median(age))
                    rec.update(d90_bsf_km=round(d90, 3), median_age_myr=round(med_age, 3))
                    temps = {}
                    for m in models:
                        temps[m] = float(temperature(d90, med_age, m))
                        rec[f"T_d90_{m}_C"] = round(temps[m], 1)
                        rec[f"T{int(pct)}_events_{m}_C"] = round(float(np.percentile(temperature(z, age, m), pct)), 1)
                    t_min = min(temps.values())
                    if len(z) < min_n:
                        rec.update(band="too_few", impossible=False)
                    elif bnd is not None:
                        lo, hi, src = bnd
                        b = ("PASS" if lo is None or d90 <= lo else
                             ("MARGINAL" if hi is None or d90 <= hi else "FAIL"))
                        rec.update(band=b, impossible=False, basis="published D90 bound",
                                   note=f"published bound (pass {lo}, hard {hi} km; {src}) governs; the model "
                                        f"temperature {t_min:.0f} C is information only")
                    elif med_age < min_age_myr:
                        rec.update(band="not_applicable", impossible=False,
                                   note=f"median age {med_age:g} Myr < {min_age_myr:g} Myr: hydrothermal cooling "
                                        "near the axis; use the ridge or near-ridge D90 window")
                    else:
                        rec.update(band=_band(t_min, pass_c, hard_c), impossible=bool(t_min > impossible_c),
                                   basis="plate cooling")
                    rows.append(rec)
    table = pd.DataFrame(rows, columns=None if rows else ["group", "unit_type", "subset", "band", "impossible", "note"])
    fails = table[(table["band"] == "FAIL")]
    margs = table[(table["band"] == "MARGINAL")]
    impossible = table[table.get("impossible", pd.Series(False, index=table.index)).fillna(False).astype(bool)]
    na = table[table["band"] == "not_applicable"]
    msg = []
    if len(impossible):
        msg.append("oceanic-plate units above %g C under every cooling model in %s: beyond any brittle limit of a "
                   "cooling oceanic plate; trace the depths as a probable computation error (EXP-157, EXP-151)" %
                   (impossible_c, sorted(set(impossible["group"] + "/" + impossible["subset"]))))
    if len(fails):
        msg.append(f"beyond the hard window: {sorted(set(fails['group'] + '/' + fails['subset']))}")
    if len(margs):
        msg.append(f"between the pass and hard windows: {sorted(set(margs['group'] + '/' + margs['subset']))}")
    if len(na):
        msg.append("not converted (" + "; ".join(sorted(set(na["group"] + ": " + na["note"].astype(str)))) + ")")
    if near_km is not None and len(table):
        for gname in table["group"].unique():
            t = table[table["group"] == gname]
            a = t[t["subset"] == "all_events"]["band"].tolist()
            nr = t[t["subset"] != "all_events"]["band"].tolist()
            if "FAIL" in a and nr and all(b in ("PASS", "MARGINAL") for b in nr):
                msg.append(f"{gname}: near-station events pass while all events fail: far events carry a location "
                           "bias; open a location-chain ticket (EXP-169)")
    converted = table[table["band"].isin(["PASS", "MARGINAL", "FAIL"])]
    if len(fails) or len(impossible):
        status = "fail"
    elif len(margs):
        status = "warn"
    elif len(converted):
        status = "pass"
    else:
        status = "not_applicable"
    chk = CheckResult("THERMAL_D90", status, ["EXP-157", "EXP-211", "EXP-165"], "critical",
                      value=None if table.empty or "band" not in table else table["band"].value_counts().to_dict(),
                      threshold=f"oceanic_plate units: a published D90 bound where given, else the temperature at "
                                f"D{int(pct)} (colder of {list(models)}) <= {pass_c:g} C pass, <= {hard_c:g} C hard "
                                f"(prior P-PHYS-03); > {impossible_c:g} C flagged for tracing; other unit types "
                                "not_applicable",
                      unit="C", message="; ".join(msg) or "every converted group within the pass window")
    return [chk], {"table": table.to_dict(orient="records")}


# ----------------------------------------------------------------------------- depth-sensitivity
def _dist_class(d: pd.Series, edges: list[float]) -> pd.Series:
    d = pd.to_numeric(d, errors="coerce")
    labels = [f"<={edges[0]:g}"] + [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])] + [f">{edges[-1]:g}"]
    bins = [-np.inf] + list(edges) + [np.inf]
    return pd.cut(d, bins=bins, labels=labels, right=True).astype(str)


def _run(cmd: str, catalog: Path, scenario: str, timeout: float | None) -> dict[str, Any]:
    tokens = shlex.split(cmd)
    args = [t.replace("{catalog}", str(catalog)).replace("{scenario}", scenario) for t in tokens]
    rec: dict[str, Any] = {"scenario": scenario, "catalog": str(catalog)}
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        rec["returncode"] = p.returncode
        if p.returncode not in (0, 2):
            rec["error"] = f"exit code {p.returncode}: {p.stderr.strip()[-300:]}"
        else:
            rec["output"] = _parse_json_stdout(p.stdout)
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def depth_sensitivity(catalog: str, cmd: str, work_dir: str, category_key: str, key: str | None = None,
                      shifts: list[float] | None = None, offsets: str | None = None,
                      group_cols: list[str] | None = None, dist_edges: list[float] | None = None,
                      dist_col: str = "dist_min_km", depth_col: str = "depth_km",
                      sigma_col: str | None = None, random_draws: int = 0, seed: int = 0, flip_tol: float = 0.0,
                      validated_error_km: float | None = None, timeout: float | None = None,
                      ) -> tuple[list[CheckResult], dict[str, Any]]:
    if "{catalog}" not in cmd:
        raise ValueError("the command must contain the placeholder {catalog}")
    src = Path(catalog).resolve()
    wd = Path(work_dir).resolve()
    if wd == src.parent:
        raise ValueError("--work-dir must not be the catalog's own folder: scratch copies are not products")
    wd.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src)
    if depth_col not in df.columns:
        raise ValueError(f"catalog lacks {depth_col}")
    base_depth = pd.to_numeric(df[depth_col], errors="coerce")
    if dist_edges:
        if dist_col not in df.columns:
            raise ValueError(f"--dist-edges needs column {dist_col}")
        df["dist_class"] = _dist_class(df[dist_col], sorted(dist_edges))

    scen: list[tuple[str, pd.Series, dict[str, Any]]] = [("baseline", base_depth, {"shift_km": 0.0})]
    for s in shifts or []:
        if s != 0:
            scen.append((f"uniform{s:+g}", base_depth + s, {"shift_km": float(s)}))
    unmatched = None
    if offsets:
        off = pd.read_csv(offsets)
        gc = group_cols or []
        need = gc + ["median_km", "worst_km"]
        miss = [c for c in need if c not in off.columns]
        if miss:
            raise ValueError(f"offsets table lacks {miss} (catalog minus reference, km, positive = catalog deeper)")
        if any(c not in df.columns for c in gc):
            raise ValueError(f"catalog lacks group columns {[c for c in gc if c not in df.columns]}")
        if gc:
            key_df = df[gc].astype(str).copy()
            o = off.copy()
            o[gc] = o[gc].astype(str)
            m = key_df.merge(o[need], on=gc, how="left")
            med = pd.to_numeric(m["median_km"], errors="coerce").to_numpy()
            worst = pd.to_numeric(m["worst_km"], errors="coerce").to_numpy()
        else:
            med = np.full(len(df), float(off["median_km"].iloc[0]))
            worst = np.full(len(df), float(off["worst_km"].iloc[0]))
        unmatched = int(np.isnan(med).sum())
        scen.append(("measured_median", base_depth - np.nan_to_num(med), {"correction": "depth - median offset"}))
        scen.append(("measured_worst", base_depth - np.nan_to_num(worst), {"correction": "depth - worst offset"}))
    if random_draws:
        if not sigma_col or sigma_col not in df.columns:
            raise ValueError("--random-draws needs --sigma-col present in the catalog")
        sig = pd.to_numeric(df[sigma_col], errors="coerce").fillna(0.0).to_numpy()
        rng = np.random.default_rng(seed)
        for k in range(random_draws):
            scen.append((f"random{k:03d}", base_depth + rng.normal(0.0, 1.0, len(df)) * sig, {"draw": k}))

    runs = []
    for name, depth, meta in scen:
        out = df.copy()
        out[depth_col] = depth
        path = wd / f"{src.stem}__{name}.csv"
        out.to_csv(path, index=False)
        rec = _run(cmd, path, name, timeout)
        rec.update(meta)
        if "output" in rec:
            try:
                rec["category"] = get_key(rec["output"], category_key)
                if key:
                    rec["value"] = get_key(rec["output"], key)
            except (KeyError, IndexError, ValueError) as exc:
                rec["error"] = str(exc)
        rec.pop("output", None)
        runs.append(rec)

    errors = [r for r in runs if "error" in r]
    checks: list[CheckResult] = []
    if errors:
        checks.append(CheckResult("DEPTH_SENS_RUNS", "error", ["EXP-262"], "critical", value=len(errors),
                                  message=f"{len(errors)} scenario runs failed; first: {errors[0]['error']}"))
        return checks, {"runs": runs}
    base = runs[0]["category"]
    flips = {r["scenario"]: r["category"] for r in runs if r["category"] != base}
    up = [r["shift_km"] for r in runs if r["scenario"].startswith("uniform") and r["category"] != base and r["shift_km"] > 0]
    dn = [r["shift_km"] for r in runs if r["scenario"].startswith("uniform") and r["category"] != base and r["shift_km"] < 0]
    flip_up = min(up) if up else None
    flip_dn = max(dn) if dn else None
    flip_min = min([abs(x) for x in up + dn]) if (up or dn) else None

    if offsets:
        meas = {k: v for k, v in flips.items() if k.startswith("measured")}
        msg = (f"verdict changes from {base!r} under measured offsets: {meas}; report the test as invalidated "
               "by input or pending (references/verdicts.md)" if meas else
               f"verdict {base!r} holds under the median and worst measured offsets")
        if unmatched:
            msg += f"; {unmatched} events had no offset row and were not shifted"
        checks.append(CheckResult("DEPTH_SENS_MEASURED", "fail" if meas else ("warn" if unmatched else "pass"),
                                  ["EXP-262", "EXP-173"], "critical", value=meas or None,
                                  threshold="verdict unchanged under median and worst measured offsets (rule C5)",
                                  message=msg))
    else:
        checks.append(CheckResult("DEPTH_SENS_MEASURED", "warn", ["EXP-262"], "critical",
                                  message="no measured offsets against independent references were given: a depth "
                                          "test without them is pending (rule C5)"))
    if shifts:
        if validated_error_km is not None:
            st = "fail" if (flip_min is not None and flip_min <= validated_error_km) else "pass"
            thr = f"smallest flipping shift > validated depth error {validated_error_km:g} km"
        else:
            st = "warn" if flip_min is not None else "pass"
            thr = "report the smallest flipping shift next to the validated depth error"
        checks.append(CheckResult("DEPTH_SENS_FLIP_SHIFT", st, ["EXP-173", "EXP-250"], "critical", value=flip_min,
                                  unit="km", threshold=thr,
                                  message=("verdict flips at a uniform shift of "
                                           + " and ".join(x for x in (
                                               f"{flip_dn:g} km (shallower)" if flip_dn is not None else "",
                                               f"{flip_up:+g} km (deeper)" if flip_up is not None else "") if x)
                                           + "; the check is two-sided because the validated error is an uncertainty"
                                           if flip_min is not None else "no shift in the grid flips the verdict")))
    if random_draws:
        cats = [r["category"] for r in runs if r["scenario"].startswith("random")]
        share = float(np.mean([c != base for c in cats]))
        checks.append(CheckResult("DEPTH_SENS_RANDOM", "fail" if share > flip_tol else "pass", ["EXP-159"], "major",
                                  value=share, threshold=f"share of random draws that change the verdict <= {flip_tol}",
                                  message=f"{share:.2f} of {len(cats)} draws change the verdict"))
    payload = {"baseline_category": base, "flips": flips, "flip_shift_up_km": flip_up, "flip_shift_down_km": flip_dn,
               "flip_shift_min_km": flip_min, "runs": runs, "work_dir": str(wd)}
    return checks, payload


# ----------------------------------------------------------------------------- CLI
def _floats(s: str | None) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()] if s else []


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="interpret_tools.py", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("claims-check")
    c.add_argument("register")
    c.add_argument("--versions", default=None, help="comma list of catalog versions every claim must be run on")
    d = sub.add_parser("claims-downgrade")
    d.add_argument("register")
    d.add_argument("--version", required=True)
    d.add_argument("--input", dest="input_", default=None, choices=INPUTS)
    d.add_argument("--reason", required=True)
    d.add_argument("--to", default="pending", choices=("pending", "invalidated_by_input"))
    d.add_argument("--out", required=True)
    d.add_argument("--force", action="store_true")
    li = sub.add_parser("lint")
    li.add_argument("files", nargs="+")
    tp = sub.add_parser("thermal-point")
    tp.add_argument("--age-myr", type=float, required=True)
    tp.add_argument("--depth-bsf-km", type=float, required=True)
    tp.add_argument("--model", default="both", choices=("hsc", "gdh1", "both"))
    td = sub.add_parser("thermal-d90")
    td.add_argument("catalog")
    td.add_argument("--age-col", required=True)
    td.add_argument("--seafloor-col", default=None, help="water depth in km, positive down")
    td.add_argument("--depth-col", default="depth_km")
    td.add_argument("--group-col", default=None)
    td.add_argument("--datum", default="sea_level", choices=("sea_level", "surface", "both"))
    td.add_argument("--pct", type=float, default=90.0)
    td.add_argument("--pass-c", type=float, default=700.0)
    td.add_argument("--hard-c", type=float, default=800.0)
    td.add_argument("--impossible-c", type=float, default=1000.0)
    td.add_argument("--near-km", type=float, default=None)
    td.add_argument("--dist-col", default="dist_min_km")
    td.add_argument("--min-n", type=int, default=20)
    td.add_argument("--unit-type", default=None, choices=sorted(THERMAL_UNIT_POLICY),
                    help="one unit type for every event (only oceanic_plate is converted)")
    td.add_argument("--unit-type-col", default=None, help="column with each event's unit type")
    td.add_argument("--region-config", default=None,
                    help="region config: unit types from tectonic_units, keyed by the --group-col unit ids")
    td.add_argument("--sediment-col", default=None, help="sediment thickness, km: depths below basement")
    td.add_argument("--bounds", default=None,
                    help="published D90 bounds per group (catalog-validate templates/bounds.csv columns)")
    td.add_argument("--min-age-myr", type=float, default=1.0)
    td.add_argument("--out", default=None, help="write the table as CSV")
    ds = sub.add_parser("depth-sensitivity")
    ds.add_argument("catalog")
    ds.add_argument("--cmd", dest="cmd_text", required=True)
    ds.add_argument("--work-dir", required=True)
    ds.add_argument("--category-key", required=True)
    ds.add_argument("--key", default=None)
    ds.add_argument("--shifts", default="-6,-4,-2,-1,1,2,4,6",
                    help="comma list of uniform shifts in km; write --shifts=-6,-3,3,6 (with =) when the list starts with a minus")
    ds.add_argument("--offsets", default=None)
    ds.add_argument("--group-cols", default=None)
    ds.add_argument("--dist-edges", default=None)
    ds.add_argument("--dist-col", default="dist_min_km")
    ds.add_argument("--depth-col", default="depth_km")
    ds.add_argument("--sigma-col", default=None)
    ds.add_argument("--random-draws", type=int, default=0)
    ds.add_argument("--seed", type=int, default=0)
    ds.add_argument("--flip-tol", type=float, default=0.0)
    ds.add_argument("--validated-error-km", type=float, default=None)
    ds.add_argument("--timeout", type=float, default=None)
    args = ap.parse_args(argv)

    try:
        if args.command == "claims-check":
            checks, payload = claims_check(pd.read_csv(args.register, dtype=str, keep_default_na=False),
                                           [v for v in (args.versions or "").split(",") if v] or None)
        elif args.command == "claims-downgrade":
            out = Path(args.out).resolve()
            if out == Path(args.register).resolve():
                raise ValueError("--out must differ from the register: keep the old version (append-only record)")
            if out.exists() and not args.force:
                raise ValueError(f"{out} exists; use --force to replace it")
            new, ids = claims_downgrade(pd.read_csv(args.register, dtype=str, keep_default_na=False),
                                        args.version, args.input_, args.reason, args.to)
            new.to_csv(out, index=False)
            emit({"command": "claims-downgrade", "out": str(out), "downgraded": ids, "n": len(ids),
                  "reason": args.reason, "at": now_iso()}, 0)
            return
        elif args.command == "lint":
            checks, payload = lint_check(args.files)
        elif args.command == "thermal-point":
            ms = ("hsc", "gdh1") if args.model == "both" else (args.model,)
            emit({"command": "thermal-point", "age_myr": args.age_myr, "depth_bsf_km": args.depth_bsf_km,
                  "models": {m: MODELS[m] for m in ms},
                  "applies_to": "oceanic_plate units (depth below basement); not ridge axes, transforms, slabs or "
                                "crustal units",
                  "temperature_C": {m: round(float(temperature(args.depth_bsf_km, args.age_myr, m)), 1) for m in ms},
                  "isotherm_600C_km": {m: round(isotherm_depth(600.0, args.age_myr, m), 2) for m in ms}}, 0)
            return
        elif args.command == "thermal-d90":
            checks, payload = thermal_d90(
                pd.read_csv(args.catalog), args.age_col, args.seafloor_col, args.depth_col, args.group_col, args.datum,
                args.pct, args.pass_c, args.hard_c, args.impossible_c, args.near_km, args.dist_col, args.min_n,
                unit_type=args.unit_type, unit_type_col=args.unit_type_col,
                unit_types=unit_types_from_region(args.region_config) if args.region_config else None,
                sediment_col=args.sediment_col, bounds=_read_bounds(args.bounds), min_age_myr=args.min_age_myr)
            if args.out:
                pd.DataFrame(payload["table"]).to_csv(args.out, index=False)
                payload["out"] = args.out
        else:
            checks, payload = depth_sensitivity(
                args.catalog, args.cmd_text, args.work_dir, args.category_key, args.key, _floats(args.shifts),
                args.offsets, [g for g in (args.group_cols or "").split(",") if g] or None,
                _floats(args.dist_edges) or None, args.dist_col, args.depth_col, args.sigma_col, args.random_draws,
                args.seed, args.flip_tol, args.validated_error_km, args.timeout)
    except Exception as exc:  # report, never pass silently
        res = CheckResult(f"INTERPRET_{args.command.upper().replace('-', '_')}", "error", severity="critical",
                          message=f"{type(exc).__name__}: {exc}")
        emit({"command": args.command, "checks": [res.to_dict()], "summary": summarize([res]),
              "verdict": verdict([res])}, EXIT_ERROR)
        return
    payload = {"command": args.command, "generated_at": now_iso(), **payload,
               "checks": [c.to_dict() for c in checks], "summary": summarize(checks), "verdict": verdict(checks)}
    emit(payload, exit_code_for(checks))


if __name__ == "__main__":
    main(sys.argv[1:])
