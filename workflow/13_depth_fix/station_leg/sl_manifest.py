#!/usr/bin/env python
"""Stage manifests for track F of the depth-fix study (F1: FMTOMO forward check; F2a: corrected OBS station leg).

Writes <run_dir>/manifest.json with `seismo provenance manifest write` (schema seismo-agents/manifest/1, sha256 per
file) and adds an md5 to every input and output entry, as the other stage folders of the study do. Licence-restricted
inputs (FMTOMO) are listed by path and checksum only; nothing of them is copied.

Usage:
  python sl_manifest.py F1  --started-at 2026-12-08T21:57:00-08:00
  python sl_manifest.py F2a --started-at 2026-12-09T00:33:00-08:00
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import sl_common as C

STUDY = C.STUDY
REPO = Path(__file__).resolve().parents[3]
RUN = Path("/wd4/mdenolle_v63_v052/run")
MODEL_DIR = Path("/wd1/mdenolle_data/tomo_v1/rebuild_mins1/start_model_v0.5.2/models/cascadia_obs_tomo")
NLL_BIN = Path("/wd1/mdenolle_data/reloc_v5/src/NonLinLoc/src/bin")
FMT = Path("/wd4/mdenolle_depthfix/F")
F2A_WORK = FMT / "F2a"


def model_inputs():
    return [(MODEL_DIR / "v0.5.2.nc", "v0.5.2 model (continuous rule store)", ""),
            (MODEL_DIR / "v0.5.2_plate.nc", "v0.5.2 plate surfaces", ""),
            (MODEL_DIR / "v0.5.2.provenance.json", "v0.5.2 provenance", ""),
            (MODEL_DIR / "b4_v62_model_v0.5.2.manifest.json", "v0.5.2 NLL field manifest", ""),
            (RUN / "time_v6_v0.5.2" / "b4_time_grids_time_v6_v0.5.2.manifest.json", "production grid manifest", ""),
            (NLL_BIN / "Grid2Time", "NonLinLoc Grid2Time binary (open source, GPL)", "GPL-3.0")]


def prod_grids(stations, kinds=("time_v6_v0.5.2", "wide_time_v6_v0.5.2")):
    out = []
    for k in kinds:
        for s in stations:
            for ph in "PS":
                for ext in ("hdr", "buf"):
                    p = RUN / k / f"cascadia3d.{ph}.{s}.time.{ext}"
                    if p.exists():
                        out.append((p, f"production v0.5.2 time grid ({k}; private run tree, read only)", ""))
    return out


def f1():
    ins = [(FMT / "src/dl_fmtomo/fmtomov1.1.tar.gz", "FMTOMO v1.1 source (no licence file: internal tests only, D5)",
            "none-internal-only"),
           (FMT / "src/dl_fmtomo/fmtomov1.0.tar.gz", "FMTOMO v1.0 source (no licence file: internal tests only, D5)",
            "none-internal-only"),
           (FMT / "build/fmtomov1.1_B/bin/fm3d", "fm3d 0.7 build B (-O2), used by the F1 forward checks",
            "none-internal-only")]
    ins += model_inputs() + prod_grids(C.TILE_OBS)
    run_dir = STUDY / "F"
    outs = sorted(p for p in run_dir.rglob("*") if p.is_file() and "F2a" not in p.relative_to(run_dir).parts
                  and p.name != "manifest.json")
    params = dict(plan="EL-099", ledger="EL-123", experiment_key="tomography/fmtomo-interfaces/forward-check",
                  scripts="workflow/13_depth_fix/fmtomo (branch study/depth-fix, commits 63ab50be, fcfae676)",
                  fm3d_build="B (-O2), system gfortran 8.5.0", configs=["C1", "C2", "C1L", "C2L", "1D batches"],
                  g6_tolerances=dict(P=[0.02, 0.05], S=[0.035, 0.0875]))
    notes = ("F1: FMTOMO obtained, licence read (none: internal tests only), built, examples reproduced, forward "
             "checks against exact 1D and the production NLL v0.5.2 grids. FMTOMO sources and binaries are listed by "
             "checksum only and are kept out of git. Production grids read only. Manifest written after the stage "
             "(coordinator request after EL-140).")
    return run_dir, ins, outs, params, notes, "tomography-forward-check", "F1"


def f2a():
    ins = model_inputs() + prod_grids(C.TILE_OBS + [C.LAND_CONTROL])
    ins += [(C.INVENTORY, "station table (inventory elevations)", ""),
            (C.VB_PATH, "VW2-B exact layered first-arrival code (vb_exact.py; loaded at run time, not copied)", "")]
    run_dir = STUDY / "F" / "F2a"
    outs = sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name != "manifest.json")
    grids = sorted(p for d in (F2A_WORK / "hung" / "real", F2A_WORK / "real")
                   for p in d.rglob("cascadia3d.*.time.*") if p.is_file() and "/out/" in str(p))
    outs += grids
    params = json.loads((run_dir / "recipe_params.json").read_text()) if (run_dir / "recipe_params.json").exists() \
        else {}
    notes = ("F2a stage 1: corrected OBS station leg (option b', slant tau-p) for the 10 tile t10_45 OBS and the land "
             "control OZB.CN, forward-checked; no relocation. Grids: /wd4/mdenolle_depthfix/F/F2a/hung/real ('hung' "
             "station column, primary) and /wd4/mdenolle_depthfix/F/F2a/real ('gap', VW2-A's column route); only the "
             "0.25km node grids pass G6. Candidates for stage 2 only (not production, not registered). Tile picks and "
             "derived tables are private (unpublished association).")
    return run_dir, ins, outs, params, notes, "station-leg-fix", "F2a"


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["F1", "F2a"])
    ap.add_argument("--started-at", required=True)
    a = ap.parse_args()
    run_dir, ins, outs, params, notes, stage, agent = (f1 if a.stage == "F1" else f2a)()
    missing = [str(p) for p, _, _ in ins if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    inputs = [f"{p}::{role}" + (f"::{lic}" if lic else "") for p, role, lic in ins]
    outputs = [f"{p}::{'grid' if str(p).startswith(str(F2A_WORK)) else 'output'}" for p in outs]
    cmd = ["seismo", "provenance", "manifest", "write", str(run_dir), "--stage", stage, "--agent", agent,
           "--region", "cascadia", "--study", "20261208-depth-fix", "--inputs", *inputs, "--outputs", *outputs,
           "--params", json.dumps(params), "--started-at", a.started_at, "--notes", notes, "--code-repo", str(REPO)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    if r.returncode != 0:
        raise SystemExit(r.returncode)
    mf = run_dir / "manifest.json"
    m = json.loads(mf.read_text())
    for sec in ("inputs", "outputs"):
        for e in m.get(sec, []):
            p = Path(e["path"])
            p = p if p.is_absolute() else run_dir / p
            e["md5"] = md5(p)
    mf.write_text(json.dumps(m, indent=1))
    print(mf, len(m["inputs"]), "inputs", len(m["outputs"]), "outputs")


if __name__ == "__main__":
    main()
