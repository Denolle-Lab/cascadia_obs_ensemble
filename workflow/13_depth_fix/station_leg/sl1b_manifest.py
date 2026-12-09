#!/usr/bin/env python
"""F2a stage 1b (draft/test run): manifest.json of the stage (code version, parameters, inputs, outputs, compute).
Usage: python sl1b_manifest.py [--extra extra.json]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default=None)
    a = ap.parse_args()
    cf = B.cfg()
    run, work = Path(cf["run"]), Path(cf["work"])
    git = lambda *x: subprocess.run(["git", *x], cwd=HERE, capture_output=True, text=True).stdout.strip()
    code = {Path(f).name: md5(f) for f in sorted(glob.glob(str(HERE / "sl1b_*.py")))}
    code.update({n: md5(HERE / n) for n in ("sl_common.py", "sl_grid.py")})
    grids = {}
    for col in ("hung", "gap"):
        for f in sorted(glob.glob(str(work / "build" / col / "*" / "out" / "0.25km" / "*.buf"))):
            grids[str(Path(f).relative_to(work))] = md5(f)
    builds = {}
    for col in ("hung", "gap"):
        for f in sorted(glob.glob(str(work / "build" / col / "*" / "info.json"))):
            d = json.loads(Path(f).read_text())
            builds[f"{col}/{d['station']['name']}"] = {ph: dict(t_b_real_md5=v.get("t_b_real_md5"),
                                                               md5=v.get("md5"),
                                                               correction=v.get("correction_E_minus_Rlat"))
                                                       for ph, v in d["phases"].items()}
    m = dict(stage="F2a stage 1b (recipe fix)", study="20261208-depth-fix", status="draft/test run",
             plan_card="plan_card.yaml (copy of plans/F2a_stage1b_recipe_fix.yaml, md5 6427d330b88eb0c6b724e121b436ef47)",
             ledger_plan="EL-155", refs=["EL-154", "EL-147", "EL-156", "EL-159"],
             generated=time.strftime("%FT%T%z"),
             code=dict(repo_branch=git("rev-parse", "--abbrev-ref", "HEAD"), head=git("rev-parse", "HEAD"),
                       md5=code, note="scripts committed to study/depth-fix (local); paths from config.json"),
             binaries=dict(Grid2Time="NonLinLoc (GPL-3) sha256 037d93c52c1a821b81ab6181bede9b07786e7533ce39bb3d2e5c82afc4c698e6",
                           NLLoc="NonLinLoc (GPL-3) sha256 3134ed461c55bced77da9895a8168d1055f55970978c80d4095e2c5fb08e1d10"),
             parameters=dict(recipe="D1D: T = R_real + E_sta - R_lat; F2a recipe with the near zone off (no replacement)",
                             grid2time_cell_km=0.25, GT_PLFD="1.0e-3 0", delta_obs_km=2.0, delta_land_km=0.0,
                             r_strip_km=3.0, sub_sampling="0.05 km above z' 20 km (F2a)",
                             exact_table="r step 0.02 km below 10 km, 0.1 km beyond; station column to 120 km, top layer "
                                         "continued upward to -6 km",
                             output="tile t10_45 LOCGRID lattice at 0.25 km (261 x 261 x 341 from z' -5 km)",
                             columns=["hung", "gap"], velocity_model="v0.5.2 (unchanged)"),
             inputs=dict(config=str(run / "config.json"), f2a_real_t_b="F2a stage 1 real Grid2Time grids (read only, "
                         "md5 per build below)", picks_and_hypocentres="v6.3 it2 tile t10_45 (PRIVATE, read only)"),
             outputs=dict(grids_md5=grids, builds=builds),
             privacy="tables and checks with _PRIVATE or row-level pick geometry derive from unpublished picks and "
                     "locations; keep in this run folder; nothing uploaded")
    if a.extra:
        m.update(json.loads(Path(a.extra).read_text()))
    (run / "manifest.json").write_text(json.dumps(m, indent=1, default=str))
    print("manifest", len(code), "scripts", len(grids), "grids")


if __name__ == "__main__":
    main()
