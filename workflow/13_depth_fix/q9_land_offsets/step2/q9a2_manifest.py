"""Q9A step 2 stage a (DRAFT/TEST RUN, region config not signed off): manifest.json of the run folder. Records the code
(sha256 of this folder's scripts and of VF2b-C's imported modules), the inputs (md5 of every production grid read,
checked against the production md5 list; the fields; the hypocentre, placement and obs tables), and sha256 of every
file in the run folder. No data is copied.
Usage: python q9a2_manifest.py --config CONFIG --git COMMIT[,COMMIT]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q9a2_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--git", default="")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = Path(cfg["out"])
    here = Path(__file__).resolve().parent
    sel = pd.read_csv(out / "tables" / "stations_stage_a.csv")
    stations = ["OZB.CN"] + list(sel.sta)
    ref = {}
    for line in open(cfg["grids_md5_manifest"]):
        p = line.split()
        if len(p) == 2:
            ref[p[1]] = p[0]
    grids, bad = {}, []
    for sta in stations:
        for ph in "PS":
            for sub in ("wide_time_v6_v0.5.2", "time_v6_v0.5.2"):
                for ext in ("hdr", "buf"):
                    rel = f"{sub}/cascadia3d.{ph}.{sta}.time.{ext}"
                    f = Path(cfg["prod_run"]) / rel
                    if f.exists():
                        m = C.md5(f)
                        grids[rel] = m
                        if ref.get(rel) != m:
                            bad.append(rel)
            for ext in ("hdr", "buf"):
                f = Path(cfg["tile_base"]) / f"cascadia3d.{ph}.{sta}.time.{ext}"
                if not f.is_symlink():
                    grids[f"tile_base/{f.name}"] = C.md5(f)
    files = {}
    for f in sorted(out.rglob("*")):
        if f.is_file() and f.name != "manifest.json":
            files[str(f.relative_to(out))] = C.sha256(f)
    man = dict(
        stage="Q9 option A step 2, stage a (D-B176, plan EL-212); DRAFT/TEST RUN, region config cascadia.yaml signed_off: null",
        written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        privacy="private-unpublished: per-event rows (v6.3 tile hypocentres, I. McBrearty, unpublished) only under "
                + cfg["scr"] + " with _PRIVATE in the name; this folder holds per-station aggregates, synthetic profile "
                "points and validation rows",
        git=a.git, code={p.name: C.sha256(p) for p in sorted(here.glob("q9a2_*"))},
        vfc_code=dict(folder=cfg["vfc_code"], sha256=cfg["vfc_sha256"],
                      note="VF2b-C's own code (EL-196), imported unchanged; no third-party solver"),
        code_licence="own code; obspy (LGPL) TauP and the seismo-agents forward reference used only as references; "
                     "no fm3d, no licence-restricted code",
        inputs=dict(fields={n: str(Path(cfg["work_fields"]) / n) for n in ("field_0.5.P.buf", "field_0.5.S.buf")},
                    production_grids_md5=grids, production_grids_md5_mismatch=bad,
                    production_md5_list=cfg["grids_md5_manifest"],
                    events_csv=dict(path=cfg["events_csv"], md5=cfg["events_csv_md5"]),
                    placement_csv=dict(path=cfg["placement_csv"], md5=cfg["placement_csv_md5"]),
                    tile_obs=dict(path=cfg["tile_obs"], md5=cfg["tile_obs_md5"]),
                    land_stations=cfg["land_stations_csv"]),
        parameters=dict(shoot=cfg["shoot"], profile=cfg["profile"], valid=cfg["valid"], tol_median_s=cfg["tol_median_s"],
                        tol_p95_s=cfg["tol_p95_s"], pc_tol_s=cfg["pc_tol_s"]),
        files=files)
    C.json_dump(man, out / "manifest.json")
    print("grids", len(grids), "mismatch", bad)


if __name__ == "__main__":
    main()
