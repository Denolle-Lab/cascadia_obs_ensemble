"""Track B: model v0.4.4 (D-B162, PI 2026-12-07) = v0.4.2 rebuilt with the tomoDD-SE ray-bending floor at 1 km
(frozen_2026-12-07_mins1: RaySPDR2.f mins = 1, every earlier build stopped at 10 km) and the P-4 station corrections
recomputed with that build; M0 v4 and the four tiles re-inverted with v0.4.2's inputs, floor, damping and smoothing,
merged with v0.4.2's rules and masks (b2_merge.py --product product_v044), exported with exactly v0.4.2's code
(b2_model_v041.build_nodes, as b2_model_v042.py).

Written to the staging folder params v044.staging (store layout <staging>/<models.name>/v0.4.4.{nc,zarr},
v0.4.4_surface_lattice.nc), NOT to the model store and NOT registered (D-B162: candidate row only if a script needs it).
`provenance` writes <staging>/<name>/v0.4.4.provenance.json (the attributes of the staged netCDF, as
b2_model_export.register would write them, without any registry row): the catalog v6.3 grids stage reads
provenance_merged_netcdf from it to build its identity reference field (b4_time_grids.reference_field), as v6.1 did
for v0.4.2.

  python b2_model_v044.py nodes        # staging files + read-back checks -> <v044.out>/product/nodes_written.json
  python b2_model_v044.py provenance   # <staging>/<name>/v0.4.4.provenance.json (refuses an existing file)
Run with the models env python.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b2_model_v041 as M  # noqa: E402
import b2_model_export as EX  # noqa: E402

V = M.P["v044"]
STAGING = Path(V["staging"])


def configure():
    """Point b2_model_v041's module state at v0.4.4 (same functions, v0.4.4 inputs and outputs)."""
    M.V = V
    M.VERSION = str(V["version"])
    M.DESC = V["description"]
    M.WORK = Path(V["out"]) / "product"
    M.MERGED = M.WORK / "merged_v044.nc"
    M.FLOOR_STAGES = {k: tuple(v.split("/")) for k, v in V["stages"].items()}
    M.BINARIES = V["binaries"]
    M.FLOOR_DECISIONS = ("D-B081 (tomoDD floor), D-B083 (floor in the inversion); D-B162: M0 v4 and the four tiles "
                         "re-inverted with frozen_2026-12-07_mins1 (ray-bending floor 1 km), P-4 recomputed with it; one "
                         "binary family for every region (frozen_2026-12-07_mins1/from_2026-11-26_inv; v0.4.2 ran M0 and "
                         "oregon with frozen_2026-11-25_inv; at mins 10 the 11-26 freeze reproduces those runs' outputs byte for byte, "
                         "frozen_2026-11-26_inv/IDENTITY.md, D-B099)")
    M.SOURCE_NOTE = "b2_model_v044.py (b2_model_v041 code) from the v0.4.4 merge (product_v044)"
    EX.STORE = STAGING                                  # EX.write -> <staging>/<name>/v0.4.4.*
    M.STORE = STAGING / EX.X["name"]


def provenance():
    nc = M.STORE / f"v{M.VERSION}.nc"
    out = M.STORE / f"v{M.VERSION}.provenance.json"
    if out.exists():
        raise SystemExit(f"{out} exists: refusing to overwrite")
    nw = json.loads((M.WORK / "nodes_written.json").read_text())
    if nw["failed_checks"]:
        raise SystemExit(f"node checks failed {nw['failed_checks']}")
    ds = xr.open_dataset(nc)
    files = {k: Path(v["path"]) for k, v in nw["files"].items()}
    prov = dict(model=EX.X["name"], version=M.VERSION, description=M.DESC,
                status=f"{V['status']} (staged, not registered; D-B162)",
                created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                files={k: dict(path=str(p), sha256=EX.sha256(p)) for k, p in files.items()},
                netcdf_in_git=None,
                attributes={k: v for k, v in ds.attrs.items() if not k.startswith("provenance_tomodd_inp")},
                variables=list(ds.data_vars), shape=dict(ds.sizes))
    out.write_text(json.dumps(prov, indent=1, default=str))
    print("provenance:", out, prov["attributes"].get("provenance_merged_netcdf"))


def main():
    if sys.argv[1:] not in (["nodes"], ["provenance"]):
        raise SystemExit(__doc__)
    configure()
    if sys.argv[1] == "provenance":
        return provenance()
    M.WORK.mkdir(parents=True, exist_ok=True)
    M.STORE.mkdir(parents=True, exist_ok=True)
    M.cmd_nodes(None)
    nw = json.loads((M.WORK / "nodes_written.json").read_text())
    print("staged:", json.dumps({k: v["path"] for k, v in nw["files"].items()}))


if __name__ == "__main__":
    main()
