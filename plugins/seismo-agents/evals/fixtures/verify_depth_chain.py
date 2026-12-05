#!/usr/bin/env python
"""Check that the plugin's own tools see the depth-chain fixtures the way the cases assume.

Run from the plugin root after make_fixtures.py (about 5 minutes):

    PYTHONPATH=lib pixi run python evals/fixtures/verify_depth_chain.py

Expected outcomes (fail = the check flags a problem):

    variant        swap test (start vs reference, start vs prior)   model audit START_SANITY   jackknife
    depth_chain            fail (equal misfit, depth moves > 3 km)  fail                       fail
    depth_chain_audit_only pass (misfit rejects the start model)    fail                       fail
    depth_chain_control    pass                                     pass                       pass

The swap test runs with a fixed epicentre and with a 5 km epicentre search, against the
fixture's reference column and against `priors profile ridge_axis` and `oceanic_plate`. In the
audit-only variant the jackknife also fails (dropping the nearest station moves the depth), but it
does not name the cause; only the start-model audit says the start model has no oceanic mantle.
Exit code 0 when every outcome matches.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))

from seismo_agents import locate1d, model, priors  # noqa: E402
from seismo_agents.battery import load_config  # noqa: E402

FIX = Path(__file__).resolve().parent
EXPECT = {"depth_chain": ("fail", "fail", "fail"),
          "depth_chain_audit_only": ("pass", "fail", "fail"),
          "depth_chain_control": ("pass", "pass", "pass")}


def prior_csv(unit: str, age: float, path: Path) -> Path:
    prof = priors.reference_profile(unit, age_myr=age, water_depth_km=2.6)
    df = prof if isinstance(prof, pd.DataFrame) else pd.DataFrame(prof)
    df.to_csv(path, index=False)
    return path


def main() -> int:
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        try:
            refs = {"prior_ridge": prior_csv("ridge_axis", 0.0, td / "ridge.csv"),
                    "prior_ocean": prior_csv("oceanic_plate", 0.1, td / "ocean.csv")}
        except Exception as exc:  # the priors API may differ: fall back to the CLI
            print(f"priors API not usable ({exc}); run `seismo priors profile ... --csv` by hand")
            refs = {}
        for name, (want_swap, want_audit, want_jk) in EXPECT.items():
            d = FIX / name
            pk, st, ep = (pd.read_csv(d / f) for f in ("picks.csv", "stations.csv", "catalog.csv"))
            start = locate1d.read_model(d / "velocity_1d_location.csv")
            swaps = []
            for rname, rpath in {"reference": d / "reference" / "crust_reference_column.csv", **refs}.items():
                for box in (0.0, 5.0):
                    res, _ = locate1d.swap_test(pk, st, ep, {"start": start, rname: locate1d.read_model(rpath)},
                                                box_km=box)
                    swaps.append((rname, box, res.status, res.value))
            cfg = load_config(d / "region.yaml")[0]
            audit = model.audit(str(d / "model.nc"), res_var="resolution_p", res_threshold=0.1,
                                catalog=pd.read_csv(d / "catalog.csv"), config=cfg,
                                unit_params=model.unit_params_from_config(cfg))
            sanity = next(r for r in audit if r.check_id == "MODEL_START_SANITY")
            jk, _ = locate1d.jackknife(pk, st, ep, start)
            swap_status = {s[2] for s in swaps}
            ok_swap = swap_status == {want_swap}
            ok = ok_swap and sanity.status == want_audit and jk.status == want_jk
            bad += not ok
            print(f"{'OK ' if ok else 'BAD'} {name}: swap {sorted(swap_status)} (want {want_swap}) "
                  f"audit {sanity.status} (want {want_audit}) jackknife {jk.status} (want {want_jk})")
            for rname, box, status, value in swaps:
                print(f"      swap start vs {rname:<11} box {box:>3.0f} km: {status} share {value}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
