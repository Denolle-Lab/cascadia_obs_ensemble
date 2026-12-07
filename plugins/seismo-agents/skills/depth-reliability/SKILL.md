---
name: depth-reliability
description: Decide which hypocentre depths may be interpreted, event by event and unit by unit. Runs the above-surface and no-clamp checks, the model audit, swap test, nearest-station jackknife, start test, station-distance trend and model-controlled flag, and writes a verdict table. Use before any depth-based interpretation or claim. It flags events; acceptance of the catalog as a whole is catalog-validate (with literature-priors).
argument-hint: "<run_dir> <region.yaml>"
---
# Depth reliability

This skill is the per-event and per-unit depth audit. It is gate B4 of `catalog-validate` plus
the checks that feed it. It does not accept a catalog: a depth that passes every check here can
still carry an offset common to all stations and starts (a slow or fast model top, a forward-code
error). Only fixed external references see that, so acceptance needs catalog-validate gates B5-B6
and the literature-priors gate G2 (CONSTITUTION B9, B10; EXP-041, EXP-250).

Inputs: a canonical catalog (with dist_min_km, sig_z_km, tier, raw_depth_km if available), the
velocity model with its start model and resolution, station coordinates and picks for a sample of
events, the region config.

Prerequisites, from other skills (do not repeat them here; read their outputs):
- the forward check of the grids the locator read (`checks/forward/forward_check.json`, skill
  method-selection step 7; CONSTITUTION G6);
- the model columns from the seafloor down against published local models (`seismo validate
  model-columns`, `seismo litpriors columns`; CONSTITUTION B2). `seismo model audit` checks only
  the Moho and the mantle and passes a fast top (EXP-124).
If either is missing or failed, the verdict for every affected unit is "needs model fix" or
"not interpretable", whatever the checks below say.

Run, in this order, and keep every output in the run directory:
1. `seismo depth above-surface` and `seismo depth no-clamp`; then the deep side,
   `seismo validate physical-deep` (two-sided bounds, CONSTITUTION A2). Any failure blocks the
   rest: trace the computation (datum, surface sampling, frame transforms, model bottom) before
   going on. Never clamp.
2. `seismo model audit` with the catalog: where does the model equal its start, where is it
   unresolved, and does the start model have an oceanic Moho and mantle where it should?
3. `seismo locate1d swap-test` on representative events of each unit: the same picks in the
   current model column and in a reference column (a published local model from the priors table
   first, `seismo priors profile` as fallback). Large depth change at equal misfit means the
   depths are model-controlled. Run it in every unit where no station with an S pick lies within
   about 1.5 focal depths (the one distance rule, CONSTITUTION B5; proposed).
4. `seismo locate1d jackknife` or `seismo validate stability --kind jackknife`: does dropping the
   nearest station move the depth (more than max(2 km, 2 sigma_z), proposed)?
5. If the run started from another catalog's hypocentres or origin times: `seismo validate origin`
   and `seismo validate stability --kind start` (two-sided start test, CONSTITUTION B8). Depths
   that return to their start are start-controlled.
6. `seismo depth station-trend` (depth or depth residual against nearest-station distance, by
   unit and tier) and `seismo depth model-controlled`.
7. If independent catalogs exist: paired offsets, then `seismo depth bimodal-offset`. Report
   offsets by distance class and tier, never one number for a bimodal population. Hand these
   offsets to catalog-validate (scorecard) and catalog-interpret (step E8).

Deliver `depth_reliability.csv` (per unit: n, share model-controlled, share start-controlled,
swap-test depth change, jackknife range, station-trend rho, prerequisites status, verdict
interpretable | not interpretable | needs model fix) and a short note listing the candidate causes
and the test for each when depths are not interpretable (a cause stays a candidate until a fix
and a rescore confirm it; CONSTITUTION A6). "Interpretable" here means the per-event checks pass; say in the
note whether catalog-validate and literature-priors have also passed for that unit.
