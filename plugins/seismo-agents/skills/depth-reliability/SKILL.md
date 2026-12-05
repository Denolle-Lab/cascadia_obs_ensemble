---
name: depth-reliability
description: Decide which hypocentre depths may be interpreted. Runs the model audit, swap test, nearest-station jackknife, station-distance trend, model-controlled flag, above-surface and no-clamp checks, and writes a verdict table. Use before any depth-based interpretation or claim.
argument-hint: "<run_dir> <region.yaml>"
---
# Depth reliability

Inputs: a canonical catalog (with dist_min_km, sig_z_km, tier, raw_depth_km if available), the
velocity model with its start model and resolution, station coordinates and picks for a sample of
events, the region config.

Run, in this order, and keep every output in the run directory:
1. `seismo depth above-surface` and `seismo depth no-clamp`. Any failure blocks the rest: trace
   the computation (datum, surface sampling, frame transforms) before going on. Never clamp.
2. `seismo model audit` with the catalog: where does the model equal its start, where is it
   unresolved, and does the start model have the right structure for each tectonic setting
   (for oceanic units: a Moho and mantle velocities of about 7.8-8.1 km/s)?
3. `seismo locate1d swap-test` on representative events of each unit: the same picks in the
   current model column and in a reference column from `seismo priors profile`. Large depth
   change at equal misfit means the depths are model-controlled.
4. `seismo locate1d jackknife`: does dropping the nearest station move the depth?
5. `seismo depth station-trend` (depth or depth residual against nearest-station distance, by
   unit and tier) and `seismo depth model-controlled`.
6. If independent catalogs exist: paired offsets, then `seismo depth bimodal-offset`. Report
   offsets by distance class and tier, never one number for a bimodal population.

Deliver `depth_reliability.csv` (per unit: n, share model-controlled, swap-test depth change,
jackknife range, station-trend rho, verdict interpretable | not interpretable | needs model fix)
and a short note naming the root cause when depths are not interpretable.
