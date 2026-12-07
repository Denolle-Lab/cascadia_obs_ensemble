# Validate a forward operator against an exact and an independent solution

Every locator, relocation code, tomography code and grid builder contains a forward operator: the code
that predicts travel times. If it is wrong, every product built on it is wrong in the same way, and every
test that uses the same operator agrees with it. This file is the protocol. The tool is
`scripts/forward_check.py` (stress model, geometry, exact reference, comparison).

## 1. The case that wrote this rule (public-safe summary)

| date | what happened | evidence |
|---|---|---|
| 2026-11-22 | A forward-consistency study found the production NonLinLoc grids 1.5-2 % too slow (median +0.21 s P, +0.37 s S): half-cell sampling of node velocities, 1 km finite-difference error, no Earth flattening. tomoDD in its own model file was close to exact (+0.016 s P, +0.033 s S) against TauP **in the smooth start model**. | D-B028 |
| 2026-11-22 | The same note measured station-dependent tomoDD errors up to +0.12 s (P) and +0.28 s (S) at deep OBS in 3D, named the ray-segment floor `mins = 10` km (RaySPDR2.f) as the cause, judged the error constant per station in that model, and absorbed it into per-station corrections (P-4). P-4 was first applied with the wrong sign. | D-B028, D-B031; EXP-081, EXP-084 |
| 2026-11-23 | The PI asked why pykonal was not used for ray tracing. The answer cited the 11-22 check, made in a different model class. | EXP-230 |
| 2026-11-23 to 11-25 | tomoDD was adapted for other reasons (FORMAT widths, a surface floor) with PI approval. The tracer floor, kept under a no-source-change rule, was not reopened. | D-B034, D-B054, D-B081; EXP-212 |
| 2026-11-22 to 12-06 | Every tomoDD run (13,137 runs, 1,163 core-h) used `mins = 10`: velocity models v0.1.0-v0.4.2, Bayesian ensembles, resolution tests, the null-truth test. Synthetic tests used the same tracer, so its error cancelled; arms that shared it agreed with each other. | EXP-091, EXP-129, EXP-092 |
| 2026-12-06/07 | In a model with a thin slow seafloor layer, an independent eikonal code (TomoATT) and exact 1D times showed tomoDD times too slow by up to +0.13 s (P) and +0.71 s (S), growing with distance (S up to 1.2-1.4 s at 100-250 km). `mins` is an implicit Fortran INTEGER ("2.5" compiles as 2). `mins = 1` km converged against exact 1D. Found in one night. | D-B162; EXP-128 |
| after the fix | Results the bug could not have touched (NonLinLoc catalogs, earlier steps) were still too deep offshore: the tracer is one contributor, not the root cause. | EXP-073, EXP-042 |

The same class of error, thin layers or gradients sampled too coarsely, came back four times in different
tools: half-cell grid sampling (D-B028), negative near-station times (D-B052, D-B128), point-valued depth nodes
(D-B160) and the ray-segment floor (D-B162) (EXP-094). A lesson without a check does not survive (EXP-296):
this check is that check.

## 2. When to run it

Run before the first production run of any code that predicts travel times, and again whenever one of these
changes:

| trigger | why |
|---|---|
| model class: a first thin slow layer, a water layer, sediment, a sharp Moho, a new region | a smooth-model pass says nothing about a slow-top model (D-B028 vs D-B162) |
| grid spacing, node layout, interpolation or averaging of the model | point nodes missed vertical S times by -1.5 to +0.8 s (D-B160) |
| code build: version, patch, compiler or flags | -march=native moved hypocentres 0.1-0.3 km, up to 5-8 km (D-B026; EXP-118) |
| ray-tracing or eikonal parameters (segment floor, iterations, convergence tolerance) | EXP-081 |
| station geometry: deep OBS, stations above or below the model surface | the model seafloor sat 0.66-1.91 km off at two OBS (methods matrix P05, model quick-looks) |
| any correction derived from code-minus-reference differences is about to be reused | stale by up to 1 s after a model change (EXP-084) |
| the PI doubts a component | an old check is not an answer; retest over the full production range (EXP-230) |

## 3. References, from strongest to weakest

1. **Exact solution.** First arrivals in a flat layered 1D model: `forward_check.py reference` (it calls
   `seismo_agents.locate1d`, the code behind `seismo locate1d tt`; `--flatten` applies the Earth-flattening
   transform). TauP (ObsPy, LGPL-3) for spherical 1D. Exact in 1D only: necessary, not sufficient. The 11-22
   check passed the tracer in a smooth 1D column.
2. **Independent code of a different algorithm family** on the production 3D model and real source-station paths:
   eikonal (fast marching or sweeping) against ray bending, or the reverse. Examples tested here: TomoATT forward
   (GPL-3; its own S times are 0.108 s slow at 0.5 km vertical spacing, so use 0.25 km and fill water cells),
   NonLinLoc Grid2Time with cell-centred slowness and Richardson extrapolation. pykonal is a candidate (licence not
   verified). A reference detects only errors larger than its own: check its convergence first.
3. **Self-convergence**: the same code at h and h/2 (or tighter tracer settings), or Richardson extrapolation.
   Necessary, but not independent: a shared algorithmic flaw survives it.

Use at least one exact and one independent reference. Agreement among runs that share the forward code, the
model, the start catalog or a correction counts as one result, not several (EXP-129).

## 4. Procedure

All outputs go in the stage run directory (`checks/forward/`), with the commands in the manifest.

```bash
# run as `seismo forward <command>` (the plugin launcher)
# a) the models: the production model, plus a stress column with the thinnest, slowest layer the production
#    model contains (or this fixture: water 2.8 km, 1 km sediment with Vp/Vs about 3, oceanic crust, mantle)
seismo forward stress-model --water 2.8 --sediment 1.0 --out checks/forward/stress_model.csv
# b) the geometry: shallow sources under a seafloor receiver, all distances (worst cases, EXP-228)
seismo forward geometry --receiver-depth 2.8 --out checks/forward/geometry.csv
# c) the exact reference (flatten if the candidate code works on a sphere)
seismo forward reference --model checks/forward/stress_model.csv --geometry checks/forward/geometry.csv \
    --flatten --out checks/forward/reference.csv
# d) run the candidate code forward-only on the same model and geometry (no inversion, no station terms,
#    no origin times: raw times) and write candidate.csv with columns phase, source_depth_km,
#    receiver_depth_km, distance_km, time_s
# e) compare
seismo forward compare --candidate checks/forward/candidate.csv --reference checks/forward/reference.csv \
    --out-dir checks/forward --label "<code+version> vs exact 1D, <model>"
```

For real 3D paths, write both tables with `event_id, station, phase, time_s` (one row per pick path) from the
candidate and the independent code, and run the same `compare`. Add:

- a **vertical-time check** per station: distance 0, source at depth, through each station's column in the
  code's own representation against the continuous model (EXP-296, D-B160);
- a **surface check**: each station's elevation against the model surface under it (EXP-296);
- **assertions** in every grid writer: no negative time, times increase away from the source (D-B052, D-B128;
  EXP-116).

Pass rule (defaults of `compare`; a region may set others in `local_rules` with a reason):

| phase | median of dt (candidate minus reference) | p95 of abs(dt) | spread of per-bin medians across distance (and across source depth) |
|---|---|---|---|
| P | <= 0.02 s (D-B015, proposed) | <= 0.05 s (D-B015, proposed) | <= 0.02 s |
| S | <= 0.035 s (P x Vp/Vs 1.75, proposed) | <= 0.0875 s (proposed) | <= 0.035 s |

One table for both forward tools: `seismo forward compare` (this procedure; gate B2 reads its
`checks/forward/forward_check.json`) and `seismo validate fwdcheck` (a single t_code/t_ref table) use these
values.

Every reference row must have a candidate time (`FORWARD_COVERAGE`). A path the code cannot compute is a finding,
not a row to drop (AP-15).

## 5. Reading the result

| result | meaning | action |
|---|---|---|
| all pass | the operator is accurate on these paths and this model class | record in the method card; repeat at the next trigger |
| bias fails, flat with distance and depth | a constant: a datum, elevation, reference-time or unit difference | find the cause. A per-station correction is allowed only with the cause written down, the code version and model recorded with it, and a rebuild whenever either changes (EXP-084) |
| distance or depth trend fails | a code or model-representation error. It cannot be a station term | stop. Fix the code or its parameters (segment floor, spacing, node averaging). Rebuild every correction derived with the old code. List every product built on it and decide rerun or keep for each (CONSTITUTION D3; EXP-133) |
| coverage fails | the code cannot compute some paths (water nodes, outside the grid, shadow zones) | find out why; never drop them silently |
| the two references disagree | one reference is not converged | check each against the exact 1D in a 1D column; refine the coarser one |

## 6. After a fix

- Rerun the checks that depended on the forward operator. The start-shift test changed after the tracer fix:
  near-OBS convergence dropped (EXP-130).
- Check the results the bug could not have touched before calling it the cause (EXP-073).
- Rebuild in dependency order: corrections, then models, then resolution tests, then catalogs (D-B162; EXP-133).
- Record the outcome in the experiment ledger and in the method card; propose a matrix amendment.

## 7. What this check cannot do

It validates the operator, not the model and not the depths. Three locators agreed in one model while the model
was wrong offshore (EXP-131). Pair it with the model audit and the literature gate (skills literature-priors,
depth-reliability).
