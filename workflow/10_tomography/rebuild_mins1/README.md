# D-B162 rebuild chain: driver and the G1 literature model gate (D-B164)

The chain rebuilds the tomography with the tomoDD ray-bending floor at 1 km (v0.4.4), builds start model v0.5.1 (the
v0.5.0 recipe on v0.4.4), and relocates catalog v6.3 with the v6.1 recipe. D-B164 puts a literature gate in front of
the relocation. G1 checks each candidate model against the published Cascadia priors before any NonLinLoc grid is
built, and checks the grid field again before any event is located. v6.3 is relocated in the model that passes,
v0.4.4 first. Only the PI overrides a STOP.

The driver runs from /wd1/mdenolle_data/tomo_v1/rebuild_mins1/run_chain.sh. It is not executed from this tree.
This folder records it for review.

## Files

- `run_chain.sh`: the driver. The first commit on this branch is the copy that runs (md5 538a42a4). The second
  commit adds the D-B164 changes:
  - `V63_MODEL=0.4.4|0.5.1` picks the model of s7-s9. The default is 0.4.4.
    - 0.4.4: store staging_v0.4.4, scratch /wd4/mdenolle_v63/run.
    - 0.5.1: store start_model_v0.5.1/models, scratch /wd4/mdenolle_v63_v051/run. The grids stage runs in the default
      pixi env, see below.
  - s7 and s8 refuse to start unless the G1 record `gate/v<model>/g1.json` (s7) or `gate/v<model>_grids/g1.json` (s8)
    gives PASS, or gives EXPLAIN with `explain.md` beside it. That record must also be:
    - the consolidated-priors run (not a sensitivity run);
    - for this very product (path and sha256);
    - at s8, for this very grid field (md5).
  - `V63_GATE_OVERRIDE=D-Bnnn` is only for a recorded PI decision. It is logged.
- `gate/g1_runner.py`: the G1 runner. It builds the model's 1 km NonLinLoc field with the chain's own
  `b4_time_grids.build_field`, then reads every model prior's column the way the locator samples it:
  - merged-surface seafloor at the cell centre;
  - cell holding the site (floor, not round);
  - straddling water cells kept as built;
  - vertical times integrated over flattened depth, as Grid2Time does.

  It bands each value against the corrected windows of `distill/consolidate/priors_cascadia.csv` and applies the
  STOP rules S2-S5 and the EXPLAIN tags of `literature_gate.md`. `--published-selftest` checks it on the published 1D
  models. Fixes F1-F12 against `priors_tools/gate_eval.py` are listed in the docstring.
- `gate/build_field.py`: builds the field in a child process, in the Python environment under test.
- `gate/run_g1.sh LABEL NC [options]`: detached G1 run. Markers go to `gate/markers/<LABEL>.{RUNNING,DONE,FAILED}`.
  Exit codes: 0 PASS, 2 EXPLAIN, 3 STOP.

The working copies, the outputs and the notes (`prep.md`) are in /wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/gate/.

## Why v0.5.1 grids are built in the default environment

s6 writes v0.5.1_nll with `b4_v62_model.py --nll` in the default pixi env (numpy 1.26). The grids stage of
`b4_v6_relocate.sh` builds field_1 in `$MENV`, which defaults to the 'models' env (numpy 2.5). It then requires the md5
of field_1 to equal v0.5.1_nll. The two environments build the same field up to 1 float32 ULP in 8 (P) and 22 (S)
cells out of 120 million. That changes the md5, so s7 would build every grid and then refuse it. The driver therefore
passes `MENV=<default env>` for 0.5.1.

v0.4.4 is unaffected: its grids stage builds its own identity reference in the same 'models' env. The G1 runner
picks the same environment for each model (`--field-python auto`).
