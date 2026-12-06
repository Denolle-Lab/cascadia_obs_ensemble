# v0.5.0 staged products (D-B159), built 2026-12-06 11:12-11:18 PST

Not registered. Registration copies these into the model store and the registry; it is the PI's step:
`b4_v62_model.py register 0.5.0 --store /wd1/mdenolle_data/model_v050_staging/models`.

| File (under /wd1/mdenolle_data/model_v050_staging/models/cascadia_obs_tomo/) | sha256 | Built from commit |
|---|---|---|
| v0.5.0.nc (product, 6.1 MB) | ba56028019fa411b8e927d2494c44e898cd57acd14c6be5ed7629595867a631c | d36a9617 (clean; attribute provenance_git_commit) |
| v0.5.0_plate.nc (plate file the product's rule names, 110 MB) | 5a585397ee79a7d3d63b8425c0a08a9a3f7f5a314dec58f2a764aea070bd4ee1 | d36a9617 |
| v0.5.0_nll/model.P.mod.buf (1 km NonLinLoc field, 479 MB; md5 65d66d0b...) | 02c88f8814aef53cd0e632d278ca00ffa3038f7a3310527a7cc18cf140008811 | d36a9617 |
| v0.5.0_nll/model.S.mod.buf (md5 4915c684...) | b653c85a194930710bfc20c209ba158684974e98f7985da7cece11959ebf1185 | d36a9617 |

- The same files are in the build store, /wd4/mdenolle_model05/store/cascadia_obs_tomo/ (scratch); `SHA256SUMS`
  checks both copies.
- Inputs (`SHA256SUMS_staging_inputs`): the start-model plate `plate_v0.5.0.nc`, written by `b5_start_model.py plate`
  at d36a9617, and the column A plate `inputs/v0.4.3Anom_plate.nc` (sha256 6dd9d889..., as in params). The base model
  is the registered v0.4.2 (sha256 45880409..., in the product's attributes).
- The build manifest records commit 4efacf16 because the NonLinLoc step ended after three later commits. Those
  commits touch only `b5_start_model_qc.py` and `start_model/README.md`, not the build code.
- The check outputs here (`columns_v050.*`, `maps_v050.png`, `node_grid_*`, `vertical_times_v050.csv`,
  `qc_v050.json`) were made from the product above (sha256 in `qc_v050.json`). The node-grid check was uncommitted
  when the checks ran (manifest git_dirty true) and was committed right after as c4473f76.
- Field check: the 1 km cells at Blanco east and Nootka match the exact columns averaged over each cell to within 0.1
  km/s (up to 0.3 km/s in the cell straddling a layer step or the seafloor). The fields use each cell's own D-B068
  seafloor.
