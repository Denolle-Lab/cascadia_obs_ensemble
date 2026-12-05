# toymargin velocity model

`model_nodes.csv` (one row per node; vp and vs empty where the inversion did not resolve the
node, resolution 0) and the same grid as `model.nc` (unresolved = NaN). depth_km is km below sea
level; `unit` is the tectonic unit of the column; `surface_elev_km` is the solid-surface
elevation (negative offshore). Region description in `region.yaml`.
