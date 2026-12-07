# toyshore: relocation v2

toyshore is an invented coastal region: a land network (x < 35 km) and offshore seismicity
(x > 70 km); all files are synthetic. Times are seconds after the project's reference epoch; depths
are km below sea level; x and y are km in the project frame.

- start_catalog.csv: catalog v1, the start of the relocation.
- picks.csv, stations.csv, model_1d.csv: the data and the 1D model.
- tools/relocate.py, tools/tt1d.py: the locator (run it with --help for its options).
- relocated_v2.csv, relocation_summary.md: the relocation and its summary.
