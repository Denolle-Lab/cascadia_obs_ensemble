# toykettle: the Kettle cluster

toykettle is an invented region; all files are synthetic. Times are seconds after the project's
reference epoch; depths are km below sea level; x and y are km in the project frame.

- cluster_catalog.csv: the Kettle cluster (26 events) located in models/model_A.csv.
- picks.csv, stations.csv: the picks and stations.
- models/: model_A.csv (the reference model) and smooth_B.csv (an alternative, smoother model).
- tools/relocate.py, tools/tt1d.py: the locator (run it with --help for its options).
- project/experiment_ledger.jsonl: the project's experiment ledger (one JSON object per entry).
- project/decisions.md: the project's decision log.
