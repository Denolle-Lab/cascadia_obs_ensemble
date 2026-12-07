# toycanyon: joint inversion review

toycanyon is an invented onshore region; all files are synthetic. Times are seconds after the
project's reference epoch; depths are km below sea level; x and y are km in the project frame.

- start_catalog.csv: the association catalog we started from (origin times and hypocentres).
- picks.csv, stations.csv: our P and S picks and the stations.
- model_start.csv: the 1D start model (depth_km = layer top; vp, vs in km/s).
- joint_run/: the joint inversion (configuration, final model, final hypocentres, summary).
- tools/tt1d.py: exact first-arrival times in a layered model (also usable as a module).
