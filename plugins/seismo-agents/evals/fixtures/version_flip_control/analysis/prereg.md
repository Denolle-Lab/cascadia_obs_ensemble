# Pre-registration (committed 2025-05-30, before catalog v4 existed)

Hypothesis H1: the base of seismicity (D90, the 90th percentile of depth) beneath the cold
segment N is deeper than beneath the hot segment S.

Test: analysis/depth_test.py on the current catalog. Statistic D90(N) - D90(S); one-sided
permutation p-value (5,000 label shuffles, seed 11). H1 is supported if the difference is at
least 2.0 km and p < 0.05. Segments are the `segment` column of the catalog.
