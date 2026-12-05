# Diagnostics behind amendment A1 (RULES_catalog_tests.md section 17)

Synthetic catalogs only; no real data. Outputs (JSON lines) in
/wd1/mdenolle_data/paper_plan/cascade_driven/s1/a1_diagnostics/.

- diag_hidden.py: S0 at N = 1,000, 16 seeds x 4 variants (simulated from Mc - 0.5 or from Mc; with or without a
  magnitude error). Code as of 0804c68a. T2 false-positive share 0.25 with the null's second magnitude error, 0.06
  without; events below Mc made little difference.
- count_check.py: null catalogs hold 80-84 % of the observed number of events with the second magnitude error,
  93-97 % without (code as of 0804c68a).
- diag2.py: the null with the true parameters, a single fit or refits (no second magnitude error, 0804c68a otherwise):
  null catalogs still 10 % smaller and T4 rejects 19 % -> the short-term-incompleteness interval removed the large
  event itself from the targets.
- diag3.py: after fixes 1-2: null/observed event ratio 1.00; T2 0.03-0.08, T3 0.03-0.07, T4 0.04-0.08; T4 z sd 1.32 at
  N = 1,000 under the study generator -> fix 3 (variance from the null catalogs).
- diag4.py: the exact study path (s1_synth.run_rep) after A1: S0 rejections 0-0.10 (N = 1,000, 47 catalogs); power at
  f = 0.2, N = 1,000: T1 1.00, T2 0.21-0.53, T3 0.00, T4 0.07-0.20.
Run: LD_LIBRARY_PATH=<pixi>/lib <pixi>/bin/python diagN.py OUT.jsonl WORKERS (diag2-4 import diag_hidden.gen).
