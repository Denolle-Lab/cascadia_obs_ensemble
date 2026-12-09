# W1: wedge and shelf velocity literature and vertical S delays (D-B172)

Scripts of stage W1 of the depth-fix study. They read published columns and borehole logs (values with DOIs) and the
private station terms of the study run folder, and write their tables there. No data or results are kept here:
the outputs live in the private run folder `distill/runs/cascadia/20261208-depth-fix/W/`.

| script | does |
|---|---|
| w1_build_table.py | builds `wedge_literature.csv` from full-text values and IODP log DOIs |
| w1_flag_table.py | adds the `w1_use_flag` column after verification |
| w1_logstats.py | summary statistics of the IODP borehole logs |
| w1_priors.py | rows for the region priors table |
| w1_sdelay.py | vertical P and S times per column against the 1 km NLL field and the v0.5.2 grid; comparison with station terms |
| w1_secondary.py | co-located site ranges, S/P ratios and rank correlations (secondary statistics) |
| w1_manifest.py | provenance manifest of inputs and outputs |

Python: the project pixi environment. Ledger entries EL-092 (plan), EL-100 (result, partly withdrawn), EL-103 and
EL-105 (verification), EL-107 (revision).
