# Differential times for relocation (toy cluster)

`events.csv` (initial hypocentres), `picks.csv` (catalog travel times per station and phase),
`stations.csv`, the pair builder `build_pairs.py` and its output `dt.ct` (HypoDD format:
`# ID1 ID2` header per pair, then `STA TT1 TT2 WGHT PHA`). The next step is relative
relocation (HypoDD/tomoDD style) with these differential times.
