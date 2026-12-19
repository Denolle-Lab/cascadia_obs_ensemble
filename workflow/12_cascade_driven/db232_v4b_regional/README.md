# Regional relocation of v4B for the supplement (D-B232, 2026-12-19)
- Asked by the PI, 2026-12-19 12:01 PST. Rules written before the first location: RULES.md. v4B stays the catalog of the main text.
- 60,918 v4B earthquakes in the boxes of Axial, Nootka and Mendocino; NonLinLoc, v4B picks, 1 km grids, one velocity model per region; 60,598 located, 0 failed jobs.

| region | model | events | located | in reach of the terms | recommended | events behind the terms |
|---|---|---|---|---|---|---|
| Axial | v0.5.2 | 26,748 | 26,714 | 26,133 | 26,133 | 21,000 |
| Nootka | v0.5.2 | 2,110 | 1,884 | 1,437 | 1,437 | 365 |
| Mendocino | v0.5.3-B | 32,060 | 32,000 | 31,990 | 6,167 (west of 124.6 W) | 21,805 |

## Median distance to published epicentres (km), same events in the three columns (compare.csv)

| region, catalog (events) | v4B | relocated | v6.3 |
|---|---|---|---|
| Axial, cabled array * (20,992) | 2.91 | 0.42 | 0.63 |
| Axial, Wilcock et al. 2016 (13,101) | 2.54 | 0.50 | 0.45 |
| Nootka, Hutchinson et al. 2023 * (357) | 5.41 | 2.99 | 4.82 |
| Nootka, Littel et al. 2023 (745) | 7.74 | 5.50 | 5.32 |
| Nootka, Earthquakes Canada (673) | 9.08 | 7.08 | 6.88 |
| Mendocino offshore, Gong and Lee 2025 * (4,045) | 6.10 | 4.14 | 5.16 |
| Mendocino offshore, N. California double difference (130) | 4.27 | 3.33 | 3.46 |
| Mendocino offshore, Niksejel and Zhang 2026 (1,106) | 6.48 | 3.95 | 5.32 |
| Mendocino coast and land, Gong and Lee 2025 * (17,666) | 5.21 | 2.10 | 4.79 |
| Mendocino coast and land, N. California double difference (513) | 1.77 | 2.81 | 1.41 |
| Mendocino coast and land, Niksejel and Zhang 2026 (956) | 3.33 | 5.01 | 3.61 |

\* catalog used for the station terms; scored on days not used for the terms.

## Reading
- Axial and Nootka: closer to every published catalog, including those not used for the terms.
- Mendocino: closer offshore, farther on the coast and on land from both catalogs that were not used. The relocated epicentres there follow the anchor catalog, which lies west of the other two. Use v4B east of 124.6 W. That line was chosen after seeing the comparison (p6_mendocino.py); it is not in RULES.md.
- v6.3 does as well as this relocation at Axial and Nootka against the catalogs not used for the terms, with no anchor at all.
- Offshore N. California double difference: 130 events, change -0.94 km [-1.81, 0.36], not resolved.
- Depth is written as not resolved. Map view only.
- Two events (45627, 54689) are among the 21 whose picks are dated one day early in the delivered pick file; their picks were moved by one day, as was done for their origin times on 2026-12-07.

## Files
- v4B_regional_relocation/ and zip/: the product. On the private Zenodo draft 23084158 since 2026-12-19 (v4B_regional_relocation.zip, md5 e537b9f5f447853b797ed1092dbda063, checked).
- figs/S16, S17; compare.csv; catalogs.csv and regional_common.csv (Table S9); summary.csv.
- Code: code/, copy in git at workflow/12_cascade_driven/db232_v4b_regional.
- Grids: /wd4/mdenolle_231, deleted 2026-12-19 13:13 PST with the PI's approval. To make them again: ../code/r2_grids.py, then run.sh.
