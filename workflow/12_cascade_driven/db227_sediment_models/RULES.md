# Station corrections against the tiled velocity models and the sediment surveys: rules
- Written 2026-12-19 05:45 PST, before any comparison with the models was computed.
- Request: PI, 2026-12-19 05:42:16 PST.
- Already known when writing: the results of station_corrections_1218 (weak relation to GlobSed thickness and to measured Ps-P; same site differs by 0.26 s between years; wrong sign on the Gorda plate).

## Data
- C = S minus P station correction (McBrearty), positive = S late; stations with at least 50 P and 50 S picks.
- Sites: deployments of the same 7D site (A, B, C, D) are averaged; one value per site.
- His reference velocity model is not known to us. So only differences between sites are read: every comparison has a free constant.

## Models
- Every version that has a slowness field for the locator: v0.3.1, v0.4.1, v0.4.2, v0.5.0, v0.5.1, v0.5.2, v0.5.3 (candidates A, B and fast).
- T = S minus P vertical time from the station down to 5 km below it, from that field (1 km cells). 2 km as a check.

## Scores (offshore sites)
- rank correlation of C and T, with a 95 % interval (bootstrap over sites)
- slope of C on T (Theil-Sen); 1 is expected if the corrections record the near-surface delay
- scatter of C minus T (MAD, free constant) against the scatter of C alone; a model helps if it makes the scatter smaller
- by setting: ridge and plate, trench and wedge, slope and shelf

## Second score, independent of the catalog
- measured Ps minus P delays at OBS (Rychert et al. 2018; Zhu et al. 2020) against the same quantity in each model

## Sediment thickness
- surveys (reflection, refraction, drilling) where a value lies within 10 km of a site; GlobSed elsewhere
- expected S minus P delay from thickness with the published relation of Zhu et al. 2020 (Vp and Vp/Vs against two-way time), and the same comparison as above

## Reading
- "agrees" only if the interval of the rank correlation is above 0 and the scatter gets smaller
- no p-values; no tuning of a model; no depth claim (D-B211)

## Correction, 2026-12-19 05:46 PST, before any score
- The line "His reference velocity model is not known to us" is wrong: it is known in kind (private note, left out of this git copy).
- Consequence: those are land models without marine sediment, so offshore C should contain the sediment delay, slope near 1. The free constant stays, because the files are missing.

## Correction, 2026-12-19 05:53 PST, after the first scores
- The class "shelf/slope OBS" is set by water depth and held the 9 Axial sites (1.5 km deep, on the ridge). They are not shelf.
- Scores repeated with Axial apart (code/t6_shelf_without_axial.py, scores_shelf_corrected.csv). Shelf and slope, 32 sites: rank correlation with v0.5.3-B 0.57 [0.22, 0.82], slope 1.09 [0.53, 1.79]. The old class gave 0.60 and 0.69 (42 sites). The old numbers are not used.
- Only the OBS on the USGS reflection grid (OFR 2015-1118) can be compared with it: 117 sites with corrections, 42 with Ps-P. The grid stops at the foot of the slope.
