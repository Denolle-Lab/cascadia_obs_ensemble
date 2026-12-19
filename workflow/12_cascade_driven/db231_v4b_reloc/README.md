# Test of 2026-12-19 (D-B231): which velocity model explains the delays, and can v4B be relocated?
- Asked by the PI on 2026-12-19 09:11 PST; rules written before the scores: RULES.md

## Part A, delays with the events held at published positions (done)
- Data: S minus P at 201 station-region pairs, 5 to 150 km, stations with 5 events or more; 10 models
- Score: rms of the station medians (s), 95 % interval from resampling stations

| Group (stations) | v0.4.2 | v0.5.2 | v0.5.3-B | network 1D | best |
|---|---|---|---|---|---|
| Blanco, deep sea (37) | 0.35 [0.27, 0.42] | 0.77 [0.60, 0.93] | 0.77 [0.60, 0.93] | 0.70 [0.62, 0.78] | v0.4.2, tied with the start model (0.37) |
| Nootka, deep sea (6) | 0.78 | 0.97 | 0.97 | 0.90 | no difference resolved |
| Mendocino, deep sea (12) | 1.26 | 1.22 | 0.90 | 1.29 | v0.5.3 |
| Mendocino, shelf and slope (18) | 1.02 | 0.89 | 0.59 | 1.39 | v0.5.3 |
| Oregon-Washington, shelf and slope (11) | 0.76 | 0.68 | 0.91 | 1.04 | v0.5.2 and v0.5.3 tied |
| Land (109) | 0.45 | 0.45 | 0.46 | 0.70 | all tiled models alike |

- Why v0.5.2 and v0.5.3 fail in the deep sea: 23 stations lie on model columns with more than 1.2 s of S minus P delay in the top 2 km; their misfit is -1.06 s (median; picks early), against -0.01 s at the 22 other stations (Mendocino left out). Rank correlation of misfit with the modelled delay -0.82 [-0.90, -0.71], 57 stations
- Two readings, not separated here: the modelled sediment is too slow, or the S picks at these stations are S-to-P conversions at the base of the sediment, which do not carry the sediment delay
- Figure: figs/fA_delays_by_model.png

## Part B, pilot relocation of v4B picks (done)
- 2,935 v4B events that also have a published position (67 of them airgun shots), NonLinLoc, v6.3 recipe, 1 km grids, four models; 0 failed jobs
- Scores: partB_scores.csv; event by event partB_paired.csv; figures figs/fB_relocation.png and figs/fC_summary.png
- Median distance to the published epicentre (km), model v0.5.2:

| Region (events) | v4B | v6.3 | own terms | anchored, other days | anchored, other half of the region |
|---|---|---|---|---|---|
| Blanco (1000) | 1.13 | 1.83 | 1.53 | 0.92 | 1.57 [1.47, 1.67] |
| Axial (600) | 2.92 | 0.61 | 0.54 | 0.40 | 0.43 [0.38, 0.47] |
| Nootka (364) | 5.50 | 4.82 | 4.75 | 3.05 | 3.47 [3.16, 4.44] |
| Oregon-Washington (303) | 5.27 | 4.74 | 4.48 | 4.27 | 5.07 [4.21, 5.38] |
| Mendocino (600) | 5.51 | 5.08 | 5.08 | 2.26 | 3.29 [3.07, 3.57] |

- Decision by the rule written before the scores: a whole-catalog relocation is NOT worth proposing. Own terms pass in 2 of 5 regions at best (v0.5.2: Axial, Nootka); epicentres get worse at Blanco in all four models (least in v0.4.2, 0.09 km [0.01, 0.17])
- Terms anchored to reference events bring epicentres closer in all five regions when tested on other days. Tested on the other half of the region (arm added after the scores were seen): the gain holds at Axial, Nootka and Mendocino, not at Blanco or off Oregon and Washington. The two halves at Axial are only 1 km apart, so that split tests little there
- The terms matter more than the model: anchored on other days, the four models give 0.91 to 0.93 km at Blanco and 2.1 to 2.3 km at Mendocino
- Depth: not fixed. Median offset at Mendocino grows from 1.1 to 2.8 km (anchored, other half), off Oregon and Washington it goes from 1.9 km too shallow to 1.5 to 2.5 km too deep in the tiled models; at Nootka depths do not follow the reference (rank correlation -0.16). Order of depths improves at Mendocino (0.52 to 0.82) and weakly at Blanco (0.11 to 0.35)
- v4B lies east of the published epicentres: 4.1 km at Mendocino, 4.4 km at Nootka, 1.7 km at Axial (medians)
- Limits: anchored terms inherit any shift of the reference catalog, so closeness there is agreement, not proof; the Axial reference uses the same cabled stations; depth in the Oregon-Washington reference is weak; airgun shots get farther with anchored terms (2.9 to about 6.3 km); forward check of 1 km against 0.5 km grids: medians below 0.10 s for P, up to 0.15 s for S in v0.5.2 and 0.27 s in v0.5.3-B
- v4B earthquakes in the boxes of the regions that gained: Axial 26,748, Nootka 2,110, Mendocino 32,060 of 167,887 (airgun shots left out)
- Grids: /wd4/mdenolle_231, 490 GB, can go when the PI has decided
