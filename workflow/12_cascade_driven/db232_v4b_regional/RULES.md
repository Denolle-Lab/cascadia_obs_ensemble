# Regional relocation of v4B for the supplement (D-B232): rules
- Written 2026-12-19 12:03 PST, before the first production location. The pilot scores of D-B231 were known.
- Request: PI, 2026-12-19 12:01 PST: "yes, relocate Axial, Nootka and Mendocino for the supplement, all relocated catalogs with their own best vel models can be in supplements"

## Model of each region (from the pilot)
- Axial: v0.5.2. Smallest distance to the reference in the pilot (0.40 to 0.43 km; v0.5.3-B is identical there, v0.4.2 0.42 to 0.46).
- Nootka: v0.5.2. Smallest distance (3.05 and 3.47 km; v0.5.3-B 3.06 and 3.61, a tie). The delays alone did not separate the models (6 stations).
- Mendocino: v0.5.3-B. Smallest misfit of the delays at fixed positions (0.59 s on the shelf and slope, 0.90 s in deep water). Epicentres tie between the tiled models.

## Events and picks
- All v4B earthquakes in the three boxes of the pilot (r0_common.BOX), airgun shots and other non-earthquakes left out; v4B picks at stations inside the region; at least 5 picks.
- Same locator, pick errors, topography and grids as the pilot. Only change: up to 60 events per job instead of 12.

## Station terms
- Anchored, as arm "ref": from ALL v4B events matched to the reference catalog of the region (Axial: cabled-array double difference; Nootka: Hutchinson et al. 2023; Mendocino: Gong and Lee 2025).
- Final positions use terms from all reference events. Accuracy is quoted from two folds by day (terms from the other days), never from the final run.

## What is delivered
- Map view. Depths are written in the file under a name that says they are not resolved; they are not plotted or read.
- "in reach" = located, at least 80 % of the picks at stations with a term, and an anchor event within 5 km (Axial), 50 km (Nootka) or 30 km (Mendocino). These distances are where the pilot's other-half test still showed a gain.
- Events out of reach keep their v4B position in the maps, and are flagged.
- No position is clamped, moved or averaged.

## One check with catalogs that were not used as anchors
- Axial: Wilcock et al. 2016 (same cabled stations). Nootka: Littel et al. 2023 (uses array stations in part) and Earthquakes Canada. Mendocino: northern California double difference (land network) and Niksejel and Zhang 2026 (seafloor stations).
- Same matched events before and after: median distance, median east and north shift, interval from resampled days. Reported whatever the sign.
- v4B stays the catalog of the main text whatever the result.
