# Which velocity model explains the delays, and can v4B be relocated? Rules
- Written 2026-12-19 09:15 PST, before any score of this test was computed.
- Request: PI, 2026-12-19: "any chance we can evaluate the best tiled velocity model that explains the phase delay v0.5.3, any chance a relocation of v4B would actually work out?"
- Already known when writing: airgun shots favour v0.5.3 at three shelf stations (TOM-12); v0.5.3 follows measured sediment delays (TOM sediment scores); v6.3 (v0.5.2) is too deep offshore; v0.5.3 failed a forward-time check on 1 km grids on 2026-12-08 and was never used to relocate; D-B211 closed offshore depth work. This is a test asked by the PI, not a new catalog.

## Reference positions (not ours)
- BL Blanco: events in both Lange et al. 2026 and Niksejel and Zhang 2026, epicentres within 3 km of each other; reference = their mean epicentre; depth = each of the two
- AX Axial: cabled-array double-difference catalog (cache mldd)
- NK Nootka: Hutchinson et al. 2023, both arrays
- MG Oregon and Washington margin: Morton et al. 2023 (epicentres; depths weak)
- GO Mendocino: Gong and Lee 2025
- SH airgun shots of July 2012: position of the ship, depth 0
- Matching: McBrearty's matcher, epicentral, 10 s and 50 km (Axial: 2 s and 10 km, because events are dense)
- v4B picks only. At least 5 picks at stations inside the region.

## Part A: which model explains the delays (no relocation)
- Events fixed at the reference. S minus P time at each station with both picks, 5 to 150 km, minus the same in the model. No origin time needed.
- Station value = median residual, stations with 5 events or more. Score per model = rms of the station values; also their median. Groups: deep seafloor, shelf and slope, land. 95 % interval: stations resampled. Difference to v0.5.2 with interval.
- The best model is the one with the smallest rms in the group, if the interval of the difference to the next leaves out 0; otherwise a tie is reported.

## Part B: pilot relocation of v4B picks (NonLinLoc, recipe of v6.3, 1 km grids)
- Arms per model: (1) no station terms; (2) station terms learned by iteration on the events themselves (5 rounds), as in v6.3; (3) station terms learned at the reference positions, two folds by day, scored on the other fold. Arm 3 is the best case: it needs reference events, which most of the margin does not have.
- Compared on the same events with v4B as delivered and with v6.3.
- Scores: distance to the reference epicentre (median); depth minus reference (median, and middle half); rank correlation with the reference depth. Intervals: days resampled.
- "A relocation would work" in a region if arm 2 has a smaller median epicentre distance than v4B with the interval of the paired difference below 0, and the absolute median depth offset is not larger than that of v4B. Arm 3 alone passing means: possible only where reference events exist.
- A whole-catalog relocation is worth proposing if arm 2 works in at least three of the five regions and is worse in none.
- One forward check: 1 km grids against 0.5 km grids at 8 seafloor stations.
- No depth is clamped, no event moved, no model tuned on these scores.

## Choice of models for Part B (written 09:37 PST, after Part A, before any Part B score)
- Seen so far: Part A scores, and one smoke test of 120 events in v0.5.2 without station terms (medians only; not used for the choice).
- Run: v0.5.3-B (best at Mendocino, seafloor), v0.4.2 (best at Blanco, deep seafloor), v0.5.2 (model of v6.3, the base), network 1D (no tiles).
- Not run unless the result asks for it: start, v0.3.1, v0.5.0, v0.5.3-A, -fast, -central (each is close to one of the four, or worse at the shelf).

## Added 10:00 PST, after the Part B scores were seen
- Arm "space": as arm 3, but the two folds are the two halves of the region along its long axis (split at the median reference position), not days. Asks if terms learned at reference events hold for events elsewhere in the region. Same scores. Models v0.4.2, v0.5.2, v0.5.3-B, network 1D.
- It does not change the decision of the rules above; it bounds what arm 3 can promise.
