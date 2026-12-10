# RULES_q9a2: Q9 option A step 2, stage a (land-station grid offsets, tile t10_45)

DRAFT/TEST RUN: the region config `regions/cascadia.yaml` has `signed_off: null`. This is a validation of a forward
operator, not a product: nothing is built, relocated, accepted or registered. PRIVATE: the tile hypocentres come from
I. McBrearty's unpublished v6.3; rows with hypocentres stay under /wd4/mdenolle_depthfix/Q9/step2a with `_PRIVATE` in
the file name. Per-station offsets are properties of the production grids and go to the run folder's tables.

- Decision: D-B176, Q9 option A, step 2 (ledger EL-204). Plan: EL-212 (card plans/Q9A2_land_measure.yaml).
- Written 2026-12-10 15:15-15:25 PST (times from `date`), before any station is scored and before any shooting run.
  The station list in section 2 was computed from metadata only (`q9a2_select.py`, 15:14 PST): no travel time was
  read or computed for it.
- Run folder: R = /wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/Q9/step2a (config.json holds
  every path). Code: workflow/13_depth_fix/q9_land_offsets/step2 on branch study/depth-fix.

## 1. What is measured

- **Production grid**: the time grid file the tile's NLLoc reads for that station and phase
  (`/wd4/mdenolle_v63_v052/run/v63/base/t10_45/cascadia3d.<ph>.<sta>.time`: a link to the wide grid, or a cropped copy
  of the fine grid). Read trilinearly at the source point with VF2b-C's reader (`vfc_field.interp_time`).
- **Reference**: VF2b-C's own 2-D first-arrival ray shooting (`vfc_shoot.first_arrivals_adaptive`) in the production
  0.5 km field (`field_0.5.{P,S}.buf`), in the vertical plane of the straight Lambert line from the station to the
  source point, shot from the station (reciprocity), section built by `vfc_real.section` (rock continued up to the
  sensor within 3 km of the station). These times are 2-D upper bounds of the 3-D first arrival in the sampled field.
- **Offset** = production grid time minus reference time (s). Positive: the grid is late.
  - **at the sensor**: reference shot from the sensor depth (metadata elevation, `station_placement_all.csv` z_meta,
    flattened). This is what a location sees against the truth.
  - **at equal station depth**: reference shot from the production grid's source depth (grid header). This isolates
    the solver from the placement.
- **Placement error** = production source depth (header, unflattened) minus sensor depth (km; positive: the
  production station sits below the sensor). Its time effect = median(offset at the sensor - offset at equal depth).

## 2. Stations (rule fixed before any score)

Population: the 86 land stations of `Q9/step1/tables/land_stations.csv` (sensor elevation >= 0 m). Flagged in every
table: OZB.CN (outside the escalation's 83; the positive control), B012.PB and TOFB.C8 (+13 m, filed as seafloor by
stage 1b's model-domain rule).

Stage a measures 11 stations: OZB.CN (positive control, section 5, plus the standard protocol of section 3) and the
10 stations below.

Rule for the 10:
1. GDR.CN and B928.PB (reproduction checks of VF2b-C).
2. Candidates: the other 83 (86 minus OZB.CN, GDR.CN, B928.PB). Distance d = horizontal Lambert distance from the
   production source position to the tile centroid (-250, 431 km). Distance quartiles of the 83 (edges 378.3, 448.0,
   523.0 km) give Q1-Q4; elevation class low (< 200 m) or high (>= 200 m): 8 cells.
3. Cells in order Q1 low, Q1 high, ..., Q4 high. In Q1-Q3 the station with the most tile picks (P + S in the C0 tile
   obs file, md5 04a5ba45...); in Q4 the station farthest from the tile (so that the cost projection covers the
   longest paths). Ties by name. At most 3 stations per network among the 10 (GDR.CN and B928.PB count); a cell with
   no station under the cap would relax the cap (not needed).

Result (`tables/stations_stage_a.csv`):

| station | cell | net | elev (m) | d (km) | tile picks P / S | grid read | placement (km) |
|---|---|---|---|---|---|---|---|
| GDR.CN | reproduction | CN | 123 | 252.2 | 21 / 2 | wide | +0.020 |
| B928.PB | reproduction | PB | 9.5 | 298.9 | 25 / 23 | wide | +0.048 |
| EDB.CN | Q1 low | CN | 150 | 190.5 | 98 / 70 | fine (crop) | 0.000 |
| MGB.CN | Q1 high | CN | 1310 | 331.0 | 48 / 38 | wide | +0.426 |
| B009.PB | Q2 low | PB | 15 | 423.6 | 2 / 1 | wide | +0.047 |
| B007.PB | Q2 high | PB | 293 | 430.3 | 4 / 0 | wide | 0.000 |
| A04D.TA | Q3 low | TA | 13 | 477.7 | 4 / 0 | wide | +0.038 |
| D03D.TA | Q3 high | TA | 262 | 476.8 | 3 / 3 | wide | +0.037 |
| B05D.TA | Q4 low | TA | 153 | 528.4 | 3 / 0 | wide | 0.000 |
| BLOW.UW | Q4 high | UW | 656 | 705.9 | 1 / 0 | wide | 0.000 |

Networks: CN 3, PB 3, TA 3, UW 1. None of the 10 is flagged. Stage b (separate card) covers the other 75 of 86
(OZB.CN is measured here); the brief's "76" counts OZB.CN in stage b, and the projection is given for both.

## 3. Source points per station (standard protocol)

- **Tile hypocentres**: VF2b-C's 8 events (`events8`: v4_18432, v4_26525, v4_37309, v4_156445, v4_77263, v4_27054,
  v4_79717, v4_163802; stage 1b row table, md5 38f8632d...). Their z' spans 3.9-56.5 km; the tile's 157 events span
  2.4-79.9 km (p5 4.3, median 28.9, p95 46.4). P and S at all 8, at the sensor and at equal depth: 32 shots per
  station. The same 8 events at every station, so stations compare on common sources.
- **Distance profile** (synthetic points, not private): along the line from the production source position toward the
  tile centroid, receivers at H = 10, 25, 40, 60, 100, 150, 200, 250, 300 km, then every 50 km to
  H_max = max(300, d + 20), plus H = d - 20 and d, at z' = 5, 15, 25, 40 km; P and S; shot from the sensor and from
  the production depth (4 shots per station). H = 10 km is descriptive only.
- **Grid for the profile**: the grid the tile reads; for a fine-crop station (EDB.CN), the full fine grid (equal to the
  crop at common nodes; checked at the 8 events, |crop - fine| <= 1e-5 s), and the wide grid where the fine grid does
  not reach (flagged).

## 4. Code and settings

- VF2b-C's `vfc_field.py`, `vfc_shoot.py`, `vfc_real.py`, imported unchanged from R/F/F2a/vf2b/verify_C/code; sha256
  checked before each run against config.json (equal to VF2b-C's manifest). Data paths set from config.json.
- Settings as VF2b-C: field dx 0.5 km, section dh 0.25 km, dz' 0.1 km, z' -4.5 to 80 km, ds 0.2 km, n0 361 rays,
  take-off 0.5-95 degrees, adaptive fan defaults, rock continued within 3 km of the station.
- At most 16 processes, nice 15, 1 BLAS thread; at least 40 GiB of RAM left available (each launch checks
  MemAvailable). Cap 4.5 core-h for stage a.

## 5. Order, checks and stop rules

1. **V0 code identity**: sha256 of the 3 imported modules equal the config. Fail: stop.
2. **V1, 1-D validation** (section 6). Fail: stop and report; no station is scored.
3. **V2, positive control at OZB.CN** (section 7). Fail: stop and report; no other station is scored.
4. **Cost check after V1 and V2**: stage-a projection = V1 + V2 cost + 11 x the per-station cost estimated from V2's
   CPU per shot. Above 4.5 core-h: stop and report before the stations run.
5. **V3, reproduction at GDR.CN and B928.PB**: |my median - VF2b-C's median| <= 0.01 s for P and S, at the sensor and
   at equal depth (8 numbers). Fail: stop scoring the other 8 stations and report.
6. The other 8 stations and OZB.CN's standard protocol.
7. **V4, bottom check** at the farthest station (BLOW.UW): the 8 events at the sensor, P and S, rerun with the section
   bottom at z' 70 km instead of 80 km. Rows that change by more than 0.005 s are flagged bottom-sensitive.
8. **Bounds**: every reference time > 0; every production grid time at the 8 events finite and > 0. A row with no
   bracketing ray, or outside a grid, is reported missing, never filled, and counted.

## 6. V1: 1-D validation in a land column

- Column: MGB.CN (sensor +1.310 km, 0.125 km above the merged surface; the highest sensor of the 10): the production
  0.5 km field at the station's x, y (trilinear, cell centres), fluid cells replaced by the shallowest rock value
  (rock continued up, as `continue_rock`), unflattened to true depth; nodes every 0.5 km in true depth, linear between.
- Variants: `lvz` (the column as it is) and `mono` (running maximum plus 0.002 /km, for TauP, whose builder rejects
  low-velocity zones).
- Geometry: shot from the sensor depth; receivers at true source depths 5.0043, 15.0057, 25.0063, 40.0071, 60.0047 km
  (off every 0.01 km layer interface: rule P-DF3) and distances 25, 60, 150, 300, 450, 600, 720 km (to cover the
  stage-a range, 190-706 km).
- References:
  - `seismo forward reference --interp linear --layer-dz 0.01 --flatten` (exact layered), true depths below sea level,
    receiver at the sensor depth (negative), both variants;
  - obspy TauP (spherical Earth), `mono` only, in a frame shifted so that the sensor is at depth 0 (mine and the exact
    reference recomputed in the same shifted frame).
- My code: laterally homogeneous section (dh 0.25, dz' 0.1 km, z' -5 to 80 km, the production bottom) in the
  flattened frame, v' = v R/(R - z).
- Pass: |median(mine - reference)| <= 0.005 s and max |mine - reference| <= 0.02 s, per phase and variant, and the
  same against TauP. Rows with no bracket are reported; more than 10 % missing fails V1.

## 7. V2: positive control at OZB.CN

- Run VF2b-C's own command, unchanged: `vfc_real.py --sta OZB.CN --picked-only` (OZB.CN's 39 picked tile events,
  P 34-35 and S 19 rows), split by event over processes.
- Pass: my medians within 0.01 s of VF2b-C's: P +0.0305 and S +0.0542 at the sensor, P +0.0715 and S +0.126 at equal
  depth (4 of 4). Row-by-row agreement is reported too (same code and inputs: expected to agree to about 1e-4 s).
- What it cannot show: it reruns the same code on the same field, events and grids, so it tests that this run's
  paths, imports and readers reproduce VF2b-C's numbers. It does not test the shooting code itself (V1 and VF2b-C's
  validation do), out-of-plane paths, the field (shared with the grids), or any other station.

## 8. Summaries and verdicts

- Per station, phase and position (sensor, equal depth): n, median, p95 of |offset|, min, max over the 8 event rows.
- **G6 verdict (primary: at the sensor)**: PASS if |median| <= 0.02 s (P) or 0.035 s (S); FAIL-late if the median is
  above +tol; FAIL-early if below -tol; NOT MEASURED if fewer than 5 of 8 rows exist. The verdict at equal depth is
  reported the same way (secondary). p95 against 0.05 s (P) and 0.0875 s (S) is descriptive.
- A FAIL stays a FAIL: this measurement does not turn the land grids' G6 failure into a limitation, and whether station
  terms absorb the offsets (D-B052) is the PI's decision.

## 9. Flatness with distance

- From the sensor profile: for each H >= 25 km, the median over the 4 depths (finite values only); range = max - min
  of these medians over H from 25 km to H_max.
- **Flat** if range <= the G6 median tolerance (P 0.02 s, S 0.035 s); NOT MEASURED with fewer than 5 H values.
- Also reported: the same from the equal-depth profile; the least-squares slope (s per 100 km, H >= 25); the tile-local
  range over H in {d - 20, d, d + 20}; the offset at H = 25-60 km (median of the H = 25, 40, 60 values) and at H = d.

## 10. Early offsets and 3-D paths

- The reference is a 2-D upper bound of the 3-D first arrival, so a late offset is a lower bound of the true lateness,
  and an early offset may be partly or wholly out-of-plane paths that the section misses.
- For each station-phase with a FAIL-early verdict: near = profile offset at H = 25-60 km (section 9), far = profile
  offset at H = d.
  - near <= -tol: "early within 60 km" (the early sign is in place where out-of-plane paths matter least).
  - near > -tol: "early grows with distance" (not separated from 3-D paths or from the wide-grid continuation).
  - Bound: at most max(0, near - far) s of the early offset at the tile is growth beyond 60 km that 3-D paths could
    explain; the near part is not tested for 3-D paths here.

## 11. Cost and projection

- CPU (user + sys) of every process from `resource.getrusage`, per station (events and profile separately), and for V1,
  V2, V4.
- Per-station cost model: least squares of CPU per station against d over the 11 stations of the standard protocol;
  projection for the other 76 of 86 (the brief's count) and for 75 (OZB.CN done): the larger of the model and the
  mean x n. 86-station projection = stage a total + projection for 76.
- If the 86-station projection is above 45 core-h, the NOTES say so in its first section.

## 12. Prediction (plan card EL-212), scored as written

- P1: the positive control reproduces VF2b-C within 0.01 s (V2 pass, 4 of 4).
- P2: mixed signs: among the 11 stations' P medians at the sensor with |median| > 0.005 s, at least 1 positive and at
  least 1 negative.
- P3: the 11 P medians at the sensor lie within -0.13 to +0.13 s (all 11).
- P4: flat beyond 25 km (section 9) at more than half of the stations measured, for P and for S (met: both; partly:
  one).
- P5: P FAILs the 0.02 s median at the sensor at 30-70 % of the 11 stations.
- Scored on the 11 stations (primary); the 8 stations new in stage a are reported beside it (descriptive). The 3
  stations VF2b-C measured are known failures, so the 11 lean toward failing.

## 13. What the results can and cannot support (stated before the scores)

- Can: per-station offsets of the production grids against a 2-D reference in the production field, with their sign
  where late, their upper bound of size where early, flatness along one line, the placement error, and the cost.
- Cannot: the 3-D size of early offsets; anything about the v0.5.2 model (the field is shared); stations not run;
  depth effects (step 1 bounds those); whether terms may absorb the offsets (PI, D-B052).

## 14. Deviations log

Any change after this file is committed is appended here with its time (from `date`) and reason, labelled deviation or
post hoc. Registered sections are not edited.

- DEV-001 (deviation, 2026-12-10 15:19 PST, before any station or profile run): the profile H list also includes
  H = d + 20 km, so that section 9's tile-local set {d - 20, d, d + 20} exists for stations with d < 280 km (for
  d >= 280 km it equals H_max). Code: q9a2_common.profile_H.
- NOTE-001 (2026-12-10 15:19 PST): the header line "Written 15:15-15:25 PST" is the planned window; the file was
  written 15:15-15:16 PST and committed as d42b9931 at 15:16:13 PST (from `date`).
- NOTE-002 (2026-12-10 15:31 PST): order. The V2 compute (VF2b-C's vfc_real.py at OZB.CN, 4 processes) was launched
  at about 15:20:30 PST while V1 was still running; V1 finished at 15:25:10 PST with verdict fail. No V2 row was read
  before V1's verdict.
- DEV-002 (deviation, post hoc, 2026-12-10 15:31 PST): V1 failed (section 6 rule: lvz column, P and S, max |diff| up
  to 11.97 s P and 15.85 s S at 600-720 km, 5 P and 2 S rows without a bracket). By section 5 the stop rule applies:
  no station of section 2 is run or scored. Three post hoc items, labelled as such, change no registered verdict:
  (a) a tau-p integration of the same flattened column (q9a2_v1diag.py) to decide whether the exact reference or the
  shooting code is wrong at the failing rows; (b) an instrumented repeat of the shooting code's bracket step
  (q9a2_v1bracket.py) on the failing rows; (c) the V2 rows already computed are read as a harness reproduction of
  VF2b-C only (same code, same inputs); no OZB.CN offset or G6 verdict is taken from them.
