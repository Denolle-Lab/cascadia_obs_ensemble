# Pre-registration: Q9 option A step 1, depth bound of the land-station grid offsets (tile t10_45)

DRAFT/TEST RUN: the region config `regions/cascadia.yaml` has `signed_off: null`. This is a diagnosis, not a product:
nothing here is a catalog, nothing is accepted or registered (A5). PRIVATE: the picks, associations and every location
come from I. McBrearty's unpublished v6.3; files that hold picks or locations carry `_PRIVATE` and stay on /wd4.

This file is registered when it is committed to git before the first relocation pass of the arms below. Sections 1 to 10
are not edited after that commit; changes go to section 11 as dated deviations. It holds no number derived from the
v6.3 locations except event counts, and the sign-test result (section 2), which ran before this file as the brief allows.

- Decision: D-B176 (PI 2026-12-10 14:14, Q9 option A), ledger EL-204. Plan card `plans/Q9A1_depth_bound.yaml`, ledger
  EL-206 (go-with-notes; experiment_key catalog-validate/land-station-grids/startup-offset-depth-bound, first run).
- Drafted at: 2026-12-10 14:34 PST (from `date`). Relocation agent.
- Run folder: R = /wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/Q9/step1 (light notes and
  aggregate tables). Scratch: /wd4/mdenolle_depthfix/Q9/step1 (all locations). Paths: R/config.json.
- Code: workflow/13_depth_fix/q9_land_offsets (q9_common.py, q9_sign.py, q9_run.py, q9_read.py), committed after the run;
  no data path in it.

## 1. Question

How much do constant per-station travel-time offsets of the measured size at the land stations move the NLLoc ML depths
of the 163 tile t10_45 events, without station terms (it0) and with static terms (it1 of the halo term chain), against
the search floor? Measured offsets (production grid minus truth at the sensor, positive = grid late; VF2b-B EL-190,
VF2b-C EL-196): OZB.CN P +0.031 to +0.041 s, S +0.054 to +0.077 s; GDR.CN P -0.093 s, S -0.060 s; B928.PB P -0.062 s,
S -0.110 s. Flat with distance beyond about 25 km (likely Grid2Time start-up error, one verifier).

Decision it informs: whether D-B052 (static terms absorb the residual per-station shift) is safe for static-term
locations, and what term-free locations (it0, stage 2 arms) carry. It does not reopen G6: the land grids keep failing
G6 at 240-315 km whatever this finds (rule A5, AP-08); D-B052 stays the PI's.

## 2. How the offsets enter (sign test done before this file)

- Offsets enter only as NonLinLoc station delays `LOCDELAY <label> <phase> 1 <delay>`. Picks are never edited.
- Source (NonLinLoc at reloc_v5/src/NonLinLoc/src, binary md5 784273841910f10a66a46b37cc6ce35d):
  NLLocLib.c ApplyTimeDelays (called per arrival in GetObservations after HomogDateTime) does
  `arrival->obs_time -= arrival->delay`; StdDateTime computes residual = obs_time - OT - TTpred. So residual =
  obs - OT - TTpred - delay: a delay d makes the effective prediction later by d. The hyp Tcorr column holds d; the
  printed arrival time is the pick (obs_time + delay).
- Convention: the arms describe the grid offset c (positive = grid late). The delay that corrects it is d = -c
  (the effective prediction becomes c earlier). Every arm applies d = -c, rounded to 0.1 ms.
- One-station test (q9_sign.py, 2026-12-10 14:33 PST, R/sign_test.json): the tile event with the most arrivals among
  those with an OZB.CN P pick (62 arrivals), 200,000 nodes, OZB.CN P delay -0.100 s and +0.100 s against none.
  Tcorr in the hyp = the delay; OZB.CN P residual change +0.0972 s and -0.0975 s (the largest change of the 62
  arrivals; other arrivals at most 0.034 s); Res = obs - OT - TTpred - Tcorr to 0.0001 s; pick time unchanged.
  Verdict PASS: the source reading holds.
- Loc2ssst.c get_ssst_value sums `residual + delay` (it adds Tcorr back). See section 4 for what this changes.

## 3. Arms and station classes

- Tile picks: 163 events, 2223 arrivals at 136 stations (C0 it0 events.obs, md5 04a5ba45e793566af8c63ee6b4daaa11 =
  production plan obs).
- **Land rule:** a station is land if its inventory sensor elevation is >= 0 m (the inventory stage 1b reads,
  station_leg/sl_common.inventory). Applied before this file: 86 of 136 tile stations are land. Note for the lead: the
  "83 land" count of stage 1b (cost table) excludes the 11 stations stage 1b measured (OZB.CN is land) and uses the
  v0.5.2 model-domain rule, which files B012.PB and TOFB.C8 (sensor elevation +13 m) as seafloor; 83 + OZB.CN +
  B012.PB + TOFB.C8 = 86. The station list per rule is written to R/tables/land_stations.csv.
- Delays apply to every arrival at a delayed station-phase, for every event (tile and halo) and in every NLLoc pass.
  Seafloor stations and land stations without tile picks get no delay.

| arm | offsets c (positive = grid late) |
|---|---|
| base | none |
| M3 | OZB.CN P +0.036, S +0.0655 (midpoints); GDR.CN P -0.093, S -0.060; B928.PB P -0.062, S -0.110 s |
| R1..R5 | one u ~ Uniform[-1, 1] per land station: P 0.1 u s, S 0.15 u s (same sign for P and S, as at 3 of 3 measured stations) |
| N (null) | one u per land station: P 0.002 u s, S 0.002 u s |

- Draws: `numpy.random.default_rng(seed).uniform(-1, 1, 86)`, stations sorted by label (Python sort), seeds N 91000,
  R1 91001, R2 91002, R3 91003, R4 91004, R5 91005. Delay tables: R/tables/delays_<arm>.csv.

## 4. Passes and the term chain

- **it0 (no terms), every arm:** the 163 tile events, the C0 it0 control (md5 64a7ca44a7c9ed9e315ca34a6f6ce87b) with only
  LOCSEARCH set to `OCT 6 6 9 0.02 200000 2000 0 1` (P-DF16), LOCFILES paths and the LOCDELAY lines changed; production
  v0.5.2 base grids through links (read only); events split into chunks (the ML point does not depend on chunking, VOCT).
- **it1 (static terms), the arms of the chain set below:** the halo term chain as stage 2 builds it (C0_Thalo, which
  reproduces v6.3 it1 and it2): production functions lss_tile_setup, run_pool and lss_tile_check of b4_v6_reloc (Loc2ssst
  CharDist 9999 km, production LSPHSTAT and weight floor, D-B128 path scaling, negative-node check), inputs = the arm's
  tile it0 hyps (200,000 nodes) plus the 34 halo tiles of production g0/t10_45/setup.json (854 events). The tile-only
  term refit is not used (EL-157: 27 of 162 events move > 10 km).
  - Halo events: base links the production v6.3 it0 hyps (as C0_Thalo). Every other chain arm relocates the 854 halo
    events with its delays, at the production search (40,000 nodes) with each halo tile's production it0 control; only
    LOCFILES output paths and LOCDELAY lines change.
  - Delays in the chain: the offset is a property of the grid, so it is present in every pass, and the static term must be
    measured on residuals that contain it. Loc2ssst adds the hyp Tcorr back to each residual (section 2), which would
    fold d into the term and then path-scale it (D-B128: C x min(1, T_in/P)), so near-station nodes would lose part of
    d. Therefore the Loc2ssst input copies (lsin, and lsin_tt made from them by the production tt_copy) carry Tcorr = 0,
    and it1 applies the LOCDELAY lines again for every delayed station-phase. For base this is a no-op: 0 of 2,503,381
    production v6.3 it0 arrivals carry a non-zero Tcorr, so base runs the production chain unchanged.
  - it1: the 163 tile events at 200,000 nodes with the g0 grids (corrected and kept-previous links) and LOCDELAY.
  - Only static terms (g0, it1) are run. The SSST pass (g1, CharDist 16 km, it2) is not.
- **Cheaper term design (cap).** At measured rates (VOCT: 696.8 CPU-s per 200,000-node pass of the tile; 0.62 CPU-s per
  event at 40,000 nodes, so about 530 CPU-s for the halo; Loc2ssst g0 about 1.3 min wall at 2 processes) the full design,
  8 it0 passes and 8 chains, costs about 4.5 core-h, over the 3.5 core-h cap. Declared design:
  - core set: it0 for all 8 arms (base, M3, N, R1-R5); chains for base, N, M3 and R1 (about 3.0 core-h with the sign test
    and the halo check);
  - then the R2 chain, if the projection (core-h measured so far plus the R2 chain at the measured chain rate) is
    <= 3.5 core-h; then R3, R4, R5 chains under the same rule, in that order.
  - What it cannot show: the with-terms change for the draws without a chain (at least R3-R5); the draw-to-draw spread
    with terms comes from one or two draws; the static-term verdict rests on M3 and those draws.

## 5. Gates (blocking, in this order; a failed gate stops the reading it guards and is reported, never relabelled)

- Q0 delay sign: PASS (section 2).
- Q1 baseline reproduction: base it0 equals VOCT real_oct200k for 163 of 163 events (status; x, y, z of the ML point
  within 1e-4 km). Else stop everything.
- Q2 delays applied: in every pass, every arrival at a delayed station-phase carries Tcorr equal to the declared delay
  (within 0.00005 s) and every other arrival carries 0. Else stop.
- Q3 arrivals: in every pass the production accounting (a2_run_nlloc.account) reports 0 problems; tile passes read
  2223 of 2223 given arrivals. Else stop that arm.
- Q4 halo runner: without delays, it reproduces production v6.3 it0 of the 2 halo tiles with the most events (status,
  x, y, z, origin time of every event). Else the chain part stops; it0 results stand.
- Q5 chain: lss_tile_check passes (0 error lines, 0 negative nodes); the Tcorr zeroing changes 0 lines for base.
- Q6 cost: measured after the first pass (base and M3 it0). If the projected core set exceeds 3.5 core-h, stop and report.
  Before each optional chain, the section 4 rule.
- Q7 bounds: per pass, count LOCATED events at or above the NLLoc floor (n1a_common.floor_height_km < 0) and at or above
  the merged seafloor. A count above base's is a stop for that arm's reading: trace it, never clamp.
- Resources: at most 16 processes at nice 15; a process starts only while MemAvailable >= 43 GiB (40 GiB floor).

## 6. Reading rule (fixed before the first pass)

- Depth: the ML hypocentre (HYPOCENTER line), NLLoc frame (flattened km); never ExpectZ (EL-193). Epicentre: x, y of
  the same line (Lambert km).
- For each arm X and term state T (it0, it1), against base with the same T, on events LOCATED in both: n; signed median
  dz = z_X - z_base; median |dz|; p95 |dz| (numpy linear percentile); max |dz|; k/n with |dz| > 0.5 km and > 1 km;
  epicentre change dh: median, p95, max. Status changes (LOCATED, REJECTED, no row) are counted as k of 163.
- Floor: the same statistics for N with the same T.
- Tests against the floor, paired by event on events LOCATED in base, X and N with the same T:
  - exact McNemar, one-sided, on |dz| > 0.5 km: b = events beyond 0.5 km in X but not in N, c = the reverse;
    p = P(Binomial(b + c, 0.5) >= b);
  - paired event bootstrap (2000 resamples of events, seed 20261210) of Delta = p95|dz_X| - p95|dz_N|; 95 % percentile
    interval. The tile is one 25 km block, so this interval is optimistic.
- Verdict words per (X, T):
  - **ABOVE FLOOR**: McNemar p < 0.05, or the Delta interval's lower end > 0;
  - **WITHIN FLOOR**: not ABOVE, the Delta interval's upper end <= 0.3 km, and k05(X) - k05(N) <= 3;
  - **NOT RESOLVED**: otherwise.
- Static terms (D-B052 for static-term locations, this tile, constant offsets of the measured size):
  - "static terms bring the change within the null floor" if every delay arm with a chain (M3 and the R arms with a
    chain) is WITHIN FLOOR at it1;
  - "static terms do not bring the change within the null floor; D-B052 is not safe for static-term locations here" if
    any of them is ABOVE FLOOR at it1;
  - "not decided" otherwise.
  - Also reported: p95|dz| at it1 divided by p95|dz| at it0 per chain arm (descriptive).
- Term-free locations (it0):
  - "term-free locations carry a depth change above the search floor" if 3 or more of the 5 R arms are ABOVE FLOOR at it0;
    the size is the range of p95|dz| over R1-R5;
  - "term-free locations stay within the search floor" if 5 of 5 R arms are WITHIN FLOOR;
  - "not decided" otherwise. M3 gets its own verdict word.
- Readability note (stage 2 R5): per-event changes below about 1 km are below the production-grid readability for
  absolute depth. Here arms are compared on the same grids, so N is the reference; values under 1 km are listed with
  this note.

## 7. Prediction (plan card) and its scoring

- P1: M3 without terms, p95|dz| < 0.3 km. MET or NOT MET.
- P2a: R1-R5 without terms, p95|dz| between 0.5 and 2 km. MET if 5 of 5; PARTLY if 3 or 4 of 5; NOT MET if 2 or fewer.
- P2b: no common sign across draws. NOT MET if all 5 signed medians share one sign and each draw's sign test (events with
  |dz| > 0.05 km, two-sided exact binomial) has p < 0.05; else MET.
- P3: with static terms, M3 and the R arms with a chain are WITHIN FLOOR. MET if all are; NOT MET if any is ABOVE FLOOR;
  NOT RESOLVED otherwise.

## 8. Cannot show (whatever the result)

- The real offsets at the 86 land stations (step 2 measures them).
- SSST (it2) or v6.3 final locations; tiles other than t10_45.
- Offsets that change with distance or azimuth (GDR.CN grows to 150 km): only constants are injected.
- Any absolute depth: every arm shares the production grids, which fail G6 at the OBS (F1, EL-123); the jackknife and swap
  tests failed in stage 2.
- P and S offsets of opposite sign at one station (same sign by rule).

## 9. Outputs and privacy

- /wd4/mdenolle_depthfix/Q9/step1/arms/<arm>/{plan, base, it0, halo, g0, it1}: NLLoc and Loc2ssst runs; per-event
  tables `*_PRIVATE.csv` there only.
- R: config.json, RULES_q9a1.md, sign_test.json, tables/ (aggregate per arm, delays, land stations), verdicts.json,
  cost.json, manifest.json, NOTES_q9a1.md. No per-event row outside /wd4.
- Git: this file, then the code after the run. No data, no picks, no locations.

## 10. Registered outputs (machine-readable)

```yaml registered
study: "20261208-depth-fix/Q9-step1"
question: "How much do constant land-station grid offsets of the measured size move the NLLoc ML depths of the 163 tile t10_45 events, without and with static terms, against the search floor?"
registered_at: "2026-12-10T14:35:37-08:00"
registered_outputs:
  - path: sign_test.json
    statistic: section 2 (Q0)
  - path: checks/gates.json
    statistic: section 5 (Q1-Q7)
  - path: tables/arm_summary.csv
    statistic: section 6 per-arm statistics and floor tests
  - path: verdicts.json
    statistic: section 6 verdict words and section 7 prediction score
  - path: cost.json
    statistic: section 5 (Q6)
  - tables/land_stations.csv
  - tables/delays_*.csv
```

## 11. Deviations log

```yaml deviations
deviations:
  - id: DEV-001
    date: "2026-12-10 14:35 PST"
    kind: deviation
    change: "No independent reviews before the registering commit (preregister skill step 5) and no synthetic power study of the verdict words: this agent has no reviewer to call, and a power study would cost passes the cap does not hold. All three verdict words are reachable by construction (ABOVE: a resolved test; WITHIN: an unresolved test with a small interval; NOT RESOLVED: neither)."
    reason: "no reviewer in this session; 3.5 core-h cap"
    affects: [all]
  - id: DEV-002
    date: "2026-12-10 14:53 PST"
    kind: post-hoc
    change: "Added a descriptive table of how many R draws move each event by more than 1 km (tables/posthoc_movers_by_draw_count.csv), after the term-free reading showed heavy tails. No verdict uses it."
    reason: "to see whether the same events move in every draw"
    affects: [section 6 description only]
  - id: DEV-003
    date: "2026-12-10 14:54 PST"
    kind: post-hoc
    change: "Added the absorbed fraction f = (C_base - C_arm) / d of each delayed station-phase's static term (corr_mean of Loc2ssst's constant correction grid) and the term change at undelayed station-phases (tables/posthoc_term_absorption.csv). No verdict uses it."
    reason: "to separate 'the term does not take up the delay' from 'the chain itself is unstable'"
    affects: [section 6 description only]
  - id: DEV-004
    date: "2026-12-10 14:54 PST"
    kind: post-hoc
    change: "Added the 2x2 count of events moving more than 1 km at it0 and at it1 per chain arm (tables/posthoc_movers_it0_vs_it1.csv). No verdict uses it."
    reason: "to see whether static terms move the same events back or other events"
    affects: [section 6 description only]
  - id: NOTE-001
    date: "2026-12-10 14:52 PST"
    kind: note
    change: "Section 4 cost rule applied: R2 chain run (projection 3.00 core-h at 14:46); R3 chain run (used 2.393 + in-flight 0.534 + R3 0.324 = 3.25 core-h at 14:52); R4 and R5 chains not run (3.57 core-h > 3.5)."
    reason: "registered rule, recorded for the reader"
    affects: [section 4]
post_hoc_outputs:
  - tables/posthoc_movers_by_draw_count.csv
  - tables/posthoc_term_absorption.csv
  - tables/posthoc_movers_it0_vs_it1.csv
  - tables/term_effect_it1_minus_it0.csv
```
