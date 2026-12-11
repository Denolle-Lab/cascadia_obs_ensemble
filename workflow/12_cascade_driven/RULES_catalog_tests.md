# Catalog tests of cascade against driven (stage S1, D-B123): pre-registration

This file fixes every choice of the S1 catalog tests before any T1-T4 statistic is computed on real data (catalog
v6.2, or v6.1). Draft written 2026-12-05 from 11:41 PST, revised after three reviews from 12:05 PST (times from
`date`); the commit time is in the commit message. Later changes go to section 17 with time, reason and effect.
Changes made after real data are touched are labelled post hoc.

Branch science/cascade-driven, worktree /home/mdenolle/wt_cascade. Code: workflow/12_cascade_driven/s1_*.py, runner
workflow/12_cascade_driven/run_s1.sh. Small tables: data/paper_plan/cascade_driven/s1/. Large outputs:
/wd1/mdenolle_data/paper_plan/cascade_driven/s1/. Proposed decisions D-B140-D-B149 (section 16) wait for the PI.

## 0. Status log (time order, PST, from `date`)
- 2026-12-05 11:03 first session start; stalled on a tool that waited for approval. 11:29 restart.
- 11:29-11:41 read D-B115-D-B125, PLAN.md, the Q1 pre-registration, the Gorda and Blanco gate rules.
- 11:31-11:38 counts-only inventory (s1_inventory.py; tables in data/paper_plan/cascade_driven/s1/inventory/).
- 11:41 first draft. 11:45-12:05 three reviews by fresh agents given the draft only: circularity and prior
  knowledge; seismology of swarms and transforms; point-process statistics.
- 11:50-12:20 pilots on synthetic catalogs only (no real data): the first T1 (a forced fraction from a smoothed
  background) had no power: forced catalogs gave the same or smaller values than unforced ones (one reviewer found
  the same independently). It was replaced by the rate-excess scan of section 5, which in the pilot rejected none of
  15 unforced or swarm-cascade catalogs and all 11 forced ones (forcing 5-20 %, p at the floor of the pilot's 60
  simulations). The pilot also showed that a null fitted to a forced catalog gives T4 the wrong sign (the fit lowers
  alpha and makes swarm-like null sequences); this led to the calm fit of section 4.3.
- 12:20-12:30 station epochs and recording gaps from ocean-bottom station-days (s1_epochs.py) and the revised
  planning table (s1_planning.py), counts only.
- 12:26 test code committed (0804c68a) and the synthetic study started from it (section 12).
- 12:34 this file committed (04bfadd0).
- 12:37-13:05 the first 152 study replicates showed T2-T4 rejecting pure-cascade catalogs far above 5 %. The study was
  stopped and diagnosed on synthetic catalogs only: two errors in the null catalogs and one variance assumption
  (amendment A1, section 17). The study is rerun with the corrected code.
- 13:10-19:41 study rerun with the A1 code (8,800 replicates). 13:11-14:08 runner dry run on a fake catalog; fixed:
  each control runs its own calibration check (7f499082; the PI accepted the compute time, D-B127, 14:40).
- 14:31-14:55 interim look at 1,809-2,076 replicates; fixed: planning sizes per test in the test's own unit
  (28f38047), calibration only at the segment's own size and the same calibration code in runner and group table
  (520ca6c5, 81b16f3a).
- 20:07 s1_power.py on the full study; 20:08 amendment A2 (section 17).
- 2026-12-07 (branch analysis/v4b-downstream): code fix CF1, segment event ids in time order (section 17; found
  before any real-data run).
- 2026-12-07 19:26-19:47: code fix CF2, T3 and T4 out of the decision table in s1_decide.py as A2 states; A2 group
  operating characteristics recomputed (section 17; found before any real-data run).
- 2026-12-07 18:03-18:42 (study 20261207-v4b-downstream): amendment A3 drafted (catalog v4B as an exploratory run,
  section 17) with additions to section 15; three reviews 18:43-19:19; revised 19:30-20:08 after the
  reviews (FIXLIST.md Part 1). v4B-derived numbers are kept in the private A3_numbers.md.
- 2026-12-07 22:53-23:05 (study 20261207-v4b-downstream, ledger plan EL-032): code fix CF3, the PI's go as one
  explicit line, option D restricted to AX and MSH, option E refused, the run label on the log lines too (section 17;
  found before any real-data run); two dated lines in section 15 close the characterization item (review C9).
- 2026-12-08 06:30-06:33 (study 20261207-v4b-downstream, ledger plan EL-055; the PI's answer of 06:22 PST): code fix
  CF4, exact magnitude bins and K1_mc_plus as section 11 writes it (section 17; found before any real-data run).
- 2026-12-08 06:36 onward (same plan): code fix CF5, one task pool across settings, progress markers and atomic JSON
  writes (section 17; found before any real-data run).
- 2026-12-08 07:42 onward (same plan; review of CF4, ledger EL-058): code fix CF4b, corrections of the CF4 text and a
  preflight that refuses segments without the v2 axes (section 17; found before any real-data run).
- 2026-12-08 10:41 PST (the PI's answer to question Q6, ledger EL-059 and EL-069; decision log D-B169): amendment K1,
  option (b): K1_mc_plus adds 0.3 to Mc_s in the segment run as well (section 11 and section 17; before any real-data
  run).
- 2026-12-08 06:52 PST onward (study 20261207-v4b-downstream, ledger plan EL-056): amendment A4 drafted (v4B places
  with v6.1 magnitudes, the PI's answer of 06:22 PST; section 17) with lines in section 15, for three reviews before
  its commit. v4B-derived numbers are kept in the private A4_numbers.md.
- 2026-12-08 08:09-08:39: three reviews of A4 (ledger EL-065, EL-067, EL-068), each READY AFTER FIXES. 11:00-12:37
  PST: A4 revised by the study lead's fix list (FIXLIST_A4.md step 1): K3_ml_only counted under v6.1 M, K3_obs_hi on
  the v6.1 basis, the Axial readings beside 9.4, the seed-repeat rule, the reachable levels, the label, the later-entry
  and v6.1-release checks, the 3.2 report beside the T1 windows for each run, and the completed section 15. 11:11 PST:
  the PI adopted P-4 (Q7 option B, D-B170, ledger EL-072); amendment A5 follows A4.
- 2026-12-08 10:52-13:05 PST (CF5 review EL-066; ledger plan EL-070, outcome EL-075, EL-077): code fix CF6, run
  control for a long detached run (sessions, lock, stop, resume condition, failures logged at once, fsync and
  quarantine, INCOMPLETE flag, memory hold; section 17; before any real-data run; no value changes).
- 2026-12-08 13:30-13:35 PST (re-check of A4 and CF6, ledger EL-079, READY AFTER FIXES; plan EL-056): A4 round 3.
  The seed-repeat check at the end of the run compares both runs (A4.6, N1); the AX label needs a raw p that crosses
  0.05 and two complete readings (A4.3, N2, N3); the excluded-day setting carries the CF6 INCOMPLETE flag (N3); a
  setting with no result rows stops with a labelled message (A4.9, N4); section 15 lines for 10:44-13:35 (N5).
- 2026-12-08 11:19 PST onward (study 20261207-v4b-downstream, ledger plan EL-073; the PI's answer to Q7, option B,
  ledger EL-072, decision log D-B170): P-4, the misfit scenarios S4-S7 at N 200 and 2,000 (1,100 synthetic replicates,
  11:19:48-13:55:04 PST, 61.0 core-h, 0 errors; group operating characteristic 13:55:52-14:44:06 PST), then amendment
  A5 (section 17): the calibrated list, the group operating characteristic and the reachable verdict levels for a run
  with v6.1 magnitudes on v4B places; fresh point-process review 14:54-15:10 (EL-084) and its fix round 15:13-15:46
  (refusals, labels and report columns in the runner; no p or call changes); re-check 15:50-16:05 (EL-087, READY)
  and its fixes 16:04-16:17 (a test fixture and two text items). Before any v4B T1-T4 statistic.
- 2026-12-11 06:02 PST onward (PI decision D-B177, P-18 (a); ledger plan EL-242): code fix CF7, the K3 conversion
  variants by recording class as 3.5 and 11 say (section 17). For the next S1 design; the v4B run started at 1abc08ac
  keeps its code.

## 1. Question and hypotheses in testable form

Question (D-B121): are earthquake sequences at the cold boundaries explained by earthquakes triggering earthquakes
(cascade), and those at the hot boundaries by a process outside the earthquakes (fluid pressure, aseismic slip, dikes)
that changes the rate at which earthquakes start (driven)?

Groups (D-B115, fixed): hot = AX, JR, EN, EXR, GR, BL, SOV, MSH; cold = GP, MFZ, MTJ, GS. Within the hot group, two
segments are magmatic systems with known forcing and do not count as evidence (D-B147, proposed):
- AX (Axial Seamount; the window holds the 2015 inflation, eruption and dike intrusion) is the known-answer check of
  T1: T1 must call AX DRIVEN, or T1 is declared insensitive (section 9.4).
- MSH (Mount St Helens) is reported, not evidence, and is not a check (no eruption in the window).
- Hot evidence = BL, GR, JR, EN, EXR, SOV. On v6.1 only BL and GR have enough events (section 3.4), so the hot-group
  evidence is two segments, a Blanco transform and the Gorda Ridge.
- EXP and JP (young plate interiors, in neither group) are run as a declared out-of-group check (section 9.5).

Each test compares a catalog statistic with what the segment's own cascade model (temporal ETAS, background rate
constant within each station epoch, section 4) produces when it is simulated and processed by the same code.
"Excess" means the observed value lies in the tail of the cascade simulations in the direction predicted for driving.

- H-driven (hot evidence), testable form: in the hot evidence segments, (T1) windows of hours to two months hold more
  events than the cascade model predicts from the earlier events; (T2) more mainshocks have foreshocks than in the
  cascade simulations; (T3) sequences have a lower effective stress drop than cascade sequences of the same total
  moment; (T4) the largest event of a sequence comes later than in cascade sequences of the same size.
- H-cascade (cold group), testable form: in the cold segments none of these excesses is found, and the data exclude
  an excess of the reference size (5 % of events forced, section 9.1) for that test.
- The two hypotheses are tested separately; support for one does not imply support for the other. "Both modes in both
  groups" is a valid outcome (PLAN.md section 2) and is a row of the decision table.

H-ridge (dike against diffusion, migration speeds) is not tested here: it needs relative locations from S2.

## 2. What is already known and cannot confirm the hypotheses

These results motivated the hypotheses. Any S1 result that only restates them is not evidence.

- Q1 (D-B115, v6.1, boundaries v2): 18-29 % of above-Mc events are in swarms at AX, BL, GR, MSH and the other ridges;
  0.7-2.8 % at GP, MFZ, MTJ, GS. Holds under all Q1 controls; reclustered at uniform Mc 2.15, hot 23.5 % against cold
  1.5 % (medians). The thermal regression within boundary types was inconclusive. b per segment is descriptive only.
- Q1 also reported per segment: the magnitude-shuffle null (cold families more mainshock-dominated than random; AX, JR
  and MSH close to random; GR and BL in between), which foreshadows T4; the time-shuffle null (AX makes 14.7 % swarm
  events from event density alone); background share, aftershock productivity and swarm duration (AX median 0.03 day).
- The v6.x family types are built from the same quantities as T4 and T2. A family of 5 or more events is a swarm when
  two of three hold: Mmax - M2 < 0.5, at least 20 % of its events come before the largest, and the trigger tree is
  deep. So a raw hot-cold difference in the Bath difference, the timing of the largest event or the share of
  mainshocks with foreshocks restates Q1. T2 and T4 count only the excess over each segment's own cascade simulations;
  the raw differences are shown, labelled "restates Q1".
- v6.1 families: 1,003 mainshock-aftershock, 913 multiplets, 209 swarms (86 with >= 20 events). Migration resolvable
  in 151 families; migrating in 3 of 47 resolvable swarms. Relative locations are not double-difference.
- Known forcing in the hot group: the 2015 Axial eruption (18,961 of the 21,171 AX events of the event set are from
  2015; before it, rates reached thousands per day with about 6 times more events at low tide, Wilcock et al. 2016)
  and Mount St Helens. This is why AX and MSH are not evidence (section 1).
- Known large cascade-like sequences in the cold group: the 2014-03-10 Mw 6.8 Gorda plate sequence (the largest GP
  family, 1,290 events above the regional Mc) and the 2010-01-10 Mw 6.5 (GS, outside the window).
- Literature (DOIs in section 18):
  - McGuire et al. (2005): on East Pacific Rise transforms, foreshock rates about 100 times an ETAS calibrated on
    aftershocks (branching ratio near 0.1). Mainshocks Mw >= 5.4 from CMT isolated by 1 week and 100 km; events down
    to 2.8 units below the mainshock, 1 hour before and 5 hours after; foreshocks within about 1 hour and 15 km.
  - McGuire et al. (2012): a week-long foreshock swarm before the 2008 Mw 6 Gofar transform earthquake.
  - Roland & McGuire (2009): relocated swarms on transforms and in the Salton Trough; migration near 1 km per hour;
    effective stress drops of swarms 0.1-1 MPa against 2-10 MPa for mainshock-aftershock sequences. It is not an ETAS
    study; ETAS with a time-varying background as a transient detector is Llenos et al. (2009) and Llenos & McGuire
    (2011); scan statistics of that kind are Marsan et al. (2013).
  - Hainzl et al. (2013): ignoring transients in an ETAS fit overestimates K and underestimates alpha (in West Bohemia
    swarms alpha 0.3-0.6 rose to about 1.5 after masking transients and incompleteness).
  - Fischer & Hainzl (2017): effective stress drop of clusters; natural swarms and aftershock sequences 0.1-3 MPa,
    fracking sequences 0.08-1.8 kPa; lower values where aseismic deformation is present.
  - Zaliapin & Ben-Zion (2016): swarm-like clusters in hot lithosphere (ridges), burst-like in cold lithosphere.
- In this region: Kuna et al. (2019), with the 2012-2013 Blanco OBS data used here, found mantle creep episodes that
  trigger swarms and swarms before large Blanco earthquakes; Journeau et al. (2026) and Lange et al. (2026) used the
  same deployment; Materna et al. (2018) found the eastern Mendocino fault zone creeping at about 65 % of the plate
  rate, so a cold segment has known aseismic slip; Liu, Liu & Tan (EGU26-3364) report few foreshocks before large
  Mendocino transform earthquakes; the Blanco gate (D-B118) found the creeping Gorda Depression and eastern MFZ
  swarm-poor. A BL excess and an MFZ deficit would repeat published results; the new part is the same tests on every
  boundary type of one plate in one catalog.
- S1 is not an out-of-sample test: v6.2 relocates the same picks that produced the Q1 split, and the D-B115 groups were
  written after the Q1 swarm table was seen.

## 3. Data

### 3.1 Catalogs
- Primary: catalog v6.2 (S0, D-B122), used only after it passes its acceptance (gate G0) and is registered with an md5.
- Sensitivity (mandatory control K7): v6.1, /wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv, md5
  1cd909b59cb8493bc823ad60a07fbcde.
- The runner records the md5 of the catalog it reads and refuses a path whose md5 differs from the one passed.

### 3.2 Event set E0
Rows with loc_source not "none", event_flag empty (removes ComCat explosions, quarry blasts, other events and the Mount
St Helens analog test signal, D-B108), tier A, B or C, not in the waveform-review set P1 (review_problems contains
"P1"), and M finite. If v6.2 fills review_not_earthquake, rows with True are removed.

On v6.1: 135,317 located events pass the flags; 108,707 of them have a magnitude and form E0. The share with a
magnitude is lower in bursts (AX 53 %, GR 72 %, BL 81 % over all years). Events without a magnitude are not used
(control K16 adds them as triggers at Mc), and the daily share without magnitude is reported next to every T1 window.

### 3.3 Segments, windows, station epochs and recording gaps
- Segment of each event: pb_common.assign_segments (plate boundaries v2, D-B117), recomputed from the hypocentres of
  the catalog being tested.
- Window W_s: 2012-01-01 to 2015-09-01 (end exclusive) for every segment except AX; AX 2014-11-01 to 2017-01-01 (the
  cabled array). Control K9: 2011-10-01 to 2015-10-01; MSH, GS and MTJ 2010-01-01 to 2017-01-01.
- History: events of the segment above the run's Mc in the 365 days before W_s act as triggers only.
- Serving stations (s1_epochs.py, station operation only): ocean-bottom stations with data on a day (PickBlue
  station-days, status loaded) and land stations inside their FDSN epoch, within 100 km of an E0 epicentre of the
  segment in W_s.
- Recording gap: a day with fewer than half the window median of serving stations (segments with a median of at
  least 3). A gap is an excluded interval (section 4.1), extended after its end by its own length, at most 10 days
  (aftershocks of events missed in the gap). Excluded intervals are calendar intervals, applied identically to the
  real catalog and to every null and synthetic catalog.
- Station epoch: the station set changes when the Jaccard similarity of the ocean-bottom stations with data in the 15
  days before and the 15 days after a day falls below 0.5 (breaks within 60 days merged; breaks inside a gap dropped).
  An epoch with less than 30 days outside gaps merges into the next one. The background rate of the cascade model is
  constant within an epoch (section 4.1), so a change of detection at a redeployment is not read as forcing.
- On v6.1 (s1_planning.py): BL, GR, GP and MFZ have no nearby ocean-bottom stations from January to August 2012 and
  from June to October 2013; these 384-404 days are excluded. AX has 8 short outages (38 days). MTJ, GS and the plate
  interior have no gaps. Epochs: BL 2, GR 2, GP 3, MFZ 3, MTJ 6, GS 5, AX 1.

### 3.4 Magnitude completeness, the uniform Mc and the two runs
- Mc estimator: maximum curvature + 0.2 (0.1-unit bins; the Q1 estimator), on the E0 magnitudes.
- Segment Mc, Mc_s: the largest Mc over the segment's station epochs (time outside gaps, epochs with >= 50 events);
  for segments with one epoch, over calendar years with >= 50 events.
- Order, no iteration: candidates are the evidence segments (hot evidence and cold) with >= N1_min = 200 E0 events at
  their own Mc_s inside W_s outside gaps; the uniform Mc_C is the largest Mc_s over the candidates; a segment is
  testable in the uniform run when it has >= 200 events at Mc_C. N1_min is a floor for an ETAS fit, not a power rule,
  and is not amended.
- Uniform run (Mc_C for every segment): no group contrast is confounded by completeness. Segment run (each segment at
  its own Mc_s). For each test the uniform run is primary when it has >= 2 testable segments in both the hot evidence
  and the cold group, in the test's own unit (events for T1, mainshocks for T2, scored sequences for T3 and T4);
  otherwise the segment run is primary for that test. The runner applies this rule mechanically to the v6.2 counts.
  When the segment run is primary for a test, SEPARATES (section 10) also needs the uniform run (control K1) to give
  the same sign of contrast. Both runs are always reported.
- Planning values on v6.1 (data/paper_plan/cascade_driven/s1/inventory/planning_table.csv; v6.2 values replace them):

  | seg | role | Mc_s | events >= Mc_s | events >= Mc_C = 2.15 | isolated mainshocks at Mc_s + 1.5 | at Mc_C + 1.5 |
  |---|---|---|---|---|---|---|
  | BL | hot evidence | 1.75 | 7,226 | 2,146 | 59 | 19 |
  | GR | hot evidence | 2.15 | 479 | 479 | 0 | 0 |
  | JR | hot evidence | 1.95 | 169 | 90 | 1 | 0 |
  | EN, EXR, SOV | hot evidence | - | < 60 | <= 36 | 0 | <= 1 |
  | GP | cold | 2.05 | 572 | 431 | 3 | 2 |
  | MFZ | cold | 1.95 | 652 | 356 | 11 | 6 |
  | MTJ | cold | 1.85 | 906 | 458 | 32 | 16 |
  | GS | cold | 1.45 | 1,815 | 255 | 40 | 8 |
  | AX | known | 0.45 | 3,738 | 274 | 11 | 0 |
  | MSH | known | 0.55 | 971 | 24 | 24 | 0 |
  | EXP | out-group | 2.25 | 219 | 277 | 0 | 0 |

  (events counted outside recording gaps; mainshocks with the T2 rule of section 6.) Consequences fixed now: T1 runs
  in the uniform run with hot evidence BL, GR and cold GP, MFZ, MTJ, GS. T2 has one testable hot evidence segment (BL)
  in either run, so T2 cannot support or falsify H-driven; the segment run is primary for T2 (cold MFZ, MTJ, GS
  testable), and the transform pair BL-MFZ is reported from it. Most AX events above Mc_C are from 2015, and most GP
  events above Mc_C from the 2014 Mw 6.8 sequence.

### 3.5 Magnitudes and seismic moment
- Magnitude used everywhere: the catalog M (converged ML; tensor Mw where the catalog substitutes it, M_type Mw or
  Mw_cal). Control K3 uses ML only.
- Moment: M0 = 10^(1.5 Mw + 9.1) N m. Mw from M (D-B146): Mw = M when M_type is Mw or Mw_cal; for ML, Mw = ML for
  ML >= M_t and Mw = M_t + s (ML - M_t) below, s = 2/3 and M_t = 3.0 (Deichmann 2017; Munafo et al. 2016). T3 and T4
  compare each segment with its own null catalogs, whose magnitudes are resampled from the segment, so the conversion
  enters both sides alike; control K3 uses s = 0.60 and 0.75 and M_t = 2.5 and 4.0 (separately for ocean-bottom and
  land segments, since the break depends on attenuation).
- Magnitude error: sigma_M = the median M_unc of the segment's target events (0.17-0.19 on v6.1), reported. No error
  is added to null catalogs (amendment A1): their magnitudes are resampled from the catalog, so they already carry
  it, and the cascade model was fitted to those magnitudes.

### 3.6 Location errors
- Location error per horizontal coordinate (1 sigma): sigma_loc = sqrt((h_max^2 + h_min^2) / 2) / 1.515, where h_max
  and h_min are the 68 % error-ellipse semi-axes (the repository convention of workflow/07_faults/v1_common.py).
  Medians at Mc_s on v6.1: AX 0.36, GP 0.52, GS 0.50, MTJ 0.58, MFZ 0.70, BL 0.92, GR 0.99, JR 2.53 km.
- Depths are not used by any test (offshore depths are the S0 problem).

### 3.7 Short-term incompleteness
After every event of magnitude Mm >= 4.5 (target or history), the catalog is taken as complete above
Mm - 4.5 - 0.75 log10(dt in days) (Helmstetter et al. 2006); the interval from just after the event until that level
falls to Mc is excluded (events inside act as triggers only). The large event itself stays a target (amendment A1).
This applies in the primary run, to the real catalog and to each null catalog from its own events. Control K12
removes it.

### 3.8 Triggering from outside the segment
A temporal model per segment reads events triggered from a neighbouring segment as forcing (for example, a BL sequence
began 35 hours after the GP Mw 6.8). Every T1 window and every T4 sequence starting within 7 days after a regional
M >= 6 or within 7 days after an M >= 5 less than 30 km outside the segment is flagged in the report; control K17
excludes those 7-day intervals.

## 4. Shared machinery (one code path for real, null and synthetic catalogs)

### 4.1 Temporal ETAS model and fit
- Conditional rate of events at or above Mc in one segment:
  lambda(t) = mu_e(t) + sum over earlier events i of K exp(alpha (M_i - Mc)) (t - t_i + c)^(-p), for t - t_i < 365 d,
  with mu_e constant within each station epoch e (section 3.3).
- Maximum likelihood over the target events in W_s (history and trigger-only events act as triggers), L-BFGS-B with
  an analytic gradient (C kernel), bounds alpha 0.2-3.0, c 1e-5-0.5 day, p 1.01-2.5, from 4 starting points (alpha 0.8,
  1.6, 2.3 with p 1.1; alpha 1.6 with p 1.3); the best likelihood wins. A fit at a bound or not converged keeps its
  values and is flagged; the share of such fits is reported for real and null catalogs. A branching ratio >= 0.95 is
  flagged.
- Excluded intervals (recording gaps, short-term incompleteness, controls): events inside act as triggers but are not
  targets, and the interval is left out of the time integral.

### 4.2 T1 null
Each null catalog is simulated from the segment's fit by the branching algorithm (background Poisson per epoch,
offspring with Poisson numbers and Omori times truncated at 365 days, magnitudes drawn with replacement from the
segment's target magnitudes, history kept fixed as triggers, no magnitude error added (amendment A1)), then
refitted and scanned by the same code (parametric bootstrap with refit). A null catalog that reaches
10 times the observed number of events is capped and counted; more than 5 % capped makes the segment UNDETERMINED.

### 4.3 T2-T4 null (calm fit)
- A null fitted to a forced catalog absorbs the forcing (Hainzl et al. 2013): alpha falls and the null makes swarm-like
  sequences, which hides a T4 or T2 excess. McGuire et al. (2005) calibrated their ETAS on aftershocks for the same
  reason. The T2-T4 null therefore uses the calm fit: the fit with the T1 windows whose likelihood ratio exceeds the
  95th percentile of the T1 null maximum set aside as excluded intervals. When no window exceeds it, the calm fit is
  the T1 fit. In the pilot, the calm fit brought alpha back from 1.1-1.6 to 1.7-2.0 in forced catalogs. The cost is a
  dependence of T2-T4 on T1, measured in the synthetic study (P(T1 and Tk), section 12.3). Control K13 uses the full
  fit.
- Parameter uncertainty: 50 catalogs simulated from the calm fit (with the same set-aside windows) are refitted, and
  the T2-T4 null catalogs cycle through those 50 parameter sets (through the T1 refits when no window is set aside).
- Null catalogs cover the whole window (the set-aside windows are not removed from them).
- Locations: background events take the epicentre of a target event drawn with weight equal to its background
  probability under the calm fit (no added error: those epicentres carry theirs). Offspring: parent position plus an
  isotropic offset with density proportional to (r^2 + D^2)^(-1.5), D = max(0.3 km, L/2), log10 L = -2.44 + 0.59 M
  (subsurface rupture length, Wells & Coppersmith 1994), then a location error N(0, sigma^2) per coordinate with sigma
  drawn from the segment's sigma_loc values. Control K14: D x 3, and exponent 2.5.
- Number of null catalogs: B2 = 999 (real data).

### 4.4 Sequences (T3, T4)
Nearest-neighbour clustering of Zaliapin & Ben-Zion (2013) on the target events at or above the run's Mc (s1_cluster.py):
for each event j, the earlier event i minimising eta_ij = t_ij r_ij^df 10^(-b M_i) (t in years, r epicentral in km
with a 0.5 km floor, df = 1.6, b = 1.0); the threshold log10 eta0 is where the two Gaussians of a two-component
mixture fit to log10 eta are equally weighted. The threshold of the observed catalog is applied to its null catalogs.
Links with eta < eta0 form clusters. A sequence has >= 5 events (T4) or >= 20 events (T3). The v6.x families and
labels are not used (control K6 uses the families as sequences).

### 4.5 p-values and Monte Carlo sizes
- DRIVEN calls use p = (1 + #{null >= observed}) / (B + 1). The standardised score z_s, Stouffer sums and contrasts use
  the mid-p, (#{null > obs} + 0.5 #{null = obs} + 0.5) / (B + 1), with z clipped at +-Phi^-1(1 - 0.5 / (B + 1)).
- T1 uses sequential Monte Carlo (Besag & Clifford 1991): simulation stops when 20 null values reach the observed one
  (p = 20 / b), otherwise it runs to B1 = 999 (floor 0.001, below the first Benjamini-Hochberg step of section 9.1).
  T2 uses B2 = 999 null catalogs. T3 and T4 score sequences against the pooled null sequences (sections 7, 8).
- Synthetic study: the same rules with B1 at most 100 and B2 = 200 (floors 0.0099 and 0.005).

### 4.6 Calibration check at the real fitted parameters (before any real p-value is written)
For each testable segment, 100 catalogs are simulated from its T1 fit (its own N, Mc, magnitudes, history, epochs and
excluded intervals) and run through T1-T4 with B1 = 99 and B2 = 99. If the share with p < 0.05 for a test exceeds
0.05 + 2 x 0.022 = 0.094, the segment's p-value for that test is replaced by its rank among the 100 simulated
p-values (calibrated p) and flagged.

### 4.7 Seeds
Base seed 2026120501. Stream seed = base + 100,000 x run index + 1,000 x segment index (order of section 1) + test
index. Synthetic study: base 2026120502, seed = base + 1,000 x replicate id + scenario index. Seeds are written to every
output table.

## 5. T1 rate-excess scan
- Per testable segment: fit the model of 4.1. For every target event j and every window length w in {1 hour, 6 hours,
  1, 3, 10, 30, 60 days}, the window [t_j, t_j + w) (excluded time removed) with at least 3 target events gets the
  log-likelihood ratio of "fitted model plus a constant extra rate inside the window" against the fitted model,
  maximised over the extra rate (on a grid of 0.1 to 30,000 times the mean background rate):
  LR = max over r of [sum over events i in the window of log(1 + r / lambda_i) - r w].
- Statistic: S = the largest LR over all windows (a scan statistic in the spirit of Marsan et al. 2013, in time only).
  It is large when events cluster in time without the earlier events that the cascade model needs to explain them.
- Null: section 4.2; p_s by sequential Monte Carlo (4.5). Upper tail.
- Reported, not decided on: the non-overlapping windows with LR above the 95th percentile of the null maximum (dates,
  length, events, excess events over the model), their total excess as a share of the segment's events, flags of
  section 3.8, the daily share of events without magnitude, the station epoch of each window, and the fitted
  parameters (alpha, branching ratio).

## 6. T2 foreshocks (transforms first)
- Order of reporting: BL and MFZ first (same boundary type, hot against cold), then the other testable segments.
- Mainshocks: target events with M >= Mc + 1.5 (the run's Mc) and no event of the segment (target or history) of
  larger or equal magnitude within 20 km in the 30 days before.
- Foreshock: an event of the segment at or above Mc, at least 10 seconds and at most T before the mainshock, within R
  km. Three windows (R, T): (15 km, 1 hour) after McGuire et al. (2005); (10 km, 2 days); (20 km, 7 days), which
  covers the week-long Gofar foreshock swarm (McGuire et al. 2012).
- Statistic per window: P_f = share of mainshocks with at least one foreshock. Primary: the smallest of the three
  per-window p-values; the null computes the same minimum for every null catalog (min-p), so the three windows cost
  no multiple-testing inflation. Secondary: N_f / N_a in the first window (foreshocks over aftershocks within 15 km and
  1 hour after), reported against its null mean.
- Null: B2 = 999 catalogs from the calm fit (4.3). A null catalog with fewer than max(3, half the observed number) of
  mainshocks is dropped and counted; more than 20 % dropped makes the segment UNDETERMINED for T2.
- Testable: >= 10 mainshocks. (Fixed with the counts of section 3.4 in view; GP has 3, MFZ 11.)

## 7. T3 effective stress drop of sequences
- Sequences of >= 20 events (4.4).
- Size: principal axes of the epicentral covariance; error-corrected along-strike standard deviation
  sigma_1^2 = s_1^2 - mean(sigma_loc^2), floored at (0.3 km)^2 / 12; length L = 2 sqrt(3) sigma_1 (the length of a
  uniform segment with that spread); area A = L x min(L, W_seis), with W_seis the seismogenic width of the segment fixed
  now: 3 km at AX, JR, EN, EXR, SOV; 6 km at GR; 8 km at BL; 15 km at MFZ; 20 km at GP, MTJ, GS; 10 km at MSH, EXP, JP.
  This handles vertical strike-slip faults, where epicentres show only the along-strike length. Radius r = sqrt(A/pi).
- Effective stress drop (Fischer & Hainzl 2017): dsigma_eff = (7/16) M0_tot / r^3, M0_tot the summed moment.
- Comparison: each observed sequence gets its mid-rank percentile u among the null sequences (pooled over the B2 null
  catalogs, same processing) in its bin of cumulative Mw (0.5-unit bins, widened to the two neighbouring bins when
  fewer than 20 null sequences); sequences with fewer than 20 null sequences are not scored.
  Statistic: T = mean (0.5 - u) over the scored sequences; z = T / sqrt(phi v0 / n), with v0 the variance of the
  pool's own percentiles and phi = max(1, variance of the same z computed for each null catalog with >= 2 scored
  sequences against the pool), because sequences of one catalog are not independent (amendment A1); p = 1 - Phi(z).
  Lower stress drop than cascades of the same moment = driven.
- Testable: >= 3 scored sequences.
- T3 can support H-driven only. It never enters H-cascade support, CASCADE-CONSISTENT or SEPARATES: with sequences of
  M 2-4 and errors of 0.5-1 km, a cascade-like result says little.
- Absolute dsigma_eff values (median per segment, and with the conversion range of 3.5) are reported, descriptive.

## 8. T4 magnitude-time structure
- Sequences of >= 5 events (4.4). Per sequence: size class (5-9, 10-19, 20-49, >= 50 events); tau = (t_largest -
  t_first) / (t_last - t_first), the normalised time of the largest event (earliest of ties; primary); f_M = moment
  before the largest / total moment (secondary, upper tail); Bath difference dM_B = largest minus second largest
  magnitude (secondary, lower tail).
- Comparison as in T3, with size classes in place of Mw bins: u = percentile of tau among null sequences of the same
  size class; T = mean (u - 0.5); z and p as in section 7. Later largest event than cascades = driven.
- Testable: >= 5 scored sequences.
- The raw hot-cold differences of tau, f_M and dM_B are shown, labelled "restates Q1".

## 9. Segment calls, group calls and checks

### 9.1 Segment call (per test, per testable segment, in the primary run of that test)
- DRIVEN: Benjamini-Hochberg q < 0.05 within the segment's family. Families: hot evidence (all its testable segments,
  T1-T4), cold (same), known (AX, MSH), out-group (EXP, JP). Separate families keep small cold p-values from loosening
  hot calls and the reverse.
- CASCADE-CONSISTENT (equivalence, not absence of evidence): p_s >= max(0.10, q95_ref), where q95_ref is the 95th
  percentile of the test's p-value in the synthetic replicates with 5 % of events forced (f_ref = 0.05), taking the
  largest q95 over scenarios S1-S3, at the synthetic size nearest below the segment's size in the test's unit, at the
  location-error level at or above the segment's median sigma_loc. So the segment is CASCADE-CONSISTENT only when the
  data exclude a 5 % forced fraction at the 5 % level. f_ref = 0.05 is about twice the cold swarm share of Q1; a
  reference of 20 % would restate Q1.
- UNDETERMINED: neither, or not testable, or a 4.2/6 dropping rule fired.

### 9.2 Group calls (per test, primary run)
- A group needs >= 2 testable segments for a call; otherwise the test is NOT TESTABLE for that group.
- H-driven supported by test T: at least half of the testable hot evidence segments are DRIVEN, and the Stouffer sum
  Z_hot = sum z_s / sqrt(n) has a one-sided p below the Holm threshold over the four tests (alpha 0.05).
- H-cascade supported by test T (T1, T2, T4; not T3): no testable cold segment has a raw p_s < 0.05, at least half are
  CASCADE-CONSISTENT, and Z_cold < 1.645. In the H-cascade support, the run with the K8 intervals removed (largest
  episode per segment, section 11) is co-primary: support must hold in both.

### 9.3 Contrast (per test, reported)
- Delta = mean z_s (hot evidence) - mean z_s (cold), with a Welch t interval, descriptive only (two or three units per
  group make any interval unreliable).
- Complete separation: the smallest hot evidence z_s exceeds the largest cold z_s (or the reverse). Reported.
- The exact permutation p of the group labels has a floor of 1 / C(n_hot + n_cold, n_hot) (1/15 for 2 against 4); it is
  reported, never used for a call.
- Leave-one-segment-out Z_hot and Z_cold are reported. Inference is conditional on these segments.

### 9.4 Known-answer check (T1)
AX in the segment run must be DRIVEN in T1 (within the known family). If not, T1 is INSENSITIVE: no "supported" verdict
can use T1, and the overall verdict is NEITHER (T1 INSENSITIVE). MSH is reported only.

### 9.5 Out-group check
EXP and JP (when testable) are run and reported per test. Wording rule (10.5): if EXP, a young hot plate interior, is
CASCADE-CONSISTENT in T1, the claim is worded by boundary type (ridges and transforms against the plate interior and
the triple junction), not by temperature.

## 10. Decision table and falsification

### 10.1 Per test (checked in this order)
| verdict | rule |
|---|---|
| NOT TESTABLE | fewer than 2 testable segments in either the hot evidence or the cold group (T3: in the hot evidence group) |
| REVERSED | at least half of the testable cold segments DRIVEN and at least half of the testable hot evidence segments CASCADE-CONSISTENT |
| SEPARATES | H-driven supported and H-cascade supported by this test (for a test whose primary is the segment run, the uniform run gives the same sign of Delta) |
| HOT DRIVEN ONLY | H-driven supported, H-cascade not |
| COLD CASCADE ONLY | H-cascade supported, H-driven not |
| MIXED | at least one DRIVEN segment in each group |
| NEITHER | otherwise |

T3 can give only NOT TESTABLE, HOT DRIVEN ONLY, MIXED or NEITHER. T2 is NOT TESTABLE for the hot side on v6.1 counts
(section 3.4); its cold side is still evaluated for H-cascade support and for blocking.

### 10.2 Overall (in this order)
1. NEITHER (T1 INSENSITIVE): the known-answer check failed.
2. CONFLICTING: one test SEPARATES and another is REVERSED.
3. REVERSED: at least one test REVERSED and none SEPARATES.
4. MIXED (both modes on both groups): at least two tests with a DRIVEN segment in each group. The paper reports the
   proportions; the title changes (PLAN.md section 2).
5. Otherwise each hypothesis gets one of three levels:
   - supported: by T1 and by at least one of T2-T4 (H-cascade: of T2, T4), and for H-cascade no cold segment is DRIVEN
     in any test;
   - supported by T1 only: supported by T1, and no other test is testable and powered for that group;
   - not supported.
   The verdict is the pair: SUPPORTS BOTH, SUPPORTS H-DRIVEN ONLY, SUPPORTS H-CASCADE ONLY, or NEITHER (with the label
   UNDERPOWERED when T1 is NOT TESTABLE or more than half of the calls of testable evidence segments are
   UNDETERMINED). A "T1 only" level is
   carried as such in the wording (10.5).
T1 is required for "supported" because it is the most direct test of a rate change from outside the earthquakes;
T2-T4 are consequences of forcing that cascades can also produce in part, and depend on T1 through the calm fit.

### 10.3 Falsification (on these data)
- H-driven falsified: in T1, at least half of the testable hot evidence segments CASCADE-CONSISTENT and none DRIVEN;
  or the same in two of T2, T4.
- H-cascade falsified: in T1, at least half of the testable cold segments DRIVEN; or the same in two of T2, T4.
- The title claim is a conjunction: it is falsified when either hypothesis is falsified, or the verdict is REVERSED or
  CONFLICTING. Gate G1 (PLAN.md) then applies: the paper falls back to the descriptive split plus mechanism evidence
  from S2-S6.
- Thresholds are not changed after real data are seen. Other thresholds can be reported as variants only.

### 10.4 Labels and downgrades
- FRAGILE: the overall verdict differs in a mandatory control (K7 catalog v6.1, K8 largest episodes removed) or in more
  than 20 % of the other controls. Controls that make a test NOT TESTABLE in a group are left out of the denominator
  and listed. A FRAGILE verdict is worded "suggests" (10.5). The changing controls are listed.
- "With the eruption": the AX known-answer result is reported with and without the K8 AX interval
  (2015-01-01 to 2015-07-01).

### 10.5 Permitted claims
| verdict | claim the paper may make |
|---|---|
| SUPPORTS BOTH, transform pair holds (BL DRIVEN and MFZ CASCADE-CONSISTENT in T1 or T2), EXP not CASCADE-CONSISTENT in T1 | "cold boundaries behave as cascades; hot boundaries are driven" (title) |
| SUPPORTS BOTH, transform pair or EXP condition fails | "the hot boundaries we could test show forcing beyond cascades and the cold ones do not; the data do not separate temperature from boundary type" |
| SUPPORTS H-DRIVEN ONLY | "hot boundaries show forcing beyond cascades; the cold boundaries are undetermined" |
| SUPPORTS H-CASCADE ONLY | "cold boundaries are consistent with cascades at the tested power; the hot boundaries are undetermined" |
| any "T1 only" level | the claim is limited to rate bursts beyond cascades, with no statement on foreshocks, stress drop or sequence shape |
| MIXED | "both modes occur on both groups", with proportions |
| NEITHER, REVERSED, CONFLICTING, or a falsified hypothesis | no title claim; descriptive split (gate G1) |
| FRAGILE (any) | the same wording with "suggests" in place of "shows" |

## 11. Controls (each reruns the full pipeline; reported; the 20 % rule of 10.4)
- K1 completeness: Mc_C + 0.3 in the uniform run and each Mc_s + 0.3 in the segment run (amendment K1, option (b) of
  Q6, section 17); a separate uniform Mc per group; the other of the two runs of 3.4.
- K2 minimum size: N1_min 100 and 400.
- K3 magnitudes: ML only; conversion s 0.60 and 0.75, M_t 2.5 and 4.0 (ocean-bottom and land segments separately).
- K4 location quality: tiers A-B only.
- K5 location errors x 0.5 and x 2.
- K6 clustering (T3, T4): log10 eta0 +- 0.5; df 1.0, 1.3 and 2.0; the v6.x families as sequences.
- K7 catalog version: v6.1 (mandatory). When v6.2 is the primary.
- K8 largest episode (mandatory; co-primary for H-cascade, 9.2): in every evidence segment, the 90 days from the start
  of its largest v6.1 family inside W_s are an excluded interval, applied identically to real and null catalogs; GP
  one year from 2014-03-10; AX 2015-01-01 to 2015-07-01. Starts (largest_families.csv, already seen): BL 2012-10-02,
  GR 2013-05-20, MFZ 2015-04-23, MTJ 2015-01-28, GS 2012-02-13, JR 2014-01-09, EXP 2014-04-24, MSH 2013-08-03.
- K9 window: 2011-10-01 to 2015-10-01; MSH, GS, MTJ 2010-01-01 to 2017-01-01.
- K10 T1 windows: without the 1-hour and 60-day windows; only windows of 1 day or more.
- K11 T2: each window alone.
- K12 no short-term-incompleteness intervals (3.7).
- K13 T2-T4 null from the full T1 fit (no calm windows).
- K14 spatial kernel: D x 3; exponent 2.5.
- K15 triggering memory 100 days instead of 365.
- K16 events without magnitude added as triggers at Mc.
- K17 7 days after each regional M >= 6 and after each M >= 5 within 30 km outside the segment excluded.
- K18 no recording gaps and one station epoch.

## 12. Synthetic study (power and false-positive rates; done before any real-data run)

### 12.1 Catalogs (s1_synth.py; scenarios and parameters frozen at commit 0804c68a; the study is run with the code
of amendment A1, section 17)
- Space-time ETAS on a straight 300-km segment (background uniform along it, Gaussian across-strike spread of 3 km),
  1,340-day window with four station epochs (days 335, 700, 1,065), 365-day burn-in as history. Simulated from Mc - 0.5
  and observed with a magnitude error of 0.2 and a location error h per coordinate, then cut at Mc = 2.0.
- Cascade parameters from the literature, not fitted to our data: alpha 1.8, c 0.01 day, p 1.15, branching ratio
  n = 0.45 (variants 0.1, 0.7); Gutenberg-Richter b 1.0 up to 6.5; the background set so that N events are expected at
  or above Mc, N in {200, 400, 700, 1,000, 2,000}; h = 1.3 km (variants 0.7, 2.5).
- Forced fraction f = forced background events / all events (offspring excluded), f in {0.05, 0.1, 0.2, 0.4}.
  Forced events trigger their own offspring.
- Scenarios:
  - S0 no forcing.
  - S1 bursts: 3 boxcar bursts of 3 days in a 5-km patch. Variants at f = 0.2: 1 hour; 60 days; 30 bursts of 0.5 day;
    the catalog's largest event (M 5.5) inside a burst.
  - S2 diffusive front: 3 episodes of 10 days, events within sqrt(4 pi D t) of a point, D = 1 m^2/s (variants 0.1, 10).
  - S3 slip front: 3 episodes of 10 days, a front moving along strike at 2 km/day (variants 0.25, 20 km/day), events
    within 1 km behind it.
  - S4 cascade misfit: no forcing, Omori p drawn per parent from {1.05, 1.4}, one M 6.5 planted at mid-window.
  - S5 swarm-making cascade: no forcing, alpha 1.0 or 1.2 with n = 0.8 (cascades that make Q1-type swarms).
  - S6 incompleteness: S0 with events removed below Mm - 4.5 - 0.75 log10(dt) after M >= 4.5 and within 120 s after a
    larger event.
  - S7 detection steps: S0 with half of the events below Mc + 0.3 missing in epochs 2 and 4.
- Replicates: S0 200 per size (100 at N = 2,000); S4-S7 100 at N = 400 and 1,000; S1-S3 100 per f and size (50 at
  N = 2,000); variants 50-100. 8,800 replicates in all.

### 12.2 What is run
The exact test code (s1_tests.py), unchanged, on each synthetic catalog treated as one segment: T1 with up to 100
refitted null catalogs (sequential stop at 20), the calm fit, T2-T4 with 200 null catalogs.

### 12.3 Reported (s1_power.py)
- False-positive rate per test: share of S0, S4, S5, S6, S7 replicates with p < 0.05, with its binomial standard error.
- Power per test: share of S1-S3 replicates with p < 0.05 and with p <= 0.01, by f, N and variant, with the lower 90 %
  binomial bound; by test unit (mainshocks, scored sequences) as well as events.
- q95_ref (9.1) per test and size.
- Dependence: P(T1 and Tk both p < 0.05) under S0, S4, S5; if P(Tk | T1) > 0.5 under S4 or S5, Tk does not count as the
  second test of 10.2 rule 5.
- Group operating characteristics: the full decision code applied to virtual groups assembled from replicate
  p-values at the planning sizes (hot evidence BL, GR; cold GP, MFZ, MTJ, GS; known AX) under: all null; hot forced
  (f = 0.2) with cold null; all forced; one hot segment forced. P(each verdict) is reported; if P(SEPARATES or SUPPORTS
  BOTH | hot forced, cold null) < 0.5, that is written into section 17 before any real data.

### 12.4 How the study can change the rules
Only before real data, as an amendment in section 17 committed before the runner is used on real data and before the
v6.2 planning counts are computed; each amendment lists the segments whose status changes:
- a test with a false-positive rate above 0.05 + 2 SE under any of S0, S4-S7 at a planning size uses calibrated
  p-values at that size (its p's rank among that scenario's replicate p-values) or is dropped. No other correction.
- a test with power (p < 0.05) below 0.5 at f = 0.2 for every planning size becomes descriptive (reported, not in the
  decision table).
- q95_ref values are taken from the study as defined in 9.1.
No other change. Scenarios and parameters are frozen at commit 0804c68a.

## 13. Order of operations
1. This file, reviewed and committed (no real-data statistic before).
2. Synthetic study and its amendments (12.4) committed.
3. Runner run_s1.sh, ready, dry-run on a fake catalog only, not run on real data.
4. PI approval of the rules (D-B140-D-B149), and G0 passed for v6.2.
5. Real-data run: catalog md5; the event-set counts on v6.1 equal the inventory; the ETAS fit recovers the parameters
   of one synthetic catalog within its 95 % interval; the calibration check (4.6); then the primary runs, the decision
   table, the controls, the v6.1 sensitivity and the report. The runner records the commit SHA and the md5 of this
   file and of s1_tests.py, and refuses to run with uncommitted changes.

## 14. Known risks and limitations
1. Few segments: the hot evidence is two segments (BL, GR) and the cold group four. Group statements rest on segment
   calls; no group-level permutation test can be significant.
2. T2 cannot speak for the hot group on these counts (GR has no isolated mainshock at Mc_s + 1.5).
3. Detection changes: handled by station epochs, recording gaps and S7; residual detection steps inside an epoch can
   still look like forcing. The epoch of every T1 window is reported.
4. Short-term incompleteness (after the GP Mw 6.8, the BL M 5.9 events, the eruption) is handled by 3.7 and S6; the
   missing magnitudes in bursts (3.2) are not modelled (K16 bounds them).
5. The temporal model ignores space in T1: triggering from outside the segment can read as forcing (3.8, K17).
6. The calm fit makes T2-T4 depend on T1 (4.3); the synthetic study measures how much.
7. T3 is limited by location errors and small magnitudes; it can only support H-driven.
8. The cascade model has magnitude-independent Omori parameters and one alpha; S4 and S5 measure what misfit does.
9. Inference is conditional on these segments, catalogs and windows.
10. No blinding of segment labels: the decision code is committed and mechanical (s1_decide.py, unit-tested).

## 15. Everything already seen (by anyone) that could bias the tests
- Q1 report and tables (swarm shares, family mix, b per segment, productivity, nulls), the D-B121 feasibility counts,
  the v6.1 family table summaries (counts by type, migration of 3 of 47 swarms), the hub pages.
- The swarm rule of the v6.x clustering (section 2).
- This session's inventory: counts per segment and year, Mc per segment and year, location-error medians, candidate
  mainshock counts, family sizes by type, the three largest families per segment (size, type, start, Mmax), M >= 5
  events. Largest families: AX 509-event swarm 2015-04-24; BL 652-event swarm 2012-10, 295-event mainshock-aftershock
  2014-03, 283-event swarm 2015-06-01; GP 1,290-event 2014-03-10 sequence; MFZ 36-event 2015-04-23; MTJ 164- and
  94-event sequences of 2010 and 2015; GS 629-event 2010 sequence; GR, MSH swarms of 19-33 events.
- Leak: largest_families.csv (family start times) with events_M5.csv (exact times of M >= 5 events) shows, for the
  largest sequences with an M >= 5 event (GP 2014, MFZ 2015-04, GR 2013-12, BL 2015-06-01, GS 2010, MTJ 2015), whether
  the largest event came first and with what delay, and the magnitude difference where two M >= 5 events share a family
  (BL 2015-06-01: Mw 5.80, 5.44, 5.89 within 14 hours; BL 2012: 5.83 and 5.95, quoted by a reviewer). This bears on T4
  for those sequences and on the BL-MFZ pair.
- The revised planning table (section 3.4: Mc, counts, isolated mainshock counts, location and magnitude errors, gap
  and epoch dates). Thresholds fixed with these in view: N1_min = 200 (JR 169, GR 479), T2 >= 10 mainshocks (GP 3,
  MFZ 11), T4 >= 5 sequences (the v6.x swarm size), the T3 >= 20 events, the seismogenic widths, the window (chosen
  with the dates of the largest families in view; it drops the GS 2010 Mw 6.5, the MTJ 2010 Mw 5.88 and the MFZ
  2016-12 Mw 6.6), the Mc rule (chosen among computed candidates: MAXC, bootstrap 84th and 97.5th percentiles, yearly
  and epoch maxima, group-uniform values, with their counts). Reasons: N1_min is an ETAS sample floor; the T2 floor
  follows McGuire's scale; the window is the OBS period; the epoch maximum holds detection across redeployments. GS
  and MTJ 2010-2016 are in K9. The testability floors are not amended (12.4).
- The S3 front speed (2 km/day) is close to the Blanco migration already seen in v6.1 (2.2 km/day); variants 0.25 and
  20 km/day are in the study.
- Pilot synthetic runs of this session (section 0); no real data.
- The PI's and the plan's expectations (cold cascades, hot driven).
- No ETAS fit, foreshock count, stress drop, timing of the largest event, scan statistic or sequence count has been
  computed on any real catalog for this stage.

- Added by A3 (2026-12-07, drafted from 18:03 PST, revised from 19:30 PST): what a real-data S1 run on v4B would
  reveal about the primary run.
  - The primary is now v6.3 (PI re-declaration pending): the v4 detections relocated with the v6.1 recipe in start
    model v0.5.2 (D-B162, D-B165), with magnitudes from our own chain.
  - v4B keeps most of those detections [N2]. Its origin times differ from ours [N9], and its epicentres moved from
    v4's [N3].
  - A v4B run would show, before the primary run:
    1. T1 (time only): per segment, the scan statistic and p-value, and the windows above the 95th percentile of the
       null maximum (calendar dates, lengths, excess events). Also the AX known-answer result (9.4), which fixes the
       T1 sensitivity statement for v6.3 too. Shared detections and times make these the same calendar episodes that
       T1 scans on v6.3. What differs: the magnitude scale (which events are above Mc), the new and missing events
       [N2], and segment membership near boundaries.
    2. The calm-fit windows (4.3) and the ETAS parameters per segment (alpha depends on the magnitude scale).
    3. T2: the mainshock lists and the foreshock shares per segment and window. Mainshocks and foreshock windows are
       times and epicentres shared with v6.3, so per-mainshock foreshock presence on v4B is close to a direct preview
       of T2 on v6.3 at the same mainshocks; only Mc and the scale differ.
    4. T3 and T4 (descriptive): the sequences and the timing of their largest events.
    5. Mc_s, Mc_C, the testable segments and the run chosen per test, on v4B's scale. By A3.1 these counts by segment
       are irreversible exposure.
    6. The calibration check (4.6) at v4B-fitted parameters: which tests get calibrated p-values for segments of the
       same detections.
    7. The control verdicts, the FRAGILE label, the overall verdict and the row that 10.5 would give.
  - Not frozen, and so open to a v4B result seen first: the v6.3 magnitude chain (ocean-bottom station terms,
    saturation above M 3.5; mag_bias/README.md), the station-term recipe and the Mc estimator. A v4B S1 result seen
    first could steer those catalog choices. That is a fork outside these rules (review S14). The lead proposes to the
    PI that they be committed before any v4B statistic.
  - Consequence: after any of 1-7 is seen, the v6.3 run is no longer a blind application of the rules to these
    detections.
    - Section 2 already says S1 is not out of sample (the same picks made the Q1 split). What is lost is the blind
      application.
    - The v6.3 run becomes a replication on another location chain and magnitude scale.
    - Any rule adopted or changed after the v4B run (D-B140-D-B149 are still proposed) is post hoc for both catalogs.
  - Options for the PI, before any v4B statistic. Irreversible ones are marked.
    - (a) No real-data v4B run before the primary. S1 on v4B stops at the dry run, and the primary keeps its status. The
      S1 result waits for v6.3 and its gate. v4B can run after the primary run as a catalog-version comparison.
      Reversible.
    - (b) Fix the rules first, then run v4B. Before any v4B statistic, the PI adopts or amends D-B140-D-B149 and the A2
      statement (with CF2), and declares the headline catalog, the fallback if v6.3 fails G2, and whether v4B can be
      promoted (A3.1). The v4B run is labelled exploratory. The later v6.3 run is reported as "rules fixed before the
      v4B run; first data seen: v4B". Irreversible.
    - (c) Re-declare v4B as the primary, in writing (D-B123 rule). v6.3 then becomes a catalog-version control. v4B is
      unpublished (McBrearty), has passed no catalog gate, and its origin times are late (A3.6). Irreversible.
    - (d) Known-answer run only: AX and MSH on v4B (T1 sensitivity on real data). It reveals the 9.4 result for v6.3,
      a decision-table input, but no hot or cold evidence segment. Irreversible.
    - (e) Sealed run (review C8). The run is computed now, while v6.3 builds, after the PI's go and the declarations of
      A3.1. Its whole output, the log included, goes to one folder that the lead encrypts, with a key the PI holds, and
      records by md5 in the ledger. Nobody reads it until the v6.3 primary S1 run is committed. Reversible while
      unread; one read makes it (b).
- Added by A3: what was seen of v4B before the A3 commit. The numbers are in A3_numbers.md, cited by key.
  - By the PI and the main session, 2026-12-06: the comparison report
    data/catalog_v4B/compare/catalog_v4_v4B_v61_comparison.html (local). It holds:
    - whole-catalog numbers [N2-N5]: shared, dropped and new detections; epicentre distances to ComCat; median moves;
      shares above the surface; counts above M 2 and M 3 against v6.1; yearly counts;
    - its table by v6.1 region (stats_by_region.csv: events per region, depth medians, above-surface share, ComCat
      and tensor offsets);
    - maps of v4B epicentres coloured by depth, and cross-sections (Nootka-Explorer, Blanco, Gorda-Mendocino);
    - a map of the v4B-v4 and v4B-v6.1 shifts per 0.2-degree cell, and depth profiles by region;
    - the dropped and new events by region, and magnitude differences by region;
    - the depth and magnitude comparisons with published catalogs.
  - mag_bias/README.md (2026-12-06): v4B magnitudes against ComCat, moment magnitudes and the local catalogs [N8].
  - The tomography pilots D-B158-D-B161 (2026-12-06/07): v4B as the start catalog in two tiles, its late origin times
    [N9], S-P depth checks.
  - The public 3D atlas, from 2026-12-07 06:32 (D-B163, gh-pages 15c659bb; at 626d8ef4, D-B164, from 09:08). The
    A3 author checked it read only between 19:31 and 19:38 PST, in the page source: field names and the v4B catalog
    entry only; the page and its event arrays were not opened. It shows:
    - v4B hypocentres and v4B magnitudes;
    - an origin time per event (one time array for all its catalogs), with a time filter, a colour-by-time mode and a
      weekly histogram of the events that pass the filters. The filters include a map box and a magnitude floor, so
      v4B event times and rates by place and magnitude could be seen by anyone who opened it;
    - a quality filter on v4B's own pick counts (at least 4 P and 4 S);
    - no Mc map for v4B.
    Who looked at what there is not recorded.
  - Catalog v4, which carries the same detections: the v4 swarm, ridge and science reports (data/catalog_v4/swarms,
    ridge_report, science_report), and the v4 magnitudes and atlas (2026-11-21).
  - This study:
    - the escalation EL-021 (events above the surface) [N4];
    - the ingest tables written from 18:07 (counts.csv, impossible_values_counts.csv; not opened by the A3 author);
    - the study escalation plans/escalation_F6_v4b.md.
  - Characterization of v4B (Mc, b, families, swarm typing, largest episodes by segment): the A3 author did not open
    characterize/; it was empty at 17:57. The lead lists what exists there at the commit, with times. Anything made
    later is a v4B result under A3.1 and goes into A3_numbers.md with its time.
  - The A3 drafting (interpretation agent, 2026-12-07 18:03-18:42):
    - column names and types of the v4B file and its md5 [N1];
    - whole-catalog completeness [N6]; ID and raw_ID unique; the count of raw_IDs not in v4 [N2];
    - spatial_sigma and detection_value equal to v4's on the shared raw_IDs [N7];
    - the text, not the tables, of the comparison report, and the summary of mag_bias/README.md;
    - column names of the ingest work tables;
    - runner runs on fake catalogs only.
  - The trial build of the runner input (18:31) and its whole-catalog checks [N10]: rows, the +1 day fixes, segment
    mismatches, joined and not-evaluated rows, the above-surface flags per reading and their union, flagged rows, P1
    rows, the empty review_not_earthquake.
  - The whole-catalog result of the ingest check above_surface_er01m_bsl, and the header line (column names) of
    ingest/checks/i4_table.log.
  - Seen by accident while looking for the definition of the R2 reading: lines of ingest/checks/i2c_diagnosis.log with
    v4B event counts per tectonic unit of the region config [N11]. These have no magnitude cut, cover the whole period,
    and give the share of events below each unit's deep bound. The units are not the S1 segments, and the counts are
    not above Mc and not by window. They are listed because they come close to the counts by segment that the drafting
    avoided.
  - A3.10 of the 18:42 draft was written with the whole-catalog count ratio [N5] and these per-unit counts [N11] in
    view. Its claim that v4B sizes might make H-cascade reachable was wrong (review F2). The revised A3.10 rests on the
    T2 mechanism of the point-process review test, which depends on neither [N12].
  - The revision (interpretation agent, 2026-12-07 19:30-20:08 PST): the three reviews and FIXLIST.md; the atlas page
    source as above; v6.1's row order (CF1); the A2 group operating characteristics recomputed on synthetic data (CF2);
    no v4B file opened. Fake data only in the tests.
  - Not seen by anyone for A3: any v4B Mc, rate, family, magnitude distribution or location error by segment or
    window; any ETAS fit; any T1-T4 quantity.
  - List closed 2026-12-07 at the time of the revision's last edit (section 0) by the A3 author (interpretation
    specialist), except the characterization item, which the lead closes at the commit. Anything seen of v4B later is
    recorded by whoever sees it, as a dated line in A3_numbers.md.
  - Added 2026-12-07 23:00 PST (time from `date`; interpretation specialist, for the lead; review C9), closing the
    characterization item: Characterization of v4B (EL-030: Mc, b, ZBZ families, swarm typing, migration per S1
    segment, with the PI controls) runs from 22:42 PST on 12-07 and is read by the study lead before any S1 statistic
    on v4B; any S1 run on v4B is not blind to these descriptive quantities. The PI allowed this depth-free
    characterization at 22:40 PST (answer to Q1, ledger EL-028), labelled "exploratory (v4B), not gated".
  - Added 2026-12-07 23:00 PST: the S1 scoping (EL-033) will show v4B counts per segment at Mc, after the PI's
    declarations of A3.1 (answer to Q2 at 22:40 PST, ledger EL-029: v6.3 is the S1 headline once it passes G2; if
    v6.3 fails G2, S1 waits; v4B is never promoted to the primary; any S1 result on v4B is a catalog-version
    comparison only). Any S1 run on v4B is not blind to those counts either. The counts stay in private files
    (D6), not here.
  - Added 2026-12-08 07:00 PST and completed 2026-12-08 12:37 PST (interpretation specialist, A4 drafting and
    revision, plan EL-056; reviews R1, R13, S-F6, P-F14); lines for 10:44-13:35 added 2026-12-08 13:35 PST (A4 round
    3, re-check EL-079, item N5): what was seen of v4B before the A4 run, by anyone, in time
    order (times PST, from file times and the records named). The numbers are in A4_numbers.md, cited by key. Any S1
    run with v6.1 magnitudes on v4B is not blind to any of them.
    - 2026-12-07 22:54-22:55: the characterization's v61M variant (EL-030): completeness, b, families and summary per
      region with v6.1 M on v4B places, named by the PI's answer.
    - 2026-12-07 23:15-23:24: the S1 scoping on v4B M as run (EL-033): counts per segment at Mc and the run chosen per
      test. Its operating characteristics were read at 23:49 and at 00:29 on 12-08. (The 23:00 line above was written
      before the scoping ran.)
    - 2026-12-07 23:34: the study lead's reading of characterize/README.md: per-segment Mc, b, swarm share, and v4B M
      against v6.1 M.
    - 2026-12-08 00:02: interpret/tables/gs_depthfree_subset.csv, the GS depth-dependent share (bears on A4.7).
    - 2026-12-08 00:16-00:48: the interpretation checks CK-SEQ-AX at Axial with v6.1 and v4B magnitudes
      (interpret/README.md), which give the anchor note of A4.3 [M7].
    - 2026-12-08 00:22-00:37: verify/A and verify/B, the two verifiers of the claims register (a2_mag_offset_by_seg.csv
      among their files).
    - 2026-12-08 00:48: interpret/sensitivity/mag_scale_propagation.csv, column v4B_with_v61M per segment.
    - 2026-12-08 00:55: interpret/README.md lines 17-27: hot and cold swarm shares with v6.1 M on v4B places, and
      verifier B's per-segment sizes with v6.1 M.
    - 2026-12-08 01:01-01:20: the S1 verifier's counts-only recount (verify/S1, ledger EL-047 item 6; the v61M recount
      files are dated 01:09, not 01:15-01:30 as the 07:00 line said): E0, Mc_s and Mc_C, counts per segment at Mc, the
      run chosen per test, the JR and AX sizes, the AX events above M 4.5 and their 3.7 intervals [M1]-[M6]. The lead
      and the PI had these in view when the PI chose v6.1 magnitudes (Q3 draft and its review).
    - 2026-12-08 06:25-06:26: for_mcbrearty/ (v4B magnitudes against ComCat), made while A4 was drafted.
    - 2026-12-08 06:52-07:00: the A4 author read the verify/S1 README, verification table and recount files of
      [M1]-[M6], the 86 column names and types of the ingest table (no value), and the header and magnitude columns of
      the v6.1 release file. The A4 author did not open characterize/ and made no count on v4B.
    - 2026-12-08 07:27 (file last changed 08:15): report_for_McBrearty_2026-12-08.html.
    - 2026-12-08 08:09-08:27: the seismology review of A4 (EL-067) counted on v4B places with v6.1 M: the GS labels
      under three depth readings, the events without a v6.1 M with their split by size and by busiest days, the
      per-segment ML change at v4B places, and the tier-D detections (s1_v4b/reviews/A4_seis/*.csv) [M8]-[M10], [M13].
    - 2026-12-08 08:09-08:39: the point-process review of A4 (EL-068) counted Mc_s and Mc_C at the CF4 estimator, and
      targets and mainshocks per segment and run for the main setting, K1_mc_plus (CF4 code and option (b)),
      K1_group_mc, K8_largest_out, K16_nomag, K_shared and K3_ml_only, the E0 composition and the K16 triggers. It
      redrew the A2 replicates at those sizes for the reachable levels of A4.10 (s1_v4b/reviews/A4_pp/) [M8], [M11],
      [M12].
    - 2026-12-08 08:12-08:17: the circularity review of A4 (EL-065) read file names and times, the column headers of
      six v4B-derived tables, lines 93-109 and 179-184 of s1_v4b/scoping/README.md, lines 10-30 of
      interpret/README.md and the CK-SEQ-AX rows. It made no count on v4B.
    - 2026-12-08 10:41: the PI chose option (b) of Q6 (K1, D-B169) with [M3]-[M4] in view, so the K1 choice is not
      blind for this run (R13).
    - 2026-12-08 11:00-12:37: the A4 revision read the three reviews and their counts [M8]-[M13], and [M3] again for
      the cost estimate; its author made no count on v4B. Its tests and dry runs (s1_v4b/dryrun/a4r_014787dc/) use
      fake data only. The check of the go D-B168 read the decision log's headers and key lines only.
    - 2026-12-08 10:44-10:50: the study lead read four review hand-backs with their counts.
    - 2026-12-08 11:00: the study lead read s1_v4b/reviews/A4_pp/p4_cost_estimate.md, with the T1 and T2 sizes per
      segment under v6.1 M.
    - 2026-12-08 11:35: the P-4 author's counts-only cells (s1_v4b/p4/cells/, files of 11:20), with a note in
      STATUS.md of the K8_largest_out uniform-run T1 size at BL [M14], read there by the lead.
    - 2026-12-08 12:57: the study lead's scan listed the numbers of A4_numbers.md and A3_numbers.md that also occur in
      the A4 patch; it showed them as bare numbers, without their context.
    - 2026-12-08 13:07-13:20: the re-check of A4 and CF6 (plan EL-078, ledger EL-079) read the last 30 lines of
      STATUS.md (with the 11:35 note), the point-process review's run choice per test, E0 composition, count log and
      the first 5 rows of its count table, the seismology review's tier-D table [M8], the finding tables of the two
      reviews and the dated lines of A4_numbers.md. At 13:11:38 it made a new count from the point-process review's
      table: segments at the testability floor per setting and run, sizes only [M15].
    - 2026-12-08 13:30-13:35: the A4 round-3 author read the re-check README, with its floor counts [M15] and its
      lines for this section, and the dated lines of A4_numbers.md; no count on v4B. Its tests and dry run use fake
      data only.
    - No statistic was in any view of 10:44-13:35: no p, no rate excess and no verdict on v4B; sizes and counts only.
  - Added 2026-12-08 14:46 PST, completed 15:46 PST in the review fix round and 16:17 PST after the re-check (P-4 and
    A5 author, plan EL-073; PI decision EL-072, D-B170): what the P-4 and A5 author, the study lead and the fresh
    reviewer of A5 read and counted for A5, 11:14 to the commit. The numbers are in s1_v4b/p4/A5_numbers.md, cited
    by key [P1]-[P19], and in s1_v4b/A4_numbers.md [M1]-[M15]. A v61M run is not blind to any of them.
    - 2026-12-08 11:14-11:16: the first 120 and last 15 lines of STATUS.md; plan EL-073 (plans/s8d_p4_A5.yaml) and
      the first 80 lines of plans/escalation_s8d_p4.md; the cost estimate s1_v4b/reviews/A4_pp/p4_cost_estimate.md,
      with the T1 and T2 sizes per segment under v6.1 M; lines 1-253 of s1_v4b/reviews/review_A4_point_process.md
      (EL-068); the A2 synthetic folder (synthetic only).
    - 2026-12-08 11:15: the count rows of the main setting and of K1_mc_plus (CF4 code and option (b)) in
      s1_v4b/reviews/A4_pp/counts_v61m_cf4_inv61m.csv, and the 8 rows of run_choice_v61m_cf4_inv61m.csv: targets and
      mainshocks per segment and run, and the run chosen per test [P1]-[P4].
    - 2026-12-08 11:20:58: s1_v4b/p4/scripts/cells_v61m.py read the 224 count rows and the 8 run-choice rows and wrote
      the synthetic cell of each segment, test and run for the main setting and the 6 counted controls
      (s1_v4b/p4/cells/) [P1]-[P7]. The cells of A5.2 were chosen from these counts, after they had been seen, and
      from no statistic.
    - 2026-12-08 11:24: a progress check printed the T1 p of the first 3 finished P-4 replicates (synthetic, S4,
      N 2,000: 0.95, 0.87, 0.63).
    - 2026-12-08 11:25: the A4 draft patch (s1_v4b/A4.patch): its lines on A4.8, A4.10 and P-4, and its first 175
      added lines.
    - 2026-12-08 11:35: the group operating characteristic of the A4 point-process review at the v61M sizes
      (s1_v4b/reviews/A4_pp/oc_v61m_sizes_summary.csv; synthetic redraws at counted sizes) [M11].
    - 2026-12-08 11:35: the study lead read the author's launch message, with BL's uniform-run T1 count in
      K8_largest_out and its cell [M14], [P5] (also in A4's block).
    - 2026-12-08 11:37: the rule of A5.2-A5.4 fixed in s1_v4b/p4/README.md. Until then the author had seen of the P-4
      output only replicate counts, seconds, T1-testable counts and the 3 p-values of 11:24.
    - 2026-12-08 11:38: s1_v4b/p4/A5_numbers.md written from the cells [P1]-[P7].
    - 2026-12-08 11:43: the study lead's note in s1_v4b/p4/README.md: the K8 cell of BL's uniform-run T1, known from
      the A4 work [M14], [P5].
    - 2026-12-08 13:55 onward: the full P-4 output and the combined study's tables (synthetic; rates in A5.3).
    - 2026-12-08 13:55:52-14:44:06: the group operating characteristic of A5.7 (first and corrected runs) read the
      count table again for the sizes and testability of the main setting and K8_largest_out (counts only) [P12],
      [P14]-[P16].
    - 2026-12-08 14:00-14:02: the A5 author joined the cells with the calibrated list
      (s1_v4b/p4/cells/calibrated_segments_v61m.csv) and printed the cells of the main setting and K8_largest_out per
      segment, test and run, with their sizes [P1]-[P5], [P9]. 14:03: the A4 point-process review's F12 lines and its
      operating characteristic again [M11]. 14:14: the row counts of the two count tables.
    - 2026-12-08 14:10: the study lead read the author's message with the P-4 replicate count, its cost and the 6
      calibrated cells of A5.4 (synthetic results, no per-segment cell).
    - 2026-12-08 14:44: the A5 author wrote and read s1_v4b/p4/cells/calibration_map.txt (per-segment cell labels)
      [P10].
    - 2026-12-08 14:50: the study lead read the author's hand-back of the A5 draft: the draft before the D6 move, with
      per-segment cells and the operating-characteristic shares at the v61M cells [P8]-[P14].
    - 2026-12-08 14:52: keys [P8]-[P13] of A5_numbers.md written from the views above; no new count.
    - 2026-12-08 14:53: the study lead read the author's hand-back of the D6 move (key names [P8]-[P13] and what each
      holds) and made a scan of the numbers shared by A5_rules.md and the private numbers files (shared numbers
      only, seen as bare numbers).
    - 2026-12-08 14:54:24-15:05: the fresh reviewer of A5 (plan EL-083), as listed in verify/review_A5/README.md
      ("Exposure"): 14:54:24 the last 40 lines of STATUS.md (with [M14]); 14:54-14:56 A5_rules.md, the patch,
      p4/README.md (cells per test; the lead's 11:43 note), combined/README.md, checks.json and MD5SUMS; 14:56:30
      combined/amendments.json (plan cells per test) and the key names of cells_v61m.json; 14:57:37-14:57:50 the
      numbers shared by A5_rules.md and the patch with A5_numbers.md, A4_numbers.md, A3_numbers.md and
      oc_v2/oc_a5_tables.md, A4_numbers.md lines 50-95 ([M8]-[M12]) and A5_numbers.md in full ([P1]-[P13]);
      14:58:52 scripts/oc_a5.py and run_oc_v2.sh (design cells); 14:59:39 the count rows of v4B_main and
      K8_largest_out (n_target, n_ms, testable, sigma_lookup for BL, GR, GP, MFZ, MTJ, GS, AX), copied into the
      reviewer's private scripts/c4_oc.py; 15:02 ledger lines EL-079 to EL-083 (EL-082 names per-segment cells);
      15:03:31 cells/calibration_map.txt and the diff of A5_rules_before_D6_move_1451.md against A5_rules.md; 15:05
      DECISIONS.md D-B170.
    - 2026-12-08 15:10: the study lead read the review's hand-back: operating-characteristic shares at the v61M cells,
      the T2 cells of a cold segment in the main setting and in K8, and K8 shares [P14]-[P19].
    - 2026-12-08 15:14:03-15:16 (fix round, A5 author): verify/review_A5/README.md, findings.csv, outputs/n5.json,
      n6.json (key names carry BL's T1 counts in the main setting and in K8, [P1], [M14]) and newtests.json, and
      s1_v4b/reviews/FIXLIST_A5.md: shares at the v61M cells, the cells of BL's T1 and of a cold segment's T2
      [P14]-[P19].
    - 2026-12-08 15:21:22-15:21:29: A5_rules.md as reviewed (md5 a38d06fd) and A5_numbers.md in full ([P1]-[P13]).
    - 2026-12-08 15:23:12: s1_v4b/A4_numbers.md in full ([M1]-[M15] and its dated lines).
    - 2026-12-08 15:24:02-15:24:11: the author's own messages of 11:35 and 14:10 and the first 2,500 characters of the
      hand-backs of 14:50 and 14:53, from the author's transcript ([M14], [P5]; synthetic results).
    - 2026-12-08 15:25:59: the first 80 lines of oc_v2/oc_a5_tables.md (shares by design, with cells) [P14]-[P16].
    - 2026-12-08 15:30-15:31: keys [P14]-[P19] of A5_numbers.md written from the views above; no new count.
    - 2026-12-08 15:45: A5_numbers.md [P1]-[P7] and [P19] read again, to check the made-up segment counts of the F3
      test fixture against the private counts; a dated note added under [P19]; no new count.
    - 2026-12-08 16:04:45-16:06:25 (re-check fixes, A5 author): verify/review_A5/recheck/README.md and findings.csv
      (the T2 cell of a cold segment [P19]); A3_numbers.md lines 1-80; A4_numbers.md [M2]-[M5], [M11], [M12] and
      [M14], read again with A5_numbers.md [P1]-[P7] to check the made-up counts of the F3 test fixture against the
      private counts (re-check R1); no new count.
    - 2026-12-08 15:33:06-15:34, 15:46 and 16:17: the author's number scan (scripts/number_scan.py; draft, then final
      s1_v4b/p4/number_scan.txt) printed the numbers shared by A5_rules.md and the patch's added lines with
      A3_numbers.md, A4_numbers.md and A5_numbers.md, with the line and key of each private file that holds them
      (A3_numbers.md [N1]-[N10] and its dated lines, A4_numbers.md [M1]-[M15], A5_numbers.md [P1]-[P19]).
    - 2026-12-08 15:50:52-16:05: the fresh reviewer of A5, re-check of the fix round (plan EL-083, ledger EL-087), as
      listed in verify/review_A5/recheck/README.md ("Exposure lines"): 15:50:52 FIXLIST_A5.md and the md5s; about
      15:51 A5_rules.md (md5 08e91913) in full and the patch d3f1b640; 15:51:46 the number intersection of
      A5_rules.md and the patch's added lines with A3_numbers.md, A4_numbers.md, A5_numbers.md and
      oc_v2/oc_a5_tables.md (shared numbers with their lines); 15:52:19 A5_numbers.md lines 100-145 ([P14]-[P19]);
      15:54:11 manifest.json and the first 30 lines of number_scan.txt; 15:54-15:56 ledger lines EL-079 and EL-084
      to EL-086; 15:56:55 the lines of A5_numbers.md that name GS, GR or GP with T2 or 200 (per-segment cells of
      [P1]-[P6]). The p-values and rates seen are synthetic; the runner ran only on the marked v61M fake and on
      planted fixtures.
    - 2026-12-08 15:49-16:20: the study lead read the author's fix-round hand-back (15:49; one segment's private T2
      count, [P19]), the re-check hand-back (16:06; one segment's T2 cell and the same count, [P19]) and the author's
      last hand-back (16:20; the T1 cells of AX's known answer, [P1]-[P7]). Then the lead checked that the two
      made-up sizes of the F11 test fixture occur in no private file (a count of matches only); no new count.
    - No v4B T1-T4 statistic was in any view of 11:14 to the commit of A5 (16:23, the time the study lead writes at
      the commit): no ETAS fit, p, rate excess, sequence or verdict on v4B. Nobody (the A5 author, the study lead or
      the reviewer of A5) has seen one. The p-values and rates seen are synthetic. The runner was not run on real
      input.

## 16. Proposed decisions (D-B140-D-B149; the PI adopts)
- D-B140 Uniform Mc: one Mc_C for both groups (largest segment Mc over the evidence candidates, no iteration); the
  primary run per test by the rule of 3.4; both runs reported.
- D-B141 Windows, station epochs and recording gaps (3.3): W_s 2012-01-01 to 2015-09-01, AX 2014-11-01 to 2017-01-01;
  background constant per station epoch; gaps excluded in real and null catalogs alike.
- D-B142 T1 is the rate-excess scan (section 5), replacing the forced-fraction statistic, which had no power.
- D-B143 Sequences for T3 and T4 from the S1 nearest-neighbour code with the observed threshold applied to the null
  catalogs; the v6.x swarm labels are not used by any test.
- D-B144 T3 against the segment's own null sequences in bins of cumulative Mw, supporting H-driven only.
- D-B145 Decision table, falsification rules, labels and permitted claims of section 10.
- D-B146 ML to Mw conversion (3.5); no magnitude error added to null catalogs (amendment A1).
- D-B147 AX and MSH are not hot-group evidence; AX is the T1 known-answer check; EXP and JP are the out-group check.
- D-B148 CASCADE-CONSISTENT is an equivalence call at f_ref = 0.05 (9.1); any cold raw p < 0.05 blocks H-cascade;
  K8 is co-primary for H-cascade.
- D-B149 T2-T4 null from the calm fit with parameter uncertainty (4.3); T2 as min-p over three windows (6).

## 17. Amendments
### A1 (2026-12-05, before any real-data run): two errors in the null catalogs and the T3/T4 variance
Found on synthetic catalogs only, in the first 152 replicates of the study started from 0804c68a (stopped; outputs
kept in s1/synthetic/aborted_0804c68a/, not used). On pure-cascade catalogs (S0) at N = 2,000, T2 rejected 41 % at
p < 0.05, T3 about 12 % and T4 16 %; T1 rejected 4 %.
1. Code error (3.7 as implemented): the short-term-incompleteness interval started at the time of the M >= 4.5 event,
   so the event itself was not a target. Null magnitudes are drawn from the targets, so null catalogs never held an
   M >= 4.5 event and made about 10 % fewer events than the catalog even with the true cascade parameters, and
   observed sequences lost their largest event (T4 and T3 leaned toward "driven"). Fix: the interval opens 1e-7 day
   after the event.
2. Rule error (3.5 and 4.2 as written): the null added a magnitude error to magnitudes resampled from the catalog,
   which already carry one, and dropped events that fell below Mc, so null catalogs held 16-20 % fewer events than the
   fitted model. Fix: no added magnitude error.
3. T3 and T4 z (sections 7, 8): the z formula treated the sequences of one catalog as independent; with the two fixes,
   T4 z still had a standard deviation of 1.3 on S0 catalogs at N = 1,000. Fix: the variance is multiplied by phi, the
   variance of z over the null catalogs (at least 1), section 7.
Checks on synthetic catalogs (S0, N = 1,000, 48-64 seeds): with fixes 1 and 2, null catalogs hold 1.00 times the
observed number of events (0.80-0.90 before); T2 rejects 0.03-0.08, T3 0.03-0.07, T4 0.04-0.08. Catalogs simulated
from Mc - 0.5 (events below Mc that trigger but are not seen) made little difference once fix 2 was in.
Segments whose status changes: none is known yet (no real-data statistic exists); all of T2-T4 change for every
segment. The full synthetic study is rerun with this code; its amendments under 12.4, if any, follow as A2.

### A2 (2026-12-05 20:08, before any real-data run): what the synthetic study changes (12.4) and shows (12.3)
Study: the 8,800 replicates of 12.1 with the code of A1 (a3c997dd; simulation and test code unchanged since), run
13:10-19:41, no failed replicate. Tables from s1_power.py (code 81b16f3a) in
/wd1/mdenolle_data/paper_plan/cascade_driven/s1/synthetic/: fpr_table.csv, power_table.csv, q95_ref.csv,
q95_ref_segments.csv, dependence.csv, group_oc.csv, amendments.json, power_summary.md.

Four points that 12.3 and 12.4 left open, fixed here:
1. Planning sizes of a test (v6.1 planning table, AX excluded), as synthetic N cells, in the test's own run and unit:
   T1 events at the uniform Mc (cells 200, 400, 2,000); T2 mainshocks at the segment Mc, the cell whose median
   mainshock count is nearest below the segment's (200, 1,000, 2,000); T3 and T4 events at the segment Mc (400, 700,
   1,000, 2,000), because no count of scored sequences exists before the real run. This is the mapping of q95_ref
   (9.1). It was settled at 14:41 after an interim look at 1,809 replicates; before that, every test used the T1 cells.
   Under that earlier mapping the outcomes below are the same (no calibrated test; T3 and T4 descriptive).
2. Power at a planning size: the mean over S1, S2 and S3 of the share of testable replicates with p < 0.05 (base
   variant, f = 0.2).
3. A calibrated p (12.4) is applied to a real segment only when the segment's own cell, mapped as in point 1, is a
   flagged cell. The runner and the group table of 12.3 use the same function (s1_power.calibrate_p).
4. Dependence (12.3) is counted per S4 and S5 variant, sizes pooled.

Outcomes:
- False alarms: no test is above 0.05 + 2 SE at a planning size, so no test uses calibrated p-values. Above the limit
  elsewhere: T1 at N = 1,000 under S4 (0.12 of 98 catalogs) and S7 (0.14 of 100); 1,000 events is not a T1 planning
  size on v6.1. Everywhere else 0-0.09, except T3 at h = 2.5 km, N = 1,000: 2 of 19 testable catalogs (0.105),
  within 0.05 + 2 SE on so few catalogs (T3 is descriptive in any case).
- Descriptive (12.4): T3 (best power at a planning size 0.07) and T4 (0.25). Both are computed and reported for every
  segment and leave the decision table of section 10. The others: T1 0.70 at 200 events, 0.99 at 400, 1.00 above;
  T2 0.52 at 2,000 events (only BL is that large), 0.08-0.38 below.
- Second test (12.3): no test is dependent on T1. Among catalogs where T1 gave a false alarm, T2 also did in 1 of 14
  (S4) and 1 of 7 (S5, alpha 1.0), T4 in 1 of 7 (S5, alpha 1.0). These counts are small.
- q95_ref at the planning sizes (9.1): T1 GP 0.87, MFZ 0.95, MTJ 0.87, GS 0.95 (hot and known: BL 0.01, GR 0.87, AX
  0.95); T2 BL 0.86, MTJ 0.93, GS 0.93, none for GR, GP, MFZ, AX (too few mainshocks). T3 and T4 are descriptive.
- Group operating characteristics (12.3), 2,000 draws per design at the v6.1 planning sizes: with BL and GR forced
  (20 %) and the cold segments pure cascades, the verdict is SUPPORTS H-DRIVEN ONLY in 96.8 % of draws, NEITHER
  3.2 %, SUPPORTS BOTH 0.1 %, SEPARATES 0 %. P(SEPARATES or SUPPORTS BOTH | hot forced, cold null) = 0.001, below
  0.5, so 12.3 requires this statement: at the v6.1 sizes the cold segments are too small for the equivalence call
  (each needs p >= 0.87-0.95 to be CASCADE-CONSISTENT), H-cascade cannot be supported, and the best reachable verdict
  is SUPPORTS H-DRIVEN ONLY. The same verdict comes out when every segment is forced (81 %; MIXED 16 %), so a
  SUPPORTS H-DRIVEN ONLY verdict cannot tell "cold boundaries cascade" from "every boundary is driven". All null:
  NEITHER 99.6 %. One hot segment forced: NEITHER 78 % (BL) and 91 % (GR).
- Also seen, no rule change: in small catalogs T1 power drops when forcing is heavy (N = 200: 0.70 at f = 0.2, 0.32-0.62
  at f = 0.4); the refitted cascade model absorbs part of a strong forcing.

Segments whose status changes: T3 and T4 leave the decision table for every segment and are reported only. T2 stays,
but it is NOT TESTABLE for the hot group on v6.1 (GR has no isolated mainshock), so on v6.1 counts H-driven rests on T1
and the permitted claims (10.5) are limited to rate bursts beyond cascades. No segment gets a calibrated p.

### Code fix CF1 (2026-12-07, code error found before any real-data run): segment event ids in time order
Not an amendment: no rule changes. s1_common.make_seg kept the event ids of a segment (Seg.ids) in file order, while
the arrays of the segment (times, magnitudes, positions) are sorted by time. Control K6_families (section 11) maps the
v6.x families onto the events of a segment through these ids. On a file not sorted by time it therefore took the
sequences from the wrong events. v6.1 is not sorted by time: 462 of the 171,996 steps between its rows with a time go
backward (0.27 %; checked 2026-12-07). Outputs that used the old order: 0. The 12-05 dry runs
(/wd1/mdenolle_data/paper_plan/cascade_driven/s1/dryrun/run_fake*) ran K6_families with fake event ids that match no
v6.1 family, so K6 had no sequences there, and no real-data run exists.
- Fix: Seg.ids follow the time order of the segment arrays. Nothing else in make_seg changes.
- Test (test_s1_common.py; the test of A3 review findings C7 and F8 as a unit test): on a shuffled copy of the 12-05
  fake catalog, segment BL, the K6 member sets that are one true family are 159 of 159 with the fix and 0 of 134 with
  the code at 342ef82d (the reviewer's run: 158 of 158 and 0 of 119). The arrays are unchanged, and a file sorted by
  time gives the same ids before and after the fix.
- Found by the A3 author while drafting A3 (2026-12-07); separate commit, so that it stands whatever the PI decides
  on A3.

### Code fix CF2 (2026-12-07, code error found before any real-data run): T3 and T4 leave the decision table in the code
Not an amendment: A2 made T3 and T4 descriptive. They "are computed and reported for every segment and leave the
decision table of section 10". s1_decide.py applied this in one place only (levels()). In the code at 342ef82d, T3 and
T4 still:
- entered the Benjamini-Hochberg families of 9.1 together with T1 and T2, which changes the q of T1 and T2 calls;
- set REVERSED and SEPARATES, and so CONFLICTING, in the overall verdict of 10.2;
- entered the MIXED count of 10.2;
- entered the falsification rules of 10.3 through "the same in two of T2, T4";
- entered the block of H-cascade by a cold DRIVEN segment, and the UNDERPOWERED share of 10.2;
- entered the Holm set of 9.2.

Fix (s1_decide.py; the calls in s1_run.py and s1_power.group_oc pass the descriptive tests). A descriptive test gets
Benjamini-Hochberg families and a Holm set of its own, so its calls are still reported. It enters 0 of the 6 places
listed above. The T2-T4 clause of 10.3 applies only when T2 and T4 are both decision tests.

One reading for the PI to confirm. 9.1 names the families "T1-T4" and 9.2 "the Holm threshold over the four tests".
The fix reads both as "the decision tests" after A2: T1 and T2. The lead's fix list names the Benjamini-Hochberg
families (A3 review F3), not the Holm set. Holm over the four tests is the arm "CF2, Holm over four" below, a one-line
change in s1_decide.group_calls.

Test (test_s1_decide.py): the code at 342ef82d, called as the runner called it, against the fix, on 7 hand-built cases.
One is the reviewer's case (A3 review F3): T1 hot DRIVEN only (BL, GR p 0.001), T4 cold p 0.001 and hot p 0.99. The
verdict goes from REVERSED to SUPPORTS H-DRIVEN ONLY, and the BL T1 q from 0.002 to 0.001; T4 is still reported
REVERSED.

Group operating characteristics of 12.3, recomputed:
- Same replicates, seed 11, 2,000 draws per design. Run 2026-12-07 19:26-19:47 PST, 1.0 core-hour.
- Outputs in /wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/s1_v4b/a2_group_oc_rerun/.
- The code at 342ef82d reproduces the A2 table (synthetic/group_oc.csv) exactly. That table is not overwritten: it stays
  as computed.

| design | verdict | A2 (342ef82d) | CF2 | CF2, Holm over four |
|---|---|---|---|---|
| hot forced, cold null | SUPPORTS H-DRIVEN ONLY | 0.9675 | 0.998 | 0.998 |
| | NEITHER (UNDERPOWERED) | 0.0315 | 0 | 0 |
| | SUPPORTS BOTH | 0.001 | 0.001 | 0.001 |
| all forced | SUPPORTS H-DRIVEN ONLY | 0.814 | 0.781 | 0.781 |
| | MIXED | 0.155 | 0.219 | 0.219 |
| all null | NEITHER (UNDERPOWERED) | 0.9955 | 0.983 | 0.985 |
| | SUPPORTS H-DRIVEN ONLY | 0.003 | 0.0125 | 0.0105 |
| | REVERSED | 0.0005 | 0.0025 | 0.0025 |
| one hot forced (BL) | SUPPORTS H-DRIVEN ONLY | 0.2245 | 0.649 | 0.4845 |
| one hot forced (GR) | SUPPORTS H-DRIVEN ONLY | 0.085 | 0.5515 | 0.3285 |

What this changes in the A2 outcomes (no rule changes):
- The 12.3 statement stands. P(SEPARATES or SUPPORTS BOTH | hot forced, cold null) is 0.001 in each of the 3 arms, so at the
  v6.1 sizes H-cascade cannot be supported.
- The best reachable verdict is SUPPORTS H-DRIVEN ONLY. It still cannot tell "cold boundaries cascade" from "every
  boundary is driven": 78 % of draws give it when every segment is forced.
- With T3 and T4 out of the Holm set and of the UNDERPOWERED share, T1 alone carries H-driven more often:
  - one hot segment forced: NEITHER falls from 78 % (BL) and 91 % (GR) to 35 % and 45 %;
  - all null: SUPPORTS H-DRIVEN ONLY rises from 0.3 % to 1.25 % (1.05 % with Holm over four).
- The full table (23 design-verdict rows) is group_oc_compare.csv in the folder above.

### A3 (2026-12-07, before any v4B T1-T4 statistic): catalog v4B as an exploratory run
Drafted 18:03-18:42 PST; revised from 19:30 PST after three reviews.
Written by the interpretation specialist of study 20261207-v4b-downstream (ledger plan EL-020). This is a proposal:
the PI adopts or rejects it.

Trigger: the PI's request of 2026-12-07 (about 17:45 PST) to run the downstream analysis on catalog v4B while v6.3
is built. v6.2 is held and replaced by v6.3 (D-B162-D-B165). v6.3 needs more than 10 hours and then gate G2.

What v4B is:
- the catalog of Ian McBrearty: GENIE association, station terms, GraphDD relocation;
- file version 2, received 2026-12-06; unpublished and private;
- it keeps most of the GENIE detections of v4, adds new ones and drops some [N2].

A3 is the third amendment and the first one caused by a catalog change. Shared-cause note:
distill/runs/cascadia/20261207-v4b-downstream/plans/s3a_shared_cause.md. A3 is written so that it changes nothing of
the primary analysis.

Numbers:
- The v4B-derived numbers behind A3 are kept out of git (rules D5 and D6; D-B163: "v4B data stay out of Zenodo and out
  of the repository's code branches"). These are counts, offsets, md5 values and the n of checks.
- They are in /wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/s1_v4b/A3_numbers.md, cited
  here by key ([N1]-[N12]).
- The values the code needs are in A3_registry.json in the same folder.

A3.1 Status, label, claims, order.
- v4B is not the primary and not control K7. Section 3.1 still names v6.2. The PI re-declares the primary in writing
  before any real-data statistic (D-B123). v4B has passed neither G0 nor G2.
- A v4B run makes no paper claim:
  - it writes no claim of 10.5;
  - run_meta.json says status "exploratory: no paper claim (RULES A3.1)" and claim "none: exploratory (v4B), RULES
    A3.1";
  - the row that 10.5 would give under the primary's rules is kept under the key would_be_claim_if_primary only, not
    on a log line.
- Label: "exploratory (v4B), no paper claim (RULES A3)". It appears as a first column run_label in every table, a key
  run_label in every JSON file, and a prefix on every log line.
- No file name, log line or field of a v4B run says "primary". The main setting is named v4B_main: runs/v4B_main/,
  segments_v4B_main.csv, v4B_main_segment_calls.csv, v4B_main_group_calls.csv, v4B_main_contrasts.csv, and the log
  line "v4B_main verdict".
- Outputs go to the private study folder s1_v4b/ (runner default run_<input name>). They do not go into git, public
  pages, Zenodo, artifacts or outside services. The runner refuses an output folder inside a git work tree.
- Order (review C4):
  - Nobody computes a v4B count by segment at Mc until the PI has declared three things in writing: the catalog whose
    S1 result is the headline of the paper; the fallback if v6.3 fails G2; and whether v4B can ever be promoted to the
    primary. This covers the characterization of v4B by segment, S1 scoping counts, Mc_s or Mc_C on v4B, and the
    runner's mc_table.
  - Such counts are irreversible exposure. They show the sizes that decide which verdicts are reachable (A3.10), so
    they can steer the choice of the headline catalog. Once made, they are a v4B result under section 15.
- Steps of a v4B run, in order:
  1. A3 reviewed (three reviews, 2026-12-07; A3.11) and committed.
  2. The runner input rebuilt by the committed script (A3.7).
  3. A dry run on a marked fake catalog in the v4B layout (A3.7).
  4. The PI's three declarations above.
  5. The PI's go: an adopted decision of the decision log that names S1 and v4B (A3.7).
  6. The PI's answer to escalation EL-021 (plugin rule CONSTITUTION A2, two-sided physical bounds: v4B events above the
     surface; S1 is a downstream use).
  7. The steps of 13.5, in order.

A3.2 Event set E0 on v4B (3.2, for the v4B run only).
The runner input is built by s1_v4b_input.py from the ingest table of the study (ingest/v4B_events.parquet). The script
drops no row and changes no value. It refuses a table that:
- lost a row, moved a hypocentre or changed a magnitude;
- moved origin times other than the documented +1 day fixes (utils/fix_catalog_v4.py; their number is in the
  registry);
- carries a region label outside the 11 v6.1 labels;
- misses a joined v6.1 flag in event_flag_v4b;
- assigns a segment other than pb_common.assign_segments.

It carries the v4B pick counts Num_p_picks and Num_s_picks as n_p_picks and n_s_picks, and refuses negative or
non-integer counts.

The loader (s1_common.load_events) then applies these rules:
- Located: every v4B row has a hypocentre (loc_source "v4B"). This rule removes no row.
- Non-earthquakes: rows with a non-empty event_flag_v4b are removed [N6]. The flag is the union of the rule-based flags
  that the ingest applies to every v4B row (D-B108 Mount St Helens test signal, D-B071 Texada, ANSS explosion match)
  and the joined v6.1 event_flag.
- Quality, a v4B-native rule (review S1; FIXLIST item 6), kept: n_p_picks + n_s_picks >= 6.
  - Source: the v6.1 tier definition. v6.1 rates tier D every event located with 5 phases or fewer (one degree of
    freedom, D-B066), and its E0 keeps tiers A-C (workflow/08_relocation/a2_build_catalog.py, function tier;
    data/catalog_v6/v6.1/README_v6.1.md, column tier). v4B has pick counts but no azimuthal gap and no error ellipse.
    The pick-count part of the v6.1 rule is therefore the rule here; tier C's other conditions (h_max <= 15 km, gap
    <= 300 degrees) have no v4B counterpart.
  - The rule is fixed from the v6.1 definition, not tuned on v4B data. How many rows it removes was not computed for
    A3 [N6].
  - The analogy is close, not exact. v4B's counts are GENIE associations used by GraphDD, while v6.1's nphs counts the
    phases NonLinLoc used.
  - The project's v4 quality flag (at least 4 P and 4 S picks: atlas, v51_swarms.py) is not part of the v6.1 tier rule
    and is not used.
- Quality controls (A3.8):
  - K4_noqc: no quality filter (the E0 of the 18:42 draft);
  - K4_tierAB on v4B: n_p_picks + n_s_picks >= 8, the v6.1 tier-B floor;
  - K4_v61tierABC: the joined v6.1 tier A-C. v61_tier rates the v6.1 NonLinLoc location of the same detection, not
    v4B's GraphDD location, and events new in v4B have none.
- Waveform-review set P1: joined rows whose v61_review_problems contains "P1" are removed [N6]. New events were not
  reviewed ("not evaluated") and stay.
- review_not_earthquake: a joined v6.1 value True removes the row; new events stay. v6.1 sets this flag on 0 of its
  172,342 rows, so at present the rule removes no row.
- Magnitude: rows without a finite v4B magnitude are not targets (K16 adds them as triggers at Mc) [N6]. In v6.1,
  108,707 of the 135,317 flag-passing events (80.3 %) have one.
- Above the surface: these events stay in E0 with their flag; no test reads depth.
  - Control K4_no_above_surface removes the rows that any of the three v4B above-surface flags of the ingest marks:
    above_surface_R1 (depth read below sea level, the assumed datum), above_surface_R2 (depth read below the local
    surface) and above_surface_R1_er01m (the below-sea-level reading of the ingest check above_surface_er01m_bsl) [N4].
  - The union is wider than EL-021 on purpose. The v4B depth datum is not documented, and the control that removes
    more is the harder one.
  - v6.1's own flag (v61_above_surface) is not used.
- New events (raw_ID not in v4): in E0 under these rules; out in K4_v61tierABC and K_shared.
- Segments: the 3.3 rule unchanged, recomputed from v4B epicentres with the ingest region label.
  - The rule reads depth in one place. An "Other onshore" event more than 10 km above Slab2, or outside Slab2, is crust
    (OC), not GS. On v4B that depth is not gated.
  - The runner input carries v4B depth as read below sea level (reading R1).
  - An event above the surface or with no depth goes to OC, so the depth datum and K4_no_above_surface move GS
    membership. The seismology review (test T-B, finding S13) found no other S1 segment that depends on depth.

A3.3 Magnitudes (3.5 on v4B).
- One scale per analysis: the v4B magnitude only. No v6.1 magnitude (v61_M, tensor substitutions) enters a v4B run,
  and v4B and v6.1 magnitudes are not compared through Mc or counts.
- The v4B scale is undocumented. Its offset to the project's references depends on recording class and magnitude
  [N8]:
  - regional moment tensors: close for events with land picks; v4B below Mw for the few ocean-bottom-only events;
  - ComCat offshore: v4B above it at M 2.5-3.5 for ocean-bottom-only events, below it at M 3.5 and above for events
    without near land picks;
  - Blanco: close to the local ocean-bottom scales of Lange et al. (2026) and Ren et al. (2023), with an along-strike
    drift against Lange. The drift is in v4B: v6.1 against Lange is flat along strike;
  - v6.1 ML: v4B above it on ridges and transforms, near it onshore;
  - Explorer, Sovanco and Explorer Ridge: at Nootka v4B differs from the Hutchinson ML of land-only events.
- The local ocean-bottom scales are not a moment reference above Ml 3 (published numbers):
  - Ren et al. (2023, section 3.3): their Ml is 0.73 above the NEIC ML (9 events), and their Mw is 0.46 below the NEIC
    value (3 events).
  - Lange et al. (2026) data release (Zenodo 16879726; computed by the seismology reviewer of A3, test T-A): local
    Ml - Mw is -0.2 to 0.0 at Ml 1.5-3.0, +0.2 at Ml 3.0-3.5, +0.5 at Ml 3.5-4.0 and +0.7 above Ml 4.0.
  - So "Ml close to their own Mw" holds only below Ml 3.
- Explorer: the Canadian ML is 0.62 +/- 0.08 below Mw on oceanic paths (Ristau 2004, section 4.3.3).
- The literature agent of this study rates the Blanco offset as unsettled (ledger EL-022). The Explorer offset is
  unsettled too.
- Reading in the v4B run: M is read as Mw (M_type "Mw"). Moment comes from M directly; the D-B146 conversion is not
  applied.
  - Support: only the regional tensors of events with land picks [N8].
  - Above Ml 3, no reference supports the reading for ocean-bottom-only events. The tensors put v4B below Mw there
    [N8], while the local Ml that v4B follows offshore lies above the local Mw. The moment of the largest offshore
    events may therefore be read too high or too low.
  - Small offshore events (below Mw 3.3) have no moment reference.
  - The ML reading (D-B146; Deichmann 2017, Munafo et al. 2016, derived for land-network ML) raises every event below
    M 3 (an M 1.5 event gets Mw = 3 + (2/3)(1.5 - 3) = 2.0) and leaves events above M 3 unchanged. On a scale that
    sits above the regional ML offshore [N8], it counts the small-magnitude correction twice.
- K3 on v4B (all verdict-inert, A3.8):
  - ML reading, small events: K3_ml_only (D-B146: s = 2/3, M_t = 3.0); K3_s060, K3_s075, K3_Mt25 and K3_Mt40 apply
    their conversion to the ML reading. With M_t = 3.0 they do not move the moment of the events above M 3, which
    dominate sequence moment.
  - Recording class, large events, on the ocean-bottom segments AX, JR, EN, EXR, SOV, GR and BL only
    (s1_common.OBS_SEGMENTS; the per-event class is not in the runner input). The offset is 0 at M 2.0 and linear in M
    below M_t, as s1_tests.mw_from_m allows (that code is unchanged).
    - K3_obs_hi: up to +0.6 at M >= 3.5 (s = 1.4, M_t = 3.5, d = +0.6; the size of Ristau's 0.62).
    - K3_obs_lo: down to -0.7 at M >= 4.0 (s = 0.65, M_t = 4.0, d = -0.7; Lange's Ml - Mw above Ml 4). It also raises
      events below M 2.0 a little (+0.18 at M 1.5).
    - The two bracket the tensor offset of ocean-bottom-only events [N8]. The other segments keep the main reading.
  - The absolute effective stress drop of T3 on v4B is reported only as the range over the main reading and the K3
    controls (review S5).
- What the reading changes: the moment only, that is T3 (effective stress drop) and the T4 statistic f_M. Both are
  descriptive since A2.
  - T1, T2, Mc, 3.7 and K17 read M on v4B's scale under any reading.
  - One more path reads raw M: the offspring distance scale of the null catalogs (s1_tests.kernel_d, Wells and
    Coppersmith 1994). On v4B's scale it is larger for the same ridge event than on v6.1's. It moves T2 null positions
    for large events only, against T2 windows of 10-20 km.
  - The reading cannot change a segment call or a verdict.
- Limitation, stated and not corrected: the offset between v4B's scale and moment varies with recording class,
  magnitude and deployment [N8]. Its effects:
  - (a) Uniform run. One Mc_C in v4B units admits ocean-bottom-only events at a smaller physical size than land-tied
    events. The hot ocean-bottom segments (BL, GR) therefore enter at a smaller physical size than the partly
    land-tied cold segments (MFZ, MTJ, GS). At b = 1 they gain events per unit physical rate, and the hot-cold
    asymmetry in power that A2 measured changes in a direction not known. The nearest control is K1_group_mc (a
    separate uniform Mc per group). A physical-scale Mc is not run.
  - (b) T2. The mainshock rule (Mc + 1.5) spans different physical magnitude ranges at BL (ocean-bottom) and at MFZ
    (partly land-tied). The BL-MFZ transform pair of 10.5 then compares unlike ranges, and foreshock shares grow with
    the range scanned (McGuire et al. 2005). The v4B report gives the magnitude range of each side.
  - (c) 3.7. After a large event that v4B under-reads by delta, the incomplete interval is shorter by a factor
    10^(delta/0.75), and an event read below M 4.5 gets none. Around the large Blanco sequences (2012-10, 2015-06),
    early aftershocks may then fall inside the fitted window. A1 showed that the handling of this rule moves T2-T4
    rates.
  - (d) Mixed segments (GP, MFZ, MTJ) change level between deployments. The per-epoch background absorbs part of it;
    K18 (one epoch) does not.
- Magnitude error: v4B gives none. sigma_M is the runner default 0.2, reported only (A1: no error is added to null
  catalogs).

A3.4 Mc on v4B. Rule 3.4 is unchanged and applied to the v4B E0 magnitudes:
- MAXC + 0.2 per station epoch;
- Mc_C over the evidence candidates with >= 200 events;
- the uniform or segment choice per test.

The runner computes it at run time, after the order of A3.1. The v6.1 planning values of 3.4, and the consequences
written there for v6.1, do not carry over. No v4B Mc or count by segment was computed for A3.

A3.5 Location error (3.6 on v4B).
- The v4B column spatial_sigma(m) is not used. It equals v4's value on the shared detections, as does detection_value
  [N7]: it is a GENIE association quantity, not a GraphDD relocation error. v4B has no error ellipse.
- Rule (3.6, which takes the median at the run's Mc): each v4B event takes the v6.1 median sigma_loc of its segment
  from planning_table.csv (commit 04bfadd0, seen in section 15):
  - in the segment run, column sigma_loc_med_Mcs: AX 0.36, JR 2.53, EXR 1.39, GR 0.99, BL 0.92, MSH 0.25, GP 0.52,
    MFZ 0.70, MTJ 0.58, GS 0.50, EXP 1.26, JP 0.98 km. EN and SOV have no value (too few v6.1 events at Mc_s): their
    tests use the Mc_C value, and their q95_ref lookup is NOT COMPUTABLE;
  - in the uniform run (and K1_group_mc), column sigma_loc_med_McC: AX 0.24, JR 2.25, EN 3.07, EXR 1.37, GR 0.99,
    BL 0.81, SOV 1.30, MSH 0.09, GP 0.50, MFZ 0.62, MTJ 0.55, GS 0.44, EXP 1.31, JP 0.98 km;
  - copies: s1_common.SIGMA_LOC_V4B_MCS and SIGMA_LOC_V4B; a test checks them against the file;
  - null catalogs add N(0, sigma^2) per coordinate with that sigma (4.3). T3 subtracts sigma^2 (7).
- GraphDD relative errors are probably smaller than v6.1's absolute NonLinLoc errors. K5 x0.5 is the side expected
  for a relative relocation. If v4B errors are smaller, T3 and T4 on v4B lean toward cascade (review S10).
- q95_ref (9.1), code unchanged. The replicates at f_ref = 0.05 exist only at h = 1.3 km, so s1_power.q95_ref gives no
  threshold when a segment's sigma exceeds 1.3 km.
  - Without a threshold: JR, EN and EXR in both runs; EXP in the uniform run (1.31 km); SOV in the segment run (no
    value).
  - With a threshold: EXP in the segment run (1.26 km) and SOV in the uniform run (1.30 km).
  - K5: under x2, segments above 0.65 km lose the threshold; under x0.5, JR, EXR and EXP get one.
- A missing threshold is NOT COMPUTABLE for that call (column q95_status), never a pass.
  - The out-group condition of 10.5, "EXP not CASCADE-CONSISTENT in T1", is met only when EXP has a T1 call with a
    threshold and that call is not CASCADE-CONSISTENT. EXP without a call or without a threshold is NOT COMPUTABLE and
    does not meet it (run_meta key exp_condition_10_5).
  - A v4B run makes no 10.5 claim in any case (A3.1). This rule keeps the would-be row honest.
  - The same defect of the primary's rules (review C6, S9, F4) goes to the PI; it is not changed here.
- Asymmetry (review F4). T1 reads no location: T1 rejection at N = 1,000 is the same at h = 0.7, 1.3 and 2.5 km
  (point-process review, test 2). The sigma condition therefore does nothing statistically for T1, yet it decides
  calls. JR, EN and EXR can be DRIVEN in T1 but never CASCADE-CONSISTENT. In T1 they can only push away from REVERSED
  and from "H-driven falsified".
- T2 reads epicentral distances of 10-20 km and the 20-km isolation radius. Against these, sigma is 0.09-1.31 km in
  the segments other than JR, EN and EXR.

A3.6 Origin times. v4B origin times are later than origin times refitted to our picks [N9]. The delay is a fraction
of a second to seconds, shared by the events of a tile, with a spread of a fraction of a second. They are not
corrected: no value is moved. At the resolution of the tests this does not matter:
- a delay shared by the events of a segment changes no inter-event time, and the spread changes one by at most that
  spread;
- T1 windows are 1 hour (3,600 s) to 60 days. Recording gaps, station epochs, windows and K8 intervals are calendar
  days;
- T2: a foreshock must come at least 10 s before its mainshock, so only a pair whose time difference lies within the
  spread of 10 s can cross that line. The isolation window is 30 days; the aftershock count of N_f/N_a uses 1 hour;
- the ETAS c has a lower bound of 1e-5 day (0.86 s). A fit at that bound is flagged (4.1). For v4B the report puts
  this note next to such a flag;
- the nearest-neighbour clustering (4.4) uses times in years. Two events within the spread of each other may swap
  order.

A3.7 Runner inputs, md5 values and guards.
- Source: data/catalog_v4B/Cascadia_relocated_file_ver_2.csv of the main tree. Its md5 and row count are in
  A3_registry.json [N1].
- Runner input: s1_v4b/input/v4B_s1_input.csv, written by s1_v4b_input.py after the A3 commit by the committed
  script. Next to it: MD5SUMS (input, source, ingest table) and input_meta.json. input_meta.json holds the commit, the
  flag script_uncommitted for the whole folder workflow/12_cascade_driven, and the registry md5.
- The trial build of 18:31 by the uncommitted script (s1_v4b/input_trial/) is withdrawn [N10]:
  - it lacks the pick counts;
  - the lead deletes it after the A3 commit;
  - the runner refuses its md5 (A3_registry.json, withdrawn_inputs).
- No md5 is kept in the code. A real v4B run refuses in s1_run.py itself (not only in run_s1.sh) unless all of these
  hold:
  - the catalog is s1_v4b/input/v4B_s1_input.csv, and its md5 equals the entry of s1_v4b/input/MD5SUMS;
  - input_meta.json says script_uncommitted false and names the runner's HEAD as code_commit. Any later commit needs a
    rebuild, which takes seconds; the md5 stays the same if nothing changed;
  - the source on disk has the registry md5, and the row counts agree;
  - --pi-decision is a header of the decision log (/home/mdenolle/wt_tomo_res/workflow/10_tomography/DECISIONS.md,
    read only) marked "(adopted ..., PI)", and the entry names S1 and v4B;
  - the output folder is outside git;
  - the md5 is not a withdrawn input.
- A dry run refuses, in s1_run.py itself, a file that fails any of these:
  - it carries the fake marker column (fake_marker, same value on every row) and its sidecar <file>.fake.json (fake:
    true and the file's md5), both written by s1_fake_catalog.py;
  - its name contains "fake";
  - it has no input_meta.json next to it;
  - its md5 is not a registered real input (the v4B registry and input folders, the v6.1 release MD5SUMS).
  The guard stops a mistaken run, not a forgery.
- A file without the column catalog_version that carries v4B columns, a loc_source "v4B" or a v4B md5 is refused.
  Without this check it would run as a v6 catalog, without the A3 checks (review case D).
- run_s1.sh calls s1_run.py --preflight-only before it writes a folder or a log line.
- If the ingest table changes after the commit, the lead rebuilds the input with the committed script and writes its
  md5 as a dated line under N10 of A3_numbers.md, with the reason, before any run. A change of s1_v4b_input.py or of
  the loader is a new amendment.

A3.8 Controls on v4B (section 11 as it applies).
- K7 (v6.1) is not run in a v4B run. It is the mandatory control of the primary, and running it computes T1-T4 on
  v6.1. On v4B, FRAGILE (10.4) has K8 as its one mandatory control; K7 is listed as not run.
- K6_families: the v6.1 family file is keyed by v6.1 ids and is not used. K6 runs only with a v4B family file keyed by
  the runner-input ID; the runner refuses a file with less than 99 % of its ids in the input. Otherwise K6 is listed as
  not run. A v4B family file and its swarm summary are listed in section 15 when made, with the md5 recorded before
  the S1 run (review C15).
- K4_tierAB on v4B: n_p_picks + n_s_picks >= 8 (A3.2).
- Added for v4B, counted in the 20 % rule of 10.4:
  - K4_noqc: no quality filter;
  - K4_v61tierABC: joined v6.1 tier A-C;
  - K4_no_above_surface;
  - K_shared: E0 limited to the detections shared with v6.1, that is the events with a joined v6.1 row; new events
    out; the quality rule kept (review S8).
- Added for v4B: K3_obs_hi and K3_obs_lo (A3.3).
- Verdict-inert on v4B (s1_run.V4B_INERT; reviews F5, C13):
  - K3_ml_only, K3_s060, K3_s075, K3_Mt25, K3_Mt40, K3_obs_hi and K3_obs_lo reach the moment only (T3, f_M);
  - K6_eta_minus, K6_eta_plus, K6_df10, K6_df13 and K6_df20 reach the clustering only (T3, T4).
  - In T1 and T2 these 12 controls differ from the main setting by Monte Carlo seeds only.
  - They run and are reported (column verdict_inert_A3). They leave the 20 % denominator of 10.4 for the v4B run.
  - run_meta.json also gives FRAGILE with them (fragile_with_inert_controls) and the size of the denominator.
  - The same question for the primary goes to the PI.
- Seed spread (review F7), a diagnostic that changes no call:
  - Selected: every v4B call, in all four tests, whose p lies within 2 SD of a call threshold. The thresholds are the
    Benjamini-Hochberg comparator 0.05 x rank / m of its family (DRIVEN) and max(0.10, q95_ref) (CASCADE-CONSISTENT).
  - SD: p sqrt((1 - p)/20) for a sequentially stopped T1, sqrt(p(1 - p)/B) otherwise.
  - Each such segment is rerun with two more seeds. They are numpy seed sequences [4.7 seed, 0xF7, j], j = 1 and 2,
    disjoint from the integer seeds of 4.7.
  - seed_spread.csv gives the three p-values and whether a new one crosses the threshold.
- New and missing events (review S8), a diagnostic, not a call:
  - For each T1 window above the 95th percentile of the null maximum (main setting, both runs),
    t1_windows_new_missing.csv gives the events in the window and the new v4B events of that segment and window (all,
    and at or above Mc).
  - It also gives the v4 events missing from v4B in that segment and window: v6.1 rows whose raw_ID is not in v4B, at
    the v6.1 hypocentre (or else the v4 one), any magnitude.
  - A dry run does not read v6.1, so its missing column is empty.
- K8: the calendar intervals of section 11, unchanged (v6.1 family starts; the same detections).
- K1, K2, K5 and K9-K18: unchanged.
- Each control runs its own calibration check (D-B127).

A3.9 What A3 does not change.
- No threshold, test, null, decision rule, window, testability floor, q95_ref rule, seed rule, group, K8 date or
  synthetic-study result of sections 3-12 changes, for the primary.
- The order of section 13 for the primary stands. D-B140-D-B149 stay proposed.
- A3 changes the runner for every catalog in two places. Both are guards, and neither changes a statistic:
  - a dry run reads marked fake files only;
  - a file that looks like v4B without catalog_version is refused.
- File names of a v6 run are unchanged.
- Segments whose status changes: 0 for the primary. In a v4B run the runner computes segment statuses from v4B counts.

A3.10 Power. There is no new synthetic study: A3 changes no test code. The runner reads power and q95_ref from the A2
tables at v4B sizes. The mechanism, stated for the PI before any decision (review F2):
- At the v6.1 sizes and at larger cold sizes, H-cascade support is set by T2, not by the T1 threshold.
  - 10.2 makes H-cascade "supported" need T2 support whenever T2 is usable for 2 or more cold segments.
  - T2's q95_ref stays at 0.86-0.96 (review F2): 0.936 at 20 mainshocks, 0.932 at 28, 0.861 at 55.
  - Larger cold segments have more mainshocks, so T2 becomes usable and its bar stays near p = 0.9.
- Point-process review test 3 (s1_v4b/reviews/pp_test_oc_sizes.py and pp_test_oc_sizes_output.txt). Code at
  342ef82d, T3 and T4 descriptive, K8 not modelled; hot BL and GR forced at f = 0.2, cold segments drawn from S0.
  P(H-cascade supported | hot forced, cold null):
  - 0.001 at the v6.1 sizes;
  - 0.015 with the 4 cold segments at 1,000 events each (28 mainshocks);
  - 0.049 at 2,000 events (55 mainshocks);
  - 0.63-0.67 ("supported by T1 only") only if T2 is not usable for the cold group, that is fewer than 2 cold
    segments with 10 or more mainshocks.
- The T1 threshold does fall with size: q95_ref 0.95 at 200 events, 0.87 at 400, 0.67 at 700, 0.43 at 1,000 and
  0.0099 at 2,000. It binds only when T2 drops out.
- Scale. The v4B offset between ocean and land [N8] works against reaching large sizes in the land-recorded cold
  segments: a uniform Mc_C set by offshore segments sits higher in physical terms for MFZ, MTJ and GS, and they lose
  events (A3.3 a).
- Magnitude completeness raises counts by at most the ratio of the shares with a magnitude: [N6] for v4B against
  80.3 % for v6.1.
- The test used the code at 342ef82d. CF2 removes the block of H-cascade by a cold DRIVEN T4, which can only raise
  these values. The test was not rerun on the CF2 code.
- Calibration carried over (seismology review, test T-C). Pure cascades with a v4B-like along-strike magnitude drift
  [N8] gave T1 false alarms in 5 of 61 catalogs, against 4 of 60 without the drift, at N = 1,000 (limit 0.106).
  - The A2 calibration therefore carries over for T1 at N = 1,000 only.
  - Not tested: T2, N = 2,000, and the drift combined with the recording-class offset.

A3.11 Reviews before the commit.
- Three fresh reviewers read A3 and the runner diff on 2026-12-07:
  - circularity: NOT READY;
  - point-process statistics: READY AFTER FIXES;
  - swarm and transform seismology: READY AFTER FIXES.
- The reviews and the lead's consolidated list are in s1_v4b/reviews/ (FIXLIST.md).
- This revision (from 19:30 PST) answers Part 1 of that list.
- Part 2 is the code fixes CF1 and CF2 (above, each in its own commit).
- Part 3 goes to the PI from the lead: defects of the primary rules, namely the A2 calibration at the real sizes (F1),
  a missing threshold in the 10.5 out-group condition (C6, S9, F4), and freezing the v6.3 magnitude chain (S14).
- The lead writes the outcome of any second review here.

A3.12 Runner. Files that change:
- s1_v4b_input.py (new);
- s1_common.py: loader branch with the quality rule and the K4_noqc and K_shared options, the two sigma tables, the
  recording class, the fake marker, the label;
- s1_run.py: label and main-setting name, guards, A3 controls, the inert list, seed spread, the T1-window diagnostic,
  the out-group condition, q95_status, no claim;
- run_s1.sh: private output folder, label, preflight first;
- s1_fake_catalog.py: --layout v4b, and the fake marker and sidecar in both layouts;
- test_s1_v4b.py (new): 16 tests on fake data.

s1_tests.py, s1_etas.py and the synthetic-study code are unchanged. s1_decide.py and s1_power.py change only by CF2.

### Code fix CF3 (2026-12-07 23:00 PST, found before any real-data run): the PI's go line, options D and E, labels
The PI's go is one explicit line; option D runs AX and MSH only; option E is refused; the log lines of a v4B run carry
the run label, warnings, subprocess output and error lines included.
Not an amendment: no rule changes. Sources: findings N1 and N2 of the circularity re-check at 450e0c35
(s1_v4b/reviews/review_circularity.md), and the v4B-layout dry run of ledger EL-031, where 173 of 782 log lines had
no run label. Fake data and scratch decision logs only; no v4B file was read.

1. The PI's go (A3.1 steps 4 and 5; A3.7). At 450e0c35 the runner took as the go any entry adopted by the PI whose
   text contains "S1" and "v4B". An adopted entry for option (a) of section 15 ("no real-data v4B run before the
   primary") would have unlocked a full real run (review case B4). Options (d) and (e) unlocked the same full,
   unsealed run. The three declarations of A3.1 were not checked.
   Fix (s1_run.pi_go). --pi-decision must head an entry of the decision log marked "(adopted ..., PI)". The entry
   runs from its header to the next header of level 1-3. It must hold:
   - exactly one GO line, on a line of its own, optionally as a list item ("- "):
     `S1-v4B: GO option=B`
     or
     `S1-v4B: GO option=D`
     The key, the word GO, "option=" and the letter are written exactly so. Any other line of the entry that
     mentions "S1-v4B:", in any case or spacing, counts as a second GO line.
   - exactly one line for each of the three declarations of A3.1, each with a value, in the same form:
     `S1-headline: <the catalog whose S1 result is the headline of the paper>`
     `S1-fallback: <what S1 does if v6.3 fails G2>`
     `v4B-promotion: <whether v4B can ever be promoted to the primary>`
     The runner copies the values into run_meta.json (pi_go.declarations); it does not interpret them.
   Refused, before any output:
   - no GO line, or more than one;
   - a GO line in any other form: "S1-v4B: STOP", lower case, extra words, "option=B, D";
   - option A (no real-data run before the primary);
   - option C (v4B as the primary: a re-declaration under D-B123, not an exploratory A3 run);
   - option E (item 3) and any other letter;
   - a declaration missing, empty or written twice;
   - an entry not adopted by the PI (proposed, or adopted by someone else);
   - an entry whose header says it is superseded, revoked or withdrawn, or that another header supersedes, revokes,
     withdraws or replaces;
   - a decision id that heads two entries;
   - a later entry of the log with an "S1-v4B:" line, in any form: the go must be the last such entry, so a later
     stop wins.
2. Option D (section 15, option (d)): the run is restricted to the known-answer segments AX and MSH in the main
   setting, the controls, the calibration checks and the seed spread. mc_table.csv keeps the rows of AX and
   MSH only. run_meta.json records pi_go: the decision, the option, the segments, the declarations and the GO line.
   What an option-D run still uses from other segments:
   - Mc_C (3.4) is the largest Mc over the evidence candidates. The uniform run of AX and MSH uses it, and the Mc_C
     column of mc_table.csv shows it: one number derived from other segments.
   - The run chosen per test (3.4) needs the testable evidence segments. Without them the code takes the segment run
     (its rule when a group has fewer than 2 testable segments). The 9.4 known-answer call of an option-D run is
     therefore made on the segment run. Both runs of AX and MSH are in segments_v4B_main.csv.
   - The station-operation inventory (3.3: serving stations, gaps and epochs per segment; no event count) is written
     for the 14 segments, as before.
   A run folder made under one option refuses a resume under the other. A dry run takes the option from
   --dry-run-option B or D (default B). The flag is accepted only with --dry-run on a v4B-layout catalog; a real run
   takes its option from the GO line only.
3. Option E (sealed run; review N2) is not built. This runner has no sealed mode. It prints progress, the main
   verdict and the control verdicts to the terminal and to run_s1.log while it runs, so its output cannot stay
   unread. The runner refuses option E and says so. Option E leaves the PI question (the lead rewrites Q3).
4. The run label on the log lines of a v4B run (A3.1; EL-031):
   - Python warnings go through a handler that prefixes the label;
   - the output of the s1_epochs.py subprocess is captured and printed with the label, its failure message too;
   - the commit line of run_s1.sh carries the label;
   - the message or traceback that ends a failed run carries the label (s1_run.labelled).
   A v6 run is unchanged: no label.

The bullet of A3.7 "the entry names S1 and v4B" and step 5 of A3.1 are read with this format.

Tests (test_s1_v4b.py; fake data and scratch decision logs; the real log is read only, not written):
- test_cf3_pi_go: B4 as the review wrote it (an adopted entry naming S1 and v4B, no GO line) and with a GO line for
  option A; options C, E and an unknown letter; a stop line, malformed lines and two GO lines; a declaration missing,
  empty or doubled; a proposed entry, an entry adopted by the lead, a superseded entry, a later entry with a GO or
  stop line, a doubled header: refused. A well-formed option B and option D: accepted, with their segments.
- test_cf3_option_d_segments: option D keeps AX and MSH only, in both runs and in mc_table rows; the decision code
  runs on them (tiny Monte Carlo sizes).
- test_cf3_cli: --dry-run-option refused without --dry-run; option E not accepted.
- test_cf3_error_lines_labelled: the ending message and the traceback of a failed v4B run carry the label; a v6 run
  is unchanged.
- test_pi_decision_ids and test_real_run_preflight now use a well-formed entry.
Results, 2026-12-07 23:03 PST: test_s1_v4b.py 20 of 20 OK, test_s1_decide.py 22 of 22 OK, test_s1_common.py 1 of 1 OK.

### Code fix CF4 (2026-12-08 06:32 PST, found before any real-data run): exact magnitude bins; K1 as section 11 writes it
Proposal P-16, adopted by the PI on 2026-12-08 (ledger EL-054) with P-10 option 2 (CF5) before any S1 run. Not an
amendment: no rule changes; the code now does what 3.4 and section 11 say. Found by the S1 verifier of the v4B
scoping (ledger EL-047): its recount from the rules text disagreed with the runner where magnitudes on a tenth
decided the mode (its counts are private, as v4B is). Synthetic magnitudes and the v6.1 planning catalog only; no v4B
file was read for CF4.

1. Magnitude bins of the Mc estimator (3.4: maximum curvature + 0.2, 0.1-unit bins). The code binned magnitudes with
   the float edges np.arange(-2, 8, 0.1). 98 of these 100 edges lie above the decimal tenth they stand for (2.6 is
   2.600000000000004), so every magnitude written on a tenth went in the bin below. Where two bins held nearly the
   same count, this moved the mode, and Mc_s or Mc_C, by 0.1 or more.
   Fix (s1_common.tenth_bin, s1_common.mc_maxc): bin k holds k/10 <= M < (k+1)/10, computed as floor(10 M + 1e-6), so
   a magnitude on a tenth goes in the upper bin and a magnitude within 1e-7 below a tenth (2.9999999999) counts as on
   it. The range is -2.0 <= M < 8.0; before CF4 the top bin closed at 7.9, as np.arange(-2, 8, 0.1) gives 99 bins
   (corrected in CF4b, review F4). Ties: when two bins hold the same count, the mode is the lower bin (np.argmax takes
   the first maximum), as before CF4. This is what the code does; 3.4 does not say it. On v6.1, breaking ties upward
   would change Mc_s of JR (1.95 to 2.05) and EXR (2.05 to 2.25) only, both below N1_min (CF4b, review F7). Mc keeps
   the float value of the old lower edge (s1_common.MC_EDGES), so Mc is bit-identical wherever the mode bin does not
   change.
   s1_inventory.py (the planning inventory) now imports the same function; it had its own copy of the old code.
   Not changed: the selections M >= Mc, M >= Mc + 1.5 and the isolation rule already allow 1e-9 below the threshold;
   the T3 classes floor(Mw_cum / 0.5) (s1_tests, MW_BIN) bin the cumulative Mw of a sequence of at least NMIN_T3
   events, a sum of moments that lands on a multiple of 0.5 by chance only, and T3 is descriptive (A2).
2. K1_mc_plus. Section 11 writes "K1 completeness: Mc_C + 0.3". The code added 0.3 to Mc_C in the uniform run and to
   each Mc_s in the segment run. Fix (s1_run.Setting.mc_of): the uniform run of K1_mc_plus uses Mc_C + 0.3; its
   segment run keeps each Mc_s. Reading, for the reviewers: "Mc_C + 0.3" names the uniform Mc, and section 11 lists
   "the other of the two runs of 3.4" as a separate part of K1, so the segment run is not part of the + 0.3 control.
   Consequences: the segment run of K1_mc_plus repeats the main setting's segment run with other seeds (run index
   10 + 2i), so where the segment run is primary for a test (T2 on v6.1 at the planning sizes), K1_mc_plus checks
   that test against Monte Carlo seeds only. K1_group_mc is unchanged.
3. Effect on the v6.3 primary path (the same code serves it). On the v6.1 planning catalog (E0, 108,707 events with a
   magnitude; checked 2026-12-08 06:32 PST), 1,089 magnitudes (1.0 %) sit on a tenth. With CF4, Mc_s changes in 2 of
   the 12 segments that have one:
   - MFZ: 1.95 to 2.15 (events >= Mc_s outside gaps 652 to 356);
   - GS: 1.45 to 1.55 (1,815 to 1,376).
   Mc_C stays 2.15, so the uniform run does not change. At the same code (ef806ae0), MFZ goes from 643 targets and
   16 isolated mainshocks at Mc_s 1.95 to 353 and 11 at 2.15, 1 above the T2 floor of 10 (section 6), and GS from
   1,802 and 43 at 1.45 to 1,365 and 37 at 1.55 (corrected in CF4b, review F2; the 11 and 40 of the 3.4 planning table
   come from the code at 04bfadd0). T1 and T2 stay testable in both segments at the planning sizes. The planning table
   of 3.4 is not rewritten: the v6.3 values replace it. s1_power.PLAN and SIGMA and s1_common.SIGMA_LOC_V4B_MCS still
   hold the pre-CF4 v6.1 planning values (MFZ N_s 652, 11 mainshocks, sigma_loc 0.70 km; GS 1,815, 40 and 0.50 km; at
   the CF4 Mc_s the v6.1 sigma_loc medians are 0.62 and 0.49 km). The CF4 reviewer recomputed A2 from the committed
   replicates with the CF4 sizes: the A2 outcomes are the same in 4 of 4 size variants, and the group shares of 12.3
   move by at most 0.002 over 22 rows (P(SEPARATES or SUPPORTS BOTH | hot forced, cold null) 0.001 to 0.002, below
   0.5), so the 12.3 statement stands (CF4b, review F3). The runner reads 0 of these constants on the v6.1 and v6.3
   path; the v4B path reads SIGMA_LOC_V4B_MCS (A3.5). One estimator flip of 0.2 from
   about 1 % of magnitudes shows how close the maximum-curvature mode can be to a tie in one epoch; the runner applies
   the rule as written, and the Mc controls (K1) stay the check on it.
Tests (test_s1_common.py; synthetic magnitudes):
- test_cf4_tenth_bins: 0.3, 4.85, 2.9999999999, -0.1, 2.6, 2.95, 0.0, -2.0, 2.9999994 and 7.95 go in bins 3, 48, 30,
  -1, 26, 29, 0, -20, 29 and 79; the old edges put 0.3, -0.1, 2.6 and 0.0 one bin lower.
- test_cf4_mc_on_tenths: 60 events at M 3.1 and 59 at 3.05 give Mc 3.35 (the code at 718fc1ad: 3.25); for magnitudes
  written to 0.01, each value on a tenth moves up one bin and the others stay.
- test_cf4_mc_unchanged_off_tenths: for continuous magnitudes, Mc equals the code at 718fc1ad bit for bit in 300 of
  300 samples.
- test_cf4_one_estimator: s1_inventory uses s1_common.mc_maxc; the S1 modules hold no other copy of the old edges.
- test_cf4_k1_uniform_only: K1_mc_plus gives Mc_C + 0.3 in the uniform run and each Mc_s in the segment run (the code
  at 718fc1ad: Mc_s + 0.3); K1_group_mc unchanged.
On the code at 718fc1ad, 4 of these 5 tests fail; test_cf4_mc_unchanged_off_tenths passes on both, as a
non-regression test should.
Results, 2026-12-08 06:32 PST: test_s1_common.py 6 of 6 OK, test_s1_decide.py 22 of 22 OK, test_s1_v4b.py 20 of 20 OK.
Dry run (2026-12-08 06:34-07:19 PST, ledger plan EL-055), the marked v4B-layout fake of EL-031 at ef806ae0 with 48
workers, against the EL-045 output at 523041cc (the fake is synthetic: 0 of its 9,574 magnitudes lie within 1e-7 of a
tenth, so the new bins change 0 Mc values on it):
- 88 of 90 CSV files and 6,157 of 6,191 JSON files are equal (labels, timings, commit and rules md5 ignored; NaN equal
  to NaN; calibration_pvalues.csv after sorting rows).
- The 36 files that differ and the 44 new ones are the K1_mc_plus segment run and what derives from it: its segment
  results (at Mc_s now, so 4 more segments reach the floor), its calibration catalogs, its calibrated table, its row of
  controls_verdicts.csv, and 3 keys of run_meta.json (fragile_denominator 23 to 24, fragile_with_inert_controls,
  left_out_not_testable). The main setting, the other controls and FRAGILE are unchanged.
- Wall time 2,703 s, 8.91 core-hours, 11.9 cores busy on average of 48 (the barrier version).

### Code fix CF5 (2026-12-08, before any real-data run): one task pool across settings; progress markers
Proposal P-10 option 2, adopted by the PI on 2026-12-08 (ledger EL-054) before any S1 run. Not an amendment: no rule,
seed, test or output changes; the runner orders its work differently. Reason: the barrier version ran the settings one
after the other, and inside a setting its main runs, calibration check and seed spread each in a pool of their own, so
the workers waited for the longest task of each stage (the dry run of EL-045 used 10.0 core-hours in 1.86 h on 7
workers; the CF4 dry run used 11.9 of 48 workers on average, above).
1. One pool (s1_run.TaskPool). The tasks of the settings (main and controls) go to one process pool. A setting keeps its own order: its
   calibration check (4.6) is queued when its own main runs have ended, its decision runs when its calibration has
   ended, and on v4B the main setting's seed spread (A3.8) is queued after its decision. Tasks of other settings use
   the workers that are free meanwhile. Among the tasks that are ready, the one with the largest estimated CPU time
   starts first (EL-031 power-law fits of CPU seconds in n_target, COST_FIT); this order changes no value.
2. Controls are built (event set, Mc table, segments) while the pool holds fewer than 2 x workers ready tasks, so a
   few settings are in memory at a time. Setting.segments builds a run's segments once per run (and option-D
   restriction) instead of at each call.
3. Unchanged: the arguments of each task, so its seed (4.7, A3.8); the output files and their values; the files of a
   stopped run are read back and only the missing tasks run (resume). The control table (controls_verdicts.csv) is
   assembled in the order of the control names, as before; segment tables are read from the sorted result files, as
   before; calibration tables keep the file-system order, as before (row order may differ between two runs, already
   so in the barrier version). The log interleaves the settings: "control K..: verdict" lines appear when each control
   ends, not in name order.
4. Section 13, step 5 lists the parts of a run in order (primary runs, decision table, controls). With CF5 the
   controls' tasks run while the main setting's tasks run. The main decision still uses the main setting only; the
   K8 co-primary rule (9.2), FRAGILE (10.4) and the permitted claim (10.5) are computed once the last setting has ended,
   as before.
5. Progress markers (s1_run.Progress): OUT/progress.json, written at each stage change and at most once in 10 s, gives
   per setting its state and per stage (main, calib, seed_spread) the tasks total, cached (from a stopped run), done,
   with errors, the measured CPU seconds and the EL-031 estimate of the tasks run; totals give wall and CPU hours,
   effective cores and the measured CPU time over the EL-031 real-size estimate. The log gets a progress line each
   10 min. The run does not read this file. In a v4B run it carries the label (A3.1).
6. JSON outputs are written atomically (a temporary file, then os.replace), so a run stopped while writing leaves no
   half-written result file to be read back on resume.
Tests (test_s1_pool.py; fake data, tiny Monte Carlo sizes):
- test_cf5_pool_equals_barrier: three settings (main, K1_mc_plus, K6_eta_plus) through one pool give the result rows
  and calibration p-values of the barrier runner at ef806ae0 value for value (rows sorted).
- test_cf5_dependencies_without_barrier: a setting's follow-up stage starts only after its own tasks end, while the
  tasks of another setting run on the free worker.
- test_cf5_start_order_longest_first; test_cf5_segments_built_once.
- test_cf5_resume_after_stop: a run stopped after 4 results resumes from them; the result equals an uninterrupted run.
- test_cf5_progress_markers: per setting and stage, done equals total at the end; no temporary file is left.
- test_cf5_atomic_json: a failed write leaves the previous file whole.
Results, 2026-12-08 07:20 PST: test_s1_pool.py 7 of 7 OK, test_s1_common.py 6 of 6, test_s1_decide.py 22 of 22,
test_s1_v4b.py 20 of 20. The dry runs at the CF5 commit (v4B layout against the CF4 run, v6.1 layout against EL-031)
are recorded in the experiment ledger under plan EL-055.

### Code fix CF4b (2026-12-08 07:42 PST onward, after the review of CF4): text corrections; segment-axes preflight
Not an amendment: no rule changes. A fresh reviewer checked CF4 (ledger EL-058: READY AFTER FIXES; the bin fix is
correct). CF4b makes the fixes the study lead listed at 07:40 PST.
1. F2, F3, F4 and F7: the CF4 entry above is corrected in place (MFZ and GS counts before and after CF4 at the same
   code; the planning constants that still hold pre-CF4 values, with the reviewer's A2 recompute; the range of the
   estimator; the tie rule as the code applies it). The comment on the range in s1_common.py is corrected. No computed
   value changes.
2. F9 (s1_run.segment_axes_state). pb_common uses the PB2002 traces, with no error, when the v2 axes file is missing
   or when PB_AXES or PB_AXES_FILE names another set, and the segments (3.3, D-B117) then change. The runner now
   refuses such a run before it writes anything, a real run and a dry run alike, and writes the axes set, file and
   md5 into run_meta.json (segment_axes). pb_common itself is not changed (workflow/11_paper_plan).
3. Not in CF4b: review finding F1 (K1_mc_plus) is PI question Q6 (ledger EL-059). The code keeps the K1 of CF4 until
   the PI answers.
Test (test_s1_v4b.py): test_cf4b_segment_axes_preflight. A missing axes file, PB_AXES=pb2002 and the v2 proposal file
are each refused, for a file in the real-input layout and for a marked fake (6 of 6 refusals, no output folder made);
the adopted file passes. The test fails on the code at 531cfb52, which has no such check.
Results, 2026-12-08 08:00 PST: test_s1_v4b.py 21 of 21 OK, test_s1_common.py 6 of 6, test_s1_decide.py 22 of 22,
test_s1_pool.py 7 of 7. No dry run: CF4b changes no computed value; run_meta.json gains the key segment_axes.

### Amendment K1, option (b) of question Q6 (PI, 2026-12-08 10:41 PST; D-B169; EL-059, EL-069; before any S1 run)
Trigger: finding F1 of the CF4 review (ledger EL-058). Section 11 wrote "K1 completeness: Mc_C + 0.3", and CF4 made
the code shift Mc_C in the uniform run only. At the v6.1 planning sizes, the K1 uniform run at 2.45 keeps 1 hot (BL)
and 1 cold (MTJ) testable segment at N1_min 200, so 3.4 sends T1 and T2 of K1 to the segment run, which CF4 did not
shift. K1 then repeated the main setting's segment run with other seeds (run index 10 + 2i) while it counted in the
20 % denominator of 10.4. The PI chose to shift the segment run too.
1. Rule (section 11): K1_mc_plus uses Mc_C + 0.3 in the uniform run and each Mc_s + 0.3 in the segment run. 3.4 then
   chooses K1's run per test from K1's own counts, as for the other controls.
2. Code: s1_run.Setting.mc_of adds the shift to each Mc_s too. This is the code before CF4 for K1 (ef806ae0 removed
   it). The CF4 bins (exact tenths) are unchanged; K1_group_mc, the other controls and the seeds are unchanged.
3. Expected on the marked v4B-layout fake (0 of its 9,574 magnitudes on a tenth): the K1_mc_plus outputs equal those
   of the EL-045 run at 523041cc, which had the shift, and differ from the CF4 run (ledger EL-057). Not run.
Test (test_s1_common.py): test_cf4_k1_uniform_only, rewritten: K1_mc_plus gives Mc_C + 0.3 in the uniform run and
each Mc_s + 0.3 in the segment run, equal to the code before CF4 (718fc1ad); the main setting keeps Mc_s; K1_group_mc
unchanged. It fails on the code at CF4b, which keeps Mc_s in the K1 segment run.
Test (test_s1_pool.py), adapted: the barrier reference at ef806ae0 takes the rule of D-B169 (with_k1_option_b, written
from the rule, not copied from s1_run); its K1 setting uses n1_min 15, so the tiny fake keeps K1 calibration tasks at
Mc + 0.3 (BL segment run 16 targets against 31 in the main setting); same() accepts two empty tables; the progress
test accepts a stage with 0 tasks. test_cf5_pool_equals_barrier fails when the reference lacks the shift.
Results, 2026-12-08 10:54 PST: test_s1_pool.py 7 of 7, test_s1_common.py 6 of 6, test_s1_decide.py 22 of 22,
test_s1_v4b.py 21 of 21.

### A4 (2026-12-08, before any v4B T1-T4 statistic): v4B places with v6.1 magnitudes
Drafted 2026-12-08 from 06:52 PST by the interpretation specialist of study 20261207-v4b-downstream (ledger plan
EL-056). Three fresh reviews (ledger EL-065 circularity, EL-067 seismology, EL-068 point process; each READY AFTER
FIXES). Revised from 11:00 PST by the same author after the study lead's fix list (s1_v4b/reviews/FIXLIST_A4.md). This
is a proposal: the PI adopts or rejects it.

Trigger: the PI's answers of 2026-12-08 06:18-06:22 PST (relay PI_ANSWERS_2026-12-08.md; ledger EL-052-EL-054),
recorded as D-B168 (adopted 06:22 PST, PI), which holds the GO line, the three declarations and the magnitude line:
- Q3 = B: the T1-T4 run on v4B, as the exploratory catalog-version comparison of EL-029 (v6.3 stays the S1 headline;
  v4B is not promoted, by the PI's declaration).
- Magnitudes, "v4B places + v6.1 M": v4B epicentres and times with the v6.1 magnitude of the same detection (variant
  v61M). Events without a v6.1 magnitude, the events new in v4B among them, are left out. v4B magnitudes are not used.
- A short revision of A3, reviewed as before, that says what it changes in E0 and Mc_C.
A4 is the fourth amendment of S1, and amendment K1 (D-B169) came with it. The loop trigger of a third amendment is
answered by the PI's orders D-B168 and D-B169 (reviews S-F9, P-F13). Amendment A5, the fifth, follows by the PI's
order D-B170 (P-4, Q7 option B, ledger EL-072).

Why: escalation EL-038 reads the v4B magnitude scale as failed at Axial in 2015 [M6]. A4 replaces the one-scale rule
of A3.3 (v4B M only) for this run. The rest of A3 stands, except where A4.2-A4.7 say otherwise.

Numbers: the v4B-derived numbers behind A4 stay out of git (D6). They are in the private s1_v4b/A4_numbers.md, cited
by key. [M1]-[M7] were computed before A4 by others (verify/S1, ledger EL-047 item 6; escalation EL-038). [M8]-[M13]
are the counts of the three A4 reviews (section 15). The A4 author made no count on v4B.

A4.1 Status and label.
- A3.1 stands: exploratory, no paper claim, private outputs, the order of steps, no "primary" in any name.
- Label of a run with v6.1 magnitudes: "exploratory (v4B), v6.1 M, not gated, no paper claim (RULES A3, A4)"
  (s1_common.V4B_LABEL_V61M; review R4). It keeps the words of the PI's Q3 record ("exploratory (v4B)", "not gated";
  EL-052) and the string "exploratory (v4B)" that the study's scripts and check_labels.py read. It is on each table,
  JSON file and log line (A3.1). run_s1.sh writes the label of the input's column mag_source on the first lines of
  run_s1.log. The main setting keeps the name v4B_main.
- run_meta.json gives magnitude_source "v61M" and the magnitude rule.

A4.2 Event set E0 (A3.2 with one change).
- Magnitude: M is the v6.1 magnitude of the same detection. Rows without a finite v6.1 M are not targets. Two groups
  leave [M8]:
  - the events new in v4B (no v6.1 row) [M2];
  - joined detections whose v6.1 row has no M. Most left-out events are in this group.
- No row has a v6.1 M without a v4B M. Rows go the other way only: rows with a v4B M and no v6.1 M leave [M8] (P-F7).
- E0 therefore holds detections shared with v6.1 only (by construction, not by count).
- E0 is not the v6.1 E0 on v4B places. A3.2 has no tier filter, so E0 keeps the detections that v6.1 rated tier D.
  Their v6.1 M was computed at a v6.1 location from 5 phases or fewer, and it moves more at the v4B place [M8] (S-F5).
  K4_v61tierABC removes them (A4.6).
- Unchanged: the flags, the quality rule n_p_picks + n_s_picks >= 6 (v4B pick counts, a property of v4B's locations),
  P1, review_not_earthquake, the above-surface flags, segments from the v4B hypocentre, origin times (A3.6).
- E0 size: the verifier's recount [M1].
- Limitation, shared with the primary: the events left out for lack of an M are not spread evenly. Judged from their
  v4B M, some lie above Mc_s, a larger share in GP and MFZ than in GS and MTJ [M8] (S-F7). They are not concentrated on
  the busiest days [M8]. The runner reports their share beside each T1 window (A4.6).

A4.3 Magnitudes (replaces A3.3 in a run with v6.1 magnitudes).
- One scale: v6.1. The runner input holds the v6.1 M, M_type and ML of the same detection and no v4B magnitude
  (s1_v4b_input.py --magnitude v61M; A4.9).
- Reading: section 3.5, as for the primary. M_type Mw or Mw_cal is read as Mw. ML goes to moment through the D-B146
  conversion (s = 2/3, M_t = 3.0). The A3.3 reading "v4B M as Mw" does not apply.
- Recording class, measured on v6.1 (mag_bias/README.md, 2026-12-06; review S-F2):
  - ocean-bottom-only events against ComCat: -0.05 at M 2.5-3.5 (n 168), -0.55 at M 3.5-4.5 (n 86), -0.99 at M 4.5
    and above (n 28); against Mw (M 3.3-4.6): -0.62 (n 12);
  - events with land picks: +0.06 against ComCat (n 784), 0.00 against Mw (n 121).
- Effects of A3.3 (a)-(d), revisited on v6.1 M:
  - (a) At Mc_C 2.15 (the v6.1 value of 3.4 with the CF4 bins) the two recording classes agree. The asymmetry of
    A3.3(a) goes away.
  - (b) T2 mainshocks (Mc + 1.5 [M3]) start where the ocean-bottom deficit starts, at M 3.5. BL (ocean-bottom only)
    and MFZ (partly land-tied) therefore span unlike physical ranges, with the opposite sign to v4B.
  - (c) 3.7: for ocean-bottom-only events of M 4.5 and above without a tensor, the 3.7 interval is shorter by up to
    10^(0.99/0.75), about 21 times, or absent. At AX fewer events reach M 4.5 on v6.1 M than on v4B M [M6].
  - (d) unchanged.
- The ocean-bottom magnitudes and station terms of the v6.1 chain (mag_bias/README.md: saturation above M 3.5; P-6)
  are stated, not corrected.
- Axial. Section 9.4 is read as written and decides (review S-F3).
  - What the v6.1 scale carries there: the open anchor gap of D-B091 is +0.39. The checks of this study against
    Wilcock et al. (2016) read v6.1 M +0.40 above the published Mw in the 3 months before the 2015 eruption and +0.86
    on the eruption day (post hoc; the published count may be low, as the rate saturated at 500-600 per hour).
  - On 2015-04-24, v6.1 at Axial is complete above about M 2.2 only (maximum curvature + 0.2, v6.1 region Axial: 0.4
    in the 3 months before, 2.2 that day, 0.5 on 04-25 to 04-30). About 1.8 units of short-term incompleteness remain,
    which neither Mc_s nor 3.7 removes. Truncation (fewer events) and inflation (more events above Mc, larger ETAS
    parents) act together, so the direction of the effect on the AX call is not known before the run.
  - Reported beside the 9.4 call, deciding nothing (ax_readings.csv; run_meta.json key ax_readings):
    - AX T1 in the K8 setting (2015-01-01 to 2015-07-01 excluded; 10.4);
    - AX T1 with the UTC day 2015-04-24 as an excluded calendar interval, applied alike to the real catalog and the
      null catalogs, as K8's intervals are. One extra setting, v4B_AX_ex20150424: AX only, segment run only, T1 only,
      its own 4.6 check, the main setting's seeds (s1_run.AX_EXDAY_SPEC).
    - CF6 (re-check N3): v4B_AX_ex20150424 is flagged as the controls are. A task of it that raised makes it
      INCOMPLETE in run_meta.json settings_incomplete and in the log, and its row in ax_readings.csv says INCOMPLETE,
      not "not testable". The K8 row is marked INCOMPLETE when K8_largest_out is (column incomplete).
  - Label rule. run_meta.json (keys ax_known_answer_label and final.ax_known_answer_label) says "the AX known answer
    rests on 2015-04-24: AX T1 is DRIVEN with that day in and not without it, and its raw p crosses 0.05 (v6.1 Mc 2.2
    that day; scale offset +0.86, post hoc; RULES A4.3)" only when the 3 conditions below hold (s1_run.ax_readings):
    - the calls differ: the 9.4 call is DRIVEN and the excluded-day call is not;
    - the raw p crosses 0.05 between the two readings: the 9.4 raw p is below 0.05 and the excluded-day raw p is 0.05
      or above. The raw p is the p before the 4.6 calibration (column p_raw when the check replaced p, else p).
    - neither reading is INCOMPLETE (CF6).
    A difference that comes only from the two readings' own 4.6 checks does not fire the label (re-check N2: on the
    v61M fake both raw p were 0.0196 and only the calibration differed). A reading that is INCOMPLETE does not fire it.
    When the 9.4 call is DRIVEN with raw p below 0.05 and the complete excluded-day reading is not testable (no AX T1
    row, testable false, or no target once the day is removed), the label says instead "the AX known answer rests on
    2015-04-24: AX T1 is DRIVEN with that day in and not testable without it (v6.1 Mc 2.2 that day; scale offset
    +0.86, post hoc; RULES A4.3)" (study lead 2026-12-08 14:03 PST; verifier's option (a)). The 9.4 call does not
    change.
  - A reading at Mc + 0.4 is not used: it does not cover a gap of about 1.8 units (S-F3).
  - Notes, stated and not corrected (run_meta.json magnitude_notes; column magnitude_note of
    v4B_main_segment_calls.csv):
    - AX: the anchor gap and the eruption-day completeness above; at v4B places the AX ML moves by a level that is
      constant across the eruption [M9]; Hutton-Boore at 1-5 km is not verified (S-F4). Mc absorbs a level shift, so
      T1 is unaffected.
    - MSH (reported only): at v4B places the MSH ML scatters [M10] (S-F4).
  - Cost of the excluded-day setting, by the EL-031 cost fit at the AX size [M6]: at most 3.5 core-h for its AX task
    and at most 16.3 core-h for its 100 calibration catalogs (the fit is for T1-T4; this setting runs T1 only), so at
    most about 20 core-h.
- Magnitude error: sigma_M 0.2, reported only (unchanged).

A4.4 Mc (A3.4 on v6.1 M).
- Rule 3.4, with CF4's exact bins, applied at run time to the E0 of A4.2.
- The scale is the one of the planning table of 3.4 (v6.1). The planning values stay a reference on the same scale,
  not a result: v4B places change which events and epochs enter.
- Already seen (section 15): the verifier's recount gives Mc_s and Mc_C, the sizes of the four cold segments, JR and
  AX, and the run chosen per test, on v6.1 M [M3]-[M5]. The reviews recounted them at the CF4 estimator [M8], [M12].
  The run recomputes them; A4 uses 0 of them.

A4.5 Location error (A3.5, with the v6.1 medians at the CF4 Mc_s).
- Each event takes the v6.1 median sigma_loc of its segment (planning_table.csv, commit 04bfadd0): sigma_loc_med_McC
  in the uniform run (s1_common.SIGMA_LOC_V4B). In the segment run, s1_common.SIGMA_LOC_V4B_MCS_V61M: the committed
  SIGMA_LOC_V4B_MCS, with MFZ 0.62 km and GS 0.49 km, the v6.1 medians at the CF4 Mc_s 2.15 and 1.55 (CF4 entry
  above; review P-F9). An A3 input (v4B M) keeps 0.70 and 0.50.
- Why: with v6.1 M the run's Mc is on the scale of these medians, and the v6.1 Mc_s of MFZ and GS moved with CF4. At
  MFZ, Mc_s = Mc_C = 2.15, so the same events now take 0.62 km in both runs.
- Effect: no threshold changes. AX, GR, BL, MSH, GP, MFZ, MTJ and GS stay below the 1.3 km limit of the q95_ref lookup
  under either pair (P-F9).
- The q95_ref lookup and its NOT COMPUTABLE rule are unchanged (A3.5).

A4.6 Controls (A3.8 as it applies with v6.1 M).
- K3 follows section 11 as on the primary. The A3 ML reading (V4B_K3_ML) is not applied.
  - K3_ml_only reads the v6.1 ML. With v6.1 M, ML differs from M on the tensor events, which are the largest events
    [M8]. The control therefore moves Mc, the 3.7 intervals, the T2 mainshocks and the ETAS parents of the largest
    events. It reaches T1 and T2, so it counts in the 20 % denominator, as on the primary (s1_run.inert_of; reviews R2,
    S-F1, P-F1). The A4 draft wrongly kept it verdict-inert.
  - K3_s060, K3_s075, K3_Mt25 and K3_Mt40 convert the ML-typed events. They change the moment only and stay
    verdict-inert (A3.8).
  - K3_obs_hi runs on the v6.1 basis: its +0.6 at M >= 3.5 matches the -0.62 of ocean-bottom-only events against Mw
    (A4.3). With v6.1 M it converts the ML-typed events of the ocean-bottom segments; the tensor events keep their Mw,
    and the land segments keep the main conversion (spec conv_obs "ml"; s1_run.conv_of). It stays verdict-inert.
  - K3_obs_lo is not run. Its basis (local Ml above Mw offshore; Lange et al. 2026) is a scale above Mw, and v6.1
    ocean-bottom ML lies below ComCat and Mw. controls_verdicts.csv gives the reason. It was inert, so the denominator
    does not change (S-F2).
  - For the PI, not changed here (S-F8; the lead files it as proposal P-18): sections 3.5 and 11 apply the K3
    conversions to ocean-bottom and land segments separately, and the code applies one conversion to both. In the
    v61M run, 0 of the controls in the 20 % denominator use a K3 conversion: K3_ml_only, the one K3 control counted,
    takes the main conversion (D-B146); the four conversion variants and K3_obs_hi are verdict-inert.
- Seed repeats (reviews R3, P-F4; a v61M run only; s1_run.seed_repeat_tests). This replaces the A4 draft's hand-made
  drop of K_shared.
  - A control is a seed repeat for a decision test when its input to that test equals the main setting's: no key of
    its spec acts in the test itself (s1_run.ACTS_IN), and in both runs (uniform and segment) the Mc per segment and
    the segments with their events and other inputs are the same (s1_run.seg_fingerprint). Both runs are compared
    whatever run 3.4 chooses, because the decision also reads the run not chosen: 9.4 reads AX T1 in the segment run,
    and 10.1 SEPARATES reads the sign in the uniform run (re-check N1). The check at the end of the run is the check
    before a control runs, applied to the keys that act in the tests.
  - A control that is a seed repeat for T1 and for T2 leaves the 20 % denominator, with a log line and the column
    seed_repeat of controls_verdicts.csv.
  - A control whose keys act only through the inputs (s1_run.EVENT_KEYS) and whose inputs equal the main setting's in
    both runs is not run: "SEED REPEAT (A4.6)".
  - This covers K_shared (a seed repeat by construction under A4.2) and K1_group_mc. The primary keeps its rule; the
    lead files the same rule for it as proposal P-17.
- K1_mc_plus (amendment K1, option (b) of Q6, D-B169): when K1's run at Mc + 0.3 leaves a decision test NOT TESTABLE,
  K1 leaves the denominator as newly NOT TESTABLE (10.4; P-F3). The reviews' counts suggest that this happens for T1
  [M12]. This run then has no check of T1 at a raised Mc.
- Expected 20 % denominator, written before the run with K3_ml_only counted. These counts come from the control plan
  and the A4.2 construction, not from data (no v4B family file):
  - 37 of the 40 controls run (K7_v61, K6_families and K3_obs_lo do not). K8_largest_out is mandatory, and 10 are
    verdict-inert. 26 count.
  - K_shared is a seed repeat by construction, so 25 count. FRAGILE then needs 6 or more of them to change the verdict.
  - Per decision test: 19 of the 25 can check T1. K11_w0, K11_w1, K11_w2, K13_full_fit, K14_kernel_x3 and K14_q25 act
    in T2 only and repeat T1's input. 25 can check T2.
  - More can leave at run time. The reviews' counts suggest K1_mc_plus (newly NOT TESTABLE in T1) and K1_group_mc (a
    seed repeat) [M12]. The run decides from its own inputs. It writes fragile_denominator,
    fragile_denominator_controls, seed_repeat_controls and controls_checking_by_test into run_meta.json.
  - With a v4B family file K6_families runs. Its key acts in T3 and T4 only, so the run-time check makes it a seed
    repeat for T1 and T2, and the counts above stay as written.
- K4_tierAB (v4B pick floor 8), K4_noqc and K4_no_above_surface: unchanged. K4_v61tierABC is also the
  magnitude-quality control under v61M: it removes the tier-D detections, whose v6.1 M rests on 5 phases or fewer
  (A4.2; S-F5).
- K16_nomag: events without a v6.1 M, the new events among them, enter as triggers at Mc, as on the primary (3.2,
  11). Most of these triggers are joined detections whose v6.1 row has no M; the new events are a small share of them
  [M8] (P-F8).
- K7 not run; K6_families as in A3.8; K2, K5, K8 and K9-K18 unchanged.
- Seed spread: unchanged.
- T1 windows and events without a magnitude (reviews P-F5, P-F6, S-F7):
  - With v6.1 M, the A3.8 columns n_new and n_new_ge_Mc of t1_windows_new_missing.csv are 0 by construction, as E0
    holds no new event. They give way to the report of RULES 3.2: per T1 window above the null q95, n_flag_nomag (the
    flag-passing events of the main setting's rules, any magnitude, without a v6.1 M in that segment and window) and
    share_nomag (their share of the flag-passing events there). share_nomag_Ws gives the segment's share over W_s for
    reference. n_v4_missing stays.
  - RULES 3.2 asks for this share beside each T1 window, and no code wrote it. It is a runner fix, not a rule change,
    and the primary gets it too (t1_windows_nomag.csv). An A3 run (v4B M) keeps n_new and n_new_ge_Mc and gains the
    three columns.
- 20 % rule (10.4): the denominator is the controls that run, less the verdict-inert ones of A3.8 (with K3_ml_only
  counted under v6.1 M), less the seed repeats.

A4.7 Depth in the segment rule (A3.2): GS against OC.
- Unchanged: the segment comes from the v4B hypocentre, with depth read below sea level (R1). The depth decides
  between GS and the crust labels OC and PU for "Other onshore" and "Puget/Georgia" events south of 41.5 N: an event
  more than 10 km above Slab2, or outside Slab2, is crust (pb_common.assign_segments).
- Neither depth has passed a gate: v4B depth has passed no depth gate, and v6.1 is in the tomoDD mins = 10 km family.
  A4 keeps the v4B depth (R1, A3's rule) because the PI chose v4B places (seismology review question 7).
- A depth-free rule is not used: it would reassign the "Other onshore" GS events and change the primary's rule (S-F6).
- Diagnostic, not a call: gs_depth_labels.csv. For each run, at the GS Mc of that run and in the GS window, it counts
  the main setting's E0 events labelled GS under three depth readings: R1 (the run's), R2 (depth below the local
  surface; ingest column seg_R2) and the v6.1 depth of the same detection on the v4B epicentre, and the events that
  change label. It changes no segment, call or verdict and triggers no rerun under another depth reading; any such
  rerun would be post hoc (R8).
- Already seen: the seismology review counted these labels on v6.1 M before the run [M13] (section 15). It also found
  that the epicentre moves more GS events than the depth does: v4B places and v6.1 places exchange events between GS
  and MTJ at the 40 km circle [M13]. This follows from the PI's choice of v4B places; it is not a defect (S-F6).

A4.8 Readings the run uses for proposals of the PI's list. Stated here, not chosen by A4:
- P-8 (Holm in 9.2): Holm over the decision tests T1 and T2, as the code does (CF2). At the run's sizes the Holm set
  holds T1 alone: T2 has one testable hot segment, so its hot p is missing [M11] (P-F11).
- P-4 was adopted by the PI (Q7 option B, 2026-12-08 11:11 PST, D-B170, ledger EL-072). The calibrated list of cells
  and the reachable levels at the run's cells come from amendment A5, which follows A4.
- P-5 (missing q95_ref): a call without a threshold is NOT COMPUTABLE and does not pass, and the out-group condition
  of 10.5 is not met without one (A3.5; columns q95_status, run_meta key exp_condition_10_5), as the code does. Known
  before the run: EXP's sigma_loc 1.31 km is above the 1.3 km limit, so EXP's out-group condition is NOT COMPUTABLE
  in a v61M main run (P-F10).

A4.9 Runner and input.
- s1_v4b_input.py --magnitude v61M|v4BM (required): v61M writes M and M_type from the ingest columns v61_M and
  v61_M_type, and ML from the v6.1 release file for the same v6.1 ID. It refuses unless that file has the ingest's M
  and M_type on each joined row, and 0 rows without a v6.1 ID have a v6.1 M. It writes the columns mag_source and
  v61_ID (the v6.1 ID of the joined detection; R12), input_meta.json keys magnitude_source, magnitude_rule,
  magnitude_columns, v61_catalog and its md5, and the columns seg_depth_R2 and seg_depth_v61 for A4.7. v4BM is the A3
  build, with the same new columns.
- s1_run.py: a real v4B run refuses unless
  - the PI's adopted entry holds exactly one line "S1-v4B-magnitude: <text> (variant v61M) <text>" (or v4BM), whose
    variant equals input_meta.json's magnitude_source and the input's column mag_source;
  - no later entry of the decision log holds an "S1-v4B:" or "S1-v4B-magnitude:" line or a declaration line
    (S1-headline, S1-fallback, v4B-promotion): the go must be the last such entry (review R5);
  - for v61M: input_meta.json's v61_catalog_md5 is the registered v6.1 release, 1cd909b59cb8493bc823ad60a07fbcde
    (RULES 3.1, D-B085; s1_run.V61_MD5), the file V61 on disk has that md5, and the input's M, M_type and ML equal the
    release's for each v6.1 ID (s1_run.v61_pin_problems; reviews R6, R12).
  An input built before A4, or before this revision (no column v61_ID), is refused. D-B169 and D-B170 hold 0 lines
  with those keys (in the log those lines are D-B168's, log lines 1512-1516), so the go D-B168 still passes: on the
  decision log at md5 7bb0547b (D-B169 after it; checked 2026-12-08 11:22 PST) and at md5 77436919 (D-B169 and
  D-B170 after it; checked 2026-12-08 11:43 PST).
- Label, controls, AX readings, notes and diagnostics as above (control_plan, inert_of, seed_repeat_tests,
  AX_EXDAY_SPEC, ax_readings, ax_noted, window_diagnostic, gs_depth_labels).
- s1_fake_catalog.py --layout v61m writes a fake in the A4 layout, so a dry run reaches the A4 code path (review R7).
- Tests (test_s1_v4b.py, fake data): test_a4_build_v61m, test_a4_build_refuses, test_a4_loader_e0,
  test_a4_pi_go_magnitude, test_a4_preflight_magnitude, test_a4_control_plan, test_a4_gs_depth_labels_and_ax_note;
  for the revision test_a4r_k3_ml_only_counts_v61m (fails on the A4 draft), test_a4r_obs_hi_v61m,
  test_a4r_seed_repeat, test_a4r_ax_exday, test_a4r_label, test_a4r_pi_go_later_entries, test_a4r_v61_pin,
  test_a4r_sigma_v61m, test_a4r_fake_v61m_layout; test_window_diagnostic gains the 3.2 columns. Round 3 (re-check
  EL-079), each failing at 2a1f1eee: test_a4r3_seed_repeat_both_runs (N1, with the re-check's E5 case),
  test_a4r3_ax_label_rule (N2, N3), test_a4r3_empty_setting_stops (N4) and, in test_s1_runctl.py,
  test_a4r3_exday_incomplete_end_to_end (N3); the resume test of test_s1_runctl.py runs from a clone checked out at a
  sha (N8).
- 2026-12-08 14:11 PST (study lead's answer of 14:03 to the round-3 hand-back): the AX label also fires, with its
  second text, when the excluded-day reading is complete and not testable (A4.3). Test cases in
  test_a4r3_ax_label_rule and test_a4r_ax_exday, failing at d0cf15e6. No dry run: the fake catalogs do not reach this
  case (on the v61M fake the excluded-day reading is testable and DRIVEN, and the 9.4 call is UNDETERMINED).
- A setting with no result rows (no segment of either run reaches n1_min, or each of its tasks failed) stops the run
  with a message naming the setting (s1_run.rows_or_stop; re-check N4). No rule changes: the main setting stopped the
  run before, with an AttributeError, and a control stops it the same way.

A4.10 What A4 does not change.
- No test, null, threshold, window, testability floor, q95_ref rule, seed rule, group, K8 date, decision code or
  synthetic-study result changes. The primary's rules and order (section 13) stand; the primary gains the 3.2 report
  of A4.6 only.
- Reachable verdict levels at the run's sizes (point-process review of A4, ledger EL-068; lesson EXP-179). These are
  the levels before amendment A5, which restates them at the calibrated cells:
  - H-driven reaches at most "supported by T1 only". T2 is NOT TESTABLE for the hot group under the main setting and
    under K1 (each coding), K1_group_mc, K8, K16 and K3_ml_only.
  - H-cascade reaches "not rejected" only. SUPPORTS BOTH and SUPPORTS H-CASCADE ONLY are not reachable.
  - The best reachable verdict is SUPPORTS H-DRIVEN ONLY (T1 only). It cannot tell "cold boundaries cascade" from
    "hot and cold boundaries both driven".
  - REVERSED (cold segments forced, hot not) and MIXED (hot and cold forced) are reachable.
  - With no forcing, the outcome is NEITHER (UNDERPOWERED).
  - The shares behind these levels, from the review's redraw of the A2 replicates at the run's sizes, and its Blanco
    misfit test are in A4_numbers.md [M11]. The levels are the same as at the v6.1 planning sizes (A2, CF2 rerun): A4
    buys no verdict level that v6.1 does not give.
- s1_tests.py, s1_etas.py, s1_decide.py and s1_power.py are unchanged.
- An A3 input (v4B M) still runs in a dry run; a real run on it needs a PI line naming variant v4BM. On an A3 input A4
  adds the file gs_depth_labels.csv (A4.7; one note row on an input built before A4), the run_meta.json keys
  magnitude_source and magnitude_rule, and three columns of t1_windows_new_missing.csv (3.2). No other value changes.
- Dry runs on marked fake catalogs, 2026-12-08 11:19-12:35 PST, 20 workers each (s1_v4b/dryrun/a4r_014787dc/README.md,
  private folder; FIXLIST_A4 item 11):
  - A3 fake, the K1-(b) code (4b45e41f) against the A4 code: 89 of 90 CSV files equal (one after sorting rows, the
    order in which tasks finish) and 6,190 of 6,192 JSON files equal. The 10 shared columns of
    t1_windows_new_missing.csv are equal cell for cell. The other differences are the additions above, the clone
    path of the segment-axes file (md5 equal) and timing sums in progress.json.
  - v61M fake (s1_fake_catalog.py --layout v61m): the run reached each A4 branch (label, K3_obs_lo not run, seed
    repeats before and after running, the excluded-day setting and ax_readings.csv, the 3.2 columns, the GS depth
    table). 466 of 466 log lines and 86 of 86 CSV files carry the A4 label.

### Code fix CF6 (2026-12-08, before any real-data run): run control for a long detached run
Not an amendment: no rule, seed, test or output value changes. A fresh reviewer checked CF5 (verify/CF5, ledger EL-066):
values correct, but a run of 4-5 days could fail or stop without a trace, leave workers behind, mix code versions on a
resume, or read back a damaged file. CF6 (plan EL-070) adds the run control in a new module, s1_runctl.py, with small
hooks in s1_run.py and run_s1.sh. Review findings F1-F7 and F9.
1. Start. Run detached from a clean clone:
   `setsid nohup bash run_s1.sh ... > OUT.stdout 2>&1 < /dev/null &`.
   run_s1.sh runs its checks, then `s1_runctl.py --check`, before it writes anything to OUT: a folder held by another
   runner and a resume at other code or inputs are refused there (exit 1). s1_run.py repeats the check under its lock.
   Each start is a session. Its record is appended to run_meta.json["sessions"]: start time, host, pid, pgid, git sha,
   md5 of each S1 code file (s1_*.py, run_s1.sh, pb_common.py), md5 of the ETAS kernel source and of the built .so (and
   of the .so the main process has mapped), md5 of the rules, of amendments.json, of the synthetic study and of the
   segment axes, md5 of the catalog (and of the families file and v6.1 catalog when the run reads them), the Monte
   Carlo sizes, and the Python and library versions. The first record is never changed. The pid, the process group
   (PGID) and the stop command are written in the first log line of the session, in progress.json and in the lock
   file OUT/.s1_run.lock.
2. Lock. The runner holds OUT/.s1_run.lock (flock) for the whole session. The forked workers share it, so the lock is
   free only when the runner and all its workers are gone. A second runner on the same OUT is refused with a labelled
   message.
3. Stop. `kill -TERM -- -<PGID>` (SIGINT, Ctrl-C, works the same). The runner logs "STOPPED by SIGTERM", writes
   progress state "stopped", terminates its workers without waiting for their tasks and exits 143 (130 for SIGINT);
   run_s1.sh waits for it and returns its status, and the stop lines reach run_s1.log. The tasks that were running
   are lost and recomputed on resume. The workers also die when the main process is killed with SIGKILL
   (PR_SET_PDEATHSIG, then a check of the parent pid); progress.json then still says "running" with the dead pid, and
   the free lock shows that no runner holds the folder.
4. Resume. The same command on the same OUT. Condition: the new session's record equals the first session's in the
   compared keys (git sha, code md5s, kernel source and .so md5, rules, amendments, synthetic study, segment axes,
   inputs, Monte Carlo sizes, Python and library versions). Otherwise the resume is refused with a message that names
   each difference; the remedy is a clean clone at the first session's commit, or a new output folder. A folder
   written before CF6 has no session record and is refused. Every cached result file is parsed before it is trusted;
   an empty or unreadable file is moved to OUT/quarantine/ (never deleted), logged, and its task is recomputed.
   Temporary files left by a stop are moved to quarantine too.
5. Failure. An exception in the main process is logged at once with the run label ("FAILED: ..." and the traceback),
   progress state "failed", pending tasks are dropped, the workers are terminated without waiting, exit 1. A worker
   that maps another ETAS kernel than the main process stops the run the same way.
6. Task errors. A task whose exception was caught in the worker (main runs, calibration, seed spread) is not cached.
   It is logged at once, written to OUT/errors.jsonl (fsynced), and retried once on the next resume; after two
   sessions it is not run again. A setting decided without such a task is flagged INCOMPLETE: "incomplete" and
   "incomplete_tasks" in its verdict JSON, run_meta.json["settings_incomplete"], final.incomplete_settings, a column
   "incomplete" in controls_verdicts.csv (only when a control is incomplete), and an "INCOMPLETE" log line. Its
   verdict is not a result until the tasks are recomputed. The designed outcome rows of the rules ("capped or too
   small", "ETAS fit failed", "fit failed") are results and are cached as before.
7. Memory. Each task writes 5 to /proc/self/clear_refs when it starts and reads VmHWM when it ends (peak resident
   memory of the task; shared pages are counted). Each task's peak goes to OUT/task_log.jsonl, the largest per
   setting and stage to progress.json. No new task is handed to the pool while MemAvailable is below the larger of
   40 GiB (a constant) and 1.2 x the largest task peak measured in the session; holding and resuming are logged (and
   every 10 min while holding). Tasks already handed to the executor (at most max(2, workers/4) beyond the workers)
   still start.
8. Monitor. progress.json adds state (running, stopped, failed, done), pid, pgid, host, stop_command, run_started,
   session, session_started, MemAvailable_GiB, error, rate (CPU hours per wall hour, tasks done per hour, this
   session), memory and task_errors. The run does not read this file.
9. What "atomic" covers. Every result JSON, table (CSV), run_meta.json and progress.json is written to a temporary
   file in the same folder, fsynced, renamed over the target (os.replace) and the folder fsynced. A reader sees the
   old file or the new one, never a part, and a renamed file survives a power loss. The inventory is built in
   OUT/inventory.partial and renamed when complete. Not covered: run_s1.log, task_log.jsonl and errors.jsonl are
   appended (errors.jsonl is fsynced at each line; a line cut by a power loss is skipped when read); a result written
   at the moment of a power loss may be lost, and its task is recomputed on resume.
Tests (test_s1_runctl.py, 17 tests; fake data, tiny Monte Carlo sizes): failure logged within 2 s while a 60 s task
runs (test_cf6_failure_logged_at_once); SIGTERM to the main process and to the group, SIGINT, SIGKILL to the main
process and to the group, each leaving no process alive (test_cf6_sigterm_main, _sigterm_group, _sigint_main,
_sigkill_main, _sigkill_group); a second runner refused (test_cf6_lock_refuses_second_runner); a resume after a commit
in a clone refused by run_s1.sh and by s1_run.py, with OUT unchanged (test_cf6_resume_refused_after_commit); session
differences and pre-CF6 folders (test_cf6_session_differences_and_old_folders); fsync and temporary files
(test_cf6_fsync_and_tmp, test_cf6_stray_tmp_and_partial_inventory); a corrupt cached file quarantined and recomputed
(test_cf6_corrupt_cache_quarantined); task exceptions retried once and flagged INCOMPLETE, in unit form and end to end
(test_cf6_task_exception_incomplete, test_cf6_incomplete_end_to_end); a worker with another kernel stops the run
(test_cf6_kernel_mismatch_stops); the memory hold (test_cf6_memory_hold); peak memory and rate in progress.json
(test_cf6_peak_rss_per_task).
Results, 2026-12-08 11:29 PST at the CF6 commit on 2ac9fcec (376cae60): test_s1_runctl.py 17 of 17 OK, test_s1_pool.py
7 of 7, test_s1_common.py 6 of 6, test_s1_decide.py 22 of 22, test_s1_v4b.py 21 of 21. Rebased on 4b45e41f (3d9ca3cd),
12:10 PST: the same counts. Dry runs at 376cae60 on the marked fakes through run_s1.sh, compared with the CF5 dry runs
(dryrun/cf5_531cfb52) by compare_runs.py: v4B layout, identical values (90 of 90 CSV; 6,234 of 6,236 JSON equal
outright; the other 2 are run_meta.json, new keys only, and the monitor file progress.json); v6.1 layout, stopped by
the 20 core-hour budget one task before its end (5,482 of 5,483 tasks), no value differs in the files written (76 of
76 CSV, 5,482 of 5,484 JSON equal outright), the last calibration file and the files after it are not yet written. A
shift of 1e-12 in one p-value is detected (negative control). A detached run (option D, 6 controls) was stopped with
kill -TERM -- -PGID (exit 143, workers terminated in 0.1 s, nothing left), then resumed, and a second runner was
refused. Its main process was then killed with SIGKILL (6 of 6 workers dead 3 s later, lock free), and the run resumed
to the end. Its outputs equal the reviewer's uninterrupted CF5 run (24 of 24 CSV; 146 of 148 JSON equal outright;
run_meta.json has new keys only, progress.json is the monitor file).
Changelog: CF6 (2026-12-08): run control (s1_runctl.py); sessions in run_meta.json, resume only at the same code and
inputs; lock; stop by kill -TERM -- -PGID; failures logged at once; fsync and quarantine; task exceptions retried once
and flagged INCOMPLETE; memory per task and a submission hold; monitor fields in progress.json. No value changes.
The v6.1-layout dry run was resumed by the study lead from the clone at 376cae60 (2026-12-08 12:53-12:55 PST, under
0.1 core-hour, ledger EL-077): exit 0; compared with the CF5 dry run, identical values (78 of 78 CSV; 5,483 of 5,485
JSON equal outright; run_meta.json new keys only; progress.json the monitor file). CF6 was applied on amendment A4
(70a15f85) as e64bd441 with one conflict resolved in s1_run.py (calib_done: A4's choice field and AX K8 reading and
CF6's INCOMPLETE flag both kept). Tests after the merge: test_s1_runctl.py 17 of 17, test_s1_common.py 6 of 6,
test_s1_v4b.py 37 of 37, test_s1_decide.py 22 of 22, test_s1_pool.py 7 of 7.

### A5 (2026-12-08, before any v4B T1-T4 statistic): calibration at the cells of a run with v6.1 magnitudes (P-4)
Drafted 2026-12-08 from 11:14 PST by the interpretation specialist who wrote P-4 (study 20261207-v4b-downstream,
ledger plan EL-073). A proposal: the PI adopts or rejects it. A fresh point-process reviewer read it (14:54-15:10,
ledger EL-084, verdict READY AFTER FIXES); the fixes of 15:13-15:46 follow the lead's fix list. The same reviewer
re-checked them (15:50-16:05, ledger EL-087, verdict READY); its findings R1, R2 and R4 were fixed 16:04-16:17. 12.4
requires the commit before the runner reads real data.

Trigger: the PI's answer to Q7 at 11:11 PST, option B (ledger EL-072; decision log D-B170). Before the v4B run,
simulate S4-S7 at the 200- and 2,000-event cells. Then recompute, at the cells of the run:
- the calibrated list of 12.4;
- the group operating characteristic of 12.3;
- the reachable verdict levels (EXP-179).

Why: A2 simulated S4-S7 at N = 400 and 1,000 only. At 1,000 it flagged T1: false-alarm rate 0.122 under S4 (98
testable catalogs) and 0.140 under S7 (100), against limits of 0.094. 1,000 was not a v6.1 planning cell, so
amendments.json listed no cell. A run with v6.1 magnitudes on v4B places (A4) has decision segments in cells where A2
had no S4-S7 [P8]. The 4.6 check simulates each segment's own fitted ETAS model. A catalog that departs from that
model (S4-S7) passes 4.6 at about 0.05, so 4.6 does not cover this (s1_v4b/reviews/A4_pp/p4_cost_estimate.md,
section 5). For a v61M run, A5 replaces the A4.8 reading of P-4 ("the 4.6 check only"); the 4.6 check still runs.

A5.1 What was simulated.
- Grid p4_v61m of s1_synth.py (commit 03ce6512): S4 base, S5 alpha 1.0 and S5 alpha 1.2 (n 0.8), S6 base and S7
  base, at N = 200 and 2,000. 100 replicates each, and 200 for S4 at N = 200: calibrate_p needs 30 testable
  replicates, and T1 was testable in only 57 of 100 S4 catalogs at N = 400. 1,100 replicates.
- Scenarios and parameters frozen at 0804c68a (12.1). Simulation and test code unchanged since A1 (a3c997dd):
  s1_tests.py, s1_etas.py, s1_etas_kernel.c, s1_cluster.py and the simulation part of s1_synth.py have no diff. Only
  N is new, as A2 did for its own cells. Study sizes as A2: B1 100, H1 20, B2 200.
- Seeds: the synthetic formula of 4.7 (base 2026120502 + 1,000 x replicate id + scenario index), with replicate ids
  100,000-101,099 (s1_synth.ID0). 0 of the 1,100 seeds, pool seeds (+ 7) included, equal one of the 8,800 A2 seeds
  (test_s1_synth.py; preflight_seeds.json). The A2 grid keeps its ids and seeds.
- Run: 2026-12-08 11:19:48-13:55:04 PST (wall 9,315 s), 24 workers at nice 10, 1 thread each, longest cells first
  (S4, S7, S6 and S5 at 2,000, then S4 at 200). 1,100 of 1,100 replicates finished, 0 errors. The run used commit
  d9b6cf32 (the same grid on 4b45e41f). The grid was later rebased twice, to 7bc28adf on 2a1f1eee and to 03ce6512 on
  22701f6d, with s1_synth.py byte for byte equal (git range-diff: identical patches).
- Combined study: A2's replicates_partial.jsonl, byte for byte, followed by the 1,100 new lines, in the private folder
  s1_v4b/p4/combined/ (not in git; MD5SUMS). The A2 folder is untouched, and the v6.x primary still reads it (A5.9).
- Checks (combined/checks.json, 7 of 7 true; 0 seed overlap; 0 errors): the A2 rows of the false-positive table,
  the power table, q95_ref and the unit medians are unchanged by the combination; ids and seeds are unique; A2's list
  is reproduced from A2's replicates. q95_ref and power are therefore A2's.

A5.2 Cells of the run: chosen from counts only, after the v61M counts were seen (section 15).
- Sources: the counts-only tables of the A4 point-process review (EL-068), counts_v61m_cf4_inv61m.csv and
  run_choice_v61m_cf4_inv61m.csv. K1 is read under option (b) of Q6 (D-B169, commit 4b45e41f). The CF4-coded K1 rows
  of those tables are left out.
- Settings: the main setting and the 6 controls with counts: K1_mc_plus (option (b)), K1_group_mc, K8_largest_out,
  K16_nomag, K_shared and K3_ml_only. Each control reruns the full pipeline, its verdict counts in 10.4, and the
  runner calibrates its p-values at its own sizes. So a control's sizes are sizes of the run.
- Roles: evidence, known (AX, MSH) and out-group (EXP). The runner applies study calibration to each row of a test's
  primary run at a listed cell, whatever the role (s1_run.decide). The known-answer call (9.4) reads AX's p in the
  segment run before study calibration (s1_run.known_answer_ax), as the code is (A5.5).
- Mapping: A2 point 1 (s1_power._cell, size_cell). T1 and T2 are read in the run that 3.4 chooses for the setting;
  T3 and T4 in the segment run, as A2 did.
- Result: the cells of the run per test, and the setting that gives each, are in [P8] (cells/cells_v61m.json,
  private). A5.4 shows that the list is the same 6 entries at the 20 simulated cells.
- After P-4, S4-S7 exist at 200, 400, 1,000 and 2,000. They do not exist at 700, where A2 ran S0 only.

A5.3 False-alarm rates at the 20 simulated cells (4 tests x 5 N; combined/fpr_table.csv, A2 and P-4). Each entry
is the share of testable catalogs with p < 0.05, with n testable in brackets. Flag rule of 12.4: rate above
0.05 + 2 SE, with SE = sqrt(0.05 x 0.95 / n testable); the limit is 0.094 at n = 100, 0.113 at n = 48 and 0.176 at
n = 12. S0 comes from A2 at each cell. "-": not simulated (A2 ran S0 only at 700); "(0)": no testable catalog.

| test | simulated cell | S4-S7 from | S0 | S4 | S5 alpha 1.0 | S5 alpha 1.2 | S6 | S7 |
|---|---|---|---|---|---|---|---|---|
| T1 | 200 | P-4 | 0.061 (197) | 0.104 (48) | 0.060 (100) | 0.050 (100) | 0.061 (98) | 0.051 (99) |
| T1 | 400 | A2 | 0.060 (200) | 0.035 (57) | 0.040 (100) | 0.080 (100) | 0.060 (100) | 0.090 (100) |
| T1 | 700 | - | 0.060 (200) | - | - | - | - | - |
| T1 | 1,000 | A2 | 0.060 (200) | **0.122 (98)** flagged | 0.030 (100) | 0.030 (100) | 0.070 (100) | **0.140 (100)** flagged |
| T1 | 2,000 | P-4 | 0.070 (100) | **0.190 (100)** flagged | 0.070 (100) | 0.070 (100) | **0.110 (100)** flagged | **0.100 (100)** flagged |
| T2 | 200 | P-4 | 0.000 (18) | 0.000 (3) | 0.167 (12) | 0.000 (9) | 0.000 (15) | 0.000 (7) |
| T2 | 400 | A2 | 0.058 (139) | 0.050 (20) | 0.041 (74) | 0.045 (67) | 0.075 (67) | 0.039 (77) |
| T2 | 700 | - | 0.030 (200) | - | - | - | - | - |
| T2 | 1,000 | A2 | 0.070 (200) | 0.032 (94) | 0.080 (100) | 0.060 (100) | 0.060 (100) | 0.050 (100) |
| T2 | 2,000 | P-4 | 0.060 (100) | 0.070 (100) | **0.100 (100)** flagged | 0.050 (100) | 0.060 (100) | 0.040 (100) |
| T3 | 200 | P-4 | 0.000 (2) | (0) | 0.000 (14) | 0.000 (26) | 0.000 (3) | 0.000 (1) |
| T3 | 400 | A2 | 0.062 (16) | 0.000 (5) | 0.021 (47) | 0.043 (46) | 0.000 (8) | 0.000 (1) |
| T3 | 700 | - | 0.018 (56) | - | - | - | - | - |
| T3 | 1,000 | A2 | 0.012 (85) | 0.074 (54) | 0.011 (91) | 0.032 (94) | 0.026 (39) | 0.089 (45) |
| T3 | 2,000 | P-4 | 0.024 (82) | 0.082 (97) | 0.020 (98) | 0.040 (100) | 0.078 (90) | 0.040 (75) |
| T4 | 200 | P-4 | 0.026 (77) | 0.000 (8) | 0.031 (97) | 0.000 (90) | 0.034 (29) | 0.071 (28) |
| T4 | 400 | A2 | 0.054 (184) | 0.000 (24) | 0.000 (100) | 0.020 (100) | 0.011 (90) | 0.036 (84) |
| T4 | 700 | - | 0.075 (200) | - | - | - | - | - |
| T4 | 1,000 | A2 | 0.020 (200) | 0.011 (94) | 0.090 (100) | 0.050 (100) | 0.020 (100) | 0.060 (100) |
| T4 | 2,000 | P-4 | 0.040 (100) | 0.030 (100) | 0.040 (100) | 0.070 (100) | 0.040 (100) | 0.050 (100) |

- 6 of the 108 rows of fpr_table.csv are flagged: T1 at 1,000 (S4, S7), T1 at 2,000 (S4, S6, S7), T2 at 2,000 (S5
  alpha 1.0). T3 and T4 have 0 flags. The table leaves out 8 of the 108 rows, A2's S0 with location errors h 0.7 and
  2.5 km at N 1,000 (0 flagged). It holds the simulated cells, not a choice made from the run's cells.
- T1 at 2,000: 3 of the 5 misfit scenario-variants are flagged (S4 0.19, S6 0.11, S7 0.10; S5 alpha 1.0 and 1.2
  0.07 each). S7 is 1 catalog above its limit (10 of 100 against 9.4).
- T1 at 200: 0 of 6 scenario-variants flagged. S4 at 200 is the least measured T1 entry: 48 of 200 catalogs
  testable, 0.104 against a limit of 0.113.
- T2 at 2,000: S5 alpha 1.0 flagged (0.10, 10 of 100; 1 catalog above the limit).
- Reading for T2 in the 200 cell (review F3, lead's ruling L3). Its false-alarm rate is not measured: 3 to 18
  testable catalogs of 200 per null scenario. No scenario reaches the 30 testable catalogs that calibrate_p needs,
  so the cell could not be calibrated even if it were flagged. A T2 row decided in the 200 cell uses its p as the
  4.6 check leaves it. In a v61M run, the runner writes "T2 at 200: false-alarm rate not measured (A5)" in column
  a5_label of the segment table of each setting, on each testable T2 row decided in that cell
  (s1_run.t2_cell_labels). The label changes no p and no call. The report carries that label on each verdict that
  uses such a row: for example a DRIVEN T2 call, or a T2 p below 0.05 on the cold side that blocks H-cascade. More T2
  replicates at 200 (about 3 core-h for S0 and S5-S7, about 44 core-h for S4, to reach 30 testable each) are not
  run; the lead files them as proposal P-21.

A5.4 The calibrated list (combined/amendments.json).
- Rule: s1_power.amendments on the combined study. The list holds each flagged (test, scenario, variant, N) at the
  cells it is given. At the 20 simulated cells it gives 6 entries: T1 S4 base 1,000; T1 S7 base 1,000; T1 S4 base
  2,000; T1 S6 base 2,000; T1 S7 base 2,000; T2 S5 alpha 1.0 2,000. combined/amendments.json was computed at the
  run's own cells [P8], and its list is the same 6 entries (6 of 6 equal; the review's check c2 and the author's
  recomputation at 15:23 PST). So the cell choice made after the counts were seen leaves the list as it is. A2's
  list for v6.1 had 0 entries. A sensitivity entry with the main setting's evidence cells alone is kept in
  amendments.json, as A2 kept its event-cell reading [P17].
- Application, unchanged (A2 point 3; s1_power.calibrate_p): a segment's p is replaced by its rank among the testable
  replicate p-values of a flagged scenario at the segment's own cell, (1 + #{p_rep <= p}) / (n + 1), with at least 30
  testable replicates; the largest over the flagged scenarios is kept and labelled "study-calibrated". The 6 listed
  cells have 98-100 testable replicates each. A real run refuses a study that lists a cell with fewer than 30
  (review F7; A5.8).
- Calibration only raises p. The calibrated p replaces p only when it is larger, so no p goes down. What a raised p
  does to the calls (9.1, 9.2):
  - a DRIVEN call can be lost and cannot be gained: fewer hot and fewer cold DRIVEN calls, so H-driven and REVERSED
    become harder to reach;
  - a cold raw p below 0.05 can rise above it, which removes a block of H-cascade;
  - a p can rise past max(0.10, q95_ref) and become CASCADE-CONSISTENT. On the cold side this helps H-cascade; on
    the hot side it helps REVERSED and the falsification of H-driven (10.3). q95_ref is computed on raw replicate
    p-values (9.1) and compared with the calibrated p. At the 1,000 cell, catalogs forced at f = 0.05 are called
    CASCADE-CONSISTENT in T1 more often after calibration: S3 0.11 instead of 0.05, S2 0.03 instead of 0.02 (n 100
    each; review N6). At the 2,000 cell nothing changes (q95_ref 0.0099; 0 forced f = 0.05 replicates above it, raw
    or calibrated). Computing q95_ref on calibrated p-values is an option the lead files as proposal P-21.
  So calibration is not conservative in both directions. A5.7 measures the net effect.
- Floor: the synthetic p-values stop at 1/101 (T1) and 1/201 (T2); a real run (B1 = B2 = 999) reaches 0.001. A real p
  below each replicate p becomes 1/(n + 1), about 0.0099 for n = 100.
- What the list does to a p in a calibrated cell ("raw" = before study calibration; s1_v4b/p4/cells/
  calibration_map.txt; synthetic replicates only). Which segments sit in these cells: [P10].
  - T1, 2,000 cell: 7 of the 100 S4 replicates sit at the floor 1/101. A raw p below 1/101 becomes 0.0099; a raw p of
    1/101 to 0.015 becomes 0.079, 0.02 becomes 0.099, 0.05 becomes 0.198. In a run with B1 = 999, a segment in this
    cell can stay DRIVEN in T1 only with a raw p of 0.009 or less, and only if the 4.6 check did not fire (below).
  - T1, 1,000 cell: a raw p below 1/101 becomes 0.0101; 1/101 to 0.015 becomes 0.0495 (S7, 4 of 100 at the floor);
    0.02 becomes 0.099.
  - T2, 2,000 cell: a raw p below 1/201 becomes 0.0099; 1/201 to 0.012 becomes 0.030; 0.02 becomes 0.069.
- Order of the two calibrations (review F2; lead's ruling L2). The run uses the committed order: the 4.6 check first
  (s1_run.apply_calibration, on each setting's rows), then the study calibration on the p that 4.6 leaves
  (s1_run.decide). The decision code does not change. A segment can carry both labels. When the 4.6 check fires for a
  test, p becomes at least 1/101: the rank among at most 100 calibration p-values. In a calibrated cell that value
  ties with the replicates at the synthetic floor, so the study calibration raises it further:
  - T1, 2,000 cell: to at least 0.0792. The segment cannot be DRIVEN on T1 in that setting (BH q is at least p).
  - T1, 1,000 cell: to at least 0.0495. The segment can be DRIVEN on T1 only if each p of its role family is below
    0.05.
  - T2, 2,000 cell: to at least 0.0297. A DRIVEN T2 call stays possible.
  The 4.6 check fires by chance (share of the 100 calibration catalogs with p < 0.05 above 0.094, that is 10 or
  more) with probability 0.028 for a true rate of 0.05 and 0.162 for 0.07 (binomial tails; A2's S0 rate for T1 at
  2,000 is 0.070, n 100), per segment, test and setting. The other order (rank the raw p, keep the larger of the two
  calibrated values) is an option the lead files as proposal P-21.

A5.5 Segments whose status changes (12.4), for a v61M run.
- Rule: at run time the runner maps each segment to its cell (s1_power._cell and size_cell, A2 point 1) and
  study-calibrates each row of a test's primary run that sits in a listed cell, whatever the role (s1_run.decide,
  s1_power.calibrate_p). The same rule holds in the 40 controls of s1_run, at each control's own sizes; the 34
  controls without counts included. A segment in an unlisted cell, or in a cell without S4-S7 (700), stays as the
  4.6 check leaves it.
- The known answer (9.4) reads AX's p in the segment run before study calibration (s1_run.known_answer_ax), so A5
  does not change the 9.4 call. The basis is A2's: A2 point 1 takes the planning sizes of a test with AX excluded
  (s1_power.plan_cells leaves AX out), and 9.4 reads AX's p as the 4.6 check leaves it; 12.4 allows no change to
  9.4. For a v61M run the runner reports AX's study-calibrated p and its label beside the 9.4 call (ax_readings.csv,
  columns p_study_calibrated and study_calibrated; review F11). They decide nothing (A5.9).
- The segment-by-segment status list of 12.4 is written after the run, from the run's own counts (the runner's
  study_calibrated, calibrated and a5_label columns, per setting). Which segments of the counted settings fall in
  calibrated cells before the run is in the private [P9]; it carries no statistic.

A5.6 What the combined study leaves as it was.
- Descriptive (12.4): T3 and T4 stay descriptive. Best power at f = 0.2 over the 5 simulated cells: T3 0.073,
  T4 0.254 (T1 1.00, T2 0.52). Both are below 0.5, so T3 and T4 are descriptive whatever cells a run has. P-4 adds no
  S1-S3 catalogs, so power is A2's. T1 power is not monotone in f at N 200 (A2's power table: S1 0.848 at f = 0.2,
  0.620 at f = 0.4).
- Dependence (12.3): no test is dependent on T1. On the combined study (sizes pooled, A2 point 4), among catalogs
  where T1 gave a false alarm, T2 also did in 1 of 38 (S4), 3 of 20 (S5 alpha 1.0) and 2 of 23 (S5 alpha 1.2); T4
  in 1 of 38, 2 of 20 and 1 of 23. The 6 shares are below the 0.5 limit (largest 0.15).
- q95_ref (9.1) and the unit medians are A2's (combined/checks.json).

A5.7 Group operating characteristic and reachable verdict levels for a v61M run (12.3; EXP-179).
- Method (s1_v4b/p4/scripts/oc_a5.py, adapted from the A4 point-process review's pp_oc_v61m.py, EL-068): the
  decision code of the clone (s1_decide) applied to virtual groups redrawn from the combined replicates at the cells
  and testability of the main setting and of K8_largest_out [P12]; 3 seeds (11, 12, 13) x 2,000 draws per design;
  16 designs at the main setting's sizes and 4 at K8's. Each draw is scored three times on the same p-values:
  - pre-A5: A2's list (0 entries), the levels of A4.10;
  - A5, synthetic floor: the A5 list, p as drawn. A forced p at the study floor ties with the reference replicates at
    that floor, so this reading is pessimistic for DRIVEN;
  - A5, real floor: the A5 list, with a drawn p at the study floor taken as 0.001, the floor of a real run
    (B1 = B2 = 999), before calibration. This reading leaves out the 4.6 check, which can fire in a real run and
    then removes or limits a DRIVEN call in a calibrated cell (A5.4). So the real-floor reading is an upper bound on
    the DRIVEN shares. For one segment in the T1 2,000 cell, if 4.6 fires with chance q independently of the test p,
    its share of DRIVEN T1 calls is (1 - q) times the real-floor share, with q 0.028-0.162 (A5.4). A reading with
    4.6 modelled was not run: it would cost about 2 core-h (the cost of the corrected run), above this round's limit.
  The known answer (9.4) is scored on AX's p before study calibration, as s1_run.known_answer_ax reads it.
- Check: the pre-A5 reading reproduces EL-068 exactly for its 9 designs: 75 shares (43 verdict, 16 H-driven, 16
  H-cascade), largest difference 0. The fresh review's own sampler and calibration code reproduced 8 compared shares
  within 1.5 Monte Carlo standard errors (EL-084).
- Shares: the design names, the shares of the 3 readings and their seed ranges are in [P14] (main setting) and [P16]
  (K8); the full table is s1_v4b/p4/oc_v2/oc_a5_tables.md (private). They are computed at v61M cells and testability,
  so they are v4B-derived (D6; ruling L1).
- 12.3 line: P(SEPARATES or SUPPORTS BOTH | hot forced, cold null) is below 0.5 in the 3 readings [P15].
- Reachable levels after A5, against A4.10 (EL-068 F12):
  - H-driven reaches at most "supported by T1 only", as before.
  - H-cascade reaches "not rejected" only, as before. SUPPORTS BOTH and SUPPORTS H-CASCADE ONLY are not reachable in
    the 20 designs and 3 readings [P15].
  - The best verdict is SUPPORTS H-DRIVEN ONLY (T1 only), as before. It cannot tell "cold boundaries cascade" from
    "hot and cold boundaries both driven".
  - REVERSED and MIXED stay reachable.
  - With no forcing the outcome is NEITHER (UNDERPOWERED), as before.
  - A5 changes shares, not levels [P14]. The shares that rest on a DRIVEN call in a calibrated cell are bounded above
    by the real-floor reading (4.6, above).
- K8_largest_out (the mandatory control; K8 is not modelled as co-primary here): see the pre-run statement of A5.10.
- First run of this table (s1_v4b/p4/oc/, 13:55:52-14:35:43 PST): it scored the known answer on AX's study-calibrated
  p; the runner reads AX's p before study calibration for 9.4 (s1_run.known_answer_ax). Its shares are in [P14].
  The corrected run (s1_v4b/p4/oc_v2/, 14:37:59-14:44:06 PST) uses the same draws: its pre-A5 and real-floor readings
  equal the first run's in 822 of 822 and 823 of 823 rows; only the synthetic-floor reading changed. The first run is
  kept as a record.

A5.8 Runner (commits f2c1b5c7 and the review-fix commit c1ea653d; the grid is 03ce6512; on 22701f6d, the A4 base).
- s1_run.SYN_V61M: the combined folder, with the md5s of its replicates_partial.jsonl
  (5c0b7da52efa97625a61719cb02b58f3) and amendments.json (d4815163f706b71b1bed21d2f4076a69) in SYN_V61M_MD5.
- s1_run.study_for: when the input's magnitude source is v61M (s1_common.mag_source, A4), the run reads SYN_V61M. The
  run is refused when a registered file of that folder is missing or differs from SYN_V61M_MD5, and when --syn names
  another folder outside a dry run. Other inputs read --syn as before (default SYN, the A2 folder): the v6.x primary
  and an A3 input are unchanged. study_for runs before --preflight-only and before the CF6 session record, so the
  session records the amendments and study md5s of the combined folder.
- Review fixes (commit c1ea653d; refusals, labels and report columns only; the decision code and each p and call are
  as before):
  - F7: in a real run, study_for refuses a study whose amendments.json lists a cell with fewer than 30 testable
    replicates (s1_run.listed_below_floor, counted as calibrate_p counts them); the message names the cell.
  - F8: in a real run, study_for refuses SYN_V61M for an input whose magnitude source is not v61M (the v6.x primary,
    an A3 input), also when the path is written differently. Limit (re-check R4): F8 compares the resolved path, not
    the content. A copy of the combined folder at another path is not refused for an input that is not v61M. The
    code stays as it is before the v61M run; proposal P-22 covers the study of the v6.x path.
  - F9: s1_run.py --preflight-only prints "study (A5): <folder>", the folder study_for picks; run_s1.sh hands it to
    the CF6 check (s1_runctl.py --check --syn). The same command now resumes a v61M run started without --syn. When
    the study differs from the first session's, the refusal names --syn and the first session's options.
  - F3: column a5_label of the segment table (A5.3), v61M runs only.
  - F11: columns p_study_calibrated and study_calibrated of ax_readings.csv (A5.5).
- run_meta.json key study records the folder, the replicate count, the amendments and the md5s.
- Tests (fake data and the synthetic studies; test_s1_synth.py): test_main_grid_unchanged, test_p4_grid_cells,
  test_p4_ids_and_seeds_disjoint (also against A2's replicates.csv), test_p4_longest_first,
  test_runner_study_for_v61m, test_registered_study_md5, test_a5_f7_listed_cell_below_floor,
  test_a5_f8_combined_study_for_v61m_only, test_a5_f3_t2_cell_label (p, q, calls, group calls and verdict equal with
  and without the label), test_a5_f11_ax_study_p_reported; test_s1_runctl.py: test_a5_f9_resume_without_syn (v61M
  dry-run fake: start without --syn, the same command resumes, a changed study is refused and the message names
  --syn). Results on c1ea653d, 2026-12-08 16:08:40-16:16:42 PST: test_s1_synth 10 of 10, test_s1_common 6 of 6,
  test_s1_decide 22 of 22, test_s1_pool 7 of 7, test_s1_v4b 40 of 40, test_s1_runctl 19 of 19 (logs in
  s1_v4b/p4/tests_fix3/). The same counts passed on 24150ee3 (15:21:20-15:29:23 PST, tests_fix1/) and on 68fa5c49
  (15:38:26-15:46:32 PST, tests_fix2/). The two amends between them changed only the made-up counts of the F3 test
  fixture (the second for re-check R1). The F9 test fails on f2c1b5c7, the code before the fix (scratch clone,
  15:30-15:33 PST): the resume without --syn is refused there.
  At the commit (2026-12-08 16:23 PST) the study lead extended test_a5_f11_ax_study_p_reported to both calibrated T1
  cells, with one made-up size per cell, so that the fixture singles out no cell (ruling L1). The six test files
  passed again on the commit's tree (logs in s1_v4b/p4/tests_commit/).

A5.9 What A5 does not change, and its limits.
- No scenario, parameter, test, null, threshold, window, testability floor, q95_ref rule, power rule, seed rule, group,
  K8 date or decision code changes. s1_tests.py, s1_etas.py, s1_decide.py and s1_power.py are unchanged.
- Scope (review F5). D-B170 says "the same cells serve the v6.3 primary". A5 carries that as follows: A5's list
  applies to inputs with v6.1 magnitudes on v4B places (A4) only. The v6.x primary keeps A2's folder and A2's list (0
  entries) until a separate amendment computes s1_power.amendments on A2 + P-4 at the v6.3 planning cells. That must
  happen before the v6.3 runner reads data. Owner: the main session (lead's proposal P-22). It matters: 2,000 is a T1
  planning cell of the v6.1 plan (A2 point 1: T1 200, 400 and 2,000), and P-4 flags T1 there (S4 0.19, S6 0.11, S7
  0.10, n 100). The runner writes the T2-at-200 label of A5.3 for v61M runs only (s1_run.decide). The v6.x study has
  the same gap and no label: A2's S0 has 18 testable of 200 in that cell, below the 30 that calibrate_p needs.
  Proposal P-22 carries this gap for the v6.x study.
- Known answer: 9.4 reads AX's T1 p in the segment run before study calibration. If AX's T1 cell is a listed cell
  ([P11]), a pure cascade with a misfit gives T1 p < 0.05 in up to 19 of 100 catalogs (S4 at the 2,000 cell). A
  DRIVEN call for AX in such a cell then shows less sensitivity than 9.4 assumes: part of it can come from misfit.
  12.4 allows no change to 9.4; the runner reports AX's study-calibrated p beside the call (A5.5), and the report
  states this beside the AX call.
- The flags at 2,000 are close to the limit for S7 (T1) and S5 alpha 1.0 (T2): 1 catalog each. With 100 replicates,
  another draw could flip either flag. The list keeps them, as the 12.4 rule reads.
- Not simulated:
  - S4-S7 at the 700 cell (A2 ran S0 there). Which counted segments reach it: [P13];
  - sizes above 2,000. Segments above the 2,000 cell's median map to the 2,000 cell, as A2's mapping does [P13]. The
    5,000 cell (option C of Q7) was not run.
- 34 of the 40 controls in s1_run (CONTROLS and V4B_CONTROLS) have no counts. calibrate_p uses each segment's own cell
  at run time, so their segments at a listed cell are calibrated. A segment at the 700 cell stays as the 4.6 check
  leaves it, for want of S4-S7 there.
- Synthetic p-values have floors of 1/101 (T1) and 1/201 (T2); the real run's floor is 0.001. A5.7 brackets this with
  two readings; the 4.6 check bounds the real-floor reading from above (A5.4, A5.7).
- The group operating characteristic redraws single replicates per segment and does not model K8 as co-primary or
  the 4.6 check (as A2 and EL-068). Its H-cascade shares are upper bounds. It draws AX alone in the known family
  (MSH is not drawn) and AX as forced (f = 0.4), also under K8. A5.10 gives what these two choices do to K8.
- A process note. The clone's working tree was rebased (d9b6cf32 onto 2a1f1eee) while the P-4 run was going. The
  simulation files did not change: the diff of s1_synth.py, s1_etas.py, s1_etas_kernel.c, s1_tests.py and
  s1_cluster.py between the two commits is empty, the kernel source kept its 11:16:49 PST file time, the kernel was
  built in the run's own build folder before the start, and the 24 workers had forked from the started code. The run
  is attributed to d9b6cf32. The .so in that folder was rebuilt at 13:59:53 PST, during the test runs (13:57-14:00),
  after the run had ended.

A5.10 Pre-run statement (12.3, 10.4) and cost.
- Pre-run statement (review F4; lead's ruling L4). In the mandatory control K8, the AX known answer is not DRIVEN in
  most synthetic draws, so K8 differs from the main setting in most draws and counts toward FRAGILE under 10.4. The
  share of the A5.7 design (AX alone in the known family, drawn forced at f = 0.4) is in [P16]. It is a lower bound
  for that forcing: with MSH drawn null in the known family (BH over 2) the share is larger [P16]. It also depends on
  the forcing assumed for AX, which is not known before the run, and it can be smaller or larger at other forcings
  [P16]. Under the best design, a verdict that is not FRAGILE is reachable in at most the share given in [P16], and
  in less with MSH in the family. This is a property of the rules, not of A5. The study
  lead files it as proposal P-20 for the PI; it applies to the v6.3 primary too.
- Cost. P-4: 61.0 core-h (sum of replicate seconds; group CPU 60.6 core-h at 13:54 PST), wall 11:19:48-13:55:04
  PST, 24 workers. The estimate was 75-110 core-h and the stop rule 150 core-h. Group operating characteristic: 2.0
  core-h for the first run (3 processes, 13:55:52-14:35:43 PST) and 2.1 core-h for the corrected run (60 tasks, at
  most 24 at once, 14:37:59-14:44:06 PST). Cells, combined study and two rounds of tests: under 0.5 core-h. Review
  fix round (15:13-15:46; the six test files run twice, at most 4 workers, 8.1 min wall each, measured CPU of the
  second run about 970 s; the F9 check on the old code, the amendments recomputation and the scans; nice 10, 1
  thread each): at most 1.3 core-h. Re-check fixes (16:04-16:17; the six test files once, at most 4 workers, 8.0 min
  wall; the fixture cell check and the scans): at most 0.6 core-h. Total at most 67.5 core-h.

### Code fix CF7 (2026-12-11, P-18 (a), PI decision D-B177; ledger plan EL-242): K3 conversions by recording class
Not an amendment: 3.5 and section 11 are unchanged, and the code now does what they say. The A4 seismology review
(F8, EL-067) found that each K3 conversion variant was one setting applied to the ocean-bottom and the land segments
together, while 3.5 and 11 apply the variants to the two classes separately ("since the break depends on
attenuation"). The PI chose option (a) of P-18, a code fix (D-B177).
- Each variant (s 0.60, s 0.75, M_t 2.5, M_t 4.0) is now two settings. K3_<variant>_obs converts on the ocean-bottom
  segments and K3_<variant>_land on the land segments; the other class keeps the main conversion (D-B146: s = 2/3,
  M_t = 3.0). Spec key conv_class; s1_run.conv_of. The recording class is the segment's (s1_common.OBS_SEGMENTS, A3.3:
  AX, JR, EN, EXR, SOV, GR, BL; land: MSH, GP, MFZ, MTJ, GS and the out-group EXP and JP), not the event's: the runner
  input has no per-event class.
- K3_ml_only stays one setting: 3.5 attaches "separately for ocean-bottom and land segments" to the conversion (s and
  M_t) only.
- Seeds (4.7): K3_<variant>_obs takes the run index of the joint K3_<variant>, and the four K3_<variant>_land come
  last, after the v4B controls in a v4B run (s1_run.control_names). The other controls keep their run index and
  seeds.
- A run has 4 more control settings. The conversion acts in T3 and T4 only (moment). In a v6 run the eight count in
  the 20 % denominator of 10.4, as the four did, so that denominator grows by 4 (control plan: 32 to 36 counted
  controls, so FRAGILE needs 8 changing controls in place of 7; the eight, like the four, differ from the main setting
  in T1 and T2 by seeds only; proposal P-17 would take such controls out). Not changed here; for the PI. In a v4B
  v61M run the eight are verdict-inert, and the control-plan denominator stays at 26.
- v4B (A3.8, A4.6): the same in kind. On v4B M the eight settings convert the ML reading (V4B_K3_ML); with v6.1 M they
  convert the ML-typed events; the eight are verdict-inert (V4B_INERT), as the four were. A3.8 and A4.6 name the four
  joint settings of the v4B v61M run started at 1abc08ac, which keeps them. This answers the A4.6 note for the PI
  (S-F8, P-18).
- By construction the conversion enters neither Mc nor the choice of 3.4 for T1, T2 and T4 (conv and conv_class are
  not event keys; T4 classes its sequences by event count). It can enter the T3 choice: T3 scores each sequence
  against the null sequences of its cumulative-Mw bin (s1_tests: MW_BIN 0.5, POOL_MIN 20), so the number of scored
  sequences, and with it T3's testability in the uniform run, can depend on the conversion. Check of EL-058 (a
  control aligned with its rule can change the run 3.4 chooses), as confirmation: on the v6.1-layout fake at the
  dry-run sizes, the main setting, K3_ml_only, the four joint settings before and the eight settings after choose
  the same run for each test (T1 uniform; T2, T3 and T4 segment), with the same Mc_C and Mc_s and the same testable
  hot and cold segments per test in the uniform run. The fake does not put any test near the 3.4 switch.
- Tests: test_p18a_k3_conv_by_recording_class and test_k3_one_conversion_per_pair_and_segment (review EL-261; each
  segment of SEG_ORDER and an unknown name get the variant's conversion from one setting of each pair, on v6, v4B and
  v4B v61M plans); both fail at 1abc08ac. test_s1_v4b.py tests that named the joint settings now name the per-class
  ones.

## 18. References
- Abercrombie, R. E. (2021). Resolution and uncertainties of earthquake stress drop estimates. Phil. Trans. R. Soc. A
  379, 20200131. doi:10.1098/rsta.2020.0131
- Allmann, B. P., & Shearer, P. M. (2009). Global variations of stress drop for moderate to large earthquakes. J.
  Geophys. Res. 114(B1). doi:10.1029/2008JB005821
- Bath, M. (1965). Lateral inhomogeneities of the upper mantle. Tectonophysics 2, 483-514.
  doi:10.1016/0040-1951(65)90003-X
- Besag, J., & Clifford, P. (1991). Sequential Monte Carlo p-values. Biometrika 78, 301-304.
- Deichmann, N. (2017). Theoretical basis for the observed break in ML/Mw scaling. Bull. Seismol. Soc. Am. 107(2),
  505-520. doi:10.1785/0120160318
- Fischer, T., & Hainzl, S. (2017). Effective stress drop of earthquake clusters. Bull. Seismol. Soc. Am. 107(5),
  2247-2257. doi:10.1785/0120170035
- Hainzl, S., Zakharova, O., & Marsan, D. (2013). Impact of aseismic transients on the estimation of aftershock
  productivity parameters. Bull. Seismol. Soc. Am. 103(3), 1723-1732. doi:10.1785/0120120247
- Helmstetter, A., Kagan, Y. Y., & Jackson, D. D. (2006). Comparison of short-term and time-independent earthquake
  forecast models for southern California. Bull. Seismol. Soc. Am. 96(1), 90-106. doi:10.1785/0120050067
- Kuna, V. M., Nabelek, J. L., & Braunmiller, J. (2019). Mode of slip and crust-mantle interaction at oceanic transform
  faults. Nature Geoscience 12, 138-142.
- Lange, D., Ren, Y., & Grevemeyer, I. (2026). Seismicity, repeating earthquakes, and tomographic imaging of the Blanco
  Transform Fault System, Northeast Pacific. J. Geophys. Res. Solid Earth 131, e2025JB031584. doi:10.1029/2025JB031584
  Data release: Zenodo 16879726.
- Llenos, A. L., McGuire, J. J., & Ogata, Y. (2009). Modeling seismic swarms triggered by aseismic transients. Earth
  Planet. Sci. Lett. 281, 59-69. doi:10.1016/j.epsl.2009.02.011
- Llenos, A. L., & McGuire, J. J. (2011). Detecting aseismic strain transients from seismicity data. J. Geophys. Res.
  116, B06305. doi:10.1029/2010JB007537
- Marsan, D., Reverso, T., Helmstetter, A., & Enescu, B. (2013). Slow slip and aseismic deformation episodes
  associated with the subducting Pacific plate offshore Japan, revealed by changes in seismicity. J. Geophys. Res.
  118(9), 4900-4909. doi:10.1002/jgrb.50323
- Materna, K., Taira, T., & Burgmann, R. (2018). Aseismic transform fault slip at the Mendocino Triple Junction from
  characteristically repeating earthquakes. Geophys. Res. Lett. 45, 699-707.
- McGuire, J. J., Boettcher, M. S., & Jordan, T. H. (2005). Foreshock sequences and short-term earthquake
  predictability on East Pacific Rise transform faults. Nature 434, 457-461. doi:10.1038/nature03377
- McGuire, J. J., Collins, J. A., Gouedard, P., et al. (2012). Variations in earthquake rupture properties along the
  Gofar transform fault, East Pacific Rise. Nature Geoscience 5, 336-341. doi:10.1038/ngeo1454
- Munafo, I., Malagnini, L., & Chiaraluce, L. (2016). On the relationship between Mw and ML for small earthquakes.
  Bull. Seismol. Soc. Am. 106(5), 2402-2408. doi:10.1785/0120160130
- Ren, Y., Lange, D., & Grevemeyer, I. (2023). Seismotectonics of the Blanco Transform Fault System, Northeast Pacific:
  evidence for an immature plate boundary. J. Geophys. Res. Solid Earth 128, e2022JB026045. doi:10.1029/2022JB026045
- Ristau, J. (2004). Seismotectonics of western Canada from regional moment tensor analysis. PhD thesis, University
  of Victoria. Cited from the A3 seismology review (section 4.3.3); not re-read for A3.
- Roland, E., & McGuire, J. J. (2009). Earthquake swarms on transform faults. Geophys. J. Int. 178(3), 1677-1690.
  doi:10.1111/j.1365-246X.2009.04214.x
- Wells, D. L., & Coppersmith, K. J. (1994). New empirical relationships among magnitude, rupture length, rupture
  width, rupture area, and surface displacement. Bull. Seismol. Soc. Am. 84(4), 974-1002.
- Wilcock, W. S. D., et al. (2016). Seismic constraints on caldera dynamics from the 2015 Axial Seamount eruption.
  Science 354, 1395-1399.
- Zaliapin, I., & Ben-Zion, Y. (2013). Earthquake clusters in southern California I. J. Geophys. Res. 118, 2847-2864.
  doi:10.1002/jgrb.50179
- Zaliapin, I., & Ben-Zion, Y. (2016). A global classification and characterization of earthquake clusters. Geophys. J.
  Int. 207, 608-634. doi:10.1093/gji/ggw300
