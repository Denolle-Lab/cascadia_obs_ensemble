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
- K1 completeness: Mc_C + 0.3; a separate uniform Mc per group; the other of the two runs of 3.4.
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
