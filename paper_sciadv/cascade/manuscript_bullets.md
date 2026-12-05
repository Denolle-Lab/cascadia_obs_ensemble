---
title: "Earthquakes cascade at cold boundaries and are driven at hot ones: bullet manuscript"
subtitle: "Science Advances, decision D-B121; this file D-B129. Bullets only (PI rule); the authors write the prose."
bibliography: ../references.bib
---

# Reading key

- Draft started 2026-12-05 by the paper stream (D-B129), branch paper/cascade-driven. Not on Overleaf: the PI reads it
  first (D-B129).
- Every result bullet has one tag:
  - **[known]**: the number exists now; the source follows in italics (report, table or section, catalog version).
  - **[pending Sx]**: the stage and decision that will supply it. A pending bullet states what will be measured, never
    the outcome.
- Stages (PLAN.md, D-B121):
  - **S0**: catalog v6.2 (D-B122, D-B126, D-B128, D-B155). Gate G0 = PI review of the acceptance report. On 2026-12-05
    14:50 the full relocation waits for the PI's look at the corrected model v0.4.3 (D-B155).
  - **S0-Q1**: Q1 swarm shares and b per segment recomputed on v6.2. Implied by "go on v6.2" (D-B121); no stream owns
    it yet.
  - **S1-syn**: S1 synthetic study and amendment A2 (D-B123; 8,800 catalogs, running on 2026-12-05).
  - **S1**: S1 real-data run (D-B123). Waits for G0 and PI approval of the rules (D-B140-D-B149); controls need about
    20 h (D-B127).
  - **S2-S7**: recorded, not started; each needs a PI go (D-B121).
- Source codes (all on the reports hub https://denolle-lab.github.io/cascadia_obs_ensemble/reports/ unless a path is
  given):
  - *Q1*: q1_slip_style.html (D-B115); tables in /wd1/mdenolle_data/paper_plan/q1_slip_style/tables/ (metrics_main.csv,
    tests_external.csv, controls_external.csv, nulls_units.csv). Catalog v6.1, plate boundaries v2.
  - *BPS*: b_per_segment.html; /wd1/mdenolle_data/paper_plan/cascade_driven/hub/b_per_segment_v61.csv. v6.1.
  - *PB2*: plate_boundaries_v2/index.html (D-B117), numbers as quoted on digest.html.
  - *PB61*: plate_boundaries_v61.html, section 1. v6.1.
  - *GB*: ngeo_gate_blanco.html (D-B118). *GG*: ngeo_gate_gorda.html (D-B118). v6.1.
  - *RS*: scoping_ridge_styles.html (D-B119 study 2). *PE*: scoping_plate_ends.html (D-B119 study 1).
  - *FIG2*: figures_v2/index.html (figure captions). v6.1.
  - *CAT*: /wd1/mdenolle_data/catalog_v6/v6.1/README_v6.1.md, table Counts.
  - *CHK*: paper_sciadv/cascade/checks/check_plan_numbers.txt (counts from the v6.1 catalog, families_zbz_v61.csv and
    the Q1 segment join; written 2026-12-05).
  - *RULES*: workflow/12_cascade_driven/RULES_catalog_tests.md (S1 pre-registration, commit 04bfadd0 plus amendment A1
    a3c997dd), section numbers.
  - *STAT*: workflow/12_cascade_driven/STATUS.md, section 4.
- Segment codes (plate boundaries v2, D-B117; groups D-B115):
  - Hot: AX Axial Seamount, JR Juan de Fuca ridge (other segments), EN Endeavour, EXR Explorer ridge, GR Gorda Ridge,
    BL Blanco transform, SOV Sovanco transform, MSH Mount St Helens.
  - Cold: GP Gorda plate interior, MFZ Mendocino fault zone, MTJ Mendocino triple junction, GS Gorda slab.
  - Neither group: JP and EXP (young plate interiors, out-group check), FA, SIF, IS, PU, CAS, OC, NAPA.
  - In S1 only BL, GR, JR, EN, EXR and SOV count as hot evidence; AX is the known-answer check; MSH is reported only
    (RULES section 1, D-B147 proposed).
- Citations are BibTeX keys of paper_sciadv/references.bib, every entry resolved from its DOI (build_bib.py).

# Title

- Working title (D-B121): "Earthquakes cascade at cold boundaries and are driven at hot ones".
- **[pending S1]** The title is allowed only if S1 returns SUPPORTS BOTH, Blanco is DRIVEN and the Mendocino fault zone
  CASCADE-CONSISTENT in T1 or T2, and the Explorer plate is not CASCADE-CONSISTENT in T1 *(RULES 10.5)*.
- Fallback titles, one per S1 verdict *(RULES 10.5)*:
  - SUPPORTS BOTH, but the transform pair or the Explorer check fails: "Hot plate boundaries are driven, cold ones
    cascade, across one plate system" (temperature and boundary type not separated).
  - SUPPORTS H-DRIVEN ONLY: "Earthquake sequences at hot plate boundaries need forcing beyond cascades".
  - SUPPORTS H-CASCADE ONLY: "Earthquakes at cold plate boundaries behave as cascades".
  - MIXED: "Cascades and driven sequences on every boundary of one plate".
  - NEITHER, REVERSED, CONFLICTING (gate G1): a descriptive title on how slip style splits across one plate.
  - Any FRAGILE verdict: the same title with "suggests" wording in the text.

# Teaser (one sentence)

- **[pending S1]** One sentence naming the verdict: where earthquakes trigger each other and where something else
  drives them, on every boundary of one plate.

# Abstract (bullets; one sentence each when written; Science Advances limit 150 words)

- Earthquake sequences grow in two ways: each earthquake triggers the next (cascade), or a process outside the
  earthquakes (fluid pressure, aseismic slip, dikes) raises the rate (driven).
- Which mode dominates has been tested one setting at a time, with different networks and methods
  [@McGuire2005; @Roland2009; @Fischer2017; @Danre2022].
- We test both on every boundary type of one plate system (ridges, transforms, a triple junction, a deforming plate,
  a slab, an arc), in one ocean-bottom and land catalog.
- **[known]** Swarms hold 18-29 % of earthquakes above completeness at the ridges, the Blanco transform and Mount St
  Helens, against 0.7-2.8 % at the Gorda plate, the Mendocino fault zone, the triple junction and the Gorda slab.
  *Q1 section 4.1; v6.1.*
- **[known]** Plate age, heat flow and b-value do not explain this split within boundary types. *Q1 section 6; BPS.*
- **[pending S1]** Tests registered before the data were read, against each segment's own cascade model: rate bursts,
  foreshocks, sequence shape, effective stress drop.
- **[pending S1]** Result sentence: which boundaries show forcing beyond cascades and which are consistent with
  cascades, with Axial Seamount's 2015 eruption as the known answer.
- **[pending S1]** Implication sentence: forecasting with cascade models works at cold boundaries and fails at hot
  ones (wording follows the verdict).

# Introduction

## Two ways to grow an earthquake sequence

- In a cascade, each earthquake changes stress around it and triggers later ones; statistical cascade models (ETAS)
  describe aftershock sequences with no outside forcing [@Ogata1988; @King1994; @Stein1999].
- In a driven sequence, a process outside the earthquakes sets the rate: fluid pressure [@Shapiro1997; @Hainzl2004],
  aseismic slip [@Lohman2007; @Llenos2009] or a dike [@Toda2002].
- Swarms, sequences with no dominant mainshock, are the usual sign of driving [@Vidale2006; @Roland2009;
  @Passarelli2018], but cascades with low triggering exponents also make swarm-like sequences
  [@Helmstetter2002; @Hainzl2013a], and cascades alone make some foreshocks [@Helmstetter2003a].
- The difference matters for forecasting: cascade models calibrated on aftershocks under-predict foreshocks and bursts
  where sequences are driven [@McGuire2005; @Llenos2011].

## What single-setting studies found

- East Pacific Rise transforms: about 100 times more foreshocks than an ETAS model calibrated on aftershocks, read as
  aseismic slip before mainshocks [@McGuire2005; @McGuire2008].
- Gofar transform: a week-long foreshock swarm before the 2008 Mw 6 [@McGuire2012].
- Transform swarms and the Salton Trough: migration near 1 km per hour and effective stress drops of 0.1-1 MPa,
  against 2-10 MPa for mainshock-aftershock sequences [@Roland2009; @Lohman2007].
- The effective stress drop of a cluster (total moment over its volume) separates driven from triggered sequences
  [@Fischer2017].
- Swarm migration in natural and induced swarms points to aseismic slip in most of them [@Danre2022; @Ross2020].
- An ETAS model fitted to a catalog with transients absorbs the forcing (K too high, alpha too low), so the null must
  be calibrated away from the bursts [@Hainzl2013a]; time-varying backgrounds and rate scans detect transients
  [@Hainzl2005; @Llenos2011; @Marsan2013; @Kumazawa2013; @Kattamanchi2017].

## What cross-setting studies found

- Nearest-neighbour clustering separates swarm-like clusters in hot, thin crust from burst-like aftershock clusters
  in cold crust, in southern California [@Zaliapin2013; @Zaliapin2013a] and globally [@Zaliapin2016].
- A damage-rheology model predicts fewer aftershocks where heat flow is high [@BenZion2006].
- These studies classify cluster shape across regions with different networks and magnitude scales; they do not test
  whether the sequences need forcing from outside the earthquakes.

## The Juan de Fuca, Gorda and Explorer plate system

- Spreading ridges with and without a hotspot, two long transforms, a triple junction, a deforming oceanic plate, a
  subducting slab, a forearc and an arc lie within 1,000 km.
- The Cascadia Initiative ocean-bottom array (2011-2015) recorded all of them at the same time, with land stations.
- Regional precedents, one setting each:
  - Gorda: static stress interactions among M >= 5.9 earthquakes [@Rollins2010]; strike-slip earthquakes and the
    interface near the triple junction [@Gong2018].
  - Blanco: mantle creep episodes trigger swarms, and swarms precede large earthquakes [@Kuna2019]; OBS catalogs
    [@Ren2023; @Lange2026; @Journeau2026].
  - Mendocino: the eastern transform creeps at about 65 % of the plate rate [@Materna2018]; its large earthquakes have
    few foreshocks [@Liu2026].
  - Axial Seamount: the 2015 eruption, with tidally modulated seismicity and a dike [@Wilcock2016; @Nooner2016].
  - Endeavour: long-term cabled catalogs [@Krauss2023; @Krauss2025].
- **[known]** Our earlier analysis of this catalog found the swarm split by boundary setting (Results) but no thermal
  control within boundary types. *Q1 section 6; v6.1.*

## Gap and what is new

- No study has applied the same tests of outside forcing to every boundary type of one plate, in one catalog, with one
  network, one magnitude scale and one clustering.
- New here:
  - The same four tests on every boundary segment with enough events, each against its own cascade model, simulated
    and processed by the same code; **[known]** on v6.1 counts that is 2 hot and 4 cold segments, plus the Axial known
    answer and the Explorer plate out-group. *RULES section 3.4.*
  - Tests, thresholds and decision table registered before any statistic was computed on real data (RULES commit
    04bfadd0), with power from synthetic catalogs with planted forcing.
  - A known answer inside the data set (Axial Seamount's 2015 eruption) that the rate test must detect.
- Hypotheses (D-B121):
  - H-cascade, cold boundaries (GP, MFZ, MTJ, GS): sequences are explained by earthquakes triggering earthquakes.
  - H-driven, hot boundaries (BL, GR and the other ridge segments): sequences need forcing from outside the
    earthquakes.
  - "Both modes on both groups" is a valid outcome; it changes the title, not the paper (PLAN.md section 2).

# Results

## 1. One catalog for every boundary type of one plate

- **[known]** Catalog v6.1 holds 172,342 events; 171,996 are located with NonLinLoc and source-specific station terms
  in model v0.4.2; 131,095 have a magnitude; none lies above the ground or seafloor. *CAT, Counts.*
- **[known]** 135,317 located tier A-C earthquakes fall in 21 segments, 19 of them on plate boundaries. *PB61 section
  1; v6.1.*
- **[known]** Picks come from 351 ocean-bottom and 377 land stations. *FIG2, Fig. 1 caption; v6.1.*
- **[known]** Redrawn plate boundaries (v2) move the Mendocino transform 8.6 km north of PB2002 and the Blanco
  transform 6.0 km south, with step-overs of 12.4 and 3.1 km; 727 of 135,433 earthquakes change segment. *PB2 (digest);
  D-B117.*
- **[known]** Offshore coverage is 2012-2015, the ocean-bottom years; at Axial 18,961 of 21,171 events are from the
  2015 eruption year. *STAT; RULES section 2.*
- **[known]** Segment completeness for the S1 event set ranges from Mc 0.45 at Axial to 2.15 on the Gorda Ridge; the
  uniform Mc for the group comparison is 2.15. *RULES section 3.4, planning table; v6.1.*
- **[known]** Horizontal location errors (median, 1 sigma per coordinate) are 0.36 km at Axial, 0.50-0.70 km at GS,
  GP, MTJ and MFZ, 0.92-0.99 km at BL and GR, 2.53 km at JR. *RULES section 3.6; v6.1.*
- **[pending S0]** The same numbers on catalog v6.2: events, tiers, magnitudes, Mc per segment, location errors.
- **[pending S0]** v6.2 acceptance: no event above the surface, Axial tier A-B share within 2 km of the seafloor,
  Gorda Ridge axis D90, offsets from moment-tensor centroids, misfit against v6.1 (D-B122).

## 2. Hot boundaries release slip in swarms, cold boundaries in mainshock-aftershock sequences

- **[known]** Swarm share of earthquakes above Mc, hot boundaries: AX 29.2 %, MSH 28.4 %, BL 24.6 %, GR 20.3 %, JR
  18.3 %. *Q1 section 4.1, metrics_main.csv; v6.1, boundaries v2.*
- **[known]** Cold boundaries: GP 0.7 %, MTJ 1.0 %, MFZ 1.1 %, GS 2.8 %. *Q1 section 4.1; v6.1.*
- **[known]** The lowest hot segment (JR, 18.3 %) is 6.5 times the highest cold segment (GS, 2.8 %). *Q1 section 4.1.*
- **[known]** The split holds after reclustering at a uniform Mc of 2.15 (hot median 23.5 %, cold 1.5 %). *Q1 section
  5; v6.1.*
- **[known]** The lowest hot segment stays above the highest cold segment in 18 of 18 runs (12 clustering variants,
  completeness variants, catalog v6.0). *Q1 section 5.*
- **[known]** Swarm shares of v6.0 and v6.1 have a rank correlation of 0.98 across segments. *Q1 section 5.*
- **[known]** Time-shuffled catalogs make far fewer swarms than observed at AX, BL, GR and MSH (4 of 4 above the null
  95th percentile). *Q1 section 5, nulls_units.csv.*
- **[known]** At Axial, event density alone makes half of the swarm share (time-shuffle null mean 14.7 % against 29.2
  % observed). *Q1 section 5.*
- **[known]** Cold families carry a dominant mainshock far more often than random magnitude order gives (GP 0.7 %
  against a magnitude-shuffle null of 57 %; MFZ 1.1 % against 12.5 %; MTJ 1.0 % against 13.2 %; GS 2.8 % against
  11.5 %). *Q1 section 5.*
- **[known]** At AX, JR and MSH the families cannot be told from random magnitude order; GR and BL sit in between.
  *Q1 section 5.*
- **[known]** Median swarm duration is 0.03 day at AX, 0.55 day at BL, 1.05 days at GR and 2.67 days at JR. *Q1 section
  4.1 table; v6.1.*
- **[known]** Burstiness of inter-event times is 0.88 at AX, 0.67 at BL, 0.61 at MFZ and 0.40 at GP. *FIG2, Fig. 6
  caption; v6.1.*
- **[known]** v6.1 families: 1,003 mainshock-aftershock, 913 multiplets, 209 swarms; 86 swarms and 88
  mainshock-aftershock families have 20 or more events. *CHK (families_zbz_v61.csv).*
- **[known]** This split generated the hypotheses, so it is described here, not tested. *Q1 section 4.1; RULES section
  2.*
- (Interpretation) It reproduces the hot-cold ordering of [@Zaliapin2016] inside one catalog.
- **[pending S0-Q1]** The same table on catalog v6.2, the primary catalog of the paper (D-B121, D-B123).

## 3. What does not split hot from cold

- **[known]** b-value (Aki-Utsu) on hot boundaries: AX 0.80, MSH 1.02, BL 1.19, GR 1.41, JR 1.41. *BPS,
  b_per_segment_v61.csv; v6.1.*
- **[known]** b-value on cold boundaries: MTJ 0.92, MFZ 1.00, GS 1.09, GP 1.18; b does not split hot from cold.
  *BPS; v6.1.*
- **[known]** b-positive agrees with Aki-Utsu within 0.1 on 6 of 9 hot and cold segments; it is higher at AX (1.02),
  BL (1.35) and GP (1.33). *BPS.*
- **[known]** Across 45 oceanic 0.2-degree cells the swarm share falls with plate age (Spearman -0.43, Holm-adjusted
  p 0.008), but the 1-degree block-bootstrap interval is -0.78 to +0.29. *Q1 section 4.2, tests_external.csv.*
- **[known]** Within boundary types the age effect is +0.03 (Holm p 1.0): the registered thermal control is
  inconclusive. *Q1 sections 4.2 and 6.*
- **[known]** Of 13 cells older than 2 Myr, one has swarms. *Q1 section 4.2.*
- **[known]** Heat flow shows no significant relation (Spearman +0.30, Holm p 0.24); there is no heat-flow value on the
  Blanco transform. *Q1 section 4.2.*
- **[known]** Along the Blanco, releasing step-overs are not richer in swarms (-7.9 percentage points, one-sided p
  0.70); power at 10 points was 0.20, so the gate test was inconclusive. *GB.*
- **[known]** Swarm share rises from east to west along the Blanco (Spearman 0.60 over 54 bins). *GB.*
- **[known]** In-situ Vp/Vs of families could not be tested: 27 of 2,097 families gave a valid value (7 swarms, 18
  mainshock-aftershock). *Q1 section 4.4.*
- (Interpretation) Temperature proxies track the boundary types but do not explain the split within them; the paper
  therefore asks what drives the sequences, not what sets their shape.

## 4. Rate bursts beyond cascades (T1)

- **[known]** Testable on v6.1 counts at the uniform Mc of 2.15: BL 2,146 and GR 479 events (hot evidence); GP 431,
  MFZ 356, MTJ 458 and GS 255 (cold). *RULES section 3.4, planning table.*
- **[known]** JR (90 events at Mc 2.15) and EN, EXR, SOV (fewer than 60) are below the 200-event floor, so the hot
  evidence is two segments. *RULES section 3.4.*
- **[pending S1]** T1 call per segment (DRIVEN, CASCADE-CONSISTENT, UNDETERMINED) for BL, GR, GP, MFZ, MTJ, GS.
- **[pending S1]** Known answer: T1 must call AX DRIVEN; if it does not, T1 is declared insensitive and no title claim
  is made *(RULES 9.4)*.
- **[pending S1]** AX result with and without the January-June 2015 interval *(RULES 10.4)*.
- **[pending S1]** Windows above the null 95th percentile: dates, lengths, excess events over the cascade model,
  station epoch of each window.
- **[pending S1]** Fitted cascade parameters per segment (alpha, branching ratio), real and calm fits.
- **[pending S1]** Out-group check: EXP and JP. If EXP, a young plate interior, is CASCADE-CONSISTENT, the claim is
  worded by boundary type, not temperature *(RULES 9.5)*.
- **[pending S1-syn]** T1 false-alarm rate on cascade-only catalogs and power at 5-40 % forced events, by catalog size.

## 5. Foreshocks on the two transforms (T2)

- **[known]** Isolated mainshocks at Mc + 1.5 on v6.1: BL 59, MTJ 32, GS 40, MFZ 11, GP 3, GR 0. *RULES section
  3.4.*
- **[known]** Only BL is testable among the hot evidence segments, so T2 cannot support or reject H-driven; the
  BL-MFZ pair, same boundary type, is reported first. *RULES sections 3.4 and 6.*
- **[pending S1]** Share of mainshocks with foreshocks at BL and MFZ against calm-fit cascade simulations, in three
  windows (15 km and 1 hour; 10 km and 2 days; 20 km and 7 days).
- **[pending S1]** T2 for the cold segments MTJ and GS (H-cascade support or blocking).
- A Blanco excess and a Mendocino deficit would repeat published results [@Kuna2019; @Liu2026]; the new part is the
  same test on the other boundaries *(RULES section 2)*.

## 6. Sequence shape and effective stress drop (T3, T4)

- **[pending S1]** T4: timing of the largest event in each sequence against cascade sequences of the same size, per
  segment and group.
- **[pending S1]** T4 secondary: moment before the largest event, Båth difference [@Bath1965].
- **[pending S1]** Raw hot-cold differences of these quantities, shown and labelled "restates Q1" *(RULES section 8)*.
- **[pending S1]** T3: effective stress drop of sequences with 20 or more events against cascade sequences of the same
  total moment; T3 can support H-driven only *(RULES section 7)*.
- **[pending S1]** Median effective stress drop per segment, descriptive, with the ML-to-Mw conversion range.
- **[pending S1-syn]** Whether T3, T2 and T4 stay tests or become descriptive under rule 12.4 (power below 0.5 at 20 %
  forcing).
- **[known]** The 2015-06-01 West Blanco sequence had three events of Mw 5.80, 5.44 and 5.89 within 14 hours; this was
  seen before the rules were written, so T4 is not blind for that sequence. *RULES section 15.*

## 7. Verdict and robustness

- **[pending S1]** Overall verdict by the decision table (SUPPORTS BOTH, SUPPORTS H-DRIVEN ONLY, SUPPORTS H-CASCADE
  ONLY, MIXED, NEITHER, REVERSED, CONFLICTING) *(RULES section 10.2)*.
- **[pending S1]** FRAGILE label: verdict changes with catalog v6.1 (K7), with the largest episode of each segment
  removed (K8), or in more than 20 % of the other controls *(RULES 10.4)*.
- **[pending S1]** Leave-one-segment-out group scores *(RULES 9.3)*.
- **[pending S1]** Triggering from outside the segment: windows and sequences within 7 days after a regional M >= 6,
  or after an M >= 5 within 30 km outside the segment, flagged and removed in K17 (example: a Blanco sequence began 35
  hours after the 2014 Gorda plate Mw 6.8) *(RULES 3.8)*.

## 8. Mechanism evidence where it exists (supporting)

- **[known]** On v6.1, migration is resolvable in 151 families and 3 of 47 resolvable swarms migrate. *CHK.*
- **[known]** The two larger migrating swarms (Blanco, June 2015, 221 events; Gorda Ridge, May 2013, 49 events) spread
  at 2.2 and 3.1 km/day with D90 of 40 and 43 m²/s. *CHK.*
- **[known]** v6.1 relative locations come from source-specific station terms and waveform coherence, without
  waveform double-difference, which limits migration detection. *PLAN.md section 1; CAT.*
- **[known]** Axial is the known driven case: before the 2015 eruption rates reached thousands of events per day with
  about 6 times more events at low tide [@Wilcock2016]. *RULES section 2.*
- **[pending S2]** Per-family double-difference relocation and migration envelopes: dike-like (0.1-1 m/s), diffusive
  (sqrt t), none (H-ridge, PLAN.md section 2).
- **[pending S4]** Focal mechanisms of family members (relative polarities, moment tensors for M >= 3.5).
- **[pending S5]** Coda moments and spectral-ratio stress drops; rupture radii for T3 in place of an assumed stress
  drop.
- **[pending S6]** In-situ Vp/Vs before, during and after swarm bursts; a pore-pressure rise should raise Vp/Vs.
- **[pending S7]** Static stress changes from the Mw >= 4.5 tensors against an ETAS null.

## 9. Depth in validated subsets (supporting)

- **[known]** v6.1 offshore depths are biased deep: offshore, model v0.4.2 kept its starting values and has no oceanic
  Moho (Vp 7.10 km/s at 12 km). *RS; D-B122.*
- **[known]** With a 7.9 km/s mantle in 1-D tests, Gorda Ridge axis events move from 15.2 to 4.2 km below the seafloor
  at equal misfit. *RS.*
- **[known]** On v6.1, our depths of M >= 4 events are 20-23 km deeper than moment-tensor centroids. *GG.*
- **[known]** At Axial, events located with more than two picks beyond 20 km sit near 11 km, against 1.9 km for events
  located by the caldera array alone. *RS.*
- **[known]** Share of tier A-C earthquakes with a picked station closer than the focal depth: AX 1.00, MSH 0.93, MTJ
  0.72, GS 0.59, GP 0.18, GR 0.15, MFZ 0.09, BL 0.06, JR 0.01. *CHK; v6.1.*
- **[known]** The Gorda depth gate was inconclusive: an independent OBS catalog puts the base of Gorda plate seismicity
  11.4-20.2 km below the 800 °C isotherm, but 881 of its 988 events belong to the 2014 Mw 6.8 sequence. *GG.*
- **[pending S0]** Depth of seismicity against isotherms in validated subsets only: Axial, onshore-recorded Mendocino
  events, moment-tensor centroids, station-jackknife-reliable events (D-B121, D-B122).
- **[pending S0]** Whether depths differ between swarm and mainshock-aftershock families in the same segment.
- No depth from catalog v4 or v4.1 is used (D-B057). No S1 test uses depth *(RULES 3.6)*.

# Discussion

## The one result

- **[pending S1]** One bullet stating the verdict in the permitted wording of RULES 10.5, with the number of segments
  behind each half.
- **[pending S1]** If SUPPORTS BOTH: at the hot boundaries, sequences need forcing beyond cascades; at the cold ones,
  the data exclude 5 % forced events at the 5 % level.
- **[pending S1]** If the verdict falls short: what the split of Results 2 still shows, and which stage (S2, S5, S6)
  can test the forcing directly (gate G1).

## Temperature or boundary type?

- **[known]** The hot and cold groups differ in boundary type as well as temperature, and no age effect exists within
  types. *Q1 section 6.*
- **[known]** The only like-for-like pair is the two transforms: BL (median plate age 0.68 Myr, swarm share 24.6 %) and
  MFZ (3.80 Myr, 1.1 %). *Q1 section 4.1 table.*
- **[pending S1]** The transform pair in T1 and T2 decides whether the claim can be about temperature *(RULES 10.5)*.
- **[pending S1]** The Explorer plate out-group decides whether "hot" means young plate or ridge-transform setting
  *(RULES 9.5)*.

## Creep without swarms: the Mendocino fault zone

- The eastern Mendocino transform creeps at about 65 % of the plate rate [@Materna2018], yet **[known]** its swarm
  share is 1.1 % *(Q1)*, and its large earthquakes have few foreshocks [@Liu2026].
- Steady creep acts as a constant background rate, which a cascade model with a stationary background absorbs; T1
  detects only changes in rate.
- So "cascade" at a cold boundary means no transient forcing, not no aseismic slip; the claim must be worded that way.
- At Blanco, creep comes in episodes that trigger swarms [@Kuna2019]: transient forcing.

## What drives the hot boundaries

- Candidate forcing: transient aseismic slip [@McGuire2005; @Roland2009; @Kuna2019], fluid pressure [@Shapiro1997;
  @Hainzl2004], dikes [@Wilcock2016; @Toda2002].
- Catalog tests detect forcing but cannot name it.
- **[pending S2]** Migration speed and shape separate dikes from diffusion from slip fronts.
- **[pending S6]** A Vp/Vs rise during bursts would point to pore pressure.
- **[pending S5]** Low effective stress drop relative to event stress drops would point to aseismic slip
  [@Fischer2017; @Danre2022].
- Thermal models of oceanic transforms predict a thin seismogenic layer bounded near 600 °C
  [@Abercrombie2001; @Roland2010; @Boettcher2004]; how this relates to driven sequences waits for S0 depths.

## Relation to cross-setting studies

- Earlier studies classified clusters by shape across regions and catalogs [@Zaliapin2013; @Zaliapin2016;
  @BenZion2006].
- Here shape is the starting point (Results 2), and the tests ask whether each segment's sequences exceed its own
  cascade model.
- **[known]** Shape alone misleads at Axial, where event density makes half of the swarm share. *Q1 section 5.*

## Forecasting

- **[pending S1]** If cold boundaries are cascade-consistent: ETAS forecasts calibrated on aftershocks apply there.
- **[pending S1]** If hot boundaries are driven: cascade forecasts miss the bursts; foreshock and swarm alerts need a
  forcing term [@McGuire2005; @Llenos2011].

## Limits

- **[known]** The hot evidence is two segments (BL, GR) and the cold group four; no group-level permutation test can be
  significant (floor 1/15 for 2 against 4). *RULES 9.3 and 14.*
- S1 is not out of sample: v6.2 relocates the same picks that produced the split, and the groups were fixed after the
  swarm table was seen *(RULES section 2)*.
- The window is the ocean-bottom period (2012-2015); detection changes at redeployments are handled by station epochs
  and gaps, not removed *(RULES 3.3)*.
- **[known]** On v6.1, 384-404 days at BL, GR, GP and MFZ had no nearby ocean-bottom station and are excluded. *RULES
  3.3.*
- **[known]** In bursts many events have no magnitude (share with a magnitude: AX 53 %, GR 72 %, BL 81 %); they enter
  only control K16. *RULES 3.2.*
- Near-recorded ML saturates above about Mw 5 (PLAN.md section 1); S5 coda moments would remove this.
- The temporal model ignores space, so triggering from a neighbouring segment can look like forcing (control K17).
- Everything seen before the tests is listed *(RULES section 15)*.

## Outlook

- **[pending S2-S7]** Waveform relocation, mechanisms, stress drops and Vp/Vs name the forcing where the catalog tests
  find it.
- The same rules and code can run on other plate systems (D-B120).

# Materials and Methods

## Data and catalog

- Continuous data from land and ocean-bottom stations, 2010-2016, including the Cascadia Initiative array; picks from
  an ensemble of deep-learning pickers [@Mousavi2020; @Yuan2023] in SeisBench [@Woollam2022]; association with GENIE
  [@McBrearty2023] (catalog v4.1, I. McBrearty).
- Picks re-timed on drifting channels and clock-corrected (catalog v6.1 README).
- **[pending S0]** Hypocentres of catalog v6.2: NonLinLoc with source-specific station terms and waveform coherence
  [@Lomax2021], in model v0.4.3 (D-B122); v6.1 used model v0.4.2.
- **[pending S0]** Model v0.4.3: oceanic sediment, crust and mantle where v0.4.2 is unresolved, from published
  refraction values with DOI (literature table of the v6.2 stream); choices proposed as D-B130-D-B139, sediment field
  per D-B155.
- **[pending S0]** No negative travel-time node in any grid (D-B128); depth-reliable flag from a station jackknife
  (D-B139, proposed).
- Magnitudes: local magnitudes from a joint inversion of Wood-Anderson amplitudes anchored to ComCat; regional
  moment-tensor Mw replaces ML at Mw >= 4.5 (catalog v6.1 README).
- **[known]** 109 events carry a tensor Mw (86 Mw, 23 Mw_cal); 3,920 events have M >= 2.5, 407 have M >= 3.5. *CHK;
  v6.1.*
- Event flags remove ComCat explosions, quarry blasts and the Mount St Helens analog test signal (D-B108).
- v4 and v4.1 depths are not used (D-B057).

## Segments and groups

- Segments from plate boundaries v2 (D-B117): redrawn Gorda Ridge, Blanco and Mendocino traces, PB2002 [@Bird2003]
  north of 48.4°N; assignment code pb_common.assign_segments, recomputed from each catalog's hypocentres.
- Groups fixed in D-B115; AX known answer, MSH reported only, EXP and JP out-group (RULES section 1).

## Clustering, completeness and b

- Nearest-neighbour clustering in time, space and magnitude [@Baiesi2004; @Zaliapin2008; @Zaliapin2013a];
  threshold from a two-component Gaussian mixture.
- Families of 5 or more events typed swarm when two of three hold: largest minus second magnitude below 0.5, 20 % or
  more of events before the largest, a deep trigger tree [@Zaliapin2013; @Vidale2006].
- Mc by maximum curvature + 0.2; b by Aki-Utsu above Mc and by b-positive [@vanderElst2021]; Mc maps by three methods
  [@Wiemer2000; @Woessner2005].
- Q1 tests registered before any covariate correlation (2026-11-27 13:26 PST, commit 109915b8); covariates: plate age
  [@Seton2020], heat flow [@Group2024], sediment [@Straume2019].

## Catalog tests T1-T4 (S1)

- Registered in RULES_catalog_tests.md (commit 04bfadd0, 2026-12-05 12:34 PST; amendment A1 a3c997dd, 13:10 PST)
  before any statistic on real data.
- Cascade model per segment: temporal ETAS [@Ogata1988] with the background constant within each station epoch,
  fitted by maximum likelihood (RULES 4.1).
- T1: largest log-likelihood ratio of a constant extra rate in windows of 1 hour to 60 days against the fitted model, a
  scan in time [@Marsan2013]; null by parametric bootstrap with refit; sequential Monte Carlo p-values [@BESAG1991].
- T2: share of isolated mainshocks with foreshocks in three space-time windows [@McGuire2005; @McGuire2012], min-p
  over windows.
- T2-T4 nulls from the calm fit, with the T1 burst windows set aside, because a fit to a forced catalog absorbs the
  forcing [@Hainzl2013a].
- T3: effective stress drop (7/16) M0 / r³ of sequences [@Fischer2017] against null sequences of the same total
  moment; M0 from Mw [@Hanks1979]; Mw from ML with a scaling break at M 3 [@Deichmann2017; @Munafo2016].
- T4: normalised time of the largest event against null sequences of the same size class; Båth difference secondary
  [@Bath1965].
- Short-term incompleteness after M >= 4.5 events excluded [@Helmstetter2006]; recording gaps and station epochs from
  ocean-bottom station-days (RULES 3.3).
- Segment calls with Benjamini-Hochberg control within each family [@Benjamini1995]; CASCADE-CONSISTENT is an
  equivalence call that excludes 5 % forced events (RULES 9.1).
- Decision table, falsification rules and permitted claims fixed in RULES section 10; 34 controls (K1-K18), each with
  its own calibration check (D-B127).
- **[pending S1-syn]** Synthetic study: 8,800 space-time ETAS catalogs with planted bursts, diffusive fronts and slip
  fronts; false-alarm rates, power and the equivalence thresholds q95_ref (RULES section 12).
- Seeds, commit SHAs and md5 of the catalog and rules written to every output (RULES 4.7, 13).

## Stages S2-S7 (if the PI says go)

- S2: tomoDD relocation-only per family with cross-correlation differential times [@Zhang2003; @Waldhauser2000];
  GrowClust as alternative [@Trugman2017].
- S4: relative polarities from cross-correlation sign [@Shelly2016], SKHASH [@Skoumal2024; @Hardebeck2002].
- S5: coda moments [@Mayeda2003]; spectral ratios; stress-drop uncertainty [@Abercrombie2021; @Allmann2009].
- S6: in-situ Vp/Vs from P and S differential times [@Lin2007].
- S7: static Coulomb stress change [@King1994].

## Data and code availability

- Code: https://github.com/Denolle-Lab/cascadia_obs_ensemble (workflow/12_cascade_driven, workflow/11_paper_plan).
- Catalog, families, S1 tables: Zenodo record minted at submission (now a private draft; PI decides when public).
- Decisions log: workflow/10_tomography/DECISIONS.md.

# Supplementary Materials (plan)

- Text S1. Catalog v6.2: relocation, acceptance tests, depth-reliable flag **[pending S0]**.
- Text S2. Velocity model v0.4.3 offshore: literature table, sensitivity arms (mantle 7.8/8.2 km/s, crust 5/7 km)
  **[pending S0]**.
- Text S3. Plate boundaries v2 against PB2002 **[known]** *PB2*.
- Text S4. Clustering and the Q1 controls: 22 control runs, 18 hot-cold runs, both shuffle nulls **[known]** *Q1
  section 5*.
- Text S5. Thermal and fluid controls: age and heat-flow regressions (inconclusive), in-situ Vp/Vs (not testable)
  **[known]** *Q1 sections 4.2-4.4*.
- Text S6. Gate tests: Blanco step-overs (inconclusive) **[known]** *GB*; Gorda depths (inconclusive, redo on v6.2)
  **[known]** *GG* **[pending S0]**.
- Text S7. b per segment, both estimators **[known]** *BPS*.
- Text S8. S1 rules in brief, amendments A1 and A2, everything seen before the tests **[known]** *RULES*
  **[pending S1-syn]** (A2).
- Text S9. Synthetic study: scenarios, false alarms, power, dependence of T2-T4 on T1 **[pending S1-syn]**.
- Text S10. Station epochs, recording gaps, short-term incompleteness per segment **[known on v6.1]** *RULES 3.3*
  **[pending S0]** (v6.2).
- Text S11. Controls K1-K18 and their verdicts **[pending S1]**.
- Text S12. Depth in validated subsets **[pending S0]**.
- Tables: S1 segments with counts, Mc, location errors; S2 Q1 metrics per segment; S3 b per segment; S4 S1 calls per
  test and segment; S5 control verdicts; S6 synthetic power table.

# References not resolved or not added

- Holm 1979 (Scand. J. Stat.; no DOI); Aki 1965 (Bull. Earthq. Res. Inst.; no DOI).
- Niksejel & Zhang 2026 OBS catalog of Gorda and Mendocino (used by the Gorda gate; no DOI found).
- Gong et al. 2025 GrowClust catalog of the triple junction (used by the Gorda gate; no DOI found).
- Velocity-model sources of v0.4.3 (Horning et al. 2016, Han et al. 2018, Zhu et al. 2020, Grevemeyer et al. 2018, Au
  & Clowes 1984): their DOIs are in the v6.2 stream's literature table and are added when S0 is accepted.
