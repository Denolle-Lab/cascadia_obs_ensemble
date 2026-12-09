---
title: "Earthquakes cascade at cold boundaries and are driven at hot ones: bullet manuscript"
subtitle: "Science Advances, decision D-B121; this file D-B129. Bullets only (PI rule); the authors write the prose."
bibliography: ../references.bib
---

# Reading key

- Draft of 2026-12-05 by the paper stream (D-B129), branch paper/cascade-driven, revised after three reviews
  (review_round1.md). Not on Overleaf until the PI has read it (D-B129).
- D-B numbers are entries of the project decisions log (workflow/10_tomography/DECISIONS.md on branch tomo/tiles).
- Tags:
  - **[known]**: the number exists now; its source follows in italics (report, table or section, catalog version).
  - **[pending Sx]**: the stage that will supply it, and its decision. A pending bullet says what will be measured,
    never the outcome.
  - (Interpretation): an inference from known results or literature, not a result.
  - Bullets without a tag in Introduction, Discussion and Methods state design, literature or method.
- Stages (PLAN.md, D-B121). These codes are project stages, not supplement numbers (the supplement uses "text S1",
  "fig. S1"):
  - **S0**, catalog v6.2 (D-B122, D-B126, D-B128, D-B155). Gate G0 = PI review of the acceptance report. Since
    2026-12-05 14:50 the full relocation waits for the PI's look at the corrected model v0.4.3 (D-B155).
  - **S0-Q1**, swarm shares and b per segment recomputed on v6.2. Implied by "go on v6.2" (D-B121); no stream owns it.
  - **S1-syn**, the S1 synthetic study and its amendment A2 (D-B123; 8,800 synthetic catalogs, running on
    2026-12-05).
  - **S1**, the S1 real-data run (D-B123). Waits for G0 and PI approval of the rules (proposed D-B140-D-B149); its
    controls need about 20 h (D-B127). Gate G1: if the tests do not separate the groups, the paper falls back to the
    descriptive split and mechanism evidence (PLAN.md).
  - **S2-S7**, recorded, not started, each needs a PI go (D-B121): S2 waveform double-difference relocation per
    family, S3 one waveform pull, S4 focal mechanisms, S5 coda moments and stress drops, S6 in-situ and time-lapse
    Vp/Vs, S7 static stress triggering.
- Source codes (reports hub https://denolle-lab.github.io/cascadia_obs_ensemble/reports/ unless a path is given):
  - *Q1*: q1_slip_style.html (D-B115); tables in /wd1/mdenolle_data/paper_plan/q1_slip_style/tables/ (metrics_main.csv,
    tests_external.csv, controls_external.csv, nulls_units.csv). Catalog v6.1, plate boundaries v2.
  - *BPS*: b_per_segment.html; /wd1/mdenolle_data/paper_plan/cascade_driven/hub/b_per_segment_v61.csv. v6.1.
  - *GB*: ngeo_gate_blanco.html (D-B118). *GG*: ngeo_gate_gorda.html (D-B118). *RS*: scoping_ridge_styles.html
    (D-B119). v6.1.
  - *FIG2*: figures_v2/index.html, figure captions. v6.1.
  - *CAT*: /wd1/mdenolle_data/catalog_v6/v6.1/README_v6.1.md, table Counts.
  - *CHK*: paper_sciadv/cascade/checks/check_plan_numbers.txt, counts from the v6.1 catalog (md5 1cd909b5),
    families_zbz_v61.csv and the Q1 segment join, written 2026-12-05.
  - *RULES*: workflow/12_cascade_driven/RULES_catalog_tests.md (S1 rules, commit 04bfadd0, amendment A1 a3c997dd),
    section numbers.
  - *PLAN*: workflow/12_cascade_driven/PLAN.md. *STAT*: workflow/12_cascade_driven/STATUS.md, section 4.
- Groups and segments (plate boundaries v2, D-B117; groups D-B115). The labels hot and cold name settings; the paper
  does not measure temperature, and the Q1 thermal test was inconclusive:
  - Hot (spreading-related and volcanic settings): AX Axial Seamount, JR Juan de Fuca ridge (other segments), EN
    Endeavour, EXR Explorer ridge, GR Gorda Ridge, BL Blanco transform, SOV Sovanco transform, MSH Mount St Helens.
  - Cold (swarm-poor settings): GP Gorda plate interior, MFZ Mendocino fault zone, MTJ Mendocino triple junction, GS
    Gorda slab. Two of them (GP, GS) are not plate boundaries.
  - S1 roles (RULES section 1, proposed decision D-B147, not yet adopted): hot evidence BL, GR, JR, EN, EXR, SOV; known
    answer AX; reported only MSH; out-group JP and EXP (young plate interiors).
  - Other segments, in neither group: FA forearc, SIF and IS (subduction-related, offshore Washington and Oregon), PU
    Puget, CAS Cascades, OC and NAPA (other onshore).
  - The final text uses names, not codes.
- Terms: Mc, magnitude of completeness. b, Gutenberg-Richter slope (Aki-Utsu estimate above Mc; b-positive from
  magnitude differences of consecutive events). ETAS, the epidemic-type aftershock model: a background rate plus
  offspring of every earlier event; alpha sets how fast productivity grows with magnitude; the branching ratio is the
  share of events that are offspring. Calm fit: the ETAS fit with the T1 burst windows set aside. Effective stress
  drop: total moment of a sequence over the cube of its radius. Båth difference: largest minus second-largest
  magnitude. Multiplet: a family of 2-4 events. Tier A-C: location quality classes of the catalog. OBS: ocean-bottom
  seismometer. PB2002: the global plate-boundary model of [@Bird2003].
- Citations are BibTeX keys of paper_sciadv/references.bib, every entry resolved from its DOI (build_bib.py).

# Title

- Working title (PI, D-B121): "Earthquakes cascade at cold boundaries and are driven at hot ones".
- **[pending S1, D-B123]** The registered rules allow this title only if the verdict is SUPPORTS BOTH, Blanco is DRIVEN
  and the Mendocino fault zone CASCADE-CONSISTENT in T1 or T2, and the Explorer plate is not CASCADE-CONSISTENT in T1
  *(RULES 10.5)*.
- Both reviewers objected to temperature in the title: the thermal test is inconclusive, and the "cold" group holds a
  plate interior and a slab, not only boundaries (review_round1.md). Process titles for the PI to consider:
  - "Transient forcing, not cascades, drives earthquake sequences at spreading plate boundaries" (if BL and GR are
    DRIVEN and the cold segments CASCADE-CONSISTENT).
  - "Episodic creep drives swarms; steady creep does not" (only if the Blanco-Mendocino pair holds in S1 and S2 adds
    migration evidence).
- Fallback titles by verdict *(RULES 10.5)*:
  - SUPPORTS BOTH, transform pair or Explorer check fails: "Spreading-related plate boundaries are driven, swarm-poor
    ones cascade, across one plate system".
  - SUPPORTS H-DRIVEN ONLY: "Earthquake sequences at spreading plate boundaries need forcing beyond cascades".
  - SUPPORTS H-CASCADE ONLY: "Earthquake sequences at the swarm-poor boundaries of a young plate behave as cascades".
  - MIXED: "Cascades and driven sequences on the same boundaries of one plate".
  - NEITHER, REVERSED, CONFLICTING (gate G1): a descriptive title on how swarm share splits across one plate.
  - FRAGILE verdict: the same title, with "suggests" wording in the text.

# Teaser (one sentence)

- **[pending S1, D-B123]** One sentence with one number and one consequence, for example the share of segments whose
  sequences exceed their own cascade model and what that means for aftershock forecasts there.

# Abstract (bullets; one sentence each when written; limit 150 words)

- Aftershock forecasts assume that each earthquake triggers the next; where fluids, slow slip or magma drive
  seismicity, such cascade models miss swarms and foreshocks [@McGuire2005; @Llenos2011; @Page2016].
- Whether the tectonic setting decides which process dominates is open, because each setting has been studied with its
  own network and methods.
- We apply tests, fixed before any test statistic was computed, to the active segments of one oceanic plate system
  recorded by one ocean-bottom and land array.
- **[known]** At one completeness magnitude (2.15), swarms hold a median 23.5 % of earthquakes at the ridge and
  transform segments of the spreading system, against 1.5 % at the Gorda plate, the Mendocino transform, the triple
  junction and the Gorda slab. *Q1 section 5, uniform-Mc reclustering; v6.1.*
- **[known]** The split follows the boundary setting: the plate-age test within settings is inconclusive, heat flow
  shows no significant relation, and b-values overlap between the two groups. *Q1 sections 4.2 and 6; BPS.*
- **[pending S1, D-B123]** Result: whether the Blanco transform and the Gorda Ridge have rate bursts beyond their own
  cascade model, and whether the four swarm-poor segments are consistent with cascades, with the 2015 Axial eruption as
  a check the test must pass.
- **[pending S1, D-B123]** Implication, worded by the verdict: what it means for cascade-based forecasts on each kind of
  boundary (S1 does not test forecast skill).

# Introduction

## Two ways to grow an earthquake sequence

- Cascade: each earthquake changes stress nearby and triggers later ones [@King1994; @Stein1999].
- The ETAS model describes cascades statistically, with a constant background and no outside forcing [@Ogata1988].
- Driven: a process outside the earthquakes changes the rate, such as fluid pressure [@Shapiro1997; @Hainzl2004],
  aseismic slip [@Lohman2007; @Llenos2009] or a dike [@Toda2002].
- In this paper "driven" means transient forcing on time scales of 1 hour to 60 days, the windows of the rate test;
  steady forcing enters the background rate and is reported separately (RULES section 5).
- Swarms, sequences without a dominant mainshock, are the usual sign of driving [@Vidale2006; @Roland2009;
  @Passarelli2018].
- Cascades with low alpha also make swarm-like sequences [@Helmstetter2002; @Hainzl2013a], and cascades alone make some
  foreshocks [@Helmstetter2003a].
- Forecasts calibrated on aftershocks under-predict foreshocks and bursts where sequences are driven
  [@McGuire2005; @Llenos2011]; aftershock forecasts already vary by tectonic region [@Page2016].

## Single-setting studies

- East Pacific Rise transforms: about 100 times more foreshocks than an ETAS model calibrated on aftershocks, read as
  aseismic slip before mainshocks [@McGuire2005; @McGuire2008].
- Gofar transform: a week-long foreshock swarm before the 2008 Mw 6 [@McGuire2012].
- Swarms on transform faults have effective stress drops about ten times lower than mainshock-aftershock sequences
  [@Roland2009].
- Swarms in the Salton Trough were driven by aseismic creep [@Lohman2007].
- The effective stress drop of a cluster separates driven from triggered sequences [@Fischer2017].
- Migration in most natural and induced swarms points to aseismic slip [@Danre2022].
- Fluid diffusion along a complex fault zone drove a four-year swarm [@Ross2020].
- An ETAS fit to a catalog with transients absorbs the forcing, so the cascade model must be fitted away from the
  bursts [@Hainzl2013a].
- Time-varying backgrounds and rate scans detect transients in catalogs [@Hainzl2005; @Llenos2011; @Marsan2013;
  @Kumazawa2013; @Reverso2015; @Kattamanchi2017].

## Cross-setting studies

- Nearest-neighbour cluster topology separates swarm-like clusters in hot crust from burst-like clusters in cold crust,
  in southern California [@Zaliapin2013; @Zaliapin2013a] and globally [@Zaliapin2016]; the reference is ETAS
  synthetics, not each region's own fitted model.
- Aftershock decay is faster where heat flow is high in southern California [@Kisslinger1991].
- A damage-rheology model predicts fewer aftershocks where heat flow is high [@BenZion2006].
- Ridge-transform faults have few aftershocks [@Boettcher2004]; mid-ocean ridge sequences recorded by hydrophones are
  swarm-rich [@Bohnenstiehl2002].
- Aftershock productivity varies with tectonic setting and depth [@DascherCousineau2020].
- One swarm detector applied across many subduction zones relates swarm activity to tectonic controls
  [@Holtkamp2011; @Nishikawa2017].
- (Interpretation) So "ridges are swarm-rich" is expected; what is open is whether sequences in each setting need
  forcing beyond their own cascade model, tested the same way everywhere at the same time.

## The Juan de Fuca, Gorda and Explorer plate system

- Spreading ridges with and without a hotspot, transforms, a triple junction, a deforming oceanic plate, a subducting
  slab and an arc lie close together.
- The Cascadia Initiative deployed ocean-bottom seismometers across the plate from 2011 to 2015, moving them each year
  [@Toomey2014].
- Regional precedents, one setting each:
  - Gorda: static stress interactions among M >= 5.9 earthquakes [@Rollins2010]; strike-slip earthquakes and the
    interface near the triple junction [@Gong2018].
  - Blanco: mantle creep episodes trigger swarms, and swarms precede large earthquakes [@Kuna2019]; ocean-bottom
    catalogs [@Ren2023; @Lange2026; @Journeau2026].
  - Mendocino: repeating earthquakes show the eastern transform creeping at about 65 % of the plate rate
    [@Materna2018]; its large earthquakes have few foreshocks [@Liu2026].
  - Axial Seamount: the 2015 eruption, with tidally modulated seismicity and a dike [@Wilcock2016; @Nooner2016].
  - Endeavour: long-term cabled catalogs [@Krauss2023; @Krauss2025].
- A Blanco excess and a Mendocino deficit of foreshocks would repeat these studies; the new part is the same tests on
  the other segments *(RULES section 2)*.
- The Cascadia megathrust is not tested: **[known]** the offshore forearc and subduction segments hold 171-486
  earthquakes above Mc (FA 171, SIF 384, IS 486) and belong to neither group. *Q1 section 4.1 table; D-B115.*

## Gap and design

- No study has run the same tests of outside forcing on segments of different type recorded at the same time by one
  array, with one magnitude scale and one clustering.
- Design:
  - Each segment is tested against its own ETAS model, simulated and processed by the same code.
  - **[known]** The tests, thresholds and decision table were registered before any test statistic was computed on
    real data; the swarm split that set the groups had been seen. *RULES sections 0, 2 and 15.*
  - **[pending S1-syn, D-B123]** Power and false-alarm rates from synthetic catalogs with planted forcing.
  - A known answer inside the data: the rate test must detect the 2015 Axial eruption *(RULES 9.4)*.
- **[known]** On v6.1 counts, two hot segments (BL, GR) and four cold segments (GP, MFZ, MTJ, GS) are testable, plus the
  Axial check and the Explorer plate out-group. *RULES section 3.4.*
- Hypotheses (D-B121):
  - H-cascade, cold segments: sequences are explained by earthquakes triggering earthquakes.
  - H-driven, hot segments: sequences need transient forcing beyond earthquake triggering.
  - "Both modes on both groups" is a valid outcome; it changes the title, not the paper (PLAN.md section 2).

# Results

## 1. One array, one plate

- **[known]** Catalog v6.1 holds 172,342 events; 171,996 are located with NonLinLoc and source-specific station terms
  in model v0.4.2, and 131,095 have a magnitude. *CAT, Counts.*
- **[known]** 135,317 located tier A-C earthquakes without a non-earthquake flag fall in 21 segments. *RULES 3.2; PB61
  (plate_boundaries_v61.html) section 1.*
- **[known]** Picks come from 351 ocean-bottom and 377 land stations. *FIG2, Fig. 1 caption.*
- **[known]** Redrawn boundaries move the Mendocino transform 8.6 km north of PB2002 and the Blanco transform 6.0 km
  south, with step-overs of 12.4 and 3.1 km. *plate_boundaries_v2 report, as quoted on digest.html; D-B117.*
- **[known]** The S1 window is 2012-01 to 2015-08 for every segment except Axial (2014-11 to 2016-12, the cabled
  array). *RULES 3.3.*
- **[known]** At Axial, 18,961 of 21,171 events are from the 2015 eruption year. *STAT; RULES section 2.*
- **[known]** Station geometry does not line up with the groups: the median epicentral distance to the nearest picked
  station is 23.6 km at BL and 23.0 km at GR, against 11.5 km at MTJ, 17.7 km at GS, 32.2 km at GP and 44.4 km at MFZ.
  *CHK; v6.1.*
- **[known]** Formal horizontal location errors (median, per coordinate) are larger at BL and GR (0.92-0.99 km) than at
  GP, GS, MTJ and MFZ (0.50-0.70 km). *RULES 3.6; v6.1.*
- **[pending S0, D-B122]** The same counts, errors and geometry on catalog v6.2.
- **[pending S0, D-B122]** v6.2 acceptance numbers: count of events above the surface (criterion zero), Axial tier A-B
  share within 2 km of the seafloor, Gorda Ridge axis depth extent, offsets from moment-tensor centroids, misfit against
  v6.1.

## 2. Swarm share splits the segments by setting (descriptive; this split set the hypotheses)

- **[known]** Swarm share of earthquakes above the regional Mc at the hot segments: AX 29.2 %, MSH 28.4 %, BL 24.6 %,
  GR 20.3 %, JR 18.3 %. *Q1 section 4.1, metrics_main.csv; v6.1.*
- **[known]** At the cold segments: GP 0.7 %, MTJ 1.0 %, MFZ 1.1 %, GS 2.8 %. *Q1 section 4.1; v6.1.*
- **[known]** After reclustering at a uniform Mc of 2.15, the hot median is 23.5 % and the cold median 1.5 %
  (segments with at least 100 events). *Q1 section 5.*
- **[known]** Observed swarm share minus the mean of 100 time-shuffled catalogs: AX +14.4, JR +18.0, GR +20.0, BL +21.1,
  MSH +25.7 percentage points; MFZ +0.1, GP -0.9, MTJ -1.1, GS +2.4. *Q1 nulls_units.csv; v6.1.*
- **[known]** Above the time-shuffle 95th percentile: AX, JR, GR, BL, MSH and GS; not MFZ, GP or MTJ. *Q1 nulls_units.csv.*
- **[known]** At Axial, event density alone gives a time-shuffle swarm share of 14.7 %, half of the observed 29.2 %.
  *Q1 section 5.*
- **[known]** The cold segments have far fewer swarms than when magnitudes are shuffled within families (GP 0.7 %
  against 56.5 %, MFZ 1.1 % against 12.5 %, MTJ 1.0 % against 13.2 %, GS 2.8 % against 11.5 %). *Q1 section 5.*
- **[known]** At AX, JR and MSH the swarm share equals the magnitude-shuffle value within its range; GR and BL are below
  it. *Q1 nulls_units.csv.*
- (Interpretation) Random magnitude order is what a cascade with low alpha produces, so the magnitude-shuffle result
  points to a difference in alpha or in forcing; S1 is built to tell them apart (review_round1.md).
- **[known]** The lowest hot segment stays above the highest cold segment in 18 of 18 runs (uniform Mc, 12 clustering
  variants and catalog v6.0); these runs use the same recordings, so they show independence from processing choices,
  not replication. *Q1 section 5.*
- **[known]** One sequence dominates only the Gorda plate: its largest family holds 61 % of its events (1,093 of
  1,785, the 2014 Mw 6.8 sequence), against 5-11 % at MFZ, MTJ and GS and 6-7 % at BL and GR. *CHK.*
- **[known]** Median swarm duration is 0.03 day at AX, 0.55 day at BL, 1.05 days at GR and 2.67 days at JR. *Q1
  section 4.1 table.*
- **[known]** Burstiness of inter-event times overlaps between groups: AX 0.88, BL 0.67, MFZ 0.61, GP 0.40. *FIG2,
  Fig. 6 caption.*
- **[known]** Catalog v6.1 holds 1,003 mainshock-aftershock families, 913 multiplets and 209 swarms; 86 swarms and 88
  mainshock-aftershock families have 20 or more events. *CHK (families_zbz_v61.csv).*
- (Interpretation) This repeats the hot-cold ordering of [@Zaliapin2016] inside one catalog.
- **[pending S0-Q1, D-B121]** The same table on catalog v6.2, the primary catalog; a change of the split on v6.2 would
  stop the title (gate for the title, not only a redraw).

## 3. What does not explain the split (inconclusive and negative results)

- **[known]** Across 45 oceanic 0.2-degree cells the swarm share falls with plate age (Spearman -0.43, Holm-adjusted
  p 0.008). *Q1 section 4.2, tests_external.csv.*
- **[known]** The age trend does not survive block resampling: the 1-degree block-bootstrap interval is -0.78 to
  +0.29. *Q1 section 4.2.*
- **[known]** Within boundary types the age trend is +0.03 (Holm p 1.0): the registered thermal test is inconclusive.
  *Q1 sections 4.2 and 6.*
- **[known]** Heat flow shows no significant relation (Spearman +0.30, Holm p 0.24). *Q1 section 4.2.*
- **[known]** There is no heat-flow value on the Blanco transform. *Q1 section 4.2.*
- **[known]** Aki-Utsu b at the hot segments is 0.80 (AX), 1.02 (MSH), 1.19 (BL), 1.41 (GR) and 1.41 (JR). *BPS,
  b_per_segment_v61.csv.*
- **[known]** At the cold segments b is 0.92 (MTJ), 1.00 (MFZ), 1.09 (GS) and 1.18 (GP), so the ranges overlap. *BPS.*
- **[known]** b-positive agrees with Aki-Utsu within 0.1 on 6 of 9 hot and cold segments and is higher at AX (1.02), BL
  (1.35) and GP (1.33). *BPS.*
- **[known]** Along the Blanco, releasing step-overs are not richer in swarms (-7.9 percentage points, one-sided p
  0.70). *GB.*
- **[known]** That gate test had power 0.20 for a 10-point difference, so it was inconclusive. *GB.*
- **[known]** Swarm share rises from east to west along the Blanco (Spearman 0.60 over 54 bins). *GB.*
- **[known]** In-situ Vp/Vs could not be tested: 27 of 2,097 v5.1 families gave a valid value (7 swarms, 18
  mainshock-aftershock, 2 multiplets). *Q1 section 4.4.*
- (Interpretation) The temperature proxies follow the setting but do not explain the split within settings, so the
  paper asks what drives the sequences rather than what sets their shape.

## 4. Rate bursts beyond each segment's cascade model (T1)

- **[known]** Testable on v6.1 counts at the uniform Mc of 2.15: BL 2,146 and GR 479 events; GP 431, MFZ 356, MTJ 458
  and GS 255 events. *RULES 3.4, planning table.*
- **[known]** The uniform Mc of 2.15 equals GR's own segment Mc, so GR has no margin above completeness. *RULES 3.4.*
- **[known]** JR (169 events at its own Mc, 90 at 2.15) and EN, EXR, SOV (fewer than 60) are below the 200-event floor,
  in both the uniform and the per-segment run. *RULES 3.4.*
- **[known]** Axial has 274 events at Mc 2.15 and the Explorer plate 277. *RULES 3.4.*
- **[pending S1, D-B123]** T1 call for BL, GR, GP, MFZ, MTJ and GS: DRIVEN, CASCADE-CONSISTENT or UNDETERMINED.
- **[pending S1, D-B123]** Excess events in the flagged windows as a share of each segment's events, with its interval.
- **[pending S1, D-B123]** Windows above the null 95th percentile: dates, lengths, station epoch, daily share of events
  without magnitude.
- **[pending S1, D-B123]** Background share (one minus the branching ratio) and alpha per segment, as descriptive
  measures of steady forcing and of triggering.
- **[pending S1, D-B123]** Axial check: T1 must call AX DRIVEN, or T1 is declared insensitive and no title claim is
  made *(RULES 9.4)*; the AX result is also reported without January-June 2015 *(RULES 10.4)*.
- **[pending S1, D-B123]** Out-group: JP and EXP calls; if EXP is CASCADE-CONSISTENT, the claim is worded by boundary
  type, not temperature *(RULES 9.5)*.
- **[pending S1-syn, D-B123]** T1 false-alarm rate on cascade-only catalogs and power at the BL and GR sizes.
- **[pending S1, D-B123]** Transformed-time residuals of each segment's ETAS fit (does the cascade model fit outside
  the flagged windows?).

## 5. Supporting tests: foreshocks, sequence shape, effective stress drop (T2-T4)

- T2-T4 use the calm fit, so they depend on T1 and are not independent evidence; the dependence is measured on
  synthetic catalogs *(RULES 4.3, 12.3)*.
- **[known]** Isolated mainshocks at Mc + 1.5 (each segment's own Mc) on v6.1: BL 59, MTJ 32, GS 40, MFZ 11, GP 3, GR 0;
  T2 needs at least 10. *RULES 3.4 and 6.*
- **[known]** So T2 is testable for one hot segment only (BL) and cannot support or reject H-driven; the BL-MFZ pair,
  both transforms, is reported first. *RULES 3.4 and 6.*
- **[pending S1, D-B123]** Share of mainshocks with foreshocks at BL and MFZ against calm-fit simulations in three
  windows (15 km and 1 hour; 10 km and 2 days; 20 km and 7 days).
- **[pending S1, D-B123]** T2 at MTJ and GS, for H-cascade.
- **[pending S1, D-B123]** T4: time of the largest event in each sequence relative to cascade sequences of the same size;
  secondary: moment before the largest event and the Båth difference [@Bath1965].
- **[pending S1, D-B123]** Raw group differences of these quantities, shown and labelled "restates Q1" *(RULES 8)*.
- **[pending S1, D-B123]** T3: effective stress drop of sequences with 20 or more events against cascade sequences of
  the same total moment; it can support H-driven only *(RULES 7)*.
- **[pending S1-syn, D-B123]** Whether T2, T3 and T4 stay tests or become descriptive under rule 12.4 (power below 0.5
  at 20 % forced events).
- **[known]** The three Mw 5.80, 5.44 and 5.89 events of the 2015-06-01 West Blanco sequence within 14 hours were seen
  before the rules were written, so T4 is not blind for that sequence. *RULES section 15.*

## 6. Verdict and stability

- **[pending S1, D-B123]** Overall verdict from the decision table: SUPPORTS BOTH, SUPPORTS H-DRIVEN ONLY, SUPPORTS
  H-CASCADE ONLY, MIXED, NEITHER, REVERSED or CONFLICTING *(RULES 10.2)*.
- **[pending S1, D-B123]** FRAGILE label: the verdict changes with catalog v6.1 (K7), with the largest episode of each
  segment removed (K8), or in more than 20 % of the other control runs *(RULES 10.4)*.
- **[pending S1, D-B123]** Leave-one-segment-out group scores *(RULES 9.3)*.
- **[pending S1, D-B123]** Windows and sequences within 7 days after a regional M >= 6, or after an M >= 5 within 30 km
  outside the segment: flagged, and removed in control K17 *(RULES 3.8)*.
- **[known]** Neighbouring segments interact: a Blanco sequence began 35 hours after the 2014 Gorda plate Mw 6.8.
  *RULES 3.8.*

# Discussion

## The one result

- Plan of record (reviewers' advice): the expected outcome is the fallback "the two testable spreading-related
  segments show (or do not show) transient forcing beyond cascades, the four swarm-poor segments are (or are not)
  consistent with cascades, and temperature and setting are not separated".
- **[pending S1, D-B123]** The one-result bullet, in the permitted wording of RULES 10.5, naming the segments behind
  each half (BL and GR; GP, MFZ, MTJ and GS).
- **[pending S1-syn, D-B123]** "The data exclude 5 % forced events" is written only where the synthetic power at that
  segment's size supports it (255-458 events at the cold segments).
- **[pending S1, D-B123]** If the verdict falls short: what the split of Results 2 still shows, and which stage (S2, S5
  or S6) tests the forcing directly (gate G1).

## Creep without swarms

- The eastern Mendocino transform creeps [@Materna2018], has few foreshocks before large earthquakes [@Liu2026] and
  **[known]** a swarm share of 1.1 % *(Q1)*.
- At the Blanco, creep comes in episodes that trigger swarms [@Kuna2019].
- Steady creep acts as a constant background, which the cascade model absorbs; T1 detects only changes of rate.
- (Interpretation) Hypothesis: how aseismic slip is released, steadily or in episodes, sets the mode, not whether it
  occurs.
- **[pending S1, D-B123]** BL against MFZ in T1 and T2 tests the first half of this hypothesis.
- **[pending S2, D-B121]** Migration fronts in Blanco swarms would test the second half.
- So "cascade" at a cold segment means no transient forcing, not no aseismic slip; the claims are worded that way.

## Temperature or setting?

- **[known]** The groups differ in boundary type as well as in plate age, and the age test within types is
  inconclusive. *Q1 section 6.*
- **[known]** The only pair of the same boundary type is the two transforms: BL (median plate age of its events 0.68
  Myr, swarm share 24.6 %) and MFZ (3.80 Myr, 1.1 %). *Q1 section 4.1 table.*
- The pair is imperfect: the Mendocino fault zone separates the Gorda plate from much older Pacific lithosphere, is
  partly transpressional, lies next to the triple junction and is partly recorded from land (review_round1.md).
- **[pending S1, D-B123]** The transform pair in T1 and T2, and the Explorer plate out-group, decide whether any
  statement about temperature is allowed *(RULES 9.5, 10.5)*.

## Cascade with low alpha, or forcing?

- In T1 the cascade model refits alpha for every segment and every null catalog, so swarm-like cascades are part of the
  null; this costs power at the hot segments *(RULES 4.2)*.
- **[pending S1-syn, D-B123]** False-alarm rate of each test on swarm-making cascades (alpha 1.0-1.2, no forcing) and on
  catalogs with detection steps *(RULES 12.1, 12.3)*.
- The calm fit sets bursts aside, so T2-T4 lean toward DRIVEN where T1 fired; the synthetic study measures by how much
  *(RULES 4.3, 12.3)*.
- Catalog artefacts can mimic bursts: detection changes within a station epoch, picker or associator rate changes in
  noise or inside swarms, completeness changing in time, missing magnitudes in bursts *(RULES 3.2, 3.3, 14)*.
- Checks proposed by the reviewers that are not in the registered rules (alpha bounded by aftershock values,
  persistence of a burst at Mc + 0.5 and Mc + 1, station loss within an epoch, missing magnitudes in bursts and
  the ML-Mw break as false-alarm scenarios, bursts injected into real cold catalogs, Blanco subsampled to cold sizes,
  a degraded Axial check) wait for a PI decision (review_round1.md).

## What drives the spreading-related segments

- Candidate forcing: transient aseismic slip [@McGuire2005; @Roland2009; @Kuna2019], fluid pressure
  [@Shapiro1997; @Hainzl2004; @Ross2020], dikes [@Wilcock2016; @Toda2002].
- Catalog tests can detect forcing but cannot name it.
- **[pending S2, D-B121]** Migration speed and shape separate dikes, diffusion and slip fronts.
- **[pending S6, D-B121]** In-situ Vp/Vs before, during and after bursts.
- (Interpretation) A pore-pressure rise during a swarm would raise Vp/Vs (PLAN.md S6).
- **[pending S5, D-B121]** Effective stress drop against single-event stress drops from spectral ratios
  [@Fischer2017; @Danre2022].
- Thermal models put the base of transform seismicity near 600 °C [@Abercrombie2001; @Roland2010; @Boettcher2004];
  how depth relates to the mode waits for v6.2.
- **[pending S0, D-B122]** Depth of seismicity in validated subsets only (Axial, onshore-recorded Mendocino events,
  moment-tensor centroids, events stable under a station jackknife) and whether swarm and mainshock-aftershock families
  differ in depth.

## Forecasting

- (Interpretation) If the swarm-poor segments are cascade-consistent, ETAS forecasts calibrated on aftershocks apply
  there.
- (Interpretation) If the spreading-related segments are driven, cascade forecasts miss their bursts, and foreshock or
  swarm alerts need a forcing term [@McGuire2005; @Llenos2011].
- S1 does not test forecast skill; a pseudo-prospective test was proposed by both reviewers and waits for a PI decision
  (review_round1.md).

## Limits

- **[known]** The hot evidence is two segments and the cold group four; no group-level permutation test can be
  significant (floor 1/15). *RULES 9.3 and 14.*
- S1 is not out of sample: v6.2 relocates the same picks that produced the split, and the groups were fixed after the
  swarm table was seen *(RULES section 2)*.
- Replication on independent catalogs (hydroacoustic, cabled, land network, the land-only years 2010-2011 and 2016)
  was proposed by a reviewer and waits for a PI decision (review_round1.md).
- **[known]** On v6.1, 384-404 days at BL, GR, GP and MFZ had no nearby ocean-bottom station and are excluded. *RULES
  3.3.*
- **[known]** In bursts many events lack a magnitude (share with a magnitude: AX 53 %, GR 72 %, BL 81 %); they enter
  only control K16. *RULES 3.2.*
- Local magnitudes recorded near the source saturate above about Mw 5 (PLAN.md section 1), and the ML-Mw conversion
  comes from European data [@Deichmann2017; @Munafo2016]; S5 coda moments would remove both limits.
- The temporal model ignores space, so triggering from a neighbouring segment can look like forcing (control K17).
- Everything seen before the tests is listed *(RULES section 15)*.

## Outlook

- **[pending S2-S7, D-B121]** Waveform relocation, mechanisms, stress drops and Vp/Vs test which forcing acts where the
  catalog tests find forcing, if they do.
- The same rules and code can run on other oceanic transforms and ridges (D-B120).

# Materials and Methods

## Data and catalog

- Continuous data from land and ocean-bottom stations, 2010-2016, including the Cascadia Initiative array
  [@Toomey2014].
- Picks from an ensemble of deep-learning pickers [@Mousavi2020; @Yuan2023] in SeisBench [@Woollam2022]; association
  with GENIE [@McBrearty2023] (catalog v4.1, I. McBrearty).
- Picks re-timed on drifting channels and clock-corrected (catalog v6.1 README).
- Locations with NonLinLoc [@Lomax2000], source-specific station terms and waveform-coherence relocation [@Lomax2021].
- v6.1 offshore depths are biased deep because offshore the velocity model v0.4.2 kept its starting values and has no
  oceanic mantle (Vp 7.10 km/s at 12 km below sea level) *(RS; D-B122)*; no S1 test uses depth *(RULES 3.6)*.
- **[pending S0, D-B122]** Catalog v6.2: the same location recipe in model v0.4.3, with oceanic sediment, crust and
  mantle where v0.4.2 is unresolved, from published refraction values with DOI; choices proposed as D-B130-D-B139,
  sediment field per D-B155.
- **[pending S0, D-B128]** Count of negative travel-time nodes in every grid (criterion zero).
- **[pending S0, D-B122]** Depth-reliable flag from a station jackknife (proposed D-B139).
- Magnitudes: local magnitudes from a joint inversion of Wood-Anderson amplitudes anchored to ComCat; regional
  moment-tensor Mw replaces ML at Mw >= 4.5 (catalog v6.1 README).
- **[known]** 109 events carry a tensor magnitude (86 Mw, 23 Mw_cal, calibrated); 3,920 events have M >= 2.5 and 407
  have M >= 3.5. *CHK; v6.1.*
- Event flags remove ComCat explosions, quarry blasts and the Mount St Helens analog test signal (D-B108).
- Depths of catalogs v4 and v4.1 are not used (D-B057).

## Matching events between catalogs

- One rule for every event-by-event comparison: against published local catalogs (depth checks), ComCat
  (magnitude anchors, explosion and quarry flags), moment-tensor catalogs, and between our catalog versions.
- Method of I. McBrearty: one-to-one, maximum-weight bipartite assignment between the two catalogs.
  - Candidate pairs: origin times within 10 s and distance within 50 km.
  - Weight of a pair: exp(-dt²/2σt²) · exp(-d²/2σd²), with σt = 10 s and σd = 50 km.
  - The assignment maximises the summed weight, and each event of either catalog is used at most once. Unlike a
    greedy nearest-neighbour rule, a dense sequence cannot give two of our events the same reference event.
  - Pairs outside the windows are never matched, so events without a counterpart stay unmatched.
- Computation:
  - The graph of candidate pairs is split into connected components, and each component is solved exactly.
  - The solver is a linear sum assignment. It gives the same optimum as the integer program of the original script,
    which was checked on synthetic catalogs and on 200 small problems against brute force.
  - Origin times are absolute UTC. Depths are converted to elevations, and distances are taken between Earth-centred
    Cartesian positions.
  - *Code: tools/event_matching (event_matching.py; McBrearty's script kept as received).*
- Distance used:
  - Epicentral for every comparison of depths, so the match does not select on the quantity being compared.
  - Hypocentral distance (the default of the original script) for magnitude anchors, moment-tensor matches and
    catalog cross-walks (D-B171).
- **[known]** Hypocentral matching biases a depth comparison toward agreement. On Hutchinson et al. 2023 seaward of
  Nootka, v6.3 minus Hutchinson is +8.8 km with hypocentral matching (95 pairs) and +14.3 km with epicentral matching
  (109 pairs). The earlier greedy rule (4 s, 30 km) gave +14.6 km (106 pairs) and shares 393 of the 409 epicentral
  pairs. *tools/event_matching/rematch_hutchinson_v63.py; v6.3 staging.*
- **[pending]** Rerun the existing matches with this rule: literature depth pairs, ComCat magnitude anchors,
  moment-tensor matches and the v4/v4B/v6 cross-walk. The paper quotes numbers from the rerun.

## Segments and groups

- Segments from plate boundaries v2: redrawn Gorda Ridge, Blanco and Mendocino traces, PB2002 north of 48.4°N
  (D-B117); assignment code pb_common.assign_segments, recomputed from each catalog's hypocentres.
- Groups fixed in D-B115; S1 roles per RULES section 1 (proposed D-B147).

## Clustering, completeness and b

- Nearest-neighbour clustering in time, space and magnitude [@Baiesi2004; @Zaliapin2008; @Zaliapin2013a]; threshold
  from a two-component Gaussian mixture.
- A family of 5 or more events is a swarm when two of three hold: largest minus second magnitude below 0.5; 20 % or
  more of its events before the largest; a deep trigger tree [@Zaliapin2013; @Vidale2006].
- Mc by maximum curvature + 0.2; b by the Aki-Utsu estimate above Mc and by b-positive [@vanderElst2021]; Mc maps by
  three methods [@Wiemer2000; @Woessner2005].
- Q1 tests registered before any covariate correlation (2026-11-27 13:26 PST, commit 109915b8) with Holm and
  Benjamini-Hochberg corrections [@Benjamini1995]; covariates plate age [@Seton2020], heat flow [@Group2024] and
  sediment thickness [@Straume2019].

## Catalog tests T1-T4 (S1)

- Registered in RULES_catalog_tests.md (commit 04bfadd0, 2026-12-05 12:34 PST; amendment A1 a3c997dd, 13:10 PST)
  before any test statistic on real data.
- Cascade model per segment: temporal ETAS [@Ogata1988], background constant within each station epoch, maximum
  likelihood (RULES 4.1).
- Each segment is run at the uniform Mc and at its own Mc; the primary run per test follows a fixed rule (RULES 3.4).
- T1: the largest log-likelihood ratio of a constant extra rate in windows of 1 hour to 60 days against the fitted
  model, a scan in time [@Marsan2013]; null by parametric bootstrap with refit; sequential Monte Carlo p-values
  [@BESAG1991].
- T2: share of isolated mainshocks with foreshocks in three space-time windows [@McGuire2005; @McGuire2012], minimum p
  over the windows.
- T2-T4 nulls from the calm fit, because a fit to a forced catalog absorbs the forcing [@Hainzl2013a].
- Null sequences carry each segment's location errors, and sequence sizes are corrected for them (RULES 4.3, 7).
- T3: effective stress drop (7/16) M0 / r³ of sequences [@Fischer2017] against null sequences of the same total
  moment; M0 from Mw [@Hanks1979]; Mw from ML with a scaling break at M 3 [@Deichmann2017; @Munafo2016].
- T4: normalised time of the largest event against null sequences of the same size class; Båth difference secondary
  [@Bath1965].
- Intervals after M >= 4.5 events excluded for short-term incompleteness [@Helmstetter2006]; recording gaps and
  station epochs from ocean-bottom station-days (RULES 3.3).
- Segment calls with Benjamini-Hochberg control within each family [@Benjamini1995]; CASCADE-CONSISTENT is an
  equivalence call that requires the data to exclude 5 % forced events (RULES 9.1).
- Decision table, falsification rules and permitted claims fixed in RULES section 10.
- 34 control runs (K1-K18 with their variants), each with its own calibration check (D-B127).
- Synthetic study (RULES 12.1): 8,800 space-time ETAS catalogs with planted bursts, diffusive fronts and slip fronts,
  and cascade-only catalogs with Omori misfit, swarm-making cascades (alpha 1.0-1.2), short-term incompleteness and
  detection steps between station epochs.
- **[pending S1-syn, D-B123]** False-alarm rates, power and equivalence thresholds from that study (RULES 12.3).
- Seeds, commit SHAs and md5 of the catalog and rules written to every output (RULES 4.7, 13).

## Stages S2-S7 (if the PI says go)

- S2: tomoDD relocation per family with cross-correlation differential times [@Zhang2003; @Waldhauser2000];
  GrowClust as an alternative [@Trugman2017].
- S4: relative polarities from the sign of waveform correlation [@Shelly2016]; SKHASH [@Skoumal2024;
  @Hardebeck2002].
- S5: coda moments [@Mayeda2003]; spectral ratios; stress-drop uncertainty [@Abercrombie2021; @Allmann2009].
- S6: in-situ Vp/Vs from P and S differential times [@Lin2007].
- S7: static Coulomb stress change [@King1994].

## Data and code availability

- Code: https://github.com/Denolle-Lab/cascadia_obs_ensemble (workflow/12_cascade_driven, workflow/11_paper_plan).
- Catalog, families and S1 tables: Zenodo record minted at submission (now a private draft; the PI decides when it
  becomes public).
- Decisions log: workflow/10_tomography/DECISIONS.md.

# Supplementary Materials (plan)

- Text S1. Catalog v6.2: relocation, acceptance, depth-reliable flag. **[pending S0, D-B122]**
- Text S2. Velocity model v0.4.3 offshore and why v6.1 offshore depths are biased (literature table, sensitivity runs
  with mantle 7.8 and 8.2 km/s, crust 5 and 7 km). **[pending S0, D-B122]**
- Text S3. Plate boundaries v2 against PB2002. **[known]** *plate_boundaries_v2 report.*
- Text S4. Clustering and the Q1 controls: 22 control runs, 18 hot-cold runs, both shuffle nulls for every segment.
  **[known]** *Q1 section 5.*
- Text S5. Thermal and fluid tests: plate age and heat flow (inconclusive), in-situ Vp/Vs (not testable). **[known]**
  *Q1 sections 4.2-4.4.*
- Text S6. The Blanco step-over test (inconclusive). **[known]** *GB.*
- Text S7. The Gorda depth test (inconclusive on v6.1; to redo on v6.2). **[pending S0, D-B122]**
- Text S8. b per segment with both estimators. **[known]** *BPS.*
- Text S9. The S1 rules in brief, amendment A1, everything seen before the tests. **[known]** *RULES.*
- Text S10. Amendment A2 and the synthetic study: false alarms, power, dependence of T2-T4 on T1. **[pending S1-syn,
  D-B123]**
- Text S11. Station epochs, recording gaps and incompleteness intervals per segment, on v6.2. **[pending S0, D-B122]**
- Text S12. Control runs K1-K18 and their verdicts. **[pending S1, D-B123]**
- Text S13. Migration on v6.1 families: 3 of 47 resolvable swarms migrate. **[known]** *CHK.*
- Text S14. Depth in validated subsets. **[pending S0, D-B122]**
- Table S1. Segments: counts, Mc, location errors, nearest-station distance, largest-family share. **[known]** *CHK;
  RULES 3.4* (v6.1), redone on v6.2.
- Table S2. Q1 metrics per segment. **[known]** *Q1.*
- Table S3. S1 calls per test and segment. **[pending S1, D-B123]**
- Table S4. Synthetic power table. **[pending S1-syn, D-B123]**

# References not resolved or not added

- Holm 1979 (Scand. J. Stat.) and Aki 1965 (Bull. Earthq. Res. Inst.): no DOI.
- Mogi 1963 (Bull. Earthq. Res. Inst.), suggested by a reviewer: no DOI found.
- Niksejel & Zhang 2026, the OBS catalog of Gorda and Mendocino used by the Gorda depth test: no DOI found.
- Gong et al. 2025, the GrowClust catalog of the triple junction used by the same test: no DOI found.
- Velocity-model sources of v0.4.3 (Horning et al. 2016, Han et al. 2018, Zhu et al. 2020, Grevemeyer et al. 2018,
  Au & Clowes 1984): their DOIs are in the v6.2 stream's literature table; added when S0 is accepted.
- Keys Group2024 (Global Heat Flow Database) and BESAG1991 are spelled as build_bib.py generated them.
