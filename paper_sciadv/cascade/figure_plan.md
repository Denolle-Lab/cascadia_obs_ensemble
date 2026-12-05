---
title: "Figure plan: Earthquakes cascade at cold boundaries and are driven at hot ones"
subtitle: "Science Advances, D-B121; written 2026-12-05 for D-B129. Companion to manuscript_bullets.md."
---

# Conventions

- Style for every figure: the D-B114 set (Science Advances widths 8.6 and 17.8 cm, one sans-serif family, Crameri
  colour maps, one colour and marker per boundary type checked for colour blindness), as in
  workflow/08_figures/paper_style.py and paper_v2/ on branch paper/figures-v2 (a2e7cc4d).
- New for this paper: hot and cold groups (D-B115) shown by a shared two-tone frame or label fill on top of the
  boundary-type colours, so type and group are never confused.
- Tags as in manuscript_bullets.md: **[known]** panels can be drawn now on catalog v6.1; **[pending Sx]** panels wait
  for that stage. Every panel that shows v6.1 numbers is redrawn on v6.2 once S0 passes G0 (D-B122) and the Q1
  metrics are rerun (S0-Q1, not yet assigned).
- Offshore depths from v6.1 are not shown as results (D-B121, D-B122); v4 and v4.1 depths never (D-B057).

# Main figures

## Fig. 1. One plate, every boundary type, one catalog

- Claim: the catalog records ridges, transforms, a triple junction, a deforming plate, a slab and an arc at the same
  time, and the S1 tests can only use the segments and years the array covered.
- Panels:
  - A. Map: segments of plate boundaries v2 coloured by type, hot and cold groups marked, S1 role of each segment
    (hot evidence, cold, known answer, out-group, not testable); plate motions; ocean-bottom and land stations.
  - B. Events per week and stations per week (2010-2016).
  - C. Per segment: station epochs and recording gaps used by S1 (bars), 2012-2015.
- Data: catalog v6.1 (then v6.2); plate_axes_v2_adopted (D-B117); S1 station epochs and gaps
  (workflow/12_cascade_driven/s1_epochs.py output, data/paper_plan/cascade_driven/s1/inventory/).
- Start from: figures v2 Fig. 1 (paper_v2/f1_overview.py; /wd1/mdenolle_data/paper_plan/figures_v2/fig1_overview.pdf).
  Drop its depth panel (C) and replace it with panel C above; panel C is new code over s1_epochs.py tables.
- Blocks: v6.2 counts (S0); final station epochs come from the S1 run on v6.2 (S1). Can be drafted now on v6.1.

## Fig. 2. Swarms split hot from cold; b-value and plate age do not

- Claim: **[known]** swarm share 18.3-29.2 % at the hot boundaries against 0.7-2.8 % at the cold ones, above both
  shuffle nulls, while b per segment and plate age within boundary types show no split.
- Panels:
  - A. Swarm share per segment with 95 % bootstrap intervals, time-shuffle 95th percentile and magnitude-shuffle
    mean (Q1 section 4.1 figure).
  - B. Family mix per segment (background, mainshock-aftershock, swarm, multiplet).
  - C. b per segment: Aki-Utsu and b-positive with intervals, groups shaded.
  - D. Swarm share against plate age over the 45 oceanic cells, coloured by boundary type, with the within-type
    trends (Q1 T1 and T4a: rho -0.43 overall, +0.03 within types).
- Data: /wd1/mdenolle_data/paper_plan/q1_slip_style/tables/metrics_main.csv, nulls_units.csv, cells_main_external.csv;
  /wd1/mdenolle_data/paper_plan/cascade_driven/hub/b_per_segment_v61.csv.
- Start from: q1_figures.py fig_segments and fig_scatter (workflow/11_paper_plan/, branch science/q1-slip-style
  7fe62ca1; hub_figs/q1_slip_style_img1.png and img3.png); workflow/12_cascade_driven/hub/b_per_segment.py (branch
  reports/curation; fig_b_per_segment_v61.png); figures v2 Fig. 2 (paper_v2/f2_fingerprint.py) for the dot-matrix
  layout, with its Mc row moved to the supplement (D-B152, proposed).
- Blocks: nothing for a v6.1 draft. Final version needs S0 and the S0-Q1 rerun on v6.2.

## Fig. 3. What sequences look like on each boundary type

- Claim: the four kinds of sequence the tests must tell apart, shown on real examples, each with the cascade model's
  expected rate.
- Panels:
  - A. Axial Seamount, October 2014 to June 2015: weekly events and swarm families; the 24 April 2015 eruption (the
    known driven case).
  - B. West Blanco swarm of June 2015: distance along strike against time, M >= 5 events starred.
  - C. Gorda plate, March 2014 Mw 6.8 sequence: magnitude against time and cumulative count (the largest cold
    cascade-like sequence).
  - D. Mendocino fault zone timeline with ocean-bottom coverage (shows where the catalog is blind).
  - In A-C, the expected cumulative count from the segment's fitted cascade model **[pending S1]**.
- Data: catalog v6.1 and families_zbz_v61.csv (then v6.2); S1 fitted parameters per segment.
- Start from: figures v2 Fig. 6 (paper_v2/f6_temporal.py; fig6_temporal.pdf), panels A, B and D as drawn; panel C
  replaces the Gorda source map with the 2014 sequence in time.
- Blocks: model curves need the S1 fits (S1). Raw panels can be drafted now. The West Blanco and Gorda sequences were
  seen before the rules (RULES section 15): the caption must say they are examples, not tests.

## Fig. 4. Rate bursts beyond cascades (T1)

- Claim: **[pending S1]** which segments hold more events in windows of hours to two months than their own cascade
  model predicts, with Axial as the known answer.
- Panels:
  - A. Per segment: observed scan statistic against its null distribution (violin or quantile bar), call colour
    (DRIVEN, CASCADE-CONSISTENT, UNDETERMINED), AX and EXP set apart.
  - B. Timelines for BL, GR and the four cold segments: windows above the null 95th percentile, excess events, station
    epochs and gaps underneath.
  - C. Fitted alpha and branching ratio per segment, real fit and calm fit.
- Data: S1 run outputs (run_s1.sh on v6.2; tables under /wd1/mdenolle_data/paper_plan/cascade_driven/s1/).
- Start from: no figure exists. The S1 summary page (s1_summary_html.py, reports/cascade_rules.html) has tables only;
  new plotting code reads its tables.
- Blocks: S1 real-data run (G0 for v6.2, PI approval of RULES D-B140-D-B149, about 20 h of controls, D-B127).

## Fig. 5. Foreshocks, sequence shape and effective stress drop (T2-T4)

- Claim: **[pending S1]** whether the transforms differ in foreshocks (BL against MFZ), whether the largest event comes
  later than in cascades, and whether sequences have low effective stress drop for their moment.
- Panels:
  - A. T2: share of mainshocks with foreshocks at BL and MFZ in the three windows, observed against the null
    distribution (McGuire et al. 2005 layout); MTJ and GS beside.
  - B. T4: percentile of the largest-event time against null sequences of the same size, per segment, with group
    means; raw differences in a grey inset labelled "restates Q1".
  - C. T3: effective stress drop against cumulative Mw, observed sequences over the null band, per group.
- Data: S1 run outputs.
- Start from: no figure exists; new code.
- Blocks: S1. The synthetic study (S1-syn, amendment A2) may make T3, and possibly T2 and T4, descriptive (rule 12.4);
  then the panel stays but is captioned as descriptive.

## Fig. 6. The verdict and how stable it is

- Claim: **[pending S1]** the overall verdict, segment by segment and test by test, and which controls change it.
- Panels:
  - A. Matrix: segments (rows, grouped hot evidence, cold, known, out-group) by tests T1-T4 (columns); cell = call
    and z; row and column totals; group Stouffer scores.
  - B. Controls: share of the 34 controls that give the primary verdict, K7 (v6.1) and K8 (largest episode removed)
    shown first.
  - C. Synthetic operating characteristics at the real segment sizes: probability of each verdict when hot is forced
    and cold is not, when both are null, when both are forced (RULES 12.3).
- Data: S1 decision tables (s1_decide.py), controls_verdicts.csv, synthetic power tables (s1_power.py).
- Start from: none; new code. Panel C can be drafted from the synthetic study once it finishes (S1-syn).
- Blocks: S1 (A, B); S1-syn (C).

## Fig. 7 (optional). Naming the forcing

- Claim: **[pending S2, S6]** at the segments S1 calls DRIVEN, migration shape and speed (dike, diffusion, slip front)
  and Vp/Vs changes during bursts.
- Data: per-family double-difference locations (S2), rotated S cross-correlation (S3, S6).
- Start from: v6.1 migration fields in families_zbz_v61.csv (3 of 47 resolvable swarms migrate on v6.1).
- Blocks: PI go for S2, S3 and S6 (D-B121); S2 also needs v6.2.

# Supplementary figures

- Fig. S1. Magnitude of completeness, three methods and by network period. Start: figures v2 S-Mc
  (paper_v2/s_mc.py). Blocks: rerun on v6.2 (S0). **[known on v6.1]**
- Fig. S2. Plate boundaries v2 against PB2002, with the step-overs and the events that change segment. Start:
  plate_boundaries_v2 report figures (workflow/11_paper_plan/pb_figures.py, branch analysis/plate-boundaries-v2).
  Blocks: none. **[known]**
- Fig. S3. Station epochs, recording gaps and short-term incompleteness intervals per segment. Start: s1_epochs.py and
  s1_planning.py tables. Blocks: v6.2 counts (S0). **[known on v6.1]**
- Fig. S4. Q1 controls: rho of swarm share with age in 22 control runs; hot-cold separation in 18 runs. Start:
  q1_figures.py fig_controls. **[known]**
- Fig. S5. Thermal and fluid controls: cell maps of swarm share, age and heat flow; family Vp/Vs against
  signal-to-noise (27 valid families). Start: q1_figures.py fig_map, fig_vpvs. **[known]**
- Fig. S6. Blanco step-over gate: swarm share in 5 km bins along the Blanco with releasing zones (inconclusive).
  Start: ngeo_gate_blanco.html figure (workflow/11_paper_plan/ngeo_blanco_*.py, branch science/ngeo-blanco-bends).
  **[known]**
- Fig. S7. Why v6.1 offshore depths are deep and what v6.2 changes: v0.4.2 against v0.4.3 under Gorda; depth against
  distance to the nearest station; v6.2 acceptance panels. Start: scoping_ridge_styles.html figures
  (workflow/11_paper_plan/ridge_depth_1d.py, ridge_depth_diag.py, branch science/ridge-styles) and the v6.2
  acceptance report. Blocks: S0 (v6.2 panels). **[known]** (v6.1 diagnosis) **[pending S0]** (v6.2).
- Fig. S8. Depth in validated subsets against isotherms. Blocks: S0. **[pending S0]**
- Fig. S9. Synthetic study: false-alarm rates and power of T1-T4 by scenario, forced fraction and size; q95_ref.
  Start: s1_power.py tables. Blocks: S1-syn (study expected to finish on 2026-12-05 evening). **[pending S1-syn]**
- Fig. S10. Cascade model checks: parameter recovery on a synthetic catalog, calm fit against full fit, residual
  (transformed-time) plots per segment. Blocks: S1. **[pending S1]**
- Fig. S11. All S1 calls under each control K1-K18. Blocks: S1. **[pending S1]**
- Fig. S12. Catalog v6.1 against v6.2: swarm shares and S1 statistics per segment (control K7). Blocks: S0, S1.
  **[pending S0, S1]**
- Fig. S13. b per segment, both estimators, with Mc per segment (if Fig. 2C moves here). Start: b_per_segment.py.
  **[known]**

# Figures from the earlier drafts that this paper does not use as main figures

- Fault surfaces and fault-zone tomography (figures v2 Figs. 3-5): the cascade-driven story does not need them; the
  fault-zone velocity contrasts are at a 40 km scale and no Vp/Vs contrast survives on an oceanic boundary
  (plate_boundaries_v61.html). They can go to the supplement or a separate paper (PI choice).
- Blanco strands and the 141 v4 fault surfaces (Overleaf Figs. 3-4): built on v4 depths (D-B057), not used.
