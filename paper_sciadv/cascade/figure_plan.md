---
title: "Figure plan: Earthquakes cascade at cold boundaries and are driven at hot ones"
subtitle: "Science Advances, D-B121; written 2026-12-05 for D-B129, revised after review round 1. Companion to manuscript_bullets.md."
---

# Conventions

- Four main figures, plus an optional fifth (review round 1: seven was too many for Science Advances).
- Style for every figure: the D-B114 set (Science Advances widths 8.6 and 17.8 cm, one sans-serif family, Crameri
  colour maps, one colour and marker per boundary type checked for colour blindness), as in
  workflow/08_figures/paper_style.py and paper_v2/ on branch paper/figures-v2 (a2e7cc4d).
- New for this paper: the groups (D-B115) shown by a two-tone frame or label fill on top of the boundary-type colours,
  so type and group are never confused. Labels use setting names (spreading-related, swarm-poor) until the PI picks
  the group names.
- Segment names, not codes, in every label; codes only in supplementary tables.
- Tags as in manuscript_bullets.md, one per panel: **[known]** panels can be drawn now on catalog v6.1; **[pending
  Sx]** panels wait for that stage. Every panel drawn on v6.1 is redrawn on v6.2 once S0 passes G0 (D-B122) and the
  Q1 metrics are rerun (S0-Q1, no stream assigned).
- Offshore depths from v6.1 are not shown as results (D-B121, D-B122); v4 and v4.1 depths never (D-B057).

# Main figures

## Fig. 1. One plate system, one array

- Claim: one array recorded ridges, transforms, a triple junction, a deforming plate and a slab together; S1 can use
  only the segments with enough events.
- Panels:
  - A. Map: segments of plate boundaries v2 coloured by type, the groups marked, each segment's S1 role (hot evidence,
    cold, Axial check, out-group, not testable); plate motions; ocean-bottom and land stations.
  - B. Events per week and ocean-bottom stations per week, 2010-2016, with the S1 window (2012-01 to 2015-08) shaded.
- **[known]** Data: catalog v6.1 (md5 1cd909b5), plate_axes_v2_adopted (D-B117), RULES 3.4 planning table.
- Start from: figures v2 Fig. 1 (paper_v2/f1_overview.py on paper/figures-v2;
  /wd1/mdenolle_data/paper_plan/figures_v2/fig1_overview.pdf). Drop its depth panel. Add the S1 roles from
  data/paper_plan/cascade_driven/s1/inventory/planning_table.csv.
- Blocks: final counts need v6.2 (S0). Can be drafted now.

## Fig. 2. Swarm share splits the segments by setting; plate age within settings is inconclusive

- Claim: **[known]** at a uniform Mc of 2.15 the spreading-related segments put a median 23.5 % of earthquakes in
  swarms and the swarm-poor ones 1.5 %; swarm share exceeds the time-shuffle 95th percentile at all five hot
  segments and at one of the four cold ones (Gorda slab); the age trend within settings is inconclusive. *Q1 sections 4.2 and 5, nulls_units.csv; v6.1.*
- Panels:
  - A. Swarm share per segment (hot and cold, plus out-group and other segments in grey) with 95 % bootstrap
    intervals; time-shuffle mean and 95th percentile as a grey band; magnitude-shuffle mean as an open marker.
  - B. Swarm share against plate age over the 45 oceanic cells, coloured by boundary type, with the trend within each
    type (overall Spearman -0.43; block-bootstrap interval -0.78 to +0.29; within types +0.03, inconclusive). The
    Blanco-Mendocino pair marked (0.68 against 3.80 Myr; 24.6 % against 1.1 %).
- Data: /wd1/mdenolle_data/paper_plan/q1_slip_style/tables/metrics_main.csv, nulls_units.csv,
  metrics_mcu_recluster.csv, cells_main_external.csv.
- Start from: q1_figures.py fig_segments and fig_scatter (workflow/11_paper_plan/, branch science/q1-slip-style
  7fe62ca1; hub_figs/q1_slip_style_img1.png and img3.png).
- Moved to the supplement: family mix per segment, b per segment (Fig. S4), Mc row of the figures v2 dot matrix.
- Blocks: nothing for a v6.1 draft. Final version needs S0 and the S0-Q1 rerun; a change of the split on v6.2 stops
  the title (manuscript Results 2).

## Fig. 3. Sequences against their own cascade model

- Claim: **[pending S1, D-B123]** what the cascade model expects for real sequences, where the observed rate departs
  from it, and whether the model fits outside those windows.
- Panels, one column per example, rows aligned in time:
  - Examples: Axial Seamount, 2014-11 to 2015-12, with the 24 April 2015 eruption [@Wilcock2016]; the Blanco
    transform, 2015 (the June West Blanco sequence); the Gorda plate, 2014 (the Mw 6.8 sequence, the largest
    sequence on a swarm-poor segment); the Mendocino fault zone over the S1 window.
  - Row 1: cumulative events observed, with the expected count and 95 % band from the segment's fitted model.
  - Row 2: T1 windows above the null 95th percentile, with station epochs and recording gaps underneath.
  - Row 3: transformed-time residuals (observed count against fitted cumulative intensity).
- Data: catalog v6.2 (v6.1 for drafts), families_zbz_v61.csv, S1 fitted parameters and flagged windows.
- Start from: figures v2 Fig. 6 (paper_v2/f6_temporal.py; fig6_temporal.pdf) for the raw timelines. Model rows are
  new code over S1 output tables.
- Blocks: S1 for rows 1-3 (raw timelines can be drafted now). The West Blanco and Gorda sequences were seen before the
  rules (RULES section 15): the caption says they are examples, not tests.

## Fig. 4. The verdict

- Claim: **[pending S1, D-B123]** the call per segment and test, the overall verdict, and whether the test detects the
  Axial eruption.
- Panels:
  - A. Matrix: segments in rows (hot evidence, cold, Axial check, out-group), tests T1-T4 in columns; each cell the
    call colour, the observed statistic and a small inset of its null distribution; descriptive tests (rule 12.4)
    greyed and labelled.
  - B. Axial check: the T1 statistic with and without January-June 2015, against its null (RULES 10.4).
  - C. Share of the 34 control runs that give the primary verdict, with K7 (catalog v6.1) and K8 (largest episode
    removed) first.
- Data: S1 decision tables (s1_decide.py), controls_verdicts.csv.
- Start from: no figure exists. The S1 summary page (s1_summary_html.py, reports/cascade_rules.html) has tables only;
  new plotting code reads them.
- Blocks: S1 real-data run (G0 for v6.2, PI approval of RULES D-B140-D-B149, about 20 h of controls, D-B127).

## Fig. 5 (optional). Two transforms

- Claim: **[pending S1, D-B123]** whether the Blanco and Mendocino transforms, the only pair of the same boundary type,
  differ in rate bursts (T1) and foreshocks (T2).
- Panels: A, T2 foreshock share at Blanco and Mendocino in the three windows against the null; B, T1 excess share with
  intervals for both; C, map of both transforms with creep evidence from the literature [@Materna2018; @Kuna2019].
- Data: S1 outputs.
- Blocks: S1. Kept only if the pair gives a result (the editor's "one result" if it holds).

# Supplementary figures

- Fig. S1. Magnitude of completeness by three methods and by network period. Start: figures v2 S-Mc
  (paper_v2/s_mc.py). **[known]** on v6.1; redrawn on v6.2.
- Fig. S2. Plate boundaries v2 against PB2002, with the step-overs. Start: workflow/11_paper_plan/pb_figures.py
  (branch analysis/plate-boundaries-v2). **[known]**
- Fig. S3. Station epochs, recording gaps and short-term incompleteness intervals per segment, 2012-2015, with Mc per
  epoch. Start: s1_epochs.py and s1_planning.py tables. **[known]** on v6.1; redrawn on v6.2.
- Fig. S4. b per segment, Aki-Utsu and b-positive, with Mc per segment. Start:
  workflow/12_cascade_driven/hub/b_per_segment.py (branch reports/curation; fig_b_per_segment_v61.png). **[known]**
- Fig. S5. Family mix per segment (background, mainshock-aftershock, swarm, multiplet). Start: q1_figures.py.
  **[known]**
- Fig. S6. Q1 controls: rho of swarm share with age in 22 control runs; hot-cold separation in 18 runs. Start:
  q1_figures.py fig_controls. **[known]**
- Fig. S7. Thermal and fluid controls: cell maps of swarm share, age and heat flow; family Vp/Vs against
  signal-to-noise (27 valid families). Start: q1_figures.py fig_map, fig_vpvs. **[known]**
- Fig. S8. Blanco step-over test: swarm share in 5 km bins along the Blanco with releasing zones (inconclusive). Start:
  workflow/11_paper_plan/ngeo_blanco_*.py (branch science/ngeo-blanco-bends). **[known]**
- Fig. S9. Why v6.1 offshore depths are biased and what v6.2 changes: v0.4.2 against v0.4.3 under the Gorda Ridge, and
  the v6.2 acceptance panels. Start: workflow/11_paper_plan/ridge_depth_1d.py and ridge_depth_diag.py (branch
  science/ridge-styles) and the v6.2 acceptance report. **[pending S0]**
- Fig. S10. Depth in validated subsets against isotherms. **[pending S0]**
- Fig. S11. Synthetic study: false-alarm rates and power of T1-T4 by scenario, forced fraction and size; group
  operating characteristics at the real segment sizes. Start: s1_power.py tables. **[pending S1-syn]**
- Fig. S12. Cascade model checks: parameter recovery on synthetic catalogs; calm fit against full fit; fitted alpha
  and branching ratio per segment. **[pending S1]**
- Fig. S13. All S1 calls under each control run. **[pending S1]**
- Fig. S14. Catalog v6.1 against v6.2: swarm shares and S1 statistics per segment (control K7). **[pending S1]** (needs
  S0 first).
- Fig. S15. Migration in the v6.1 families: the 3 migrating swarms of 47 resolvable, distance against time. **[known]**
  Start: families_zbz_v61.csv migration fields.

# Not used in this paper

- Fault surfaces and fault-zone tomography (figures v2 Figs. 3-5): the cascade-driven question does not need them; no
  Vp/Vs contrast survives on an oceanic boundary (plate_boundaries_v61.html). Supplement or a separate paper (PI
  choice).
- Blanco strands and the v4 fault surfaces of the earlier Overleaf draft: built on v4 depths (D-B057).
- Old Fig. 7 (naming the forcing with S2 and S6): dropped from the main text; if S2 or S6 get a go, their results are
  a supplement or a follow-up paper.
