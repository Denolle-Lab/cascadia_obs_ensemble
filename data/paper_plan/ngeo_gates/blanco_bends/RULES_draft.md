# Blanco bends gate (D-B118): pre-registration rules, DRAFT

Drafted Mon Nov 30 06:18 PST 2026 (clock read with `date`) by the pre-registration stage of the D-B118 workflow,
worktree /home/mdenolle/wt_blanco, branch science/ngeo-blanco-bends (from science/q1-slip-style 7fe62ca1).
Status: DRAFT, not committed. These rules become binding when this file is committed and pushed as RULES.md. Nothing
here may be changed after that commit without a dated entry in section 15 marked "post-hoc"; the report must list every
post-hoc entry. No test statistic, paired offset or swarm metric for the test units has been computed or looked at
while writing this draft (section 2 lists everything that was seen, by anyone).

Code (geometry and inventory only, uncommitted): workflow/11_paper_plan/ngeo_blanco_prereg_geom.py,
workflow/11_paper_plan/ngeo_blanco_prereg_inventory.py. Small tables: data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/.
Large files and figures: /wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/.

---------------------------------------------------------------------------------------------------------------------

## 1. Question and hypotheses

Question (D-B118, test 2): on the Blanco transform, is earthquake release swarmier where the fault geometry is
releasing (pull-apart basins and intra-transform spreading centres at right steps of this right-lateral fault) than on
the strike-slip strands between them?

* H1 (clamping): releasing units have a higher swarm share (Q1 metric M1) than non-releasing units, and their
  families are closer to random magnitude ordering (Q1 magnitude-shuffle diagnostic).
* H0: swarm share does not depend on the releasing / non-releasing class beyond what the spatial structure of the
  fault produces (tested by moving the class pattern along strike, section 6).
* Direction is fixed: one-sided, releasing > non-releasing.
* The hypothesis was formed after the Q1 segment-level contrast (Blanco about 20 % swarms against Mendocino about 1 %).
  That contrast is not part of this test. The test is the along-strike contrast within the Blanco.
* This is a confirmatory re-test, not a blind first look: the direction of H1 was already written in the Science
  Advances draft from catalog v4 and v5.1 strand-level numbers (section 2). A PASS shows that the contrast holds on
  catalog v6.1 under pre-fixed geometry, a spatial null, completeness and coverage controls. It does not make the
  hypothesis out-of-sample. Out-of-sample tests on other transforms are next steps (section 11).

## 2. What has already been seen (bias register)

By the PI and the coordinator (stated as a limitation in the report and in any manuscript Methods):
1. Q1 segment-level results (report_q1.html, RESUME.md): swarm share BL about 25 % (first v6.1 table), hot group
   18.3-29.2 %, cold group 0.7-2.8 %, MFZ and the Gorda plate low. Q1 report maps, which show 0.2 degree cells along
   the Blanco coloured by swarm share.
2. Earlier strand- and segment-level Blanco numbers from catalogs v4 and v5.1, written into reports and the manuscript:
   * workflow/06_analysis/v4_clusters_zbz_report.py (v4): the West Blanco strand that runs into the East Blanco
     Depression has 45 % of its events above Mc in swarms; Surveyor, the strand near the JdF ridge end and the Cascadia
     Depression normal fault 33-35 %; "our highest swarm shares are on the pull-apart" strands.
   * workflow/06_analysis/v51_struct_text.py, v51_interp_tables.py, v51_interp_report.py (v5.1): swarm share per
     Blanco segment (West WBD/EBD, Surveyor, Cascadia Depression, Blanco Ridge, Gorda Depression); the two western
     segments highest.
   * paper_sciadv/main.tex lines 186-195, 227-228, 318-322, 340: "33-45 % of events above Mc" in swarms on the West
     Blanco, Surveyor and Cascadia Depression strands, "in the pull-apart basins"; the 1 June 2015 West Blanco swarm
     (spread over about 40 km). workflow/10_tomography/DECISIONS.md D-B048: that swarm has 755 events over 64 days
     (v5.1 family 1803).
   * workflow/05_magnitude/mag_converged_paper.py and mag_converged_report.py repeat the strand statement.
3. The public 3D atlas (v6.1, gh-pages) displays the v6.1 clustering; anyone who browsed it may have seen where the
   Blanco swarms are.
4. Clustering validation list (v51_clusters_zbz.py KNOWN): the 2015-06-01 Mw 5.8, 5.4, 5.9 Blanco triplet and the
   2012 Mw 5.8 and 6.0 Blanco events are expected "swarm or multiplet".
5. Depth comparisons against Lange et al. (2026) by Blanco segment (DECISIONS.md, depth_literature.html): our depths
   are deeper on the Blanco Ridge and Gorda Depression.

By this drafting stage (Mon Nov 30 05:58-06:18 PST 2026):
6. Read Q1 RESUME.md (segment-level numbers above) and the Q1 code. Did not open events_q1_v61.parquet contents (only
   its parquet schema: column names and row count 171,997), Q1 cells tables, Q1 figures or report_q1.html.
7. Read regions_zbz.csv of the v6.1 clustering: clustering region BL has 9,105 analysis-set events, Mc 1.75,
   pct_swarm 23.9, 100 swarm families (region level, same level as item 1).
8. Found the item 2 statements by text search (grep lines, not tables) BEFORE fixing the class rule of section 4. The
   class rule was then set from published morphology and mechanisms (section 4.2). Under it the West Blanco Depression
   is non-releasing and the East Blanco Depression is releasing; item 2 shows high swarm shares on the West Blanco
   strands, which count against H1 under this rule. The PI should confirm the rule before commit.
9. Event counts (rate, not style) per 5 km bin and per class (section 14): releasing bins hold more events per bin.
   Journeau et al. (2026) already report about 2.4 times more earthquakes at the Blanco step-overs.
10. ComCat moment-tensor faulting classes per class zone (section 4.5): used as a geometry cue, so the "normal-faulting
    share higher in releasing units" prediction is a class check, not a blind prediction.
11. Literature with swarm statements on Blanco sub-segments: Ren et al. (2023) "most of the local events at the EBD
    occur in swarms" (2-3 Oct 2012); Kuna et al. (2019) mantle swarms on the central Blanco Ridge, crustal
    mainshock-aftershock sequences; Journeau et al. (2026) and their EGU25 abstract: seismic bursts at step-overs and on
    the Blanco Ridge, swarms at EBD, WBD, CAS and the Blanco Ridge.

## 3. Data (read only)

| input | path | md5 |
|---|---|---|
| catalog v6.1 | /wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv | 1cd909b59cb8493bc823ad60a07fbcde |
| clustering v6.1, events | /wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters/events_zbz_v61.csv.gz | cb071b1d9f44afebdea9236829befe84 |
| clustering v6.1, families | .../clusters/families_zbz_v61.csv | 63834d48877603628f5d571ef2709b7b |
| clustering variants (12) | .../clusters/variants/events_<v>.csv.gz, families_<v>.csv | (recorded at run time) |
| Q1 time-shuffle swarm IDs (100 catalogs) | /wd1/mdenolle_data/paper_plan/q1_slip_style/nulls/tshuf_swarm_ids.parquet | 74e8cc8c3806b500892c39d99e3e29d6 |
| Q1 magnitude-shuffle swarm IDs (200 draws) | .../q1_slip_style/nulls/mshuf_swarm_ids.parquet | f6039f8be0d72266df276f2cf1f9c9a6 |
| Q1 uniform-Mc reclustering | .../q1_slip_style/nulls/recluster_mcu/events.csv.gz, families.csv | 31477c299a6d75e3d362ad49e93418c2 (events) |
| Q1 event table (analysis stage only) | /wd1/mdenolle_data/paper_plan/q1_slip_style/tables/events_q1_v61.parquet | 6e548ba3ee74e142738834ffddcdbfaf |
| segments v6.1 | /wd1/mdenolle_data/paper_plan/v6.1/events_segments_v61.parquet | (recorded at run time) |
| Mc maps v6.1 | /wd1/mdenolle_data/magnitude_converged/mc_maps_v61/mc_grid*.csv | (recorded at run time) |
| plate boundaries v2 (adopted) | data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv | 4c2797e9920fc416ef002ebadfd68b10 |
| GMRT v4 tile (Blanco box) | /wd1/mdenolle_data/reloc_v5/topo/gmrt/gmrt_-130.6_-126.6_42.6_45.3_med.nc | 9145fd1d13d7d2c0301596b44207fbb1 |
| MAPRIDGES v2602 transform strands | /wd1/mdenolle_data/external_geo/pbv2_mapridges/MAPRIDGESv2602_TF.gpkg | 716b62a44236aab4bb3155be229a1af3 |
| ComCat moment tensors | /home/mdenolle/wt_figs2/data/focal/comcat_mt.csv | a244bb6faf1f7e7e34a9656369ce2aa9 |
| stations | data/station_coverage_review_2026-09-30.csv | (recorded at run time) |
| catalog v6.0 (control) | /wd1/mdenolle_data/catalog_v6/v6.0/... and v6.0_analysis/clusters | (recorded at run time) |

No new download was needed for this draft. GEBCO 2026 (/wd1/mdenolle_data/external_geo/gebco_2026) is the fallback
only if the GMRT tile is unreadable. Any download in later stages goes to /wd1/mdenolle_data/external_geo/ngeo_<name>/
with a PROVENANCE.csv row (flock).

Datums: depth in km below sea level (catalog); bsf = depth + surface_km (km below the solid surface); bathymetry
altitude in m (negative down); s and u in km in the BL frame (section 4.1); times UTC.

## 4. Geometry and units (fixed from bathymetry and literature, no seismicity labels)

### 4.1 Along-strike frame

* Frame: pbv2_common.SECTIONS["BL"] (azimuthal equidistant, WGS84): p0 (-126.60, 43.00) at the Gorda Ridge corner,
  p1 (-130.45, 44.52); s = km along p0 -> p1 (westward), u = km across, positive to the north.
* The adopted v2 Blanco trace spans s = 0 to L = 351.64 km (Cleft corner). v2 segments: BL0 0-60, BL1 60-190,
  BL2 190-235, BL3 235-351.64 km; step-overs at s = 190 km (12.4 km, Cascadia Depression) and s = 235 km (3.1 km).
* The v2 trace was fitted to v6.1 epicentres (D-B116/D-B117). It is used here only for the along-strike coordinate,
  the across-strike window and the bathymetric band, never for the classes.

### 4.2 Named basins and the class rule

Rule: a named Blanco depression is RELEASING when at least two of four published sources (not fully independent: Ren et al. 2023 builds on the two older ones) call it a
pull-apart basin, an extensional step-over or an intra-transform spreading centre. Every other stretch of the fault is
NON-RELEASING. There is no restraining class in the primary test: no source identifies a restraining bend, and the
Blanco Ridge's origin is disputed (compression, Pockalny et al. 1997, cited through Ren et al. 2023 and not verified
here; simple shear with a small extensional component and serpentinite uplift, Dziak et al. 2000 and Ren et al. 2023).

| basin | Embley & Wilson 1992 (morphology) | Braunmiller & Nabelek 2008 (regional mechanisms) | Ren et al. 2023 (local OBS mechanisms) | Journeau et al. 2026 (OBS seismicity, thermal models) | count | class |
|---|---|---|---|---|---|---|
| Gorda Depression (GD) | pull-apart analogue | eastern segment = pull-apart basin | extensional basin; normal and extensional strike-slip faulting | step-over | 4 | releasing |
| Cascadia Depression (CAS) | rift remnant with igneous intrusions (intra-transform spreading; via Ren 2023) | active spreading segment, normal faulting | intra-transform spreading segment, normal faulting on its axis | step-over | 4 | releasing |
| Surveyor Depression (SUR) | pull-apart analogue | extensional (Cascadia and Surveyor segment) | pull-apart morphology, one of three extensional basins; no extensional mechanism in the basin (reverse event noted) | step-over | 4 (Ren: morphology only) | releasing |
| East Blanco Depression (EBD) | pull-apart analogue | part of the West Blanco transform segment (inferred from Ren et al. 2023's summary of B&N; B&N full text not read) | strike-slip/transfer segment, "comparable to non-transform offsets" | step-over | 2 | releasing |
| West Blanco Depression (WBD) | not listed among the pull-apart analogues in the abstract (full text not read) | West Blanco transform segment (as for EBD) | characteristic transform valley; one extensional event near the RTI | not a step-over | 0 (at most 1) | non-releasing |

Geometry check (reported, does not change the rule): MAPRIDGES v2602 (Escartin et al. 2026) draws five Blanco strands
A-E (prereg_geometry/mapridges_blanco_strands_su.csv). Their gaps are right steps (north while moving west, releasing
for a right-lateral fault): E|D at s 78.6-89.8 km (8.5 km), D|C at s 185.5-193.7 km (15.4 km, CAS), C|B at
s 226.5-228.9 km (5.0 km, SUR), B|A at s 275.5-284.3 km (6.0 km, EBD). The GD basin lies in the overlap of strand E with
the eastern Blanco Ridge, not at the E|D gap; the E|D gap has no closed depression on the trace and stays
non-releasing.

### 4.3 Basin extents (GMRT, full width at half relief)

Procedure (ngeo_blanco_prereg_geom.py): GMRT sampled every 0.5 km in s and u (nearest node); band = |u - u_trace(s)|
<= 6 km, widened within 15 km of a v2 step-over to cover both sides of the step +-6 km; profile = deepest point of the
band, 3 km running median. For each basin: deepest point inside its search window; sills = shallowest profile value
within 25 km east and west; half level = deepest + 0.5 x (lower sill - deepest); extent = contiguous s-range at or
below the half level.

| basin | s deepest (km) | deepest (m) | relief (m) | extent s (km) | length (km) | lon east / deepest / west |
|---|---|---|---|---|---|---|
| GD | 41.0 | -4436 | 925 | 32.0-52.0 | 20.0 | -126.945 / -127.041 / -127.158 |
| CAS | 185.5 | -3518 | 149 | 182.0-192.0 | 10.0 | -128.632 / -128.673 / -128.677 |
| SUR | 227.5 | -3305 | 388 | 225.5-230.5 | 5.0 | -129.054 / -129.077 / -129.111 |
| EBD | 283.0 | -3635 | 435 | 262.5-286.0 | 23.5 | -129.456 / -129.678 / -129.710 |
| WBD (non-releasing) | 311.0 | -4871 | 1497 | 300.5-324.5 | 24.0 | -129.868 / -129.982 / -130.129 |

Source: prereg_geometry/basin_extents.csv (md5 6a277731d3a5cc5cc1d958a26cd4d5fd). The GD extent (20 km) and depth
match Ren et al. (2023): about 20 km long, central depth about 4.4 km.

### 4.4 Units and classes

* Unit = 5 km bin in s: [0, 5), [5, 10), ..., [340, 345), [345, 351.64] (the 1.64 km remainder is merged into the
  last bin): 70 bins.
* Releasing zone = basin extent +- 2.5 km (buffer for location error; median h_max of tier C events 1.77 km).
* Bin class = R if the bin centre lies in a releasing zone, else N.
* Primary class map (prereg_geometry/bins5km_classes.csv, md5 43409d11a432fa02245274b285d6c733): 16 R bins:
  GD 30-55, CAS 180-195, SUR 225-235, EBD 260-290 km; 54 N bins.
* Class variants (reported, never used for the decision): V1 = EBD non-releasing (3 releasing basins); V2 = all five
  named depressions releasing (adds WBD); V3 = MAPRIDGES right-step gaps +- 5 km only (E|D, D|C, C|B, B|A), no basin
  rule.

### 4.5 Class check from ComCat tensors (already looked at; not a test)

101 ComCat tensors (1996-2026, M 4.0-6.3) lie within 25 km of the v2 trace; 100 have 0 <= s <= L. Frohlich (1992)
class from the moment tensor (normal: P plunge >= 60 deg; thrust: T plunge >= 50 deg; strike-slip: B plunge >= 60
deg; else oblique): normal 9 of 35 in R zones, 11 of 65 in N zones; tensors before 2010: 5 of 12 and 2 of 21. The
median |u| of these epicentres is 15.2 km (ComCat locations offshore are offset; Braunmiller & Nabelek 2008 found a
northeast bias), so the zone assignment is coarse. Table: prereg_geometry/comcat_mt_blanco.csv.

## 5. Event set and metrics (Q1 definitions, unchanged)

* Event set: Q1 event set (located, event_flag empty, tier A-C, not waveform-review set P1, in_analysis of the v6.1
  clustering = M >= regional Mc of the run) AND distance to the v2 Blanco trace <= 15 km (pb_common.D_AXIS_KM) AND
  0 <= s <= 351.64 km. Inventory: 8,395 events, all in catalog region Blanco (Q1 segment BL); clustering regions BL
  8,390 and GO 5. Q1's BL event set has 8,571; the 176 others are > 15 km from the trace (97) or beyond the ends (79).
* Event bin: from the epicentre s (v6.1 location).
* M1 per bin (primary metric) = 100 x (event-set events of the bin with cls == "swarm") / (event-set events of the
  bin). cls from events_zbz_v61.csv.gz (v51_clusters_zbz build; ZBZ nearest-neighbour clustering, v4 classification:
  families with n >= 5 are swarms when >= 2 of S1 no dominant event (M1 - M2 < 0.5), S2 >= 20 % of events before the
  largest, S3 mean leaf depth >= 2 and < 50 % direct offspring of the largest).
* Eligible bin: >= 30 event-set events (Q1 N >= 30 variant). Inventory: 65 of 70 bins eligible (16 of 16 R, 49 of 54
  N); not eligible: 10-15 (17 events), 70-75 (27), 175-180 (27), 210-215 (7), 215-220 (8).
* Family-level metric (secondary S3): families with >= 5 event-set members, placed in the bin holding most of their
  event-set members (Q1 family_units rule); swarm fraction = swarm families / (swarm + mainshock-aftershock families).
* Seed: 20261130 for every random draw.

## 6. Primary test

* Statistic: Delta = mean of M1 over eligible R bins - mean of M1 over eligible N bins (percentage points, pp; bins
  weighted equally).
* Null (spatial): move the class sequence along strike. Configurations = the 70 circular shifts of the 70-bin class
  vector and the 70 circular shifts of its reversal (140 configurations, the observed one included). Bin eligibility
  and M1 stay with the bins; only labels move. A configuration is valid when it has >= 8 eligible R and >= 20
  eligible N bins. p = (number of valid configurations with Delta_k >= Delta_obs) / (number of valid configurations).
  Smallest attainable p = 1/140 = 0.0071 when all 140 are valid.
* Uncertainty: family bootstrap, 2,000 draws: resample families (all their event-set members in the window, as one
  block) and background/linked singles with replacement; recompute M1 per bin (bins that empty in a draw drop out of
  that draw) and Delta; 95 % interval = 2.5-97.5 percentiles.
* Rate covariate (reported with the primary): quasi-binomial GLM over eligible bins, logit(M1/100) ~ class +
  log(n events in bin), weights n (q1_tests.glm_qb code path); report the class coefficient and its quasi-SE.

## 7. Power (label-free; run and written BEFORE any per-bin M1 is computed)

* Inputs: family membership (family_id) and n of each family, bin of every event; no cls, no family type.
* s0 = event-weighted swarm share of the whole test event set (one number; segment level, already known in kind
  from item 1). This step writes s0 and the power table, nothing per bin.
* Simulation (500 draws per effect): each family with >= 5 event-set members is labelled swarm with probability p_R
  if its bin is R, p_N otherwise; families with < 5 members are never swarm (Q1 classification). (p_R, p_N) solve two
  linear equations: expected event-weighted share = s0 and expected Delta = delta. delta = 5, 10, 15 pp. If no
  solution in [0, 1], use the largest attainable delta and report it.
* Power(delta) = share of draws with Delta > 0 and circular-shift p <= 0.05.
* Smallest effect of interest: delta* = 10 pp.

## 8. Decision rule (alpha = 0.05, one-sided)

NOT TESTABLE if < 8 eligible R bins or < 20 eligible N bins, or < 100 valid configurations.

PASS if all hold:
1. Delta_obs >= 5 pp;
2. circular-shift p <= 0.05;
3. family-bootstrap 95 % interval lower bound > 0;
4. time-shuffle rule: Delta_obs > 95th percentile of Delta in the 100 Q1 time-shuffled catalogs (tshuf swarm IDs,
   same event set and bins);
5. Delta > 0 in >= 21 of the 26 control runs of section 9 (80 %).

FAIL if any holds:
* Delta_obs < 0 with circular-shift two-sided p <= 0.05 (reversed);
* p > 0.05, power(delta*) >= 0.80 and the bootstrap upper bound < delta* (the smallest effect of interest is excluded).

INCONCLUSIVE otherwise, with the reason: "low power" (p > 0.05 and power(delta*) < 0.80), "not stable" (1-3 hold
but 4 or 5 fails), or "small effect" (2-3 hold, Delta < 5 pp).

Gate outcome for D-B118: only PASS counts as "passes cleanly". Thresholds are not changed after results are seen;
other values are variants and are labelled as such.

## 9. Controls (each gives Delta with the same bins and classes; the sign counts for PASS rule 5)

1. uniform Mc count: event-set events with M >= 2.15 (2,737 in the window), main families (Q1 mcu_count);
2. uniform-Mc reclustering (Q1 nulls/recluster_mcu, Mc 2.15 in every region);
3. local Mc: M >= mc_best of the event's 0.1 degree Mc-map node (Q1 mc_local; along the trace mc_best is 1.2-2.1);
4. X9 window only: 2012-09-01 to 2013-10-31 (Blanco OBS experiment; 3,199 events in the window);
5. Z5 window only: 2013-11-01 to 2015-09-30;
6. both OBS windows (drop 2010-01 to 2012-08 and 2015-10 to 2016-12, when no station was within 50 km);
7-18. the 12 v6.1 clustering variants: d3, d3q, df1.3, df2.0, df_est, eta0_shuf5, mc+0.3, mc_best, mc_year,
   noM_floor, storedM, tierABC;
19. 10 km bins (same zones; bin class by centre);
20. zone buffer 0 km;
21. zone buffer 5 km;
22. eligibility N >= 50;
23. event-pooled Delta (all R events vs all N events) instead of bin means;
24. across-strike window 7.5 km instead of 15 km;
25. ridge-transform intersections removed (bins with s < 10 km or s > 341.64 km);
26. catalog v6.0 with its own clustering, same geometry and event-set rule.

Reported, not counted: class variants V1-V3 (section 4.4); leave-one-family-out for the 5 largest families of the test
event set (Delta recomputed without each); GLM rate coefficient (section 6). A control that cannot run (missing input)
counts as a sign failure.

## 10. Secondary analyses (BH, q = 0.05, over S2-S4 and S6; each can change the wording, none changes the verdict)

* S1 class check (not blind, section 4.5): ComCat normal-faulting share R vs N with all tensors and with tensors
  before 2010; Fisher exact two-sided. If R is not higher, the report says the classes are not confirmed by mechanisms.
* S2 magnitude ordering: per bin, d_b = M1_obs - mean M1 of the 200 magnitude-shuffled draws (Q1 mshuf; membership and
  trees kept, magnitudes permuted within region). Statistic = mean d over R bins - mean d over N bins, predicted > 0
  (releasing closer to random ordering); circular-shift p. Also per class: observed bin-mean M1 against its mshuf
  distribution; "random-like" if above the 5th percentile, "dominant mainshocks" if below. If S2 is significant with the
  predicted sign, the paper may say releasing units release by near-random magnitude ordering; if not, it may not.
* S3 families: swarm fraction (families n >= 5) R - N, circular-shift p; needs >= 10 such families per class, else not
  testable. If its sign is opposite to Delta, a PASS is labelled "event-weighted only".
* S4 distance decay: Spearman rho between M1 and the distance (km) from the bin centre to the nearest releasing zone (0
  inside), predicted < 0; p from the 140 configurations (distances recomputed per configuration).
* S5 Blanco Ridge (descriptive): N bins with centre in s 89.8-185.5 km (MAPRIDGES strand D) against the other N bins.
  Kuna et al. (2019) found mantle swarms there, so H1 does not predict zero.
* S6 b and productivity per class: Aki-Utsu b above the class Mc (maximum curvature + 0.2, 500 bootstraps); direct
  offspring of parents with M - Mc_region in [1, 2) (Q1 M5). Predicted b_R > b_N and productivity_R < productivity_N.
* S7 depth (X9 window, depth_good only; 2,944 events, all inside 2012-09-01..2013-10-31): crust = bsf <= 6 km, mantle
  = bsf > 6 km (variants 5 and 7 km); Delta per layer with eligibility >= 15 events. If the crust-only Delta <= 0, no
  text may attribute the contrast to crustal clamping. Our Blanco depths are deeper than Lange et al. (2026) on the
  Blanco Ridge and Gorda Depression (DECISIONS.md), so the split is uncertain.
* S8 other transforms: MFZ (802 Q1 event-set events) per 10 km bin along its v2 trace, descriptive only (no
  literature class map was built for the MFZ in this run; its low segment-level share is already known). Sovanco (44
  event-set events) and Nootka are below the Q1 minimum of 100 events: not testable, listed as such.
* E1 exploratory: obliquity of each MAPRIDGES strand A-E against the length-weighted mean strand azimuth (taken as the
  Pacific-JdF slip direction, Pacific moving WNW): opening component = unit slip vector of the Pacific side dotted with
  the strand normal pointing to the Pacific (south) side; Spearman rho with strand-mean M1 (5 points, no test).

## 11. Out of scope (next steps, not this run)

* Out-of-sample transforms with OBS catalogs: Gofar and Discovery (East Pacific Rise; McGuire et al. 2012; Gong et al.
  2026), Romanche, St Paul, Siqueiros; Salton Trough and Brawley as continental step-over analogues.
* The independent 2012-2013 Blanco OBS catalogs (Journeau et al. 2026, 30,447 events; Lange et al. 2026; Zhou et al.
  2024 Zenodo record) clustered with the same method would be an independent-catalog check of the same period.
* Waveform double-difference relocation of the Blanco families (D-B048 path).

## 12. Known risks and limitations

1. Prior exposure (section 2): the direction of H1 is already in the manuscript draft. Report it in Methods.
2. Rate confound: R bins hold 3,430 events in 16 bins, N bins 4,965 in 54. Denser seismicity links more events. Rule 4
   (time shuffle) and the GLM rate term address it; a PASS that fails rule 4 is INCONCLUSIVE.
3. Coverage changes with time: no station within 50 km before 2012-07 or after 2015-10; X9 (27 stations within 75 km,
   2012-09-18 to 2013-10-05) covers the whole fault; Z5 (19 stations, 2013-09-24 to 2015-09-11) has no station within
   25 km of the 10 km bins centred at s = 25, 35, 45 (GD), 75, 145, 205, 215, 265, 275 (EBD), 335 and 345 km
   (station_coverage_bins10km_periods.csv). Controls 4-6 address it.
4. Few independent releasing zones: four basins (16 bins). The circular-shift null has 140 configurations; power may
   be low (section 7 decides FAIL vs INCONCLUSIVE).
5. Large single families (June 2015 West Blanco swarm, in an N zone; 2012 and 2015 Blanco sequences) can dominate bins;
   bins are weighted equally and leave-one-family-out is reported.
6. Class rule depends on four sources that disagree for EBD (2 of 4) and partly for SUR (Ren: no extensional
   mechanism in the basin). V1-V3 show the sensitivity.
7. CAS relief along the band is small (149 m); its extent (10 km) may be too short. Buffer controls 20-21 address part
   of this.
8. Depth bias and no waveform double-difference catalog: S7 is uncertain; migration is not used.
9. Families shift between catalog versions (D-B111): claims about single families only for large sequences.
10. The ComCat class check uses offset epicentres (median |u| 15.2 km).
11. Competing work: Journeau et al. (2026) report step-over concentration and bursts and their EGU25 abstract announces a
    multi-year catalog to study recurring swarms in the western Blanco.

## 13. Execution order (analysis stage) and outputs

1. Commit and push this file as RULES.md together with prereg_geometry/ and the two prereg scripts (coordinator).
2. ngeo_blanco_power.py: section 7 (writes power.csv, s0); no per-bin M1.
3. ngeo_blanco_primary.py: section 6 (Delta, p, bootstrap, GLM, time-shuffle rule).
4. ngeo_blanco_controls.py: section 9.
5. ngeo_blanco_secondary.py: section 10.
6. ngeo_blanco_report.py: self-contained HTML (inline images, Crameri batlow/roma/vik/lipari, Okabe-Ito for classes);
   every number read from the tables; the section 2 register and section 15 post-hoc list printed in the report.
7. Driver run_ngeo_blanco.sh: nice -n 10, at most 4 processes, wait while MemAvailable < 150 GB.
Small tables to data/paper_plan/ngeo_gates/blanco_bends/, large ones and the report to
/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/.

## 14. Inventory (from files; no value comparison)

* Catalog v6.1: 172,342 rows, 171,997 located; origin times 2010-01-01 00:16 to 2016-12-31 23:38 UTC.
* Test event set: 8,395 events, 2010-01-09 to 2016-12-23; per year 2010 47, 2011 97, 2012 1,649, 2013 2,335, 2014
  2,755, 2015 1,481, 2016 31. Tiers A 181, B 1,028, C 7,186; median h_max A 0.48, B 1.34, C 1.77 km. depth_quality ok
  2,958, unconstrained 5,437; depth_good 2,944 (all in the X9 window). M 1.75-5.95; M >= 2.15: 2,737.
  magnitude_source v6.1_converged 8,391, v4.1_converged 4.
* Per class: R 3,430 events (P0 112, X9 1,526, Z5 1,768, after 24), N 4,965 (328, 1,673, 2,935, 29); M >= 2.15: R
  1,074, N 1,663; depth_good: R 1,407, N 1,537.
* Mc: clustering region BL 1.75; uniform 2.15; mc_best along the trace (10 km bins, all-period map) 1.2-2.1.
* Stations within 75 km of the trace: X9 27, Z5 19, 7D 14 (7D none within 30 km).
* Tables: prereg_geometry/inventory_counts_bins5km.csv, inventory_counts_bins10km.csv,
  bins5km_classes_primary_counts.csv, station_coverage_quarterly.csv, station_coverage_bins10km_periods.csv,
  mc_along_trace_bins10km.csv, comcat_mt_blanco.csv. Map: /wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/
  class_map_primary.png (bathymetry, v2 trace, MAPRIDGES strands, zones; no seismicity).

## 15. Post-hoc changes

(none yet)

## 16. References (checked against Crossref or the publisher record, Mon Nov 30 2026)

* Braunmiller, J., & Nabelek, J. (2008). Segmentation of the Blanco Transform Fault Zone from earthquake analysis:
  Complex tectonics of an oceanic transform fault. JGR 113, B07108. doi:10.1029/2007JB005213
  (abstract only read; its segment classes are taken from Ren et al. 2023's summary of it)
* Chen, X., Shearer, P., & Abercrombie, R. (2012). Spatial migration of earthquakes within seismic clusters in
  Southern California: Evidence for fluid diffusion. JGR Solid Earth 117. doi:10.1029/2011JB008973
* Dziak, R., Fox, C., Embley, R., Nabelek, J., Braunmiller, J., & Koski, R. (2000). Recent tectonics of
  the Blanco Ridge, eastern Blanco transform fault zone. Marine Geophysical Researches 21, 423-450.
  doi:10.1023/A:1026545910893
* Embley, R., & Wilson, D. (1992). Morphology of the Blanco Transform Fault Zone-NE Pacific: Implications for its
  tectonic evolution. Marine Geophysical Researches 14, 25-45. doi:10.1007/BF01674064 (abstract only read)
* Escartin, J., Sautter, B., Gaina, C., Granot, R., Petersen, S., & Pubellier, M. (2026). Global geometry of mid-ocean
  and back-arc ridge systems. Earth-Science Reviews 281, 105633. doi:10.1016/j.earscirev.2026.105633; data MAPRIDGES
  v2602, SEANOE doi:10.17882/99981
* Frohlich, C. (1992). Triangle diagrams: ternary graphs to display similarity and diversity of earthquake focal
  mechanisms. PEPI 75, 193-198. doi:10.1016/0031-9201(92)90130-N
* Gong, J., Fan, W., McGuire, J., Behn, M., Warren, J., Roland, E., Boettcher, M., Collins, J., Liu, Y., & German, C.
  (2026). Predictable seismic cycles result from structural rupture barriers on oceanic transform faults.
  Science 392, 718-723. doi:10.1126/science.ady6190
* Journeau, C., Thomas, A. M., Abercrombie, R. E., Hirao, B. W., Liu, M., & Kuna, V. (2026). OBS data mining reveals
  seismic structure and dynamics of the oceanic Blanco Transform Fault, Northeast Pacific. JGR Solid Earth 131,
  e2025JB032982. doi:10.1029/2025JB032982 (abstract and catalog page read; full text not read)
* Kuna, V. M., Nabelek, J. L., & Braunmiller, J. (2019). Mode of slip and crust-mantle interaction at oceanic transform
  faults. Nature Geoscience 12, 138-142. doi:10.1038/s41561-018-0287-1
* Lange, D., Ren, Y., & Grevemeyer, I. (2026). Seismicity, repeating earthquakes, and tomographic imaging of the Blanco
  Transform Fault System, Northeast Pacific. JGR Solid Earth 131, e2025JB031584. doi:10.1029/2025JB031584 (preprint
  arXiv:2503.17148)
* Liu, Y., McGuire, J., & Behn, M. (2020). Aseismic transient slip on the Gofar transform fault, East Pacific
  Rise. PNAS 117, 10188-10194. doi:10.1073/pnas.1913625117
* Lohman, R., & McGuire, J. (2007). Earthquake swarms driven by aseismic creep in the Salton Trough, California.
  JGR 112, B04405. doi:10.1029/2006JB004596
* McGuire, J., Boettcher, M., & Jordan, T. (2005). Foreshock sequences and short-term earthquake
  predictability on East Pacific Rise transform faults. Nature 434, 457-461. doi:10.1038/nature03377
* McGuire, J., Collins, J., Gouedard, P., Roland, E., Lizarralde, D., Boettcher, M., Behn, M., & van der Hilst, R.
  (2012). Variations in earthquake rupture properties along the Gofar transform fault, East Pacific Rise.
  Nature Geoscience 5, 336-341. doi:10.1038/ngeo1454
* Ren, Y., Lange, D., & Grevemeyer, I. (2023). Seismotectonics of the Blanco Transform Fault System, Northeast Pacific:
  Evidence for an immature plate boundary. JGR Solid Earth 128, e2022JB026045. doi:10.1029/2022JB026045 (full text read)
* Roland, E., Behn, M., & Hirth, G. (2010). Thermal-mechanical behavior of oceanic transform faults: Implications for
  the spatial distribution of seismicity. G-cubed 11. doi:10.1029/2010GC003034
* Roland, E., & McGuire, J. (2009). Earthquake swarms on transform faults. GJI 178, 1677-1690.
  doi:10.1111/j.1365-246X.2009.04214.x
* Vidale, J., & Shearer, P. (2006). A survey of 71 earthquake bursts across southern California. JGR 111, B05312.
  doi:10.1029/2005JB004034
* Zaliapin, I., & Ben-Zion, Y. (2013). Earthquake clusters in southern California II: Classification and relation to
  physical properties of the crust. JGR Solid Earth 118, 2865-2877. doi:10.1002/jgrb.50178
* Zaliapin, I., & Ben-Zion, Y. (2016). A global classification and characterization of earthquake clusters. GJI 207,
  608-634. doi:10.1093/gji/ggw300
* Zhou, P., Zhang, F., Zhang, J., Lin, J., & Yang, B. (2024). Earthquake catalog at the Blanco Transform Fault Zone
  between 2012 and 2013. Zenodo. doi:10.5281/zenodo.12569791 (data record)
* Not verified: Pockalny et al. (1997), cited through Ren et al. (2023).
