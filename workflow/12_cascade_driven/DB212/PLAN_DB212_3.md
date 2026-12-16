# D-B212 (3): swarm share against depth-free geology (plan EL-334)

Written Tue Dec 15 17:44 PST 2026 (time from `date`), before any covariate is sampled at a v4B epicentre and before
any share is set against any covariate. Committed alone, before the analysis code runs. Descriptive only (D-B187):
values with intervals, no registered test, no p-value, no verdict.

Source plan: the 2026-11-27 Q1 pre-registration (/wd1/mdenolle_data/paper_plan/q1_slip_style/RESUME.md; code
workflow/11_paper_plan/q1_*.py on branch science/q1-slip-style). Decision: D-B212 (PI, 2026-12-15 17:22 PST). D-B211
ended offshore depth work, so this plan uses epicentres and origin times only.

## What changes against the Q1 plan

| item | Q1 (2026-11-27) | D-B212 (3) |
|---|---|---|
| labels | v6.1 nearest-neighbour families (events_zbz_v61, cls) | D-B210 final labels (minimal/FINAL_DB210/<arm>/events_labels.parquet), `label` (rule 1) and `label_r2` (rule 2); classes background, multiplet, swarm, mainshock-aftershock, persistent source |
| event set | v6.1 analysis set, tiers A-C | set L of each arm (`set == "L"`), as in final_shares.csv |
| arms | v6.1 only | primary v4B_v4BM (v4B places, McBrearty magnitudes); checks v4B, v6.3, v6.1 at segment level only |
| places | v6.1 epicentres | each arm's own epicentres (v4B places for v4B_v4BM and v4B) |
| covariates | age, heat flow, isotherm depth, spreading rate, roughness, sediment, family Vp/Vs | depth-free only: age, heat flow, spreading rate, roughness, sediment, boundary type, Blanco geometry classes. Isotherm depth and family Vp/Vs dropped |
| statistics | registered tests, Holm and BH p-values, decision table | values with cluster-bootstrap and segment-block-bootstrap intervals; no p-value (D-B187) |
| spatial bins | 0.2 x 0.2 degree cells, >= 50 events | 25 km x 25 km cells (below), offshore only, >= 50 L events |
| null | 100 time shuffles of the v6.1 clustering | the D-B207 time-shuffled level per segment, carried from final_shares.csv (no per-event shuffle labels exist: DB207/<arm>/seg_rup/shuffles.csv holds segment shares per shuffle only). Bins get their majority segment's level, marked as segment level |

## Covariates (sampled per event at the arm's epicentre)

The D-B114 field definitions (eg_build.py, eg_common.py, eg_bathy.py on branch analysis/external-geo) are imported
unchanged with `git show` into a temporary folder and run on the new epicentres. The derived per-event table in
external_geo/derived holds v6.1 events only, so it is not used for values.

- Plate age (Myr): Seton et al. (2020) age grid 2020.1, GTS2012, 1 arc-min, bilinear (`age_myr`). NaN where the grid
  has no oceanic age (onshore, the subducted Gorda slab under land).
- Heat flow (mW/m2): GHFDB R2024 site values (parent values), Gaussian-weighted median with sigma 15 km over sites
  within 45 km of the epicentre (`hf_smooth`). NaN unless the effective number of sites (sum w)^2 / sum w^2 is >= 3.
  Offshore, where sites are sparse, an event gets no value rather than a model value; the conductive prediction from
  age (q_gdh1) is not used, because it is a function of age and would repeat the age result. Coverage (share of L
  events with a value) and the count of sites within 20 km are reported per segment and bin.
- Spreading rate (mm/yr, full rate): the Seton et al. (2020) full-rate grid of the same release (`full_rate_mmyr`,
  6 arc-min, bilinear). This is the rate at which the crust under the epicentre formed, computed by the age-grid
  authors from their isochrons; it is the age-grid route, not MORVEL. On transforms and intraplate segments it is a
  fossil rate, not the present boundary rate.
- Seafloor roughness (m): `rough10` of derived/bathy_roughness_500m.nc (RMS after plane removal in a 10 km window,
  eg_bathy.py), nearest 500 m node. NaN where the window is more than 5 % land (`landfrac20 > 0.05`). Events outside
  the grid get NaN and are counted (no index clipping).
- Sediment thickness (m): GlobSed v3, 5 arc-min, bilinear (`sed_thk_m`).
- Boundary type per segment: the D-B114 segment table (segments_external_geo_v61.csv, `seg_type`): ridge (AX, JR,
  EXR, GR), transform (BL, MFZ, SOV), intraplate (JP, GP, EXP), triple junction (MTJ), subducting plate (GS; the
  table's "subduction"), arc (MSH, onshore).
- Blanco geometry classes: the D-B118 gate's fixed 5 km along-strike classes (ngeo_gates/blanco_bends/prereg/
  bins5km_classes_primary.csv; R = 10 bins, N = 54 bins, X = 6 bins), frame and event window from the D-B118 RULES
  (section 4.1 and 5): s on the straight frame line p0 (-126.60, 43.00) -> p1 (-130.45, 44.52), events within 15 km
  of the v2 Blanco trace (plate_axes_v2_adopted.csv) and 0 <= s <= 351.64 km; primary window the two OBS
  deployments [2012-09-01, 2015-10-01) UTC, all years beside.

Aggregation: a segment or bin value is the median over its L events that carry a value, and only when at least 50 %
of its L events carry one (the Q1 rule); otherwise no value, listed with its coverage.

## Measures

1. Per segment (first, the cheap check). For each arm, each segment of final_shares.csv (GS with the Fortuna unit;
   GS_noFortuna beside, not in the correlation): swarm share under rule 1 and rule 2 with the D-B210 intervals and the
   shuffled level beside, against the segment median (and 25-75 % range) of each covariate. Segments with n_L < 100
   are marked unstable and left out of the Spearman. Spearman across segments for each covariate and rule, with:
   - a segment-block bootstrap interval (segments drawn with replacement, 2,000 draws, seed 20261215; check seed
     20261216 printed beside);
   - a combined interval in which each draw also takes a cluster-bootstrap share for each drawn segment (D-B210
     units, 1,000 draws per segment with the min_final seeds, recomputed here and checked against final_shares.csv);
   - the leave-one-segment-out range of rho.
   Boundary type: swarm share pooled per type with a cluster-bootstrap interval (units resampled within each segment).
2. Per spatial bin (primary arm only). Cells of 25 km x 25 km in a Lambert azimuthal equal-area projection centred on
   44.5 N, 127.5 W (cell edges at multiples of 25 km from the projection origin). A cell enters with >= 50 L events
   and is offshore when at least half of its L events lie below sea level (500 m merged bathymetry z < 0). Each event
   counts in the cell of its epicentre. Swarm share per cell with a cluster-bootstrap interval (D-B210 units restricted
   to the cell's events, 1,000 draws, seed 20261215 + cell index), cells with n_L < 100 marked unstable, the share of
   the cell's swarm events carried by its largest swarm cluster, the majority segment and its shuffled level. Spearman
   across cells per covariate with a segment-block bootstrap (segments drawn with replacement, all their cells taken).
   Axial cells are included in the table and map and described apart; the cell Spearman is given with and without them.
3. Within Blanco (primary arm). Swarm share per class R, N, X (both rules) with a cluster-bootstrap interval; units
   are drawn over the Blanco event set as a whole so that the R and N shares and their difference R - N come from the
   same draws. Per-bin shares (>= 30 events, the D-B118 eligibility) for the figure.

Sanity check (one): re-derive the primary arm's BL swarm share (both rules) from the parquet and match
final_shares.csv. The recomputed cluster-bootstrap intervals are compared with final_shares.csv for every segment.

## Expectations, and which numbers were seen before

- Known before: Q1 on v6.1 (EXP-162): cell-level age rho -0.43 with a block interval of -0.78 to +0.29 (includes 0);
  heat flow rho +0.30; segment-level swarm share against age -0.93 after the v2 axes. Expectation: negative with age
  across segments, weaker and with an interval that may include 0 across cells.
- Known before: the D-B208 and D-B210 segment shares (FINAL_DB208 and FINAL_DB210 final_shares.csv, read by the study
  lead and by me while preparing this plan). Nothing in measure 1's shares is new; only their pairing with covariates
  at v4B places is.
- Known before: the hot versus cold contrast (EXP-161, EXP-162; D-B181 headline: swarm share higher at hot
  boundaries). Expectation: ridges and Blanco high, Gorda plate, MFZ, MTJ and GS low, so boundary type separates the
  shares about as segment groups do.
- Known before (Q1 report on v6.1, C5 and C6 exploratory): roughness and sediment were looked at on v6.1. No sign
  expected.
- Known before (D-B118 gate on v6.1, ngeo_gates/blanco_bends/report.html): the Blanco geometry classes. Expectation
  (EL-334): no clear R versus N contrast.
- Expected weakness: a few clusters carry each segment's swarm share (wide intervals); 11 segments with n_L >= 100
  give a coarse Spearman; heat flow coverage offshore is low; age, rate and heat flow are not independent of each
  other or of boundary type.

## Outputs and limits

/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/FINAL_DB212/swarm_geology/ (dirs 700,
files 600, private): this plan, covariates_by_segment.csv, shares_vs_covariates_segment.csv,
shares_vs_covariates_bins.csv, blanco_classes.csv, three figures at most, README.md, run_meta.json. Code:
workflow/12_cascade_driven/db212_swarm_geology.py. Code and plan only in git; no per-event row of v4B or v6.3 in git
or any outside service. At most 1 core-h, nice 15.
