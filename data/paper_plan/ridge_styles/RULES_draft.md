# DRAFT, NOT REGISTERED: along-ridge seismicity style, hotspot caldera against dike-fed segment

Decision D-B119, study (2). Branch science/ridge-styles. Written 2026-11-30 (times from `date`) as part of the scoping
study; for the PI to edit, accept or reject. Nothing here is registered and no statistic below has been computed.
Registration would be a separate commit, pushed before any family typing, migration, b-value, tidal or moment
statistic is computed on the data named here.

## 0. What is already known to us (not blind)

- Q1 (D-B115, report_q1.html, v6.1, v2 boundaries) already reported, for catalog v6.1: swarm share above Mc of 29.2 %
  at Axial (2,506 events), 18.3 % on the rest of the Juan de Fuca ridge (360), 20.3 % on the Gorda Ridge (537); b of
  0.80 (Axial), 1.41 (Gorda Ridge, Juan de Fuca ridge); Axial families indistinguishable from random magnitude
  order, Gorda Ridge in between. Any v6.1 contrast between Axial and the Gorda Ridge on these measures is therefore
  not a test. Endeavour was not in the Q1 table (too few events).
- The scoping study read these numbers (in the Q1 report) and computed only counts, coverage, location quality and
  completeness from counts. It did not cluster, type families, fit b, compute migration speeds or tidal statistics on
  any catalog named below.
- The external catalogs (Axial MLDD, Endeavour Krauss et al. 2023 v2) have not been analysed by us for style. Their
  authors have published analyses of each (Wang et al. 2024; Waldhauser et al. 2020; Wilcock et al. 2016; Krauss et
  al. 2023, 2025), so the general character of each segment is known from the literature; the contrast between them
  with one method on the same years is what would be new.

## 1. Question and hypotheses

Question: over the same years and with one method, does seismicity at the hotspot-fed Axial caldera release strain in
a different style from the dike-fed Endeavour segment?

- H_caldera (hotspot-fed caldera, Axial): a large shallow reservoir pressurises steadily; ring faults above it fail in
  bursts of small events without a dominant mainshock, modulated by inflation and tides; families are stationary.
  Prediction: higher swarm share (above the rate-matched null) at Axial than at Endeavour; swarm families that do not
  migrate along the axis.
- H_dike (dike-fed segment with a thin axial magma lens, Endeavour): between dike intrusions, strain accumulates on
  the axial-valley faults and is released partly by mainshock-aftershock sequences (e.g. the strike-slip events of the
  2005 sequence, Hooft et al. 2010); during intrusions, swarms migrate along the axis at about 0.3-1 m/s (Bohnenstiehl
  et al. 2004; Dziak et al. 1995). Prediction: lower swarm share than Axial outside intrusions; a larger fraction of
  migrating swarm families when an intrusion occurs in the window.
- H0 (no style difference attributable to the setting): the swarm-share excess differs by less than 3 percentage
  points, or its sign depends on the window half or on the controls.

A two-segment contrast cannot isolate the hotspot from every other difference between the two segments (magma-lens
depth, hydrothermal activity, network, cycle phase). The Gorda Ridge (no hotspot, lower supply) enters only as a
descriptive third point from v6.1 (Section 8), because its Q1 numbers are already known and its catalog differs.

## 2. Data, windows, areas

- Axial: Axial.MLDD.v202112.2 (Wang et al. 2024, SRL 95, 2651-2662; LDEO, axialdd.ldeo.columbia.edu, downloaded
  2026-11-30 09:45 PST, md5 63ad6c36...; licence not stated on the site). Events within 15 km of the v2 spreading axis,
  latitude 45.6-46.2 N, closer to the axis than to a transform (ridge_common.along_segment).
- Endeavour: Krauss et al. (2023) catalog v2 (MGDS 30498, doi:10.26022/IEDA/330498, CC BY-NC-SA 3.0 US; md5 of the
  text file 74ee8439...). Same rule, latitude 47.5-48.35 N.
- Primary window W1: 2016-07-01 to 2021-12-31 (66 months; both catalogs complete; Axial re-inflating after the 2015
  eruption; Endeavour in the late part of its extensional cycle). Halves W1a = 2016-07-01 to 2019-03-31 and
  W1b = 2019-04-01 to 2021-12-31.
- Replication window W3: 2022-01-01 to 2023-11-30, Axial.MLDDRT.v202201 (real-time, revised continuously; snapshot of
  2026-11-30, md5 f3dc39df...) against Krauss v2. Reported, not decisive.
- Magnitudes: Endeavour Mw from the catalog moment (Hanks & Kanamori). Axial ML (LDEO) converted to Mw-equivalent by a
  Theil-Sen fit of Mw (Wilcock et al. 2016 DD catalog, MGDS 23843) on ML for events matched one-to-one within 2 s and
  1 km in 2015 (58,511 time matches within 2 s available), ML >= 0. The fit, its residual SD and its n are reported.
- Completeness: maximum curvature + 0.2 per catalog and half-year on the Mw-equivalent scale; M_common = the largest
  value over both catalogs and all half-years of W1. Events >= M_common form the analysis set.

## 3. Primary test

- Clustering: Zaliapin & Ben-Zion nearest-neighbour code of Q1 (workflow/06_analysis/v51_clusters_zbz.py at Q1 commit
  7fe62ca1), epicentral (2-D) distance, fractal dimension and b as in its main run, threshold eta0 estimated per
  catalog by the same rule. Family typing frozen (classify(): n >= 5 is a swarm when at least two of S1 dM < 0.5,
  S2 >= 20 % of events before the largest, S3 tree depth >= 2 and < 50 % direct offspring; n = 2-4 multiplet if dM < 0.3).
- Statistic: S = percentage of analysis-set events that belong to swarm families. Rate-matched excess
  S* = S - mean(S_null) over 100 time-shuffled catalogs (event times permuted within the segment and window, real
  thresholds; seed 2026120101 for Axial, 2026120102 for Endeavour). Primary statistic Delta* = S*_Axial - S*_Endeavour
  in W1.
- Interval: 2,000 bootstrap draws resampling families and single events as units within each segment (seed
  2026120103); 95 % percentile interval.

## 4. Decision table

| outcome | rule |
|---|---|
| SUPPORT H_caldera | Delta* >= +5 points, 95 % interval > 0, same sign in W1a and W1b, and same sign in >= 80 % of the controls of Section 5 |
| SUPPORT H_dike direction (reversed) | Delta* <= -5 points, 95 % interval < 0, same sign in both halves and >= 80 % of controls |
| KILL (no style difference) | 95 % interval includes 0 and abs(Delta*) < 3 points, or opposite signs in W1a and W1b |
| UNDERPOWERED | fewer than 100 families with n >= 5 in either segment, or calibration residual SD > 0.3, or fewer than 500 matched calibration events |
| INCONCLUSIVE | anything else |

Kill conditions that stop the study before the primary is computed: (k1) the ML-Mw calibration fails the
UNDERPOWERED limits; (k2) M_common > 1.5 (Axial MLDD then holds about 50 events in W1); (k3) either catalog shows a
detection change of more than a factor of 2 in the monthly rate above M_common at a known network change (checked on
counts only, before clustering).

## 5. Controls (each reported; the >= 80 % rule counts them)

1. M_common + 0.2 and + 0.5.
2. Precision match: Axial epicentres perturbed with Gaussian noise of the Endeavour erh distribution (20 draws).
3. Area match: Endeavour restricted to the along-axis window of the same length as the Axial analysis area, centred
   on the Main Endeavour vent field.
4. Clustering variants of Q1 (df 1.3 and 2.0, eta0 from shuffled catalogs, mc_year).
5. Magnitude-scale variant: Endeavour moment converted to an ML-equivalent with the inverse of the Axial fit.
6. Endeavour events with free depth only (dtype 0).
7. Magnitude-shuffle null (200 draws, families kept) as in Q1.

## 6. Secondary measures (one Benjamini-Hochberg family; predictions stated; not decisive)

- Migrating fraction of swarm families with >= 10 events: Spearman p < 0.01 of distance from the initial centroid
  against time and an extent >= 2 km (precision-matched Axial). Prediction: Endeavour > Axial. Expected power is low
  unless an intrusion occurs in W1.
- b (Mw-equivalent, maximum likelihood above M_common). Prediction: none (two-sided).
- Fraction of seismic moment released in swarm families. Prediction: Axial > Endeavour.
- Tidal phase sensitivity (Schuster p and amplitude of the rate modulation with the ocean-load tide). Prediction:
  Axial > Endeavour. Note D-B115 dropped the tidal stress meter for Q1-Q3; the PI decides whether it returns.
- Depth relative to the magma lens (Axial reservoir roof about 1-2 km below the seafloor, Arnulf et al. 2014; Endeavour
  axial magma lens 2.1-3.3 km, Van Ark et al. 2007), free-depth events only, datums checked first (neither catalog
  documents its depth datum).

## 7. Power from counts (computed in the scoping study, power_counts.csv)

- Events in W1 above candidate thresholds (catalog magnitudes, before calibration): Axial MLDD 38,553 events; 9,343
  at ML >= 0.3, 1,302 at >= 0.8, 593 at >= 1.0, 50 at >= 1.5. Endeavour Krauss v2 75,295; 46,565 at Mw >= 0.3,
  15,177 at >= 0.8, 8,931 at >= 1.0, 2,255 at >= 1.5. The analysis-set size depends on the ML-Mw offset at Axial: if
  Mw-equivalent = ML + 0.3 and M_common = 1.0, Axial keeps the events with ML >= 0.7 (between 1,302 at ML >= 0.8 and
  4,165 at ML >= 0.5) and Endeavour about 8,900. With no offset, Axial keeps 593.
- Approximate power for Delta* with the family bootstrap: with F families per segment and shares near 25 %, the
  standard error of each share is about sqrt(0.19 / F). For F = 500 per segment, SE(Delta) is about 0.027 and the
  smallest difference detected at 80 % power (two-sided 0.05) is about 8 points; for F = 2,000 about 4 points. Axial
  at about 1,300 events will likely give a few hundred families: differences below about 8-10 points will not be
  resolved. The 5-point SUPPORT threshold may then be unreachable; if so the outcome is INCONCLUSIVE, not KILL.
- Gorda Ridge (v6.1, CI window 2012-08 to 2015-09): about 1,700 events per half of the ridge above M 1.0, 509 and 440
  at M >= 2.0 (south, north). Contemporaneous with Axial only 2014-11 to 2015-09 (Axial eruption year).

## 8. Descriptive third point (not a test)

Gorda Ridge, v6.1, same clustering, at the uniform Mc of Q1 (2.15), labelled "already seen in Q1". Depths are not used
(Section 9). CoAxial, Northern Symmetric, Vance and Cleft hold 164-848 v6.1 events each, almost all tier C-D with
unconstrained depths; they are shown as counts only.

## 9. Dependence on the depth root cause

The primary uses epicentres, times and magnitudes only. It does not need the Gorda Ridge depths, which are biased deep
by the slow uppermost mantle of model v0.4.2 under the Gorda region (scoping.html, depth section). Any depth-based
secondary on v6.1 waits for the model fix.
