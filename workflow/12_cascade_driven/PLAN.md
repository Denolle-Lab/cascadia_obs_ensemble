# Earthquakes cascade at cold boundaries and are driven at hot ones

Paper plan for Science Advances (D-B121, PI 2026-12-05). Branch `science/cascade-driven`, data root
`/wd1/mdenolle_data/paper_plan/cascade_driven/`. Decisions live in `workflow/10_tomography/DECISIONS.md` on
`tomo/tiles`; this file says what is done in what order and what each stage must deliver.

Status on 2026-12-05: S0 (v6.2) go (D-B122); S1 rules go (D-B123), real-data run waits for v6.2 and PI approval of
the rules; reports hub go (D-B124). S2 to S7 are recorded here and are **not started**: each needs a PI go.

## 1. The claim and what is already known

One catalog, one method, every boundary type of one plate (ridges with and without a hotspot, two transforms, a
triple junction, a deforming oceanic plate, a subducting slab, a forearc, an arc). The question is not only where
swarms happen but what drives the sequences: stress transfer from earthquake to earthquake (cascade) or a process
outside the earthquakes (fluid pressure, aseismic slip, dikes).

Known before this plan, so these numbers motivate the hypotheses and cannot confirm them:

- Q1 (D-B115, catalog v6.1, boundaries v2): 18-29 % of events above Mc are in swarms at the ridges, Blanco and
  Mount St Helens, 0.7-2.8 % at the Gorda plate, the Mendocino fault zone, the triple junction and the Gorda slab.
  Holds under every control; the thermal regression within boundary types is inconclusive.
- v6.1 families (families_zbz_v61.csv): 1,003 mainshock-aftershock, 913 multiplets, 209 swarms (86 with >= 20
  events, 27 with >= 50). Migration resolvable in 151 families; migrating in 3 of 47 resolvable swarms
  (Blanco 2.2 km/day, Gorda 3.1 km/day, Endeavour 0.9 km/day; apparent D 40-90 m2/s). Likely limited by relative
  location precision: v6.1 is NLL-SSST-coherence, no waveform double-difference.
- Events with a station closer than their focal depth: Axial 96 %, Mendocino 61 %, Cascades 63 %, offshore forearc
  27 %, Gorda 16 %, Endeavour 13 %, Blanco 7 %, JdF plate 4 %, Explorer 2 %.
- Offshore depths are biased deep: model v0.4.2 offshore is the unresolved start model with no oceanic mantle
  (D-B119 study 2). Q2 depth claims and the Gorda gate depths are unusable until S0.
- Q1 in-situ Vp/Vs on cc_dt_all: 27 valid families; Axial S windows hold P energy; regression dilution.
- Magnitudes: 3,920 events M >= 2.5, 1,198 M >= 3, 407 M >= 3.5, 170 M >= 4; 63 events take tensor Mw >= 4.5;
  near-recorded ML saturates above Mw ~5.

Precedents, one setting each: McGuire et al. 2005 (EPR transforms, foreshock excess over ETAS, aseismic slip);
Zaliapin & Ben-Zion 2013, 2016 (cluster topology vs heat flow); Rollins & Stein 2010 (Coulomb interactions among
M >= 5.9 events in the Gorda zone); Roland & McGuire 2009 (non-stationary background on oceanic transforms);
Fischer & Hainzl 2017 (effective stress drop of clusters); Danré et al. 2022 (swarm migration and aseismic slip).
New here: the same diagnostics on every boundary type of one plate in one catalog.

## 2. Hypotheses

- **H-cascade (cold boundaries: GP, MFZ, MTJ, GS).** Sequences are explained by earthquake-to-earthquake triggering:
  a stationary-background ETAS fits; foreshock counts match ETAS; the largest event comes early; the effective
  stress drop of a sequence is comparable to single-event stress drops (events sit within each other's stress
  reach).
- **H-driven (hot boundaries: AX, JR, EN, EXR, GR, BL, SOV, MSH).** Sequences need forcing from outside the
  earthquakes: the background rate varies in time; foreshocks exceed ETAS; the largest event comes late; the
  effective stress drop is far below single-event values; fronts migrate.
- **H-ridge.** On the ridges, dike-driven swarms propagate along axis at roughly 0.1-1 m/s and track inflation or
  deflation; hydrothermal or tectonic swarms spread as sqrt(t) with D of order 0.01-10 m2/s.

Groups are those of D-B115. A finding that both modes occur on both groups, in different proportions, is a valid
outcome and changes the title, not the paper.

## 3. Stages

### S0. Catalog v6.2: offshore model fix and relocation (go, D-B122)
- Oceanic crust and mantle where model v0.4.2 is unresolved (resolution mask), from published refraction and plate
  structure with provenance (DOI, md5). Proposed name model v0.4.3. Onshore and resolved cells unchanged.
- Rebuild NonLinLoc grids; relocate all events with the v6.1 recipe (static terms, SSST to 16 km, coherence;
  D-B103) unless a test shows it must change. Magnitudes on v6.2 hypocentres (D-B102). Clustering rerun (ZBZ, v6.1
  thresholds). Station-jackknife criterion for the depth-reliable flag.
- Acceptance before registration: no event above the surface; Axial tier A-B share within 2 km of the seafloor;
  Gorda Ridge axis D90; offsets from moment-tensor centroids; misfit not worse than v6.1; depth against distance to
  the nearest station; comparison with independent catalogs where they exist. An impossible depth is a computation
  error to trace, never clamped (PI rule).
- Gate G0: acceptance report on the hub and PI review. No registration and no Zenodo upload before that.
- S0b (after G0): depth uncertainty including the velocity model, by relocating a subset in about 20 ensemble members.

### S1. Catalog tests of cascade against driven (rules go, D-B123)
- T1 forced fraction: non-stationary ETAS (time-varying background) per boundary group and segment; fraction of
  events attributed to the varying background.
- T2 foreshock excess: observed foreshocks against ETAS simulations, transforms (Blanco, Mendocino) first
  (McGuire et al. 2005 design).
- T3 effective stress drop of sequences (total moment over cluster volume) against single-event scale; magnitude
  to moment conversion and its uncertainty fixed in the rules.
- T4 magnitude-time structure: Båth difference, timing of the largest event, moment fraction before it.
- b per segment is descriptive only (already seen in Q1).
- Rules in `workflow/12_cascade_driven/RULES_catalog_tests.md`, committed before any statistic on real data;
  synthetic ETAS catalogs with planted forcing give power and false-positive rates. Real-data run on v6.2 after the
  PI approves the rules; v6.1 as a sensitivity run.
- Gate G1: if T1-T4 do not separate the groups, the paper falls back to the descriptive split plus the S2/S6
  mechanism evidence where it exists.

### S2. Waveform double-difference relocation per family (recorded, not started)
- tomoDD relocation-only with the D-B081 floor (sharpest cluster cores in the D-B084 comparison), velocity frozen
  at model v0.4.3, cross-correlation and catalog differential times; families with >= 20 events (about 86 swarms
  and 88 mainshock-aftershock sequences on v6.1, recount on v6.2) and the multiplets.
- Held-out station check and bootstrap errors per family. Gate G2: median relative error below one third of the
  family extent.
- Products: migration envelopes (diffusive, linear, none) with rules first; fault planes (dip, vertical extent);
  input to S7.

### S3. One waveform pull (recorded, not started)
- (a) Three-component windows from 5 s before P to 20 s after S (window set by the predicted S-P) for every family
  member (about 70k events) at stations within the family's pick set. Feeds S4a, S5, S6.
- (b) Broadband windows (-60 s to +300 s) at regional stations for the 407 events M >= 3.5. Feeds S4b and the
  centroid depths.
- About 100 GB on /wd1. Reuse the route_a station-day reader. Record the sampling rate and instrument response per
  station-epoch (sets the stress-drop floor) and the OBS channel orientations.

### S4. Focal mechanisms (recorded, not started; after S0 because take-off angles depend on depth)
- (a) Relative polarities from the sign of waveform cross-correlation within families (Shelly et al. 2016), a few
  absolute anchors per family (events matched to moment tensors, high-SNR manual first motions), S/P amplitude
  ratios from amps_v6_all, SKHASH. OBS channel polarity checked with teleseismic P. The deep-learning polarity
  route (workflow/09_polarity) stays paused.
- (b) Regional moment-tensor inversion for M >= 3.5 (mechanism, centroid depth, Mw), checked against the 112
  ComCat-matched tensors. Centroid depths are an independent depth check for S0.

### S5. Moments and stress drops (recorded, not started)
- Coda-based moments for every event above an SNR threshold (Mayeda method), giving Mw for the whole catalog and
  removing the ML saturation above Mw ~5.
- Corner frequencies from spectral ratios with co-located family members as empirical Green's functions. Floor
  about M 2.5-3 offshore (sampling rate, ridge attenuation). Report relative stress drops within families and
  boundary groups; absolute values carry a factor-of-several uncertainty (Abercrombie 2021).
- Rupture radii feed S7 (do successive events reach each other?) and replace the assumed stress drop in T3.

### S6. Vp/Vs in space and time (recorded, not started)
- (a) In-situ Vp/Vs per family from P and S differential times (Lin & Shearer 2007), S cross-correlation recomputed
  on rotated horizontals with windows bounded by S-P, total least squares; time windows before, during and after
  swarm bursts.
- (b) Repeating events as time-lapse sources: P and S delay changes between repeats and coda-wave interferometry.
  A pore-pressure rise during a swarm should raise Vp/Vs.
- (c) Ambient-noise velocity change at OBS: optional, heaviest data, tilt and current noise.
- Time-lapse tomography is not planned: fault-zone body-wave tomography is below resolution offshore (no Vp/Vs
  contrast on an oceanic boundary survived the D-B112 null test).

### S7. Static stress triggering (recorded, not started; after S0, S2, S4, S5)
- Coulomb stress change from the Mw >= 4.5 tensors onto S4 mechanisms or fault surfaces v1, against an ETAS null.
- Within swarms: inter-event distances against rupture radii from S5 on S2 locations.

### S8. Paper
- Science Advances. Figures in the D-B114 style. Manuscript text on Overleaf as bullet points only (PI rule).
- Depth is a supporting result, claimed only in validated subsets (Axial, Mendocino onshore-recorded, centroid
  depths, jackknife-reliable events).

## 4. Order and dependencies

```
S0 v6.2 ──► G0 ──► S1 real-data run ──► G1
   │                └─► S0b
   ├──► S2 per-family DD ──► G2 ──► migration, S7
   └──► S4 (take-off angles)
S3 waveform pull ──► S4a, S4b, S5, S6
```

S3 only needs event times and pick stations, so it can start before G0 once the PI says go.

## 5. Rules that apply to every stage

- Confirmatory tests (S1, S2 migration, S5 swarm vs aftershock stress drop, S6 Vp/Vs change, S7) have RULES
  committed before the statistic is computed, and a planted-truth test first.
- Every parameter in params files, every choice in DECISIONS (proposed by sessions in their reserved ranges,
  adopted by the PI), manifests for every output.
- Never clamp or move data to hide an impossible result. Never publish to Zenodo; derived products go only to
  the private draft 23084158 after PI review. Nothing merges to main without the PI.
