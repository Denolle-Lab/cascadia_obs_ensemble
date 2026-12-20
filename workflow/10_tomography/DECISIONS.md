# Track B decision log

Every choice that changes the result gets an entry: what was decided, the alternatives, why, and the
evidence (file, figure, number). Entries are never edited after the fact; a change of mind is a new
entry that says which one it supersedes. Parameter values live in `params.yaml` and point back here.
Who: PI = Marine Denolle; Agent = Claude (session or subagent named).

Status: **adopted**, **proposed** (waiting on evidence), **superseded by D-Bxxx**.

---

### D-B001 Mount Hood out of scope (adopted, 2026-11-22, PI)
Mount Hood depths are left for future work with PNSN picks ("PNSN territory"). Hood events stay in
the catalog with their Track A tiers (all C/D). No special treatment in the tomography: they enter
the inversion set only if they pass the generic criteria (D-B003).
Evidence: Track A Hood test, three models give median depths -1.0 / 8.1 / 16.7 km at equal RMS
(workflow/08_relocation/README.md).

### D-B002 Sequence (adopted, 2026-11-22, PI)
B1 tomography event and pick set -> B2 joint Vp/Vs tomography with relocation, starting from the
Track A model -> B3 checkerboard and spike tests -> B4 NonLinLoc relocation of all 172,340 events in
the new model, new station terms, new tiers -> B5 GrowClust relative relocation (last, on the B4
locations). GrowClust is not run on Track A locations.
Alternative: GrowClust now on Track A (rejected: would be redone after B4).

### D-B003 Tomography event set (adopted, 2026-11-22, PI approved the recommendation)
From the Track A iter1 catalog: tiers A-C, nphs >= 12, gap <= 200 deg, RMS <= 0.5 s; decluster in
3 km cubic cells keeping the 3 most-picked events per cell. Expected ~23k events, ~0.70 M picks.
Alternatives (counts from iter1, 3 km x 3): A+B only, 20k events / 0.58 M picks but drops most of
Blanco and Gorda (tier C there: no station within 1-2 focal depths, epicentres fine);
A-D, 65k events / 1.1 M picks, adds depth-velocity trade-off from unconstrained events and is
dominated by Axial and Mendocino. Tiers are a poor filter for tomography because the tier depth
test depends on the Track A model; pick count, gap and ray coverage are what matter.

### D-B004 Starting hypocentres (adopted, 2026-11-22)
Track A run iter1_vpvs176 maximum-likelihood locations. They are relocated jointly in B2.

### D-B005 Starting model (adopted, 2026-11-22)
Track A 3D model model_vpvs176: CRESCENT Gen0 Vs + Brocher (2005) Vp with Vp/Vs >= 1.76; outside
Gen0 a young-ocean 1D plus Axial (Wilcock 2016), Endeavour (Weekly 2013), Blanco (Kuna 2019).

### D-B006 Static station terms (adopted in principle, 2026-11-22; OBS handling proposed)
Track A static station terms are not applied in the tomography: they absorb the shallow structure
the inversion should resolve. Exception to be decided: OBS S delays (up to ~±2 s, sediment below
grid resolution) need either a sediment layer in the starting model or a per-station S correction
(see notes/dataset.md, notes/design.md).

### D-B007 Tomography code (proposed, 2026-11-22)
TomoATT (adjoint-state eikonal traveltime tomography, Chen et al. 2023) is the primary code:
spherical grid, topography and seafloor stations, scales to ~10^6 arrivals, joint relocation.
tomoDD is not used in this pass (Cartesian, fixed array sizes, weaker on a ~1,400 x 1,000 km domain).
Adopted once the build and the code's own examples pass (notes/tomoatt_build.md).

### D-B008 Pick uncertainties (adopted, 2026-11-22)
Same classes as Track A (a2_make_obs.py): P sigma 0.05 / 0.10 / 0.15 s for pick_prob >= 0.6 /
0.3-0.6 or missing / < 0.3; S twice P. Mapping to TomoATT weights: see notes/dataset.md.

### D-B009 Pick QC (adopted, 2026-11-22, coordinator; proposal in notes/dataset.md)
Keep picks NLLoc used in iter1 (weight > 0); drop |iter1 residual - median| > 4 sigma_MAD with median and
sigma_MAD from iter0 (P 0.83 s, S 1.80 s); drop S picks with tS/tP outside [1.4, 2.5] or station-corrected
S-P residual beyond 5 sigma_MAD (1.23 s); no minimum S count. Testing iter1 (with station terms) rather than
iter0 residuals avoids cutting OBS preferentially (4.8% of OBS P vs 2.5% land at k = 4 on iter0).
Effect: -9.4% picks (weight 0), -0.9% (residual + S-P). Params: params.yaml `pick_qc`.
Amended by D-B012 for the weight-0 picks.

### D-B010 OBS S correction, exception to D-B006 (adopted, 2026-11-22, coordinator)
For B2 iteration 1, subtract the Track A iter1 S station term from OBS S travel times only; land stations
and all P picks are uncorrected. Move to jointly solved, damped station statics if TomoATT supports them.
Drop the 92 OBS S picks at stations without an S term. Before B2: waveform check of the deep-water OBS with
the most negative S terms (W01.7A, J35A.7D, M03C.7D, W02.7A) to tell a too-slow shallow model from Sp
picked as S. Evidence: shelf OBS median S term +0.55 s vs P +0.06 s; 41/205 deep-water OBS with S term
< -0.5 s, which a sediment layer cannot produce. Alternatives: sediment layer (not resolvable on the
inversion grid, does not explain negative terms); drop OBS S (-31% of S picks).

### D-B011 Events below D-B003 after pick QC (adopted, 2026-11-22, coordinator)
Keep an event with >= 10 kept picks and gap <= 200 deg (284, flagged in events.csv); drop the other 121
(listed in events_below_threshold.csv); no replacement within the cell.

### D-B012 Re-admit far-station picks in B2 (adopted, 2026-11-22, coordinator)
The 72,868 weight-0 picks (median distance 216 km) were rejected by NLLoc only because Track A searched
each 25 km tile in a box of tile +-75 km, so stations beyond ~150-175 km had no time grid there: a Track A
geometry artefact, not a pick-quality flag. They are the longest rays and carry the deep (slab, mantle wedge)
constraint. B2 re-admits them (from picks_rejected.csv) after a forward calculation in the starting model,
with the same 4 sigma_MAD residual test as D-B009 computed on the forward residuals. Report the count
re-admitted and the depth coverage gained.

### D-B013 Full-precision Track A coordinates (adopted, 2026-11-22)
catalog_v5_trackA_*.csv was written with float_format %.5g (lon to ~+-400 m). Fixed in
workflow/08_relocation/a2_build_catalog.py (%.8g) and the catalog rebuilt. B1 already read
full precision from runs/iter1_vpvs176/locations.csv, so the B1 dataset is unaffected.

### D-B014 Code facts that reshape D-B002/D-B007 (adopted, 2026-11-22; source notes/design.md, TomoATT commit 8b72f69)
TomoATT inverts one velocity field per run, so "joint Vp/Vs" = separate P and S runs, and in-run
relocation sees only one phase. It does not solve station statics for absolute local times
(`use_sta_correction` only with common-source differential data). Consequences: B2 is an outer loop of
[P run, S run with hypocentres fixed] -> [external relocation with P+S in the updated models], up to 3
loops; OBS corrections (D-B010 / D-B019) are applied to the picks before inversion. To verify on our build
(notes/tomoatt_build.md, pending PI approval of the build).

### D-B015 Forward grid (proposed, 2026-11-22)
Spherical 0.02 deg (lat) x 0.025 deg (lon) x 1.0 km, z -3 to 80 km (20.2 M nodes, ~130 GB at 32
simultaneous sources). Adopted only if it passes an accuracy test against a 0.5 km reference:
P median error <= 0.02 s, 95th percentile <= 0.05 s, including slope and shelf OBS. Fallback: 3 x 3 x 1 km.

### D-B016 Inversion grid and optimisation (adopted, 2026-11-22)
Five staggered multigrids, 0.30 x 0.40 deg, then 0.20 x 0.25 deg; depth nodes -3 to 80 km (notes/design.md
section 2.2), horizontal spacing x1.5 below 30 km. Gradient descent, max update 1 %/iteration,
Kdensity_coe 0.3, no Laplacian smoothing. Stop at chi^2 <= 1.1, or < 1 % misfit gain over 5 iterations,
or 20 iterations per run. Isotropic (no anisotropy in the first model).

### D-B017 Data types and weights (adopted, 2026-11-22)
Absolute P and S throughout; common-source differential times (weight 0.5, separation <= 60 km) added in
stage 2; no common-receiver differentials in B2 (GrowClust in B5 does that). Weights: pick (0.05/sigma)^2;
residual down-weighting P [0.5, 1.5] s, S [1, 3] s; distance taper 150-250 km (applies to the D-B012
re-admitted picks); event-density weights. Test the Bai et al. (2026) S-P correction as a variant, not
the baseline.

### D-B018 Resolution and robustness (adopted, 2026-11-22)
Before any interpretation: checkerboards 40 / 60 / 100 km by depth at +-8 %, two phases of the pattern,
noise per pick sigma, perturbed hypocentres run through the full outer loop; 6 spike tests; restoring
test. "Resolved" = local correlation >= 0.7 and amplitude recovery >= 0.5. Robustness: inversions from a
1D start and from Delph et al. (2018) onshore, 5 x 70 % jackknife, a no-OBS run. Interpret only features
stable to 2 % (Vp) / 3 % (Vs) across these.

### D-B019 OBS corrections: open conflict (proposed, 2026-11-22)
notes/design.md proposes a priori sediment delays from the literature (Rychert 2018, Ruan 2014, Bell 2016,
own receiver functions, GlobSed) instead of D-B010's Track A S terms, on the claim that Track A OBS S
terms are "centred near zero". notes/dataset.md shows the median is near zero only because shelf OBS
(+0.55 s median) and 41 deep-water OBS (< -0.5 s, to -2.35 s) cancel. Negative delays cannot be sediment,
so a sediment-only correction would leave them in the data. Resolution waits on the OBS waveform check
(notes/obs_check.md). D-B010 stays in force until then.

### D-B020 OBS S statics from near events only (adopted, 2026-11-22, coordinator; supersedes D-B010, resolves D-B019)
Waveform check (notes/obs_check.md; data/tomo_v1/obs_check/): at 16 deep-water OBS with negative Track A
S terms, 8 shelf OBS, 3 control OBS and 3 land stations (<= 25 events each, pnwstore archive), every S pick
checked is the true S onset (S-Ppred 10-18 s, moveout slope 0.83-0.96 as controls, horizontal onset at the
pick, H/Z 1.7-15), not Ps or Sp. The negative terms are a distance-dependent path misfit (S term vs median
pick distance r = -0.47; most negative stations have median pick distance 125-190 km; controls show the same
trend beyond 100 km), i.e. a starting-model error for B2 to fix, not a station constant. Shelf delays are
station constants (near-event term = Track A term within 0.05 s; P terms ~0), consistent with 0.2-0.9 km
of Vs 0.3-0.6 km/s sediment.
Rule: keep all OBS S picks. Static = median no-term S residual of picks within 60 km (n >= 10); else
within 100 km (n >= 10); else no static (pick kept uncorrected). B1 classes: 95,804 / 8,336 / 2,879 picks.
13 OBS keep a static < -0.5 s (was 45), none below -0.91 s. P: no OBS statics (terms ~0).
Literature sediment delays (D-B019 proposal) are used only as an independent check of the shelf statics,
not applied. Follow-up for B2: check whether the starting Vp/Vs of 1.76 is too high in the oceanic plate.

### D-B021 tomoDD instead of TomoATT (adopted, 2026-11-22, PI; supersedes D-B007, and D-B014 where it assumed TomoATT)
The tomography uses tomoDD (Zhang & Thurber) with the catalog v4 picks as absolute travel times, plus
catalog differential times built from the same picks. tomoDD solves Vp, Vp/Vs and hypocentres in one run, so
the separate P/S runs and outer loop of D-B014 are not needed. Consequences to work out (notes, next steps):
Cartesian grid and compile-time array sizes, so the margin is split into overlapping sub-regions of up to
~400 km (curvature ~38 km over 700 km); source and build need PI approval. Uncertainty from a Bayesian
ensemble over station terms, pick noise and the starting velocity model (design to come, D-B023).

### D-B022 B1b balanced dataset of well-recorded stations (adopted, 2026-11-22, PI approved the plan)
Core stations: per phase >= 100 picks (land) / 30 (OBS), >= 3 (land) / 2 (OBS) back-azimuth sectors of
45 deg and >= 2 of 4 distance bins with >= 5 picks each; P or S may pass. Weights instead of a cap:
w_bin = min(1, 40/n) per station, phase, 25 km x 30 deg bin; region weights to equal shares over 7 regions
(clip 0.33-3); events keep >= 10 core picks and gap <= 200. Result: 424 stations (174 OBS), 22,976 events,
677,235 picks; station Gini 0.65 -> 0.39, top-50 share 0.37 -> 0.29, region shares 7.8-24.2% -> 13.8-14.4%,
Kish n_eff 462k. Alternatives: hard cap per bin (K = 40 loses a third of the picks and 7.5k events with >= 10
picks; region shares unchanged), P-only coverage test (drops S-rich Mendocino/Gorda OBS), 3 sectors for
OBS (drops the Blanco arrays, linear geometry). Evidence: notes/balanced.md, data/tomo_v1/b1b_balanced/.
Params: params.yaml `balance`.

### D-B023 Ridge regions back in with softer criteria (adopted, 2026-11-22, PI request; amends D-B003, D-B022)
Axial, Explorer and JdF ridge/plate had dropped to 109 events in B1 (Axial: 3 km declustering of a caldera a
few km across; Explorer/JdF: stations 30-55 km away, nphs < 12) and to ~0 in B1b (station test). New rule for
these regions only: tiers A-D, nphs >= 8, gap <= 270, RMS <= 0.5, 1 km cells x 3; after QC >= 6 picks, gap <= 300;
stations with >= 10 ridge-event picks kept for those picks only, no coverage test; the three regions are one
weight group ("Ridges", weight clipped at 3, 7.5% of w_bal). Pick-QC spreads come from main-rule events only, so
the main set is unchanged (23,319 events; 2 of 690,809 picks differ). Result: +1,294 events (Axial 428, Explorer
403, JdF 463), +12,663 picks, 80 stations (57 ridge-only). Evidence: notes/balanced.md section "Ridge regions";
params `selection.ridge`, `balance.ridge`, `balance.region_groups`.

### D-B024 "Track A" renamed v4-NLL3D (adopted, 2026-11-22, PI)
The catalog v4 relocated with NonLinLoc in the 3D starting model (D-B004/D-B005; Track A run iter1_vpvs176) is
called **v4-NLL3D** in text, figures and the atlas ("v4-NLL3D (preliminary)" until B4 replaces it). File and
variable names stay (params `trackA_*`, /wd1/.../reloc_v5/catalog/catalog_v5_trackA_iter1_vpvs176.csv); alias
symlink catalog_v4-NLL3D_iter1.csv in the same folder. Earlier decision entries keep the old name (log not edited);
notes and script messages updated.

### D-B025 Overlapping regional inversions (adopted, 2026-11-22, PI)
tomoDD runs on overlapping sub-regions of up to ~400 km (flat-earth/Cartesian grid and compile-time array sizes;
earth curvature ~38 km over 700 km). First region Mendocino-Gorda. Region boundaries, overlaps and how the overlap
zones are compared or merged: proposed with the tomoDD audit (notes/tomodd_build.md) and the regional design note.

### D-B026 tomoDD version, build and run strategy (proposed, 2026-11-22, agent; source notes/tomodd_build.md)
Code: tomoDD-SE (Zhang & Thurber; spherical pseudo-bending) from the USTC 2020 training package (archive sha256
e618c691...275fe1; same source as the GitHub mirror travisalongi/tomoDD-SE-training2020; the 2017 USTC package is
the same code without the 2020 fixes, incl. the longitude wrap that negative longitudes need). No author repository
exists; ask Haijiang Zhang to confirm the version. Built with gfortran 8.5 (gfortran 13 stops at a malformed FORMAT),
shipped flags minus -ffloat-store (1.72x faster, outputs byte-identical); not -march=native (changes hypocentres by
0.1-0.3 km median, up to 5-8 km: compiler, flags and machine are pinned for all ensemble members). Shipped example
reproduced byte for byte. Mendocino benchmark (9,334 events, 828k data, 40x40x23 nodes, 5 iterations): 9.9 min on one
core, 2.5 GB; ensemble members run as parallel serial jobs (64 at once = 34x throughput). Licence (WARF academic):
use allowed; no modification beyond the array sizes the manual asks users to set, no public posting, so source and
binaries stay out of git and Zenodo. Input rules: weights rescaled into (0, 3]; numeric station codes (7-character
limit); OBS statics applied to the picks; top grid edge at or above -4 km; air-quake depth about -2.2 km.
Amends D-B025: ray tracing is spherical, so the sub-region size is set by memory and run time, not by curvature.

### D-B027 D-B026 adopted (adopted, 2026-11-22, PI)
The PI approved D-B026 as written (tomoDD-SE USTC 2020 package, gfortran 8.5, shipped flags minus -ffloat-store,
array sizes, parallel serial jobs, input rules). Note: the D-B026 header had been edited in place to "adopted";
restored to its original wording so the log stays append-only, and the adoption recorded here.

### D-B028 Forward-model consistency fixes (adopted, 2026-11-22, PI; source notes/forward_accuracy.md)
Finding: in the same nominal model, the production NLL time grids (v4-NLL3D, reloc_v5/time_vpvs176) are too slow by
+0.21 s P / +0.37 s S median (1.5-2% of travel time): half-cell shift of node-sampled velocities in Podvin-Lecomte
cells (+0.08/+0.15), 1 km FD error (+0.10/+0.16), no Earth-flattening (+0.03/+0.05). tomoDD-SE in its MOD is close
to exact (+0.016/+0.033 s). Reference: Grid2Time at 0.5 and 0.25 km extrapolated to zero cell size, checked against
TauP in 1D (median 0.000 s). Adopted, the agent's proposals P-1..P-7:
P-1 NLL grids for B4 (and any v4-NLL3D rerun): cell-centred velocities, Earth-flattening, T = T0.5 - 1.33 (T1 - T0.5)
on 1 km nodes (+0.014 / +0.022 s). P-2 tomoDD coordinates rescaled so sphere distances equal WGS-84 distances
(inputs only), outputs transformed back. P-3 MOD from the nearest NLL rock column, depth nodes 1 km to 9 km then 2 km
to 49 km (42 interior depth nodes), bounds-checked run before use. P-4 per-station, per-phase tomoDD forward
correction (median tomoDD - reference in the starting model) subtracted from absolute times. P-5 final model to NLL
by sampling tomoDD's field at cell centres, grids per P-1. P-6 recompute the D-B020 OBS S statics with the P-1
forward (current ones carry ~0.26 s of the NLL error). P-7 relocate one or two tiles with P-1 grids to measure the
v4-NLL3D depth and origin-time bias.
Consequences: the v4-NLL3D catalog (atlas layer "preliminary") was located with times 1.5-2% too slow; the
Mendocino-Gorda L-curve (summary_runs.csv, damping 100-3000) used the old MOD and statics and is superseded
except as a guide for damping (~1000, CND ~60). The Bayesian ensemble design becomes D-B029.

### D-B029 Depth nodes kept; smoothing checked by spike test (adopted, 2026-11-22, PI; amends D-B028 P-3)
Spike test of tomoDD smoothing against uneven node spacing (notes/smoothing_test.md, parallel session; proposed
there under the label "D-B028", renumbered here): at smooth 20/20/10, spikes in the resolved crust (12-34 km) are
not broadened (factor 1.0-1.1 laterally and vertically); above 12 km almost nothing is resolved at node scale
(1 of 25 spikes at 3 and 7 km), so the upper crust is coverage-limited. PI: choose the option grounded in that
physics. Decision: keep the current node_z (21 interior depth nodes); from D-B028 P-3 keep only the nearest-NLL-
rock-column sampling (forward sampling error +0.018 / +0.031 s instead of +0.012 / +0.017 s with 42 levels; the
difference is far below pick sigma and partly absorbed by the P-4 station corrections). Finer upper-crust nodes
would add unresolved parameters, double derivatives per ray and worsen thin-layer smoothing. Repeat the spike test
at the smoothing and damping finally selected and on every new region grid; if broadening in the resolved crust
exceeds ~1.5, move to more even spacing in 0-40 km. Report upper-crust structure only where spike/checkerboard
tests show recovery. The Bayesian ensemble design becomes D-B030.

### D-B031 Forward fixes implemented for Mendocino-Gorda v2; P-4 sign corrected (adopted, 2026-11-22, coordinator; amends D-B028)
(D-B030 is reserved for the Bayesian ensemble design.) Implementation in notes/forward_accuracy.md section 7.
* P-4 sign: D-B028 said "subtracted"; the correction c = median(tomoDD time - P-1 reference) per station and phase is
  ADDED to the absolute times (tomoDD residual obs - t_tdd = (obs + c) - t_tdd for t_tdd = t_ref + c). The end-to-end
  check caught the wrong sign (P bias doubled to -0.095 s). With +c: median tomoDD - reference residual within
  +-0.02 s (P) and +-0.035 s (S) in every station-type and distance bin; p95 0.067 (land) / 0.119 (OBS) s for P,
  0.111 / 0.234 s for S (path-dependent node-scale error).
* P-4 corrections kept uncapped, including +0.54 to +0.82 s (S) at five shelf/slope OBS (G22D, FS07D, FS02B, BB660,
  BB200): they hold sub-node seafloor structure the 10 km grid cannot represent, the same physics as the D-B020
  statics; a cap would push the remainder into neighbouring nodes. Revisit if those stations stand out in residuals.
* P-6 statics recomputed with the P-1 forward for the 110 Mendocino-Gorda OBS (108 with a static):
  data/tomo_v1/obs_check/obs_near_station_S_terms_p1.csv (old file kept). Every static increases (median +0.27 s,
  r = 0.94 with the old NLL error); only 1 static below -0.5 s (was 8): with a correct forward, near-station OBS S is
  ~0.3 s late, consistent with sediment. Other regions: run b2_fwd_p1.py and b2_fwd_statics.py per region.
* P-2 coordinate rescaling and nearest-column MOD (D-B029 node_z) in inputs <runs>/mendocino_gorda_v2/inputs; the
  builder defaults reproduce the first build byte for byte. Bounds-checked run clean through rays, G and LSQR
  (36.2 M derivatives, 44 per datum of MAXND 100); the debug binary then stops on a malformed FORMAT in a log write
  (debug build only). Production 1-iteration run: 284 s, 2.65 GB. P-1 1 km region grids kept (4.8 GB); they are
  region-limited and not the B4 grids.

### D-B030 Bayesian uncertainty by randomize-then-optimize ensemble (adopted, 2026-11-22, PI; design notes/bayes_design.md)
Ensemble of full tomoDD inversions, each with its own draws of: starting model (mixture of the v4-NLL3D model with
Vp/Vs 1.76 / 1.73 / 1.80, plus Delph et al. 2018 where it covers the region, each with a 3% Vp and Vs random field,
correlation 30 km laterally and 8 km in depth, tapered below 60 km), station statics (OBS S around the D-B031
statics, others around 0), forward-error offsets, pick noise (class factors by empirical Bayes), starting hypocentres
(v4-NLL3D covariance), damping (700-1500) and smoothing. Members: 100 for the synthetic calibration, 200 for real
data per region. Gate: synthetic calibration (68/95% interval coverage on resolved nodes and hypocentres) must pass
before any real-data ensemble. B4 relocates all events in 20 ensemble models for location uncertainty. Damping
baseline 1000 (CND ~60, Mendocino-Gorda v2 scan); smoothing chosen from spike/checkerboard tests (D-B029 repeat).

### D-B032 Ensemble size 100 members (adopted, 2026-11-22, PI; amends D-B030)
100 members per region for both the synthetic calibration and the real-data ensembles (D-B030 had 200 for real data).


### D-B033 Four more tiles for tomoDD (adopted, 2026-11-23, PI request "set up the other regions"; implements D-B025)
Tiles beside Mendocino-Gorda (events box; interior nodes 0.125 deg x 0.1 deg as Mendocino-Gorda, 0.75 deg / 0.5 deg
beyond the box; node_z unchanged). Counts are B1b events inside the box and stations within the box + 0.5 / 0.7 deg:

| tile | events lat | events lon | events | stations | max stations per event | B1b regions |
|---|---|---|---|---|---|---|
| mendocino_gorda (existing) | 39.5-43.1 | -127.5 to -122.5 | 9,334 | 153 | 57 | Mendocino, Gorda, south forearc and onshore |
| blanco | 42.6-45.2 | -130.6 to -125.6 | 4,294 | 81 | 28 | Blanco |
| oregon | 42.6-46.4 | -126.2 to -121.0 | 3,061 | 156 | 88 | Oregon onshore, Cascades, forearc |
| washington | 45.8-49.8 | -126.4 to -121.0 | 7,968 | 189 | 109 | Puget/Georgia, Washington onshore, Cascades, forearc |
| ridges_north | 44.4-50.0 | -131.0 to -126.6 | 1,489 | 78 | 14 | JdF ridge/plate, Axial, Explorer, north Blanco |

Overlaps (for the D-B025 comparison): 1,980 events fall in two tiles; 83 B1b events fall in none (57 Gorda west of
127.5 W, 16 Mendocino, 10 onshore). Oregon's eastern node column stops at 120.375 W, where the v4-NLL3D model ends
(x = +457 km at 42 N). ridges_north is 620 km north-south, above the ~400 km guide of D-B025; with tomoDD-SE's
spherical geometry the limit is memory and run time (D-B026), and this tile is the smallest in data.
Washington needs MAXOBS 140 (109 stations per event + 20 %, notes/tomodd_build.md): builds O3nofs_o140, syn_o140 and
chk_o140 (sources copied from O3nofs_big, syn_big, chk_big, MAXOBS only changed), selected per region by
`tomodd.regions.<tile>.bins` (manifest.tomodd_bin).
Each tile is built as Mendocino-Gorda: <tile> first build, P-1 reference from its picks, per-tile OBS S statics
(obs_near_station_S_terms_p1_<tile>.csv), <tile>_v2 with the D-B028/D-B031 forward fixes, check01 bounds run.
Resolution tests per tile (D-B018) at damping 1000: the Mendocino-Gorda v2 set (spikes at 7 depths and
checkerboards 40/60/100 km at smoothing 10/20/40; pick noise, both pattern phases and perturbed locations at
smoothing 20) on a spike lattice 8 nodes apart inside each events box, plus the real-data damping/smoothing scan
(d500/1000/2000 at s20, s10/s40 at d1000). Driver: b2_res_pipeline.sh (detached, resumable, publishes to GitHub).
Damping and smoothing per tile are chosen after these runs, as for Mendocino-Gorda.

### D-B034 FORMAT-fixed tomoDD builds for the new tiles (adopted, 2026-11-23, agent; bug fix)
tomoDD-SE.f line 2324 (and tomoDD-SE_syn.f) writes the "Location summary" with `f7.3")"`, a missing comma that
gfortran's runtime rejects ("Missing comma between descriptors") in some runs: always in the -fcheck=bounds build
(notes/forward_accuracy.md 7.4), never in the Mendocino-Gorda production runs, and in every ridges_north run after the
first LSQR (exit 2, no model written). Fix: `f7.3,")"` in both writes; nothing else changed. Builds O3nofs_fmt,
chk_fmt, O3nofs_o140_fmt, chk_o140_fmt (binaries *_fmt in tomo_v1/bin), selected per tile with `bins`. A ridges_north
test (d1000, s20) with the fixed build ran to the end (exit 0, 12 location summaries). Mendocino-Gorda v2 and v2s keep
the original builds, so their results stay reproducible; the forward (syn) builds are unchanged.

### D-B035 Offshore forearc kept: soft selection rule and OBS keep all picks (adopted, 2026-11-23, PI)
PI: offshore Washington is hard to image but should be in the model, poorly constrained if need be, with the
bootstrap ensemble grading it; balancing should not remove regions from the map. Before this change the D-B003
selection kept 371 of 2,196 v4-NLL3D events off Washington (west of 124.6 W) and 123 of 761 off Oregon (west of
124.3 W), mostly losing events to nphs >= 12 and gap <= 200; B1b then dropped all 223 OBS picks of Washington-tile
events, because the 17 OBS there passed only the ridge bar and kept only ridge-event picks.
Changes: (1) the region `Offshore forearc` uses the D-B023 soft rule (tiers A-D, nphs >= 8, gap <= 270, rms <= 0.5,
1 km declustering; after B1b >= 6 picks, gap <= 300); (2) `balance.ridge.obs_keep_all`: an OBS admitted by the soft
station bar keeps all its picks, not only soft-rule ones (88 OBS, +3,346 picks). Weights unchanged (w_bin, region
targets), so dense regions stay down-weighted. Outputs versioned: b1_dataset_c, b1b_balanced_c (B1 inputs identical,
picks file = catalog v4.0, md5 17b7d0bced600f8c83e4e1a8c5881e38); b1_dataset / b1b_balanced are kept and
mendocino_gorda_v2 / v2s (ensemble work) stay on them.
Result: 28,986 events (was 24,249), 754,710 picks (689,602), 521 stations (475); weighted region shares 13.2-13.3 %
each (ridges group 7.1 %, weight clipped at 3).

| tile (events box as D-B033) | events old -> c | stations | OBS stations | OBS picks | offshore forearc events |
|---|---|---|---|---|---|
| mendocino_gorda (-> mendocino_gorda_c) | 9,334 -> 12,191 | 153 -> 161 | 111 -> 113 | 97,823 -> 102,789 | 1,471 -> 4,296 |
| blanco | 4,294 -> 4,378 | 81 -> 87 | 81 -> 87 | 83,640 -> 85,293 | 25 -> 87 |
| oregon | 3,061 -> 3,390 | 156 -> 181 | 21 -> 39 | 771 -> 2,005 | 138 -> 470 |
| washington | 7,968 -> 9,332 | 189 -> 225 | 0 -> 22 | 0 -> 297 | 556 -> 1,921 |
| ridges_north | 1,489 -> 1,592 | 78 -> 82 | 73 -> 76 | 14,153 -> 14,537 | 0 -> 91 |

Offshore Washington stays recorded mostly by land stations (297 OBS picks over 22 OBS), so expect poor resolution
there; the checkerboards and the ensemble will say how poor. New builds for the sizes (FORMAT-fixed, D-B034):
O3nofs_e13k_fmt / chk_e13k_fmt (MAXEVE 13000, MAXDATA 2e6) for mendocino_gorda_c, O3nofs_w_fmt / syn_w_fmt /
chk_w_fmt (MAXSTA 260, MAXOBS 140) for washington. The tile runs started under D-B033 on the old dataset were stopped
and deleted before any result (logs in b2_tomodd/_superseded_pre_DB035/).
Not done here: CASIE21 (2021 active-source survey off Washington and Oregon) as a constraint on the shallow offshore
starting model / prior; to be taken up with the starting-model items (D-B005, D-B030).

### D-B036 Novelty wording for the tomography (adopted, 2026-11-23, PI; P-F1 of notes/science_framing.md)
Claim: the first local-earthquake Vp and Vs model of the crust and seismogenic volumes across the whole Juan de
Fuca plate system, from the ridges to the arc, onshore and offshore, with ensemble uncertainty and in the same frame
as the earthquake locations, magnitudes and fault surfaces. Never "first plate-wide local-earthquake tomography":
VanderBeek & Toomey 2019 (JGR, doi:10.1029/2019JB017707) inverted Pn times from local earthquakes for 3D P velocity of
the uppermost mantle across the whole Juan de Fuca and Gorda plates. Plate-wide teleseismic P and S (Byrnes et al.
2017; Bodmer et al. 2020) and Rayleigh-wave Vs (Bell et al. 2016) models also exist. The manuscript placeholder cited
"VanderBeek et al. 2020 G-cubed", which does not exist; it is Bodmer et al. 2020. References in
paper_sciadv/references.bib since PR #34 (merged cbaf5efc).

### D-B037 Fault-zone properties as the main tomography product for interpretation (adopted, 2026-11-23, PI; P-F2)
For the joint interpretation of sources and structure, report Vp, Vs and Vp/Vs averaged in a volume around each
fault surface (workflow/07_faults), with the posterior over the ensemble members (D-B030, D-B032). Node maps are shown
only inside the resolution masks. Volume width from the spike half-widths of each tile (8-9 km laterally where the
Oregon spikes are resolved). Reason: Vs at single nodes is resolved over 16-26 % of the Vp area at the Blanco and
67-78 % in Oregon and Mendocino-Gorda (15 km, damping 1000), so volume averages are what the data support. Width and
averaging set in params.yaml when the step is implemented.

### D-B038 ridges_north used for relocation only, with one exception (adopted, 2026-11-23, PI; P-F3)
ridges_north resolves nothing on the checkerboard lattice at any damping (1000, 300, 200, 100). It is used to relocate
events, not interpreted as structure (answers open question 3 of the STATUS handoff). Exception written into P-F3
(cluster spikes at damping 100 recovering >= 50 % somewhere) is met: at damping 100, smoothing 20, 3 P and 2 S
cluster spikes with DWS > 1000 recover 50-64 %, all at 12 km between the northern Blanco and Axial (44.4-45.4 N,
130.0-130.3 W; data/tomo_v1/b2_res_tests/ridges_north_v2/d100/). That volume may be reported from the damping-100
model inside its mask, and compared with the blanco tile where they overlap (D-B025). The ridges_north damping itself
(open question 1) stays open.

### D-B039 Location uncertainty from 10-20 ensemble members (adopted, 2026-11-23, PI; P-F4)
The relocation of all 172,342 events in the final model (B4, B5) is repeated in 10 to 20 members of the real-data
ensemble, not all 100, to give location uncertainty. Reason: 100 x 172,342 relocations is heavy, and 10-20 members
sample the model spread for locations. Exact number and member choice set in params.yaml when B4 is implemented.

### D-B040 Waveform cross-correlation for clustered families only (adopted, 2026-11-23, PI; P-F5)
Before the final double-difference relocation (B5), compute waveform cross-correlation differential times within
the clustered families of the catalog (catalog v4 nearest-neighbour clustering: 177 swarms and 822 multiplets among
1,944 families; redone on the relocated catalog), and add them to the catalog differential times for those events.
Reason: catalog times from picks cannot separate the Blanco strand pairs about 2 km apart or confirm repeating
earthquakes; correlation for every event pair of 172,342 events is not needed.

### D-B041 b-value comparisons between settings only after an ML-Mw check by region (adopted, 2026-11-23, PI; P-F6)
After the magnitudes are recomputed with the new hypocentres (STATUS step 9), compare ML with Mw by region using the
112 matched ComCat moment tensors. b-values are compared between settings (v4: 0.77 Axial to 1.33 Puget Lowland) only
where that check shows no regional ML bias, or after correcting it. Reason: attenuation differs between hot ridge and
transform crust and the forearc, and ComCat anchors are sparse offshore.

### D-B042 Zhang & Niksejel catalog in the comparison registry (adopted, 2026-11-23, PI; P-F7)
When the offshore deep-learning catalog of Zhang & Niksejel (SSA 2025 poster; about 24,000 events, Mc 1.5; no paper
or data release yet) is published, add it to the catalog comparison registry (workflow/11_compare, catalogs.yaml) and
compare event counts, completeness and locations offshore. It is the closest competing catalog; we do not claim the
first deep-learning offshore catalog. Listed in paper_sciadv/references_no_doi.md until it has a DOI.

### D-B043 ridges_north damping 200 (adopted, 2026-11-23, PI)
ridges_north is run at damping 200 (answers STATUS open question 1, "100 or 200"); smoothing not yet chosen (tests
at 20). Numbers at smoothing 20, real data: first-iteration condition number 119, last-iteration 33 (Mendocino-Gorda
v2 at its damping 1000: 60 and 19; like-for-like comparison in notes/merge_design.md section 2); weighted RMS 0.060
(0.054 at damping 100, 0.087 at 1000). Cluster spikes with DWS >= 100 (104 P and S): median recovery 16 % (17 % at
damping 100); one spike >= 50 % (21 km, 49.2 N, 128.0 W, DWS 271). None of the five spikes at 12 km between the
northern Blanco and Axial that pass at damping 100 passes at 200, so the D-B038 exception volume stays as written
there (reported from the damping-100 model inside its mask) unless the PI drops it. Set in params
tomodd.regions.ridges_north_v2.damp.

### D-B044 Common starting model from a coarse whole-margin inversion, M0 (adopted, 2026-11-23, PI; P-M2 (a))
One coarse tomoDD inversion of the whole margin (region margin_m0_v2) becomes the starting model of every tile, as
in the California statewide model (Lin et al. 2010; notes/merge_design.md M0). Set-up: events of the five tile boxes
declustered to the two best-recorded events (most picks, then most S picks) per 10 x 10 x 10 km cell (6,943 of
28,816 events, 229,308 picks, 518 stations); interior nodes 0.375 x 0.3 deg (32 x 40) on the shared depth nodes;
start = the D-B005 model averaged over a 31 km box at each node (the node spacing; a single nearest column would
alias at 30 km spacing); forward fixes as the tiles (D-B028 P-1, P-2, P-4, P-6); weights on the dataset scale
(D-B045); damping 200, with a damping-1000 run for the condition-number record; smoothing 20. New tomoDD build for
518 stations (MAXSTA 560, MAXOBS 130; array sizes only, tomoDD_opt/O3nofs_m_fmt and chk_m_fmt). After review of M0,
each tile's damping run and resolution tests are rerun from it (about one day of the machine). Fallback if M0 fails
review: the D-B005 model sampled once (M1).

### D-B045 One damping for all tiles: 200, on one weight scale (adopted, 2026-11-23, PI; P-M1)
The PI asked for one small damping in every tile. Chosen: damping 200, smoothing 20 in every tile and in M0 (the
value already set for ridges_north, D-B043). At 200 against 300 the resolved area is the same (Blanco Vp at 15 km:
19,558 against 19,783 km2) and Oregon's weighted RMS is the same (0.1505 against 0.1511), with more air quakes
(Oregon: 10 against 4 repeats, 24 events of 3,382 lost against 10); Mendocino-Gorda and Washington have not been run
below 500. Condition numbers (first iteration) will be higher than the Mendocino-Gorda benchmark (Blanco 284, Oregon
347, ridges_north 119 at 200) and are recorded, not used to choose.
Weight scale: pick weights were scaled per tile (w = 3 q / max q of the tile's picks), so one pick had a different
weight in each tile (largest q: Blanco and ridges_north 4.941, Mendocino-Gorda 2.788, Oregon and Washington 1.646).
tomoDD-SE adds the smoothing rows before it scales the G columns to unit norm (tomoDD-SE.f lines 1694-2064), so the
weight scale sets the balance of data against smoothing and damping: the same damping number was a different
regularisation in each tile. From now on every build uses one scale, the largest q of the whole dataset (4.941;
region key weights_scale: dataset). Blanco and ridges_north inputs are unchanged by this; Oregon and Washington
weights drop to a third, Mendocino-Gorda to 0.56. The column scaling also divides by the number of data rows, so
the same damping still weighs less in a tile with more data; that part is left as is (it is what the condition
number shows). Applies to M0, the T6 test and the tile reruns from M0.

### D-B046 M0 = margin_m0_v2 d200_s480; every tile restarts from it (adopted, 2026-11-23, PI; P-M11)
M0 is the whole-margin run at damping 200 and smoothing 480/480/240, the smoothest of the scan 20-1920 whose weighted
RMS stays within 1.5 % of the best (0.2012 against 0.1984; notes/merge_design.md, M0 paragraph). Each tile
(mendocino_gorda_c, blanco, oregon, washington, ridges_north; regions <tile>_m0) restarts from it at damping 200 on
the dataset weight scale, scans smoothing 20-480 (params merge.tile_smooth_scan) and takes the largest smoothing
whose weighted RMS is within 1.5 % of the scan's best (merge.smooth_rule_tol), then runs its resolution tests at that
smoothing. Implementation choices made while building it (Claude, 2026-11-23; tell the PI):
* Start = the D-B005 model at the tile's own nodes (nearest column, as <tile>_v2) multiplied by (1 + M0's change
  from its own start), not M0's velocities as they are. M0 started from a 31 km box average, so taking its values
  directly would replace the fine near-surface structure that the OBS S statics and the P-4 corrections were derived
  in; M0's change carries what it learned (the long wavelengths).
* P-4 station corrections reused from <tile>_v2. Recomputed in the new start they differ by +0.10 s (P) and -0.15 s
  (S) median, up to 1 s, at ridges_north: that is M0's change, which P-4 would turn into per-station constants.
  P-4 is meant to correct tomoDD's forward error, which the start model barely changes.
* Vp/Vs floor 1.65 on the start (params start_vpvs_min; Vs lowered): M0 has isolated nodes with Vp/Vs down to 1.49
  where Vp and Vs moved apart (48 nodes < 1.6); in the ridges_north start the floor changes 1.0 % of the nodes.
Iteration: tomoDD solves locations and velocities together in every run (12 iterations, rays retraced each time);
there is no separate outer tomography-location loop. After the merge, B4 relocates all 172,340 events in the merged
model; a second tomography pass (M7) only if T4/T7 show seams or misfit the tiles cannot explain.

### D-B047 Velocity models are versioned and exported cloud-native (adopted, 2026-11-23, PI request)
PI: "version control all of the velocity model ... reusable for relocation and dissemination as a standard earth
model, maybe on EarthScope EMC"; "being cloud native is good"; "upload to Zenodo and add a tutorial on how to read
it". Every model that is adopted or handed on (M0, tiles, merged, ensemble) gets a semantic version, written by
b2_model_export.py (pixi environment `models`: Python 3.12, zarr 3, xarray, netCDF4) as
* Zarr v3 with consolidated metadata (canonical, cloud-native) and netCDF-4 Classic (compressed) holding the same
  Dataset: Vp, Vs, VpVs, starting model, perturbations in %, DWS (0 = no ray); interior tomoDD nodes, depth km below
  sea level positive down; EMC header attributes (checked against the EMC inspector's required list; authors, paper
  reference and DOIs stay "TO FILL" until release) and CRESCENT CVM variable names;
* NonLinLoc SLOW_LEN grids on the D-B005 1 km Lambert grid for relocation (--nll; model inside its volume, D-B005
  outside and in water/air cells);
* registered in data/tomo_v1/models/registry.csv (append-only, sha256 of every file, git commit of the code) with a
  provenance JSON; versions are immutable; netCDF < 5 MB also kept in git; stores in /wd1/mdenolle_data/tomo_v1/models.
Distribution: one bundle `velocity_models.zip` (README, tutorial read_velocity_model.py, registry, all versions) in the
private Zenodo draft 23084158, replaced at each new version (the draft is at 99 of 100 files). Public release
(EMC submission, CRESCENT CVM, a DOI) only after the peer-reviewed paper and only when the PI says so.
v0.1.0 = M0 (margin_m0_v2 d200_s480).

### D-B048 Relative-relocation method tested before B5: tomoDD (fixed velocity) vs GrowClust3D on the Blanco swarms (adopted, 2026-11-23, PI)
PI doubts that GrowClust is more accurate than HypoDD; HypoDD does not scale to this catalog and uses a 1D layered
model. In the 3D model the alternatives are GrowClust3D (Trugman et al. 2023; 3D travel-time tables, hierarchical
cluster merging, L1 misfit, bootstrap uncertainty; Trugman & Shearer 2017 found relative accuracy comparable to
HypoDD in synthetic tests, with fewer pathological solutions) and tomoDD-SE in relocation-only mode (HypoDD-type
double-difference least squares in the 3D model, velocity frozen; 10,000-13,000 events per tile). Test, once B4
(NonLinLoc of all events in v0.3.0) has landed and before the B5 GrowClust3D run:
- Events: the Blanco swarms, starting with the June 2015 West Blanco swarm (755 events over 64 days, family 1803),
  from their B4 locations.
- Same model (v0.3.0), same stations, same differential times for both codes (catalog differential times, plus
  waveform cross-correlation times where D-B040 gives them).
- Compare: relative positions (event-pair distances), cluster spread and orientation, depth distribution, shift of
  the cluster centroid from B4, bootstrap uncertainty; one synthetic case with a known geometry (planar swarm)
  through both codes.
- Outcome: if GrowClust3D matches tomoDD within the uncertainties, B5 uses GrowClust3D for the whole catalog;
  otherwise report where and by how much they differ before choosing.

### D-B049 Resolution-gated merge, for lightly smoothed tiles only (adopted, 2026-11-24, PI; amended the same day)
Context: the literature comparison of depths (data/tomo_v1/depth_literature/depth_literature.html) found B4 too deep at
Axial, Endeavour, Explorer and the JdF ridge (the tomography moved them away from published depths) and on the
shallow Blanco, from unresolved tile structure entering the merged model v0.3.0. Rule: per phase, V = R V_tiles +
(1 - R) V_ref, with R = max over the covering tiles of the resolution window without its floor (1 on the tile's
checkerboard-resolved nodes, cosine taper to 0 over taper_km), so unresolved nodes fall back to the whole-margin
reference (M0). As first implemented it sent 98.7 % (P) and 99.5 % (S) of covered nodes to M0, because checkerboards
at smoothing 480 (mendocino_gorda_c, oregon, washington) barely recover (median amplitude 0.005-0.13 against 0.5)
although those tiles' changes are small and smooth (< 1 % rms Vp) and are what moved Gorda depths toward the
literature. Amended (PI): only tiles merged at smoothing W1 <= tomodd.merge.gate_max_smooth = 100 are gated (blanco,
s20); s480 tiles count fully in their box. Dry run: 16.0 % of covered nodes on the reference (unresolved Blanco).
Variables tile_weight_p / tile_weight_s (R) and attributes gated_tiles, gate_max_smooth record it.

### D-B050 ridges_north left out of the merge (adopted, 2026-11-24, PI)
D-B038 approved the ridges tile for relocation only. Its velocities (smoothing 60, Vp/Vs 1.35-1.40 under the Axial
caldera, 1.47 at Endeavour) put Axial events 2-2.5 km too deep against Waldhauser et al. (2020), while v4-NLL3D
agreed. tomodd.merge.exclude_tiles: [ridges_north]; the ridges sit in M0 (dry run: Axial Vp/Vs 1.70-1.71 at 3-5 km).

### D-B051 Vs reverted where Vp/Vs < 1.6 or S coverage is low (adopted, 2026-11-24, PI; replaces the drafted floor 1.5)
Where the merged Vp/Vs < tomodd.merge.vpvs_min = 1.6 or the S-ray DWS of the covering tiles < dws_s_min = 10, Vs is set to
the reference Vs; if Vp/Vs is still below 1.6 (Vp changed), Vs = Vp / 1.6. Flag variable vs_reverted (0 unchanged,
1 reverted, 2 reverted and capped; int8, netCDF-4 Classic has no unsigned type) and node counts in attributes. v0.3.0
had 3,228 nodes below 1.65 and 168 below 1.5 (minimum 1.275), inherited from poorly resolved tile nodes. Dry run:
minimum 1.60; the 87,565 low-coverage reverts change Vs by a median 0.01 % (no S rays there), the 258 capped nodes by
a median 1.5 %.

### D-B052 Near-station travel times; no whole-grid fallback (adopted, 2026-11-24, PI)
PR #35 review finding 14: the Richardson combination T = T0.5 - k (T1 - T0.5) is wrong next to the station, where
the 1 km grid's error comes from the source-cell start-up and does not scale like h^p (101 of 1,392 v0.3.0 grids had
negative times next to the station, down to -0.16 s; 2,581 B4 events within 2 km of a station, Axial's cabled array
among them). Fix in b4_time_grids.py: T0.5 within 2 km of the station, linear taper to the combination at 5 km, times
asserted >= 0. Beyond 5 km the start-up error is carried along the rays (median 0.014 s P / 0.024 s S, up to 0.08 /
0.17 s at a few 7D OBS); it is recorded per grid in the manifest. A whole-grid T0.5 fallback for the outliers (median
+ 3 x 1.4826 MAD: P 0.044, S 0.075 s) was tested and rejected: against co-located stations it fixed NED.CC, J17D.7D,
BS58.XG, CL60.XG and HYS11.OO but worsened FN08C.7D, G30B.7D and J25C.7D, and T0.5 is itself late with distance. The
remaining offset is close to a constant shift per station, which the B4 station terms absorb (params
b4.grid_fallback.enabled: false).

### D-B053 B5 relative relocation with tomoDD-SE in relocation-only mode (adopted, 2026-11-24, PI)
D-B048 test (branch tomo/b5-blanco-test, notes/b5_blanco_test.md): on three Blanco swarms and three synthetic planar
swarms, with catalog differential times only, GrowClust3D was not more accurate than tomoDD: neither improved the B4
locations or resolved swarm depth (a 5 km tall plane spread over 6-29 km), GrowClust3D made good starts worse and
changed with small input changes (90 m shift, rounded start), and its bootstrap spread was 4-7 times tomoDD's.
tomoDD relocation-only (JOINT = 0, differential times, velocity frozen) was stable. B5 uses it, with each cluster's
centroid put back on its B4 location (tomoDD's centroid is free: 0.6 km down in f0399) and events kept at least 50 m
from the frame centre (tomoDD segfaults otherwise). Waveform cross-correlation times (D-B040) remain to be tested.

### D-B054 tomoDD-SE FORMAT fixes approved; patched version frozen for future use (adopted, 2026-11-24, PI)
The relocation-only path stops at a malformed FORMAT string in lsfitHFDD_lsqr_lm5.f (line ~504, a missing comma
before a string literal), the same kind as D-B034 (tomoDD-SE.f / tomoDD-SE_syn.f line ~2324). PI approved the fix (a
comma only) and asked to keep this tomoDD version. Frozen, private on /wd1 only (WARF licence: no posting, never in
git or on Zenodo): /wd1/mdenolle_data/tomo_v1/src/tomoDD-SE_patched_2026-11-24 (pristine USTC 2020 source with every
malformed FORMAT string fixed by a comma, PATCH.diff, build_variants.sh, README), binaries for every size class in
/wd1/mdenolle_data/tomo_v1/bin/frozen_2026-11-24 (main, syn, chk), archive in /wd1/mdenolle_data/tomo_v1/archive.
Licence caveat: the WARF licence forbids modification; the request to Haijiang Zhang for permission is still open.
Freeze audit (11-24): six commas in total. D-B034 (tomoDD-SE.f 2318, 2320; tomoDD-SE_syn.f 2283, 2285), the relocation
fix (lsfitHFDD_lsqr_lm5.f 504), and one more found by the full scan, getinpSPDR.f 215 ('": DAMP= "f7.1' -> '": DAMP=
",f7.1'; no output change; PI acknowledgement needed). Three string-string joins without a comma are left unchanged
(cluster1.f 182-183, tomoDD-SE.f 2651-2652, tomoDD-SE_syn.f 2598-2599; accepted by the gfortran 8.5 and 15.2 runtimes).
51 test runs (joint, relocation-only, synthetics, every size class, pixi 15.2 and system 8.5 runtimes): all result
files byte-identical to the binaries in use. Corrections to the frozen README (read-only): it cites D-B054 for the B5
relocation-only mode (that is D-B053), and says the permission request was sent; no record of the email was found.
PI (2026-11-24): fix 6 (getinpSPDR.f 215) is kept. PI: do not write to Haijiang Zhang; no permission request has been
or will be sent, so the frozen README's statement that one was sent is wrong (the README is read-only and archived;
this entry is the correction). The WARF licence terms (no modification, no public posting) are unchanged: the patched
version stays private on /wd1, never in git or on Zenodo.

### D-B055 No event above the ground or seafloor; fix the computation, never move events (adopted, 2026-11-24, PI)
PI: an event above the solid surface is the product of a wrong computation or workflow; a catalog with any such
event is not published, and moving events to the surface is rejected (a first version of this entry did that in
b4_catalog.py and the atlas; both reverted the same day). b4_catalog.py computes surface_km (GMT earth_relief 01m,
gridline, bilinear) at every final epicentre and above_surface on the true depth, never changes a depth, and writes
the counts to compare.md and "publishable" to the manifest. Counts on 11-24: B4 v0.3.0 1,079 of 157,270 located
events above (median 0.03 km, max 0.41 km; Track A 594), tier U (v4 position kept) 4,080 of 15,070, catalog v4
40,553 of 172,340 (23.5 %, median 2.1 km above; 71 % of Axial). Root causes under investigation (workflow
above-surface-root-cause, 11-24): v4 GENIE/GraphDD depth datum, velocity model top and search domain; NLLoc
LOCTOPO_SURFACE read by node lookup (velmod.c get_surface_z) instead of the bilinear surface; why tier U events are not
located. The atlas shows catalog positions as they are and flags the events above the surface.

### D-B056 NLLoc topography floor that NLLoc's nearest-node lookup cannot get above (adopted 2026-11-24, implementation of D-B055)
Root cause (above-surface root-cause workflow, 11-24, confirmed by an independent verifier): NLLoc reads
LOCTOPO_SURFACE by nearest node (velmod.c get_surface_z, pix_shift 0.5), while the surface is defined by bilinear
interpolation; reproducing the lookup explains 1,079 of 1,079 B4 v0.3.0 and 594 of 594 Track A located events above
the surface (plus, in B4, a flattened-vs-true term of at most 1.5 m, 4 events). Fix, no code change: each node of a
15 s grid holds the minimum of the bilinear earth_relief 01m surface over the area NLLoc assigns to it, minus 1 m,
Earth-flattened (h' = Re ln(1 + h/Re), never above h, so one file serves both frames):
/wd1/mdenolle_data/reloc_v5/topo/topo_15s_cons_eft.bin, built by workflow/08_relocation/a2_make_topo_surface_cons.py
(reloc/track-a 85cc3dae; md5 identical to the tested files), used by nlloc_template.in from v0.3.1 iter0 on. Tests:
0 of 500 sampled, 0 of 1,078 B4 and 0 of 594 Track A affected events above; 197 of 200 random controls unchanged
(3 moved one oct-tree cell); +50 MB per NLLoc process. Not a root-cause fix for everything: for about 4 % of B4 events
(29.5 % of JdF ridge, 18.9 % Endeavour, 7 % Axial) the travel-time likelihood peaks 0.3-1.7 km above the surface
(verifier's no-topography reruns), so their depth is set by the floor, not the data. That upward pull is the open
computation error (candidates: stations placed 50 m below the surface by a1_build_model.py line 253, near-surface
velocities, Vp/Vs, station terms); under investigation.

### D-B057 Paper hypocentres from the final NLLoc relocation; v4 depths not published (adopted, 2026-11-24, PI)
Catalog v4/v4.1 depths come from GENIE location and GraphDD relocation without any surface (round-1 root-cause report,
data/tomo_v1/above_surface/above_surface_round1.html: 23.5 % of events above the ground or seafloor, 71 % at Axial;
no datum change fixes it), so under D-B055 they cannot be published. PI: the paper's hypocentres are the NLLoc 3D
relocation in the final Track B model, once the open workflow fixes are in (round 2: upward pull, station reach, 80 km
floor, tier U without v4 hypocentres). Catalog v4 stays the association and pick catalog (event IDs, picks, times,
magnitudes). Asking Ian for a corrected GENIE/GraphDD run is not needed for the paper.

### D-B058 Catalog versions v5.x (adopted, 2026-11-24, PI)
Catalog v5.0 = the catalog v4 events and picks (v4.1 event list) with hypocentres from the B4 NonLinLoc relocation in
merged model v0.3.1 (run b4_iter1_v0.3.1, D-B056 topography floor). It is an interim version: v5.1 = the NLLoc
relocation rerun after the round-2 workflow fixes (upward pull, station reach, 80 km floor, tier U; D-B057), v5.2 =
the B5 tomoDD relative relocation (D-B053) of v5.1. Each version goes into the private Zenodo draft 23084158 as one
file, catalog_v5.zip (all versions, replaced at each version, as velocity_models.zip), and onto the atlas. Magnitudes
in v5.0 are the v4.1 Route A values (computed with v4 hypocentres); recomputation with the new hypocentres is STATUS
step 9. Note: the pick sets are also numbered ver5/ver6; "catalog v5.x" always means this event catalog.

### D-B059 Tier U keeps its v4 hypocentre in v5.0, flagged (adopted, 2026-11-24, PI; exception to D-B055 for v5.0)
Events NonLinLoc cannot locate (tier U, about 15,000, mostly <= 5 picks) keep their v4 hypocentre in v5.0 with
loc_source = v4, tier U and the above_surface flag (about 4,000 of them are above the ground or seafloor). The PI chose
this over blank hypocentres or dropping the rows, knowing it is an exception to D-B055; v5.0 is therefore flagged
"publishable: false" by b4_catalog.py, and stays in the private Zenodo draft and on the atlas with the flag shown.
Round 2 (D-B057) is to remove the copy of v4 hypocentres for v5.1.

### D-B060 B5 uses catalog differential times first; waveform cross-correlation times later (adopted, 2026-11-24, PI)
The whole-catalog B5 run (tomoDD-SE relocation-only, D-B053; frozen binaries D-B054; model frozen at the B4 model)
uses catalog differential times (tomodd.dt rules) now, as in the D-B048 test, where they moved the B4 locations
little. Waveform cross-correlation times (D-B040) are a second pass once waveforms are fetched. Driver on branch
tomo/b5 (worktree ~/wt_b5_full), notes/b5_relocation.md.

### D-B061 B5 weights S differential times like P (S weight 1.0) (adopted, 2026-11-24, PI; P-W1)
Root cause of the S misfit growth in the B5 run b5_v0.3.1 (notes/b5_s_mismatch.md): not a tomoDD vs NLLoc forward
difference (the two agree on differential times to a MAD of 2-5 ms) but the weights: dt.ct S weights carried the
D-B008 factor 1/4 (sigma S = 2 x P) and B5 fitted P at S's cost. Weighting test (notes/b5_weighting_test.md; 26
clusters in every region, 18 variants, station cross-validation and synthetics): S weight equal to P of the same
pick class gives held-out dt rms -6 % (P) and -11 % (S) against the 1/4 weighting (both phases better in 24 of 26
clusters, every region) and ~10 % smaller synthetic relative errors; 1.5 and 2.0 are equal within 1 %; 1.0 is the
rule. Implementation: params b5.tomodd.s_weight = 1.0 (WTCTS = s_weight / 0.25 with the present dt.ct weights).
D-B008 is unchanged for absolute locations (B4).

### D-B062 B5 keeps the production MAD re-weighting (adopted, 2026-11-24, PI; P-W2)
WRCT 8 then 6 x MAD, WDCT 10 km in sets 3-4 (params b5.tomodd.sets). Without the cuts held-out dt rms is 2 % worse
at every S weight; the looser 12/10 cut is 0.6 % worse (notes/b5_weighting_test.md).

### D-B063 S weights from the measured S/P residual ratio are not used (adopted, 2026-11-24, PI; P-W3)
Inverse-variance weights from the S/P MAD ratio of B4 dt residuals (1.02-1.69 by region) were worse than equal weights
on held-out data (+2.5 %) and synthetics (+1.8 % horizontal): the measured ratio includes B4 location error, which
moves S times about Vp/Vs times more than P.

### D-B064 B5 acceptance by station cross-validation (adopted, 2026-11-24, PI; P-W4; replaces the proposed P-S2)
Every B5 run is checked by station cross-validation on sample clusters of every region (b5_wtest.py accept RUN):
held-out dt rms of the adopted weighting must not exceed that of the D-B008 weighting (S weight 0.25) in either phase,
by region (median over the region's clusters). Misfit against B4 in-sample is not a criterion (B4 fitted the same
picks). Events above the surface are reported, never moved (D-B055). B5 for the catalog (v5.2) runs on v5.1.

### D-B065 Two checks before the v5.1 NLLoc relocation (adopted, 2026-11-24, PI)
Round 2 (data/tomo_v1/above_surface/above_surface_round2.html) found that the template's LOCGAU2 0.02 0.05 2.0
(model error growing with travel time) inside EDT_OT_WT acts as a pull toward short travel times (7 of 50 perfect-data
events above the surface with it, 1 without), and that the S arrivals of floor-held events are late relative to P, more
so with distance. Before v5.1: (1) rerun floor-held events, controls and the Hirao/Lange/Axial reference events with
LOCGAU2 off and with a constant model error, and choose the setting by those scores; (2) check the S picks of a few
pulled events on the waveforms (wrong picks or associations vs a Vp/Vs bias).

### D-B066 Five-pick events located with a 5-phase minimum, published as tier D (adopted, 2026-11-24, PI)
The 12,108 events with exactly 5 picks (the v4 minimum) were skipped by LOCMETH's 6-phase minimum and kept v4 positions.
From v5.1 the template's minimum is 5: round 2 located 12,044 of 12,089 tested, none above the surface, nearly all
tier D (one degree of freedom, sigma_z ~13 km, horizontal error ~27 km); events with 6 or more phases are unchanged.

### D-B067 Deep pass below 80 km with ak135 outside the tomography box (adopted, 2026-11-24, PI)
The model, time grids and LOCGRID stop at z' = 80 km, so well-recorded intraslab events at 66-107 km are rejected or
pinned at the floor. From v5.1, wide grids extend to z' ~121 km and events rejected at the bottom face or located at
z' >= 78 km get a deep second pass (round 2: 16 of 17 located at 78-107 km, controls within 0.35 km). Below 80 km and
outside the tomography box the velocities come from ak135, blended under the deepest model layer; deep-pass locations
are flagged. Events seen only by distant stations, which the same trigger would select, are flagged separately.

### D-B068 Solid surface from GMRT where available, earth_relief 01m elsewhere (adopted, 2026-11-24, PI)
Under 725 v5.0 events the GMRT multibeam seafloor is lower than earth_relief 01m (median 41 m, up to 0.5 km). From
v5.1 one merged surface (GMRT patches where available, earth_relief 01m elsewhere) defines the NLLoc topography floor
(conservative node minimum as in D-B056), the D-B055 above-surface test, and the water/rock boundary of the model.

### D-B069 NLLoc model error: constant 0.2 s, no LOCGAU2 (adopted, 2026-11-24, PI; result of the D-B065 test)
Test on 2,397 events of b4_iter1_v0.3.1 (/wd1/mdenolle_data/tomo_v1/above_surface/check_misfit/, README and
out/s06_table.md): with LOCGAU 0.2 0.0 and no LOCGAU2 (variant C02), Blanco minus Lange 2026 goes from +1.80 to +1.08 km
(bootstrap change -0.73 [-0.99, -0.48]; West Blanco +4.00 -> +1.74; Cascadia Depression -1.32 -> -1.98), Mount St Helens
is unchanged (+0.45 -> +0.47), 28 % of floor-held events leave the floor, Axial stays at 28-31 % within 2 km of the
seafloor. Costs: tier A-B 1,094 -> 1,045 in the samples; sigma_z at Axial 1.25 -> 1.63 km and at MSH 0.97 -> 1.29 km
(production used 0.05 s on short paths); 42 events (all tier C/D) more than 10 km deeper. NLLoc's EDT_OT_WT RMS is
weighted by the EDT probabilities, so compare fits with the unweighted RMS. v5.1 template: LOCGAU 0.2 0.0, LOCGAU2
removed; station terms recomputed with it in iter0.

### D-B070 Test a slower offshore S before v5.1 (adopted, 2026-11-24, PI; from the D-B065 waveform check)
Waveform check (/wd1/mdenolle_data/tomo_v1/above_surface/check_spicks/report.html): the S picks of floor-held events are
on the S onsets (bad picks explain 8 %, at most 22 %, of the S excess); confirmed S-P is a median 0.51 s longer than the
model's; implied path Vp/Vs offshore beyond 20 km 1.79-1.83 against 1.73-1.74 in the model; 84 % of the checked S nodes
are reverted to the start model (D-B051); the excess is mostly constant per event (+0.2 s), pointing to slow S near the
source (young ridge crust) or to epicentres on one-sided networks. Before v5.1: rebuild S grids for test stations with
offshore S about 4 % slower and with a high Vp/Vs shallow crust, and score as in D-B065; if it works, the fix goes into
the model as a new version before the v5.1 relocation.

### D-B071 Flag ANSS explosions and quarry blasts (adopted, 2026-11-24, PI)
326 of 1,700 onshore floor-held events (19 %, against 3.1 % of other onshore events) match ANSS explosions or quarry
blasts, for which a surface depth is right. v5.1 sets event_flag for events matched to an ANSS event of those types
(time and distance match), next to the Texada quarry flag; floor_limited is computed as before.

Also 2026-11-24 (PI): a separate check of the UW short-period stations TDL, ELK, LO2, SOS, whose P and S residuals drop
together by 0.1-0.3 s from November 2013 (timing or filter delay), before the v5.1 station terms.

### D-B072 Re-time the drifting analog picks from short reads around each pick; v5.1 uses them (adopted, 2026-11-24, PI)
UW timing check (/wd1/mdenolle_data/tomo_v1/checks/uw_timing/report.html): from 2013-10-22 14:48:30 UTC, picks on 34
UW analog short-period stations (+KOS to 2013-11-18; UO IRO, HUO, FRIS to ~2015-01) are early by up to 0.52 s (UO
~0.79 s) by the end of each UTC day: the channels run at 99.99939 Hz labelled 100 Hz, and elep_picker.py run_detection
reads a whole pnwstore day, filters, resample(100) and merge(fill_value='interpolate'), so a pick's time is the day
trace's start plus samples/100. PI: first verify on our own pnwstore data; then re-time every affected pick by reading
the waveform with ObsPy only around the pick (a short read keeps each MiniSEED record's header time; a whole-day read
accumulates the lag), not by a rate model. Corrected picks go into a new pick file with a flag column, used by the
v5.1 relocation (station terms re-estimated). Other products (pick tables on Zenodo, Track B tomography, the picker
code) are not changed for now.

### D-B073 Shallow oceanic crust: Vp/Vs >= 2.1 in the top 2.5 km below the seafloor offshore (adopted, 2026-11-24, under the PI's "go continuously 1 to 5"; PI may revise before v5.1 is published)
D-B070 test (/wd1/mdenolle_data/tomo_v1/above_surface/check_slow_s/, out/s16_runs_all_table.md; 2,397 events; constant
0.2 s model error; "w" = station terms re-estimated in the new model, as in production): V4 (offshore rock cells whose
centre lies within 2.5 km below the seafloor: Vs = min(Vs, Vp / 2.1)) raises Axial A-B events within 2 km of the seafloor
from 31 % to 86 % (92 % without re-estimated terms; median 2.47 -> 1.56 km below the seafloor: meets the >= 85 % target),
lowers floor-held events from 72 % to 46 % of the floor sample (13.1 % -> 8.5 % of all samples), raises tier A-B from
1,045 to 1,106; controls: median depth change 0, p90 1.15 km, 17 of 300 move > 2 km, RMS unchanged or lower; Mount St
Helens unchanged. Cost: Blanco minus Lange 2026 +1.08 -> +2.14 km if Lange's depths are below sea level (West Blanco
+1.74 -> +3.88, Blanco Ridge +2.06 -> +3.19, Cascadia Depression -1.98 -> -0.69); Lange's datum is not stated: if his
depths are below the seafloor (~3 km of water), V4 is the closest variant. At Blanco V4 also lowers floor-held events
(3.9 -> 1.0 %) and the unweighted RMS (0.219 -> 0.203 s). V2 (Vp/Vs 1.95) is milder (Axial 56 %, Blanco +1.53 km);
V1/V3 (S 4 % slower everywhere offshore) push Blanco ~5 km deeper: rejected. Implementation: params b4.shallow_crust
{vpvs 2.1, thickness_km 2.5} in b4_time_grids.py (field-level rule on the merged surface, D-B068; coast-scan offshore
mask of the test), checked on a full field build (v51_build/sc_test: P unchanged; every changed S cell within 2.5 km
below the merged seafloor at exactly the set Vp/Vs). The fields are model v0.3.1 plus this rule.

### D-B074 v5.1 wide-grid choices: no distance cap; near-seafloor S interpolation accepted (adopted, 2026-11-24, under the PI's "go continuously 1 to 5")
Wide verifier (/wd1/mdenolle_data/tomo_v1/v51_build/verify_wide/): wide-served S residuals trend with distance
(-0.41 s per 100 km; -0.8 to -1.1 s beyond 300 km), the same for well-recorded events, so from the model or the picks,
not the grids (wide minus fine and wide minus a whole-lattice reference show no trend). v5.1 keeps every arrival (no
distance cap): the EDT likelihood is robust to outlying arrivals, events located by distant stations only are flagged
far_only, and capping would leave many offshore events unlocated; the trend is a known limit to examine (far S picks,
upper-mantle S) before the next model version. Near-seafloor S at OBS stations: wide minus fine at real event positions
within 2 km of the seafloor has p95 0.046-0.061 s (max 0.23 s), from interpolating on 2 km nodes; far below the 0.2 s
model error of D-B069: accepted (1 km vertical wide grids would cost 246 GB).

### D-B075 Re-time every pick whose day trace drifts from its record headers, if the co-located test confirms the headers (adopted, 2026-11-24, under the PI's "go continuously 1 to 5"; implements D-B072)
Re-timing (/wd1/mdenolle_data/tomo_v1/checks/pick_retiming/, RESUME.md): verified on pnwstore (exact sample matches;
TDL 2014-07-13: 0.010 s at 00:30, 0.521 s at 23:30; data gaps reset the count). The listed epoch (D-B072) is re-timed:
87,301 picks (AIC onsets: catalog - onset -0.310 -> -0.010 s). The header scan found the same mechanism beyond the list:
UW analog EHZ channels before 2013-10-22 (opposite sign, typically -0.01 to -0.07 s/day; daily maximum error median
0.03 s, up to ~0.24 s in 2010), more UW analog stations (RER RVC LMW STW CPW GHW GMW MPO OSR PGO WPO SSO; OBC OCP OOW OSD
OTR +0.05-0.07 s/day), CC SEP SUG NED EHZ (+0.02 to +0.4 s/day), UO FRIS and HUO already in 2010 (~1.1 s/day), and
small sporadic cases. The PI's rule (time each pick from a short read, because a whole-day read accumulates the lag)
applies to every such channel-day, so v5.1 uses every correction (rule: a station-day is corrected when its record
headers and the sample count differ by >= 5 ms anywhere in the day; each pick gets its own record's header time),
PROVIDED the co-located test (tables/validation_colocated_slope.csv: pick differences against GPS-timed digital stations
LON, STD.CC, B202 regressed on the correction; slope ~ 0 after re-timing) confirms that the headers are right. If it
does not, v5.1 uses only the corrections of the listed epoch (epoch_class == 'listed' in corrections.csv). Not
re-timable: NC/BK (not in pnwstore), channels resampled from another rate (flag rate_not_100), off-grid picks (kept).
Result (2026-11-24 23:40, finish.sh): co-located slope test (tables/validation_colocated_slope.csv, pooled with one
intercept per pair-phase) listed: catalog -0.992 +- 0.007 -> re-timed +0.008 +- 0.006 (n 16,859); found: -1.000 +- 0.107
-> -0.000 +- 0.114 (n 6,293): the headers are right for both, so v5.1 uses ALL corrections. 218,809 picks corrected on
75 stations (listed 86,711, found 189,931 incl. in_fill; corrections.csv.gz, column applied); AIC onsets after the
onset: catalog - onset -0.264 -> -0.010 s (MAD 0.104 -> 0.020, n 673); 2,284,818 uncorrected rows byte-identical to
v4.1. Not re-timed, kept unchanged and flagged: 45,879 picks (off_grid 23,331, mostly OBS Z5/7D with small drift, and CC
SEP/SUG EHZ from 2014-01-18 on, whose picks are no longer on the 100 Hz grid; rate_not_100 22,541; error 7). v5.1 pick
file: /wd1/mdenolle_data/tomo_v1/checks/pick_retiming/Cascadia_picks_catalog_v4.1t.csv (md5 762f18e8f181eaaaa247d367c2d2c302; a2_make_obs.py
reads it: 2,503,381 picks of 172,342 events in 1,206 tiles; spot check HUO.UO event 41 P 0.772 s later).

### D-B076 Model v0.3.2 = v0.3.1 + the D-B073 rule, with no rock above the solid surface (adopted, 2026-11-25, PI)
PI 05:30: "Register v0.3.1 + D-B073 shallow-crust rule as v0.3.2"; PI 05:34: "We needed a surface fix as there are rock
velocity above the sea floor" (v0.3.1.nc: 22,500 offshore nodes above the merged seafloor with rock values, Vp median 4.78
km/s, 726 with P rays; 6,444 onshore above the ground). v0.3.2 (candidate; branch tomo/ensemble-v032 2609b7be,
b2_model_v032.py): same grid; int8 `medium` (0 rock, 1 water: Vp 1.5, Vs/VpVs NaN; 2 air: NaN) from the merged surface
(D-B068) at each node; D-B073 at offshore rock nodes within 2.5 km below the seafloor (8,739 nodes, VpVs 2.100);
Vp_tomography/Vs_tomography = v0.3.1; NLL grids md5-identical to the v5.1 production fields (field rule on the 1 km
lattice). nc md5 0487b11d; bundle velocity_models.zip md5 044f5c81 (to session -18 for the private draft). tomoDD users:
water/air nodes must not enter a tomoDD MOD (node vs field test and -18's S1: water nodes add up to 0.8 s S error);
rock-continued values match NLLoc to a few ms, as NLLoc's own time grids (rock_continued_1km); the surface acts as a floor
(D-B081 for tomoDD).

### D-B077 Re-invert v0.3.1 with the re-timed picks (v0.4.0); floor in the inversion after its results; ensemble on the final configuration (adopted, 2026-11-25, PI)
PI 05:36: "re-run v0.3.1 with the correct re-timed picks": v0.4.0 = the v0.3.1 configuration (B1/B1b selection,
weights, M0 d200 s480, four merged tiles, D-B049/D-B050/D-B051) with only the pick times from
Cascadia_picks_catalog_v4.1t.csv (D-B072/D-B075), no surface treatment; branch tomo/v040-retimed. PI 06:12: decide the
D-B081 floor in the inversion (v0.4.1, inversion binaries copied from the D-B081 freeze) after the v0.4.0 results. The
D-B030/D-B032 ensemble (PI 05:30 "start the ensembling") runs on the final configuration; its driver is built and tested
now (branch tomo/ensemble-v032) with dataset, M0 and tiles as parameters.

### D-B078 The B5 relative-relocation code is chosen on waveform cross-correlation data (adopted, 2026-11-25, PI)
PI 06:07 asked whether to reconsider GrowClust; 06:12 chose the comparison. Catalog differential times did not improve the
locations in any test (D-B048; b5_v0.3.1: cluster thickness ratio 1.00). Test on 3-4 clusters (Axial, Blanco, one
well-recorded onshore cluster) with D-B040 cross-correlation times: tomoDD relocation-only with the D-B081 floor vs
GrowClust3D on the NonLinLoc grids (no medium problem) vs NLL-SSST-coherence (Lomax & Savvaidis 2022, JGR 127,
e2021JB023190, doi:10.1029/2021JB023190); scored on synthetic planes, held-out stations and above-surface counts.

### D-B079 Catalog v6.0 = the relocation in the re-inverted model, with NonLinLoc's SSST upgrades; amends D-B058 (adopted, 2026-11-25, PI)
PI 06:12: "New version V6.0 and consider the NLL with the recent upgrades from 2022 with SSST corrections". The NonLinLoc
relocation in the re-inverted model (v0.4.x) is catalog v6.0, not v5.2; v5.2 stays reserved for B5 on v5.1 (D-B058). v6.0
considers NLL-SSST (source-specific station terms, smooth in source position) and the coherence stage of Lomax &
Savvaidis (2022) in place of the D-B006 static station terms. Not to be confused with the pick dataset "ver6".

### D-B080 Catalog bundle carries the pick file it was located with; atlas tests the second catalog against its own surface (adopted, 2026-11-25, session -18; implements D-B058 for v5.1; PI may revise)
* catalog_v5.zip: a version located with picks that are not in the Zenodo record carries them in its folder: v5.1 has
  Cascadia_picks_catalog_v4.1t.csv.gz (re-timed picks, D-B072/D-B075, md5 762f18e8 uncompressed, checked at build) and
  the re-timing corrections, README and report; the draft holds 100 files, so they go inside catalog_v5.zip.
* catalog_version.py pins the solid surface per version (surface_source: v5.0 earth_relief_01m, v5.1 merged), so a
  rebuild of v5.0 still reproduces its published CSV (md5 23781b52).
* Atlas (atlas/model-layer 3f661608): events without a hypocentre (loc_source none) are drawn in the v4 view only;
  the above-surface flag of the second catalog uses the catalog's surface_km (the atlas terrain has gaps and differs by
  ~30 m), and its depths are stored exactly (float32), so the atlas reports the catalog's own count (v5.1: 0).
* b4_acceptance.py bug fixed: above_surface.astype(bool) turned empty values (no hypocentre) into True, so v5.1's
  acceptance.md listed 623 tier U events "at the v4 position" above the surface; it now reports 0, and 623 without a
  hypocentre. Located counts were unaffected.

### D-B081 A local floor inside tomoDD for B5: NonLinLoc's floor, an update stops at it (adopted, 2026-11-25, PI: "I approve that you change the tomoDD source keeping track of all the changes we had to make")
Cause found by the S1 test (tomo/b5 b5_s1_fieldmod.py, run b5_v5.1_s1/diag/s1; 4 v5.1 clusters): tomoDD's calculated
differential times match the NonLinLoc v5.1 grids to a few ms with rock velocities above the surface (the node MOD, or
the 1 km field rock-continued, which is what NonLinLoc's own grids use at water and air nodes: FLUID_NODES =
rock_continued_1km), and get worse with water or air in tomoDD's model (JdF S MAD 15 -> 88 ms; the other session's
builder found the same on 2 km nodes). So the B5 events above the surface come from the missing floor (tomoDD's only
limit was one flat Air_dep per cluster, a median 1.6 km above the local surface), not from the velocity medium.
* Source change (new private freeze `/wd1/mdenolle_data/tomo_v1/src/tomoDD-SE_patched_2026-11-25`, binaries
  `bin/frozen_2026-11-25`, archive `archive/tomoDD-SE_patched_2026-11-25.tar.gz`; WARF: never in git or Zenodo): in
  `tomoDD-SE.f`, when a file `surface.dat` is in the run directory, an update that would put an event above the floor
  depth of the nearest floor node stops 1 m below it and is logged (`>>>Floor:`); the event stays in the relocation.
  Without `surface.dat` the program is unchanged (byte-identical results on 3 clusters; synthetic binaries same md5).
  Every change ever made to the package (the six FORMAT commas of D-B034/D-B054 and the four floor additions) is
  listed with reasons and checks in `CHANGES.md` of the freeze; `PATCH.diff` rebuilds the patched source from the
  pristine one.
* Floor = NonLinLoc's floor of the v5.1 runs (true frame, `reloc_v5/topo/topo_15s_cons_merged.bin`: D-B068 merged
  surface, exact 15 s cell minimum - 1 m), same nearest node, in tomoDD's rescaled frame (b5_relocate.write_floor);
  Air_dep moved to -1000 km (tomoDD tests it on the raw update and drops the event).
* Collect removes each cluster's centroid shift (D-B053), which can lift events: the floor is written offset by that
  shift (up to 3 runs per cluster until it holds in the final frame); where the runs have no fixed point (most of the
  cluster on the floor), the vertical shift is limited to the largest that keeps every event at or below the floor
  (cluster-level datum, recorded as anchor_z_limited_km; no event moved on its own).
* New catalog columns: b5_floor_hit (the update hit the floor in the final run), b5_floor_limited (ends within 5 m of
  the floor), as v5.1's floor_limited.
* Test (4 v5.1 clusters, catalog dt, node MOD v0.3.1; tomo/b5 3f910802): above the surface 76 -> 0, events dropped as
  air quakes 922 -> 0, relocated 12,291 -> 13,202, dt misfit in the NonLinLoc grids unchanged by the floor. Axial
  settled in 3 runs (469 events end on the floor); JdF ridge c000032 needed the limited anchor (44 m, 59 on the floor).
* Scope: B5 relocation-only runs. Whether the floor is used in the tomography inversion waits for v0.4.0 (D-B077).
  B5 production waits for the D-B078 comparison, in which tomoDD + this floor is one of the three codes.

### D-B082 Model v0.4.0 (v0.3.1 re-inverted with the re-timed picks) is the base model (adopted, 2026-11-25 07:59, PI)
v0.4.0 (D-B077; branch tomo/v040-retimed; registered intermediate; report /wd1/mdenolle_data/tomo_v1/v040_retimed/report/):
the v0.3.1 configuration with only the pick times of Cascadia_picks_catalog_v4.1t.csv (65,562 of 754,710 B1b picks re-timed,
59 stations; 33,976 by > 0.02 s, 11,975 by > 0.3 s). At the re-timed land stations P rms falls 0.246 -> 0.222 s (M0), 0.222
-> 0.187 (Oregon), 0.225 -> 0.192 (Washington), and their time-of-day residual slopes go from -0.15..-0.31 s/day to about
+0.02..+0.08. Resolved shallow onshore Vp (1-9 km) changes by 0.34-0.77 % rms against a numerical noise floor of 0.01 %
(real); resolved nodes at 15-29 km (mostly the Blanco tile at smoothing 20) change by 0.86-1.0 %, inside their noise floor
(0.76-1.06 %; a 1e-6 s perturbation also moves 5.7 % of Blanco's events by > 1 km). Smoothing rule choices unchanged (480).
The B1 pick QC stays as in v0.3.1 (812 of 854,465 picks would change status with the re-timed times; not redone).

### D-B083 v0.4.1 = v0.4.0 with the D-B081 surface floor in the tomography inversion (adopted, 2026-11-25 07:59, PI; follows D-B077)
M0 and the four merged tiles are re-inverted from the v0.4.0 inputs with tomoDD's event updates floored at the local solid
surface (D-B081: surface.dat from the merged surface D-B068, an update stops 1 m under it, the event is flagged, not removed),
using inversion binaries built from the D-B081 freeze after a byte-identity check without surface.dat. Velocities above the
surface stay rock-continued during the inversion (water/air nodes harm tomoDD: v0.3.2 node-vs-field test, -18's S1). The
product follows D-B076 (medium, D-B073 node rule, Vp/Vs_tomography, NLL grids with the field rule). The ensemble's real
phase (D-B077) runs on the v0.4.1 configuration.

### D-B090 Correct station clock drift in the picks for catalog v6.0, with a reusable pick-timing toolkit (adopted, 2026-11-25 08:44, PI)
PI: "we might as well do this correction: Correcting the MH07/MG07 picks for v6.0, and we will probably have to do that for
other west coast picks that we had in another project, so generate a product that can be reused by human and agents".
The CC-dt work for D-B078 (/wd1/mdenolle_data/tomo_v1/cc_dt/qc/clock_epochs.csv, tomo/cc-dt 2d033ec6) found two free-running
clocks in spring 2016: MH07.XD drifting +8.35 +- 0.28 ms/day from 2016-02-06 (+- 2.4 d) to about +0.80 s at its data restart
2016-05-12T05:09:09, and MG07.XD -4.40 +- 0.59 ms/day from 2016-02-20 (+- 9.3 d) to about -0.34 s at 2016-05-08T07:57:28
(record headers carry no timing-quality information). Header errors cannot be fixed by the D-B072/D-B075 re-timing. v6.0 uses a
pick file with these drifts removed (picks corrected by the fitted clock model, flagged and kept, never dropped), after a
scan of every station for similar clock problems, each candidate confirmed by a person before it is applied. The detection,
modelling, correction, re-timing (D-B072/D-B075) and reporting steps become one documented toolkit with a command line, an
HTML review report and an agent instruction file, so the same procedure can be run on other pick datasets. Numbering: this
session uses D-B090..D-B099 from here on; session -18 continues from D-B084.

### D-B091 Run the Route A magnitude station-term inversion to convergence and recompute the v4.1 and v5.1 magnitudes (adopted, 2026-11-25 10:24, PI)
Found in the v5.1 magnitude fix round (branch analysis/v51-mag cd0334d6, workflow/05_magnitude/v51_phase19_convergence.py):
phase19's LSQR (damp 1e-3) stops at iter_lim 3000 without converging (istop 7) in v4.1 (the paper's magnitudes) and v5.1.
Run to convergence (4,863 iterations, istop 2), final ML moves by Blanco -0.68, JdF ridge/plate -0.51, Gorda, Mendocino and
offshore forearc -0.28, Explorer -0.08, Axial -0.04, onshore +0.01, with the residual norm almost unchanged (268.37 -> 267.86):
the picks only weakly tie the offshore level to the onshore network. The converged solution agrees better with both outside
references: ComCat ML anchor gaps Blanco +0.59 -> +0.10, Gorda +0.33 -> +0.02, Mendocino +0.54 -> +0.26, anchor std 0.230 ->
0.176; offshore ML - tensor Mw (Mw 3-4.5) +0.26 -> -0.01. Both the v4.1 (paper) and v5.1 magnitudes are recomputed with a
converged solver that checks istop, together with a map of how strongly each offshore deployment is tied to the onshore
network; Mc, b and every paper figure or number that uses offshore ML are updated (manuscript: bullets only).

### D-B092 Prepare the catalog v6.0 relocation now: v0.4.1 travel-time grids and NonLinLoc SSST (adopted, 2026-11-25 10:24, PI; implements D-B079)
Build the travel-time grids of model v0.4.1 (D-B083; field rule, merged surface, wide and deep grids as for v5.1) and implement
and test NLL-SSST (source-specific station terms, Lomax & Savvaidis 2022) against the D-B014/D-B069 static station terms on a
few clusters. Picks: Cascadia_picks_catalog_v4.1tc.csv (D-B090; MH07/MG07 corrected). The full relocation runs after the PI's
review of the other clock-candidate epochs; the location-review flags are applied when the catalog is built.

### D-B093 Catalog v6.0 station terms: static terms plus the NLL-coherence stage, with waveform cross-correlation for all families; use the whole machine (adopted, 2026-11-25 13:12, PI)
SSST test on the four D-B078 sets (v5.1 grids, /wd1/mdenolle_data/reloc_v6/ssst_test/g51/; fit of the CC differential times,
median per pair, ms): static / best SSST step / static + coherence = Axial 12.3 / 13.5 / 11.2; Mount St Helens 17.2 / 16.9 /
10.6; Blanco 24.3 / 23.2 / 24.3; JdF 39.0 / 35.7 (16-8 km) / not applicable (too few compact pdfs). SSST pushed Mount St
Helens deeper against Hirao et al. 2025 (+0.91 -> +1.16 to +1.59 km) and degraded Axial at every step; static + coherence
kept the depths (+0.95 km) and brought repeater pairs to 74 m (Axial, MSH). No event above the surface in any arm. v6.0
therefore keeps the static station terms of v5.1 (D-B014/D-B069) and adds the coherence stage (NonLinLoc 7.1.07,
LOCPOSTERIOR OCT_TREE stacking; Lomax & Savvaidis 2022) for events with waveform-similar neighbours, which needs CC
differential times for every clustered family (D-B040), not only the test sets. PI: "use all resources you can while our
jobs are running - we are the only one using the machine today": the per-session process caps of today are lifted, subject
to keeping free memory (grid chain raised from 12 to 36 processes at 13:13).

### D-B094 Real-data ensemble on v0.4.1 with velocity uncertainties inflated by the calibration, rounded up (adopted, 2026-11-25 15:37, PI; amends D-B030, D-B077)
Synthetic calibration (ensemble_v0.3.2/synth/coverage.md, 102 members merged): hypocentres calibrated in every tile and
coordinate (68 % coverage 0.70-0.73, 95 % 0.95-0.96); Vp/Vs calibrated (0.75 / 0.96); Vp and Vs too narrow on resolved
nodes (Vp 0.565 / 0.849, rms z 1.28; Vs 0.581 / 0.863, rms z 1.22), as the f0 diagnostic predicted (each member misses the
same 3-5 % of v0.3.1's structure at Blanco and Mendocino; the 3 % prior does not cover it). The D-B030 all-items rule failed
(exit 2). PI: run the real phase on v0.4.1 (D-B083) and calibrate by inflation, "but round up because that's still a bit too
narrow": the Vp and Vs posterior spreads (std and percentile half-widths about the median) are multiplied by factors taken
from the synthetic members as the larger of the factors that bring the 68 % and the 95 % coverage of the resolved nodes to
nominal, rounded up to the next 0.05; hypocentres and Vp/Vs are not inflated. The values and their derivation are recorded
in the ensemble note and the product attributes. The v0.3.2-configuration calibration is accepted for v0.4.1 (P-E11).

### D-B095 Catalog v6.0 station terms: NLL-SSST + coherence, stopping distance set by a confirmatory check (adopted, 2026-11-25 15:51, PI; amends D-B093)
Independent-cluster test (branch reloc/v6-termtest 07b45252; /wd1/mdenolle_data/reloc_v6/termtest/; decision rule written before
scoring): on three clusters sharing no event with the D-B078 sets (Puget 1,000, Mendocino 2015 sequence 600, western Blanco 2012
swarm 1,200), SSST stopped at 2 km + coherence (B) beat static + coherence (A) on held-out stations (session -18's fold scorer,
no leak) in all three, P and S: MAD P 85 -> 59, 67 -> 56, 149 -> 107 ms; S 141 -> 90, 118 -> 88, 264 -> 164 ms (95 % bootstrap
intervals exclude 0); CC fit better in 3/3; depth closer to Lange 2026 at western Blanco (median |dz| 2.11 -> 1.52 km), ties
elsewhere; 0 events above the surface in every arm. Agrees in direction with -18's D-B078 four-set result. v6.0 uses NLL-SSST
(Loc2ssst, CharDist schedule 9999 -> 16 -> 8 -> 4 [-> 2] km) followed by the coherence stage, instead of D-B093's static terms. A
post-hoc hint (4 km stop better than 2 km at Puget and Mendocino; 16 km at western Blanco) is checked on two further independent
clusters with the same protocol before the full run; the stopping distance with the better held-out score is used.

### D-B096 Catalog v6.0 SSST schedule stops at 4 km (9999 -> 16 -> 8 -> 4 km), then coherence (adopted, 2026-11-25, by the D-B095 rule written before scoring)
Confirmatory test (branch reloc/v6-termtest 8489f8cc; /wd1/mdenolle_data/reloc_v6/termtest/score_stop/; rule written into
RESUME.md at 15:55 before any run): two further independent clusters (Strait of Georgia 700 events; 2014 M6.8 Gorda sequence 800
events). Held-out MAD P + S with coherence, mean of the two: 16 km 81.0, 8 km 78.4, 4 km 76.8, 2 km 80.2 ms; paired bootstrap 8 km
- 4 km +1.6 [0.3, 2.7] ms excludes 0, so 4 km is kept. Georgia lowest at 4 km on P and S; Gorda flat between 8 and 4 km. 0 events
above the surface in every arm; depths indistinguishable between stops. The coherence stage helped where it relocates many events
(Puget, Georgia: P -15 ms), was neutral where it relocates few (Gorda, western Blanco) and hurt at the Mendocino 2015 sequence;
v6.0 QC reports the held-out effect of coherence by region. Catalog scale: Loc2ssst's LSSTATIONS line is limited to 1,000
characters, so station lists are split across instances.

### D-B097 Run catalog v6.0 now; the Mount St Helens station issues and the other clock candidates wait for a later version (adopted, 2026-11-25 16:58, PI)
PI: "Can we just keep going and leave the Mount Saint Helens stations for later?". The full v6.0 relocation (model v0.4.1, D-B083;
picks Cascadia_picks_catalog_v4.1tc.csv with only the MH07.XD/MG07.XD clock corrections, D-B090; D-B096 SSST schedule + coherence)
starts as soon as the v0.4.1 wide grids and the family CC times are complete. Deferred to a later version (v6.1): the weekly
artificial signal on the analog UW channels near Mount St Helens (HSR, EDM, STD.UW; likely false deep events, waveform review P1),
the 129 other clock-candidate epochs (review_candidates.csv) and the location-review flags; v6.0 carries the automatic review
indicators as columns but applies no reviewer flag it does not have.

### D-B098 Catalog v6.0: no coherence relocation in the Mendocino region (adopted, 2026-11-25 20:35, PI; amends D-B095, D-B096)
PI answer "Skip at Mendocino" to: the held-out tests show the coherence stage helps at Axial (P -10 ms), Mount St Helens (-21),
Puget (-7) and Georgia (-15), does nothing at Blanco, JdF and Gorda, and hurts at the 2015 Mendocino sequence (P +8 ms, S +20 ms).
In v6.0, compact events (Len3 <= 5 km) whose catalog v5.1 region is "Mendocino" (a box on the v4 epicentre, 39.5-40.5 N,
128.1-123.5 W; 24,644 events in v5.1) are not relocated by the coherence stage and keep their SSST 4 km (it4) location. They can
still be stacking partners of events outside the region. Code: reloc/v6-prep 5596e49e (b4_v6_reloc.py cmd_coh, override
V6_COH_SKIP_REGIONS; catalog column coherence_skipped_region; coh/coherence_skipped_region.csv). Provisional: it rests on one
Mendocino test cluster; the acceptance report states it, and v6.1 can revisit it with a second Mendocino test.

### D-B099 Model v0.4.2 = v0.4.1 without self-paired differential times, with the patched tomoDD; ensemble and synthetic calibration rerun before registration (adopted, 2026-11-26 06:27, PI; amends D-B083, D-B094)
Diagnosis of the four failed real-ensemble members (2026-11-25 20:55-22:19; ensemble_v0.4.1/diag_failures/):
(1) tomoDD exit 139 in about 3 % of members (real r002, r049; synthetic s034, s060, s089): sph2car in tomoDD's
transform_r_gfortran.c takes sqrt(d2^2 - z^2) with z rounded to float, which goes negative for ray nodes within a few metres
of the vertical axis through the tile centre; the NaN node then indexes ixloc(int(NaN)) in vel3. Deterministic per member; no
silent cases. Patch: the algebraically identical stable form (d3 sin del; atan2 in car2sph) only where the old expression
leaves its domain; same bits elsewhere (r002, r049 first iterations byte-identical, then all 12 iterations run).
(2) Self-pairs in dt.ct: b2_tomodd_inputs.diff_times dropped column 0 of the cKDTree query as "self"; with two events at
identical hypocentres the twin can come first, so an event is paired with itself. tomoDD reads C1 == C2 as an absolute time
with travel time 0 s (weight x10), which pulls the event 10-31 km away. 8 events: washington 6 (28514, 40700, 53148, 55170,
80094, 94266), mendocino_gorda_c 1 (156844), blanco 1 (81324). Present in the deterministic v0.4.1, all ensemble members and
the v0.3.2 synthetic calibration; r017 failed on it (linearised residual -30 s overflowing tomoDD.res). Without them: Vs at
29 km under the Vancouver Island cluster 3.51 -> 4.06 km/s, 1 Vp and 11 Vs nodes change by > 0.05 km/s.
PI chose: fix the builder (tomo/ensemble-fix 53a3b868) and adopt the patched tomoDD (new freeze outside git); re-invert the
three affected tiles as v0.4.2; rerun the ensemble on v0.4.2; then redo the synthetic calibration on the fixed configuration
and register the ensemble only once the inflation factors are confirmed (updated if they move by more than 0.05). Catalog
v6.0 stays on v0.4.1 (local difference; stated in its README). B5 code (b5_common.diff_times) has the same bug (session -18
told 2026-11-25 22:20).

### D-B100 Register catalog v6.0 as built; its Axial depth bias from the SSST passes is stated and fixed in v6.1 (adopted, 2026-11-26 08:29, PI)
v6.0 (catalog_b4_v6.0.csv md5 ae77ad3c66aa6fbaa48528660a1c09ec, finished 2026-11-26 08:05; acceptance
reloc_v6/catalog/acceptance_v6.0.html): 172,182 located, 0 above the surface, floor-limited 3.3 % (v5.1 5.1 %), D tier 32,935
(v5.1 43,032), median rms 0.076 s (v5.1 0.122). It fails the Axial depth target: tier A-B within 2 km of the seafloor 66.1 %
(v5.1 81.0 %, target 85 %). Cause, by pass: it0 (no terms) 82.7 %, it1 76.3, it2 72.7, it3 68.8, it4 65.9 % (median below
seafloor 1.63 -> 1.85 km); the SSST terms trade off with depth. Median depth shift it4 - it0 (tiers A-C): Axial +0.22 km,
Puget/Georgia +0.29, Mendocino +0.17, Blanco +0.15, Gorda -0.22, forearc -0.15. The D-B095/D-B096 tests scored held-out CC
differential times (relative fit), which cannot see a depth shift common to a cluster. PI: register v6.0 as is in the private
Zenodo draft with this bias stated in its README; for v6.1, test station-term recipes on absolute depth as well (Axial vs
Waldhauser et al. 2020, Blanco vs Lange et al. 2026, Mount St Helens vs Hirao et al. 2025), together with the D-B097 deferrals.
Numbering: this session takes D-B100..D-B109 (D-B084..D-B089 stay reserved for session -18).

### D-B101 Clean up the private Zenodo draft: slim velocity models with v0.4.2, fault surfaces v1 instead of v0, amplitude and PickBlue parts packed into zips (adopted, 2026-11-26 08:58, PI)
Draft 23084158 was full (100/100 files, 6.7 GB). PI: "consider cleaning the zenodo especially for files that won't be reused
(since our reproducibility statements with the reports can reproduce them)"; chose all three steps:
(1) velocity_models.zip (672 MB; 958 MB of its content were the v0.3.2 NonLinLoc grids, rebuilt from the model by
b4_time_grids) replaced by the registered model netCDFs v0.1.0 to v0.4.2 with provenance, registry and a README on rebuilding
the grids (no zarr copies, no grids); (2) the eight fault surfaces v0 files removed (superseded by fault surfaces v1, one zip);
(3) the ver5/ver6 amplitude parquet parts and the PickBlue pick parts packed into one stored zip per set (data unchanged:
recomputing them takes days of waveform processing). Picks, catalogs and READMEs stay. Every replacement is uploaded and
md5-checked before the files it replaces are deleted; local copies are kept. The draft stays private (no publish).

### D-B084 B5 relative relocation = NLL-SSST-coherence (adopted, 2026-11-25, PI, in session -18; from the D-B078 comparison)
Fair held-out test on 4 sets (axial, blanco, msh, jdf; every code started from NonLinLoc relocated without the held-out
stations; tomo/b5 notes/b5_code_comparison.md, data/tomo_v1/b5/cmp/report.md): NLL-SSST-coherence has the smallest
tails and is best where data are sparse (Blanco, offshore); tomoDD + the D-B081 floor has the sharpest cluster cores
(Axial, Mount St Helens, JdF); GrowClust3D is out (largest tails, events above the surface). The first round's tomoDD
lead came from starting at the v5.1 positions, which used the held-out stations. The PI chose NLL-SSST-coherence. Its
schedule was then fixed on independent clusters by the other session: SSST 9999 -> 16 -> 8 -> 4 km and coherence
(D-B095, D-B096; Mendocino without coherence, D-B098), which is also the v6.0 recipe, so B5 and v6.0 share one code.
tomoDD + floor (D-B081) stays available as a cross-check for dense clusters; it gives no catalog column. Open for the
PI: whether v5.2 (B5 on v5.1, D-B058/D-B079) is still wanted now that v6.0 applies the same code in the re-inverted
model.

### D-B102 Each catalog carries magnitudes computed on its own hypocentres: v5.1 takes the converged v5.1-hypocentre table (adopted, 2026-11-26 13:33, PI; amends D-B091)
Independent review of PR #49 (catalog v6.0 bundle and converged v5.x magnitudes): the v5.1 bundle took M from the converged
v4.1 table (v4 hypocentres), while v6.0 takes it from the converged v5.1 table (v5.1 hypocentres), so 126,808 of 130,769
events differed between the two bundles (median |dM| 0.023, p95 0.26, max 2.14). PI: v5.1 switches to the v5.1-hypocentre
converged magnitudes (as v6.0); catalog_v5.zip is rebuilt once more (session -18) together with the six minor review fixes
(checks in magnitudes: catalog mode, 900003 label, docstring, v6.0 tier pointer, final zip md5 in summaries, upload note).
PR #49 merged as is (f7a87b11); the fixes come as a small follow-up PR.

### D-B103 Catalog v6.1 station terms: NLL-SSST stopped at 16 km, then coherence; near-surface Vp/Vs to be corrected in the model next (adopted, 2026-11-26 14:58, PI; amends D-B096)
Pre-registered depth test (rule written 13:09, before any run; reloc/v61-depth-test b5bc25eb; report
/wd1/mdenolle_data/reloc_v61/depth_test/report_depth_test.html): Axial (Waldhauser 2020), Mount St Helens (Hirao 2025),
western Blanco and Gorda Depression (Lange 2026); ten arms (no terms, static, SSST 16 km, SSST 4 km, null-space-free SSST,
each with and without coherence); out if held-out CC MAD is worse than the best by > 5 % (95 % paired bootstrap), then the
smallest mean |depth offset| wins. Only ssst16_coh passed the held-out gate everywhere (ssst4_coh, the v6.0 recipe, fails at
the Gorda Depression: P +23 ms [+8, +39], S +49 ms [+17, +79]); depth score D = 2.02 km (v6.0 recipe 2.35). Root cause of the
v6.0 depth drift: the station-term/hypocentre null space (Pujol 1988) - the term common to an event's S arrivals is nearly
the same unknown as depth (r = -0.94); Loc2ssst absorbs the S-P misfit of the first pass (Axial caldera S terms -40 to -62 ms
relative to P) and events drift deeper with each pass (Axial +0.22, Puget +0.50, Blanco +0.44 km medians). Removing that
common term outright over-corrects (21 % of Axial events on the floor), so part of it is a real near-surface Vp/Vs error of
the model. PI: v6.1 uses SSST 9999 -> 16 km + coherence on the whole margin (D-B098 unchanged); next model task: correct
near-surface Vp/Vs where the terms need large common S corrections (Axial about -60 ms, Puget about -150 ms), so a later
version can meet the Axial depth target (the 16 km stop gives about 73 % within 2 km at catalog scale; target 85 %).

### D-B104 Catalog v6.1 is located in model v0.4.2; paper figures and the atlas show the latest model only, in colourblind-safe colour maps; the atlas Mc map follows each catalog (adopted, 2026-11-26 15:30, PI)
PI: "We need to show the latest model only. The color map should be very colorblind-friendly but very beautiful ... we'll
submit this to Science Advances ... Make the atlas only show the latest MC or adjust the MC for each of the catalogs that are
shown. For the v6.1 we'll use the latest v042." (1) v6.1 travel-time grids are built from v0.4.2 (amends the v6.1 plan's open
choice); recipe D-B103. (2) Paper model figures show v0.4.2 only (published models may still appear as comparison); velocity
colour maps change from matplotlib "seismic" (the earlier atlas choice) to perceptually uniform, colourblind-safe scientific
colour maps (Crameri), checked under simulated colour-vision deficiency; the atlas model layer takes the same maps.
(3) Mc grids are computed on each catalog's own hypocentres and magnitudes (v5.1, v6.0; D-B102), so the atlas Mc layer follows
the catalog shown.

### D-B105 Magnitudes on the catalog's own hypocentres are computed for v6.1 (v6.0 keeps the v5.1 values); Mc maps exclude non-earthquakes for every catalog (adopted, 2026-11-26 15:42, PI; amends D-B102)
The Mc maps on each catalog's own hypocentres (D-B104; analysis/mc-maps-per-catalog ba9fa538) showed that v6.0 carries the
converged magnitudes of the v5.1 hypocentres, so D-B102's "own hypocentres" holds for v4.1 and v5.1 only. PI: compute the
converged Route A magnitudes (exact phase19 solver) on the v6.1 hypocentres as part of the v6.1 build; v6.0 keeps the v5.1
values, as its README states. The v4.1 Mc maps (and so the paper's Mc figures) kept blasts and explosions; removing them
changes 368 cells by >= 0.15 (range -1.0 to +0.7) and drops 170 cells in v6.0. PI: Mc maps exclude events flagged as not
earthquakes (event_flag) for v4.1, v5.1 and v6.0; the paper's Mc figures and the numbers they report are regenerated.

### D-B106 The paper clustering also leaves out the events flagged as not earthquakes (adopted, 2026-11-26 16:01, PI; extends D-B105)
The Mc maps leave out the 3,298 events flagged as quarry blasts or explosions (D-B105), and the v6.0 clustering already left
them out; the paper's v4.1 clustering (Table S5, Text S6, Figs. 5-6) still counted them. PI: same rule everywhere - rerun the
v4.1 clustering without the flagged events, regenerate Table S5 and Figs. 5-6, and list the changed numbers as manuscript
bullets, in the same PR as the Mc change (#59).

### D-B107 Paper framing: fault-zone structure and seismicity style at the plate boundaries; no full-size velocity-model maps (adopted, 2026-11-26 16:05, PI)
PI: "Figures in the paper will focus on the velocity model that is close to the fault ... just a fault zone structure and
seismicity type of paper. We don't need full-size velocity model plots. We will focus on analyzing the difference in the
seismic structure and seismicity style at the various plate boundaries." The model figure candidates of D-B104 (M1 overview
maps, M2 margin-normal sections) are not paper figures; the gallery and the atlas stay for exploration. Paper model figures
show velocity structure only near the faults where it is resolved, set against the seismicity style (clustering, b and Mc,
depth extent, fault surfaces) of each plate boundary; a feasibility check of which boundaries the model resolves comes first.

### D-B108 Run catalog v6.1 tonight with the computational fixes; clock corrections and review flags go to v6.2; Mount St Helens analog-signal events are flagged in v6.1 (adopted, 2026-11-26 16:09, PI)
v6.1 = model v0.4.2 grids (D-B104), SSST 9999 -> 16 km + coherence (D-B103), no coherence at Mendocino (D-B098), converged
magnitudes on the v6.1 hypocentres (D-B105); launched automatically when the grids finish (~19:30, about 6 h). The 129
clock-candidate epochs and the 1,512-event location-review flags wait for the PI's review and go into v6.2. A flag list of the
likely false events from the weekly artificial signal on the analog UW channels HSR, EDM and STD near Mount St Helens
(Wednesdays about 11:30-13:00 local) is built with waveform evidence before the catalog stage; v6.1 carries it as event_flag
(flag only; no event deleted).

### D-B109 Paper plan: seismicity style leads, velocity structure as plate-boundary-scale context; everything rerun on catalog v6.1 (adopted, 2026-11-26 19:53, PI; implements D-B107)
Feasibility study (analysis/plate-boundaries cecab0a5; reports/plate_boundaries_plan.html): 19 segments by boundary type. The
model resolves the Blanco transform, Mendocino fault zone, Gorda plate, triple junction, Gorda slab, Puget, Mount St Helens and
the Cascades at 40 km scale only (finest checkerboard cell near every fault 40 km; most near-fault nodes pass on DWS alone);
Axial, Endeavour and Explorer have no tomography tile. Of 105 depth-matched contrasts, 34 exceed 2 sigma of the 100 members
(Mendocino fault zone lower Vs -0.11 km/s, 4.4 sigma; Blanco none above 2 sigma; Vp/Vs only along the Cascade arc). Seismicity
style separates boundary types more clearly (swarm share Axial 31 %, Mount St Helens 38 %, Blanco 24 %, Gorda Ridge 21 % against
<= 3.4 % at the Mendocino fault zone, Gorda plate, triple junction, Gorda slab; b 0.76-1.44); the bottom of the Gorda-slab
seismicity follows the 7.5 km/s level (rho 0.52, p 0.001). PI: adopt the plan - six main figures (plate boundaries and
feasibility; seismicity-style fingerprint; fault geometry per boundary; fault-normal sections with the ensemble 1 sigma for the
resolved segments; structure versus seismicity; temporal character), the rest supplementary - and rerun it on catalog v6.1:
fault surfaces refit on v6.1, the circularity (synthetic) control before interpreting contrasts, a calibrated Vp/Vs uncertainty.

### D-B085 Catalog v6.1 is registered with the Axial depth limit stated; the shallow Vp/Vs fix goes to v6.2 (adopted, 2026-11-27 06:38, PI, in session -18)
v6.1 (D-B103, D-B104, D-B105, D-B108) passes every acceptance check except the Axial depth target: 73 % of the 12,584 tier
A-B Axial events are within 2 km of the seafloor (target 85 %; v6.0 66 %, v5.1 81 %). The Axial events sit in a narrow
depth band (median 1.79 km below the seafloor, 90th percentile 2.25 km), so the miss is a systematic bias of about
0.2-0.4 km, not a scatter problem. Cause (D-B103): the trade-off between station terms and depth, plus a real near-surface
Vp/Vs error. Axial has no tomography tile (D-B109), so the model there is the start model; the fix needs a local shallow
model. PI: register and upload v6.1 now with the limit stated in its README; the Axial (and Puget) shallow Vp/Vs
correction goes into v6.2 with the clock epochs and the review verdicts (D-B108). Done: catalog_v6.zip 1c87dc0a
(v6.0 + v6.1) on the private draft 23084158, v6.1 CSV md5 1cd909b5; PR #62 (catalog/v6.1).

### D-B110 Caveats become stated limitations in the paper; fixes wait for v6.2; the whole chain must be rerunnable end to end (adopted, 2026-11-27 09:09, PI)
PI: "All caveats can be written in terms of limitations in the paper, keep next updates for v6.2. make sure the operational
aspect can rerun the whole thing from earthquake relocation -> near source tomography -> relocation -> clustering --> fault
trace fitting > magnitudes calculation with Mc and b value in each region -> analys of swarms behavior -> explore
relationships between structure and seismic characteristics -> validate seismicity, faults from existing networks -> new
science of analyzing offshore plate boundaries from ridges to transform to subduction zones". (1) Every known caveat (v6.1
acceptance, depth test, ensemble calibration, plate-boundary feasibility, Mount St Helens flags, PR #60/#61 reviews) is
written as a manuscript limitation bullet (data/paper_plan/limitations_bullets.md); nothing is fixed in v6.1. (2) The fixes
and open items go to a v6.2 backlog (workflow/10_tomography/notes/v6_2_backlog.md). (3) One documented driver reruns the chain
in dependency order: relocation, near-source tomography and ensemble, relocation on the model with magnitudes on its own
hypocentres, Mc and b per region, clustering, swarms, fault fitting, structure versus seismicity, validation against existing
networks and published catalogs, plate-boundary science; catalog bundling, Zenodo upload and atlas deploy stay manual, gated
steps. Clustering, swarm statistics and b need the magnitudes and Mc, so they follow the magnitudes stage. Session -18 keeps
D-B085..D-B089; this session uses D-B110..D-B119.

### D-B111 Paper stance on three limitations; the D-B109 paper analyses are done now on catalog v6.1 (adopted, 2026-11-27 09:36, PI)
(1) Deep events under Mount St Helens are not interpreted (non-earthquakes remain beyond the D-B108 pulse flags); claims about
individual earthquake families only for large sequences (families shift between catalog versions); the link between the
bottom of the seismicity and the 7.5 km/s level is claimed for the Gorda slab only (data/paper_plan/limitations_bullets.md,
PR #65). (2) The D-B109 analyses (fault surfaces refit, clustering, Mc maps and plate-boundary metrics on v6.1, the
circularity control for structure contrasts, the Vp/Vs uncertainty) are paper work on the registered catalog v6.1 and are done
now; only catalog fixes wait for v6.2 (D-B110). The v0.4.2 synthetic calibration found Vp/Vs calibrated without inflation
(68 % / 95 % coverage 0.68 / 0.97), so Vp/Vs uses the raw ensemble spread.

### D-B112 Null-truth circularity test for the plate-boundary structure contrasts (adopted, 2026-11-27 10:05, PI)
The D-B111 circularity control (analysis/plate-boundaries 136836d5; rule pre-registered 09:38:33) compared recovered and true
contrasts in the 100 v0.4.2 synthetic members: 36 of 105 contrasts survive both 2 sigma of the real ensemble and the 95th
percentile of the spurious-contrast spread (Mendocino fault zone lower Vp -0.08 and Vs -0.11 km/s in its seismic zone; Gorda
plate, triple junction, Gorda slab, Puget, arc; none at Blanco; no Vp/Vs contrast on an oceanic boundary). Those members all
invert one truth that carries the contrasts, so a surviving contrast is "recoverable if real", not shown free of coverage
artifacts. PI: run a null truth now - a model with the fault-zone contrasts removed (depth-layer means within 45 km of the
segments), synthetic data from the frozen tomoDD-SE_syn, about 20 members through the five stages (~7 h on 6 processes), with
the rule written before scoring; a contrast that the null truth reproduces is not claimed.

### D-B113 Plate-boundary segments: Gorda Ridge events misassigned to the Gorda plate; fix the ridge axis, not the buffer (adopted, 2026-11-27 13:13, PI)
PI (map of the v6.1 segment rule): seismicity along the southern Gorda Ridge, east of the PB2002 ridge trace near
40.4-41.5 N, 127.5-127 W, is classified as Gorda plate (intraplate) and should be Gorda Ridge. The rule assigns ridge events
within 15 km of the PB2002 PA-JF ridge trace (pb_common.py D_AXIS_KM); PB2002 traces are offset from the seismicity (5-8 km at
Blanco and the Mendocino fault zone). The ridge axis is replaced by a better-located one (published high-resolution axis or
one picked from GMRT bathymetry, chosen on evidence), with the buffer unchanged; segments, metrics and contrasts are
recomputed; the change is shown as a before/after map and count table.

### D-B114 Bring published geophysical data into the plate-boundary analysis (adopted, 2026-11-27 13:13, PI)
PI: pull other published geophysical data that could corroborate the conclusions - heat flow, bathymetric roughness, plate
age, estimated thermal structure. Downloaded from public repositories with provenance (DOI, URL, licence, md5, date) under the
data root, gridded or sampled at the events and segments, and used as covariates of seismicity style and depth extent
(e.g. depth of seismicity against isotherms from plate cooling models and slab thermal models).
Paper figures: one consistent Science Advances style across all figures, the fault-zone tomography sections included (D-B104
colour maps).

### D-B115 The paper addresses two science questions, each with its own report (adopted, 2026-11-27 13:19, PI)
PI: "let tackle 1 and 2, make sure to write a report for each." Q1: what sets how a plate boundary releases slip - swarms or
mainshock-aftershock sequences (swarm share, family mix and b per segment and per spatial bin against plate age, heat flow,
isotherm depth, seafloor roughness, spreading rate, sediment thickness, and in-situ Vp/Vs of earthquake families from P and S
differential times). Q2: what limits the depth of earthquakes across the offshore plate system - temperature (isotherms from
plate cooling models, heat flow, slab thermal models) or composition (the 7.5 km/s and 8 km/s levels of model v0.4.2 with the
ensemble uncertainty). Both on catalog v6.1, the D-B113 segments and the D-B114 external data; hypotheses and tests written
before the numbers are computed; one HTML report each. Q3 (does the incoming plate carry faults and water into subduction)
is the outlook; the tidal stress meter is dropped.

### D-B116 Propose redrawn offshore plate boundaries from the relocated seismicity and the bathymetry (adopted, 2026-11-27 13:34, PI)
PI (v6.1 plate-boundary map): "we should at least propose to re-draw plate boundaries". PB2002 is offset from the v6.1
seismicity along the Blanco transform (seismicity south of the trace), the Gorda Ridge (axial valley east of it), the
Mendocino transform (seismicity 8-12 km north) and the Juan de Fuca, Endeavour and Explorer reaches; D-B113 replaced the
ridge axis in three sections only. Build a seismicity- and bathymetry-constrained boundary model of the offshore system
(ridges, transforms with their strands, the triple junction, and the zones of distributed deformation such as the Gorda plate
interior), with an uncertainty per section, and test first whether the offsets could be location bias (comparison with
independent catalogs, catalog versions and station geometry). Delivered as a proposed product (GeoJSON, map, report
section) next to PB2002; adopted for the segment rule only after PI review.
Addendum to D-B116 (PI, 2026-11-27 13:38): the proposed boundaries use few, straight segments: "make sure the plate boundaries
do not have too many small segments, i can see offsets with the MFZ the GR, the BL clearly has 2 step overs, the JR is clearly
a straight line from AX to EN". Piecewise-linear traces with a minimum segment length and a break count chosen by a penalised
criterion fixed before fitting; Blanco as three segments with two step-overs; the Juan de Fuca ridge as one line from Axial to
Endeavour; the Mendocino transform and Gorda Ridge offsets from PB2002 kept as results.

### D-B117 Adopt the redrawn plate boundaries v2 for the paper analyses, with the bathymetric Juan de Fuca axis and the PB2002 triple junction (adopted, 2026-11-27 19:09, PI)
PI, after the D-B116 proposal (reports/plate_boundaries_v2/, branch analysis/plate-boundaries-v2 20b906e5): adopt v2 for the
segment rule. Two choices: (1) Juan de Fuca ridge: the bathymetric axis that follows the CoAxial-Northern Symmetric axial high,
not the straight Axial-Endeavour line of the D-B116 addendum; the straight line ran up to 24 km west of the axial high and its
Endeavour end rested on 3 tier A-C events; it is kept as a drawn alternative. (2) Triple junction: keep PB2002's point; v2
changes only the Mendocino transform west of it, because our data do not constrain the trench. Everything else as proposed:
Mendocino transform 8.6 km north of PB2002 (two segments), Blanco 6.0 km south with step-overs of 12.4 km (Cascadia
Depression) and 3.1 km (near Surveyor Depression), southern Gorda Ridge on the axial valley (four segments), PB2002 north of
48.4 N, post-hoc changes A1-A5 labelled. The segment rule is unchanged. Rerun on v2: plate-boundary analysis and null-truth
scoring (D-B112, 20 members), Q1, Q2 and paper figures v2; reports republished. Supersedes the D-B113 axes for the paper.

### D-B118 Run two gate tests for a Nature Geoscience paper, in parallel: Gorda depths and Blanco bends (adopted, 2026-11-30 05:53, PI)
PI: "run both tests in parallel: gorda depths, blanco bends", after the assessment that Nature Geoscience needs one
mechanism-level claim that survives every control. (1) Gorda depths: is the Q2 claim (Gorda plate interior and Mendocino
fault zone seismicity 9-12 km below the 800 °C conductive isotherm) an artefact of our depths? Paired comparison of v6.1
depths with independent depths: Niksejel & Zhang 2026 OBS catalog (5,257 events in the Gorda/Mendocino area, 2012-2015,
already on disk), Gong 2025 MTJ GrowClust, regional moment-tensor centroid depths, and distributional comparisons; kill if
independent depths put the base within the 350-800 °C range. (2) Blanco bends: does swarm versus mainshock-aftershock
behaviour along the Blanco transform follow fault geometry (releasing pull-apart basins such as the Cascadia and Surveyor
depressions swarmier than straight or restraining stretches)? Geometry classes fixed from bathymetry, mechanisms and the
literature before any swarm metric is looked at. Each test: rules pre-registered and committed before computing,
independent review, adversarial verification, one HTML report. Branches science/ngeo-gorda-depths (from Q2 4c3c6d98) and
science/ngeo-blanco-bends (from Q1 7fe62ca1). Outcome decides the target journal: Nature Geoscience if one passes,
Science Advances if both fail.

### D-B119 After both gate tests came out inconclusive, keep the journal open and scope three new comparisons: Gorda against the Endeavour side of the Juan de Fuca plate, along-ridge seismicity style, and the Alvin Canyon fault cluster (adopted, 2026-11-30 09:32, PI)
PI, after the D-B118 results (both gates INCONCLUSIVE; reports/ngeo_gate_gorda.html, reports/ngeo_gate_blanco.html): "can
we compare the gorda plate with the endeavor side of the JdF plate? I am okay with either a science advances of NatGeo
submission, there should still be interesting new science to come out of analyzing along-ridge seismicity, especially when
a hotspot hits, when endeavour is mostly dike-style instead of caldera styles, and, in addition, how the alvin canyon faults
ends on the cluster that has always been assumed as being a subducted seamount". Journal not decided (D-B118 rule not
applied). Three scoping studies, run in parallel, each ending in draft pre-registration rules for the PI; no test statistic
is computed before rules are committed:
(1) Plate ends: the young Gorda plate against the young Juan de Fuca plate near Endeavour (the second young plate the Gorda
gate verifiers asked for); depth against isotherms, deformation style, rates and mechanisms. v6.1 coverage north is thin
(Endeavour 179 events, 10 tier A-B; one Endeavour station, KEMF.NV), so external catalogs (Krauss et al. 2023, NEPTUNE,
2016-2023) are needed.
(2) Along-ridge style: Axial (Cobb hotspot, caldera, 26,731 v6.1 events, 2015 eruption) against Endeavour (dike-style,
magma lens, propagating rifts) against the Gorda Ridge (no hotspot). Includes diagnosing the Gorda Ridge axis D90 of
10-28 km found by the Gorda gate (impossible for an axis; treated as a computation error to trace, never clamped).
(3) Alvin Canyon fault: does the cluster at the fault's landward end (v6.1: about 110 events near 44.3 N, 124.5 W) behave
as a subducted-seamount megathrust patch (Trehu et al. 2012) or as the termination of a left-lateral plate-crossing fault?
Discriminants fixed before looking: depth relative to the slab interface, mechanisms, internal geometry, timing.
Branches science/plate-ends, science/ridge-styles, science/alvin-canyon; outputs /wd1/mdenolle_data/paper_plan/<name>/.

### D-B120 Agentify the workflow so the next iteration is reproducible in other regions (adopted, 2026-12-05 10:00, PI)
PI: "I need you to start agentifying this work. We've done a lot of back-and-forth in interpretation, testing, and
exploration, and I want my next iteration of this work to be reproducible in other regions. Develop what you would think
would be the best agents that would permit interpretation of earthquake catalogs. We'll need also some work on a tomography
agent, a relocation agent, a verification agent, and an imputation agent. Maybe more. Just be open-minded, but see what
could be functioning, and then we'll have a way to evaluate it if it's working." Scope: an agent roster with written
contracts (inputs, outputs, invariants, self-checks, hand-offs), a region configuration so nothing is Cascadia-specific,
deterministic tools under the agents (the agents judge and orchestrate; tested code computes), the rules this project
learned the hard way (D-B001-D-B119, memory) encoded as checks, and an evaluation suite (replays of this project's real
failures, synthetic regions with planted truth, and a transfer test on a second region). Built on a branch in a worktree;
nothing merges without the PI. The open items of 2026-11-30 (offshore model fix, v6.2 relocation, registered tests from
D-B119) are not decided by this entry.

### D-B121 Paper: "Earthquakes cascade at cold boundaries and are driven at hot ones", Science Advances, with the staged plan S0-S8 (adopted, 2026-12-05 10:50, PI)
PI, after the proposal of 2026-12-05 (one catalog, every boundary type of one plate; the Q1 split explained by what drives
the sequences): "I like the idea of this paper title 'earthquakes cascade at cold boundaries and are driven at hot ones.' go
on v6.2, write rules for the catalog tests, record the plan for the entire thing (DD relocation per family, waveform pull,
mechanisms, stress drop, Vp/Vs)". Target journal Science Advances (named in the PI's question; closes the D-B119 open
choice). Hypotheses: cold boundaries (GP, MFZ, MTJ, GS) release slip in stress-transfer cascades; hot boundaries (AX, JR, EN,
EXR, GR, BL, SOV, MSH; D-B115 groups) in sequences forced from outside the earthquakes (fluid pressure, aseismic slip,
dikes); on the ridges, dike-driven swarms are told from diffusive ones by migration. Plan: workflow/12_cascade_driven/PLAN.md
on branch science/cascade-driven: S0 catalog v6.2 (D-B122), S1 catalog tests (D-B123), S2 waveform double-difference per
family, S3 one waveform pull, S4 focal mechanisms (relative polarities from cross-correlation sign + regional moment tensors
for M >= 3.5), S5 coda moments and spectral-ratio stress drops, S6 in-situ and time-lapse Vp/Vs (families, repeaters; no
time-lapse tomography), S7 static stress triggering, S8 paper. Only S0, the S1 rules and the reports hub (D-B124) are go;
S2-S7 are recorded and each needs a PI go. Depth becomes a supporting result, claimed only in validated subsets; the Q2
depth-limit headline (D-B115) is no longer the lead and waits for v6.2. Known when adopted (cannot confirm the hypotheses):
Q1 split 18-29 % vs 0.7-2.8 %; v6.1 families 1,003 MA / 913 multiplets / 209 swarms (86 with >= 20 events); migration in 3
of 47 resolvable swarms; share of events with a station closer than the focal depth Axial 96 %, Blanco 7 %, Gorda 16 %,
JdF plate 4 %; Q1 in-situ Vp/Vs 27 valid families.

### D-B122 Catalog v6.2: fix the offshore velocity model where it is unresolved and relocate (adopted, 2026-12-05 10:50, PI)
PI: "go on v6.2". Root cause from D-B119 study 2 (reports/scoping_ridge_styles.html; verified in v0.4.2.nc): offshore the
model is the unresolved starting model with no oceanic Moho (Gorda plate Vp 7.13/7.25/7.29 km/s at 12/15/18 km bsl), and
events seen by one near OBS plus far stations trade depth against mantle velocity (a 7.9 km/s mantle moves the Gorda Ridge
south axis from 15.2 to 4.2 km below seafloor and Gorda plate set-E events from 18.5 to 7.9 km bsl at equal misfit). Do:
oceanic crust and mantle in the cells the resolution mask leaves unresolved, from published refraction and plate structure
with provenance (proposed model name v0.4.3); rebuild the NonLinLoc grids; relocate all events with the v6.1 recipe (D-B103)
unless a test shows a change is needed; magnitudes on the v6.2 hypocentres (D-B102); clustering rerun; a station-jackknife
criterion for depth-reliable events; acceptance (no event above the surface, Axial tier A-B within 2 km of the seafloor,
Gorda Ridge axis D90, offsets from moment-tensor centroids, misfit, depth against nearest-station distance, independent
catalogs) as a hub report. An impossible depth is a computation error to trace, never clamped or moved. Technical choices
are proposed by the executing session in its notes (reserved numbers D-B130-D-B139) and adopted by the PI. No registration
and no Zenodo upload before the PI reviews the acceptance report. Supersedes nothing; D-B110 "catalog fixes wait for v6.2"
now has its v6.2.

### D-B123 Catalog tests of cascade against driven: rules first, synthetic power, real data after PI approval (adopted, 2026-12-05 10:50, PI)
PI: "write rules for the catalog tests". Tests (PLAN.md S1): T1 forced fraction from a non-stationary ETAS (time-varying
background) per boundary group and segment; T2 foreshock excess over ETAS simulations, transforms first (McGuire et al.
2005 design); T3 effective stress drop of sequences (total moment over cluster volume, Fischer & Hainzl 2017) against the
single-event scale, with the magnitude-to-moment conversion and its uncertainty fixed in the rules; T4 magnitude-time
structure (Båth difference, timing of the largest event, moment fraction before it). b per segment is descriptive only (seen
in Q1). Groups as D-B115. Primary catalog v6.2, v6.1 as sensitivity. RULES (workflow/12_cascade_driven/
RULES_catalog_tests.md) written, adversarially reviewed and committed before any statistic on real data; synthetic ETAS
catalogs with planted forcing give power and false-positive rates; the real-data run waits for v6.2 (G0) and PI approval of
the RULES. Reserved numbers for proposed decisions: D-B140-D-B149.

### D-B124 Reports hub: a name for every report, science first, b-value per segment instead of Mc per segment (adopted, 2026-12-05 10:50, PI)
PI: "fix the reports and label them with some names. The reports also have wonderful figures, but probably too much of
engineering testing instead of trying to extract the more important information from it (e.g., the Mc plot for each
segment is not important, but the b-value for each segment is more interesting)." Do: a descriptive name for every report;
the hub grouped into the paper storyline, science results, catalog and model building, and superseded pages; each science
report opens with what was learned (numbers read from its own tables) and its one or two most informative figures, with
engineering checks moved below; b-value per segment with uncertainties shown where Mc per segment is shown now (Mc stays
in the methods part); a science digest page with the most informative figures across reports. Links: GitHub serves /reports
with a 301 to /reports/, so the links work in browsers; a base href is added so clients that do not follow the redirect
also resolve them. No reported number changes; superseded pages stay, labelled. gh-pages is public; pushes go under the
publish lock (/wd1/mdenolle_data/tomo_v1/publish.lock). Reserved numbers: D-B150-D-B154.

### D-B125 Remote execution while the PI is away: three background sessions, one per stream (adopted, 2026-12-05 10:50, PI)
PI: "You will need to proceed with remote work as I will close my laptop in one hour." Three background Claude Code sessions
on the server (claude --bg, auto permission mode, daemon detached from the editor), one each for D-B122 (v6.2), D-B123
(rules) and D-B124 (hub), briefs in workflow/12_cascade_driven/briefs/ on science/cascade-driven. Each works in its own
worktree and branch, keeps a STATUS file, commits and pushes at milestones, writes proposed decisions in its reserved range,
never merges to main, never uploads to Zenodo, never computes a confirmatory statistic on real data before committed RULES
and PI approval. The PI attaches with `claude attach <id>` (ids in workflow/12_cascade_driven/STATUS.md).

### D-B126 Catalog v6.2 scratch on /wd4, products on /wd1 (adopted, 2026-12-05 11:56, PI)
The v6.2 session (D-B122, status 11:37) found that a full run does not fit on /wd1: 625 GB free against the PI floor of
500 GB (b4_v6_reloc.DISK_MIN_GB), while v6.1 used 636 GB (grids 224 GB, SSST grids 169 GB, base links, held-out 21 GB).
Deleting the v6.0 or v6.1 trees would be irreversible. Proposed: reproducible scratch (NonLinLoc grids, SSST grids, NLLoc
work files) on /wd4/mdenolle_v62 (lab-shared NVMe, 6.9 TB free); products (model, catalog, reports, manifests) on the /wd1
staging folder. PI: "/wd4 is fine, go ahead". The /wd1 floor of 500 GB stays. Nothing on /wd1 is deleted for v6.2.

### D-B127 S1 controls each run their own calibration check: about 20 h of compute accepted (adopted, 2026-12-05 14:40, PI)
The rules session (D-B123; status_rules.md 14:01-14:08, commit 7f499082) found that the S1 controls skipped the
calibration check (RULES 4.6) that the primary run applies, so most controls "differed" from the primary for that reason
alone; each control now runs its own check with its own options, which costs about 15-20 h for the 34 controls on 24-48
workers at real sizes (100 calibration catalogs per testable segment, B = 99). PI: "i accept that it will take 20 hours
of compute time". The real-data run itself still waits for v6.2 acceptance (G0) and PI approval of the RULES (D-B123).

### D-B128 No negative travel-time nodes in any grid: trace the cause and fix it, never clamp (adopted, 2026-12-05 14:40, PI)
The v6.2 session (status_v62.md 12:09) found negative nodes in the station-corrected travel-time grids written by the SSST
stage (Loc2ssst): v0.4.2 arm 1,331 nodes at g0 (t_min -1.75 s); v6.1 production 1,529 at g0 and 5,186 at g1. It also hit
a negative S time at G05D (-0.12 s) from a grid-builder fault (sediment sampled at cell centres), fixed at 14:10 by
cell-averaged slowness. PI: "no negative travel time nodes, fix that". Rule: every travel-time grid used for v6.2 (raw and
station-corrected, P and S, every SSST step) has no negative node; the cause is traced (how a static or SSST correction
can exceed the travel time near the station: term sign, term size against the model, smoothing radius, Loc2ssst
interpolation) and fixed where it arises, with a test that fails on any negative node. Clamping, dropping nodes or
dropping stations to hide them is not allowed (fix-root-cause rule). The fix lands before the full v6.2 relocation; v6.1
keeps its registered grids, and how many v6.1 events used negative nodes is reported.

### D-B129 Start the paper now: bullet manuscript for "Earthquakes cascade at cold boundaries and are driven at hot ones" (adopted, 2026-12-05 14:40, PI)
PI: "We can still start writing the paper". A bullet-point manuscript (bullets only, D-B057-era rule: no prose) for the
D-B121 storyline, written in the repo on its own branch (paper/cascade-driven) with a figure plan and every result
marked as known (with source report and number) or pending (stage and decision that will supply it). It is not pushed to
the Overleaf repository (Denolle-Lab/Offshore-Cascadia-Ensemble-Catalog) until the PI has read it: colleagues edit there.
References only through DOIs (extra_dois.txt and build_bib.py).

### D-B155 Model v0.4.3: one consistent sediment field and a transition at the deformation front; full v6.2 relocation waits for the PI's look at the corrected model (adopted, 2026-12-05 14:50, PI)
PI on the v0.4.3 quick-look figures (catalog_v6/v6.2_staging/quicklook_v043/): "the 5km slice looks very wrong"; after the
diagnosis (v043_5km_diagnosis.png): "no, that's it, go ahead with the fix". Two faults in the oceanic rule (D-B131/D-B132
as proposed): (1) incoming-plate sediment came from the McCrory et al. 2012 slab grid inside its footprint (1.5-2 km far
from the front, 1.4-3.5 km near it) and from GlobSed v3 outside (0.5-1 km), which leaves a straight step at the grid's
western limit (about 49.8N 128.2W to 40.4N 125.2W) and no westward thinning; (2) 3-3.5 km of sediment at the front
(2.5-3 km/s at 5 km bsl) meets the v0.4.2 prism (4.5-5 km/s) in one cell. Fix: one sediment field (measured thickness at
the front, tapered westward to GlobSed over a documented length, or a reflection-based map), no edge at any grid limit,
and a documented transition across the frontal zone; check that the OBS S delay now carried by the sediment is not also
applied as a static or station term derived in v0.4.2 (D-B020, P-6). Quick-look figures of the corrected model (5 km bsl,
1/3/6 km below the seafloor, sediment map, 44 N and 47 N sections) go to quicklook_v043/; the full relocation starts only
after the PI has looked at them. Not errors: slow values south of the Mendocino transform (deep Pacific seafloor) and
bathymetry-following patchiness in depth-below-sea-level slices.

### D-B156 Model v0.4.3: trench-sediment excess stops at plate boundaries and tapers over 50 km on the Gorda segment (adopted, 2026-12-05 15:50, PI)
PI: "ok adopt it". After the 15:11 front-column fix (no gap in the front, 40.40-49.86 N), the D-B155 front excess was
2.5-3 km next to both triple junctions, and the 200 km westward taper (calibrated on central Cascadia lines, Horning et
al. 2016, Han et al. 2016) carried it into the Gorda plate (median 1.48 km, p90 2.96), off Explorer (1.35 km), across
the Gorda Ridge onto the Pacific plate and south of the Mendocino transform, where it put 3.1-3.5 km of "sediment"
(basement) on the Mendocino Ridge. Adopted: the candidate plate "bounded" (reloc/v62 d949dcca,
catalog_v6/v6.2_staging/model_inputs/plate_v0.4.3_bounded.nc, md5 d05d665b, params v62_model.plate_candidates.bounded,
quick-looks quicklook_v043/candidate_bounded_1538/). (1) The front excess does not cross the JdF/Gorda-Pacific boundary
(boundaries_v2 traces, D-B117: Mendocino transform, Gorda Ridge, Blanco, JdF ridge south and north, Endeavour, Sovanco);
on the Pacific side it is 0, on the plate side it goes to 0 at the boundary over 20 km, except within 20 km of the
front, where the full excess is kept so the plate top meets the forearc slab. (2) Taper 50 km on the Gorda segment
(front south of 42.99 N), changing linearly to 200 km over 42.74-43.24 N. (3) Explorer unchanged (200 km). Where the
slab ends at the Mendocino triple junction one step is unavoidable: it is placed on the Mendocino transform (sediment
step up to 2.7 km within 20 km of the trench, 125.1-125.3 W), not at the front (plate top up to 2.7 km above the slab).
The v0.4.3 variant products and the sensitivity arms' grids are rebuilt on this plate (about 4-5 h). The full v6.2
relocation still waits for the PI's look at the model figures on this plate (D-B155 hold stands).

### D-B157 Model v0.4.3: test both oceanic columns (A smooth survey column, B v0.4.2 above the plate top) and a PNSN/ANSS 1D arm; full v6.2 relocation still held (adopted, 2026-12-05 16:26, PI)
PI: "Test both A and B. I think A is going to look better. You should also consider that the 1D velocity model from
the PNSN or ANSS should be closer to the reality than what we are coming up with. We should check that." Context: the
D-B156 product (15:52) had a velocity inversion at the plate top (v0.4.2 above, 5.6-6.0 km/s; layer 2A below, 3.5
km/s) that made the 5 km line seaward of the front; refraction surveys show no such inversion (Horning et al. 2016:
crust top 3.1 to 4.3 +- 0.8 km/s beneath the trench under sediment 1.7 km/s + 0.6/s). Options built on products only
(quicklook_v043/columns_1609/, reloc/v62 b3b1f4e4, 95ada86b): (A) one smooth Vp(z), Vs(z) from the seafloor to the
mantle through the survey control values, no layer interface; (B) v0.4.2 above the plate top, crust graded from it
over 2 km (a location model). A adds a vertical delay at the OBS over B (median of 162 OBS: P +0.29 s, S +1.30 s; 3 km
of sediment: P +0.74, S +2.52 s) that v6.1 station terms do not show as a trend with sediment thickness; a delay shared
around a cluster would move origin times and depths instead, so the arms decide. Arms on the same sets, tiles and
D-B128 recipe, scored by the D-B137 rule (primary: median |z - z_mt| over offshore MT centroids; baseline v042s): A
(D-B073 Vs cap skipped where A has weight, since A has its own Vp/Vs law); B; and C, the ANSS network 1D location
models of each region (PNSN for Washington and Oregon, NCSN for northern California), with source and depth datum
documented. Settings the PI did not answer, set by the hub for these test arms and switchable: the 125.3 W margin ramp
widened from 30 to 60 km; in B, the Explorer plate north of the Nootka fault left out of the oceanic rule (v0.4.2
already has mantle speeds at 9 km there). The ComCat depths of the MT-matched events against the MT centroids are
reported alongside as a free check of the 1D locations. The full v6.2 relocation waits for the arm scores and the PI.

### D-B158 Start from Ian McBrearty's catalog v4B; pilot tomoDD from v4B locations in two tiles, three arms (adopted, 2026-12-06 10:39 PST, PI)

Ian McBrearty's second catalog (v4B: GENIE association, station terms, GraphDD relocation; data/catalog_v4B/, unpublished)
keeps v4's detections and relocates them. Compared with v4 and v6.1 on the same events (local report
data/catalog_v4B/compare/catalog_v4_v4B_v61_comparison.html, chain_steps.csv): v4B depths sit near the independent offshore
references (MT centroids +5.9 km against +17.1 for v6.1; Hutchinson 2023 Nootka seaward +0.5 against +33.4; Lange 2026 Blanco
-0.1 against +1.1), while onshore v6.1 is closer to ComCat. In our chain the first NonLinLoc 3D relocation (Track A, before
tomography) made most of the offshore deepening and the v0.4.x models added to it. PI judgement: the cause is the velocity
model, not the NonLinLoc method. Pilot, before any change to the B-track sequence (tomography, NonLinLoc on all events,
GrowClust last): tiles Nootka-Explorer and Blanco; start hypocentres from v4B; arms (1) tomoDD relocation only in v0.4.2,
(2) relocation only in the slow-sediment oceanic model (v0.4.3 column A nominal), (3) joint inversion from column A; score
each iteration against Hutchinson 2023 (seaward and landward of the front), Lange 2026, Ren 2023 and the MT centroids. The full
redo (proposal REDO_PLAN_ian_genie_v2.md) waits for the pilot scores. In parallel: a literature synthesis of why v0.4.x is
wrong offshore, region by region. Nothing published; v4B stays out of git and Zenodo.

### D-B159 Build the corrected offshore start model v0.5.0 (adopted, 2026-12-06 10:56 PST, PI)

The PI asked to build the corrected offshore start model and to version everything, after the synthesis of why v0.4.x
puts offshore events too deep (paper_plan/cascade_driven/why_model/README.md). Offshore, v0.4.2 is its own start model,
and the depth errors follow its sources. Where the start model used published local 1D models (Axial, Endeavour, western
Blanco), depths agree with local catalogs. Where it used CRESCENT Vs converted with Brocher's rule and Vp/Vs >= 1.76
(eastern Blanco, Gorda, JdF plate), or the generic young-ocean 1D (Nootka, Explorer), it has a fast top and no oceanic
Moho, and v6.1 is 14-33 km too deep. Built on branch model/start-v050 (from reloc/v62): v0.4.2 onshore, in the forearc
wedge and at resolved nodes; elsewhere offshore, column A of v0.4.3 with:
(a) the published local location models measured from the seafloor at Axial (Wilcock 2016), Endeavour (Weekly 2013)
and the whole Blanco transform (Kuna 2020 as used by Liu 2025);
(b) a 9 km crust at Nootka-Explorer (Moho ~13 km bsl; Hutchinson 2019, 2023; Au & Clowes 1984);
(c) mantle Vp 7.7 km/s under Gorda (Beaudoin 1994);
(d) Vp/Vs 2.1 at 0.5 km into the basement (median of the published values).
The implementation choices (footprints, the Kuna/Liu over Ren choice at Blanco, 9 km, 7.7, 2.1) are set by the session
for PI review, listed in workflow/10_tomography/start_model/README.md on that branch. The product is staged, not
registered (registration is the PI's step). The name v0.5.0 is a placeholder.

### D-B160 tomoDD node values averaged in slowness over each node's depth cell; rerun the pilot arms on v0.5.0 with origin times refit (adopted, 2026-12-06 16:41 PST, PI)

The D-B158 pilot found that tomoDD read the thin slow seafloor layer of column A from point values on its 2 km depth
nodes, copied into the water nodes above (rock continuation): S times came out 7-9 s too long at 29 of 86 Blanco and 15 of
81 Nootka-Explorer ocean-bottom stations (pilot proposal P2). Read straight down each column, point nodes miss the exact
vertical S time by -1.5 to +0.8 s (median -0.44 s). The pilot also found v4B origin times 1.4-1.9 s late against our picks
(proposal P1). The session proposed fixing the nodes first, then rerunning arms 2 (relocation) and 3 (joint) on both tiles
in v0.5.0 with origin times refit; the PI answered "continue" and "continue work!". Implementation:
(a) `b5_start_model.py nodes` (model/start-v050 ca479c24) gives every rock node of a rule product the rule's blend
averaged in slowness over the node's depth cell (half-way to the nodes above and below; only the part below the
seafloor), the same cell average as the NonLinLoc fields (Rule.blend_cell, 0.025 km sub-samples), with the D-B073 cap
applied to the cell values. The product itself is unchanged; the node values go to a companion file
(<stem>_tomodd_nodes.nc).
(b) pilot_v4b.py (tomo/pilot-v4b) arms 4/7 (column A, cell nodes; relocation / joint) isolate the node fix against arms
2/3; arms 5/6 (v0.5.0, cell nodes; relocation / joint) are the requested rerun; each with an origin-time refit copy
(4t, 7t, 5t, 6t; the event's median initial absolute residual, as 2t/3t).
P1-P5 otherwise stay proposals for the PI. Nothing published; v4B and its derivatives stay out of git and Zenodo.

### D-B161 Origin times refit before every tomoDD run started from another catalog; v4B-origin joint arms dropped; velocity-fixed first set tested; pilot rerun aimed at velocity structure that makes earthquakes deep (adopted, 2026-12-06 19:10 PST, PI)

The D-B160 pilot review (pilot_v4b/README_cellnodes.md, paper_plan, not in git) found that with v4B origin times the
joint Vp+Vs arms ended near v4B's depths only because their velocities absorbed 59-65 % of a 1.7-1.9 s origin-time error
(Vp 8.3-8.6 km/s at 1.5-3.3 km below the seafloor), and proposed P6: refit origin times before every run, joint arms
included; drop the v4B-origin joint arms; test a velocity-fixed first set. The PI answered "yes to P6, re-run the test as
you did to make sure we are still exploring possible issues in the velocity structure that yield abnormally deep
earthquakes, regardless of the catalog version number". Implementation (tomo/pilot-v4b):
(a) every new arm starts from origin times refit to our picks in the arm's own model (the event's median initial
absolute residual, as the t arms of D-B160); arms 3, 7, 6, 9, 11 (joint, v4B origins) are kept on disk as a record and
not used for depth;
(b) joint arms with a velocity-fixed first set (set 1 relocation only, sets 2-4 joint);
(c) the rerun tests velocity-structure causes of deep events: Ren 2023's 1D model as Lange used it (P10, Blanco), uniform
Vp/Vs and velocity changes of 5 % in v0.5.0, the missing joint arm in v0.4.2, and the remaining node forms;
(d) "regardless of the catalog version": the same data started from v6.1 hypocentres and from v4B depths moved 5 km down
or up (P7), so a depth the data hold can be told from a depth kept from the start catalog.
Scoring uses per-event paired differences, a split by distance to the nearest picked OBS, and a west/east split (P11).
P1-P5 and P7-P11 otherwise stay proposals. Tile-scale tests only (the full v6.2 relocation stays on hold). Nothing
published; v4B and its derivatives stay out of git and Zenodo.

### D-B162 tomoDD ray-tracer floor set to 1 km; rebuild in order: P-4, M0 v4 and four tiles (model v0.4.4), resolution tests, start model v0.5.1, one NonLinLoc relocation with the v6.1 recipe (catalog v6.3) (adopted, 2026-12-07 05:22 PST, PI)

The ray-tracer review (pilot_v4b/review_mins/README.md, paper_plan, not in git) confirmed that every tomoDD-SE build in
the project stops bending rays once segments are shorter than `mins = 10` km (RaySPDR2.f line 213, upstream default),
which makes predicted times too slow (Blanco, v0.5.0: P +0.129 s, S +0.713 s) and pushes events down (pilot 12t 1.85 km).
`mins` is an implicit INTEGER; 1 km is converged against exact 1D times. The PI answered "Yes proceed with the 1km fixes
and the steps in order from point 4" (P21, P22, P26). Rules:
(a) new frozen build tomo_v1/src/frozen_2026-12-07_mins1 (one copy per parent: frozen_2026-11-25_inv and
frozen_2026-11-26_inv), differing from its parent only at RaySPDR2.f line 213 (`mins = 1.`); the old frozen builds and
binaries are not modified; WARF licence: sources and binaries never in git;
(b) P-4 station corrections recomputed with the new build before any run that uses them;
(c) order: P-4, M0 v4, the four tiles and the merge (v0.4.2 recipe, new build only) -> model v0.4.4 (v0.4.3 is the name
of the v6.2 column variants, D-B155-D-B157); resolution tests of the production tiles; start model v0.5.1 (v0.5.0 recipe
on v0.4.4); one NonLinLoc relocation with the v6.1 recipe in v0.4.4 -> catalog v6.3 (v6.2 stays held);
(d) the ensemble is not rerun until the PI decides; no Zenodo upload; v0.4.4 may enter the model registry only as a
candidate if the relocation scripts need it; the D-B161 pilot is rerun with the new build and rebuilt P-4.

### D-B163 Atlas shows only the v4 catalogs and v4B; v5.1, v6.0 and v6.1 removed (adopted, 2026-12-07 05:22 PST, PI)

PI: "Remove 6.1 from the atlas, just keep 4B there and 4 catalogs." The public atlas (gh-pages) keeps the v4-family
catalog views and adds v4B (Ian McBrearty, GENIE + GraphDD, version 2, unpublished), shown with attribution and its
depth-datum caveat; the v5.1, v6.0 and v6.1 views and their Mc, cluster and move layers are removed. This lifts the
v4B public-page restriction for the atlas only; v4B data stay out of Zenodo and out of the repository's code branches.
The v0.4.2 model layer is unchanged until v0.4.4 exists.

### D-B164 v6.3 is relocated only in a velocity model that passes the literature model gate; the atlas drops the v4-NLL3D view (adopted, 2026-12-07 08:43 PST, PI)

The distillation (paper_plan/distill, not in git) found that every catalog from v5.0 to v6.1 failed published depth
limits from 11-24 onward and that v0.4.4 keeps the offshore start model without an oceanic Moho. The PI answered "remove
v4-NLL3D, start v6.3 anytime and yes after checking that models compare well relative to publications". Rules:
(a) the D-B162 chain stops before s7 (HOLD file); the literature model gate G1 (published Moho depth, crustal and
uppermost-mantle velocities, sediment, location models; pass and hard windows as in literature_gate.md) is run on v0.4.4
and on v0.5.1 as they are built, by a gate script and an independent skeptic computation;
(b) v6.3 is relocated with the v6.1 recipe (+ D-B128) in the model that passes, v0.4.4 first; if only v0.5.1 passes,
v6.3 uses v0.5.1; the NonLinLoc grids are gated again before the relocation; if no model passes, no relocation is run
and the failing priors are reported to the PI (only the PI overrides a STOP);
(c) the catalog gate G2 is run on v6.3 before any registration;
(d) the public atlas shows v4.1 and v4B only.

### D-B165 v6.3 is not relocated in v0.5.1: the wedge Vp/Vs rule is fixed at its root first, as start model v0.5.2 (adopted, 2026-12-07 13:57 PST, PI)

G1 passed v0.5.1 at all ten gate columns (gate/v0.5.1/G1_verdict.md, 13:34 PST), but the s6 milestone check
(rebuild_mins1/milestones/v051.md) found 47 cells of the 1 km NonLinLoc field with Vp/Vs below 1.414 (negative Poisson's
ratio) and 429 below 1.5, all offshore Cape Mendocino at 10.5-14.5 km, inherited from the v0.5.0 wedge Vp/Vs rule
(v0.5.0 has 50 and 455 such cells). G1 cannot see them (no Mendocino model-column prior). 69 v6.1 events lie within one
cell of a Vp/Vs < 1.5 cell, and rays from other Mendocino events cross them. Asked to relocate as gated, fix first, or do
both, the PI chose "Fix wedge first". Rules:
(a) the relocation (s8) does not run in v0.5.1; HOLD_s8_reloc_v63 stays; the v0.5.1 grids (s7, started 13:36) are not
used for v6.3;
(b) the cause of the low Vp/Vs is traced and fixed in the start-model code (new branch from model/start-v051), not by
clamping or editing values; the fixed model is labelled v0.5.2 (v0.5.0 recipe with the corrected wedge rule, on v0.4.4);
(c) v0.5.2 passes G1 (both implementations) and a physical-range check of Vp/Vs and Poisson's ratio everywhere, with the
counts reported, before its grids are built; the grids are gated again before s8, as in D-B164 (b);
(d) then v6.3 is relocated in v0.5.2 with the v6.1 recipe (+ D-B128), and G2 runs on v6.3 before any registration;
(e) if v0.5.2 fails G1, nothing is relocated and the PI is asked.
Thin row to report with the v6.3 results: Explorer vertical S time 5.46 s passes the consolidated window (to 5.54 s) but
is MARGINAL under the gradient reading of Au & Clowes (1984) (to 5.27 s).

### D-B166 The grid-gate S7 stop on v0.5.2 is accepted as column A's plate-top design; s8 is released and v6.3 is relocated in v0.5.2 (adopted, 2026-12-07 22:58 PST, PI)
The v0.5.2 NonLinLoc grids (s7, done 19:43) pass G1 on the grid field (39 of 39 rows unchanged, both implementations) and
have no impossible value (0 cells with Vp/Vs below 1.5 or Vs >= Vp, at 1 km and 0.5 km). The range check passes on the
1 km field and stops on rule S7 at 10 cells of the 0.5 km field: Vp/Vs 2.300-2.325 against the 2.3 top of the
subducted-crust window, 1.65-1.76 km below the seafloor at the deformation front (8 at 42.3 N 125.2 W, 1 at 41.5 N,
1 at 49.3 N). They come from column A's plate-top ramp (Zhu+ 2020 gamma at the plate top, ramping to 2.1 over 0.5 km),
rebuild from the documented rule to 1.3e-7 km/s, are identical in v0.5.1, and change a vertical S time by at most 4.3 ms
each (gate/v0.5.2/grid_gate.md). Offered (a) accept and release s8, (b) amend S7, (c) rebuild as v0.5.3, the PI chose (a).
Rules:
(a) the 10 cells are accepted as designed; no model value and no gate rule is changed; the S7 stop and this acceptance are
reported with the v6.3 results;
(b) HOLD_s8_reloc_v63 is renamed as released (not deleted) and the chain runs s8 and s9 with V63_MODEL=0.5.2 and the pinned
code (tomo/mins1-rebuild 210e484c, model/start-v052 6780325c);
(c) G2 runs on v6.3 before any registration; v6.3 is not registered or published without the PI;
(d) the scoring label "in v0.4.4" in acceptance_scripts/score_v63.py is corrected to "in v0.5.2" before s9 (label only).

### D-B167 v4B depth-free characterization allowed with two controls; v6.3 stays the S1 primary and v4B is never promoted (adopted, 2026-12-07 22:40 PST, PI)
Study 20261207-v4b-downstream (seismo-agents study lead, private; ledger EL-028, EL-029) asked two questions; the PI
answered in the main session (AskUserQuestion, 2026-12-07 22:40 PST).
(a) Exception to the plugin's rule A2 for catalog v4B: with depths read below sea level, 4,189 of 171,459 v4B events
(2.44 %) lie above the surface and 6,932 beyond the deep bound of their unit. The depth-free characterization (Mc, b,
ZBZ clustering, families, swarm typing, migration) runs on v4B with these events kept and flagged, with two controls
(without the impossible-value events; without the 2,502 v4B events that have no v4 or v6.1 row), and every result is
labelled "exploratory (v4B), not gated". Nothing is registered or published.
(b) The S1 headline catalog is v6.3 once it passes G2; if v6.3 fails G2, S1 waits; v4B is never promoted to primary;
any S1 result on v4B is a catalog-version comparison only. Fixed before any v4B per-segment count was seen.

### D-B168 S1 on catalog v4B: exploratory T1-T4 run, v4B places with v6.1 magnitudes (adopted 2026-12-08 06:22 PST, PI)
PI answers of 2026-12-08 06:18-06:22 PST in the main session (study 20261207-v4b-downstream, ledger EL-052, EL-053,
EL-054): "run the test battery T1-T4 to answer the question on v4b: cascade vs driven"; magnitudes "v4B places + v6.1
M"; compute "fix code first, 64 cores". The v4B magnitudes failed a plausibility check (Axial 2015-04-24 events of
M 5.0-5.85 without ComCat counterparts; large events off ComCat Mw by 0.5 or more, both signs) and are not used.
S1-v4B: GO option=B
S1-headline: v6.3, once it passes G2 (EL-029, D-B167)
S1-fallback: if v6.3 fails G2, S1 waits (EL-029, D-B167)
v4B-promotion: never; any S1 result on v4B is a catalog-version comparison only (EL-029, D-B167)
S1-v4B-magnitude: v6.1 M on v4B epicentres and times (variant v61M); events without a v6.1 M left out; v4B M not used
Compute: after code fixes P-16 (exact magnitude bins, K1 aligned with RULES section 11) and P-10 option 2 (one task
pool), each tested and shown to give identical values on the marked fake catalog; at most 64 cores, nice -n 10,
detached. The real run starts only after amendment A4 (v61M), CF4 and CF5 are committed and reviewed.

### D-B169 S1 control K1_mc_plus raises the magnitude threshold by 0.3 in both the uniform and the segment run (amendment to RULES section 11) (adopted 2026-12-08 10:41 PST, PI)
PI answer of 2026-12-08 10:41 PST in the main session to Q6 of study 20261207-v4b-downstream (ledger EL-059; CF4
review EL-058): option (b). Read literally, RULES section 11 shifts K1 only in the uniform run (Mc_C + 0.3), where only
BL and MTJ keep 200 events, so for most tests K1 repeats the main segment run. Under this amendment K1 also shifts the
segment run to Mc_s + 0.3, which is what the code did before CF4 and what the A2 planning and every dry run used. It
applies to the v6.3 primary and to the v4B exploratory run, and replaces "K1 aligned with RULES section 11" in the
Compute line of D-B168. The code change comes with a test of the K1 shift. Fixed before any real-data S1 statistic was
computed.

### D-B170 S1 on catalog v4B: calibrate T1/T2 at the run's own size cells before the run (P-4 at 200 and 2,000 events; amendment A5) (adopted 2026-12-08 11:11 PST, PI)
PI answer of 2026-12-08 11:11 PST, typed in the study-lead session of study 20261207-v4b-downstream ("open B";
session 4029390c, transcript line 3158, external user; ledger EL-071 question, EL-072 answer), to Q7: option B. Before
the v4B run, the misfit scenarios S4-S7 (Omori misfit, alpha, incompleteness, detection steps) are simulated at the
200- and 2,000-event cells. That is 500 replicates each, as in A2, plus 100 more S4 at 200. The cells were chosen
from event counts only, which is disclosed. Amendment A5 then recomputes, at these cells, the calibrated list, the
group table and the reachable levels. A fresh point-process reviewer reads A5 before the run. Calibration can only
raise p. About 75-110 core-h at no more than 24 workers, within the 64-core cap of D-B168. The same cells serve the
v6.3 primary. Reversible until the run starts. Fixed before any real-data S1 statistic was computed. Not decided by
this entry: P-5, P-8 and the other proposals.

### D-B171 Event matching between catalogs: I. McBrearty's bipartite assignment, epicentral for depth comparisons, hypocentral otherwise (adopted 2026-12-08 PST, PI)
The PI asked on 2026-12-08 that I. McBrearty's matching script be the paper's matching rule and be described in the
Methods. The PI then confirmed hypocentral distance for the non-depth uses ("OK with hypocentral distances").
- Rule: one-to-one maximum-weight bipartite assignment; candidate pairs within 10 s and 50 km; Gaussian weights with
  sigma equal to the windows.
- Code: /wd1/mdenolle_data/paper_plan/tools/event_matching. The original is kept as received; event_matching.py is
  tested and gives the same optimum as the original integer program.
- Distance:
  - Epicentral for every comparison of depths. Hypocentral matching selects on depth: on the Hutchinson 2023
    seaward pairs, v6.3 minus Hutchinson is +8.8 km hypocentral and +14.3 km epicentral.
  - Hypocentral for magnitude anchors, moment-tensor matches and catalog cross-walks.
- Pending: rerun the existing matches (literature depth pairs, ComCat magnitude anchors, moment-tensor matches,
  v4/v4B/v6 cross-walk) with this rule. Methods bullets are on paper/cascade-driven.

### D-B172 Put the accretionary wedge and shelf sediments into the start model (adopted 2026-12-08 21:33 PST, PI)
PI, main session, 2026-12-08 21:33 PST (transcript 89faece1 line 11547): "yes to Put the wedge into the start model".
Why: start model v0.5.2 has no wedge or shelf sediment under the shelf and slope OBS. At the first nodes below the
seafloor, NC89, NCBC, M01C and M03C have Vp 3.8-5.6 km/s and Vs 1.9-2.7 km/s. Their S picks are 2.4-3.2 s late at
the it0 locations. On the 63 Hutchinson-matched events that have picks at those stations, removing them moves the
median depth from +14.3 to -1.4 km against Hutchinson (P only). Dropping as many other stations instead gives +17.4 km.
(rebuild_mins1/gate/v6.3/followup_nootka_1208/NOTES.md.)
What:
- A new start model v0.5.3 = v0.5.2 plus P and S velocities of the accretionary wedge and the shelf and slope
  sediments, between the deformation front and the coast, along the whole margin.
- Values come from published models with DOI, checked first under the literature rule: CASIE21 P and S wedge models,
  ODP Sites 889/890, margin refraction lines, sediment Vp/Vs from OBS converted waves.
- The modelled vertical S delay under each shelf/slope OBS is compared with the observed S station terms.
- Built with b5_start_model.py on a new branch model/start-v053 (from model/start-v052), version controlled. G1 gate
  as for v0.5.2.
- The PI approves the literature table before the build is used. Registration, NLL grids for production and any
  full relocation need a separate PI go.
Not decided: the version name of the relocated catalog, and whether v6.3 is relocated or rebuilt.
[Correction 2026-12-11, D-B178 (PQ5): the -1.4 km above came from solutions in the water. With the topography floor the same test gives +10.9 km. The wedge stays justified by the late S picks, but it fixes only part of the depth bias.]

### D-B173 Explore again (a) NonLinLoc with station terms and (b) a Bayesian minimum 1D per sub-region with hierarchical station terms (adopted 2026-12-08 21:33 PST, PI)
PI, same message: "let's explore again NonLinLoc with station terms (now production) and Bayesian minimum 1D per
sub-region with hierarchical station terms". P1 (sediment delay per OBS from converted waves) is not adopted.
Exploration at tile scale only: Nootka-Explorer seaward and Blanco, optionally Gorda/Mendocino.
(a) NonLinLoc:
- Arms in v0.5.2 and, once built, v0.5.3.
- Term schemes: none, static and SSST, with a zero-mean constraint, damping and the iteration count reported.
- Terms fitted freely, and terms fitted on calibration events: reference events at published depths, matched
  epicentrally (D-B171), and near-OBS S-P. This measures the trade-off between station terms and depth.
(b) Bayesian minimum 1D:
- A new code: transdimensional McMC after Ryberg & Haberland 2019, seafloor-referenced layers, hierarchical P and S
  station terms, joint hypocentres.
- Validated on synthetics with a known answer (including wedge-like station delays) before real data.
Scoring: published references with epicentral matching, and near-OBS S-P.
Compute: at most 40 cores while the S1 v4B run holds 64.
Nothing is registered or relocated at catalog scale without the PI. Study: distill/runs/cascadia/20261208-depth-fix
(tmux session depth_fix). The main session enters any further D-B entries.

### D-B174 Depth fix at full scope: every option of the 12-08 exchange (adopted 2026-12-08 21:50 PST, PI)
PI, main session, 2026-12-08 21:50 PST (transcript 89faece1 line 11654): "go big and do everything". This followed
the main session's explanation of how P1 measures delays from waveforms. The main session reads it as follows; the PI
corrects it if wrong.
- P1 is now adopted. Measure P and S sediment delays under every OBS from waveforms, not picks:
  - the P-to-S conversion at the sediment base on the horizontal components (Ps-P time);
  - the sediment resonance from ambient-noise H/V: vertical S time = 1/(4 f0).
  Compare with the station terms and with the wedge model of D-B172.
- FMTOMO (explicit seafloor and sediment-basement interfaces) is explored next to tomoDD's node grid.
- The study's question Q1 (station terms fitted on calibration events) runs in full: option A, calibration kept apart
  from scoring, which contains option B (near-OBS S-P only).
- Tiles extend beyond Nootka-Explorer and Blanco to Gorda, Mendocino and the offshore forearc.
- The open checks of the G2 independent review (REVIEW.md section 6) run, done by the main session. This includes a
  versioned g2_eval with the section 3 defects fixed, rerun on v6.1 and v6.3. The old tool and verdict stay
  unchanged.
- The pending matching reruns of D-B171 run, done by the main session: literature depth pairs, ComCat magnitude
  anchors, moment-tensor matches, catalog cross-walk.
- Agent-token limits are lifted for this work. Cores for the study: at most 48 at nice 15, while the S1 v4B run holds
  64 at nice 10.
Unchanged: no model registration, production grids, catalog-scale relocation, Zenodo or public pages without the PI.
New outputs of the main session: /wd1/mdenolle_data/paper_plan/cascade_driven/depth_support_1208/.

### D-B175 Depth-fix questions Q2-Q8: start the recommended options that can run now (adopted 2026-12-10 09:58 PST, PI)
PI, main session, 2026-12-10 09:58 PST (transcript 89faece1 line 12679): "can you start with what can be done now with
your recommendations? If there's a list of papers I have to download, just make me a list of URLs." This answers the
depth_fix study's questions Q2-Q8 (study STATUS.md, WAITING FOR PI, as of 2026-12-09 11:28 PST). The main session
reads it as follows; the PI corrects it if wrong.
- Q7 (production v0.5.2 travel-time grids fail the exact-time forward check at ocean-bottom stations): option A.
  Verify the failure of the stage 1b recipe first (VF2b: two verifiers, about 7 core-h, nothing built). One verifier
  re-derives the failures and measures what NonLinLoc can reach near the Moho with exact times; the other traces the
  OZB.CN land-station disagreement (1.9-3.3 s in S at 256-296 km) with a third code (fm3d).
- Q3 (FMTOMO has no licence): option A. Internal forward checks only; no FMTOMO inversion (F2b); nothing published
  depends on FMTOMO.
- Q4 (local Ps-P sediment delays failed calibration): option A. The J61A, J61C and NC27 values stay an uncalibrated,
  sign-dependent cross-check, never a prior or a correction; local Ps-P stops.
- Q6 (Bayesian minimum 1D failed its synthetic test): option B, staged. The sampler arm and truth-fixed controls first
  (about 25 core-h); the near-surface constraint arms (up to 55 core-h more) only if every chain then sits in the
  typical likelihood band. Same pass rule.
- Q8 (v0.5.2 has no check site south of 41.0 N and disagrees with Henstock & Levander 2000): option A. v0.5.2 is
  recorded as unvalidated south of 41.0 N; the Mendocino tile waits; the literature check extends to 38.9-41.0 N when
  the papers arrive; the moho_depth labelling is fixed in the build code (no velocity change, no registration).
- Q5 (late S at the Mendocino FS-array OBS): option A0, run only once a grid recipe passes its forward check (Q7).
  Nothing runs now.
- Q2 (paywalled papers): the PI downloads them. URL list:
  /wd4/mdenolle_depthfix/W/papers/pi_supplied/DOWNLOAD_LIST.md (19 priority items, DOIs checked against Crossref,
  plus a second tier). PDFs go in the same private folder.
No change (the study's defaults stand until the PI says otherwise): N1b (calibration-event terms) stays deferred until
corrected grids exist; the comment on the public branch model/start-v053 is left as is; the 24 GB of candidate grids
on /wd4 are kept. Still open: P-DF8 (place stations at their metadata depth in travel-time grids, retiring D-B005).
Compute within D-B174 (study at most 48 cores, nice 15). Unchanged: no model registration, production grids,
catalog-scale relocation, Zenodo or public pages without the PI.

### D-B176 Depth-fix Q7 update 2, Q9 and Q6 update: design before building, bound before measuring, verify before stage 2 (adopted 2026-12-10 14:14 PST, PI)
PI, main session, 2026-12-10 14:14 PST (transcript 89faece1 line 12964), verbatim: "Q7B, Q9A , Q6A". This answers the
depth_fix study's questions of 12:12-12:25 (STATUS.md, WAITING FOR PI; full text in
F/F2a/stage1b/escalation_Q7_update2_Q9.md, md5 97f6e0ee, and B/escalation_B2a_stage1_result.md).
- Q7 update 2 (OBS station-leg fix after VF2b; ledger EL-199): option B. Design a per-node reference for the OBS
  station leg first, with no compute. It targets both remaining failures (the depth trends in the 'pert' test world at
  5 of 11 stations and the step 3 km from the station). The design and its cost come back to the PI before any build.
  The 0.125 km cell test (option A) does not run. Stage 2 phase 2b, Q5 A0 and N1b stay blocked.
- Q9 (production land-station grids off by a constant per station at 240-315 km; ledger EL-200): option A. First
  bound the depth effect on the 163 tile events: the 3 measured offsets, then random offsets of that size at the 83
  land stations, with and without static terms (about 2-3 core-h). Then measure the 83 stations with real-field ray
  shooting after a positive control at OZB.CN (25-35 core-h estimated, measured on the first 10). D-B052 is not
  changed by this entry; the depth_support report's PQ39 (the same offset) stays open until this result.
- Q6 update (B2a stage 1 meets the band rule but fails the pass rule in 9 of 9 cells; ledger EL-202): option A.
  Verify and diagnose first (VB2a: two verifiers, about 6 core-h within stage 1's 25 core-h): recompute the scores
  and tell a stuck sampler from a real equal-fit ridge with an independent likelihood code and exchange tests. No
  stage 2.
Limits unchanged (D-B174, D-B175): study at most 48 cores at nice 15; ask above 1,000 core-h; no registration,
production grids, catalog relocation, Zenodo or public pages without the PI. Still open: P-DF8.

### D-B177 v4B study proposals: reframe S1 as full declustering (event labels), and P-1, P-2, P-6, P-12 to P-15, P-17 to P-19, P-22 (adopted 2026-12-10 19:49-21:08 PST, PI)
PI, in the private open-questions doc (Claude Doc d7d0c5c8, read at rev 337 on 2026-12-11 05:51 PST; verbatim record
/wd1/mdenolle_data/paper_plan/handoff_2026-12-07/PI_ANSWERS_2026-12-10_doc_rev337.md, md5 b3aee0d9). Proposals as in
the v4b_ds study's PROPOSALS.md.
- P-20 (K8 drops the known answer at Axial): REFRAME. PI, comment seq 20: "what we want is full declustering: what is
  background seismicity, what is swarm, what is mainshock-aftershock"; seq 154: "i like the possible reframing proposal
  go ahead with that". Answer cell: the primary product is an event-level label, background / swarm /
  mainshock-aftershock (Zaliapin & Ben-Zion nearest-neighbour, checked with ETAS stochastic declustering, fitted within
  constant-Mc network epochs). The cascade-or-driven verdict follows from the labels. K8 is replaced by a
  label-stability check on the permanent-station, constant-Mc subset. The v4B S1 run keeps its committed rules and
  finishes as an exploratory catalog-version comparison. Needs an amendment to the S1 rules, drafted and reviewed by the
  PI before anything runs (owner: v4b_ds study lead, reviewed by the independent audit of D-B179).
- P-13 yes ("absolutely!"): word the hot/cold swarm contrast as a regional reproduction, method-robust part only, citing
  Zaliapin & Ben-Zion 2013/2016, Morton 2023, Holtkamp & Brudzinski 2011, Nishikawa & Ide 2017; never "first".
- P-14 yes: test the Axial frequency-magnitude shape against a spectral-Mw threshold; fold into the D-B091 Axial anchor
  gap; Methods/supplement only.
- P-12 yes: "yes and make me an HTML file that i can visually see the waveforms and label yes or no" (seq 78: "get
  these started"). The 153 events of the three onshore quarry-like families (PU 41, PU 1262, MSH 130) get a waveform
  viewer with yes/no labels before any onshore swarm statement. Sending our ComCat blast labels to McBrearty is the
  PI's step, not decided.
- P-15 yes to all ("ok go ahead"): add the 21st ComCat Mw event; note the v5.1 raw_ID mismatch (about 43 % of rows);
  digitise the Kuna 2020 and Chen & McGuire 2016 areas; rerun the claims register on v6.3 after G2.
- P-1 yes: keep and flag the 2,502 v4B events with no v4 or v6.1 row, report with and without, count the symmetric set,
  and "show me where they are" (a map).
- P-2 NO to the note: "no we have to fix it ourselves with a velocity model". Above-surface v4B events are not sent to
  McBrearty; we relocate them ourselves in our velocity model. Never clamp (fix-root-cause rule).
- Before the v6.3 primary: P-22 yes (amendment computes the calibration at the v6.3 cells, reviewed before the runner
  reads data; owner main session); P-18 (a) (fix the K3 code to fit magnitude conversions separately for ocean-bottom
  and land segments, as the rules say); P-17 yes ("ok but that still seems overkill"); P-19 yes ("fine - also overkill
  to me"); P-6 yes (freeze the magnitude chain and station-term recipe before the v6.3 primary reads data).
- Order of work (main session): P-17, P-19 and P-22 apply to the T1/T2 design that the P-20 reframe replaces. They are
  implemented only for whatever design survives the reframe amendment and the D-B179 audit; the PI's overkill remarks
  go to that audit. P-18 (a) is a code correctness fix and goes ahead.
- Not answered: P-5, P-7, P-8, P-21 (P-5 and P-21 drew "overkill" comments, seq 159 and 163). They go to the audit.

### D-B178 Depth-support questions PQ1-PQ23 and PQ3-PQ51 as recommended, and P-DF8 (adopted 2026-12-10 19:49-21:08 PST, PI)
PI, same doc and record as D-B177. Questions and recommendations as in
/wd1/mdenolle_data/paper_plan/cascade_driven/depth_support_1208/README.md.
- PQ2 (b): land-path work now; everything that rests on OBS times after the grid repair; then the model fixes as a set.
- PQ1 (a) and (c): a model arm with published Vancouver Island crust, mantle and slab after a literature check; until
  then flag land-P-dominated depths. PQ51 yes: an exact S check at a few land stations first, then a land-path S change.
- PQ3: "follow publication numbers": lower oceanic-mantle Vp/Vs from 1.75 toward the published 1.67-1.71 (about 1.70)
  after the grid repair; sediment and Moho kept; a Moho gradient tested separately.
- PQ4: model the wedge (D-B172), "do NOT drop picks"; shelf/slope station = seafloor shallower than 2.0 km and landward
  of the deformation front, 1.5 and 2.5 km as sensitivity.
- PQ8, PQ44, PQ48, PQ49 as recommended (one above-seafloor node rule at the next build; Endeavour ridge Vp/Vs 1.72 kept,
  sensitivity later; audit the listed station deviations against the forward check and waveforms; station terms from
  well-constrained events, on copies, once the grids pass).
- PQ40 (a) and P-DF8 (a): inventory sensor elevations and metadata depths for all stations; place stations at their
  metadata depth at the next grid build, retiring the D-B005 rule then.
- Catalog recipe at the next build, as recommended: PQ9 (c) (finer initial grid and a check against the it2 solution);
  PQ11 (floor kept, with the listed flags and classes); PQ12/14/41 (best-fit depth plus expectation depth, sig_z and
  floor share; unconstrained mark; separate group for two-minima, far-only and unbounded events; rule fixed before any
  G2 rerun); PQ13; PQ15 (ComCat hypocentre for 900001-900003, NLLoc in extra columns); PQ16 (321 unlocated rows out with
  reason flags; add the Mount St Helens and Mendocino equal-time windows to the D-B108 test-signal list); PQ18; PQ20;
  PQ22; PQ50 (every reading with and without impossible references); PQ19 (epicentral for tensor matches and magnitude
  anchors until a catalog passes G2 offshore; amends D-B171).
- PQ17 and PQ46, with an addition: "output a report with an HTML page and waveform plots" for every flagged Blanco
  event (55 deep after BB200 died in 2013-09, 133 with unassociated BB200 picks) and for the 127 blasts deeper than
  20 km.
- PQ10 (a): list the 147 trapped v6.3 events as known errors in the v6.3 notes.
- PQ21 yes: rebuild the master.parquet moment-tensor column from the D-B171 matches, retire the ver_3 file as default in
  four scripts, fix the missing-ID collapse in b_master.py.
- PQ5 (a): dated correction under D-B172. The 12-08 figure of -1.4 km (Hutchinson-matched depths without the four
  shelf/slope stations) came from solutions in the water; with the topography floor it is +10.9 km. The wedge stays
  justified by the late S, but it fixes only part of the bias.
- PQ23: "we fix the dates ourselves" for the 21 date-fix events; that item and the above-surface item (P-2) leave the
  note to McBrearty. The main session drafts the note with the other items (origin-time lag, Axial/Endeavour
  association, two bad rows) for the PI to send. PQ45 yes: ask the Krauss 2025 authors about the KEMF days; the main
  session drafts, the PI sends.
- Open: the sig_z limit for PQ12/14/41 (the PI's value; 171 of 279 deep-pass rows exceed 20 km); the G2 rule questions
  PQ24-PQ43 (D-B179 audit first); PQ39 (waits on depth-fix Q9).
Limits unchanged: no registration, production grids, catalog relocation, Zenodo or public pages without the PI.

### D-B179 Independent audit of the whole test design against Science Advances practice (adopted 2026-12-10 21:01 PST, PI)
PI, doc comment seq 367 on the G2 rules heading: "I want an independent audit to revisit this whole thing to avoid over
engineering test. The goal is to understand the science at the level of rigor expected from Science Advances papers
(check the references to match expectations)".
- A reviewer with server access that did not build the S1 rules, G2 rules or the depth studies audits them: S1 RULES and
  amendments, the P-20 reframe, the G2 depth gate and its PQ24-PQ43 rules, the depth-fix and depth-support work.
- Benchmark: what published papers of this kind actually show (Science Advances and comparable journals on swarms,
  declustering, OBS catalogs and offshore depths), with every reference opened and checked, not cited from memory.
- Output: keep / simplify / drop for each test or gate, what a reviewer will ask that the design does not answer, and
  the minimum set the paper needs. It replaces nothing by itself: the PI decides from it.
- The first-pass audit section another Claude session added to the doc on 12-10 (no server access, references from
  memory) is an input, not the audit.

### D-B180 Depth: go to the Bayesian minimum 1D on real data and relocate the tile events; drop the over-built checks (adopted 2026-12-11 05:58 PST, PI)
PI, main session, 2026-12-11 05:58 PST (transcript 89faece1 line 13867), verbatim: "i have answered all of these
questions but many asked if this was overall overkill. we need better depth constrains, you had proposed in past
session a hybrid (as testing among all possible methods) 1D bayesian model to determine and relocate events to see if
that improved the depth ." The proposal meant is D-B173 (b) (ranked second in the 12-08 depth_alt survey):
a transdimensional Bayesian minimum 1D per sub-region after Ryberg & Haberland 2019, with hierarchical P and S station
terms and joint hypocentres (code bayes1d, depth-fix track B).
This answers the depth-fix study's open questions of 12-10 16:10:
- Q6 update 2: no stage 2 and no B2 synthetic suite (235 core-h). One sampler repair only: the tempering ladder (30-40
  levels up to temperature 20, or hot levels redrawn from the prior), checked once on syn50 with a paired comparison of
  truth-start and random-start chains (it replaces the D-B175 band rule). Priors from published ranges (Vp/Vs floor
  near 1.6 below the sediment, not 1.45; PQ3). If the repaired ladder still leaves start memory, stop and report.
- Then B3 on real data in the two D-B173 tiles, Nootka-Explorer seaward and Blanco: v6.3 picks, about 500
  well-recorded events per tile, uninformative prior, 2 seeds; posterior 1D Vp and Vs, station terms and event depths.
  Relocate all tile events with NonLinLoc in 50-200 posterior draws.
- Score with what a reader understands: depth against independent catalogs (Hutchinson, Morton 2023, Kuna 2020 /
  Lange OBS at Blanco, ComCat), epicentral matching (D-B171, PQ19), and S-P at the nearest OBS; side by side with v6.3
  (v0.5.2 + SSST) and the network 1D arm. A real depth-velocity trade-off is reported as posterior width, not tested
  away.
- Q9 update (step 2), Q10 (SSST chain screen), Q7 update 3 (per-node OBS grids) and Q11: not run. They come back only if
  the B3 result needs them.
Budget: about 150-200 core-h (B3 cost table: 40 core-h per unit, x1.5-2 for load, plus about 20 for relocation), at most
40 cores, nice 15; ask above 1,000 core-h. Nothing registered, no production grids, no catalog-scale relocation, no
public pages without the PI. Gorda, Mendocino and the forearc units only after the two tiles show a result.
[Note 2026-12-11 06:10, main session: the 150-200 core-h figure leaves out tempering. A 30-40 level ladder multiplies each chain's cost by about the number of levels, so B3 may cost several hundred core-h or more. The study costs B3 from the rate measured in the ladder check. If that exceeds 1,000 core-h, it first cuts the events per tile (for example to 200), then asks the PI.]

### D-B181 Headline as a contrast in swarm share; Bayesian 1D at Blanco first; plan the swarm relocation (adopted 2026-12-11 12:59 PST, PI)
PI, main session, 2026-12-11 12:59 PST (transcript 89faece1 line 14222), answering the main session's four questions
on the independent audit (D-B179; /wd1/mdenolle_data/paper_plan/audit_1211/AUDIT.md), verbatim: "The paper headline
does not have to be dry cut: the portion of swarm still increases in hot plate boundaries, that's sufficient for a
headline. 3. go with A. 4. go with A."
- Headline: the share of swarm seismicity increases at hot plate boundaries. The paper does not need to show that cold
  boundaries are pure cascades (the audit's A2 finding: SUPPORTS BOTH 0.001 at the planning sizes, power_summary.md).
- 3 A: the Bayesian minimum 1D runs at Blanco first; Nootka only if Blanco improves. The depth-fix study stopped at
  08:02 under the D-B180 rule (L1: the ladder repair left 0.90 km of start memory in the terms-held control arm C2; the
  free arm A0 passed the paired rule but no ladder made a round trip; pi_escalations/escalation_L1_stop.md v2). The
  main session reads 3 A as the go for that note's option B, step 1, at Blanco only: B3 in the free configuration A0 at
  500 events with 4 random-start seeds and the level-parallel driver (about 128 core-h, about 8 h on 40 cores),
  scored on the events' own posterior depths against the Lange 2026 pairs and near-seafloor S-P, beside v6.3 and the
  network 1D arm with the same picks (about 5 core-h). A seed spread larger than the location error means the trap
  carries into real data: stop and report. Step 2 (relocating the Blanco set in 50 posterior draws) only if step 1
  moves depths toward the references by more than the location error. Recovery gate (the note's second question): a
  miss counts only above max(0.5 km, 0.25 sigma_z), the D-B179 location-error criterion. No separate verifier: the
  seed spread is the check. Nootka waits.
- 4 A: the main session plans waveform double-difference relocation of the largest hot-segment swarms, to test
  migration, with its cost; it comes back to the PI for a go.
- Open: audit question 1 (adopt the minimal design; the PI asked why the tests use a few hundred events when the
  catalog holds about 200,000) and question 2 (the running S1 run on v4B).

### D-B182 Adopt the audit's minimal design for the swarm-share analysis; the S1 run on v4B finishes (adopted 2026-12-11 13:10 PST, PI)
PI, main session, 2026-12-11 13:10 PST (transcript 89faece1 line 14532), verbatim: "1 yes adopt minimal design, let
S1 continue". This answers questions 1 and 2 on the independent audit (D-B179; audit_1211/AUDIT.md section 3), after the
main session explained that the S1 tests use a few hundred events per cold segment because of one common cut at
M 2.15 (v6.1: 171,997 events, 130,830 with a magnitude, 9,206 at M >= 2.15), while each segment keeps thousands at its
own completeness.
The design (audit section 3, headline of D-B181: the share of swarm seismicity increases at hot boundaries):
- Completeness Mc(t) per segment and per OBS deployment epoch, recording gaps excluded; b-values by the standard and
  b-positive methods (Methods/supplement only: the PI rule that Mc is a data-product property, not science).
- Event labels on epicentral distance with the Zaliapin & Ben-Zion nearest-neighbour method: background, swarm,
  mainshock-aftershock; each segment at its own Mc per epoch; the common Mc is a cross-check only.
- ETAS cross-check with a time-varying background; the old T1 becomes the ETAS side of the labels: each segment's share
  of events in excess windows, with an interval. For cold segments, an upper bound on that share (the purpose of P-5).
- Label checks: location jitter (Monte Carlo within each event's error), Mc + 0.3, NND and ETAS parameters, catalog
  version (v6.1, v6.3, v4B), time-shuffled catalogs, matched degradation of the hot/cold contrast, synthetic accuracy.
- Known answers: the 2015 Axial eruption, the 2014 Mw 6.8 Gorda sequence, the Blanco swarms of Kuna et al. 2019.
- Swarm migration by double-difference relocation of the largest swarms (D-B181 4 A, plan pending).
- Absolute depth only near stations, checked with S-P; G2 is off this paper's critical path (labels and segment
  assignment are epicentral). The depth-fix Blanco run of D-B181 goes on as its own question.
Dropped for this paper: the decision table, Holm and Benjamini-Hochberg, FRAGILE, the size-cell calibrations (P-4,
P-22, A6), P-17, P-19, T3 and T4 as tests (descriptive supplement at most), and 12 of the 18 controls (audit 2.3 lists
them). This supersedes those parts of D-B177 for the v6.3 analysis; P-18 (a) and the record fixes stay.
The S1 run on v4B (pgid 3309439) runs to its end under its committed rules, as an exploratory catalog-version
comparison; its result is reported as such, INCOMPLETE or FRAGILE where its rules say so.
Owner: the v4b_ds study lead writes the short rules for this design and runs it, cost first; tens of core-h expected
(audit). No catalog registration, Zenodo or public pages without the PI.

### D-B183 Relocate the hot-segment swarms with cross-correlation and GrowClust3D, and test migration (adopted 2026-12-11 13:28 PST, PI)
PI, main session, 2026-12-11 13:28 PST (transcript 89faece1 line 14805), verbatim: "go with the swarm relocation".
Plan: /wd1/mdenolle_data/paper_plan/swarm_reloc_plan_1211/PLAN.md and swarms.csv (D-B181 4 A), as written:
- 12 swarm-like sequences of v6.3 (4,804 events; Axial 2015 eruption, 8 Blanco, 2 Gorda Ridge, 1 south of Endeavour),
  chosen by single linkage at 5 km and 12 h, at least 40 events, largest event under half the summed moment. All 12
  are relocated; only the 7 that the v6.1 nearest-neighbour labels call swarms count in the paper-level reading.
- Cached waveforms and the 11-25 cross-correlation times (tomo_v1/cc_dt_all), topped up for 223 events and the
  unmeasured pairs (3-15 Hz, CC >= 0.7, triangle-closure cut); the 4 OBS with uncorrected clock drift are dropped.
- GrowClust3D (hypoDD v1.3 fallback), one published 1D model per segment (Wilcock 2016, Kuna 2019, Braunmiller &
  Nabelek 2008, Weekly 2013); relative errors from a 100-resample bootstrap.
- Migration: diffusion envelope r = sqrt(4 pi D t), constant-speed front and no migration, against 1,000 time shuffles
  per swarm.
Budget about 5 core-h (20 at most), at most 32 cores at nice 15. Outputs private on /wd1 (v6.3 is unpublished): nothing
in git, Zenodo or public pages. One sanity check per step (D-B179, D-B182).

### D-B184 Swarm relocation follow-ups: declared burst-onset test, hypoDD fallback, root cause of the above-seafloor Axial events (adopted 2026-12-12 17:10 PST, PI)
PI, main session, 2026-12-12 17:10:26 PST (transcript 89faece1 line 15388), verbatim: "are we done with the background
jobs? and try the 3 recommended decisions for the 3 tests". It answers the three recommendations in the main session's
report of the D-B183 results (/wd1/mdenolle_data/paper_plan/swarm_reloc_1211/RESULTS.md, "For the PI").
1. Declared burst-onset test. The rule is fixed here, before any rerun (the D-B183 data have been seen, so this second
   test is reported as declared after the data were seen; the D-B183 test stays the record):
   - Onset t0: the first event of the first 1-hour bin holding at least 5 events and at least 3 times the swarm's
     median count over the hours that hold at least one event. No such bin: the swarm has no burst; report it.
   - Spatial origin: the median relocated position of the first 5 events from t0.
   - Window: t0 to t0 + 24 h, or to the swarm's last event if sooner.
   - Unchanged from D-B183: the three models (diffusion envelope r = sqrt(4 pi D t), constant-speed front, no
     migration), 1,000 time shuffles, at least 30 relocated events in the window, epicentral distance where the
     vertical error exceeds 3 times the horizontal one.
   - One sanity check: the same test with 12 h and 48 h windows, reported as a spread, not as further tests.
2. hypoDD fallback (catalog plus CC times) for the counted Blanco swarms that relocated poorly in GrowClust3D:
   BL-2013-10, BL-2013-11, BL-2014-02 and BL-2015-06 (BL-2012-10 is kept as relocated). Same 1D model, picks and CC
   times as D-B183; bootstrap or hypoDD errors reported. Then the D-B183 test and the declared test of item 1 on any
   swarm that reaches 30 events.
3. Root cause of the 36 Axial events relocated 0.2-1.0 km above the seafloor (AX-2015-04) before any figure uses these
   locations. Never clamp or remove them (PI rule: an impossible location is a computation error). The first suspect
   is the depth datum: the seafloor-referenced 1D model against station elevations and the start depth. Fix the cause,
   rerun Axial, refit items 1 and the D-B183 test there.
Budget a few core-h (stop and report above 20), at most 32 processes at nice 15. Outputs private on /wd1 next to the
D-B183 results (v6.3 is unpublished): nothing in git, Zenodo or public pages. One sanity check per step (D-B179).

### D-B185 Stop the S1 run on v4B (adopted 2026-12-12 17:15 PST, PI)
PI, main session, 2026-12-12 17:15:31 PST (transcript 89faece1 line 15679), verbatim: "stop S1, why are there so many
tasks to do?". It answers the main session's 17:12 question, which reported that the run (pgid 3309439, started
2026-12-08 16:45) had done 9,110 of 56,162 tasks in 96 h, with about 68,000 CPU-h (about 47 days on 60 cores) left at
the measured rates, all of it calibration (RULES 4.6), which D-B182 dropped.
- Stopped 17:15:45-17:16:00 PST with SIGTERM to the process group; 0 processes left. 5,831 CPU-h used in all.
- Kept: the main-phase output of all 37 settings with a main phase, in
  s1_v4b/run_v4B_s1_input/runs/<setting>/ (raw p-values; no 4.6 calibration and no decision step ran, so no verdict).
  It is reported only as an exploratory catalog-version comparison (D-B182), never as a test result.
- Why so many tasks: RULES 4.6 simulates 100 catalogs per testable segment per setting and runs T1-T4 on each with
  99 + 99 resamples; 37 settings (main + controls) x 15-21 segments x 100 = 56,162 tasks, about 1.6 CPU-h each
  (2.2 times the EL-031 estimate).

### D-B186 Close the Bayesian 1D route; score only the network 1D arm at Blanco (adopted 2026-12-12 17:16 PST, PI)
PI, in the depth_fix session, about 2026-12-12 17:16 PST, verbatim: "go with A" (recorded by the study in
PI_ANSWERS_2026-12-12_B3stop.md, md5 86b1229a, ledger EL-282). Confirmed in the main session 17:28:13 PST (transcript
89faece1 line 15822): "send the go with A in depth_fix for me".
It answers EL-281 (pi_escalations/note_B3_blanco_stop.md): the D-B181 step 1 run at Blanco stopped on the seed-spread
rule (74 of 498 events, 14.9 % > 10 %; 129.5 core-h), and its column fails the literature mantle prior (Vp 6.82 km/s
at 10 km below the seafloor against at least 7.51).
- Option A: the Bayesian minimum 1D route closes (Blanco stopped, Nootka not started). Score only the network 1D arm
  C-250 against v6.3 at Blanco on the registered rows (Lange 2026 pairs, near-OBS S-P), one figure without the
  Bayesian series (RULES_S1 DEV-007, bbe72a53). Under 1 core-h. Running since 17:16 (plan EL-283).
- The chains stay on /wd4; nothing is deleted or registered.

### D-B187 Revoke the p-value significance machinery of the catalog tests (adopted 2026-12-12 17:28 PST, PI)
PI, main session, 2026-12-12 17:28:13 PST (transcript 89faece1 line 15822), verbatim: "revok the p statistical
significance that was taking over the tasks".
- Revoked for the cascade-vs-driven paper: the S1 p-values (T1-T4), the RULES 4.6 calibration, power and synthetic
  size studies, multiple-testing corrections, decision tables and verdict labels built on p-values
  (RULES_catalog_tests.md and its amendments). No new run computes them. Completes D-B182 and D-B185.
- The evidence is descriptive: per segment, the shares of background, swarm and mainshock-aftershock events (nearest-
  neighbour labels) and the ETAS excess share, each with an interval (bootstrap, location jitter, catalog version),
  plus the known answers. The headline stays D-B181: the swarm share rises at hot boundaries.
- The 37 main-phase outputs of the stopped v4B run stay on disk; their p-values are not reported.
- Not covered: the swarm migration test of D-B183/D-B184 (time shuffles, minutes of compute) stays unless the PI says
  otherwise.

### D-B188 Rerun the swarm GrowClust3D relocations with at least 5 linking event pairs per merge; skip Gorda (adopted 2026-12-12 18:00 PST, PI)
PI, main session, 2026-12-12 18:00:10 PST (transcript 89faece1 line 16017), verbatim: "yes, rerun with 5 linking pairs,
skip Gorda". It answers the two questions in the main session's report of the D-B184 results.
- Rerun GrowClust3D on the 11 swarms it relocated (D-B183), with the D-B184 merge-guard fix (guard after re-centring,
  code/clustertree_fixed.jl) and one new rule: two clusters merge only if at least 5 event pairs link them. Clusters
  that fail it stay separate; nothing is moved, clamped or removed.
- Then the D-B183 record test and the D-B184 declared test (24 h, with the 12 h and 48 h spread), unchanged.
- hypoDD is not used for any figure (D-B184 results: events above the surface, damping-dependent, depths to 68 km);
  its outputs stay on disk as a failed fallback. GR-2015-08 stays unrelocated.
Budget a few core-h at most, at most 32 processes at nice 15; outputs private on /wd1 next to the D-B184 results.

### D-B189 Blanco depth: settle the Lange 2026 datum (A) and run the full-set rescore (B) in parallel; a separate agent assesses P-wave polarization for depth (adopted 2026-12-13 06:18 PST, PI)
PI, main session, 2026-12-13 06:18:24 PST (transcript 89faece1 line 17602), verbatim: "go with A, send B somewhere,
alternative options to send in a third agent: what about using polarization of P waves for depth constraints (being
aware that OBS may have misorientation in the horizontals that have been disclosed in the OOI Cascadia Initiative docs
and are noisier in the horizontal components due to seafloor bottom currents). report what you think we can do with P
wave polarization to constrain depth since ray tracing is so dependent on it." It answers depth_fix EL-290
(note_S2_c250_blanco.md: the D-B186 score gave no change against Lange 2026 below sea level, worse below seafloor).
- A: the depth_fix literature agent settles the depth datum of Lange et al. 2026 (supplement, published code, data
  record; the Zenodo README states none). If nothing states it, asking the authors comes back to the PI.
- B: run now, in parallel with A, in its own agent: the network 1D arm (C-250) on the full Blanco relocation set
  (5,950 events, 4,587 Lange matches), short rule written before the run, about 13 core-h within the study limits;
  both datum readings scored; intervals only (D-B187).
- Third agent (main session, /wd1/mdenolle_data/paper_plan/depth_polarization_1213/): what P-wave polarization can
  add to depth, given OBS horizontal misorientation and horizontal noise; physics, sensitivity, literature, a small
  real-data check, a written recommendation. A few core-h at most; nothing is relocated or registered.
Relayed to depth_fix 06:2x (PI_ANSWERS_2026-12-13_S2.md).

### D-B190 Swarm migration: replace the onshore diffusivity reference with marine ridge and transform values (adopted 2026-12-13 06:20 PST, PI)
PI, main session, 2026-12-13 06:20:02 PST (transcript 89faece1 line 17638), verbatim: "on your agent working with the
swarm: you take the reference of Ross et al, who worked on onshore crustal faults in california, i need you to explore
swarm characteristics for permeability and fluid pressure relevant to sea floor oceanic ridges and transform faults".
- The D-B183/D-B184/D-B188 reading used D = 0.03 m^2/s (Ross et al. 2020, Cahuilla, onshore) up to 0.05 m^2/s as the
  fluid-diffusion reference. The swarm agent reviews published permeability, hydraulic diffusivity, fluid-pressure and
  migration-speed values for mid-ocean ridges (hydrothermal and borehole studies, ridge swarms) and oceanic transform
  faults, and redraws the reference bands on the swarm figures with the marine ranges. Our measured D values are read
  against them; nothing is refitted.

### D-B191 Swarm figures: mark relocated depths outside Axial as not resolved; epicentral distance outside Axial (adopted 2026-12-13 06:33 PST, PI)
PI, main session, 2026-12-13 06:33:17 PST (transcript 89faece1 line 18034), verbatim: "yes correct the figures". It
answers the main session's report on the PI's observation "it looks like growclust messed up the reloation at depth:
they always fall into a single bin".
- Cause (main session, from the D-B188 outputs): outside Axial every event started at the swarm-median v6.3 depth;
  GrowClust keeps cluster centroids at the start; unrelocated events (40-94 %) stay at it; relocated depth IQR is
  0.04-1.1 km (2.2 km at BL-2015-06) against 0.8-4.4 km horizontally, because the differential times come from stations
  20-150 km away (median 40-61 km) for events 7-18 km deep. The bootstrap madZ there reflects a depth that did not
  move, not a resolved depth. Axial (stations within 5 km) is the exception.
- Figures: unrelocated events drawn distinctly; relocated depths outside Axial labelled not resolved, no madZ error
  bars; epicentral distance in the r-t figures for every non-Axial swarm (the fitted D of AX-2015-04 and BL-2012-10 are
  expected unchanged; BL-2012-10 already used epicentral distance); index notes rewritten with a dated correction.
- Not adopted: the proposed synthetic depth-recovery test (the PI approved only the figure correction).

### D-B192 Depth: test the near-OBS S-P reference at Blanco (EL-299 A) and run the targeted P-polarization pass (adopted 2026-12-13 08:21 PST, PI)
PI, main session, 2026-12-13 08:21:04 PST (transcript 89faece1 line 18814), verbatim: "run the targeted polarization
pass and test the S-P reference". It answers the main session's 07:4x report on the D-B189 polarization agent and the
depth_fix escalation EL-299 (pi_escalations/note_LD_S3_blanco.md).
- depth_fix, EL-299 option A: the 1D routes at Blanco close with no catalog change. One test of the S-P reference:
  recompute the near-OBS S-P depths with each OBS's S delay removed and with Vp/Vs 2.0-2.5 in the top crust, and see
  whether the 4 km gap to Lange 2026 (below sea level) closes. Under 1 core-h. External checks: Lange 2026, its SI
  Fig. S2 delays and Fig. 10 Vp/Vs.
- Main session: the targeted P-polarization pass recommended in depth_polarization_1213/REPORT.md, at Blanco, Gorda
  and Axial (about 1-2 core-h, nice 15): S-P root choice at the nearest OBS, the catalog depth split tested station by
  station, group depths for swarms within about 1.5 times their depth of a working OBS. Group depths only; nothing is
  relocated, registered or published (v6.3 stays local). Regional sPn/pPn is not part of this decision.

### D-B193 Publish the updated P-polarization report on the reports hub, with a Methods section (adopted 2026-12-13 08:30 PST, PI)
PI, main session, 2026-12-13 08:30:30 PST (transcript 89faece1 line 19021), verbatim: "And you will update the report on
polarization and put it on the main page. Or in some aggregate report, or provide this as a method section". It
follows the PI's question at 08:29:26 (line 18988): "do you think it's possible I just didn't pick the right S? Maybe
it's a converted S wave that we're picking?"
- After the D-B192 targeted pass, depth_polarization_1213/REPORT.md becomes one updated report (first pass + targeted
  pass) with a Methods section in bullets (manuscript rule: bullets only).
- Published on gh-pages under shared/ with a row on the hub index. The report uses v6.3, so the page follows the
  shared/swarm-figures conditions: figures and text only, no event-level tables or ids, noindex, unpublished-data
  notice, no local paths or e-mail. This is the fourth public exception for v6.3 material (PI request).
- The PI's S question is answered inside the D-B192 pass: an S-pick check (record sections with the v6.3 S picks,
  H/V and particle motion at the pick, Sp precursor) at BB350, BB480, BB140 and one Z5 OBS, about 0.1-0.2 core-h. Main
  session's first look (sp_depths_v63epi_PRIVATE.csv, 374 events within 5 km): no S-P near the water multiple
  (2.9-6.4 s) and none below 0.9 s (no Ps); one mode per station; Sp would bias shallow, opposite to the observed 4 km.

### D-B194 New offshore depth method: joint station S correction + relative depths from near-OBS polarization and S-P; regional depth phases for M>=3 as the absolute anchor (adopted 2026-12-13 14:57 PST, PI)
PI, main session, 2026-12-13 14:57:43 PST (transcript 89faece1 line 19765), verbatim: "can we somehow simulataneously
solve for 1) velocity correction for S wave beneahth the OBS based on all events seen at 1 stations and 2) relative
depth correction for seismicity using polarization of nearby stations ? even if absolute depth can't be resolved,
relative depth location will be very iportant. Also explore the M3 and above sPn/pPn timing that will help anchoring
the absolute depth of seismicity. this would probably be a new kind of methods tailored to this case of offshore OBS
with unknown velocity model."
- Stream 1 (polarization agent a4c57eedbde958736, resumed): design and prototype a joint inversion per tile for a
  station S-P delay and station factor K at each near OBS and a depth for each event, from near-OBS S-P times and P
  incidence angles (shape across distance; events shared by several near OBS tie the stations). Polarization
  calibrates each station; S-P then resolves relative depths event by event. One synthetic check with the real
  geometry, then Blanco (X9 and Z5 OBS) and Axial (Wilcock et al. 2016 as the check). Cap 4 core-h.
- Stream 2 (new agent): feasibility of regional depth phases (pPn, sPn, water-reflected pwPn) for M>=3 events at
  Blanco and Gorda as the absolute depth anchor, with the crustal Vp/Vs above the source from the pPn/sPn pair;
  compare with ComCat moment-tensor centroid depths and Lange 2026. Public waveforms only. Cap 4 core-h.
- Both: exploration and method design; nothing relocated, registered or published; v6.3 stays local; intervals only
  (D-B187); figures for the PI; "shallow/deep S-P solution" wording.

### D-B195 Synthetic test: can near-OBS differential times resolve relative depths at Blanco? (adopted 2026-12-13 16:08 PST, PI)
PI, main session, 2026-12-13 16:08:24 PST (transcript 89faece1 line 20199), verbatim: "reminder me option A? and run
synthetic test for near OBS differential times". It follows the D-B194 results: the station S-delay pattern is
resolved, but per-event relative depths from absolute S-P with fixed epicentres are not (worse than v6.3 against
Lange and Wilcock); relative depths need differential times, and at Blanco most events have one near OBS.
- One synthetic test on the real Blanco geometry (events, stations and the CC/catalog differential-time pairs actually
  available, D-B183/D-B188 swarm_reloc_1211 inputs), with Axial as the control where Wilcock et al. 2016 resolved
  structure with double-difference. Known relative structure in the truth (dipping plane, two layers, swarm depth
  extent); unknown station delays and a velocity-column mismatch; recovery of relative depth with the current pairs
  and with near-OBS P and S differential times added at CC precision. Target under 1 core-h, cap 2.
- Option A of note_SP_blanco.md is NOT decided by this entry (the PI asked for a reminder).

### D-B196 Retire the Kuna-column near-OBS S-P depths as a depth judge at Blanco (adopted 2026-12-13 16:16 PST, PI)
PI, main session, 2026-12-13 16:16:25 PST (transcript 89faece1 line 20272), verbatim: "yes, retire the S-P judge at
Blanco". It answers option A of depth_fix pi_escalations/note_SP_blanco.md (D-B192 S-P reference test).
- The near-OBS S-P depths computed in the Kuna 2019 column are biased deep at Blanco: the column is too fast in S just
  under the OBS ((ts-tp)/tp 0.94-1.10 against Lange's observed 1.22-1.27), and it is v6.3's own Blanco top, so it is
  not an independent judge. They are retired as a depth judge at Blanco.
- Lange et al. 2026 (read as below sea level) is the only depth judge at Blanco. The S3 result reads "no direction
  against Lange" (P1 +0.07, 4,585 pairs); the S3 "worsens" (bsl), which came from S-P alone, does not stand.
- No catalog change, no compute. Reversible. Options B (ask Lange et al. for delays and Fig. 10 data; PI step) and C
  were not chosen. The D-B192/D-B194 P-polarization results (main session) stand as separate evidence; D-B195 runs.

### D-B197 Real-data joint double-difference relocation: Axial against Wilcock first, then Blanco from a shallow start (adopted 2026-12-13 19:53 PST, PI)
PI, main session, 2026-12-13 19:53:05 PST (transcript 89faece1 line 20494), verbatim: "yes, run joint DD on Axial
first, then Blanco". It answers the D-B195 proposal: GrowClust as set up in D-B183 fails the synthetic Axial control,
while the joint DD solver (ddsynth/code/ddsolve.py, hypoDD-like, cluster centroid held at its start) passes it and
recovers Blanco relative depths from the existing differential times only if the cluster starts no deeper than the
truth (above the model Moho).
- Stage 1, Axial (AX-2015-04): joint DD on real data (D-B183 CC dt, with and without catalog-pick dt), Wilcock 2016
  column. Check, written before running: relative depths of events matched to the Wilcock et al. 2016 DD catalog
  (McBrearty matcher, epicentral) agree better than the v6.3 start and the D-B188 GrowClust result do (Spearman and
  IQR of differences, with bootstrap intervals), and the caldera section shows Wilcock's ring-fault geometry. If not,
  stop and report before Blanco.
- Stage 2, Blanco (BL-2012-10; BB350 and BB480 groups): same solver, Kuna 2019 column, existing dt only (no new CC).
  Starts: Lange et al. 2026 group median depth (read below sea level, D-B196) and 1.5 km shallower; the v6.3-depth
  start shown for reference. The centroid is held, so only relative depths are read; they are compared with Lange's
  relative depths, v6.3 and D-B188 GrowClust. Model Moho +-1 km sensitivity on one start.
- Target 1 core-h, cap 2. Nothing registered, published, pushed or written into a catalog; v6.3 stays local; intervals
  only (D-B187); figures (map, across-strike sections, depth through time) for the PI.

### D-B198 Stop the relocation route for relative depths; mark the Axial swarm depths as not resolved on the swarm page (adopted 2026-12-14 05:54 PST, PI)
PI, main session, 2026-12-14 05:54:26 PST (transcript 89faece1 line 20888), verbatim: "yes, stop relocation and add the
note to the swarm page". It answers the D-B197 result: the real-data joint DD failed the pre-written Axial check
against Wilcock et al. 2016 (depth order worse than the v6.3 start; drifts away even from Wilcock's own locations;
every one of our solutions puts the west caldera wall about 1 km shallower than the east, Wilcock 0.3 km), so Blanco
was not run.
- No further double-difference or GrowClust relocation for relative depths (Axial or Blanco). D-B188 relocated depths
  are not resolved at Axial either (D-B191 already covered the other swarms).
- Public page shared/swarm-figures: dated D-B198 notes at the header, the depth-start bullet, the 3D bullet, the
  diffusion notes (the Axial D uses 3-D r and is not refitted) and the AX-2015-04 (c) sections, with the Wilcock
  comparison numbers (intervals only). Script swarm_reloc_1211/code/apply_note_DB198.py (rerun after any rebuild).
- Not decided here: using the Wilcock et al. 2016 catalog as the Axial depth reference in figures; an epicentral
  refit of the Axial diffusion D.

### D-B199 v4B against Wilcock et al. 2016 relative depths at Axial; tomoDD at Nootka requested (adopted 2026-12-14 06:03 PST, PI)
PI, main session, 2026-12-14 06:03:49 PST (transcript 89faece1 line 21065), verbatim: "yes, run the v4B vs Wilcock
comparison at Axial. And let's run tomoDD on Nootka". It follows the main session's step-back summary (v4B is the
best offshore catalog on every independent depth reference; our own offshore relocations deepen events).
- Part 1 (running, main-session agent, cap 0.2 core-h, no relocation): v4B against the Wilcock et al. 2016 DD
  catalog for AX-2015-04, matched with McBrearty's matcher (v4B origin-time offset measured first); relative-depth
  Spearman and IQR with bootstrap intervals, wall offset, early-deep metric and dips, beside v6.3, D-B188 GrowClust
  and the D-B197 joint DD on the common matched set. Output depth_polarization_1213/ddreal/ (v4B stays local).
- Part 2 (held for one PI question before any compute): tomoDD at Nootka-Explorer was already run in the D-B158/
  D-B161 pilot (ridges_north_v2 tile, 53 runs, repeated with the mins-1 tracer on 12-07). There, seaward of the
  front (no picked OBS within 20 km, median 77 km), tomoDD keeps its start depth (27.3 of a 30.9 km offset; 9.9 of a
  10 km start span) and NonLinLoc's 95 % depth interval is 39 km. The main session asked the PI what a new run should
  test before launching it.

### D-B200 Nootka: no new tomoDD run, keep v4B; independent review of the offshore-depth strategy (adopted 2026-12-14 06:07 PST, PI)
PI, main session, 2026-12-14 06:07:04 PST (transcript 89faece1 line 21198), verbatim: "option A. then send another
independent agent to reflect on the entire strategy we have taken and deep research alternative for depth offshore.
explore tomography, relocation, both, find any weakness in the current methods that can be improved. do not spend more
than $300 in usage credits and write a report before you get there."
- Option A (answers D-B199 part 2): no new tomoDD run at Nootka-Explorer; v4B stays the Nootka location set (the
  pilot showed tomoDD keeps its start seaward, where no picked OBS lies within 20 km).
- Independent review (main-session agent, no relocation or inversion runs): reconstruct the strategy from the primary
  records, find weaknesses in the current methods (picks, models, NonLinLoc, tomoDD, double-difference, station terms,
  S-P, polarization, gates and references) and research alternatives for offshore depth in tomography, relocation and
  joint methods, with a ranked list and a cheap first test for each. Output
  /wd1/mdenolle_data/paper_plan/strategy_review_1214/.
- Budget: under 300 USD of usage. One agent, no sub-agents or workflows, internal caps on tool calls and web use, the
  report returned before the caps; the main session tracks token use and stops further work well before the limit.

Erratum to D-B199 (main session, 2026-12-14 06:29 PST): the D-B199 preamble "v4B is the best offshore catalog on every
independent depth reference" is wrong. It held only for median offsets at Nootka seaward, Blanco (all matched events)
and the MT centroids. At Axial v4B is worse than v6.3 against Wilcock 2016 (Spearman 0.18 vs 0.27; ddreal/
REPORT_v4b_wilcock.md); at Gorda v4B is +15.1 km against Morton (n 79); at Blanco v4B's event-level rank correlation with
Lange is 0.07 against 0.25 for v6.1 (D-B200 review, strategy_review_1214/REPORT.md).

### D-B201 R3 of the D-B200 review: simple OBS forward fix and a fairer NonLinLoc error model, forward check then one Blanco relocation (adopted 2026-12-14 06:36 PST, PI)
PI, main session, 2026-12-14 06:36:05 PST (transcript 89faece1 line 21490), verbatim: "let's do R3". R3 of
strategy_review_1214/REPORT.md, as written there; the PI chose it over R1/R2 (not run).
- Stage 1, forward check (minutes): in the v0.5.2 grids, remove the slow top (water excluded) under each OBS and carry
  its exact 1D vertical P and S time as a per-station delay; place stations at their metadata depth (not the D-B005
  model-seafloor rule). Pass, fixed before running: p95 |error| <= 0.05 s (P) and <= 0.1 s (S) at >= 12 of the 14 VW2-A
  geometries. These tolerances are matched to pick noise and replace the 0.02-0.035 s / 0.2 km rules that blocked D1D
  (review question 6, taken as accepted by choosing R3). If it fails: stop and report.
- Stage 2, only if stage 1 passes: relocate one stratified sample of Lange-matched Blanco events with NonLinLoc in the
  fixed grids, (b) with the D-B069 error model and (c) with a travel-time-scaled, station-correlated error model
  (LOCGAU about 0.1 s with a 30 km correlation length plus LOCGAU2 about 0.02 of travel time) and a larger oct-tree;
  v6.3 is (a). Scored once against Lange 2026 (bsl per D-B196; bsf reading shown beside), Spearman and median offset
  with bootstrap intervals, by distance to the nearest picked OBS. Figures for the PI.
- Main-session agent; target 5 core-h, cap 12; grids on /wd4 (/wd1 is 97 % full). Nothing registered, no catalog or
  production grid changed, v6.3 stays local; intervals only (D-B187).

### D-B202 Visual comparison of v4B and v6.3 against peer-reviewed catalogs, Axial first then every offshore region (adopted 2026-12-14 06:41 PST, PI)
PI, main session, 2026-12-14 06:41:31 PST (transcript 89faece1 line 21630), verbatim: "i am surprised to see v4b perform
so poorly at axial against v6.3, can we have more visualization of these comparisons and against peer reviewed
publication catalogs?"
- Part A, Axial: maps, offset vectors, offset histograms, depth-depth scatter, sections, depth below seafloor, depth
  through the 2015 eruption, a 3D view, and light diagnostics of the v4B mislocation (spatial sigma, pick counts, picks
  before origin), for v4B and v6.3 against Wilcock et al. 2016 and Axial.MLDD (Waldhauser et al. 2020; Wang et al. 2024).
- Part B, every offshore region with a peer-reviewed catalog that overlaps 2010-2016 (Blanco, Nootka-Explorer,
  Endeavour, Gorda/MTJ, Mendocino, offshore forearc): the same panel set, binned by distance to the nearest picked OBS,
  and one cross-region summary. Datum shown both ways where unstated.
- Main-session agent, no relocation, cap 2 core-h; private local pages (v4B and v6.3 unpublished); intervals only.

### D-B203 R3 option B: forward check of F2a's angle-dependent (slant) OBS station leg, then the D-B201 stage 2 only if it passes (adopted 2026-12-14 07:02 PST, PI)
PI, main session, 2026-12-14 07:02:04 PST (transcript 89faece1 line 21973), verbatim: "yes, run the slant-leg check".
Context: D-B201 stage 1 failed (10 of 14 against 12; vertical delay fails at NC89.NV and BIB.CN in S; at the Blanco OBS a
vertical delay undercounts slant S by up to 0.3 s; r3_obs_fix_1214/REPORT.md).
- Forward check (minutes): F2a's slant station leg (strip zone, Grid2Time source 2 km below the local sediment base,
  slant tau(p) station leg, exact 1D near zone within 8 km; F/F2a/F2a_notes.md section 1, with the stage 1b corrections)
  at the same 14 VW2-A geometries against the same exact times, plus the four Blanco OBS for information. Same pass rule
  as D-B201, fixed before running: p95 |error| <= 0.05 s (P) and <= 0.1 s (S) at >= 12 of 14. Stations at metadata depth.
- Known risk recorded before running: F2a's 1D incidence test already failed the slant leg at a 3 km wedge (S p95 0.17 s).
- If it passes: D-B201 stage 2 as written (one Lange-matched Blanco sample, error models (b) and (c), v6.3 as (a)).
  If it fails: stop and report; no stage 2.
- Main-session agent; same caps as D-B201 (target 5 core-h, cap 12, grids on /wd4); nothing registered, v6.3 local,
  intervals only (D-B187).

### D-B204 Finish the D-B203 step 2 Blanco relocation within the D-B201 cap (adopted 2026-12-14 07:55 PST, PI)
PI, main session, 2026-12-14 07:55:50 PST (transcript 89faece1 line 22504), verbatim: "yes, finish the Blanco relocation".
Context: D-B203 step 1 passed 14 of 14 (slant leg; vertical delay 10, production 4; all four Blanco OBS within tolerance;
1D test only; r3_obs_fix_1214/slant_B/REPORT.md). Step 2 stopped at the agent's own 8 core-h grid rule after 4.7 core-h,
before any (b) or (c) relocation.
- Finish as fixed in slant_B/CHECK_stage2.md: remaining 44 OBS slant grids, arms (b) and (c), parse with it0, score once
  against Lange 2026 (bsl; bsf beside), intervals by distance to the nearest picked OBS, figures for the PI.
- About 5.9 more core-h; total about 10.6 within the D-B201 cap of 12 core-h. Stop and report if the total would pass 12.
- Nothing registered, v6.3 local, intervals only (D-B187).

### D-B205 v4B is the primary catalog for the swarm share; rerun the labels and checks on v4B with McBrearty's own magnitudes (adopted 2026-12-15 13:30 PST, PI)
PI, main session, 2026-12-15 13:30:32 PST (transcript 89faece1 line 23283), verbatim: "yes, make v4B primary and rerun
with Ian's magnitudes".
Context: main-session answer of 2026-12-15 13:06 PST (figures /wd1/mdenolle_data/paper_plan/swarm_share_1215/): the
D-B182 stage A labels use epicentres, times and magnitudes, no depth; all three arms used v6.1 magnitudes (the v4B arm =
v4B places + v6.1 M, D-B168); offshore v6.1 M are compressed (mag_bias/VERIFICATION.md, deficit slope 0.59), and the
magnitude gap is one of the three typing criteria. Disclosure: when asking, the main session did not restate the 12-08
plausibility finding on v4B magnitudes (D-B168: Axial 2015-04-24 events of M 5.0-5.85 without ComCat counterparts; large
events off ComCat Mw by 0.5 or more, both signs); it reported it to the PI right after this answer.
- Supersedes, for the swarm-share analysis, D-B167/D-B168 "v4B-promotion: never" and "S1-v4B-magnitude: v4B M not used".
  Catalog-version checks: v6.3, v6.1 and v4B places + v6.1 M, as computed in stage A. S1 stays stopped (D-B185).
- Run (v4b_ds study lead, RULES_minimal under D-B182 and D-B187): stage A labels and the stage B label checks on v4B
  places + v4B magnitudes (s1_v4b_input.py --magnitude v4BM), Mc per segment and epoch recomputed; events new in v4B
  enter; both typing rules side by side; no ETAS run.
- One sanity check: v4B M against ComCat Mw, Lange 2026 and Ren 2023 per segment, with the D-B168 cases listed. No event
  is dropped or corrected for it.
- Figures for the PI: the three summary figures with v4B as primary, and one page per swarm cluster (map with plate
  boundaries and coastline, distance-time, magnitude-time).
- Cap about 3 core-h; stop and report above it. Private: nothing registered, pushed or put on a public page.
- Still open: Q-T (typing rule) and Q-E (ETAS share), minimal/PI_QUESTIONS_typing_etas.md.

### D-B206 Swarm labels: each segment's own clustering threshold and a 10 km link cut (answers Q-P with A) (adopted 2026-12-15 14:32 PST, PI)
PI, main session, 2026-12-15 14:32:27 PST (transcript 89faece1 line 23698), verbatim: "yes, rerun with per-segment
labeling between MS-AS sequence and swarm and the 10 km cut".
Context: D-B205 rerun (v4B places + v4B M, 13:52 PST): the pooled nearest-neighbour threshold no longer fits the offshore
segments (v4B M - v6.1 M is +0.7 to +1.1 offshore, about 0 at GS, MTJ, MSH); at BL time-shuffled catalogs reach 47.8 %
swarm against 49.9 % real; BL clusters chain over 166-167 km. The PI judged the swarm identification misleading from the
3D distribution of the events. Main-session check (14:2x PST): on v4B with v6.1 M, BL swarm clusters are laterally
compact (median r90 2.7 km) but span 15-25 km in depth offshore (unresolved v4B depth, not used by the labels); with v4B M
26 of 73 BL swarm clusters span > 30 km; the Gorda 2014 Mw 6.8 cluster spans 111-217 km on both v4B arms. Kuna 2019:
36 of 58 swarms in open time, median 8 events; 14 keep >= 3 labelled events (v4B, v6.1 M), 5 typed swarm.
Main-session reading of "per-segment labeling": each segment's own clustered/background threshold (the 2-Gaussian split
of its log10 eta), which sets the clusters that the typing rules then call swarm or mainshock-aftershock; the typing
rules themselves are unchanged and both are reported (Q-T open).
- Q-P answered: option A. The per-segment variant is chosen after seeing the data and is shown beside the pooled result.
- Link cut: a nearest-neighbour link whose parent-child epicentral distance exceeds 10 km is removed before clusters are
  formed and typed. Run on all four arms (v4B-v4BM primary, v4B-v61M, v6.3, v6.1), shown side by side.
- Checks: shuffled level per segment beside each share; known answers (Axial 2015 eruption, Gorda 2014 Mw 6.8, including
  whether the 10 km cut splits the Gorda aftershock zone); the Kuna 2019 swarms that keep >= 3 labelled events.
- Figures: F1a/F1b and the cluster pages redrawn at the D-B205 readability standard.
- Intervals only (D-B187); private; nothing registered or pushed. Q-T and Q-E still open.

### D-B207 "Segment" means a cluster; mainshock-aftershock grouping uses the rupture length (amends D-B206) (adopted 2026-12-15 15:00 PST, PI)
PI, main session, 2026-12-15 15:00:05 PST (transcript 89faece1 line 23757), verbatim: "i mean by segment should be an
identified cluster of events, MS-AS or swarm cluster or background seismicity. for MS-AS, we need to consider the length
scale of the rupture to group events".
- Correction to D-B206: "per-segment labeling" meant labelling each identified cluster (mainshock-aftershock, swarm, or
  background seismicity), not a threshold per plate-boundary segment. D-B206's "Q-P answered: option A" is withdrawn:
  Q-P (pooled or per-plate-segment clustered/background threshold) is open again. Both threshold variants are run side by
  side, as D-B206 already asked, for the PI to see.
- Link cut, replacing the flat 10 km: a nearest-neighbour link is kept when the parent-child epicentral distance is at
  most max(10 km, L(M_parent)), with L the subsurface rupture length of Wells and Coppersmith (1994), all mechanisms:
  log10 L = -2.44 + 0.59 M (about 6 km at M 5.5, 37 km at M 6.8). The parent's magnitude sets the cut; M is the arm's own
  magnitude (v4B M on the primary arm). The flat-10-km result of D-B206 is kept as the comparison.
- Labels per cluster as before (swarm or mainshock-aftershock by the typing rules; singles = background). Clusters too
  small to type (multiplets) stay reported as their own class unless the PI says otherwise.
- Checks, figures, intervals and limits as in D-B206.

### D-B208 Swarm share: per-plate-segment threshold, both typing rules, no ETAS share, Fortuna stream as a persistent source (answers Q-P, Q-T, Q-E) (adopted 2026-12-15 15:23 PST, PI)
PI, main session, 2026-12-15 15:23:47 PST (transcript 89faece1 line 24140), verbatim: "yes, accept all four", answering
the main session's four recommendations of 15:2x PST:
1. Q-P: each plate-boundary segment's own clustered/background threshold (with v4B M the pooled threshold fails offshore:
   BL time-shuffled 47.8 % swarm against 49.9 % real; per segment, BL agrees on all four arms). Chosen after seeing the
   data; the pooled result stays in the supplement.
2. Q-T: both typing rules reported side by side, none chosen (BL above the cold segments under both; GR under rule 1).
3. Q-E: the ETAS excess share is dropped as evidence; Methods/supplement note as a cross-check that failed its known
   answer (40 % of the Gorda 2014 aftershocks to excess background).
4. The steady 2014 stream near Fortuna (two clusters at about 40.59 N, 124.09 W, 18-19 km; February-October 2014) is
   labelled "persistent source", neither swarm nor mainshock-aftershock; the Gorda slab (GS) share is reported with and
   without it. Other clusters of the same kind are listed, not relabelled, unless the PI says so.
Primary configuration of the swarm share (with D-B205, D-B207): v4B places + McBrearty M, per-segment threshold, link
cut max(10 km, Wells and Coppersmith 1994 rupture length of the parent), both typing rules; v4B-v61M, v6.3 and v6.1 as
catalog-version checks; intervals and the time-shuffled level beside each share (D-B187).

### D-B209 Resolved-depth check (review R1) on v6.3 at Blanco first; if it passes, relocate v4B's own picks with NonLinLoc in the v0.5.2 grids, no tomoDD offshore (adopted 2026-12-15 16:17 PST, PI)
PI, main session, 2026-12-15 16:17:19 PST (transcript 89faece1 line 24622), verbatim: "yes, run the resolved-depth
check first and remotely incase i have to log off". It answers the main session's question: "Want me to run the
resolved-depth check on v6.3 at Blanco now, and, if it passes, relocate v4B's own picks with NonLinLoc in the v0.5.2
grids without tomoDD offshore?" Context: no full v4B run through the v6.3 chain exists; the D-B158-D-B161 pilot, the
ray-tracer fix (D-B162) and the D-B201-D-B204 Blanco tests found no correction that brings offshore depths to the
literature, and far from the OBS our picks do not fix depth (strategy_review_1214/REPORT.md, R1). Correction recorded
here: the D-B204 Blanco test relocated v6.3 (v4.1) events, not v4B; the main session's 12-15 answer had filed it
under v4B tests.
- Step 1 (R1 as written in strategy_review_1214/REPORT.md section 5; < 0.1 core-h, cap 0.5, no relocation): v6.3 at
  Blanco matched to Lange 2026 (the S3 set, /wd4/mdenolle_depthfix/B3/score_s3/s3_events_PRIVATE.csv). An event is
  "resolved" when (i) a station with an S pick lies within 10 km of the v6.3 epicentre, (ii) the NonLinLoc 68 % depth
  interval is at most 4 km wide, (iii) the misfit has no second minimum. The operational form of (ii) and (iii) is
  written down before any Lange depth is looked at. Pass: the 95 % interval of Spearman against Lange for resolved
  events lies entirely above that of the other events, under both datum readings (bsl, the judge per D-B196, and bsf).
  Intervals by block bootstrap over the S3 25 km cells. Values and intervals only (D-B187).
- Step 2, only if step 1 passes: relocate McBrearty's own v4B picks (data/catalog_v4B/Cascadia_picks_ver_2.csv) with
  NonLinLoc in the production v0.5.2 grids, as v6.3's final pass with v6.3's final station terms, and the
  correlated, travel-time-scaled error model of D-B201 arm (c) (LOCGAU 0.1 30.0, LOCGAU2 0.02 0.1 2.0, oct-tree as
  arm (c)). No tomoDD offshore. The product (working name v4B-NLL, not registered) carries epicentres and origin times
  for every event and a depth with its interval, flagged resolved or not by the step 1 rule. One short report with
  figures (Axial, Blanco, Gorda maps and sections; resolved depths against Lange at Blanco), and the swarm labels on
  v4B-NLL as a fourth catalog-version check (D-B208 configuration). Cap 150 core-h, at most 48 cores at nice 15,
  scratch on /wd4. If step 1 fails: stop and report; no relocation.
- Runs detached in the tmux study session v4b_ds so it survives the PI logging off; results and status in its run
  folder (20261207-v4b-downstream) and the handoff file.
- Nothing registered, published or committed with v4B or v6.3 data; private local pages; McBrearty attribution.

### D-B210 Fortuna stream as one unit (amends D-B208, persistent source) (adopted 2026-12-15 16:30 PST, PI)
PI, main session, 2026-12-15 16:30:14 PST (transcript 89faece1 line 24824), verbatim: "yes, treat the Fortuna stream
as one unit". It answers the option the v4b_ds study lead left open after D-B208: the written rule took 6 pieces on the
primary arm (3 on each check arm), including a 6-day piece and pieces typed mainshock-aftershock, while 24-49 events in
the box kept other labels and the stream's lower-rate tail runs to early 2015 (minimal/FINAL_DB208/README.md section 3).
- New rule: every labelled event whose epicentre lies within 5 km of 40.59 N, 124.09 W and whose origin time falls in
  2014-02-01 to 2015-01-31 is "persistent source", whatever its cluster, type or label; every other event keeps its
  D-B208 label. Same box centre and radius as RULES_minimal 10; the end date follows the tail seen on the Fortuna page.
- All four arms (v4B-v4BM primary; v4B-v61M, v6.3, v6.1 checks), both typing rules. The GS row is given with and without
  the unit; any box event outside GS is listed. Shuffled levels are carried as in D-B208 (not rerun).
- The main session asked one question with two parts (Fortuna as one unit, then manuscript bullets); only the first is
  answered here. Bullets are not started.
- Queued to the tmux study v4b_ds after the D-B209 step 1 report; a few core-minutes; private, local.

### D-B211 Stop improving offshore depth; D-B209 step 1 fail accepted, no v4B relocation (option A) (adopted 2026-12-15 17:02 PST, PI)
PI, main session, 2026-12-15 17:02:08 PST (transcript 89faece1 line 24992), verbatim: "OK, we are giving up on improving
the depth and keeping A." It answers pi_escalations/PQ_DB209_after_step1.md (v4b_ds, 16:41). D-B209 step 1 failed by
its rule: resolved v6.3 events at Blanco follow Lange better than the others (bsl rho 0.50 [0.31, 0.72] against 0.24
[0.13, 0.38]; bsf 0.63 [0.41, 0.70] against 0.23 [0.11, 0.37]), but the bsl intervals overlap by 0.07. 711 of 5,950
events are resolved, all within 15 km of an OBS (REPORT_DB209.md).
- Option A: the fail stands. D-B209 step 2 (v4B NonLinLoc relocation) is not run; options B and C are not taken.
- Offshore depths are not given as resolved; the paper uses epicentres offshore. Depth enters only where a result
  already uses it descriptively (the 616 onshore GS events assigned by depth to Slab2 stay as they are).
- Depth-improvement work ends: no new velocity models, relocations, tomography, station-term schemes or depth tests
  aimed at offshore depth. The depth_fix study (20261208-depth-fix) is closed; it stops its own leftover processes
  and writes a closing STATUS line. Products and reports stay where they are; nothing is deleted.
- Not decided here: Lange 2026's depth datum (the authors could settle it; contacting them is the PI's step).

### D-B212 Three depth-free analyses on v4B (plate boundaries v2 check, offshore map-view fault traces, swarm share against depth-free geology) and a science-learning synthesis (adopted 2026-12-15 17:22 PST, PI)
PI, main session, 2026-12-15 17:22:50 PST (transcript 89faece1 line 25143), verbatim: "yes, queue all three to v4b_ds. Also consider that we still
need to explore science learning outcome from this". It answers the main session's question after D-B211 (offshore
depth not improved; epicentres only offshore): can we still conclude on new plate boundaries, projected fault maps and
swarms against mainshock-aftershock sequences with respect to geodynamics and geology.
- (1) Plate boundaries v2 (D-B117) rechecked on v4B epicentres: the same section and segment offsets against PB2002 and
  the Blanco step-overs, compared with the v6.1 values; differences with intervals.
- (2) Offshore faults as map-view traces from v4B epicentres (no dips or depth extents offshore); onshore fault surfaces
  v1 kept in 3D and flagged by source; Axial left to the literature maps; ComCat mechanisms do not steer the traces
  (PI rule 2026-11-22); literature match per trace with verified DOIs.
- (3) Swarm share (D-B208/D-B210 labels, both rules, all arms) against depth-free covariates only: plate age, heat flow,
  spreading rate, seafloor roughness, sediment thickness, boundary type and the Blanco geometry classes of D-B118.
  Isotherm depth and family Vp/Vs dropped (they need offshore depth). Intervals only (D-B187); a written comparison plan
  before any number, reusing the 2026-11-27 Q1 plan with these changes.
- Science learning: one synthesis of what these results teach about how the offshore plate boundaries are placed and
  release slip, each finding with its strength (holds, suggestive, not supported), comparison with published work, and
  the new questions it raises; the offshore-depth limit recorded as a methods lesson. A report, not manuscript text
  (manuscript stays bullets only, on request).
- Runs in the tmux study v4b_ds after D-B210. Main-session estimate 30-60 USD of tokens for (1)-(3); the session reports
  its use and stops to ask before 75 USD. Private, local; v4B data never in git, Zenodo or public pages.

### D-B213 D-B212 follow-ups 2, 4 and 5 (full-text reading, Mendocino offset against independent catalogs, causes of the magnitude differences); no common-window recompute; write-up wording and physics (adopted 2026-12-16 06:26 PST, PI)
PI, main session, 2026-12-16 06:26:11 PST (transcript 89faece1 line 25383), verbatim: "go for step 2, 4, 5 (for that,
probe what in the waveform amplitude data or different earthquake location  or attenution correction (Ian used one) can
lead to differences in magnitude). The seismic network is moving and we can't do anything about it except for a
spatio-temporal evaluation of Mc". Then, 06:26:32 PST (line 25394), verbatim: "also update the D-B212 write-up and my
summary to say 'higher swarm share' instead of 'sit above', and add the physics explanation."
- Step 2: read in full the 2010 and 2014 triple-junction sequence papers, the Gorda-plate deformation papers (Wilson
  1989; Chaytor et al. 2004) and the D-B212 items marked "to confirm in full text"; decide whether any of the 4
  candidate traces is a new fault. Copyrighted PDFs stay private; papers that cannot be reached are listed for the PI.
- Step 4: the Mendocino offset from PB2002 in independent published relocated catalogs, same bins as D-B212 (1),
  with intervals, beside v4B and v6.1 (the D-B116 bias_tests.csv rows are the starting point).
- Step 5: why EXP and JR swarm shares change with the magnitudes alone (v4B places with McBrearty M against v6.1 M).
  Probe the three candidate causes the PI named: the waveform amplitudes (ours against McBrearty's pick amplitudes,
  station by station), the event locations used in the distance term (v4B against v6.1 places), and the attenuation
  correction (McBrearty's against ours); decompose the magnitude difference by swapping one ingredient at a time.
- Step 1 (common observation window) is not run. The network moves and nothing can be done about it beyond a
  spatio-temporal evaluation of Mc; the labelled set already uses a per-segment, per-epoch Mc, which the study states
  and shows (Methods or supplement only, D-B mc-not-science rule).
- Write-up: in REPORT_DB212.md and SCIENCE_LEARNING_DB212.md, "lie/sit above" becomes "higher swarm share than", and a
  physics explanation of why hot boundaries have a higher swarm share is added (mechanisms, what each predicts in
  depth-free observables, what our data can and cannot tell apart, verified DOIs). The main session rewrites its own
  summary to the PI the same way.
- Runs in the tmux study v4b_ds; stop to ask before 50 USD of tokens for this entry. Private, local.

### D-B214 Trace of the 1,005 matched events missing from our amp-distance dataset; v4B station set in 2010 (adopted 2026-12-16 07:30 PST, PI)
PI, main session, 2026-12-16 07:30:50 PST (transcript 89faece1 line 25561), verbatim: "start the trace, the 2010
station set check". Answer to the main session's question after the D-B213 report (REPORT_DB213.md next steps 2 and 3).
- Trace: the 1,005 events matched between v4B and v6.1 that have amplitude rows marked ok but no row in the v6.3
  amp-distance dataset (854 BL, 146 JR, 5 EXP; FINAL_DB213/mag_probe/match_accounting.csv). Find where each one drops
  out of our magnitude pipeline and count events per cause. If the cause is a defect, describe the root-cause fix and
  how many events per segment would gain an ML; do not change the v6.3 magnitude files (applying a fix is a later PI
  choice). Out of scope: the events with fewer than 3 picks within 150 km (9,068 BL, 831 JR, 88 EXP), which the
  pipeline's rule excludes by design.
- Station set: which stations carried v4B picks for offshore events in 2010, by month, January 2010 in particular (the
  2010-01-10 M 6.5 sequence). For the FA-04 and FA-06 trace members: nearest-station distance, azimuthal gap and pick
  count, beside the same quantities for the Blanco and Axial events whose 2 km precision was measured. Say whether
  the FA-04 and FA-06 orientations could come from the station geometry.
- One sanity check per step; intervals, no p-values. Runs in the tmux study v4b_ds; stop to ask before 10 USD of
  tokens for this entry. Private, local.

### D-B215 Conclude the scientific interpretation; technical report of every test (passed, failed, stopped) and full methods for the supplement; target Science Advances (adopted 2026-12-16 10:52 PST, PI)
PI, main session, 2026-12-16 10:52:58 PST (transcript 89faece1 line 25888), verbatim: "ok we need to conclude on the
scientific interpretation, list in a technical report all of the test we did, what has failed, document all methods,
most of it will be in supplementary materials, we are still looking for a science advances".
- Scope: the single Science Advances paper (one paper, 2026-11-22; story D-B121, headline D-B181/182: swarm share is
  higher at hot plate boundaries). Every test that bears on it, from the catalogs and locations to the swarm labels
  and the physics, including the failed and stopped ones (depth, D-B211; S1, D-B185; p-values, D-B187).
- Three deliverables in the v4B downstream run folder:
  1. the scientific conclusion: the claims the data support with their numbers and intervals, strength words, what is
     not claimed, the explanations that cannot be separated, and what the paper would put in the main text. A
     proposal for the PI to accept or change;
  2. the technical report: every test with its question, method, data, result, status (used, failed, superseded,
     stopped, not run) and references (D-B, EL, commit, file), with a section on what failed and why;
  3. the methods, complete for everything the final results use, laid out as supplement sections with the
     supplement figure and table list.
- Existing results only; no new analyses. Not run: the D-B214 optional tests (S-pick noise window, FA-06 on OBS-pick
  events) and the swap rerun with McBrearty's trained correction; they are listed as open.
- Nothing is written to Overleaf or the paper branches (manuscript edits are bullets only, on request). Private, local.
- Runs in the tmux study v4b_ds; stop to ask before 60 USD of tokens for this entry.

### D-B216 Focal mechanisms from P polarities for the high-SNR events, after D-B215; supporting evidence for the swarm-share argument (adopted 2026-12-16 11:21 PST, PI)
PI, main session, 2026-12-16 11:21:51 PST (transcript 89faece1 line 26125), verbatim: "could we do the FM for the larger
SNR events? queue it after B215 it should just strengthen the argument but noo change beak." Answer to the main
session's note that mechanisms bear on the D-B213 physics the data could not separate (thin hot brittle layer, slow
slip, fluid pressure).
- Starts after D-B215 is done. It does not reopen the D-B215 conclusion: results go in an addendum. If they cut against
  the argument, the study says so plainly and the PI decides.
- Polarities only for high-SNR P picks of v4B events, where the FM_ML AxialPolCap_final model (1fede842, causal 3-20 Hz
  at 100 Hz, onset re-centred) agreed with automatic first motions (0.86-0.88 above 20 dB; 0.946 re-centred, 12-13
  retest). Threshold stated before computing. Per-station vertical sign check before use.
- Mechanisms with SKHASH (polarities, optionally S/P ratios); takeoff angles over a sampled depth range, no depth work
  (D-B211); only well-constrained mechanisms kept. Composites where single events are too few (Axial).
- Compare swarm, mainshock-aftershock and background clusters by segment (hot BL, GR, AX against cold MTJ, GS, MFZ
  where land stations allow): mechanism type, within-cluster spread (Kagan angle), alignment with the boundary
  strike. Intervals by bootstrap over clusters; no p-values. Maps with mechanisms and geology for the PI.
- One check: against Kuna's 2020 mechanisms (same 2012-13 Blanco OBS) and the ComCat moment tensors matched to our
  events.
- Code on the polarity worktree (branch polarity/axialpolcap-test, public repo): commit locally, do not push; no v4B
  data in git. Runs in the tmux study v4b_ds; stop to ask before 40 USD of tokens or 50 core-hours.

### D-B217 Science Advances stays the target; framing: the most comprehensive catalog of one plate, across all boundary types; the D-B215 venue verdict is not adopted (adopted 2026-12-16 15:18 PST, PI)
PI, main session, 2026-12-16 15:18:46 PST (transcript 89faece1 line 26340), verbatim: "i push back that it's not SA yet.
it's the most comprehensive catalog across a single plate, as consistent as data permits, and it's telling us a story
around all types of plate boundaries."
- CONCLUSION_DB215.md section 6 ("No, as it stands; yes-if") judged the paper as the stopped cascade-against-driven
  hypothesis test (round-1 rubric). That verdict is not adopted. The paper is the single catalog-plus-science paper
  (2026-11-22): one plate system, one amphibious array, every boundary type (ridges, transforms, triple junction,
  subducting slab and quiet megathrust, plate interiors, arc), with the swarm share by segment as one result in it.
- The rest of D-B215 (claims C1-C15, what is not claimed, the technical report and the methods) stands.
- No new work queued by this entry; follow-ups wait for the PI's go.

### D-B218 Conclusion and technical report on a GitHub page; plate-wide reframing in bullet points; comparison table with other catalogs (matched and missed); v4B will be public; Fortuna match dropped (adopted 2026-12-17 11:57 PST, PI)
PI, main session, 2026-12-17 11:57:37 PST (transcript 89faece1 line 26571), verbatim: "for blanco agreement, what
polarity are you comparing it too? output the conclusion tech report into GH page. I agree with the follow up on teh
plate wide framing, make sure that you just write bullet points and no prose. yes build a table to compare with other
catalogs (include: matched & missed), don't worry about fortuna. v4b will be public - it's just private now so that we
can share"
- GitHub page: the D-B215 conclusion, technical report and methods (one HTML file with the D-B216 addenda) go on
  gh-pages under shared/v4b-downstream/conclusion-db215/. Fifth public exception to the no-public-v4B/v6.3 rule:
  text and figures only, no event tables, noindex, an unpublished-data banner and a D-B217 note. Updated when the
  reframing is done.
- v4B will be public; it is private now so that it can be shared. The Science Advances data-availability point
  (CONCLUSION_DB215.md section 5) is met by the planned release.
- Reframing for D-B217 (the most comprehensive catalog across one plate, all boundary types): sections 5-7 of
  CONCLUSION_DB215.md rewritten as bullet points only, no prose.
- Comparison table: our catalog against the other catalogs of the region (published and network), with event counts,
  period, area, magnitude range, boundary types covered, and matched and missed counts in both directions (theirs
  matched in ours, theirs missed by ours, ours not in theirs), using McBrearty's matcher. Bullets and tables only.
- Fortuna against Morton et al. 2023: dropped.
- Not decided here: D-B216 (stop the polarity route or not; the ComCat moment tensors). The PI asked what polarity the
  Blanco agreement was compared to.
- Runs in the tmux study v4b_ds; stop to ask before 30 USD of tokens for this entry.

### D-B219 v4B goes on the private Zenodo draft (amends D-B158, D-B212: v4B now allowed on Zenodo, private draft only) (adopted 2026-12-17 15:38 PST, PI)
PI, main session, 2026-12-17 15:38:11 PST (transcript 89faece1 line 27256), verbatim: "upload the v4b on zenodo".
Follows D-B218 ("v4b will be public - it's just private now so that we can share") and the PI's question on how to
share the picks with a new colleague.
- Content: McBrearty's two v4B files as received (Cascadia_relocated_file_ver_2.csv, 171,459 events, md5 11876cc6...;
  Cascadia_picks_ver_2.csv, 2,502,107 picks, md5 2ea43199...), a README (catalog_v4B_README.md: provenance,
  columns, counts, consistency checks, attribution, not for redistribution) and MD5SUMS, as catalog_v4B.zip plus the
  README as its own file. Staging: /wd1/mdenolle_data/picks_share/catalog_v4B/. None of our derived per-event v4B
  products (labels, matches, v4B-NLL) and no v6.3 data.
- Where: the private working-copy draft 23084158 only, like catalog v4.1; never published, no DOI. Anyone holding a
  share link to the draft sees v4B.
- Amends the "v4B stays out of Zenodo" lines of D-B158, D-B160/D-B161 and D-B212 for this private draft. git and
  public pages are unchanged (v4B event data stay out; the D-B218 page exceptions stand).
- State at entry: Zenodo answers 500 to every upload above 1-5 MB on both upload APIs since 15:40 (a 1 MB test
  passes, 5 MB fails; no proxy). The README went up at 15:51 (md5 OK). A detached job (retry_upload.sh, pid in
  retry.pid) probes with 5 MB every 30 min for at most 48 h, then uploads the zip, checks its md5 and adds a v4B
  bullet to the draft description; markers UPLOADED / FAILED / GAVE_UP, log upload.log.
- Not decided here: the PI's next message, "we may need a simpler way to share the ver6 picks and a simple zenodo"
  (15:39), waits for her answer on a proposal.

### D-B220 A second private Zenodo draft with the ver6 picks only, assembled, in QuakeScope's Parquet layout (adopted 2026-12-18 09:15 PST, PI)
PI, main session, 2026-12-18 09:15:21 PST (transcript 89faece1 line 27627), verbatim: "go with the second private zenodo
draft, look back at the quakescope project on how we prepared the datasets for S3 on parquet, make sure it's still
compatible". It answers the main session's proposal of 2026-12-17 (after "we may need a simpler way to share the ver6
picks and a simple zenodo", 15:39).
- New private Zenodo draft (never published, no DOI), separate from 23084158, which stays as it is. One share link per
  colleague, each revocable alone; links are kept in a new file, the old ~/zenodo_picks_share_link.txt is untouched.
- Content: the ver6 table (73,636,558 picks) already assembled, so nobody rebuilds it from ver3 + deltas.
- Format: QuakeScope's (SeisSCOPED/QuakeScope docs/data_access.md and sb_catalog/src/parquet_writer.py PICK_SCHEMA at
  9243c668, 2026-11-18; live obs objects read 2026-12-18): Hive partitions picks/network=NET/year=YYYY/month=MM/,
  columns tid, cha, pha, start, peak, end (timestamp ms), conf, amp, amp_vel (float32), rid (string), zstd with
  dictionary; stations.parquet (id, network_code, station_code, location_code, channels, latitude, longitude,
  elevation, start_date, end_date as date32, 3000-01-01 for open); runs/<rid>.json.
- ELEP mapping: tid = station_id, cha = band_inst, pha = label, start/peak/end = trigger_onset/pick_time/trigger_offset,
  conf = max_prob (NaN where the first runs kept none). amp and amp_vel stay NaN: Route A amplitudes are not
  QuakeScope's (window, component rule), as QuakeScope's own 2025 catalogue leaves amp_vel empty. One extra column,
  pick_id, keeps the join to the ver5/ver6 amplitude files and to the catalog v4 picks. rid names the pick-table
  version that added the pick (elep-ver3, -ver4, -ver5, -ver6).
- Zenodo holds no folders and at most 100 files: the partition tree goes in one zip per year, plus stations.parquet,
  the run records, a README and MD5SUMS.
- Not decided here: amplitudes and v4B in the new draft (both stay in 23084158 for now).

### D-B221 Present every relocation experiment, failed ones included; bullet-point record of the swarm relocations (adopted 2026-12-18 14:50 PST, PI)
PI, main session, 2026-12-18 14:50:27 PST (transcript d1fa366d line 7817), verbatim: "we are presenting everything. does
any of the relocation methods of the swarm will make sense? we need to document what we have experimented. do not write
any prose, just bullet points." It follows the main session's status report on v4B with NonLinLoc-SSST and the paper
structure, which had proposed to drop or move some sections.
- Reading (main session): nothing tested is left out; what failed goes to the supplement with its result. The proposal
  to drop the velocity-structure section is withdrawn until the PI says otherwise.
- Record: /wd1/mdenolle_data/paper_plan/relocation_experiments_1218/RELOCATION_EXPERIMENTS.md (bullets only, private:
  v6.3 and v4B), from the existing reports.
- One read-only check added (check_bl2012_expansion.py): on the same 206 events of BL-2012-10, the first-day growth in
  map view is present in GrowClust3D (D 23.2 m^2/s), v6.3 (28.0) and v4B (26.6, McBrearty matcher, epicentral), so
  GrowClust3D does not create it. With all swarm events of v6.3 or v4B it does not show. No intervals computed. No
  relocation run, no catalog changed.
- Not decided here: v4B with McBrearty's locations as the catalog of the whole paper (D-B057 still says NonLinLoc
  locations; D-B205 covers the swarm share only); the new outline; a public page for the record.

### D-B222 v4B with McBrearty's locations is the catalog of the whole paper and of the public atlas; the paper outline is written in bullets (adopted 2026-12-18 15:32 PST, PI)
PI, main session, 2026-12-18 15:32:50 PST (transcript d1fa366d line 8039), verbatim: "yes, record v4B for the whole
paper, the dashboard, write the outline. Did we find anything interesting between in Vp/Vs ratios on fault zone? anything
interesting alongstrike of these plate boundaries?" It answers the open points of D-B221.
- Paper: every figure, table and number of the main text uses catalog v4B (GENIE + GraphDD, version 2, 171,459 events),
  with McBrearty's locations and his magnitudes (D-B205). This extends D-B205 from the swarm share to the whole paper
  and supersedes D-B057 (paper hypocentres from the final NonLinLoc relocation).
- v4.1 and the NonLinLoc catalogs (v5.x, v6.x) are comparisons, in the supplement (D-B221).
- Offshore depths of v4B are not used (D-B211): epicentres and times only.
- "The dashboard" is read as the public 3D atlas (gh-pages index.html). v4B is already on it (D-B163); it becomes the
  view the page opens on. v4.1 stays as a second view. The attribution, the depth-datum caveat and "unpublished" stay.
- Outline: bullets only, private folder /wd1/mdenolle_data/paper_plan/paper_outline_1218/. It follows the order shown to
  the PI on 2026-12-18. Nothing goes to Overleaf without her go.
- Not decided here: the paper title; whether the triple junction and forearc get a main figure; a public page for the
  relocation record; the release date of v4B.

### D-B223 Gorda Ridge events leave the Mendocino segment, swarm shares rerun, Blanco step-overs perpendicular, paper draft as a shareable page (adopted 2026-12-18 15:53 PST, PI)
PI, main session, 2026-12-18 15:53:05 PST (transcript d1fa366d line 8717), verbatim: "yes, move those 121 events and
rerun the swarm shares, redraw the plate boundaries on the blanco, the step over are perpendicular to the main strands,
make sure the figures have big fonts, write the proposed paper as an HTML file published so that I can share it with my
colleague/"
- Segment rule: the Mendocino transform (MFZ) is now events within 15 km of that transform's own trace, south of 41 N.
  The earlier test used the nearest transform-type trace of any kind, including the short Gorda Ridge offset at 41.05 N,
  and ran before the ridge test. Code b01d1f58 (analysis/v4b-downstream, local); PB_MFZ_RULE=any_otf gives the old segments.
- 109 of the 121 events move to the Gorda Ridge. They are 47-56 km from the transform and hold all 40 (rule 1) and 24
  (rule 2) misplaced swarm events. The other 12 are 9-12.5 km from the west end of the transform's trace, none is a swarm
  event, and they stay. The count of 121 was measured to the v4B pick line, which stops short of that corner.
- Shares, primary arm, rule 1: Mendocino 2.3 % [0, 6.5] (D-B210: 6.7), Gorda Ridge 31.9 % [19.3, 43.6] (32.4); rule 2:
  Mendocino 0 (2.1), Gorda Ridge 11.2. Other segments unchanged. Blanco and Gorda Ridge stay above the Gorda plate,
  Mendocino and the triple junction in 48 of 48 cases. The script on the old labels gives D-B210 exactly.
- Side effect: the recording-gap table of the new segment has six more one-day gaps, one on 2014-03-10 (Gorda M 6.8).
  With the earlier gap table the Mendocino share is 3.5 % [0, 8.4]. Both are in the draft.
- Blanco: same fitted strands (D-B212), step-overs now perpendicular to them (88.6-89.2 degrees): 4.8 km at 45 km
  (tentative), 12.3 km at 190 km (Cascadia Depression), 7.4 km at 260 km. The measured value of D-B212 (11.2 km
  [10.5, 12.5], two eastern strands as one line) stands.
- Ten figures redrawn at 21 pt on 14 in. Code 50541897 (local).
- Paper draft, bullets only, noindex: https://denolle-lab.github.io/cascadia_obs_ensemble/shared/paper-draft/
  Text and figures only, no per-event data.
- Not decided here: the title; triple junction and forearc in the main text or the supplement; whether the new Blanco
  lines replace the adopted axes file (plate_axes_v2_adopted.csv is unchanged).

### D-B224 Positions of the northern boundaries, the cluster at the end of the Alvin Canyon fault, airgun shots out of the catalog, and first motions there (adopted 2026-12-18 16:23 PST, PI; first motions added 16:50 PST)
PI, main session, 2026-12-18 16:23:42 PST (transcript d1fa366d line 9595), verbatim: "don't worry about the title .
recompute the positions of the other plate boundaries (except subduction under cascadia). Also, explore this swarm of
events at the end of the alvin canyon fault, this will deserve a subsection in the paper"
PI, 16:49:28 PST (line 10429), verbatim: "don't write prose, just bullet points"
PI, 16:50:00 PST (line 10446), verbatim: "i think we can question the subducted seamount vs transform faults. can we get
these polarities since it's closer to shore?"
- Title: closed, not asked again.
- Northern boundaries (method of D-B212, v4B, 5 km bins; km from PB2002 | from the axis mapped on the seafloor): Juan de
  Fuca Ridge south of Axial +7.3 [6.0, 7.4] | -0.9 [-1.1, -0.6]; Axial to 47.5 N +4.1 [2.4, 4.5] | -1.5 [-2.2, -1.0];
  Endeavour south end -16.1 [-22.3, -15.1] | +3.6 [-1.9, 4.3]; Sovanco -13.8 [-15.4, -13.0] | -2.7 [-4.2, -0.1].
  No position for Nootka or Explorer Ridge. Files: paper_plan/plate_boundaries_north_1218/.
- Airgun shots: 72 v4B events of 3-6 July 2012 are shots of R/V Marcus G. Langseth (cruise MGL1211): 68 matched to the
  ship's track, 4 probable. They are flagged as not earthquakes (paper_plan/airgun_1218/airgun_flags_v4B.csv); v4B now
  counts 167,887 earthquakes. The v4.1 and v6.1 catalogs hold most of the same shots. Segment shares and boundary
  positions do not use these events. As known sources they give the epicentre error on the shelf: median 2.9 km, 90 %
  within 6.0 km.
- Alvin Canyon cluster, shots removed: 144 earthquakes, M max 3.4; episodes of March-May 2012 (19 events) and
  June-August 2015 (24), swarms by rule 1, not by rule 2. One patch, 1.2 x 0.5 km, trend 15 deg [-34, 55] against the
  fault's 112; it lies 11 km beyond the mapped end.
- First motions: 12 earthquakes, 155 readings kept, 37 stations, read by eye and blind (163 of 164 pairs agree). Station
  signs from three deep distant earthquakes: B024, B031, MPO reversed; HBO, RER dropped.
  - Verdict by the rule written before the readings: thrust against strike-slip near the fault is NOT decided. Misfit 12 %
    against 13 % at the fault end (difference [0.00, 0.04]); 12 % against 22 % for 25 January 2013 ([-0.09, 0.17]).
  - Descriptive, added after the scores: an exactly vertical left-lateral fault on 112 misfits 41 % at the fault end and
    66 % on the trace; the fault end would need a strike of 134 [132, 140]. The two groups have opposite signs at 8 of 10
    shared stations: a vertical fault near 112 would need opposite slip senses, thrusts only a change of dip.
  - Reading for the paper (suggestive): thrust slip near the plate boundary, compression close to east-west. It agrees
    with a subducted seamount and does not prove one.
- Deviations: written in alvin_canyon_1218/RULES.md (two) and fm/RULES_FM.md (two; the airgun sign test and SKHASH were
  not usable and were replaced).
- Draft page updated (sections 1, 2, 5.1, methods, Table S2, Figures 3, 8, 9, S4): shared/paper-draft/.
- Not decided here: section 5.2 in the main text or the supplement; whether the new lines replace
  plate_axes_v2_adopted.csv; telling McBrearty about the 72 shots; any waveform or S/P amplitude work to separate thrust
  from strike-slip.

### D-B225 New boundary lines as a product, removed airgun events documented, S/P ratios and waveform modelling at Alvin Canyon, station corrections, b-values, completeness maps (adopted 2026-12-18 21:20 PST, PI; b-values and completeness maps added 21:24 PST)
PI, main session, 2026-12-18 21:20:20 PST (transcript d1fa366d line 11097), verbatim: "I just addd the station
corrections from Ian in the data folder, is there anything we can extract there with respect to near surface velocities?
there are P and S wave travel time corrections. make the new boundary lines the new ones but as a new product of this
work. test run for the alvin canyon fault, document which events have been discarded (these btw willl be the section about
the subduction zone boundary), show examples of discarded events waveforms in supplements, then show example of polarity
and S/P amplitude ratios for these central oregon events. go ahead with waveform modeling of the largest events."
PI, 21:21:43 PST (line 11211), verbatim: "(your recent update already includes the waveforms of the airguns)"
PI, 21:24:20 PST (line 11376), verbatim: "rhe report should also discus the magnitudes distributions, any spatial
variations in b value that could be interesting"
PI, 21:24:33 PST (line 11399), verbatim: "Mc maps (over time) should be in supplements"
- Boundary lines: the v4B lines are now the working lines of the paper, as a separate product (20 lines):
  paper_plan/plate_boundaries_v4B_1218/ (GeoJSON, two CSV, README). Nothing was refitted. The two ends of the Gorda Ridge
  line are drawn to meet the Mendocino and Blanco lines, not measured. plate_axes_v2_adopted.csv is unchanged and stays as
  the earlier version. Zip on private draft 23084158 (md5 f3b2d96d..., checked).
- Removed events: 72 airgun events of 3-6 July 2012 (1, 34, 4, 33 per day; 68 matched, 4 probable), now in the subduction
  margin section (5.1) and Table S3 by day; real records in Figure S5. The page before this one showed only the ship track
  (Figure S4), not waveforms. The per-event list stays private.
- S/P ratios (147 ratios, 12 earthquakes): larger at the fault end than on the mapped trace at 12 of 13 shared stations,
  about 2 times. By the rule as written thrusts are preferred over slip on the mapped fault ([0.17, 0.64], log units). With
  the common level left free this is not decided ([-0.03, 0.27]); the fault end alone is not decided. Used as suggestive.
- Waveform modelling (own solver): the test on three earthquakes with published thrusts passes only in a crust model with a
  thick lower crust and fails for 2017 in the published model, so by the rule written before the method is NOT accepted.
  Exploratory result for 20 March 2012 (M 3.4 here, 3.7 ComCat): thrust 0.33 against fault slip 0.22, difference
  [-0.02, 0.15], not decided; equal in the published model (0.19, 0.20). Smaller events are too weak.
- Thrust against strike-slip at the Alvin Canyon cluster therefore stays open. Vertical slip on the mapped strike is still
  disfavoured by first motions (41 % misfit, D-B224).
- Station corrections (data/station_corrections.txt, PI's file, unchanged): only S minus P is read, because a shift common to
  P and S trades off with origin time. On land pairs of stations within 1 km agree to 0.07 s and the values rank basins
  against rock (Willapa Bay +0.91 s, Seattle and Tacoma +0.49, Willamette +0.48, Klamath -0.28). They are delays, not
  velocities: a layer thickness is needed. On the seafloor the same site differs by 0.26 s between years; no reading there.
- b-values (b-positive; catalog magnitude | our local magnitude): Gorda Ridge 1.62 | 1.50, Blanco 1.50 | 1.34, Juan de Fuca
  Ridge 1.29 | 1.31, Axial 1.07 | 0.99, Mendocino transform 1.04 | 1.07, triple junction 1.02 | 1.01, Juan de Fuca slab
  0.66 | 0.79. Blanco above Mendocino holds in both scales, both estimators and at M >= 2. The reason is not tested. Axial
  has many swarms and an ordinary b-value. Interface zone (0.67 | 0.84): suggestive.
- Completeness maps by year: supplement only (Figure S6).
- Deviations and incidents:
  - the headers of RULES_SP.md and RULES_WF.md say 21:33 PST; both files were written at 21:24 PST by the clock. The headers
    were left as they are; the note is in both DEVIATIONS.md files.
  - two commands were refused by the permission check: one that would have changed those header times and built the axitra
    waveform code, then one that only built axitra. Neither was repeated; axitra was not built.
  - extra S/P checks beyond the rules are listed in alvin_canyon_1218/sp/DEVIATIONS.md.
- Files: paper_plan/{station_corrections_1218,bvalue_1218,alvin_canyon_1218,plate_boundaries_v4B_1218}/; code on
  analysis/v4b-downstream 07091896, 92fddfab, 187ce28e (local, not pushed). Draft page updated: gh-pages a0bbcf76,
  shared/paper-draft/.
- Not decided here: section 5.2 in the main text or the supplement; telling McBrearty about the 72 shots; D-B216;
  PQ_DB218_coverage.

### D-B226 The triple junction section stays in the main text (adopted 2026-12-19 05:10 PST, PI)
PI, main session, 2026-12-19 05:10:58 PST (transcript d1fa366d line 12241), verbatim: "keep the triple junction in the
main text"
- Section 5.2 (triple junction and southern forearc) and its figure (Figure 13) are main text. This closes the choice left
  open in D-B222 to D-B225.
- The claims do not change: no new fault is claimed near the triple junction (4 candidates, none confirmed).
- Draft page updated: gh-pages 98a5ac46, shared/paper-draft/; page source 0ed9a8ce (local).

### D-B227 Station corrections against the tiled velocity models and the marine sediment, published surveys, and a record of every experiment (adopted 2026-12-19 05:42 PST, PI)
PI, main session, 2026-12-19 05:42:16 PST (transcript d1fa366d line 12283), verbatim: "for the S-P corrections, we
have tiled velocity models before, so I want you to compare these measurements understanding the sediment thickness
offfshore. Also you should totally pull out reflection and refraction surveys that can constrain the thickness of
sediments (check Cannales, Carbotte etc). Consider these two, write in the paper the tiled model we have tried and the
ones that has best worked when we tried to fix the depth problem. For all failed xperiment, i want the paper and the
report to point to specific codes and reports (track gh issues, version of the codes, reports from the AI logs) for
full tracability (including the package we have played with growclust3D, hypoDD etc etc and their own versions)"
- Tiled models in the paper: section 6, Figure S8, Table S4 (14 versions, v0.1.0 to v0.5.3). Best at Blanco: tiles
  v0.4.2 (+1.1 km). Best at Nootka: v0.5.2 with ocean columns (+14.6 km). Moment tensors: the start model is the least
  deep of the 3-D models (+13.4 km). None beats the v4B catalog (+0.5, -0.1, +5.9 km). Depth work stays closed
  (D-B211).
- Sediment: the tiles hold almost none. Rank correlation with the Ps-P delays of Rychert et al. 2018 (64 sites):
  v0.4.2 0.10 [-0.17, 0.35], v0.5.2 0.04 [-0.25, 0.34], v0.5.3-B 0.55 [0.36, 0.70]. v0.5.3 was never used to relocate.
- S minus P station corrections against v0.5.3-B: shelf and slope 0.57 [0.22, 0.82], slope 1.09 [0.53, 1.79], 32
  sites; deep water -0.10 [-0.26, 0.06], 131 sites. A first shelf class held 9 Axial sites by mistake; its values are
  not used.
- Surveys (Table S5, Figure S9): 87 sources looked up, 546 points, 363 with a thickness (Han, Zhu and Canales,
  Rathnayaka and Gao, Nedimovic, CASIE21 picks, drill holes). The USGS grid (OFR 2015-1118) has the same pattern (rank
  0.94, 160 points) but is 23 % [18, 28] too thin. Only 10 stations with a delay and 19 with a correction lie within
  10 km of a point: too few for a direct test.
- Not obtained: CASIE21 top of crust (10.60521/331666), its velocity models (10.60521/333185), Ridge-to-Trench
  velocity models (10.26022/IEDA/329887, 329891): the repository failed for every file on 2026-12-19. Canales et al.
  2017 and about 20 more papers are not open to us.
- Record of every experiment: traceability_1219/experiments.csv (174 rows: commit, pull request, code, report,
  decision, log entry, package and version) and packages.csv (30). In the paper as Tables S6 and S7; in the technical
  report as the inventory, one anchor per experiment. Checked by script: 0 broken commits, paths, decisions or log
  ids. No GitHub issue exists for a relocation, depth or velocity test (only #10 and #19).
- Correction to our notes: McBrearty's reference velocity model is known in kind from his private answers of
  2026-12-08. Those details were on the public report page from 2026-12-17 to 2026-12-19 and are removed from the
  page; they remain in the git history of gh-pages.
- The report page now lists its older numbers that are replaced (Mendocino swarm share 6.7 % is 2.3 % [0, 6.5];
  D-B223).
- Files: paper_plan/sediment_models_1219/, paper_plan/traceability_1219/, /wd4/mdenolle_sediment_surveys/,
  ADDENDUM_DB227_part1.md in the run folder 20261207-v4b-downstream. Code: 7f2b6d60 and 88c497af on
  analysis/v4b-downstream (local, not pushed). Pages: gh-pages 908e446d and 9279ab90. Entered 06:22 PST.
- Open for the PI: push the local branches that hold 38 cited commits (after a check for private rows), put the
  scripts that sit only in run folders into git, open GitHub issues for the failed experiments, the papers and data
  files to download.

### D-B228 Figure 1 on a pale background, mapped faults on the maps, regional zoom figures (adopted 2026-12-19 07:03 PST, PI)
PI, main session, 2026-12-19 07:03:11 PST (transcript d1fa366d line 13954), verbatim: "Figure 1 has a background that is
too colorful we cannot really see the seismiity. I appreciate seein the sharpness of the figures fore ach regions, and
maybe we wll still have a zoom in for each regions in the paper, I still think that adding known faults would help."
- Figure 1: pale grey relief with the same sharp hillshade, mapped faults, stations moved to an inset, boxes a to h.
  155,292 events drawn (the caption said 155,377).
- New Figures S10 (Explorer and Nootka, Juan de Fuca Ridge, Blanco, Gorda) and S11 (Vancouver Island and Puget Sound,
  southern Washington Cascades, central Oregon margin, triple junction).
- Mapped faults also on Figures 2, 9 and 13. Their blue backgrounds are unchanged.
- Fault file: paper_plan/known_faults_1219/known_faults.gpkg, from USGS (10.5066/P9BCVRCK), Watt 2026
  (10.5066/P14HJMM9) and BC Digital Geology. No file covers the ridges, Blanco west of its eastern end, or most of the
  seafloor off Canada.
- Northern cluster off central Oregon: 1.3 km from the trace of the Stonewall anticline (USGS class A, 70 km, strike 176
  beside the cluster); the next mapped structure is 10.5 km away. Cluster trend 160 [103, 181] agrees with it and does
  not exclude the Daisy Bank strike. Location error about 3 km, depth not resolved: a position, not proof of slip.
- Fault-end cluster: nearest mapped fault is unnamed, 40 km long, east-west, 5.1 km to the north; the Alvin Canyon trace
  ends 11.0 km away.
- Figure 13 (triple junction): six of the seven "known fault" lines match a plate boundary (PB2002 or the Mendocino
  fault of GEM/UCERF3), one matches the Little Salmon fault. The legend now reads "line near a published boundary or
  fault". The four green lines also match nothing in the new fault file (limits 10 km and 20 degrees).
- Code: 41c23b21 on analysis/v4b-downstream (local, not pushed). Page: gh-pages 5e79115d. Entered 07:15 PST.
- Open for the PI: switch Figures 2, 3, 9, 13 and the northern map to the pale background or keep them blue.

### D-B229 Pale background for all maps of the paper (adopted 2026-12-19 08:12 PST, PI)
PI, main session, 2026-12-19 08:12:23 PST (transcript d1fa366d line 14592), verbatim: "yes, make the other regional maps
pale too"
- Regional maps: Figures 2, 3 (northern boundaries), 4 (Blanco), 9, 10, 13 and S4. The question to the PI had named
  Figure 3 and the northern map as two figures; Figure 4 was the missing one.
- For one style in the paper, the plate-wide maps too: Figures 7, S6, S7, S8, S9.
- One shared function, db212_science_figs.pale(); Figures 1, S10 and S11 use it as well. basemap() (blue) stays for the
  earlier reports.
- Also changed: earthquake dots darker on Figures 2, 4 and 13; the seafloor axis of Figure 3 is teal, as in Figure S10.
- Only the map panels changed; every other panel is identical to the version before (pixel comparison).
- Earlier versions kept in paper_draft_1218/before_db228/ and before_db229/.
- Code: 05b8779e on analysis/v4b-downstream (local, not pushed). Page: gh-pages 807df435. Entered 08:14 PST.

### D-B230 Branches cleaned and pushed, airgun test, Blanco classes, two Blanco catalogs compared, Nootka (adopted 2026-12-19 08:38 PST, PI)
PI, main session, 2026-12-19 08:38:21 PST (transcript d1fa366d line 15002), verbatim: "yes, clean and push, add the
airgun test, build the Blanco map, also writes the disagreements between Lange and Niksekel. For Nookta, there must be
other papers from Hutchinson or other canadian teams to do follow up OBS surveys and different seismicity that we can
compare"
It answers the three questions of the main session of 08:2x PST (push after cleaning; airgun test in section 6; three-
class map of Blanco) and adds two tasks (Lange against Niksejel; Nootka literature and data).
- Push: analysis/v4b-downstream and study/depth-fix are on GitHub since 08:42 PST, as branches, not merged. Before the
  push, history included: four event positions of the unpublished catalog removed from db225_alvin_wf/w0_download.py
  (now read from a private file), and the name of a private file removed from db227_traceability/report_section.py.
  study/depth-fix needed no change.
- Ten commits have new ids (old to new): 07091896 to 08e341b9, 92fddfab to af60785f, 187ce28e to d298d6e7, 0ed9a8ce to
  a57e2025, 7f2b6d60 to a91bfbc8, 88c497af to 73641fb7, 41c23b21 to 53c02166, 05b8779e to 3d0ccf7e, 61223c87 to
  6c3855da, 40a3c724 to c3151429. Earlier entries of this log keep the old ids. Originals: private bundle
  traceability_1219/branch_backup_1219/ and local ref refs/backup/v4b-downstream-1219.
- Inventory: 180 experiments (6 new: TOM-12, DEP-24 to DEP-27, CAT-17); the paper page and the report link every
  commit except three of the polarity branch (c12e21b5, 46362572, 0cc45c19). 34 older experiments have scripts that
  were never in git.
- Airgun test (section 6, Figure S12): rms 0.73 s in v0.5.2, 0.39 s in v0.5.3, difference -0.33 s [-0.57, -0.03]; all
  of the gain at three shelf and upper-slope stations. v0.5.3 is not adopted for a relocation; D-B211 stands.
- Crust, mantle, unclassified at Blanco (section 4, Figure S13): 4,563, 1,469 and 35,780 of 41,812. Correction of what
  the PI was told at 08:2x: the accuracy of 87 % and 92 % leaned on the east-west contrast. At 0 to 180 km along
  strike mantle calls are right 92 % [88, 97] and crust calls 71 % [62, 80]; on the western strands the rule has no
  skill and is not used.
- Lange et al. 2026 against Niksejel and Zhang 2026 (section 4, Figure S14): 7,561 common events, same side of the
  Moho 73 % [67, 79], 57 % by chance; Lange deeper at the east end, Niksejel and Zhang deeper at the Cascadia
  Depression and west; hardly any agreement on single mantle events in the west (kappa 0.13). Depth references not
  stated by either: asking the authors is the PI's step.
- Nootka and Explorer (section 1, Figure S15): new catalogs matched with McBrearty's matcher: the 2010 seafloor array
  (Hutchinson 2020 thesis, 1,052 events), Merrill et al. 2022, Littel et al. 2023. We hold 10 % of the 2014 array
  events (83 % above M 3.5) and 19 events of 2010; for the same 60 events our epicentres are 6.9 km [6.1, 8.4] from
  the array, like the land catalogs (6.4 and 6.6 km).
- The report page of D-B230 was published before its render check had finished, because a failed step did not stop the
  chain; checked right after: same as the version before, no broken image or link.
- Code: a565295f and cccf667c on analysis/v4b-downstream. Pages: gh-pages bc53bedb. Entered 08:54 PST.
- Correction, 2026-12-19 (after the entry above, same day): the list of Hutchinson et al. 2023 (3,918 events) holds
  both seafloor arrays, 1,052 events of 2010 and 2,866 of 2014. The Nootka line above took all of them as 2014. Right
  numbers: we hold 387 of 2,866 = 14 % (83 % above M 3.5, 54 % at 3 to 3.5, 22 % at 2.5 to 3); for the same 55 events
  our epicentres are 7.1 km [6.1, 8.6] from the array.
- Correction: Merrill et al. 2022 and Littel et al. 2023 are not land catalogs. Both used the stations of the arrays
  (checked for Littel in its pick file: 35 station names of 2014, arrival times agree), so they do not test the array
  independently. Littel holds 53 % of the 2014 array events, Merrill 20 %.
- Nootka literature (47 studies, nootka_1219/studies.csv; Table S8 of the page): newer seafloor surveys CLOCKS (2022
  to 2023, 26 stations) and PACSAFE (three legs since October 2023) are after our period, no catalog released. No
  third SeaJade survey and no machine-learning catalog of the SeaJade recordings found. 9 of the 10 WHOI stations of
  2010 to 2011 are already in our data.
- Code of the correction: 9a3c2fff. Pages: gh-pages a984902a (replaces bc53bedb). Entered 09:00 PST.

### D-B231 Events of our catalogs may be public; test of the velocity models and a pilot relocation of v4B (adopted 2026-12-19 09:11 PST, PI)
PI, main session, 2026-12-19 09:11:25 PST (transcript d1fa366d line 16148), verbatim: "any chance we can evaluate the
best tiled velocity model that explains the phase delay v0.5.3, any chance a relocation of v4B would actually work
out? all events that belong to our catalogs will be public (it's okay if we withdraw them later)."
- Events: answers the question of 09:0x PST about the 41 events of M 5 and above of v6.1 that are public on three
  branches. They stay. From now on events of our own catalogs may be in git and on public pages; withdrawing them
  later is accepted. This replaces the rule "per-event data never go in git or on public pages" (D-B163, D-B219 and
  earlier).
- Reading of the main session, to be corrected by the PI if wrong: this does not publish a Zenodo record or mint a
  DOI, which cannot be withdrawn and still needs an explicit word; it does not cover private answers of McBrearty,
  copyrighted papers or the tomoDD source.
- Models and relocation: read as a request to test, not to make a new catalog. D-B211 (no offshore depth work) is
  reopened for this test only. Rules written before any score: /wd1/mdenolle_data/paper_plan/v4b_reloc_1219/RULES.md.
  Part A: ten models against S minus P times at independently published positions. Part B: pilot relocation of about
  2,900 v4B events in the same models, scored on those positions.
- Results follow in this entry. Entered 09:18 PST.
- Results (10:06 PST, main session; code analysis/v4b-downstream 01d91b6b, folder db231_v4b_reloc; record v4b_reloc_1219/README.md):
  - Models: no single best one. S minus P misfit (rms of station medians): Blanco deep sea 0.35 s in v0.4.2 against 0.77
    in v0.5.2 and v0.5.3; Mendocino shelf and slope 0.59 in v0.5.3-B against 0.89 in v0.5.2; Mendocino deep sea 0.90
    against 1.22; Oregon-Washington shelf a tie; land alike. The picks do not show the sediment delay of the v0.5.2
    deep-sea columns (rank correlation -0.82 over 57 stations): sediment too slow, or S picks that are S-to-P
    conversions; not separated.
  - Relocation of the whole of v4B: not worth proposing by the rule written before. Station terms from the events
    themselves pass in 2 of 5 regions at best (v0.5.2) and make Blanco epicentres worse in all four models.
  - Terms anchored to reference events, tested on the other half of the region (arm added after the scores were seen),
    v0.5.2: Axial 2.9 to 0.4 km, Nootka 5.5 to 3.5, Mendocino 5.5 to 3.3; no gain at Blanco (1.1 to 1.6) or off Oregon
    and Washington (5.3 to 5.1, interval includes no change). Anchored terms inherit any shift of the reference catalog.
  - Depth is not fixed. D-B211 stands again. No catalog made, nothing on the paper page. v4B stays the paper catalog.
  - Open for the PI: a regional map-view relocation of Axial, Nootka and Mendocino. Grids on /wd4/mdenolle_231 (490 GB)
    are kept until then.

### D-B232 Regional relocation of v4B at Axial, Nootka and Mendocino for the supplement; relocated catalogs shown with their own best velocity models (adopted 2026-12-19 12:01 PST, PI)
PI, main session, 2026-12-19 12:01:19 PST (transcript d1fa366d line 16877), verbatim: "yes, relocate Axial, Nootka and
Mendocino for the supplement, all relocated catalogs with their own best vel models can be in supplements"
- Answers the question left open in D-B231. v4B stays the catalog of the main text.
- Reading of the main session, to be corrected by the PI if wrong:
  - Each of the three regions is relocated in the model that did best there in D-B231.
  - The supplement also lists the relocated catalogs that exist already (NonLinLoc line), each with its velocity model.
  - Map view only offshore; depths are not a result (D-B211).
- Rules before the first production location: /wd1/mdenolle_data/paper_plan/v4b_reloc_1219/production/RULES.md.
- Entered 12:02 PST.
- Results (12:25 PST, main session; code analysis/v4b-downstream ba3766e0, folder db232_v4b_regional; record
  v4b_reloc_1219/production/README.md). Models: v0.5.2 at Axial and Nootka, v0.5.3-B at Mendocino. 60,918 events, 60,598
  located. Median distance to published epicentres, same events, v4B then relocated:
  - Axial: 2.9 to 0.4 km (cabled array, days not used for the terms); 2.5 to 0.5 km (Wilcock et al. 2016, not used).
  - Nootka: 5.4 to 3.0 km (Hutchinson et al. 2023, other days); 7.7 to 5.5 (Littel et al. 2023) and 9.1 to 7.1 km
    (Earthquakes Canada), neither used. 1,437 of 2,110 events are within reach of the terms.
  - Mendocino west of 124.6 W: 6.5 to 4.0 km (Niksejel and Zhang 2026, not used). East of it the relocation is worse
    than v4B: 1.8 to 2.8 km (northern California double difference) and 3.3 to 5.0 km (Niksejel and Zhang 2026). The
    relocated epicentres there are flagged as not recommended. The line at 124.6 W was chosen after seeing this.
  - v6.3, which uses no published catalog, does as well at Axial and Nootka against the catalogs not used for the terms.
- Supplement: Figures S16 and S17, Tables S9 (relocated catalogs with their models) and S10 (best model by region),
  short bullets in section 6 and Methods. gh-pages 3e54a380 (replaces a984902a). Report inventory: 183 experiments.
- Product: v4B_regional_relocation.zip on the private Zenodo draft 23084158 (md5 e537b9f5f447853b797ed1092dbda063).
- v4B stays the catalog of the main text.
- PI, after the report of these results, verbatim: "yes, delete the grids and add the README line". Done 13:13 PST:
  /wd4/mdenolle_231 deleted (490 GB of travel-time grids; the code makes them again). README of v4B on the private
  Zenodo draft 23084158 now says that 21 events and their 338 picks are dated one day early in the files as received.

### D-B233 Figures 10 to 12 to the supplement; supplementary text in bullets; new Science Advances files on Overleaf (adopted 2026-12-19 14:12 PST, PI)
PI, main session, 2026-12-19 14:12:38 PST (transcript d1fa366d line 17765), verbatim: "move Fig 10-12 to the supplements. you can
upload the figures to the overleaf. draft the supplements with bullet points. make a new tex file for science advances and
copy paste the bullet points and figures to the overleaf"
- Paper page (gh-pages 386c9a77, replaces 3e54a380):
  - Figures 10, 11, 12 (first motions, S/P ratios, waveforms) are now Figures S18, S19, S20. The triple junction is Figure 10.
  - Section 5.1 keeps one short block on how the patch slipped; the detail and its methods are in Text S14.
  - New supplementary text S1 to S22, bullets only; the "everything we tried" section is Text S23 in the LaTeX copy.
- Overleaf repository Offshore-Cascadia-Ensemble-Catalog (private), commit 20e79e2: new folder sciadv_plate_boundaries/ with
  main.tex, supplement.tex, references.bib and 30 figures. The older sciadv/ draft and all other files are not changed.
- Checks: compiled with tectonic (main 30 pages, supplement 48), no undefined reference; not compiled with pdfLaTeX.
  Wording compared with the page: 6 of 14,778 word pairs differ, all line ends or section references.
- 10 figures, 1 table and 49 references in the main text.
- Text S13 (swarm share against plate age, sediment, heat flow, roughness) was computed before the segment change of
  18 December and not run again; the text says so.
- Code: analysis/v4b-downstream 16b9dfa6, folder db233_overleaf (html2tex.py, build.sh), db233_build_page.py,
  db233_supplement_text.py. The page stays the source; the Overleaf copy is made from it.
- Entered 14:29 PST.

### D-B234 The 15 tall figures of the paper redrawn at print size with larger text (adopted 2026-12-19 16:34 PST, PI)
PI, main session, 2026-12-19 16:34:40 PST (transcript d1fa366d line 18415), verbatim: "redraw the tall figures at print size with bigger
fonts"
- Figures 1 to 4, 6, 7, 9 and S4, S5, S7, S8, S9, S18, S19, S20: 7.2 in wide, 4.3 to 6.8 in tall, 300 dpi, smallest text 9 pt.
  On the LaTeX page the body text is 9.4 pt; before it was 5.7 to 7.8 pt (9.4 in Figure S4).
- Panels rearranged side by side; same data, numbers and panel letters. Two captions changed (Figures 1 and 7).
- Not redrawn, because they are not tall: Figures S10, S11, S12, S14, S15 still print at about 6 to 7 pt.
- Code: analysis/v4b-downstream f5f69524, db234_print_figs.py. Page gh-pages 9fd53042. Overleaf repository ef1be41
  (nobody had edited it since 20e79e2). Old images kept in paper_draft_1218/before_db234.
- Entered 16:51 PST.
