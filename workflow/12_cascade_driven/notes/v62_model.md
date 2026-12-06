# Catalog v6.2, stage S0: model v0.4.3 (design note)

Stream v62 of D-B125 (PI 2026-12-05), goal D-B122. Written 2026-12-05 from 12:12 PST by the v62 background session.
Every decision here is PROPOSED (D-B130 to D-B139), except D-B126, which the PI adopted. Nothing is registered.
Code: `workflow/10_tomography/oceanic_rule.py`, `b4_v62_model.py`, `b4_v62_sens.py`, `b4_v62_sens.sh`;
parameters: `params.yaml` blocks `v62_model` and `v62_sens` (branch reloc/v62).
Inputs and literature: `/wd1/mdenolle_data/catalog_v6/v6.2_staging/model_inputs/` (plate file, front trace,
McCrory grid, `literature/LITERATURE_TABLE.md` rows R1-R48 with DOI and quote, `literature/FILES.csv` with md5).
Status log: `/wd1/mdenolle_data/paper_plan/cascade_driven/status_v62.md`.

## Why

Offshore, v0.4.2 is still its starting model: CRESCENT Gen0 Vs converted to Vp with Brocher's crustal relation. It
has no oceanic Moho. Under the Gorda plate it gives Vp 7.0-7.3 km/s at 12-18 km below sea level, where the plate has
mantle at 7.7-8.1 km/s (R15-R17, R20). Events seen by one nearby OBS and by distant land stations trade depth for that
slow mantle and end up 9-20 km too deep (ridge-styles diagnosis, D-B119/D-B122). The fix is to put an oceanic plate
column where the tomography did not resolve anything, and to leave the resolved cells and the onshore model alone.

## What v0.4.3 is

v0.4.3 = v0.4.2 plus one rule, applied in every rock cell:

    v = (1 - w) v_model + w v_plate,    w = w_dom(x, y) * w_layer(x, y, z) * (1 - R(x, y, z))

`v_model` is v0.4.2's own rock velocity (Vp_tomography, Vs_tomography; D-B076). `v_plate` is the oceanic column
described below. The same code (`oceanic_rule.Rule`) gives the product's node values (`b4_v62_model.py build`) and the
NonLinLoc field cells (`b4_time_grids.build_field`, at the centre of every 1 km and 0.5 km cell, not interpolated from
the 2-3 km nodes). The product stores the blended values in `Vp`/`Vs`, keeps v0.4.2's `Vp_tomography`/`Vs_tomography`
unchanged, and carries the rule as a JSON attribute `oceanic_rule` with the sha256 of its plate file, so a grid build
cannot pick up a different plate file by mistake. New product variables: `oceanic_weight_p/s`, `plate_top`,
`moho_depth`, `ocean_domain`.

### D-B130 (proposed): where the model counts as resolved

R is the trilinear interpolation over the product nodes of the indicator `resolution_p > 0` (P) or
`resolution_s > 0` (S): the checkerboard mask of D-B018. R is 1 at a resolved node and falls to 0 one node away. Counts
in v0.4.2 (203,988 rock nodes, 120,503 of them offshore): resolution_p > 0 at 888 nodes (414 offshore), resolution_s > 0
at 320 (all offshore). Looser rules would protect far more of the starting model: tile_weight_p > 0 at 84,591 nodes
(36,207 offshore), dws_p > 0 at 47,192 (20,803), Vp different from the start at 40,659 (14,937). I use the strictest
rule because the brief says "where v0.4.2 is unresolved", and ray coverage alone (dws, tile weight) does not make a node
resolved. The agentify session (D-B120) reached the same counts independently.

### D-B131 (proposed): which columns get the plate, and how it fades out

Plate file `model_inputs/plate_v0.4.3.nc`, on the 1 km D-B005 lattice columns (1,392,414 columns):

* Offshore = the D-B073 coast-scan rule with its cuts (Salish Sea and Columbia River mouth are not offshore):
  853,932 columns. Onshore columns get w_dom = 0, so the onshore model is unchanged.
* Domain 2, forearc: offshore, inside the McCrory et al. (2012, USGS DS 633) slab grid, and landward of the deformation
  front. The front is the "Frontal thrust" of Watt et al. (2026, USGS data release 10.5066/P14HJMM9), the westernmost
  trace in each 0.02 degree of latitude, between 41.04 and 47.86 N. Beyond those ends I use PB2002 JF\NA (Bird 2003),
  shifted by the Watt minus PB2002 offset at the nearest end (+0.12 degree south, +0.05 degree north). Within the
  mapped range PB2002 lies 2-8 km west of Watt. A slab-grid column whose slab top lies more than 3.5 km below the
  seafloor is also forearc (`front_sed_max_km`; 3.5 km is the thickest sediment measured at the front, R39). This catches
  the extrapolated trace near the triple junction, where PB2002 plus the offset runs onto the Cape Mendocino coast, and
  the gaps in Watt's trace. 115,732 columns, 2,645 of them by the depth test only.
* Domain 1, oceanic: every other offshore column, 738,200.
* w_dom ramps from 0 at the nearest non-offshore column to 1 at 20 km (`coast_taper_km`).
* South of the Mendocino transform (adopted boundaries v2 trace, D-B117) and east of 125.3 W, w_dom is also multiplied
  by a seafloor-depth ramp: 0 at 2.5 km, 1 at 3.5 km. The northern California margin keeps its model; the Mendocino
  Ridge and the Pacific plate west of 125.3 W stay oceanic. The 125.3 W limit comes from the bathymetry: the base of the
  slope (3 km contour) lies near 125.0-125.3 W at 39-40.2 N. 9,746 columns south of the transform keep a weight.

Why the front matters: McCrory's grid also covers the incoming plate up to 170 km west of the front. There its surface
is the top of the oceanic crust under the sediment (1.4-2.8 km below the seafloor near the front). A first build used
the grid footprint as the forearc, which left the incoming sediment column to the model; it was corrected before any
sensitivity run.

**Amendment (proposed, 2026-12-05 15:27 PST, commits ea9d795e and 90829939): the front and the plate fields at a
point.** Two faults showed in the corrected quick-looks and were fixed where they arose.

* Front columns. The sediment tie-in (D-B132 amendment) needs the forearc columns that touch the oceanic domain at the
  trench. The rule took those with the slab top 0-3.5 km below the seafloor. Where the depth test above sets the
  domain boundary, the boundary columns have the slab 3.50-3.79 km deep, so the rule dropped all of them: no front
  column over 106 km at 45.1-46.1 N and none next to either triple junction. There the oceanic plate top sat
  0.7-1.0 km (45-46 N) and 1.6-1.9 km (40.4-41 N, 49.5-49.9 N) above the forearc slab next to it. My first check
  used the same 3.5 km rule and missed it; the hub session spotted the seam it left in the sediment map. The rule now
  accepts 0.5 km more (`front_edge_tol_km`). The lateral ends of the slab grid, where the slab is 8-25 km deep next
  to the oceanic plate, stay out. Result: 1,076 front columns over 40.40-49.86 N with no gap. The plate-top step at
  every front boundary pair has median +0.06 km, 5-95 % -0.18 to +0.31 km, maximum 0.55 km
  (`v6.2_staging/model_inputs/check_front_continuity.py`).
* Plate fields at a point. `oceanic_rule.Rule.columns` interpolated every plate field bilinearly. The forearc slab
  depth is undefined (NaN) on oceanic columns, so at points within half a lattice column of the boundary the slab
  depth became NaN and the plate top fell back to the seafloor: a strip one column wide along the whole front with
  layer-3 velocities 3 km above the plate top. The oceanic sediment was likewise mixed with the forearc's zero. Both
  fields are now interpolated over the corners of their own domain only, with the bilinear weights renormalised. A
  point's own domain always has its nearest corner, so its own field is always defined. The product's plate_top and
  moho_depth use the same code.

### D-B132 (proposed): the plate column (table T1)

Depth d is measured below the top of the igneous crust (plate top). In domain 1 the plate top is the seafloor plus
the sediment. In domain 2 it is McCrory's slab top.

| Layer | Value (nominal) | Source |
|---|---|---|
| Sediment thickness, oceanic domain (first build; replaced, see the D-B155 amendment) | McCrory slab top minus seafloor where the slab grid covers the incoming plate (68,620 columns; 1.4-3.5 km near the front); GlobSed v3 elsewhere (Straume et al. 2019, 10.1029/2018GC008115) | R38-R40: 1.8-3.5 km at the front; GlobSed gives only 0.6-1.3 km there |
| Sediment Vp (first build only) | 1.7 km/s at the seafloor + 0.6 /s x depth, at most 4.0 km/s (guard) | R38 (Horning+ 2016, Oregon) |
| Sediment Vs (first build only) | Vp / gamma, gamma = 6.672 exp(-7.299 z) + 2.728 exp(-0.09 z), z km below the seafloor (9.4 at the seafloor, 2.5 at 1 km, 2.1 at 3 km); at least 0.1 km/s (guard) | R42 (Zhu+ 2020, eq. 3, Cascadia Basin; accepted manuscript) |
| Crust thickness | 6.0 km | R1-R4 (JdF 5.7-6.6, mean 6.15), R12 (subducted Gorda ~6), R48 |
| Layer 2A | 0-0.5 km, Vp 3.5 -> 4.8, Vp/Vs 1.95 | R27, R29, R30, R32, R33 (top 3.1-4.3; base 4.8; 0.33-0.5 km); R37 |
| Layer 2B-2C | 0.5-2.0 km, Vp 4.8 -> 6.5, Vp/Vs 1.87 | R28 (2B to 5.4, 2C 5.8-6.5, total ~2 km), R36 (Poisson 0.30) |
| Layer 3 | 2.0 km to the Moho, Vp 6.6 -> 7.1, Vp/Vs 1.85 | R14, R28, R29, R23 (6.5-7.3) |
| Mantle | Vp 8.0 km/s, no gradient, Vp/Vs 1.75 | brief (variants 7.8 / 8.2); R15-R17, R20 span 7.7-8.1; R18 (Vs 4.5-4.6) |
| Lid and taper | full weight down to 10 km below the Moho, then linear to 0 over 10 km | D-B134 |

**Amendment: D-B155 (adopted by the PI, 2026-12-05 14:50; implementation proposed, commits ea9d795e, b2565dd3,
90829939).** The first three rows of T1 were replaced after the PI's review of the first quick-looks (14:47).

* Sediment thickness, oceanic domain: one field with no edge at any grid limit. It is GlobSed v3 (gaps filled from the
  nearest value) plus a front excess E. E is measured on the front columns (D-B131 amendment) as McCrory slab top -
  seafloor - GlobSed (q05/50/95 = 0.42/1.86/2.98 km). At an oceanic column E is a Gaussian kernel average over the
  front columns (sigma = 10 km + d/2, d the distance to the front), times a linear taper 1 - d/200 km. So at the
  front the plate top meets the forearc slab, and 200 km west of it the sediment is GlobSed's
  (`sed_taper_km`; Horning+ 2016 and Han+ 2016 see the thickening over the last ~200 km). d is the exact distance at
  the front and blends (smoothstep over 60 km) into the distance smoothed with a 30 km Gaussian. The plain
  nearest-column distance has a crease where the nearest column switches, which showed as a streak.
  Largest sediment step between neighbouring columns: 0.40 km, as in GlobSed itself. The first build's step at the
  McCrory grid's western edge (0.9-2.0 km) is gone from the sediment, the plate top and the Moho.
* Sediment velocities: none of our own. Between the seafloor and the plate top the model keeps v0.4.2's Vp and Vs
  (`sediment.velocity: model`); the sediment thickness only sets where the crust starts. The Horning Vp law and Zhu's
  Vs (rows 2-3 of T1) are no longer used. Reason: the sediment delay is already in v0.4.2 and the picks. The v6.1 it0
  station terms (median residual on v0.4.2, no corrections) show no delay that grows with sediment thickness.
  At stations on more than 1 km of sediment, the P term median is +0.03 s (IQR -0.01 to +0.11, n 45) and the S term
  median is -0.03 s (n 56); on land they are +0.01 and +0.03 s. Against sediment thickness, the P slope is
  +0.02 s/km and the S slope -0.06 s/km (`check_seafloor_terms.py`). The slow sediment law would have added about
  1.9 s of vertical S time and 0.5 s of P where the first build put more than 1 km of sediment. The v6.2 chain applies no
  precomputed static to the picks (only Loc2ssst corrections and the it0 terms of the deep and edge passes, both
  refitted from residuals), so nothing is counted twice. One limit of this evidence: a delay shared by all the stations around an offshore cluster cannot show in the
  terms; it would move origin times and depths. So the zone above the plate top is a location model (v0.4.2 values
  that fit the picks), not a physical sediment model, and the paper should call it that.
* Consequence to judge: next to both triple junctions the front excess is 2.5-3 km, and the 200 km taper carries it
  far into the Gorda plate and off Explorer (`quicklook_v043/corrected_1511/v043fix_sediment.png`). There the model
  is v0.4.2 down to 1-2 km deeper than in the first build, and the Moho is deeper by the same amount. I kept it for the
  arms: the Gorda and Explorer events of the sensitivity sets will show whether it costs misfit. A shorter taper on
  the Gorda segment is a one-parameter change if the PI prefers it.
* Candidate "bounded" (2026-12-05 15:38 PST, built on the hub's recommendation to the PI; adopted by the PI at 15:50
  as D-B156, see below): `model_inputs/plate_v0.4.3_bounded.nc`, params `v62_model.plate_candidates.bounded`, quick-look and
  README in `quicklook_v043/candidate_bounded_1538/`. The excess stops at the JdF/Gorda - Pacific boundary (boundaries
  v2) and tapers over 50 km on the Gorda segment; Explorer is unchanged. It also removes a fault of the current plate:
  3.1-3.5 km of "sediment" on the Mendocino Ridge (seafloor 1.25-1.9 km), carried there from the triple-junction
  front. It leaves one step: up to 2.7 km of sediment across the Mendocino transform within 20 km of the trench, where
  the slab ends. The alternative moves that step to the front instead. I recommend the step on the transform. The PI
  decides; switching means new variant products and new arm grids.

In the forearc the subducted crust starts 2.0 km down the layer sequence (`forearc_skip_km`), so it is layer 3
throughout. Porous layer 2 velocities at 10-40 km depth would be wrong. The agentify session found and fixed the same
problem in its priors. The hydrated low-velocity layer at the slab top that receiver functions see is not modelled.

### D-B133 (proposed): the forearc keeps its wedge

In domain 2 the rule acts only below the slab top. The overriding wedge (accretionary prism, forearc crust) keeps
v0.4.2's values.

**Amendment (D-B155 front transition; proposed, 2026-12-05 15:27 PST).** The step at the deformation front is now a
documented transition. The forearc's 2.0 km layer skip ramps from 0 at the front to full at 30 km east of it
(`forearc_skip_ramp_km`, plate field `forearc_skip_w`). At the front the subducting crust therefore starts with the
same layer sequence as the oceanic crust next to it. In both domains the top 0.5 km of the crust (layer 2A thickness)
blends linearly from the model value above the plate top into the plate column (`crust.top_blend`). Without it a
3.5-4.8 km/s layer 2A sat under v0.4.2's 5-6 km/s and showed as a slow ring in the slices below the seafloor.

### D-B134 (proposed): the lid and D-B073

Below the oceanic lid the rule fades back into the model over 10 km. The lid is 10 km thick below the Moho, so at a
typical Gorda column (Moho 9 km) the weight is 1 down to 19 km and 0 below 29 km. No published lid thickness was used
here; the numbers keep the change inside the depth range where the starting model is wrong (12-25 km) and return to
it where it carries the regional upper mantle. The D-B073 shallow-crust S rule (Vs = min(Vs, Vp/2.1) within 2.5 km of
the seafloor offshore) still acts after the rule. With Zhu's gamma above 2.1 down to about 3 km, it changes nothing in
the plate sediment.

### D-B135 (proposed): cells above the surface and the fluid mask

Cells above the solid surface (water, air, station source patches) take the plate value at the seafloor (d = 0), the
rock-continued convention of the fields; `build_field`'s fluid mask then applies unchanged. So the water and air
velocities, and the fluid-node time rule, are those of v6.1.

**Amendment (proposed, 2026-12-05 14:10 PST, commit f89298f5): cell averages in the travel-time fields.** All five
v0.4.3 arms stopped at 13:57-14:06 on the grid builder's check for negative times: S at G05D.7D, -0.12 s at nodes 5 km
from the station. The cause was the sampling of the sediment, not the arms. Zhu et al.'s Vp/Vs is 9.4 at the
seafloor, so the sediment Vs rises from 0.18 km/s at the seafloor to 0.43 km/s 0.2 km down. `build_field` took the
velocity at the cell centre, and the 1 km cell holding the station (seafloor 4.50 km, station 4.56 km) got 0.18 km/s
over its whole height, while the 0.5 km cell got 0.49 km/s. The vertical S time from G05D down to 3 km below the
seafloor was 3.25 s in the 1 km field and 1.76 s in the 0.5 km field (exact 1.74 s). The Richardson combination
T0.5 - 1.28 (T1 - T0.5) assumes the two fields hold one model and differ only by grid error, so with a 2 s gap it went
negative. The stations that passed the check carried the same error: T0.5 - T, 5-15 km from the station, was 1.95 s
at G05B.7D, 1.82 s at G02D.7D, 1.51 s at G02B.7D, 0.73 s at G04D.7D and 0.32 s at G10D.7D, against -0.005 to 0.045 s
in v0.4.2. Those S grids were up to 2.5 s early away from the station. A second fault sat in the same place: where a
column has no sediment (ridge axes), a point above the seafloor still went to the sediment branch and took 0.18 km/s,
not the top of layer 2A. That velocity sets the rock continuation used for events within one node of the seafloor,
so it would have pushed ridge-axis events away from the seafloor.

The fix keeps the rule and changes how the fields sample it. Each cell of an oceanic-rule column, down to the Moho,
takes the slowness of the rule averaged over the part of the cell below the seafloor (sub-samples every 0.025 km,
params `b4.oceanic_cell_sub_km`; `oceanic_rule.Rule.blend_cell`). A cell wholly above the seafloor takes the average
over the top cell height below it. A point above a sediment-free seafloor takes the top of layer 2A. With this the
vertical S time at G05D is 1.877 s in both fields. The 0.14 s left against the exact time is the 0.06 km of sediment
between the merged seafloor and the station depth. The product nodes are unchanged (the builder blends only rock nodes
below the seafloor), so the five arm products were not rebuilt; their grids were (old grids kept in
`/wd4/mdenolle_v62/sens/grids_old_centre/`). Clamping the negative times, a T0.5-only grid for these stations
(rejected by D-B052) or a higher Vs floor would each have hidden the error rather than removed it.

### D-B136 (proposed): where v0.4.3 lives until the PI registers it

The product goes to `/wd1/mdenolle_data/catalog_v6/v6.2_staging/models/cascadia_obs_tomo/` and not into the registry
(`tomo_v1/models`). The grid builders read it through the environment variable `MODEL_STORE` (`b4_time_grids.STORE`,
`b4_wide_grids`). Registration (copy to the registry, NLL identity fields, Zenodo) waits for the PI.

### D-B126 (adopted by the PI, 2026-12-05 11:56): disk

Scratch (NonLinLoc grids, SSST grids, NLLoc work files) goes on `/wd4/mdenolle_v62`. Products (model, catalog,
reports, manifests) go on `/wd1/mdenolle_data/catalog_v6/v6.2_staging/`. The /wd1 floor of 500 GB stays and nothing
on /wd1 is deleted for v6.2. My earlier proposal for this was adopted as D-B126 (commit 263c672a on tomo/tiles).

## D-B137 (proposed): sensitivity test, design and decision rule

The decision rule below was written at 12:12 PST on 2026-12-05, before any score existed.

Sets (`b4_v62_sens.py sets`, seed 6202). Catalog v6.1 events of the test regions, drawn from production tiles: per set,
the candidate tiles (at least 20 candidates) are sorted along the set's long axis and cut into groups, and up to n/groups
events are drawn from the fullest tile of each group. Every MT-matched event of the set's segments joins (any tier).

| Set | What | Tiers | Events | Tiles | MT |
|---|---|---|---|---|---|
| GR | Gorda Ridge axis | A-C | 895 | 11 | 8 |
| GP | Gorda plate | A-C | 704 | 17 | 27 |
| MFZ | Mendocino transform | A-C | 622 | 12 | 27 |
| BL | Blanco | A-C | 730 | 18 | 30 |
| AX | Axial | A-B | 1000 | 1 | 0 |
| MTJ | triple junction | A-C | 644 | 8 | 58 |
| OF | offshore forearc (region) | A-C | 417 | 16 | 17 |
| PU | Puget onshore control | A-B | 421 | 18 | 21 |

5,433 events in 97 tiles, 188 MT-matched. Stations with fewer than 5 arrivals in the whole sample are left out of
every arm (87 stations, 210 of 90,595 arrivals), which saves their grids in every variant.

Arms. v042 runs on the v6.1 grids (model v0.4.2). nom, m78, m82, c5 and c7 each run on their own grids: b4_time_grids
for the 532 stations, b4_wide_grids for the 784 station-phases whose tile box needs a wide grid. All arms use the same
obs blocks as v6.1 production, the same tiles and the production code (`b4_v6_reloc.py` plan, it0, Loc2ssst 9999,
it1, Loc2ssst 16 km, it2). There is no coherence stage, because it needs every CC partner of an event.

Scores (`b4_v62_sens.py score`), per set, arm and pass: located fraction, median RMS, events above the solid surface,
depth below the seafloor (median and D90), depth change from v6.1, offset from the MT reference depths, and for AX the
share of tier A-B events within 2 km of the seafloor. There are two MT references and I keep them apart: `mt_centroid`
(Gorda gate MT centroid depths, mt_pairs.csv) and `comcat_depth` (the ComCat preferred depth of the MT-matched events,
comcat_mt_matched.csv). For NC solutions the second is a hypocentre, not a centroid.

Decision rule, on the SSST 16 km pass (it2, the production recipe), with it0 reported alongside:
1. Gates. No event above the solid surface in any arm; one there is a computation error to trace, not a reason to
   prefer an arm. In the onshore control PU, the median absolute depth change from v042 must be at most 0.2 km and the
   median RMS must not change by more than 1 %.
2. Among the variants that pass, the primary score is the median |depth - z_mt| over the offshore mt_centroid events
   (sets GR, GP, MFZ, BL, MTJ, OF). The lowest wins, unless its median RMS over the offshore sets is more than 2 %
   above the best variant's.
3. If the two best variants differ by less than the bootstrap standard error of that median (1,000 resamples of the
   MT events), I take the one closer to the literature centre. Mantle 7.85 km/s (R16) and crust 6.2 km (R4) put that
   order as nominal, then m78, c7, c5, m82.
4. v0.4.3 must also beat v042 on the primary score. If no variant does, I build no v0.4.3 and record the result for
   the PI.

**Amendment (proposed, 2026-12-05 15:27 PST, before any v0.4.3 score).** D-B128 changes the SSST recipe (path-scaled
corrections, below). The five v0.4.3 arms run with it, so the baseline in rules 1 and 4 is arm v042s: v0.4.2 on the
v6.1 grids with the same new recipe. Arm v042, run at 12:17 with the v6.1 recipe, stays as the reproduction of v6.1.
The difference v042s - v042 measures the recipe change alone.

## D-B138 (proposed): the variant chosen

Filled in after the scores (D-B137 rule).

Stage 1 (D-B157 arms, scored 2026-12-06 01:58 PST; report v6.2_staging/sens_arms/index.html):

* Gates: A and B pass (0 events above the surface, Puget control unchanged); C fails the onshore gate (Puget median
  |dz| 0.74 km) because its network models replace the onshore model too.
* Offshore MT centroid score, median |z - z_MT| (bootstrap SE): v042s 13.9 km (2.0), A 15.4 (1.6), B 16.1 (2.5),
  C 7.3 (1.5). Offshore median RMS: v042s 0.121 s, A 0.126, B 0.126, C 0.139.
* Rule: A ranks first (tied with B within one SE; literature order). Neither beats v042s, so rule 4 gives no v0.4.3
  from stage 1. Stage 2 (Am78, Am82, Ac5, Ac7) started 01:59; the rule is applied again on all column-A arms.
* Outside the rule: Axial tier A-B within 2 km of the seafloor v042s 72.0 %, A 81.5 %, B 56.5 %, C 25.7 %. Gorda
  Ridge axis median depth below the seafloor 15.7, 5.9, 1.9 and 20.1 km.
* The MT-matched events (110 offshore, median 54 phases) sit about 14 km below their MT centroids in every 3D arm,
  v6.1 included; A leaves them there (median depth 32.0 -> 31.3 km) while it moves the small events up (22.1 -> 15.8
  km). C brings them to 17 km at a median RMS of 0.226 s instead of 0.132 s.

Stage 2 (Am78, Am82, Ac5, Ac7 on column A, scored 2026-12-06 09:28 PST):

* All four pass the gates (0 above the surface, Puget control unchanged).
* MT score (SE): Am78 13.94 km (2.0), Ac7 14.24 (1.6), Ac5 15.15 (1.6), Am82 17.12 (2.0); v042s 13.94 (2.0). Exact:
  Am78 13.938, v042s 13.936.
* Rule: Am78 lowest, tied within one SE with Ac7, Ac5 and Anom; the literature order picks Anom. No variant beats
  v042s, so by rule 4 no v0.4.3 is built (none was). Axial tier A-B within 2 km: 81.5-81.9 % on every column-A arm.
* Proposed (for the PI): the rule gives no v0.4.3. Options and the launch commands are in the status file
  (paper_plan/cascade_driven/status_v62.md, section "For the PI"). The full relocation waits for the PI.

## D-B139 (proposed): station-jackknife depth criterion

Defined before any v6.2 location exists. For every located event of v6.2, relocate once without its nearest station
(all its arrivals, P and S), in the final pass's grids (SSST 16 km corrected grids, same tile box, same NLLoc control).
Let dz_jk = |z without nearest - z|.

* `depth_jackknife = "stable"` if dz_jk <= max(2 km, 2 sig_z), where sig_z is the event's own depth standard
  deviation;
* `"unstable"` if dz_jk is larger;
* `"not_tested"` if the event cannot be located without that station (fewer than 5 phases left, or rejected).

The flag goes in the v6.2 catalog. It neither moves nor drops events. The acceptance report gives its share per region.
Only the nearest station is removed because the depth trade-off this catalog fights is the one-near-OBS geometry: an
event with one close station and distant land stations. A full leave-one-out over all stations would cost one NLLoc
pass per station of every event.

Details fixed while writing the code (`b4_v62_jackknife.py`, params `v62_jackknife`), 2026-12-05 12:25 PST, after a
test on the v042 sensitivity arm (model v0.4.2) and before any v0.4.3 location:

* z is the event's depth in the final SSST pass it2 (all stations), not the catalog depth. The coherence stage moves
  about 30 % of the events after it2; comparing the jackknife to the it2 depth keeps coherence out of dz_jk. sig_z is
  sqrt(CovZZ) of that same it2 location.
* The nearest station is the one with the smallest epicentral distance among the phases that carry weight in it2.
* Events whose catalog row comes from the deep or edge pass were rejected or deep in it2: `not_tested`.
* Test on the v042 arm (5,433 events, v0.4.2, 4 min on 12 processes): 4,796 stable, 353 unstable, 284 not tested
  (277 with fewer than 5 arrivals left). Unstable share: Gorda Ridge 15 %, Blanco 10 %, Gorda plate 8 %, offshore
  forearc 8 %, MFZ 4 %, Puget 2 %, MTJ 2 %, Axial 0.2 %.

## D-B156 (adopted by the PI, 2026-12-05 15:50): plate boundaries for the front sediment excess

The PI adopted the candidate plate "bounded" (recorded by the hub as D-B156 on tomo/tiles, cc4c2bc0). Its rule is
now part of v0.4.3 (params `v62_model.plate_bounds`, commit ec74e908). `plate_v0.4.3.nc` was rebuilt with it at 15:52
(md5 00a1c85e) and is identical in every array to the candidate file. The 15:10 plate is kept as
`plate_v0.4.3_unbounded_1510.nc`, marked superseded. The five variant products were rebuilt (15:52), and the arms'
grids are being rebuilt from 15:54. The old products and partial grids are kept in `/wd4/mdenolle_v62/sens/*_old_unbounded_1511`.
Quick-looks for the PI: `quicklook_v043/adopted_bounded_1553/`.

The rule:
* The excess does not cross the JdF/Gorda - Pacific boundary (boundaries v2: Mendocino transform, Gorda Ridge, Blanco,
  JdF ridge, Endeavour, Sovanco; closed due west from the Sovanco and due east from the triple junction). It is 0 on
  the Pacific side and goes to 0 at the boundary over 20 km on the plate side. Within 20 km of the front the full
  excess is kept, so the plate top still meets the slab.
* The Gorda segment tapers over 50 km (front south of 42.99 N, linear to 200 km over 42.74-43.24 N; the taper length
  is kernel-averaged like the excess).
* Explorer is unchanged.

Its one step: up to 2.7 km of sediment across the Mendocino transform within 20 km of the trench, where the slab ends.
The PI accepted this with the candidate.

Seen in the D-B156 quick-looks, not new and not changed: south of the Mendocino transform the margin rule
(`south_lon_min`, first build) applies its seafloor-depth ramp only east of 125.3 W. On the Mendocino Ridge crest
(seafloor 1.6-1.8 km) w_dom drops from 1 to 0 across that longitude, and below 10 km Vp steps from 8.0 to v0.4.2.
It is reported to the PI with two possible fixes: ramp the cut, or apply the seafloor-depth ramp along the whole ridge.

## Oceanic column, options A and B (PI request via the hub, 2026-12-05 16:03): D-B132 amendment, PI to choose

The PI saw a 5 km discontinuity in front of the deformation front in the D-B156 quick-looks and asked for two
columns to choose from (products and quick-looks only, no grids, no arms). Code: commit b3b1f4e4. Quick-looks and
the full comparison: `/wd1/mdenolle_data/catalog_v6/v6.2_staging/quicklook_v043/columns_1609/README.md`.

* A (`variants.colA`, `column.mode: smooth`, `oceanic_rule.Rule.smooth_column`): one piecewise-linear Vp(z) from the
  seafloor to the mantle with no layer interface, through the Horning+ 2016 control values (1.7 km/s at the seafloor,
  1.7 + 0.6 d in the sediment up to 4.0, crust top 4.3 beneath the trench to 3.1 at 360 km west, 6.5 at 2 km into the
  crust, 7.1 at the Moho, 8.0 one kilometre below it). Vp/Vs follows Zhu+ 2020 in the sediment, then 1.95, 1.87, 1.85,
  1.75. Passes the plate-top inversion check.
* B (`variants.colB`, `crust.top_blend_km: 2.0`): v0.4.2 above the plate top (D-B155), the crust ramped from v0.4.2
  to the crust law at 2 km. Fails the check at one node (S, 50.0 N, 128.5 W, 0.257 km/s), where v0.4.2 at the plate
  top is faster than the law at 2 km. Built for the PI only, with `V62_INV_CHECK=report`.
* A adds, at the 162 oceanic OBS, a vertical delay over B of +0.43 s P and +1.71 s S on about 1 km of sediment, and
  +0.74 s P and +2.52 s S on about 3 km.
* Evidence for B: v6.1 static terms show no trend with sediment thickness (slopes +0.02 s/km P, -0.06 s/km S; A
  relative to B predicts about 0.15 and 0.4 s/km). Limit: a delay shared by the stations around an offshore cluster
  goes into origin times and depths and cannot show in the terms.
* Root cause of B's failing node (traced 16:20): it sits on the Explorer plate, where unresolved v0.4.2 is the start
  model and that start model already has mantle speeds at 9 km (Vp 7.5-7.8, Vs 4.4-4.5). The plate law puts the Moho at
  about 11 km there and so replaces that with crust. A guard (`crust.top_guard`, `oceanic_rule.Rule.crust_guard`: plate
  value max(law, model) in the oceanic crust) was tested on products only. Everywhere (colB2): too broad, 7,110 Vs
  nodes changed, up to +2.1 km/s at bare ridges. Under sediment only (colB3): passes, 282 Vp and 344 Vs nodes changed
  by > 0.2 km/s, about 80 % north of 49 N. v6.1 has 426 events in the Explorer area (0.25 %).
* Proposed (pending the PI): B as nominal with the Explorer plate north of the Nootka fault left out of the rule
  (v0.4.2 there already has a mantle), and A as one more arm scored by the D-B137 rule. If the PI picks A: skip the D-B073 Vs
  cap where the A column has weight, since A has its own Vp/Vs law and the cap adds a Vs step at 2.5 km below the
  seafloor where the sediment is thinner than 2.5 km.

## 125.3 W margin cut ramped (PI via the hub, 15:59): D-B131 amendment, switched on, the PI may refuse

South of the Mendocino transform, w_dom now phases in over a 30 km smoothstep centred on 125.3 W
(`v62_model.south_lon_ramp_km: 30`; 0 restores the hard cut; `b4_v62_model.py plate --no-south-ramp`). At 40.25 N,
w_dom is 0.86, 0.70, 0.50, 0.31 and 0.11 at 125.40, 125.35, 125.30, 125.25 and 125.20 W, where it was 1, 1, 1, 0, 0.
`plate_v0.4.3.nc` was rebuilt with it at 16:06. The plate without it is kept as `plate_v0.4.3_bounded_noramp_1552.nc`.

## Plate-top inversion check (D-B128 family, proposed)

A rule-made fall of Vp or Vs with depth near the plate top stops the build. `oceanic_rule.inversion_count` counts the
depth steps that touch [plate top, plate top + top blend] where the new velocity falls by more than
`v62_model.inversion_tol` (0.1 km/s) and by more than the model's own change. It runs on the product nodes
(b4_v62_model.py) and on every NonLinLoc cell column (b4_time_grids.py, before the grid file is written). It runs in
the oceanic domain only: in the forearc, the subducted crust under the fast forearc is a real low-velocity layer (26
steps in a first, wider version). `V62_INV_CHECK=report` builds a failing product for comparison and records the
failure in its rule_prm. It is never used for grids.

On the cells, only steps between two rock cells count (fix 2026-12-05 16:40, ebcbad49), as on the product nodes. The
first version also compared the cell above the seafloor, whose rock-continued value is the rule's average over the
top cell height below the seafloor (that cell is water in the field), with the partial seafloor cell below it. For a
steep column this looked like a fall: arm A stopped on 103,235 such steps (worst 1.535 km/s) and arm B on 23,813
(worst 1.28 km/s, thin sediment, layer 2A at the seafloor). A diagnostic on 5,384 product columns at 1 km depth steps
with rock-continued values found no step in A.

## D-B157 (PI 2026-12-05 16:26, via the hub): three arms, A, B and C, against v042s

The PI asked to test both columns and the ANSS network 1D models: "Test both A and B. I think A is going to look
better. You should also consider that the 1D velocity model from the PNSN or ANSS should be closer to the reality than
what we are coming up with. We should check that." All arms run on the same sets and tiles with the D-B128 recipe and
are scored by the D-B137 rule against v042s. Settings the PI did not answer, set by the hub and switchable: the
125.3 W ramp widened to 60 km (`south_lon_ramp_km`), and Explorer option 2 for B.

* First look (sent 16:3x): on the 67 offshore MT events that have a ComCat hypocentre (data/focal/comcat_mt.csv),
  median |ComCat depth - MT centroid| is 3.47 km (bootstrap SE 0.71), against 18.91 km for v042s on the same events.
  The 16 USGS moment tensors, independent of the network locations, give the same picture (ComCat 2.95-4.70 km,
  v042s 18.6-22.8 km).
* A-nom (`variants.Anom`): column A; the D-B073 Vs cap acts on v0.4.2's share only, Vs = w_S Vs + (1 - w_S)
  min(Vs, Vp/2.1) (`column.shallow_cap: weighted`, both on product nodes and cells). Capped nodes fall from 5,522
  (colA) to 1,324.
* B-nom (`variants.Bnom`): column B, with the Explorer plate left out (`domain.explorer: exclude`): w_dom fades to 0
  over 20 km across the Nootka fault zone line and is 0 north-west of it, so v0.4.2 stays there (it already has mantle
  speeds at 9 km). Line: Ocean Networks Canada, ArcGIS Online layer "Fault Line" (item
  eb1b9e917d9c4319b667021bc152d596, 2023-03-02), feature "Nootka Fault Zone": a centreline of three vertices digitized
  from NRCan earthquake locations and fault traces mapped by M. Riedel (pers. comm. 2015). Its NE leg strikes 34
  degrees, as in Rohr et al. 2018 (G3, doi:10.1029/2018GC007851) and Hutchinson et al. 2023 (33.3 +/- 0.4 degrees).
  ONC gives no open licence, so the vertices are kept in the private staging file
  model_inputs/nootka_onc/nootka_line_sw_ne.geojson (md5 checked by params `explorer_line`), not in this repository.
  The line is extended 500 km along its end segments for the side test; its SW end stops about 30 km short of the
  Sovanco transform, and the Pacific side there is already out (D-B156). Other traces seen and not used: Hasterok et
  al. 2022 (GPL-3, no source given, 30 degrees off the mapped faults); PB2002 and Mueller et al. 2019 have no Explorer
  plate. Plate rebuilt 16:38 with the field explorer_w; every other field identical to the 16:33 plate.
* B fix (implementation note, 16:5x): the 16:45 B grids stopped on 25 rock cells where the velocity fell with depth
  near the plate top (worst 1.28 km/s beyond v0.4.2's own change). All 25 sit on the Gorda and Juan de Fuca plates
  under 0.12-0.20 km of sediment, where v0.4.2 (the unresolved start model) has 5.8-6.4 km/s at the seafloor. The
  16:05 amendment ramp was still scaled by sediment thickness (sed / h2a, from the first D-B155 build), so under thin
  sediment the slow layer 2A came back under those fast seafloor values: the very step the amendment removed. With
  `crust.top_blend_strength: full` the ramp starts at the model's value at the plate top under any sediment, as the
  amendment text says. Bnom rebuilt (node check 0 steps) and restarted 16:51; the failing cells are kept in
  grids_old_Bnom_1645_thinsed/work_time_sens/field_1.P.inversions.csv. Consequence: under a bare seafloor B keeps
  v0.4.2's seafloor value and never shows layer 2A; A is the arm with a slow upper crust.
* Cell fix (implementation note, 17:4x): A's 0.5 km P field stopped on 4 cells (worst 0.34 km/s). All 4 are in
  station columns: the station patch makes the cells from the station's cell down rock, including one wholly above
  the merged seafloor (Gorda Ridge OBS column at 42.59 N 126.89 W; 44.31 N 129.95 W). `Rule.blend_cell` gave such a
  cell the mean over one cell height below the seafloor, deeper than the part-wet cell under it, which averages only
  the top 0.1-0.3 km; in A's steep sediment column the upper cell was faster. A wholly wet cell now takes the column's
  value at the seafloor, the rock-continued value that `blend` and `plate_velocity` already use at a point (the
  4 cells then rise with depth, 1.70 -> 2.02-2.40 km/s). A restarted 17:43 (commit 2ae644d3). B's fields (16:51) were
  built before this fix; in B the column above the plate top is the model's own (weight 0) and the ramp starts at
  the model's value, so the change touches only wet station cells and rock-continued water values over bare seafloor,
  by at most about 0.1 km/s; B was not rebuilt. C has no rule.
* C: the ANSS network 1D models as the networks run them in Hypoinverse (`b4_v62_sens_c.py`, params `v62_sens_c`).
  - Sources (private staging model_inputs/network_1d, md5 manifest). NCSN: NCEDC Hypoinverse package
    hypoinv-standalone-20230210.zip, file multmod5a.hyp (NC processing v06: crt, psm and nod commands, POS 1.778,
    default model 1 = NCG) and the CRT files. MEN: tops 0 / 4.2 / 22 / 24 km, Vp 3.50 / 5.05 / 6.90 / 7.90 km/s,
    linear between tops, constant below; NCG: 0 / 3.5 / 23 / 27 km, 2.70 / 5.70 / 6.80 / 8.05 km/s. PNSN: Stone et al.
    2018 (JGR 123, doi:10.1002/2017JB014966) supporting tables ds03 (layers) and ds04 / ds05 (nod commands); the PNSN
    land and JdF models there are "the same as those used by the PNSN"; homogeneous layers (CRH); Vp/Vs 1.78, "the
    same ratio used by the PNSN". J1 (JdF): 6.5 km/s to 5 km, 8.0 below. The repository's data/vel_pnsn_*.csv hold the
    same tops and velocities but turn them into gradients and use Vs = Vp/1.732; arm C reads the published tables.
  - Datum: the model surface (merged surface: seafloor offshore, topography on land). Hypoinverse CRH/CRT depths are
    relative to the model surface and stations sit on it (hyp1.40, p. 13); a sea-level datum would put OBS stations
    2-3 km into the model, which the network never does.
  - Vs: Vp / 1.78 for PNSN; for NCSN, Vp / POSM of the model's psm command (MEN 1.716, NCG 1.714). NCSN computes S
    times as POSM x P time + POSB; the constant POSB (MEN 0.557 s, NCG 0.378 s) is not a velocity and is left to the
    S station terms.
  - Network per event: NCSN for GR, GP, MFZ and MTJ (PI) and for the 113 OF events inside NC's ComCat authoritative
    polygon (40.5-41 N off Cape Mendocino); PNSN for the rest.
  - Model per event: Hypoinverse's node weights at the v6.1 epicentre (inner circle: that model alone; else up to 3
    outer-circle hits with a cosine taper, normalised above 1, default model below 1). Hypoinverse mixes the travel
    times of the weighted models; here each event takes the model with the largest weight (one grid set per model).
    804 of 5,433 events sit in transition rings, 342 of them with a largest weight below 0.75 (assign.csv keeps all
    weights). Result: MEN 2,253 events, J1 1,730 (all AX and BL), NCG 725, P4 623 (PU and 202 OF), K3 51, O0 51.
  - Not in the sources, so stand-ins (open questions for the PI): PNSN's default model outside all node circles (Stone
    et al. used one of their own offshore models as default; here the nearest node circle's model, so Axial takes
    J1); PNSN's production node layout (the ds04 / ds05 nodes are Stone et al.'s arrangement of the PNSN models; J1
    radii differ between ds04, 161 / 14 km, and ds05, 151 / 24 km; ds04 kept). No station delays (the networks' del
    files) are used: the SSST terms of the recipe play that part, as in the other arms.
  - Launched 16:56 as six arms CMEN, CJ1, CNCG, CP4, CK3, CO0 (`b4_v62_sens_c.sh`); C is scored on the union.
* Staging (hub): A-nom, B-nom and C first; m78, m82, c5 and c7 then on the winning column only.
  - Implementation (2026-12-06 01:1x): the four second-stage arms are defined in params for both columns (Am78,
    Am82, Ac5, Ac7; Bm78, Bm82, Bc5, Bc7: the column's own settings plus one factor); only the winner's four are
    built. In the D-B137 tie-break (rule 3, literature order), a column arm ranks as its factor: Am78 as m78, Anom
    as nom. The scorer also writes score/tier_table.csv (per set and tier: depth change from v6.1, share of changes
    above 10 km, median gap). That table is descriptive and outside the rule.
  - Arm C cannot pass the rule's onshore gate. It replaces the Puget Lowland control's model too (PNSN P4), so the
    PU events move; the gate allows 0.2 km. C is reported next to A and B on the offshore numbers and is not
    chosen by the rule.
* Wide grids, checked and not changed (implementation note, 2026-12-06 00:34). In some station-phases, the gap D
  between the fine grid and the raw wide time R is large: KTR.NC P 0.67 s, B020.PB P 2.10 s, PA05.C8 P 2.56 s.
  Production v6.1 has the same values (KTR.NC 0.6727 in both). In v6.1, D_median exceeds 0.5 s in 439 of 1,392 grids
  and its p95 is 1.95 s. The cause is the raw run's source cell. Coastal stations sit within 0.04 km of sea level,
  just under the air cells (0.3 km/s), so the 2 km cell [z' -1, 1] around them averages air and rock (about 1.76 s/km).
  T2 then starts about 1.8 s late while T1 does not, and the Richardson step R = T1 + k (T1 - T2) makes R about 2 s
  early. The fine grids are right (0.1-0.2 s at the node next to the source). The continuity correction C cancels the
  constant part, which is what it was designed for. What remains is the spread within one grid (p95 - p05 of
  0.15-0.23 s for these stations), inside the design's tested range of -0.25 to +0.39 s. The arms keep the v6.1
  recipe so that they compare with v042s. For later builds, the root-cause fix is to run the raw 1 and 2 km
  Grid2Time with the source cell rock-continued, as the fine build does (open item for the PI).

## D-B128 (adopted by the PI, 2026-12-05 14:40): no negative travel-time node; implementation (proposed)

The PI's decision: every v6.2 grid (raw and corrected, P and S, every SSST step) has no negative node; trace the
cause, fix it where it arises, add a check that fails on any negative node, no clamping or dropping, and report how
many v6.1 events used negative nodes. v6.1 keeps its registered grids.

Where the negatives come from. Raw grids are never negative (b4_time_grids checks every node; v6.1 base times at the
offending nodes were 0.019-1.8 s). One clamp did sit in the raw grid builder: a node above the seafloor whose continued
time came out negative was set to 0. It never acted in v6.1 (0 nodes in 1,392 grids). It is now an error that stops
the build (2026-12-05 15:32 PST), so a negative there would be traced, not hidden. Loc2ssst (NonLinLoc v7.1.07, `add_ssst_to_traveltime_grid`) writes
T = T_in + C, where C is the Gaussian-weighted mean residual of the located events (weight exp(-d^2/CharDist^2) +
1e-7, d the event-node distance), trilinear between LSGRID nodes. Nothing in it keeps T_in + C positive. Of the
PI's candidates:
* Sign: correct. The residual is observed - predicted, and a negative mean residual shortens the time as it should.
* Size: the corrections reach -1.98 s. The S residual cap is 2 s (LSPHSTAT), and the static pass is estimated per
  tile from that tile's events plus its halo, so a few arrivals can set it. J48B.7D S is -1.83 s in one tile and
  +0.29 s in another, with a network-wide median residual of +0.007 s.
* Smoothing radius and interpolation: they move the problem around but do not cause it.

The cause is structural. A correction measured by events at some travel time is applied unchanged at nodes much closer
to the station, where the model time goes to zero. Any negative correction then crosses zero next to the station;
J36A.7D P at -0.29 s gives 18 negative nodes. v6.1: g0 1,529 nodes (143 station-phases), g1 5,186 nodes in 754 grids,
all 0.07-5.8 km from their station (median 1.4 km). 1,370 nodes were already negative after g0, and 3,816 were made
negative by g1 (correction median -0.42 s, minimum -1.79 s).

v6.1 events that used negative nodes (`v6.2_staging/d_b128/count_v61_events_negative_nodes.py`, summary.json,
v61_events_on_negative_nodes.csv). Counted: events whose final hypocentre lies in a grid cell with a negative corner,
for one of their own arrivals. Result: none of the it2 relocations; 94 coherence relocations, all at Axial (tile
t07_32, AXAS2.OO S, about 3 km depth), each with one negative corner and a positive interpolated time
(0.38-0.63 s). No v6.1 event has a negative predicted travel time at its hypocentre. The it2 hypocentres are all at
least 1.0 km from a negative node of their own grids. The negative nodes may still have pushed near-station events
away during the search; this count cannot see that. The deep and edge passes read the raw grids with static terms
and are not affected.

The fix (commit 8a474bfc, `b4_v6_reloc.lss_path_scale`, on by default; `V6_LSS_SCALE=0` restores Loc2ssst's grids).
Each corrected grid becomes T = T_in + C * min(1, T_in / P). P is the weighted mean predicted travel time of the same
arrivals, with the same weights. Loc2ssst computes it in a second run on copies of its inputs, with each arrival's
Tcorr (which Loc2ssst adds to the residual) raised by its TTpred; then P = T2 - T1, so the event selection, residual
cap and weights are Loc2ssst's own.
* Where the node is at least as far from the station (in travel time) as the events that measured the correction,
  nothing changes.
* Closer to the station the correction is applied in proportion to the travel time. A correction gathered along the
  path must behave this way: it vanishes at the station, where the true and the model times are both 0.
* The new time is T_in (P + C) / P below P and T_in + C above it, so it is positive wherever P + C, the weighted mean
  observed travel time of the arrivals, is positive. That holds unless an arrival was observed before its origin
  time.

`lss_tile_check` now fails the tile on any negative node and on any mismatch between the copy run and the main run.
Nothing is clamped and no node or event is dropped.

Test (v042 arm, tile t15_14, static pass):
* 679 negative nodes become 0; the minimum time is 0.109 s.
* The copy of NonLinLoc's interpolation reproduces Loc2ssst's grids within 1e-5 s, for both fine and wide input grids.
* Cost at the events' own positions: 44 % of event-arrivals lie below P and get a smaller static correction. The
  change has median 0, p90 0.024 s, p99 0.11 s and maximum 0.61 s.

The local pass (16 km) refits the corrections around the events afterwards. Arm v042s (v0.4.2, new recipe) measures
the net effect on locations against arm v042 (v6.1 recipe).

Result (arm v042s done 16:21, scored 16:23; /wd4/mdenolle_v62/sens/score/, log logs/score_v042s_1623.log):
* Negative travel-time nodes: 0 at g0 and 0 at g1 (v042: 1,331 and 903). Minimum corrected time 0.0196 s.
* Located: 5,431 of 5,433 in both arms.
* Final pass (ssst16), the same 5,431 events: median depth change 0.00 km, median |dz| 0.11 km, p90 0.59 km; median
  horizontal shift 0.09 km, p90 0.32 km. Median RMS 0.107 s in v042 and 0.108 s in v042s.
* 66 events (1.2 %) move more than 5 km in depth: 33 up and 33 down, nearly all with 5 to 10 phases and a depth
  error (sig_z) of 4.5 to 17 km. These are events whose depth sits between two minima and flips with a small change in
  the times, not a bias of the recipe.
* Moment-tensor centroid check (110 events): median |z - z_mt| 13.94 km in v042s, 14.01 km in v042. The deep bias
  offshore is the same in both; it is the v0.4.2 model (D-B122), not the station terms.
* So the D-B128 recipe removes the negative nodes at no cost to the locations. v042s is the D-B137 baseline.

Not used. Clamping T at 0. A larger time step or a minimum station distance. A reference time below P (for example
the nearest event's travel time): it changes less at the events, but it is not positive by construction where the mean
correction exceeds the nearest event's travel time, as at Axial.

## PI review of the first quick-looks (2026-12-05 14:47): answers

* Sediment step at the McCrory edge, step at the front, double-counted S delay: D-B131, D-B132 and D-B133
  amendments. Corrected quick-looks: `/wd1/mdenolle_data/catalog_v6/v6.2_staging/quicklook_v043/corrected_1511/`
  (README.md; 5 km bsl, 1/3/6 km below the seafloor, sediment map, sections at 44, 47 and 41.5 N). corrected_1503
  and corrected_1508 are superseded drafts, kept with a pointer.
* Uniform mantle 8.0 km/s: an age- or ridge-dependent mantle was considered and not built (see "Left out": Pn about
  7.7 km/s to 4-5 Ma, R17; 7.3-7.8 near the ridge axes, R10, R19). The m78 and m82 arms bracket it; the Seton et al.
  (2020) age grid is in external_geo if m78 wins clearly offshore.
* Blanco patch at 15 km. It is one connected patch of 160 nodes of v0.4.2's own tomography (Vp 6.8-8.56 km/s),
  at the resolved nodes (resolution 40/60). The node-to-node standard deviation inside it is 0.28 km/s against 0.36 km/s
  for the whole patch, so about 78 % of its variance sits at the 10 km node spacing, below what the data resolve.
  I read it as mostly noise. v0.4.3 keeps v0.4.2 where v0.4.2 is resolved (D-B130), so the patch stays as it is.
  Options for the PI: smooth the resolved nodes to their resolution length before the rule (changes v0.4.2's resolved
  values, so a model decision), or keep it. I recommend keeping it for v0.4.3 and flagging it in the paper.

## Left out, for the PI

* Axial has 11 km crust (R6, Arnulf+ 2018). The rule gives it 6 km. The Axial events are shallow and seen by the
  cabled array at short range, so the Moho matters little there, but the column is wrong below about 8 km.
* Young plate. Pn is about 7.7 km/s out to 4-5 Ma on the Juan de Fuca plate (R17), and 7.3-7.8 near the ridge axes
  (R10, R19). One mantle value is used everywhere; m78 tests the low end. An age-dependent mantle (Seton et al. 2020 age
  grid, already in external_geo) is the obvious next step if m78 wins clearly offshore of the ridges.
* Explorer plate crust is 8-10 km (R9, R10). It is not separated here, and few events are there.
* Azimuthal anisotropy of the uppermost mantle (4.6 %, R16; up to 10 %, R18) is not modelled.
* Loc2ssst corrected grids had negative travel times near stations (v6.1 production: 1,529 nodes at g0 and 5,186 at
  g1). The PI asked for a fix (D-B128); see its section above. v6.1 keeps its registered grids.
