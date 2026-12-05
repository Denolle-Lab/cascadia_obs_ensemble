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

### D-B132 (proposed): the plate column (table T1)

Depth d is measured below the top of the igneous crust (plate top). In domain 1 the plate top is the seafloor plus
the sediment. In domain 2 it is McCrory's slab top.

| Layer | Value (nominal) | Source |
|---|---|---|
| Sediment thickness, oceanic domain | McCrory slab top minus seafloor where the slab grid covers the incoming plate (68,620 columns; 1.4-3.5 km near the front); GlobSed v3 elsewhere (Straume et al. 2019, 10.1029/2018GC008115) | R38-R40: 1.8-3.5 km at the front; GlobSed gives only 0.6-1.3 km there |
| Sediment Vp | 1.7 km/s at the seafloor + 0.6 /s x depth, at most 4.0 km/s (guard) | R38 (Horning+ 2016, Oregon) |
| Sediment Vs | Vp / gamma, gamma = 6.672 exp(-7.299 z) + 2.728 exp(-0.09 z), z km below the seafloor (9.4 at the seafloor, 2.5 at 1 km, 2.1 at 3 km); at least 0.1 km/s (guard) | R42 (Zhu+ 2020, eq. 3, Cascadia Basin; accepted manuscript) |
| Crust thickness | 6.0 km | R1-R4 (JdF 5.7-6.6, mean 6.15), R12 (subducted Gorda ~6), R48 |
| Layer 2A | 0-0.5 km, Vp 3.5 -> 4.8, Vp/Vs 1.95 | R27, R29, R30, R32, R33 (top 3.1-4.3; base 4.8; 0.33-0.5 km); R37 |
| Layer 2B-2C | 0.5-2.0 km, Vp 4.8 -> 6.5, Vp/Vs 1.87 | R28 (2B to 5.4, 2C 5.8-6.5, total ~2 km), R36 (Poisson 0.30) |
| Layer 3 | 2.0 km to the Moho, Vp 6.6 -> 7.1, Vp/Vs 1.85 | R14, R28, R29, R23 (6.5-7.3) |
| Mantle | Vp 8.0 km/s, no gradient, Vp/Vs 1.75 | brief (variants 7.8 / 8.2); R15-R17, R20 span 7.7-8.1; R18 (Vs 4.5-4.6) |
| Lid and taper | full weight down to 10 km below the Moho, then linear to 0 over 10 km | D-B134 |

In the forearc the subducted crust starts 2.0 km down the layer sequence (`forearc_skip_km`), so it is layer 3
throughout. Porous layer 2 velocities at 10-40 km depth would be wrong. The agentify session found and fixed the same
problem in its priors. The hydrated low-velocity layer at the slab top that receiver functions see is not modelled.

### D-B133 (proposed): the forearc keeps its wedge

In domain 2 the rule acts only below the slab top. The overriding wedge (accretionary prism, forearc crust) keeps
v0.4.2's values.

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

## D-B138 (proposed): the variant chosen

Filled in after the scores (D-B137 rule).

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

## Left out, for the PI

* Axial has 11 km crust (R6, Arnulf+ 2018). The rule gives it 6 km. The Axial events are shallow and seen by the
  cabled array at short range, so the Moho matters little there, but the column is wrong below about 8 km.
* Young plate. Pn is about 7.7 km/s out to 4-5 Ma on the Juan de Fuca plate (R17), and 7.3-7.8 near the ridge axes
  (R10, R19). One mantle value is used everywhere; m78 tests the low end. An age-dependent mantle (Seton et al. 2020 age
  grid, already in external_geo) is the obvious next step if m78 wins clearly offshore of the ridges.
* Explorer plate crust is 8-10 km (R9, R10). It is not separated here, and few events are there.
* Azimuthal anisotropy of the uppermost mantle (4.6 %, R16; up to 10 %, R18) is not modelled.
* Loc2ssst corrected grids have a few negative travel times near stations (v6.1 production: 1,529 nodes at g0 and
  5,186 at g1; t_min -1.66 s). This predates v6.2. I recorded it and did not change it here.
