# Offshore start model v0.5.0 (D-B159)

Asked for by the PI on 2026-12-06 at 10:56 PST ("build the corrected offshore start model. version control
everything"). The name v0.5.0 is a placeholder until the PI registers the model. Registration is the PI's step
(`b4_v62_model.py register`); until then the product lives in staging.

## Why

Offshore, our tomography resolves almost nothing above about 15 km, so v0.4.2 there is its own start model. Every
offshore depth error we traced follows where that start model came from
(`paper_plan/cascade_driven/why_model/README.md`):

- **Published local 1D models** (Axial, Endeavour, western Blanco): our depths agree with the local catalogs.
- **CRESCENT Gen0 Vs, converted with Brocher's continental rule and Vp/Vs held at 1.76 or more** (eastern Blanco,
  Gorda, Mendocino, the Juan de Fuca plate): a fast top, low Vp/Vs and no oceanic Moho. Here v6.1 is 14 km deeper than
  Ren et al. 2023 east of 128.6°W, against 1.5 km to the west, with the same stations and picks.
- **A generic young-ocean 1D** (Nootka, Explorer): the mantle 7 km too shallow and about 1 km/s too fast. Here v6.1
  is 33 km too deep seaward of the deformation front.

## What it is

v0.4.2, plus one rule for unresolved offshore rock (`oceanic_rule.py`). The same rule sets the node values of the
product and the cells of the NonLinLoc travel-time fields, so the two cannot disagree.

| Where | Column | Source |
|---|---|---|
| Onshore, forearc wedge above the slab, resolved nodes | v0.4.2 unchanged | |
| Other oceanic columns | Column A of v0.4.3 (D-B157 arm A): sediment from the seafloor at 1.7 km/s + 0.6/s; crust top 3.1-4.3 km/s; 6.5 km/s at 2 km into the crust; 7.1 at the Moho; mantle 8.0 one km below it; crust 6 km | Horning+ 2016, Zhu+ 2020, Han+ 2016, 2018 (v0.4.3 literature table, `notes/v62_model.md`) |
| Axial caldera (full weight within 10 km, none beyond 30 km) | Wilcock+ 2016 Hypoinverse model, 0.2 km layers; mantle 8.0 from 7.6 km below the seafloor | MGDS 23844, `Axial_HI_vel.dat` |
| Central Endeavour (15 / 35 km) | Weekly+ 2013 model; mantle 8.2 from 6.6 km | Keck OBS network |
| Blanco transform, east and west alike (15 / 40 km of the adopted traces) | Kuna 2020 model as used by Liu+ 2025: 4.2 km/s for 1.5 km with Vp/Vs 2.7, 6.0, 6.9, mantle 7.87 from 7 km | Liu+ 2025 (Hypoinverse) |
| Nootka fault zone and Explorer plate (north of 48.3-48.7°N, east of 130.3-129.8°W) | Column A with a 9 km crust: Moho about 13 km below sea level | Hutchinson+ 2019 (Moho 12-14 km bsl seaward of the front), Hutchinson+ 2023 (~13 km in the Nootka fault zone, Explorer crust possibly to 15 km), Au & Clowes 1984 (line EX3: mantle top 11 km below the seafloor) |
| Gorda plate (south of 43.24-42.74°N) | Column A with mantle Vp 7.7 | Beaudoin+ 1994 ("Mantle velocities of 7.7 km/s"), Shor+ 1968 (low mantle velocity in the Gorda basin), Gong & McGuire 2021 (Beaudoin-based test models, 7.0 to 7.7 at the Moho) |
| All oceanic columns | Vp/Vs 2.1 half a kilometre into the basement (column A had 1.95), 1.87 at 2 km | Median of the published basement-top values at 0.5 km: Wilcock 2016 2.2, Weekly 2013 1.72, Barclay & Wilcock 2004 1.68-2.8, Au & Clowes 1984 2.14 / 1.68, Kuna 2019 2.7, Braunmiller & Nábělek 2008 2.03, Ren 2023 2.65 |

Footprints fade with a smoothstep. The crust and mantle changes also fade to zero over 30 km towards the plate file's
Pacific-plate boundary, so nothing steps at a ridge. Regional columns use the published layers as published (constant
within a layer, as Hypoinverse uses them). Below their Moho, they keep the published mantle down to 10 km under it,
then taper back to v0.4.2 over 10 km, as column A does.

## Checks (2026-12-06, `v0.5.0/`)

One-way vertical P time from the seafloor to 10 km below it, in s, from the columns the travel-time fields carry:

| Site | v0.4.2 | Column A | v0.5.0 | Published local model |
|---|---|---|---|---|
| Axial | 1.62 | 1.66 | 1.68 | 1.68 (Wilcock 2016) |
| Endeavour | 1.52 | 1.61 | 1.52 | 1.52 (Weekly 2013), 1.61 (Wilcock 2002) |
| Blanco west | 1.61 | 1.70 | 1.58 | 1.58 (Liu 2025), 1.64 (Ren 2023), 1.67 (Christeson 2010) |
| Blanco east | 1.52 | 1.71 | 1.58 | 1.58 (Liu 2025), 1.64 (Ren 2023), 1.60 (Christeson 2010) |
| Nootka, seaward | 1.51 | 2.10 | 2.12 | 2.06-2.08 (Au & Clowes 1984), 2.48 (SeaJade start model) |
| Explorer | 1.51 | 2.24 | 2.28 | 2.06 (Au & Clowes 1984), 2.42 (SeaJade) |
| Gorda plate | 1.51 | 1.75 | 1.76 | none local (network models 1.3-2.1) |
| JdF plate | 1.56 | 1.88 | 1.88 | 1.99-2.02 (Stone 2018 trench, Morton 2023) |
| Oregon shelf (forearc) | 2.14 | 2.14 | 2.14 | unchanged |

- Moho below the seafloor: 11.1 km at Nootka and 11.3 km at Explorer (column A 8.1 and 8.3; Hutchinson 2019: 10-12 km);
  7.4 at Axial, 6.6 at Endeavour, 7.0 on the Blanco.
- The build's plate-top velocity-inversion check passes (0 steps in P and S).
- Column A rebuilt with this code matches the original to 5e-7 km/s.

## Choices to review

1. **Blanco: Kuna/Liu rather than Ren 2023.** Ren's VELEST model (also Lange 2026's) is slower at 1.5-7 km (vertical
   P time to 10 km: 1.64 s against 1.58 s). It is marked not verified in our literature table, and our Blanco depth
   reference is the Ren and Lange catalogs, so using their model would make that check circular. Swapping it in is a
   one-line change in params (`start_model_v050.regions.blanco.paper_key`).
2. **Gorda has no local OBS location model.** The 7.7 km/s mantle rests on refraction and abstracts. Shor+ 1968 also
   reports low mantle velocity west of the Gorda Ridge; this is not applied (abstract only).
3. **Thick sediment and S.** Column A's sediment Vs (Zhu+ 2020) adds about 1-1.5 s of vertical S time over v0.4.2 under
   thick sediment. D-B155 warned that v6.1's seafloor S station terms are near 0, so v0.4.2 may already carry that
   delay. With new station terms, a delay under a station is absorbed by its terms. The pilot's arm 2 (column A)
   will show whether it matters.
4. **A small Vp/Vs bump at the crust top under at least 2.6 km of sediment** (Zhu's curve ends near 2.04, below the
   2.1 at 0.5 km). Vs still rises with depth, and the build's velocity-inversion check passes. Capping it would also
   change column A in the forearc, where the "sediment" is the whole wedge, so it is left as is.
5. **Resolved nodes keep v0.4.2,** as in column A. Under Blanco these are about 130-160 nodes at 10-14 km below the
   seafloor.
6. **tomoDD cannot read the slow seafloor layer from the product nodes as they are.** The D-B158 pilot found that
   column A's sediment, sampled on tomoDD's 2 km nodes and copied into the water nodes above, made S times 7-9 s too
   long at 29 of 86 Blanco and 15 of 81 Nootka-Explorer OBS (pilot proposal P2). Read straight down each column, the
   product nodes miss the exact S time by -1.5 to +0.8 s (median -0.44 s; `v0.5.0/node_grid_v050.png`). v0.5.0 replaces
   the 0.2-0.3 km/s seafloor Vs with the published 1.56 km/s on the Blanco (0.84-0.87 at Axial and Endeavour), where
   most of the bad stations were. Elsewhere it keeps column A's sediment. Before tomoDD runs on v0.5.0, the inputs need
   the P2 fix: node values averaged in slowness over each node's depth cell, or the sediment moved into station delays.
   The NonLinLoc fields are not affected: their cells average slowness over 0.025 km sub-samples (b4.oceanic_cell_sub_km).

## Files

- `../b5_start_model.py`: plate fields (`plate`) and checks (`qc`); `../b5_start_model_qc.py`: the checks.
- `../oceanic_rule.py`: `Rule.regional`, `Rule.moho_depth`, `regional_columns`; per-column mantle Vp. Column A
  reproduces exactly: rebuilt from the same plate, max |dVp|, |dVs| = 5e-7 km/s against the 2026-12-06 build.
- `../b4_v62_model.py`: variant `S050`; the regional numbers are embedded in the product's `oceanic_rule`
  attribute, so the product does not depend on these CSVs once built.
- `../params.yaml`: `start_model_v050` (every number and its source) and `v62_model.variants.S050`.
- `literature/*_models.csv`: copies of `paper_plan/cascade_driven/depth_lit/*_models.csv` taken 2026-12-06 (md5:
  axial_endeavour 247ae87d, blanco 57c613c9, gorda_mendocino 8d8e6fba, jdf_forearc 8d3cd179, nootka_explorer
  9b669da9). Only rows with datum bsf and verified yes can feed a regional column (`regional_columns` refuses others).
- `v0.5.0/`: build and check records (manifests, sha256, figures, tables) of the staged product.

## Rebuild

```
cd workflow/10_tomography
export LD_LIBRARY_PATH=<repo>/.pixi/envs/default/lib; PY=<repo>/.pixi/envs/default/bin/python
$PY b5_start_model.py plate                       # -> /wd1/mdenolle_data/model_v050_staging/plate_v0.5.0.nc
$PY b4_v62_model.py build 0.5.0 --variant S050 --plate /wd1/mdenolle_data/model_v050_staging/plate_v0.5.0.nc \
    --store /wd4/mdenolle_model05/store --nll     # product + 1 km NonLinLoc fields
$PY b5_start_model.py qc                          # -> /wd1/mdenolle_data/model_v050_staging/qc/
```

# Start model v0.5.3 candidates (D-B172): v0.5.2 plus the published accretionary wedge

Candidates only, built for tile tests: not registered, not used for production grids or relocation until the PI
approves the literature table and chooses a variant. Parameters: `../params.yaml` `start_model_v053` (every number
and its source) and `v62_model.variants.S053*`. Numbers: `literature/wedge_v053_columns.csv` (written by
`b5_start_model.py wedge-table` from the study's literature table; published values with DOI only; md5 recorded in
the plate and in each product's rule). A corrected value is a rerun (`wedge-table`, `wedge-plate`, `build`), not a
code edit.

## Column (forearc domain, deformation front to coast, 39.9-50.1 N; above the McCrory+ 2012 slab top)

- Top part, 0-0.3 km below the seafloor: Vp = 1.7 + 0.6 z (Horning+ 2016), Vs = Vp / (6.672 exp(-7.299 z) +
  2.728 exp(-0.09 z)) (Zhu+ 2020 eq. 3). Within 25 km of a drill hole with Vp and Vs logs (9 holes, ODP Leg 204 and
  IODP Exp. 311), the harmonic log Vp and Vs over the logged interval (Horning / Zhu above it); footprint weight 1 to
  25 km, smoothstep to 0 at 30 km.
- Below 0.3 km: Vp of the Stone+ 2018 zone models (NWashington north of 46.1-46.3 N, Oregon south of it; Shelf where
  the seafloor is shallower than 0.4-0.6 km, Trench deeper; smoothsteps across both bands). The Oregon zones are
  borrowed for N California. Stone's layer tops are read as km below the seafloor (Hypoinverse CRH convention, stations
  at the model top); the source states no datum, so the sensitivity arm S053FSB reads them below sea level.
- Vs below 0.3 km: Vp / 1.9 (Chen & McGuire 2016, N California wedge, borrowed north of 42 N) ("fast"), or the Zhu
  law to 3.5 km then Vp / 1.9 ("central").
- SeaJade arm: the Hutchinson+ 2023 start model (node values, linear in depth, km below sea level) north of
  48.1-48.3 N instead of Stone NWashington.
- Each component column ends where its Vp first reaches 5.5 km/s (backstop, Ashraf+ 2025, Nolan+ 2026), with a
  1 km linear taper below; every column ends at the slab top.

## Variants (after the study's verification, ledger EL-103 and EL-105)

| label | variant | Vs below 0.3 km | depth | role |
|---|---|---|---|---|
| 0.5.3-A | S053A | fast | to 2 km below the seafloor; Nootka-Explorer margin (north of 47.6-47.8 N): to the backstop / slab top | primary candidate |
| 0.5.3-B | S053B | fast; Nootka-Explorer central | to 2 km everywhere | candidate |
| 0.5.3-A-sj | S053ASJ | as A | as A; SeaJade column north of 48.1-48.3 N | candidate |
| 0.5.3-fast | S053F | fast | to the backstop / slab top everywhere | diagnostic |
| 0.5.3-central | S053C | central | to the backstop / slab top everywhere | diagnostic |
| 0.5.3-fast-sj | S053FSJ | fast | as 0.5.3-fast, SeaJade north of 48.1-48.3 N | diagnostic |
| 0.5.3-fast-stonebsl | S053FSB | fast | as 0.5.3-fast, Stone tops read below sea level | datum sensitivity |

Depth limit (A, B, A-sj): weight 1 to 1.75 km below the seafloor, linear to 0 at 2.25 km (centred on 2 km, so the
added time equals a cut at 2 km to first order); v0.5.2 below.

## Taper into v0.5.2 (documented here, all in the plate file `plate_v0.5.3.nc` and the rule)

- Horizontal: weight `wedge_w` = smoothstep from 0 at the nearest oceanic-domain column (the deformation front, the
  Mendocino transform and the 50.1 N end of the slab grid) to 1 at 5 km, times a smoothstep from 0 at the nearest
  onshore or inland-water column to 1 at 5 km (the coastal OBS lie at least 9 km from it). Outside the forearc
  domain the weight is 0.
- Vertical: backstop taper (1 km) and depth-limit taper (0.5 km, A/B), and the slab top (a step, as the v0.5.2
  forearc rule).
- Resolution: the wedge acts only where v0.4.4 is unresolved (weight x (1 - R), R the product's resolution mask), as
  every v0.5.x rule.
- The wedge is laid over the v0.5.2 rule's value (nested blend); the returned rule weight includes it, so the D-B073
  shallow S cap does not act on the wedge's share.

## Flags and checks

- `b5_start_model.py wedge-flags --product <nc> --out <dir>`: companion file `v<label>_wedge_flags.nc` with, per
  product node and per tomoDD cell node, the source bits (top law, drill-hole log, Stone zone model with inferred
  datum, Stone Oregon zone borrowed for N California, SeaJade, Vs from a Vp/Vs rule, Stone zone outside the area
  Stone verified (south of 41 N, north of 48.5 N)), the wedge weight before and after the resolution factor, and the
  source shares.
- `b5_range_check.py`: class `wedge_published` (window 1.6-15 within 1.5 km below the seafloor, 1.6-2.5 below), the
  wedge column tested for Vp/Vs >= sqrt(2) and Vs < Vp wherever it has weight (S3).

## Rebuild

```
cd workflow/10_tomography
export LD_LIBRARY_PATH=<repo>/.pixi/envs/default/lib; PY=<repo>/.pixi/envs/default/bin/python
$PY b5_start_model.py wedge-table                     # literature/wedge_v053_columns.csv
$PY b5_start_model.py wedge-plate --out <staging>/inputs_ab
$PY b4_v62_model.py build 0.5.3-A --variant S053A --plate <staging>/inputs_ab/plate_v0.5.3.nc --store <dir>/models \
    --base-version 0.4.4 --base-store <v0.4.4 store> --nll
$PY b5_start_model.py nodes --product <dir>/models/cascadia_obs_tomo/v0.5.3-A.nc --out <dir>/tomodd_nodes
$PY b5_start_model.py wedge-flags --product <dir>/models/cascadia_obs_tomo/v0.5.3-A.nc --out <dir>/flags
```
