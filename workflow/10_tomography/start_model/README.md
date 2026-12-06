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
