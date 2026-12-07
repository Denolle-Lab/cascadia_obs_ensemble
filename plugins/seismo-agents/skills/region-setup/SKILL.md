---
name: region-setup
description: Create or update a region config (regions/<region>.yaml) from public sources, validate it, and produce the list of choices that need the PI's sign-off. Use when starting work in a new region.
argument-hint: "<region_id>"
---
# Region setup

1. Copy `${CLAUDE_SKILL_DIR}/../../regions/template.yaml` to `regions/<region_id>.yaml`.
2. Fill it from public sources and record each source with its licence: FDSN networks and station
   metadata; reference catalogs (ComCat, ISC, published local catalogs) with their depth datums;
   slab model (Slab2); plate boundaries; seafloor age grid; topography and bathymetry; published
   velocity models; heat flow.
3. Tectonic units: define each unit's geometry and type (oceanic plate, ridge axis, transform,
   slab, forearc, arc, continental crust, plateau). Check the prior for each with
   `seismo priors profile <type>`. Flag settings the registry does not cover well (e.g. oceanic
   plateaus).
4. Velocity model: list the candidates with sources. Do not choose silently. The start model must
   suit each tectonic setting (oceanic crust and mantle offshore).
5. `seismo region validate regions/<region_id>.yaml`. Fix failures other than sign-off.
6. Write `regions/<region_id>_signoff.md`: every choice that needs the PI (velocity model,
   catalogs and their roles, units, local rules, tools), with the alternatives. Leave
   `signed_off: null` in the config. Only the PI fills it.
