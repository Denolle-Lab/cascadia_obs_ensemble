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
   velocity models; heat flow. Write every path under the site roots (`${SEISMO_DATA_ROOT}/...`,
   `${SEISMO_RUNS_ROOT}`, `${SEISMO_NLL_BIN}/...`), never as an absolute path of this machine; set the
   roots in the user's site config outside git (`seismo site init`, then `seismo site check
   regions/<region_id>.yaml`).
3. Tectonic units: define each unit's geometry and type (oceanic plate, ridge axis, transform,
   slab, forearc, arc, continental crust, plateau). Check the prior for each with
   `seismo priors profile <type>`. Flag settings the registry does not cover well (e.g. oceanic
   plateaus).
4. Literature references per unit (skill literature-priors, gate G0; EXP-193, EXP-305): for every
   tectonic unit, the published local location and refraction models (with datum), local catalogs
   with data releases, centroid catalogs and their known biases, typical depth ranges and tails,
   and the stations each study used. Numbers from full text only, each with a locator. Point the
   config to the priors and checks tables under `x_literature`; list units with no reference
   under `x_literature.gaps`.
5. Velocity model: list the candidates with sources. Do not choose silently. The start model must
   suit each tectonic setting, compared from the seafloor down with the step 4 references (slow
   top, Moho, mantle; CONSTITUTION B2). Give every catalog and model a status (adopted, candidate,
   superseded) and a decision id (CONSTITUTION D7).
6. `seismo region validate regions/<region_id>.yaml`. Fix failures other than sign-off.
7. Write `regions/<region_id>_signoff.md`: every choice that needs the PI (velocity model,
   catalogs and their roles, units, literature gaps, local rules, tools), with the alternatives. Leave
   `signed_off: null` in the config. Only the PI fills it.
