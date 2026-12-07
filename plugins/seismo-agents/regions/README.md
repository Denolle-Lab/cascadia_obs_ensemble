# Region configs

A region config is one YAML file that holds every fact about a study area: its bounds, map frame,
time window, networks, catalogs, velocity models, tectonic units, local rules, tools and gates. The
tools hold no region constants. To run the agents in a new place, you write a new file here and leave
the code alone.

| File | What it is |
|---|---|
| `cascadia.yaml` | reference instance: the Cascadia OBS ensemble as built (catalog v6.1, model v0.4.2) |
| `aacse.yaml` | draft: the Alaska Amphibious Community Seismic Experiment (2018-2019), used to test portability |
| `template.yaml` | annotated empty config to copy |

The schema is `lib/seismo_agents/region.schema.json` (JSON Schema 2020-12). Keys starting with `x_`
are free for site extensions.

## Create a config

1. Copy `template.yaml` to `<region_id>.yaml` and replace every `TO FILL`. Leave `TO DECIDE` where
   the PI must choose (the start model, for example). Tools treat any value that starts with
   `TO DECIDE`, `TO CHECK`, `TO FILL`, `TO PRODUCE`, `TO CONFIRM` or `TBD` as not yet chosen.
2. Point at data. Do not copy it. Write paths under the site roots (`${SEISMO_DATA_ROOT}/...`, see
   below) or relative to the config file, never as an absolute path of one machine: each user's site
   config (outside git) says where the roots are. The repository is public, so data,
   licence-restricted code, private catalogs and machine paths stay outside it.
3. For each catalog, write `depth_datum` (`sea_level`, `surface` or `unknown`) and the licence. An
   unknown datum is allowed: tools then carry both readings (below sea level and below the surface).
   Give the parsing keys (`sep`, `time_format`, `time_zone`, `depth_unit`, `depth_positive`,
   `distance_unit`, `mag_type`) and a `columns` map from canonical names to the file's column names.
4. Define the tectonic units (next section). Each unit's `type` selects a prior in
   `lib/seismo_agents/priors_registry.yaml`.
5. List bring-your-own tools with `byo: true`, their path, `sha256` and `restricted_patterns`. They
   are never copied.

## Validate

```bash
cd plugins/seismo-agents
PYTHONPATH=lib pixi run python -m seismo_agents.region validate regions/<region_id>.yaml   # checks (JSON), exit 0 / 2 / 1
PYTHONPATH=lib pixi run python -m seismo_agents.region show regions/<region_id>.yaml       # summary
PYTHONPATH=lib pixi run python -m seismo_agents.region units regions/<region_id>.yaml catalog.csv out.csv
```

`validate` prints check results as described in DESIGN.md (`pass`, `warn`, `fail`, `not_applicable`,
`error`) and a verdict. The exit code is 0 when nothing fails, 2 when a check fails and 1 when a
check cannot run. The checks are:

| Check | Severity | Fails or warns when |
|---|---|---|
| REGION_SCHEMA | critical | the file breaks the schema |
| REGION_SIGNED_OFF | critical | `signed_off` is empty |
| REGION_BOUNDS | critical | bounds are not a valid box |
| REGION_PROJECTION, REGION_TIME_WINDOW | major | the origin is far from the bounds, or the start is after the end |
| REGION_ENV | minor | a `${VAR}` is set neither in the environment nor in the site config (warn; fail when signed off) |
| REGION_SITE | minor | no site config, or it sits inside a git work tree (warn); a key the region uses still holds a template placeholder (fail) |
| REGION_FILES | minor | referenced paths missing on this site (warn) |
| REGION_CATALOG_DATUM | major | a depth datum is `unknown` (warn) |
| REGION_CATALOG_LICENCE | major | a licence is missing (fail), or `TO CHECK` (warn) |
| REGION_CATALOG_ROLES | minor | the number of primary catalogs is not 1 (warn) |
| REGION_VELOCITY_MODELS | major | a model is not named, or is `TO DECIDE` |
| REGION_UNIT_COVERAGE, REGION_UNIT_PRIORS | major | the bounds have points no unit holds, or a unit has no prior |
| REGION_TOOLS | major | a byo tool has no sha256, a hash does not match, or a licence is missing; a tool path whose site variable is unset (warn: hash not checked) |
| REGION_GATES | major | an outward action (merge, delete, publish, doi, contact, overwrite) is not gated, or `approval_dir` differs from the folder the hooks guard (warn) |
| REGION_LOCAL_RULES | major | a local rule has no reason or decision id |

A new config is ready for sign-off when only REGION_SIGNED_OFF fails. Warnings stay visible in
every run report.

## Sign off

Only the PI signs off. Agents and hooks never write this field. The PI fills:

```yaml
signed_off:
  by: <name>
  date: 2026-12-05
  scope: "catalog building and relocation; velocity model choice still gated"
  decision_id: D-...
```

Until then every tool that reads the config reports the warning "not signed off: agents must not
use this config for production runs". A changed config (new sha256) should be signed off again.

## Tectonic units and assignment order

Each event or model column gets the first unit, in this order, whose geometry holds it:

1. `line` units with `buffer_km` (ridge axes, transforms, the volcanic arc), priority 10;
2. `slab_model` units (needs depths; the point is at most `above_km` above the slab top, where the
   top is at least `min_slab_depth_km` deep), priority 20;
3. `polygon` and `file` units (GeoJSON with `feature_filter`, or lon-lat text), priority 30;
4. the `default: true` unit (`geometry: {kind: default}`), priority 99.

Set `priority` on a unit to change its place. Points that nothing holds and that have no default are
`unassigned`; `validate` tests coverage on a 41 x 41 grid over the bounds when there is no default.

`impute-model` uses the same units per column. When there is a slab model, it uses a composite slab
profile for columns of type forearc, volcanic_arc, continental_crust or other. The column's own
prior is cut at the slab top, and the oceanic plate prior hangs below it.

## Prior overrides

Values from the registry can be changed at two levels. Unit values override region values.

```yaml
priors:
  overrides:
    oceanic_plate:                 # every unit of this type in the region
      shallow_vpvs_min: {vpvs: 2.1, thickness_km: 2.5}
      decision_id: D-B073
tectonic_units:
  - id: cascadia_arc
    type: volcanic_arc
    prior_overrides: {variant: continental}   # this unit only
```

Allowed keys: `python -m seismo_agents.priors list` shows the registry. The `ALLOWED_OVERRIDES`
in `priors.py` lists the keys. The main ones are `variant`, `sediment_km`, `thermal_model`, `layers`
(per-layer `vp_top`, `vp_bot`, `vpvs`, `sigma`), `mantle_vpvs`, `mantle_sigma`, `mantle_T_c`,
`shallow_vpvs_min`, `crust1_path` (continental crust from CRUST1.0) and `as_type` (for units of type
`other`). Documentation keys (`source`, `sources`, `notes`, `decision_id`, `reason`, `values_check`)
are kept in the file and ignored by the code. A unit's `crust_thickness_km` and `age_myr` are passed
to the prior directly.

## Site variables and environment variables

Region files in git hold no machine path. Data, tools and run folders are written under site roots,
`${SEISMO_DATA_ROOT}`, `${SEISMO_PROJECT_DATA}`, `${SEISMO_RUNS_ROOT}`, `${SEISMO_KB_DIR}`,
`${SEISMO_NLL_BIN}`, `${SEISMO_TOMODD_BIN}` and `${SEISMO_APPROVALS_DIR}`, which each user sets once in
the site config outside git (`seismo site init`; template `site.env.example` at the plugin root; see
the plugin README, "Site config"). Example from `aacse.yaml`:

```yaml
slab_model:
  path: ${SEISMO_DATA_ROOT}/external_geo/slab2/alu_slab2_dep_02.23.18.xyz
```

`${VAR}` and `${VAR:-default}` are expanded in every string when the config loads: from the
environment, then the site config, then the built-ins `SEISMO_PLUGIN_ROOT` and `SEISMO_PROJECT_ROOT`.
Relative paths are then resolved against the config's folder. A variable set nowhere stays as
written: loading and `validate` still run (REGION_ENV warns, and fails for a signed-off config;
REGION_SITE reports the site file), but any tool that must open such a path stops with an error that
names the variable and the site file. Defaults inside `${VAR:-...}` must not be absolute machine
paths (the lint test `tests/test_no_absolute_paths.py` rejects them); `~/.seismo-agents/...` is
allowed. `seismo site check regions/<region>.yaml` lists every site variable a region needs.
