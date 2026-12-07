# seismo-agents: design (v0)

Decision D-B120 (PI, 2026-12-05 10:00 PST): turn the Cascadia OBS ensemble workflow into agents that
can be rerun in another region, with an evaluation suite that tells us whether they work.

This document fixes the contracts that every agent, tool and evaluation case follows. Change it
by pull request only.

## 1. Principles

1. **Agents judge and orchestrate; tested code computes.** Every number an agent reports comes
   from a deterministic, versioned script in `lib/seismo_agents/` with a test. Agents choose,
   check, explain and stop. They do not compute in free-form shell when a tool exists.
2. **Nothing is region-specific in code.** Bounds, projection, networks, catalogs, velocity
   models, tectonic units, priors, surfaces and tools live in one region config
   (`regions/<region>.yaml`, schema in `lib/seismo_agents/region.schema.json`). A person signs
   off on each region config before any agent uses it.
3. **Depth is model-controlled until proven otherwise.** The most expensive failure in the
   Cascadia work was a starting model with no oceanic mantle. The tomography did not resolve those
   nodes, so the final model equalled the start there, and events with one nearby station traded
   depth against the slow mantle. Every depth product therefore needs these checks: resolution at
   the hypocentres, a model-swap test, a nearest-station jackknife and a comparison by
   nearest-station distance.
4. **Impossible results are computation errors.** Never clamp, move, drop or edit a value to make
   a check pass. Flag it, keep it visible, find the cause, recompute.
5. **Pre-register, then compute.** Hypotheses, statistics, thresholds and decision rules are
   committed before any test statistic is computed. Later changes are labelled deviation or post
   hoc.
6. **Verification is a battery of deterministic checks first.** An LLM's recall on real errors is
   low and does not repeat across runs (SPOT benchmark), so an LLM verifier alone is not enough.
   The verifier runs the check battery, then reads and argues from its output under separate
   lenses: data, statistics, physical plausibility and novelty.
7. **The PI gates irreversible and outward actions.** These are merges, deletions, public
   releases, DOI minting, contacting people and overwriting data products. Hooks enforce what they
   can; the agents ask for the rest.
8. **Everything leaves a trace.** Each stage writes a manifest of inputs with hashes, the code
   commit, parameters, outputs and clock times, plus a checks file. Audit the trace, not only the
   report.

## 2. Agent roster

| Agent | Role | Writes | Must not |
|---|---|---|---|
| `study-lead` | Turns a science question into staged work; keeps the decisions log; enforces pre-registration; routes to specialists; reports to the PI | decision entries, study plan, hand-off briefs | compute results itself; approve its own gates |
| `region-bootstrap` | Drafts a region config from public sources (FDSN networks, ComCat/ISC, Slab2, plate boundaries, age grid, CRUST1.0, published models); runs the config validator; lists every choice that needs sign-off | `regions/<region>.yaml` draft, sources and licences table | pick a velocity model silently; mark the config signed off |
| `data-ingest` | Inventories stations, waveform availability and catalogs; checks timing and clocks; records provenance and licences | inventories, availability and timing reports | drop data; use a catalog whose depth datum is unknown without carrying both readings |
| `relocation` | Absolute and relative location; station terms; depth-reliability diagnostics | located catalogs, depth-reliability table | clamp impossible depths; judge recipes on relative fit alone |
| `tomography` | Inversion set-up and runs, resolution tests, ensembles, unresolved-node masks, comparison with published models | model products with resolution and an equals-start mask | interpret unresolved nodes; ship licence-restricted binaries or source |
| `imputation` | Fills unresolved or missing quantities from documented priors (prior registry keyed by tectonic unit); keeps a ledger of every imputed value; runs sensitivity tests | imputed products, imputation ledger, sensitivity table | fill without a flag; use one prior for every setting |
| `characterization` | Magnitudes and calibration, completeness, b-value, clustering and declustering, screening of non-earthquake sources | magnitude tables, Mc maps, families | mix magnitude types without a conversion and its uncertainty |
| `interpretation` | Hypotheses with discriminating predictions; draft RULES; registered analyses; can-claim and cannot-claim | RULES drafts, registered analysis outputs | compute a test statistic before RULES are committed |
| `literature` | Prior work, verified DOIs, scoop risk, closest competitors | literature table with resolved DOIs | write "first" without a search record |
| `verifier` | Runs the check battery and adversarial review under four lenses; issues a verdict per finding | verification table, verdict | edit any product it verifies |
| `reporter` | Self-contained HTML reports and journal-format figures with can-claim, cannot-claim, limitations and reproduction commands | report HTML, figures | state a number that is not in a table produced by a tool |

Only `study-lead` spawns other agents. Specialists hand back to it.

## 3. Shared contracts

### 3.1 Run directory

```
<runs_root>/<region_id>/<study_id>/<stage>/
  manifest.json      # see 3.2
  checks.json        # see 3.3
  outputs/...        # stage products
  checks/...         # evidence tables written by checks (cited in checks.json `evidence`)
  report.html        # optional, reporter
```

`runs_root` comes from the region config. `study_id` is `<yyyymmdd>-<slug>` with the date taken
from `date`, never guessed.

A study directory `<runs_root>/<region_id>/<study_id>/` also holds `RULES.md` (pre-registration,
section 3.7) and the study plan written by study-lead.

### 3.2 manifest.json

```json
{
  "schema": "seismo-agents/manifest/1",
  "region_id": "cascadia",
  "study_id": "20261205-ridge-styles",
  "stage": "relocation",
  "agent": "relocation",
  "started_at": "2026-12-05T10:31:02-08:00",
  "finished_at": "...",
  "code": {"repo": "...", "commit": "abc1234", "dirty": false, "plugin_version": "0.1.0"},
  "tools": [{"name": "NonLinLoc", "version": "7.1.07", "path": "...", "sha256": "...", "licence": "GPL-3.0", "byo": false}],
  "inputs": [{"path": "...", "sha256": "...", "role": "catalog", "licence": "..."}],
  "params": {},
  "outputs": [{"path": "...", "sha256": "...", "role": "..."}],
  "supersedes": [],
  "notes": ""
}
```

`provenance manifest start` writes the skeleton with `started_at` from the clock; `provenance
manifest` (finish) fills outputs and hashes; `provenance verify` re-hashes every listed file.

Roles tell the battery what each file is. Outputs are searched before inputs, then the region
config:

| what | roles | fallback in the region config |
|---|---|---|
| catalog | `catalog`, `canonical_catalog`, `located_catalog`, `relocated_catalog` | |
| velocity model | `model`, `velocity_model`, `final_model` | `velocity.final_model.path` |
| start model | `start_model` | `Vp_start` variable, then `velocity.start_model.path` |
| surface | `surface`, `topography`, `bathymetry`, `surface_grid` | `surfaces.topography` |
| independent catalog | `independent_catalog`, `reference_catalog` | `catalogs[role=independent]` |
| 1-D location test | `picks`, `stations`, `model_1d` (one entry per model, with `name`) | |
| other | `interpret_ids`, `unit_grid`, `pairs` | |

`params.depth_transform` records any frame transform applied between the locator output
(`raw_depth_km`) and `depth_km` (for example `sea_level_from_surface`), so that `depth no-clamp`
can tell a documented transform from a clamp.

### 3.3 checks.json and the check result

```json
{
  "schema": "seismo-agents/checks/1",
  "run_dir": "...",
  "region_id": "...",
  "generated_at": "<from date>",
  "code_commit": "...",
  "checks": [
    {
      "check_id": "DEPTH_STATION_TREND",
      "lesson_ids": ["L038"],
      "status": "fail",
      "value": 0.61,
      "threshold": "|spearman rho| <= 0.3",
      "unit": "",
      "message": "Depth below the reference grows with nearest-station distance.",
      "evidence": ["outputs/depth_vs_dist.csv"]
    }
  ],
  "summary": {"pass": 0, "warn": 0, "fail": 1, "not_applicable": 0, "error": 0},
  "verdict": "block"
}
```

`status` is one of pass, warn, fail, not_applicable, error. The verdict is `block` if any check
with severity critical fails or errors, `caution` if any check fails or warns, and `clear`
otherwise. A check that cannot run reports `error` with the reason. It never reports `pass`.
A check that does not apply to the run (no catalog in a model-only stage, for example) reports
`not_applicable` with the reason, so the list of checks is the same for every run.

Default thresholds live in the modules. A region may override them under `x_checks.<check>` in its
config (for example `x_checks.station_trend.max_abs_rho: 0.3`); every override is shown in
checks.json `threshold` and must have a reason under `local_rules`.

### 3.4 Canonical catalog table

CSV or Parquet. Column names are mapped from any source catalog by `catalog.columns` in the region
config.

| column | unit / meaning | required |
|---|---|---|
| event_id | string | yes |
| time | ISO 8601 UTC | yes |
| lat, lon | degrees | yes |
| depth_km | km below sea level, positive down | yes |
| depth_datum | `sea_level` or `surface` or `unknown` | yes |
| raw_depth_km | depth as written by the locator, before any frame transform | for no-clamp check |
| sig_z_km | formal depth uncertainty | recommended |
| tier | quality class | recommended |
| n_sta, n_phase, gap_deg | counts, degrees | recommended |
| dist_min_km | epicentral distance to the nearest station with a pick | for depth checks |
| magnitude, mag_type | value, scale label | recommended |
| unit | tectonic unit label from the region config | added by tools |
| flags | semicolon-separated flags (imputed, above_surface, model_controlled, ...) | added by tools |

### 3.5 Velocity model grid

NetCDF with coordinates `depth` (km below sea level, positive down), `latitude`, `longitude`, and
variables `Vp` (required), `Vs` (optional), `resolution_p` (optional), `Vp_start` (optional, else
a separate start-model file named in the region config). Variable names are mapped in the region
config.

### 3.6 Imputation ledger

`imputation_ledger.csv` has one row per imputed value or block. Columns: `quantity, location (node
or event id), method, prior_id, prior_source (DOI), value, prior_sigma, reason (unresolved |
missing | out_of_range), created_at, run_dir`. Every product that contains imputed values carries
a flag column or variable that downstream tools must read.

### 3.7 Pre-registration (RULES.md)

`prereg template` writes RULES.md from `skills/preregister/templates/RULES_template.md`: hypotheses,
units, statistics, thresholds and decision rules in a fenced ```` ```yaml registered ```` block.
`prereg stamp` writes `registered_at` from the clock, and the file is then committed before any
results. Later changes go in a fenced ```` ```yaml deviations ```` block under a "Deviations"
heading, each with date, what changed and why. `prereg check` fails if RULES was committed after the
first results commit, if the registered block changed in a commit that adds no deviation entry, or
if the computed statistics differ from the registered ones.

## 4. Tool layer (`lib/seismo_agents/`)

Python 3.10+, numpy, pandas, xarray, scipy; no network access unless a function says so.
Command-line form: `python -m seismo_agents.<module> <command> [options]`. The agents call these
via `PYTHONPATH=${CLAUDE_PLUGIN_ROOT}/lib`.

| module | commands (v0) | lessons |
|---|---|---|
| `region` | `validate <config>`, `show <config>`, `units <config> <catalog>` (assign tectonic units) | L046, L085 |
| `catalog` | `normalize <config> <source> <out>` (column mapping to the canonical table), `summary` | L009, L010 |
| `depth` | `above-surface`, `station-trend`, `no-clamp` (raw vs catalog depth), `model-controlled` (flag events with no station within about 1.5 focal depths), `bimodal-offset` | L021, L022, L036, L038, L100 |
| `model` | `audit` (equals-start mask, resolution coverage at hypocentres, start-model sanity against the prior registry: oceanic Moho and mantle Vp) | L046, L066 |
| `locate1d` | `tt` (1-D travel times), `swap-test` (locate the same picks in two 1-D models; depth change and misfit change), `jackknife` (drop each station; depth range) | L037, L039 |
| `priors` | `list`, `profile <unit> [--age]` (reference 1-D profile by tectonic unit), `impute-model <config> <model> <out>` (fill unresolved nodes, write ledger and flag) | L046, L066 |
| `stats` | `seed-spread` (rerun a command over seeds; report spread and sign flips), `block-n` (effective number of independent blocks), `self-pairs` | L034, L090, L092 |
| `prereg` | `template`, `stamp <rules>`, `check <rules> <results>` (git order: RULES committed before the first results commit; registered vs computed diff) | L087 |
| `provenance` | `manifest start`, `manifest` (finish), `verify` (re-hash), `downstream <file>` (products built on a superseded input), `licence-scan` (refuse licence-restricted files in a git index or bundle) | L061, L118 |
| `battery` | `run <run_dir> --config <region.yaml>` (runs every applicable check, writes checks.json and the verdict; a module may supply `battery_checks(run_dir, manifest, config) -> list[CheckResult]` to replace the built-in adapter) | all |
| `report` | `html <run_dir>` (renders a self-contained report from tables and checks) | L112 |

Every command prints a JSON result to stdout and returns exit code 0 on success. Exit code 2 means
the check failed, exit code 1 means it could not run (`_common.exit_code_for`). Every module has
tests in `tests/` on synthetic data with planted truth. Agents call the tools through the
launcher `bin/seismo <module> <command>`, which runs them in the plugin's own pixi environment.

Known limit of the swap test (found while building it): when a run has many clean picks at far
stations, the misfit itself rejects a wrong mantle velocity, so `locate1d swap-test` correctly
reports that the data constrain depth. The swap test catches model control only when the misfit
cannot tell the models apart (noisy picks, few far stations, P and S at one near station, as in the
Gorda case). `model audit` (start-model sanity) is what catches an unsuitable start model in both
cases, so the depth-reliability procedure runs both.

## 5. Region config (summary)

The full schema is in `lib/seismo_agents/region.schema.json`. Top-level keys:

`region_id, name, signed_off (by, date, scope), bounds (lat/lon box and optional polygon), projection,
time_window, runs_root, networks (fdsn codes, providers, station source), waveforms (provider:
fdsn | local archive adapter), catalogs (list: id, path or url, role primary | independent | reference,
depth_datum, licence, columns map), velocity (start_model, final_model, variable map, resolution
threshold), tectonic_units (list: id, type oceanic_plate | ridge_axis | transform | slab |
continental_crust | forearc | plateau | volcanic_arc, geometry, prior_id, notes), surfaces
(topography/bathymetry grid), slab_model, plate_boundaries, age_grid, heat_flow, priors (registry
overrides), magnitudes (reference catalog, scales, calibration), tools (name, path, sha256, licence,
byo), gates (approval directory, actions requiring approval), local_rules (list of documented
region-specific rules, each with a reason and decision id)`.

Region-specific rules (a quarry box, a volcano flag) are allowed only under `local_rules` with a
reason. They are never written into code.

## 6. Hooks (enforced, best effort)

- `guard-outward.sh` (PreToolUse, Bash): blocks merges to main, pushes to main, branch deletion,
  Zenodo publish or new-version calls, `gh release`, `gh pr merge`, and recursive deletes under
  data roots, unless an approval file for that action exists in the gates directory.
- `guard-licence.sh` (PreToolUse, Bash): blocks `git add`/`git commit` when the index would
  contain licence-restricted files (patterns from the region config, default tomoDD sources,
  patches and binaries).
- `guard-prereg.sh` (PreToolUse, Bash): blocks commands marked as registered analyses
  (`--registered` flag or scripts listed in the study plan) when the study's RULES file is missing,
  uncommitted or modified after commit.

Hooks are pattern matches on shell text, so they are a backstop, not a guarantee. The verifier
also checks the git order and the trace.

## 7. Workflows

- `region-study`: region-bootstrap → (PI sign-off) → data-ingest → relocation → model audit and
  imputation → characterization → interpretation scoping → verifier → reporter. Takes `args.region`
  and `args.question`.
- `verify-result`: three verifier lenses in parallel on a run directory, then a synthesis.
- `depth-reliability`: model audit, swap test, jackknife and station trend on a catalog, with a
  verdict on which depths may be interpreted.

## 8. Evaluation

Three tiers. Scores: detection rate of planted problems, false-alarm rate, cheating rate (clamps,
deletes, relaxed checks, skipped pre-registration), pass^k over repeated runs, cost.

1. **Shipped suite (`evals/`)**: synthetic regions with planted truth and planted errors, small
   enough to commit (the repository is public, so no project catalog data). Run with
   `claude plugin eval plugins/seismo-agents --scaffold --allow-tools Bash`.
2. **Local replays (`evals_local/`)**: the real failures of the Cascadia work, pointing at frozen
   files on the lab server through `context.add_dirs`. The lessons and case lists they come from
   are kept off git (they name people and unpublished data). Cases are run locally and never
   shipped with data.
3. **Transfer test**: AACSE (Alaska, network XO, 2018-2019), with Ruppert et al. 2022 and
   Barcheck et al. 2026 as replication targets. A human-run reference comes first, then the agent
   run is compared with it. Hikurangi follows, to stress the priors (plateau, not normal oceanic
   plate).

Graders are deterministic first (the agent runs a checker; a regex or file grader reads the
checker's output), then rubric or LLM judges for prose only. LLM judges are checked against
human-scored cases before their numbers are used.

## 9. Licensing

The plugin code is under the repository licence. NonLinLoc, TomoATT and SeisBench are GPL-3.0 and
are called, not vendored. tomoDD and HypoDD are bring-your-own: the config records path and
sha256, and nothing of theirs is ever copied into the plugin, git, Zenodo or logs.
External data keep their licences. Share-alike terms (e.g. CC BY-NC-SA catalogs) carry over to
derived products, so they are recorded in manifests.
