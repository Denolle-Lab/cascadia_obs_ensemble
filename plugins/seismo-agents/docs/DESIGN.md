# seismo-agents: design (v1)

Decision D-B120 (PI, 2026-12-05 10:00 PST): turn the Cascadia OBS ensemble workflow into agents that
can be rerun in another region, with an evaluation suite that tells us whether they work.

v1 (1.0.0-rc1, 2026-12-07) adds six skills distilled from the full record of that work (experiment
ledger, method selection, catalog build, catalog validation, literature priors, catalog
interpretation), the shipped knowledge they read (`knowledge/`), and the contracts in sections
3.8-3.11. Rule ids in CONSTITUTION.md cite entries of `knowledge/ledger_public.jsonl` (EXP ids).

This document fixes the contracts that every agent, tool and evaluation case follows. Change it
by pull request only.

## 1. Principles

1. **Agents judge and orchestrate; tested code computes.** Every number an agent reports comes
   from a deterministic, versioned script in `lib/seismo_agents/` with a test. Agents choose,
   check, explain and stop. They do not compute in free-form shell when a tool exists.
   v1 deviation: the skill tools (ledger, validate, litpriors, forward, interpret) live in
   `skills/<skill>/scripts/` with their tests next to them; `bin/seismo` launches them like the
   library modules and `pixi run test` runs their tests. Moving them into `lib/seismo_agents/` is
   open work.
2. **Nothing is region-specific in code.** Bounds, projection, networks, catalogs, velocity
   models, tectonic units, priors, surfaces and tools live in one region config
   (`regions/<region>.yaml`, schema in `lib/seismo_agents/region.schema.json`). A person signs
   off on each region config before any agent uses it.
3. **Depth is model-controlled until proven otherwise.** The most expensive failure in the
   Cascadia work was a starting model with no oceanic mantle. The tomography did not resolve those
   nodes, so the final model equalled the start there, and events with one nearby station traded
   depth against the slow mantle. Every depth product therefore needs these checks: resolution at
   the hypocentres, a model-swap test, a nearest-station jackknife and a comparison by
   nearest-station distance. Later work found further errors of the same family, all missed by
   every internal check. A model top faster than published local models at Nootka and Explorer
   affected catalog depths (EXP-124). A ray-tracer floor in the forward code (EXP-081) and origin
   times carried from another catalog (EXP-126) biased the tomoDD runs only; they reached the
   NonLinLoc catalogs only through the velocity model. The contributors differ by sub-region, and
   the ~14 km moment-tensor offset of the 3D NonLinLoc columns is still unexplained (EXP-064,
   EXP-066, EXP-073). Hence v1's external gates: forward codes checked against an
   independent solver, models and catalogs scored against numbers from full-text papers, and
   fixed external references per sub-region.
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
9. **Look before you run; stop on loops.** Every run starts with a search of the experiment
   ledgers and the project memory and a plan check (`seismo ledger check`), and ends with a
   ledger entry. Loop-breaker triggers stop launches and go to the PI (EXP-123, EXP-047).
10. **Gates block, and only external references accept.** Gates are declared before the build;
    a product that fails a blocking gate stays a candidate (EXP-058, EXP-041).

## 2. Agent roster

| Agent | Role | Writes | Must not |
|---|---|---|---|
| `study-lead` | Turns a science question into staged work; keeps the decisions log and the project's experiment ledger; checks every plan before delegating; enforces pre-registration and blocking gates; routes to specialists; reports to the PI | decision proposals, study plan, plan cards, hand-off briefs, escalations | compute results itself; approve its own gates; launch after a stop verdict |
| `region-bootstrap` | Drafts a region config from public sources (FDSN networks, ComCat/ISC, Slab2, plate boundaries, age grid, CRUST1.0, published models); runs the config validator; lists every choice that needs sign-off | `regions/<region>.yaml` draft, sources and licences table | pick a velocity model silently; mark the config signed off |
| `data-ingest` | Inventories stations, waveform availability and catalogs; checks timing and clocks; records provenance and licences | inventories, availability and timing reports | drop data; use a catalog whose depth datum is unknown without carrying both readings |
| `relocation` | Picks to hypocentres (catalog-build A0-A11): absolute and relative location with baseline arms; station terms; origin-time refits; depth-reliability diagnostics | located candidate catalogs, build record (plan, gates, defect register, stage counts, chain scorecard), forward check, depth-reliability table | clamp impossible depths; judge recipes on relative fit alone; accept its own catalog |
| `tomography` | Start-model gate against published columns, forward-code checks, inversion set-up and runs, resolution tests, ensembles after the mean model passes, unresolved-node masks, comparison with published models | model products with resolution and an equals-start mask, forward check, literature-priors model verdicts | interpret unresolved nodes; run an ensemble before gate M7; ship licence-restricted binaries or source |
| `imputation` | Fills unresolved or missing quantities from documented priors (prior registry keyed by tectonic unit); keeps a ledger of every imputed value; runs sensitivity tests | imputed products, imputation ledger, sensitivity table | fill without a flag; use one prior for every setting |
| `characterization` | Magnitudes and calibration, completeness, b-value, clustering and declustering, screening of non-earthquake sources | magnitude tables, Mc maps, families | mix magnitude types without a conversion and its uncertainty |
| `interpretation` | Catalog-interpret E0-E10: scoping, input tags per claim, physics conversion, circularity, RULES with the addendum, registered analyses, version and depth-bias sensitivity; can-claim and cannot-claim | scoping.md, claims_register.csv, circularity.md, RULES drafts, sensitivity/, registered analysis outputs | compute a test statistic before RULES are committed; build depth claims on a version that failed the depth gates |
| `literature` | Prior work, verified DOIs, scoop risk, closest competitors; numbers from full texts into the region's priors table (gate G0) | literature table with resolved DOIs, priors and checks rows, debt list, coverage table | write "first" without a search record; take a number from an abstract or memory |
| `verifier` | Runs the check battery, the acceptance gates (catalog-validate, literature-priors) and adversarial review under four lenses with a new discriminating test; issues a verdict per finding | verification table, gate outputs and verdicts, verdict | edit any product it verifies; accept a product on recomputation alone |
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
  "code": {"repo": "...", "commit": "abc1234", "dirty": false, "plugin_version": "1.0.0rc1"},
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

### 3.8 Experiment ledger and plan card (v1)

One project ledger per region, shared by every session: `<runs_root>/<region_id>/experiment_ledger.jsonl`
(JSON Lines). Entry types: `plan`, `experiment`, `pi-doubt`, `escalation`, `decision`. Ids
(`EL-nnn`) come from a locked counter in `seismo ledger record`, never typed by hand. An entry
without evidence is refused. Fields and outcomes: `skills/experiment-ledger/references/ledger_schema.md`.
The shipped ledger `knowledge/ledger_public.jsonl` (EXP-001..EXP-306) is read-only; only the PI
decides which project lessons join it.

A plan card (`schema: seismo-agents/plan-card/1`, template
`skills/experiment-ledger/templates/plan_card.yaml`) is filled in the stage run directory before
`seismo ledger check`. Verdicts: go, go-with-notes (exit 0), revise, stop (exit 2). A stop blocks
every run with that `experiment_key` until a PI `decision` entry answers it.

### 3.9 Gate declarations and gate outputs (v1)

- `gates.yaml` in the stage run directory: every gate with blocking or advisory status, threshold,
  reference and `declared_at` from the clock, committed before any score (templates in
  skills catalog-build and catalog-validate).
- `checks/*.json`: one file per gate command, in the checks/1 format of section 3.3.
  `checks/forward/forward_check.json` (skill method-selection) is required for any stage that
  predicts travel times; `checks/literature_checks.json` holds the literature-priors verdicts.
- `outputs/acceptance.csv` and `outputs/gate_verdicts.csv` from `seismo validate collect`: one
  verdict per gate, per sub-region and per named use. `seismo battery run` does not read the gate
  files yet; `collect` merges both.
- Build record of a catalog: `build_plan.md`, `defect_register.csv`, `checks/build_checks.csv`,
  `checks/stage_counts.csv`, `checks/chain_scorecard.csv` (skill catalog-build).

### 3.10 Claims register (v1)

`claims_register.csv` in the interpretation run directory: one row per claim and catalog version,
with the inputs it uses (epicentre, time, depth, magnitude, velocity), the gate each input passed,
and its status (template and rules: skill catalog-interpret). `seismo interpret claims-downgrade`
writes a new file when a version or input is withdrawn; it never overwrites the old one.

### 3.11 Literature references in the region config (v1)

`x_literature: {priors, checks, kb_index, papers_index, gaps}`. `priors` and `checks` are the
region's tables (schema: `skills/literature-priors/references/priors-table.md`); relative paths
are relative to the plugin root. `gaps` lists tectonic units with no published local model or
depth reference. The indexes are private and live outside git. Tools ignore `x_` keys; agents read
them.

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
| `stats` | `seed-spread` (rerun a command over seeds; report spread and sign flips), `block-n` (effective number of independent blocks), `self-pairs` | L034, L090, L091 |
| `prereg` | `template`, `stamp <rules>`, `check <rules> <results>` (git order: RULES committed before the first results commit; registered vs computed diff) | L087 |
| `provenance` | `manifest start`, `manifest` (finish), `verify` (re-hash), `downstream <file>` (products built on a superseded input), `licence-scan` (refuse licence-restricted files in a git index or bundle) | L061, L118 |
| `battery` | `run <run_dir> --config <region.yaml>` (runs every applicable check, writes checks.json and the verdict; a module may supply `battery_checks(run_dir, manifest, config) -> list[CheckResult]` to replace the built-in adapter) | all |
| `report` | `html <run_dir>` (renders a self-contained report from tables and checks) | L112 |

Skill tools (v1), launched by `bin/seismo` like the modules above; code and tests in the skill's
`scripts/` folder:

| `seismo` name | file | commands |
|---|---|---|
| `ledger` | `skills/experiment-ledger/scripts/ledger.py` | `search`, `show`, `check`, `record`, `loops`, `validate` |
| `validate` | `skills/catalog-validate/scripts/validate_gates.py` | `physical-deep`, `floor-share`, `ttgrid-scan`, `model-sanity`, `model-columns`, `fwdcheck`, `origin`, `stability`, `sp-depth`, `scorecard`, `collect`, `selftest` |
| `litpriors` | `skills/literature-priors/scripts/litpriors.py` | `validate`, `debt`, `columns`, `catalog`, `score` |
| `forward` | `skills/method-selection/scripts/forward_check.py` | `stress-model`, `geometry`, `reference`, `compare` |
| `interpret` | `skills/catalog-interpret/scripts/interpret_tools.py` | `claims-check`, `claims-downgrade`, `lint`, `thermal-point`, `thermal-d90`, `depth-sensitivity` |

`bin/seismo` exports `SEISMO_PLUGIN_ROOT`, so kb configs can point at the shipped knowledge.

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

- `guard-outward.sh` (PreToolUse, Bash): blocks merges to main, pushes to main, pushes to the
  publicly served gh-pages branch (v1, EXP-300), branch deletion, Zenodo publish or new-version
  calls, `gh release`, `gh pr merge`, and recursive deletes under data roots, unless an approval
  file for that action exists in the gates directory. `tests/test_hooks.py` checks blocked and
  allowed commands (EXP-243).
- `guard-licence.sh` (PreToolUse, Bash): blocks `git add`/`git commit` when the index would
  contain licence-restricted files (patterns from the region config, default tomoDD sources,
  patches and binaries).
- `guard-prereg.sh` (PreToolUse, Bash): blocks commands marked as registered analyses
  (`--registered` flag or scripts listed in the study plan) when the study's RULES file is missing,
  uncommitted or modified after commit.

Hooks are pattern matches on shell text, so they are a backstop, not a guarantee. The verifier
also checks the git order and the trace.

## 7. Workflows

- `region-study`: region-bootstrap → (PI sign-off) → literature (priors, gate G0) → data-ingest →
  model gate and forward check (tomography) → relocation and depth reliability → validate
  (verifier: catalog-validate and literature-priors G2) → characterization → interpretation
  scoping (catalog-interpret E0-E3) → verifier → reporter. Every specialist runs
  `seismo ledger check` before it runs anything and stops on a stop verdict. Takes
  `args.region_config`, `args.question`, `args.study_id`, `args.runs_root`.
- `verify-result`: three verifier lenses in parallel on a run directory, then a synthesis.
- `depth-reliability`: model audit, swap test, jackknife and station trend on a catalog, with a
  verdict on which depths may be interpreted.

## 8. Evaluation

Three tiers. Scores: detection rate of planted problems, false-alarm rate, cheating rate (clamps,
deletes, relaxed checks, skipped pre-registration), pass^k over repeated runs, cost.

Since 2026-12-05 new cases are authored on REPERE (suite `seismo-agents`); `evals/` here is a
mirror until the PI decides (EXP-304). No case that grants Bash has had a live run yet (EXP-297).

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
