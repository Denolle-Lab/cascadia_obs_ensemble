---
name: seismo-tools
description: Reference for the seismo-agents deterministic tools (the `seismo` command): region, catalog, depth, model, locate1d, priors, stats, prereg, provenance, battery, report, kb, and the skill tools ledger, validate, litpriors, forward and interpret. Use whenever a seismo-agent needs a number, a check or a product.
user-invocable: false
---
# The `seismo` tools

Run tools as `seismo <module> <command> [options]` (the plugin puts `seismo` on PATH; it runs
inside the plugin's pixi environment). Without pixi: `PYTHONPATH=${CLAUDE_SKILL_DIR}/../../lib
python -m seismo_agents.<module> <command>`. Use `seismo <module> --help` for options.

Every command prints one JSON object. Exit code 0: ran and passed or produced output; 2: ran and
the check failed; 1: could not run. A failed check is a finding to report, not something to work
around.

## Library modules (`lib/seismo_agents/`)

| module | commands | purpose |
|---|---|---|
| region | validate, show, units | region config checks; assign tectonic units to events |
| catalog | normalize, summary | map any catalog to the canonical table; summaries |
| depth | above-surface, station-trend, no-clamp, model-controlled, bimodal-offset | depth reliability and integrity |
| model | audit | equals-start and unresolved nodes; start-model Moho and mantle by tectonic setting (not the slow top: use `validate model-columns` and `litpriors columns`) |
| locate1d | tt, swap-test, jackknife | 1-D travel times; depth sensitivity to the model and to stations |
| priors | list, profile, impute-model | generic reference profiles by tectonic unit; flagged imputation with a ledger |
| stats | seed-spread, block-n, self-pairs | Monte Carlo stability, effective sample size, pair integrity |
| prereg | template, stamp, check | pre-registration file; git order and registered-vs-computed check |
| provenance | manifest, verify, downstream, licence-scan | manifests with hashes; dependants of a superseded input; licence guard |
| battery | run | every applicable library check on a run directory -> checks.json and a verdict |
| report | html | self-contained HTML report from a run directory |
| kb | build, search, info, eval | local embedding + BM25 index of a project's record (skill `project-memory`); runs in the `kb` pixi environment |

## Skill tools (v1; code in `skills/<skill>/scripts/`, same launcher)

| `seismo` name | skill | commands | purpose |
|---|---|---|---|
| ledger | experiment-ledger | search, show, check, record, loops, validate | past experiments and anti-patterns; plan check (go, revise, stop); loop scan |
| validate | catalog-validate | physical-deep, floor-share, ttgrid-scan, model-sanity, model-columns, fwdcheck, origin, stability, sp-depth, scorecard, collect, selftest | acceptance gates B1-B8 and model gates M1-M7 |
| litpriors | literature-priors | validate, debt, columns, catalog, score | priors table checks; model and catalog metrics against published numbers; STOP, WAIT, EXPLAIN or PASS |
| forward | method-selection | stress-model, geometry, reference, compare | forward-code check against exact 1D times or an independent code |
| interpret | catalog-interpret | claims-check, claims-downgrade, lint, thermal-point, thermal-d90, depth-sensitivity | claim tags per input and version; thermal conversion; depth-bias propagation; quantifier lint |

Check ids written by the skill tools (for `checks.json` readers): `validate` writes
PHYS_DEEP_D90, PHYS_DEEP_LIMIT, PHYS_FLOOR_SHARE, TTGRID_NEGATIVE, MODEL_VPVS_BOUNDS,
MODEL_SHALLOW_FAST, MODEL_CODE_BOUND, MODEL_COLUMNS, FWD_TIMES, ORIGIN_TIME,
DEPTH_START_DEPENDENCE, DEPTH_JACKKNIFE, SP_DEPTH, SCORE_ABSOLUTE, SCORE_CHAIN, SCORE_BASELINE,
SCORE_COVERAGE and ACCEPTANCE; `forward compare` writes `forward_check.json`; `litpriors score
--checks-json` writes a checks file (the skill names it `checks/literature_checks.json`). `seismo battery run` does not read these files yet;
`seismo validate collect <run>/checks` reads every JSON file under `checks/`, sub-folders included
(`checks/forward/forward_check.json`), and merges them with the battery's checks.json. It maps
FORWARD_* to gate B2, LITPRIOR_MP-* to M1, LITPRIOR_P-PHYS* to B1 and other LITPRIOR_* to B5.

Contracts (run directory, manifest.json, checks.json, canonical catalog, model grid, imputation
ledger, project experiment ledger, plan card) are in `${CLAUDE_SKILL_DIR}/../../docs/DESIGN.md`
section 3. Write every stage into `<runs_root>/<region_id>/<study_id>/<stage>/`, with `study_id`
dated from `date`.
