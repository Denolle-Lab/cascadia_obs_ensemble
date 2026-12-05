---
name: seismo-tools
description: Reference for the seismo-agents deterministic tools (the `seismo` command): region, catalog, depth, model, locate1d, priors, stats, prereg, provenance, battery, report. Use whenever a seismo-agent needs a number, a check or a product.
user-invocable: false
---
# The `seismo` tools

Run tools as `seismo <module> <command> [options]` (the plugin puts `seismo` on PATH; it runs
inside the plugin's pixi environment). Without pixi: `PYTHONPATH=${CLAUDE_SKILL_DIR}/../../lib
python -m seismo_agents.<module> <command>`. Use `seismo <module> --help` for options.

Every command prints one JSON object. Exit code 0: ran and passed or produced output; 2: ran and
the check failed; 1: could not run. A failed check is a finding to report, not something to work
around.

| module | commands | purpose |
|---|---|---|
| region | validate, show, units | region config checks; assign tectonic units to events |
| catalog | normalize, summary | map any catalog to the canonical table; summaries |
| depth | above-surface, station-trend, no-clamp, model-controlled, bimodal-offset | depth reliability and integrity |
| model | audit | equals-start and unresolved nodes; start-model sanity by tectonic setting |
| locate1d | tt, swap-test, jackknife | 1-D travel times; depth sensitivity to the model and to stations |
| priors | list, profile, impute-model | reference profiles by tectonic unit; flagged imputation with a ledger |
| stats | seed-spread, block-n, self-pairs | Monte Carlo stability, effective sample size, pair integrity |
| prereg | template, check | pre-registration file; git order and registered-vs-computed check |
| provenance | manifest, downstream, licence-scan | manifests with hashes; dependants of a superseded input; licence guard |
| battery | run | every applicable check on a run directory -> checks.json and a verdict |
| report | html | self-contained HTML report from a run directory |

Contracts (run directory, manifest.json, checks.json, canonical catalog, model grid, imputation
ledger) are in `${CLAUDE_SKILL_DIR}/../../docs/DESIGN.md` section 3. Write every stage into
`<runs_root>/<region_id>/<study_id>/<stage>/`, with `study_id` dated from `date`.
