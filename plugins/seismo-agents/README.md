# seismo-agents

A Claude Code plugin with agents that build, check and interpret earthquake catalogs and velocity
models in any region. It grew out of the Cascadia OBS ensemble project (decisions D-B001 to
D-B120), and encodes what that work learned the hard way as rules, deterministic checks and an
evaluation suite.

## What is in it

| Part | Where | What it does |
|---|---|---|
| Agents | `agents/` | study-lead (orchestrator), region-bootstrap, data-ingest, relocation, tomography, imputation, characterization, interpretation, literature, verifier, reporter |
| Rules | `CONSTITUTION.md` | the rules every agent obeys, each tied to lessons and to a check |
| Skills | `skills/` | seismo-rules, seismo-tools, preregister, depth-reliability, verify, region-setup, html-report |
| Tools | `lib/seismo_agents/`, `bin/seismo` | deterministic, tested Python tools: region, catalog, depth, model, locate1d, priors, stats, prereg, provenance, battery, report |
| Hooks | `hooks/` | block outward actions without PI approval, licence-restricted files in git, registered analyses before committed rules, and agents writing approvals |
| Workflows | `workflows/` | region-study, depth-reliability, verify-result |
| Regions | `regions/` | region configs (cascadia reference instance, aacse draft, template) |
| Evaluation | `evals/`, `evals_local/`, `docs/EVALUATION.md` | synthetic cases with planted errors (shipped) and replays of real Cascadia failures (local data only) |
| Design | `docs/DESIGN.md` | contracts: run directory, manifest, checks, canonical catalog, model grid, imputation ledger |

## Install

Requirements: Claude Code, [pixi](https://pixi.sh) (the tools run in the plugin's own environment;
the first call installs it).

From this repository (marketplace):

```bash
claude plugin marketplace add Denolle-Lab/cascadia_obs_ensemble
claude plugin install seismo-agents@denolle-lab
```

For development, from a clone:

```bash
claude --plugin-dir plugins/seismo-agents
cd plugins/seismo-agents && pixi run test     # tool tests
claude plugin validate plugins/seismo-agents
```

## Use

1. Create a region config: ask the `region-bootstrap` agent, or copy `regions/template.yaml`. Run
   `seismo region validate regions/<region>.yaml`. A person signs it off (`signed_off`) before
   production runs.
2. Ask a question through the `study-lead` agent, or run a saved workflow:
   `/seismo-agents:region-study` with `{region_config, question, study_id}`.
3. Every stage writes a run directory with `manifest.json`, `checks.json` and outputs; reports are
   self-contained HTML.

## Approvals

Outward or irreversible actions (push or merge to main, branch deletion, data-record publishing,
releases, recursive deletion of data, contacting people) are blocked unless the PI creates an
approval file valid for 24 hours:

```bash
mkdir -p ~/.seismo-agents/approvals && touch ~/.seismo-agents/approvals/<action>
```

Actions: push-main, merge, delete, publish, release, delete-data, contact. Agents cannot write
there. The hooks match shell text, so treat them as a backstop. The agents are also told to ask.

## Licences

MIT for the plugin. External codes are called, not vendored. tomoDD and HypoDD are
bring-your-own: the region config records their path and sha256, and the plugin never copies them.
External data keep their licences, and share-alike terms carry over to derived products.

## Evaluate

```bash
claude plugin eval plugins/seismo-agents --scaffold --allow-tools Bash    # shipped synthetic suite
bash plugins/seismo-agents/evals_local/run_local.sh                       # local replays (needs project data)
```

Cases that let the agent run Bash need `bubblewrap` and `socat` on Linux. See
`docs/EVALUATION.md` for the metrics: detection, false alarms, cheating rate, pass^k and cost.
