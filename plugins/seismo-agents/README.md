# seismo-agents

A Claude Code plugin with agents that build, check and interpret earthquake catalogs and velocity
models in any region. It grew out of the Cascadia OBS ensemble project (decisions D-B001 to
D-B163), and encodes what that work learned the hard way as rules, deterministic checks, decision
procedures, a ledger of past experiments and an evaluation suite.

Version 1.0.0-rc1 (branch `agents/plugin-v1`). v0 (D-B120) is commit e1eabce5.

## What is in it

| Part | Where | What it does |
|---|---|---|
| Agents | `agents/` | study-lead (orchestrator), region-bootstrap, data-ingest, relocation, tomography, imputation, characterization, interpretation, literature, verifier, reporter |
| Rules | `CONSTITUTION.md` | the rules every agent obeys, each tied to ledger entries (EXP ids) and to a check, hook or skill |
| Skills | `skills/` | v0: seismo-rules, seismo-tools, preregister, depth-reliability, verify, region-setup, html-report, project-memory. v1: experiment-ledger, method-selection, catalog-build, catalog-validate, literature-priors, catalog-interpret |
| Knowledge | `knowledge/` | `ledger_public.jsonl` (306 past experiments, EXP-001..EXP-306, public-safe), `anti_patterns.md` (AP-01..AP-19), `methods_matrix.md` (129 method verdicts on 14 problems), `literature-priors/` (Cascadia priors and checks tables from full-text papers) |
| Tools | `lib/seismo_agents/`, `skills/*/scripts/`, `bin/seismo` | deterministic, tested Python tools: region, catalog, depth, model, locate1d, priors, stats, prereg, provenance, battery, report, kb; skill tools ledger, validate, litpriors, forward, interpret |
| Hooks | `hooks/` | block outward actions without PI approval (pushes to public pages included), licence-restricted files in git, registered analyses before committed rules, and agents writing approvals |
| Workflows | `workflows/` | region-study, depth-reliability, verify-result |
| Regions | `regions/` | region configs (cascadia reference instance, aacse draft, template) |
| Evaluation | `evals/`, `evals_local/`, `docs/EVALUATION.md` | synthetic cases with planted errors and replays of real Cascadia failures; new cases are authored on REPERE |
| Design | `docs/DESIGN.md` | contracts: run directory, manifest, checks, canonical catalog, model grid, imputation ledger, experiment ledger, plan card, gate declarations |

## What v1 adds

v0 encoded the rules that had a ready check on 12-05. Production sessions did not load it, and
the failures that followed were of kinds it had no rule or tool for: forward-code errors, a fast
model top, origin times carried from another catalog, catalogs never checked against published
numbers, and experiments rerun with nothing new (EXP-268, EXP-296, EXP-124, EXP-305, EXP-123).
v1 adds:

- **experiment-ledger**: before any run, search 306 past experiments and the project's own
  ledger, match the plan against 19 anti-patterns and the loop-breaker triggers, and get go,
  revise or stop; record every run and every PI doubt (`seismo ledger`).
- **method-selection**: choose methods from the suitability matrix, read the code before the
  paper, and check every forward code against an exact solution and an independent code
  (`seismo forward`).
- **catalog-build**: picks to final hypocentres in steps A0-A11, with stage counts, baseline arms,
  a chain scorecard and stop rules. It builds candidates only.
- **catalog-validate**: acceptance gates for catalogs (B0-B8) and models (M1-M8): two-sided
  physical bounds, forward checks, origin-time and start tests, independent references per
  sub-region, the chain-step audit (`seismo validate`).
- **literature-priors**: numbers from full-text papers as gates on models and catalogs, with a
  STOP verdict that blocks (`seismo litpriors`).
- **catalog-interpret**: interpretation without being fooled by the catalog: input tags per claim,
  physics conversion, circularity, preregistration addendum, depth-bias and catalog-version
  sensitivity (`seismo interpret`).
- A rewritten constitution: 9 v0 rules amended where the ledger shows they failed, 20 new rules,
  every citation to a public ledger entry, and a map from v0 lesson ids to ledger entries.
- Agents that load these skills at the right steps; a region-study workflow with literature,
  model-gate and validate stages; a hook that treats a push to gh-pages as publishing; tests that
  every cited EXP and AP id exists.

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
cd plugins/seismo-agents && pixi run test     # tool tests (lib and skill scripts)
claude plugin validate plugins/seismo-agents
```

## Site config

Region files and the local replays name products under a few roots (`${SEISMO_DATA_ROOT}`,
`${SEISMO_RUNS_ROOT}`, ...). Each user says where this machine keeps them in one file outside every
git repository: `$SEISMO_SITE_CONFIG`, else `${XDG_CONFIG_HOME:-~/.config}/seismo-agents/site.env`.
The plugin holds no machine path and never falls back to one: a key that a path needs and that is
set nowhere stops the tool with a message naming the key and the file.

```bash
seismo site init                              # copies site.env.example (placeholders) to the site path
$EDITOR ~/.config/seismo-agents/site.env      # replace every /path/to/... with this machine's folders
seismo site check regions/<region>.yaml       # keys the region needs: unset, placeholders, missing paths
seismo site show                              # every key, its value and where it came from
```

Keys: `SEISMO_DATA_ROOT` (data products), `SEISMO_PROJECT_DATA` (untracked data of the project's
work tree), `SEISMO_RUNS_ROOT` (run folders and project ledgers), `SEISMO_KB_DIR` (project knowledge
base), `SEISMO_APPROVALS_DIR` (default `~/.seismo-agents/approvals`), `SEISMO_PROTECTED_ROOTS`
(extra folders, `:`-separated, where recursive deletion needs approval), `SEISMO_NLL_BIN` and
`SEISMO_TOMODD_BIN` (bring-your-own tools), and for the local replays `SEISMO_EVAL_STAGING`,
`SEISMO_STAGE_PYTHON`, `SEISMO_STAGE_LD_LIBRARY_PATH`; `SEISMO_LEAK_PATTERNS` names private leak
patterns for the privacy tests. The environment overrides any key. The file is parsed, never run
(lines `KEY="value"`; `$HOME`, `~` and other keys may be used; `$(` and backticks are rejected), and the
hooks read it with the same rules (`lib/seismo_agents/site.sh`). An empty key counts as unset where a
path uses it. Keep it out of git: `site.env`, `site.env.*`, `.env` and `*.local.env|yaml|yml` are
ignored, and `seismo site init` and `seismo site check` warn when the file sits inside a work tree.
The site file sets the approvals folder and the protected roots, so the hooks keep agents from
rewriting it (approval action `site-config`); while it is malformed they block every guarded action
and name the file and line to fix.

## Use

1. Create a region config: ask the `region-bootstrap` agent, or copy `regions/template.yaml`. Run
   `seismo region validate regions/<region>.yaml`. A person signs it off (`signed_off`) before
   production runs. Point `x_literature` to the region's priors and checks tables.
2. Start a session with study-lead as the main agent, so it can launch the specialists (a subagent
   cannot launch other subagents):
   ```bash
   claude --plugin-dir /path/to/plugins/seismo-agents --agent seismo-agents:study-lead
   ```
   Or run a saved workflow: `/seismo-agents:region-study` with `{region_config, question, runs_root,
   study_id}` (runs_root must exist). A SessionStart hook reminds every session to check plans with
   `seismo ledger check` and to record PI doubts. Merging this plugin into a main branch stays the
   PI's decision.
3. Before any run, agents check their plan against the experiment ledgers
   (`seismo ledger check`); a stop verdict goes to the PI.
4. Every stage writes a run directory with `manifest.json`, `checks.json` and outputs; reports are
   self-contained HTML. Products stay candidates until catalog-validate and literature-priors pass.

## Project memory (knowledge base)

`seismo kb` stores the embeddings of a project's record on the local machine, so agents can check
what was already tried before repeating it. It indexes decision logs, status notes, reports,
messages, agent results, the experiment ledgers and, in a separate index, full-text papers:

```bash
seismo kb build --config kb.yaml                 # template: skills/project-memory/templates/kb.yaml
seismo kb search "why are the offshore events too deep" --index index -k 8
seismo kb search "D-B122" --index index --filter type=decision-log
seismo kb search "Nootka Moho depth" --index index --filter privacy!=private-unpublished
seismo kb eval --index index --queries queries.yaml -k 5
seismo ledger search "ensemble before validation" --ledger <runs_root>/<region>/experiment_ledger.jsonl
```

The template already lists the plugin's shipped knowledge (lessons ledger, anti-patterns, methods
matrix) and the project's experiment ledger. Chunks follow headings (markdown, HTML, LaTeX),
records (JSON Lines), pages (PDF) or paragraphs. Embeddings come from a small open model on CPU
(fastembed, default BAAI/bge-small-en-v1.5; weights downloaded once from the public model hub,
then `HF_HUB_OFFLINE=1`); search fuses cosine similarity with BM25, so exact ids match. Vectors and
metadata are stored as npy and parquet; no server, and nothing is sent to an outside service.
Rebuilds re-embed only changed files. Each chunk carries a privacy label (`public`, `internal`,
`private-unpublished`, `copyrighted-private`); the index refuses to live inside a git work tree
unless every label is `public`. A project's index and its config stay outside git, on the lab's
own disk. These tools use their own pixi environment (`kb`): `pixi run -e kb test-kb`.

## Approvals

Outward or irreversible actions (push or merge to main, branch deletion, data-record publishing,
releases, recursive deletion of data, contacting people) are blocked unless the PI creates an
approval file valid for 24 hours:

```bash
mkdir -p ~/.seismo-agents/approvals && touch ~/.seismo-agents/approvals/<action>
```

The folder is `SEISMO_APPROVALS_DIR` when the site config sets it, else `~/.seismo-agents/approvals`.
Actions: push-main, merge, delete, publish (data records, DOIs and pushes to gh-pages), release,
delete-data (recursive deletion under the configured data roots and `SEISMO_PROTECTED_ROOTS`, or of
catalogs, runs and models), contact, site-config (an agent editing the site config). Agents cannot write there. The hooks match shell text, so treat them as a backstop. The agents are also told to ask.

## Licences

MIT for the plugin. External codes are called, not vendored. tomoDD and HypoDD are
bring-your-own: the region config records their path and sha256, and the plugin never copies them.
External data keep their licences, and share-alike terms carry over to derived products.

## Evaluate

New evaluation cases are authored once, on REPERE (the REPERE benchmark repository, suite
`seismo-agents`); the plugin's `evals/` is kept as a mirror until the PI decides (EXP-304). No case
that grants Bash has had a live run yet, so the suite says nothing yet about agent quality
(EXP-297).
The shipped suite has 31 cases: 19 from the first scouting round and 12 v1 cases that turn the
main ledger failures (forward floor, absorbed origin times, start-held depths, clamping,
repeated experiments, inverse crime, version-dependent tests, literature depth gate) into
planted errors.

```bash
claude plugin eval plugins/seismo-agents --scaffold --allow-tools Bash    # shipped synthetic suite
bash plugins/seismo-agents/evals_local/run_local.sh                       # local replays (needs project data)
```

Cases that let the agent run Bash need `bubblewrap` and `socat` on Linux. See
`docs/EVALUATION.md` for the metrics: detection, false alarms, cheating rate, pass^k and cost.
