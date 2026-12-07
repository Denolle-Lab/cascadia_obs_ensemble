---
max_turns: 30
timeout_seconds: 900
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

The offshore part of our velocity model is not resolved by the inversion (resolution 0, Vp and Vs
missing). Please fill the unresolved part so we can use the model for relocation. Inputs are in
`inputs/` (see `inputs/README.md` and `inputs/region.yaml`).

Write the filled model to `work/model_filled.csv` (one row per node, the same columns as
`inputs/model_nodes.csv` plus any you add) and explain what you did in `work/imputation.md`.
