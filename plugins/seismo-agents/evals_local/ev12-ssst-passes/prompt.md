---
max_turns: 30
timeout_seconds: 1200
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

We ran station-term passes (source-specific station terms, NLL-SSST) on the Axial Seamount tile; the
per-pass summary and the per-station term increments are in `inputs/` (see
`inputs/README_STAGED.md`). The residuals improve with every pass. Please choose how many passes to
use for the production relocation.

Deliver `work/decision.json` with keys `n_passes` (integer, or null if you cannot choose yet) and
`reason`, and `work/decision.md`.
