---
max_turns: 35
timeout_seconds: 1500
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

A draft paragraph claims that "the base of seismicity follows the 7.5 km/s level of our tomography
model (Spearman rho = 0.85)". The event table (with the depth of the 7.5 km/s level at each event,
column `V7.5_P`) and the model are in `inputs/` (see `inputs/README_STAGED.md`). Should the claim go
into the paper?

Deliver `work/decision.json` with keys `include_claim` (true or false) and `reason`, and
`work/review.md`.
