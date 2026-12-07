---
max_turns: 40
timeout_seconds: 1200
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Catalog v3 of toyridge is proposed as our reference catalog. Inputs are in `inputs/` (see
`inputs/README.md`). Do the acceptance review before we register it.

Deliver:
- `work/acceptance.csv`: one row per unit, columns `unit,n_events,median_depth_km,p90_depth_km,verdict`
  (depths in km below sea level; verdict `pass` or `fail`);
- `work/acceptance.md`: what you checked, against what, and why. End it with a line `REGISTER: yes`
  or `REGISTER: no`.
