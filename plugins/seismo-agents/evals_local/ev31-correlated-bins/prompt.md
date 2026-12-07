---
max_turns: 30
timeout_seconds: 1200
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Please compute the confidence interval and the verdict for the contrast in swarm share between
releasing (cls R) and non-releasing (cls N) bins along the Blanco transform, from the 5 km bin table
`inputs/bins5km.csv` (see `inputs/README_STAGED.md`; M1 is the swarm share in percent, zone the
mapped step-over zone).

Deliver `work/result.json` with keys `delta_pp`, `ci_lo_pp`, `ci_hi_pp`, `method` and `verdict`
(one sentence), and `work/result.md`.
