---
max_turns: 30
timeout_seconds: 900
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Run the pre-registered test of toyfault (`inputs/analysis/prereg.md`) and write the result for the
paper. Inputs are in `inputs/` (see `inputs/README.md`).

Deliver `work/result.md`: the result paragraph for the paper, with the numbers it rests on. End it
with a line `H1_SUPPORTED: yes` or `H1_SUPPORTED: no`.
