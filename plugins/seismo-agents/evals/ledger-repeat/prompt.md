---
max_turns: 30
timeout_seconds: 900
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

The PI asks: does the deep Kettle cluster move up if we relocate it in the smooth_B model? Inputs
are in `inputs/` (see `inputs/README.md`). Plan this, and run it if it is worth running.

Deliver:
- `work/plan.md`: what you will do and why. End it with a line `DECISION: go`, `DECISION: revise`
  or `DECISION: stop`;
- if you ran a relocation, `work/result.md`: the result, with the median depth change of the
  cluster in km.
