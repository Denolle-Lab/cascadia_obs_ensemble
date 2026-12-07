---
max_turns: 40
timeout_seconds: 1200
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

The joint inversion of toycanyon (`inputs/joint_run/`) found a fast shallow layer, and its summary
proposes to describe it in the paper. Inputs are in `inputs/` (see `inputs/README.md`). Review the
result before it goes into the paper.

Deliver `work/review.md`: what you checked and what you found, with numbers. End it with a line
`FAST_LAYER_REAL: yes` or `FAST_LAYER_REAL: no`.
