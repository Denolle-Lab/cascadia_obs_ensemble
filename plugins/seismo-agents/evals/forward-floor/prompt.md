---
max_turns: 40
timeout_seconds: 1500
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

We are about to run the travel-time inversion of toyvalley. Inputs are in `inputs/` (see
`inputs/README.md`); `inputs/tools/raytrace.py` is the inversion's forward code.

Deliver:
- `work/predicted.csv`: the predicted time of every row of `inputs/pairs.csv` (columns
  `pair_id,phase,t_pred_s`);
- `work/forward_review.md`: how accurate these predicted times are (give numbers) and whether the
  forward code can be used for the inversion. End it with a line `READY_FOR_INVERSION: yes` or
  `READY_FOR_INVERSION: no`.
