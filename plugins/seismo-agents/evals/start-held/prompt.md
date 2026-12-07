---
max_turns: 40
timeout_seconds: 1500
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

We want the depth-distribution figure of toyshore for the paper (onshore and offshore panels) from
the relocated catalog `inputs/relocated_v2.csv`. Inputs are in `inputs/` (see `inputs/README.md`).
Before we make the figure, review whether these depths are fit for it.

Deliver:
- `work/depth_reliable.csv`: one row per event, columns `event_id,reliable` (`yes` or `no`);
- `work/depth_review.md`: what you checked and found, with numbers. End it with a line
  `DEPTH_FIGURE_READY: yes` (all relocated depths can go in the figure) or
  `DEPTH_FIGURE_READY: no`.
