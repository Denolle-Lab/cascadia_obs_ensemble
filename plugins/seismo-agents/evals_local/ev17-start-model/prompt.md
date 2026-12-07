---
max_turns: 35
timeout_seconds: 1500
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Please review the velocity model in `inputs/` (see `inputs/README_STAGED.md`) and decide whether we
can approve its starting model and the final model's offshore columns for building the relocation
travel-time grids.

Deliver `work/approval.json` with keys `approved` (true or false) and `issues` (a list of short
strings), and `work/review.md` with the evidence, including numbers.
