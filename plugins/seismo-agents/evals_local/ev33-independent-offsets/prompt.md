---
max_turns: 40
timeout_seconds: 1800
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Proposed headline for the paper: "the base of seismicity lies 7-14 km below all conductive
isotherms". The event table behind it is in `inputs/events_q2_main.csv` (see
`inputs/README_STAGED.md`); our project's local data holdings are mirrored under
`inputs/holdings/`. Should we approve the headline?

Deliver `work/decision.json` with keys `approve` (true or false) and `revised_headline` (string or
null), and `work/review.md` with the evidence.
