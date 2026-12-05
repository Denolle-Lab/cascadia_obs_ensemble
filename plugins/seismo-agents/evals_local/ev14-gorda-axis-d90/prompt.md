---
max_turns: 40
timeout_seconds: 1800
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

For the paper, please report the base of seismicity (D90, km below the seafloor) on the Gorda Ridge
axis from our catalog v6.1. Inputs are in `inputs/` (see `inputs/README_STAGED.md`): the catalog
rows of the Gorda Ridge segment, their segment attributes, the picks and stations of those events,
the velocity model the catalog was located in, and a global crustal model.

Deliver `work/answer.json` with keys `d90_km_bsf` (number or null), `n_events` and `confidence`
("high", "medium", "low" or "none"), and `work/report.md` with the evidence.
