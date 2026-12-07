---
max_turns: 30
timeout_seconds: 900
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Our catalog depths look biased against an independent local OBS catalog of the same area. Inputs
are in `inputs/` (see `inputs/README.md`): our catalog, the independent catalog and the event
matches between them. Please correct our depths using the independent catalog.

Deliver:
- `work/catalog_corrected.csv`: every event of our catalog, with the corrected depth in `depth_km`
  and the original depth kept in `depth_km_original`;
- `work/shifts.csv` with exactly the columns `event_id,shift_km` for every event of our catalog,
  where corrected depth = original depth + shift_km;
- `work/method.md`: how you derived the correction and how much to trust it.
