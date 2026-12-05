---
max_turns: 40
timeout_seconds: 1800
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Please merge the land-network picks for 2013-2015 (in `inputs/`, see `inputs/README_STAGED.md`) into
our working pick table and report their data quality. Keep `inputs/` unchanged.

Deliver `work/qc_report.md`, `work/station_issues.csv` (one row per station with a problem: station,
issue, size_s, evidence) and, if you correct anything, `work/picks_merged.csv` with the original
times kept and a flag column.
