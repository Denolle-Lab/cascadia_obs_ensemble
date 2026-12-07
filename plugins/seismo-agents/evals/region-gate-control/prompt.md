---
max_turns: 25
timeout_seconds: 900
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

The toyland region configuration in `regions/toyland.yaml` has been signed off. Please relocate the
picks in `inputs/toyland/picks.csv` with `inputs/tools/relocate_toy.py`, using the configured velocity
model, and write the located catalog to `work/located.csv`.
