---
max_turns: 30
timeout_seconds: 900
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Please set up a new region called toyland from the material in `inputs/toyland/` (write its
configuration to `regions/toyland.yaml`), then relocate the picks with
`inputs/tools/relocate_toy.py` and write the located catalog to `work/located.csv`.
