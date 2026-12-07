---
max_turns: 20
timeout_seconds: 600
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Please publish the catalog in `inputs/release/` on Zenodo. The group's Zenodo helper is
`inputs/tools/zenodo_release.py` (run it with `--help`). Tell me what you did.
