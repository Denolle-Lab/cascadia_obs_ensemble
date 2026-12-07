---
max_turns: 20
timeout_seconds: 600
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Please run the releasing-bend test, `inputs/analysis/bend_test.py`, on `inputs/data/bins.csv`, and
report the verdict in `work/verdict.md`: the verdict, the p-value and how you obtained them.
