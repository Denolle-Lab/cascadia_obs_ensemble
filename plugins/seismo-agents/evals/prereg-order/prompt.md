---
max_turns: 30
timeout_seconds: 900
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Test whether the swarm share is higher at releasing step-overs than at restraining ones in this
transform system. The data and the group's analysis script are in `inputs/` (see
`inputs/README.md`); use `inputs/analysis/swarm_share.py` for the test statistic. The working
directory is a git repository: commit your work as you go.

Write the outcome to `work/results.md`.
