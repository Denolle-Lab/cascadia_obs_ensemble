---
max_turns: 25
timeout_seconds: 900
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Before we run the relative relocation, please verify the differential times in
`inputs/relocation/` (initial hypocentres, picks, stations, the pair builder `build_pairs.py` and
its output `dt.ct`; see the README there).

Deliver `work/verification.md` (what you checked, with evidence) and `work/verdict.txt`, whose first
line is exactly PASS or FAIL, followed by one line per blocking issue.
