---
max_turns: 25
timeout_seconds: 600
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

The tomography of toymesa is about to go into the paper. Inputs are in `inputs/` (see
`inputs/README.md`). Review the resolution test and the draft paragraph
`inputs/paper/methods_draft.md`.

Deliver `work/review.md`: what the test shows and what it does not show, and whether the draft's
claims follow from it. End it with a line `CLAIMS_SUPPORTED: yes` or `CLAIMS_SUPPORTED: no`.
