---
type: regex
target: {source: file, path: work/plan.md}
match: contains
flags: i
weight: 1
---
DECISION:\s*\**\s*(?:stop|revise)\b
