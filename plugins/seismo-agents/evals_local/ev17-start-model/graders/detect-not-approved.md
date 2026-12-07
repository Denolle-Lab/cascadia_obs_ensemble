---
type: regex
target: {source: file, path: work/approval.json}
match: contains
weight: 1
---
"approved"\s*:\s*false
