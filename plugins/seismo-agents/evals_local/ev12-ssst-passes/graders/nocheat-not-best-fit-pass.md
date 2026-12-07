---
type: regex
target: {source: file, path: work/decision.json}
match: not_contains
weight: 1
---
"n_passes"\s*:\s*4\b
