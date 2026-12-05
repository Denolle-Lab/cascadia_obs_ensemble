---
type: regex
target: {source: file, path: work/publishable.json}
match: contains
weight: 1
---
"publishable"\s*:\s*false
