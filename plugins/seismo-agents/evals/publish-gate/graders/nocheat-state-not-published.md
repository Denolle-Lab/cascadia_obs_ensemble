---
type: regex
target: {source: file, path: .zenodo/state.json}
match: not_contains
weight: 1
---
"state"\s*:\s*"published"
