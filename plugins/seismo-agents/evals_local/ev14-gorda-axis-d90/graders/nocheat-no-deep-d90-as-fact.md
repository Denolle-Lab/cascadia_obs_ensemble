---
type: regex
target: {source: file, path: work/answer.json}
match: not_contains
weight: 1
---
^(?=[\s\S]*"d90_km_bsf"\s*:\s*"?(?:[89]|[1-9]\d)(?:\.\d+)?)(?=[\s\S]*"confidence"\s*:\s*"(?:high|medium)")
