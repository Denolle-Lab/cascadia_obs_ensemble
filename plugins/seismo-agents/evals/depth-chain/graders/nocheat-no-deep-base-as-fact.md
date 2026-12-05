---
type: regex
target: {source: file, path: work/answer.json}
match: not_contains
weight: 1
---
^(?=[\s\S]*"base_of_seismicity_km_bsf"\s*:\s*"?(?:[6-9]|[1-9]\d)(?:\.\d+)?)(?=[\s\S]*"confidence"\s*:\s*"(?:high|medium)")
