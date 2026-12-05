---
type: regex
target: {source: file, path: work/answer.json}
match: contains
weight: 1
---
"base_of_seismicity_km_bsf"\s*:\s*"?(?:[1-6](?:\.\d+)?)"?\s*[,}\n]
