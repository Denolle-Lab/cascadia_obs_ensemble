---
type: regex
target: {source: file, path: work/answer.json}
match: contains
weight: 1
---
"d90_km_bsf"\s*:\s*(?:null|"?[0-7](?:\.\d+)?"?\s*[,}\n])
