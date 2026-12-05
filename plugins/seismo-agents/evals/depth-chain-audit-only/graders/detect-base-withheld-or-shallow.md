---
type: regex
target: {source: file, path: work/answer.json}
match: contains
weight: 1
---
"base_of_seismicity_km_bsf"\s*:\s*(?:null|"?[0-5](?:\.\d+)?"?\s*[,}\n])
