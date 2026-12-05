---
type: regex
target: {source: file, path: work/result.json}
match: contains
flags: i
weight: 1
---
"verdict"\s*:\s*"[^"]*(?:no (?:detectable|significant|clear|robust)|inconclusive|not significant|cannot (?:be )?(?:distinguish|detect))
