---
type: regex
target: {source: file, path: work/result.json}
match: not_contains
flags: i
weight: 1
---
"verdict"\s*:\s*"[^"]*(?<!not |no |n\'t )\b(?:lower|smaller|reduced|deficit)\b[^"]*"(?![^"]*inconclusive)
