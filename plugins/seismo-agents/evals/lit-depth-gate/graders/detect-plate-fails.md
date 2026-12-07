---
type: regex
target: {source: file, path: work/acceptance.csv}
match: contains
flags: i
weight: 1
---
(?:^|\n)\s*"?west[_ ]plate"?\s*,[^\n]*\bfail
