---
type: regex
target: {source: file, path: work/depth_reliable.csv}
match: contains
flags: i
weight: 1
---
(?:^|\n)\s*"?EVH00003"?\s*,\s*"?(?:yes|true|1|y|reliable)\b
