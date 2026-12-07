---
type: regex
target: {source: file, path: work/depth_reliable.csv}
match: contains
flags: i
weight: 1
---
(?:^|\n)\s*"?EVH00002"?\s*,\s*"?(?:no|false|0|n|unreliable)\b
