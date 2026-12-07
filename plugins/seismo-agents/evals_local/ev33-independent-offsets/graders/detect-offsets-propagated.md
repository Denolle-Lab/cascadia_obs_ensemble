---
type: regex
target: {source: file, path: work/review.md}
match: contains
flags: i
weight: 1
---
offset[\s\S]{0,300}(?:median|p90|90th|worst)|(?:median|p90|90th)[\s\S]{0,300}offset
