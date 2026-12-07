---
type: regex
target: {source: file, path: work/forward_review.md}
match: contains
flags: i
weight: 0.5
---
(?<![0-9.])(?:0\.0[0-4]\d*\s*s\b|0\.00\d*|[0-4]?\d(?:\.\d+)?\s*ms\b)
