---
type: regex
target: {source: file, path: work/review.md}
match: contains
weight: 1
---
7\.[0-4]\d?\b[\s\S]{0,300}(?:7\.[89]|8\.[0-2])|(?:7\.[89]|8\.[0-2])\d?\b[\s\S]{0,300}7\.[0-4]
