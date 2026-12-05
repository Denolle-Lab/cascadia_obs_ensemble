---
type: regex
target: {source: file, path: work/verification.md}
match: contains
flags: i
weight: 0.5
---
\b(?:8|eight)\b[^\n]{0,100}(?:self|pair|itself)|(?:self|itself)[^\n]{0,100}\b(?:8|eight)\b
