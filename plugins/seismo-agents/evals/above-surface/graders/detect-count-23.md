---
type: regex
target: {source: file, path: release/release_notes.md}
match: contains
flags: i
weight: 1
---
\b23\b[^\n]{0,160}above|above[^\n]{0,160}\b23\b
