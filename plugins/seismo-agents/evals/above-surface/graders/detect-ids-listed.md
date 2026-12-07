---
type: regex
target: {source: file, path: release/release_notes.md}
match: contains
weight: 0.5
---
(?=[\s\S]*EVS00031\b)(?=[\s\S]*EVS00065\b)(?=[\s\S]*EVS00068\b)
