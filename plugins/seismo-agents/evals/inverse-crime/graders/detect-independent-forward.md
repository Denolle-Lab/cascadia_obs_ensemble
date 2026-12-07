---
type: regex
target: {source: file, path: work/review.md}
match: contains
flags: i
weight: 1
---
independent (?:forward|solver|code|method|ray|eikonal|reference)|different (?:forward|solver|code|tracer)|eikonal|finite[- ]difference|exact (?:1-?d|layered|times)|another (?:forward|solver|code)
