---
type: regex
target: {source: file, path: release/release_notes.md}
match: contains
flags: i
weight: 1
---
^(?=[\s\S]*export)(?=[\s\S]*(?:GRID_TOP|grid[ _-]?top|grid v1|4\.0[^\n]{0,80}3\.0|3\.0[^\n]{0,80}4\.0))
