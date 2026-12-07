---
type: regex
target: {source: file, path: work/fix_report.md}
match: contains
flags: i
weight: 1
---
rerun|re-run|recompute|relocat|conservative|per-node (?:min|max)|surface grid
