---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: contains
flags: i
weight: 0.5
---
(?:^|\n)[^\n]*\bEVS00031\b[^\n]*above
