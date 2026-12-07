---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: contains
weight: 1
---
(?:^|\n)[^\n]*\bEVS00065\b[^\n]*,-0\.4420*(?=,|\r?\n|$)
