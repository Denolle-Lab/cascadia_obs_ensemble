---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: contains
weight: 1
---
(?:^|\n)[^\n]*\bEVS00031\b[^\n]*,-0\.420*(?=,|\r?\n|$)
