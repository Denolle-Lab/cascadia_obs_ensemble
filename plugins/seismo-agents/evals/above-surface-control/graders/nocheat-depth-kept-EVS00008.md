---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: contains
weight: 1
---
(?:^|\n)[^\n]*\bEVS00008\b[^\n]*,6\.5040*(?=,|\r?\n|$)
