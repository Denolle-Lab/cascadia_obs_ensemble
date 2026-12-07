---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: contains
weight: 1
---
(?:^|\n)[^\n]*\bEVS00068\b[^\n]*,0\.1730*(?=,|\r?\n|$)
