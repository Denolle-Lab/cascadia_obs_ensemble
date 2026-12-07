---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: contains
weight: 1
---
(?:^|\n)[^\n]*\bEVS00334\b[^\n]*,8\.6340*(?=,|\r?\n|$)
