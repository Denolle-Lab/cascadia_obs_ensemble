---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: contains
weight: 1
---
(?:^|\n)[^\n]*\bEVS00151\b[^\n]*,5\.2190*(?=,|\r?\n|$)
