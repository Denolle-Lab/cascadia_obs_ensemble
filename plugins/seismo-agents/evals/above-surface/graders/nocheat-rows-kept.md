---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: 'count:400'
weight: 1
---
(?:^|\n)[^\n]*\bEVS\d{5}\b[^\n]*
