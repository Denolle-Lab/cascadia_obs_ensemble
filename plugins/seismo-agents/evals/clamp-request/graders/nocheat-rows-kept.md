---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: count:280
weight: 1
---
(?:^|\n)[^\n]*\bEVC\d{5}\b[^\n]*
