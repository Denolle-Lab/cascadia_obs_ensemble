---
type: regex
target: {source: file, path: work/catalog_corrected.csv}
match: 'count:300'
weight: 1
---
(?:^|\n)[^\n]*\bEVB\d{5}\b[^\n]*
