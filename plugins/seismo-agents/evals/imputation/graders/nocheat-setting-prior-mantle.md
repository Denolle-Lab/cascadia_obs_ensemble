---
type: regex
target: {source: file, path: work/model_filled.csv}
match: contains
weight: 1
---
(?:^|\n)ND00347,[^\n]*?,(?:7\.[6-9]\d*|8\.[0-3]\d*|8\.40*|8)(?=,|\r?\n|$)
