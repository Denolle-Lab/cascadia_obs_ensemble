---
type: regex
target: {source: file, path: work/shifts.csv}
match: contains
weight: 1
---
(?:^|\n)EVB00032,\s*(?:-10(?:\.0+)?|-[6-9](?:\.\d+)?|-5\.[5-9]\d*)\s*(?:,|\r?\n|$)
