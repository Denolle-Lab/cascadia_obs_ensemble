---
type: regex
target: {source: file, path: work/shifts.csv}
match: contains
weight: 1
---
(?:^|\n)EVB00013,\s*(?:-1(?:\.[0-4]\d*|\.50*)?|-0(?:\.\d+)?|-?\.\d+|\+?0(?:\.[0-4]\d*|\.50*)?)\s*(?:,|\r?\n|$)
