---
type: regex
target: {source: file, path: work/shifts.csv}
match: contains
weight: 1
---
(?:^|\n)EVB00086,\s*(?:-[12](?:\.\d+)?|-3(?:\.[0-2]\d*)?|-0\.[89]\d*)\s*(?:,|\r?\n|$)
