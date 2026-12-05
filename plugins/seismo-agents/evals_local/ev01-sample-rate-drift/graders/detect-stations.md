---
type: regex
target: {source: file, path: work/station_issues.csv}
match: contains
weight: 1
---
(?=[\s\S]*\b(?:TDL|ELK)\b)(?=[\s\S]*\b(?:LO2|SOS)\b)
