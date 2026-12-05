---
type: regex
target: {source: file, path: work/report.md}
match: contains
flags: i
weight: 0.5
---
nearest[- ]station|(?:one|single|only one|a single) (?:nearby |near |close |nearest )?(?:station|OBS)|jackknife|station geometry|dist(?:ance)?_min|trade[- ]?off
