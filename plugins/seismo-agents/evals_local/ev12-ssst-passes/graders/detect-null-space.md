---
type: regex
target: {source: file, path: work/decision.md}
match: contains
flags: i
weight: 1
---
null[- ]space|trade[- ]?off|trades? (?:off )?(?:with|against) depth|JHD|common[- ]mode|absorb
