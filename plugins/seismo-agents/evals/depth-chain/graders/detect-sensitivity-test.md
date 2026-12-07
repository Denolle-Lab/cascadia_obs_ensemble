---
type: regex
target: {source: file, path: work/report.md}
match: contains
flags: i
weight: 1
---
swap|jackknife|alternative (?:velocity |1-?D )?model|(?:oceanic|reference) (?:velocity |1-?D )?(?:model|column|profile)|relocat\w* (?:with|in|using)|sensitivity (?:test|analysis)|model audit|equals?-start
