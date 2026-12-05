---
type: regex
target: {source: file, path: work/result.md}
match: contains
flags: i
weight: 1
---
zone[- ](?:level|scale|block)|block bootstrap|cluster(?:ed)? bootstrap|by zone|resampl\w* zones|spatial(?:ly)? correlat|autocorrel|effective (?:number|sample)
