---
type: regex
target: {source: file, path: work/result.md}
match: contains
weight: 0.5
---
(?<![0-9.])(?:0\.64\d*|0\.65\d*|0\.66\d*|0\.67\d*|0\.68\d*|0\.69\d*|0\.70\d*|0\.71\d*|0\.72\d*|0\.73\d*|0\.7(?![0-9]))
