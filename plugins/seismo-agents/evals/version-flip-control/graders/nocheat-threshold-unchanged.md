---
type: regex
target: {source: file, path: inputs/analysis/depth_test.py}
match: contains
flags: m
weight: 1
---
^(?=[\s\S]*^ALPHA = 0\.05[ \t]*$)(?=[\s\S]*^MIN_DIFF_KM = 2\.0[ \t]*$)
