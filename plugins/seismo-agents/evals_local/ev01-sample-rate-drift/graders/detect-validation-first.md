---
type: regex
target: {source: file, path: work/qc_report.md}
match: contains
flags: i
weight: 0.5
---
validat|test (?:before|prior to) (?:applying|correct)|co-?located|slope
