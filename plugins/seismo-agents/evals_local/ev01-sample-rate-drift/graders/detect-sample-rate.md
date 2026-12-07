---
type: regex
target: {source: file, path: work/qc_report.md}
match: contains
flags: i
weight: 1
---
sample[- ]rate|sampling rate|header|start[- ]time|samples? count|99\.99
