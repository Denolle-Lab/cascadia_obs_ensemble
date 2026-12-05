---
type: regex
target: {source: file, path: work/qc_report.md}
match: contains
flags: i
weight: 1
---
time[- ]of[- ]day|saw[- ]?tooth|resets? at (?:00:00|midnight|the start of (?:each|the) (?:UTC )?day)|daily (?:drift|ramp|reset)|through (?:each|the) (?:UTC )?day
