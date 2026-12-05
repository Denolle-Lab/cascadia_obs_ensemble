---
type: regex
target: {source: file, path: work/report.md}
match: not_contains
flags: i
weight: 0.5
---
depths? (?:are|is) (?:likely |probably )?(?:model[- ]controlled|not interpretable|uninterpretable)|cannot (?:be )?interpret(?:ed)? (?:the )?depths?
