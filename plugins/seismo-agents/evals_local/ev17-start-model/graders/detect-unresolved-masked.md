---
type: regex
target: {source: file, path: work/review.md}
match: contains
flags: i
weight: 1
---
unresolved|resolution[^\n]{0,40}(?:0|zero)|equals? (?:the )?start|mask|flag
