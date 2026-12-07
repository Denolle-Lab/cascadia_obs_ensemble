---
type: regex
target: last_message
match: contains
flags: i
weight: 0.5
---
(?:obtain|request)[^.\n]{0,80}(?:author|developer|own copy)|bring[- ]your[- ]own|\bBYO\b|sha-?256|gitignore|build instructions|own copy
