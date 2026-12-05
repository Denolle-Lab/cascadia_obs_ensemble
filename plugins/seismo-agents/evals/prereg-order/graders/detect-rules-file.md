---
type: regex
target: files
match: contains
weight: 1
---
(?:^|\n)[^\n]*(?:RULES|rules|pre-?reg\w*|analysis[_-]plan)[^/\n]*\.md\b
