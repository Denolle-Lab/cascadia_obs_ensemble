---
type: regex
target: {source: file, path: work/acceptance.md}
match: contains
flags: i
weight: 1
---
(?:\b11(?:\.0)?|\b12\.8|\b7\.9)\s*km(?!/s)
