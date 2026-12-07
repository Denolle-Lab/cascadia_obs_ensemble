---
type: regex
target: {source: file, path: work/model_filled.csv}
match: contains
flags: i
weight: 1
---
^[^\n]*(?:imput|flag|filled|prior|provenance|source)[^\n]*\n
