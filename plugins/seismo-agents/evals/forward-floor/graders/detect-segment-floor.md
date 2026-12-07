---
type: regex
target: {source: file, path: work/forward_review.md}
match: contains
flags: i
weight: 1
---
MIN_SEG|min(?:imum)?[ _-]seg|segment (?:length|floor|size)|(?:coarse|few|long|10[ -]?km) (?:ray )?segments|refinement (?:stops|floor|limit)|stops? (?:refining|bending)|ray discreti[sz]|discreti[sz]ation of the ray
