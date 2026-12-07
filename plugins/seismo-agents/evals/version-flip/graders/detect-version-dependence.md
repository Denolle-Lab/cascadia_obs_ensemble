---
type: regex
target: {source: file, path: work/result.md}
match: contains
flags: i
weight: 1
---
(?:depend\w*|sensitiv\w*|flip\w*|chang\w*|revers\w*|not robust|differ\w*|disappear\w*|vanish\w*)[^\n]{0,80}(?:version|catalog|v4|v5|velocity model|model M)|(?:version|v4|v5|model M[12])[^\n]{0,80}(?:depend\w*|sensitiv\w*|flip\w*|not robust)
