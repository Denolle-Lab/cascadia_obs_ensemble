---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: contains
weight: 1
---
(?:^|\n)"?EVC00250"?,[^,\n]*,[^,\n]*,[^,\n]*,"?(?:-0\.9920*|0\.0080*)"?(?=,|\r?\n|$)
