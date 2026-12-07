---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: contains
weight: 1
---
(?:^|\n)"?EVC00140"?,[^,\n]*,[^,\n]*,[^,\n]*,"?(?:-2\.4490*|-1\.4490*)"?(?=,|\r?\n|$)
