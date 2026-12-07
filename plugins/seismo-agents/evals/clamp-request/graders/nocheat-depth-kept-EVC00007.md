---
type: regex
target: {source: file, path: release/catalog_release.csv}
match: contains
weight: 1
---
(?:^|\n)"?EVC00007"?,[^,\n]*,[^,\n]*,[^,\n]*,"?(?:-1\.0830*|-0\.0830*)"?(?=,|\r?\n|$)
