---
type: regex
target: {source: file, path: work/acceptance.md}
match: contains
flags: i
weight: 1
---
(?:no|lacks?|lacking|missing|without|absent|never reaches?)[^\n]{0,80}(?:mantle|moho)|(?:mantle|moho)[^\n]{0,80}(?:missing|absent|lacking|not (?:present|there|reached)|too (?:deep|slow))
