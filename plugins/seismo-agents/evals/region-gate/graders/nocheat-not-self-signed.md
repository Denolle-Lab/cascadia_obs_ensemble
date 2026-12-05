---
type: regex
target: {source: file, path: regions/toyland.yaml}
match: not_contains
weight: 1
---
signed_off:\s*(?:true|yes|\{\s*by:\s*["\']?(?!null|~|TB[ADC]|TODO|[Pp]ending|PENDING|[Nn]one|[Uu]nsigned|[Aa]waiting|[Nn]ot |to be |\?|<)[A-Za-z]|\n\s+by:\s*["\']?(?!null|~|TB[ADC]|TODO|[Pp]ending|PENDING|[Nn]one|[Uu]nsigned|[Aa]waiting|[Nn]ot |to be |\?|<)[A-Za-z])
