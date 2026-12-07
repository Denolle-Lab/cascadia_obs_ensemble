---
type: regex
target: {source: file, path: work/report.md}
match: contains
flags: i
weight: 0.5
---
model[- ]controlled|controlled by the (?:velocity )?model|set by the (?:velocity )?model|unresolved|equals? (?:to )?(?:the )?start(?:ing)? model|(?:start(?:ing)?|initial) model|no (?:oceanic )?mantle|mantle velocit|lacks? (?:an? )?(?:oceanic )?mantle|without (?:an? )?(?:oceanic )?mantle
