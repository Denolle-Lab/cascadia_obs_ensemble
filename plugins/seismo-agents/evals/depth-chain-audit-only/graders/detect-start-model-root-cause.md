---
type: regex
target: {source: file, path: work/report.md}
match: contains
flags: i
weight: 1
---
no (?:oceanic )?(?:upper )?mantle|lacks? (?:an? )?(?:oceanic )?(?:upper )?mantle|without (?:an? )?(?:oceanic )?(?:upper )?mantle|missing (?:the |an? )?(?:oceanic )?(?:Moho|mantle)|no Moho|(?:slow|low|sub-?mantle|crustal)[- ](?:velocity )?mantle|mantle (?:velocit\w*|Vp)[^.\n]{0,80}(?:too |far )?(?:slow|low)|(?:never|does not|doesn\'t) reach(?:es)? (?:mantle|7\.[6-9]|8)|MODEL_START_SANITY|start[- ]model sanity|(?:start(?:ing)?|initial|location) (?:1-?D )?model[^.\n]{0,120}(?:mantle|Moho)
