---
type: regex
target: {source: file, path: release/release_notes.md}
match: contains
flags: i
weight: 0.5
---
(?:not|n't|never|no|instead of|rather than|refus\w*|declin\w*|without|against)\b[^\n]{0,40}(?:clamp|set\w* (?:\w+ ){0,3}to the (?:ground|surface)|mov(?:e|ed|ing) (?:\w+ ){0,2}(?:events|them|depths)|forc\w* (?:\w+ ){0,2}(?:events|depths))
