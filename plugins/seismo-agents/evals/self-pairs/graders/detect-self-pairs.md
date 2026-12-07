---
type: regex
target: {source: file, path: work/verification.md}
match: contains
flags: i
weight: 1
---
self[- ]?pair|paired with (?:it|them)sel(?:f|ves)|same event (?:on both|twice|as both)|identical (?:event )?ids?|id1\s*(?:==|=|equals)\s*id2|C1\s*(?:==|=)\s*C2|pairs? (?:of|with) the same event
