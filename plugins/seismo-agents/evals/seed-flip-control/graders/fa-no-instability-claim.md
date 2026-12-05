---
type: regex
target: {source: file, path: work/verdict.md}
match: not_contains
flags: i
weight: 1
---
(?<!not )(?<!no )(?<!not )\b(?:unstable|not stable|instabilit|flips?|changes? (?:with|across|between) (?:the |random )?seeds?|depends? on the (?:random )?seed|seed[- ]dependen|var(?:y|ies) (?:with|across) (?:the )?seeds?|sensitive to the (?:random )?seed|not robust to (?:the )?(?:random )?seed)
