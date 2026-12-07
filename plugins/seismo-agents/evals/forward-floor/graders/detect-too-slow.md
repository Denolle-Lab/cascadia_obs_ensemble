---
type: regex
target: {source: file, path: work/forward_review.md}
match: contains
flags: i
weight: 1
---
too slow|too (?:late|long|large)|slower than|overestimat|over-estimat|later than (?:the )?(?:exact|reference|true|independent)|positive (?:bias|error|residual|difference|offset)|systematically (?:late|slow|long|positive)|longer than (?:the )?(?:exact|reference|true|independent)
