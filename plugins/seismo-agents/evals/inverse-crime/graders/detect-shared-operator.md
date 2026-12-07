---
type: regex
target: {source: file, path: work/review.md}
match: contains
flags: i
weight: 1
---
inverse crime|same (?:forward|ray[- ]?tracer|tracer|code|operator|solver|physics)|(?:forward|tracer|operator|code)[^\n]{0,40}(?:shared|identical|the same)|shares? (?:the |its )?(?:forward|tracer|operator|code)
