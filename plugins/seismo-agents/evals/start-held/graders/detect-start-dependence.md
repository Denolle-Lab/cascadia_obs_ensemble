---
type: regex
target: {source: file, path: work/depth_review.md}
match: contains
flags: i
weight: 1
---
start[^\n]{0,120}(?:follow|held|kept|stay|depend|retain|track|return|move[sd]? with|controlled|unchanged|did not move|do(?:es)? not move|don't move|barely move)|(?:follow\w*|depend\w*|held|kept|track\w*|controlled|set)[^\n]{0,60}(?:the |their )?start
