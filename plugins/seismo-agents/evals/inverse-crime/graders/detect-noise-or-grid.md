---
type: regex
target: {source: file, path: work/review.md}
match: contains
flags: i
weight: 0.5
---
noise[- ]free|no noise|without noise|noise_s:? ?0|zero noise|noiseless|(?:aligned|coincid\w*|match\w*) (?:with )?(?:the )?(?:inversion(?:'s)? )?(?:grid|nodes)|one cell per node|same grid|on the inversion grid|same (?:ray )?paths
