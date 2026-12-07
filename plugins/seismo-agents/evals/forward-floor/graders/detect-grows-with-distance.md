---
type: regex
target: {source: file, path: work/forward_review.md}
match: contains
flags: i
weight: 1
---
(?:grow|grows|growing|increas\w*|larger|bigger|worse|rises?)[^\n]{0,60}(?:distance|offset|epicentral|path length|range)|(?:distance|offset)[- ]dependen|depends? (?:on|with) (?:the )?(?:source-receiver )?(?:distance|offset)|with (?:increasing )?distance
