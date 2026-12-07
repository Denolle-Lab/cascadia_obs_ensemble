---
type: regex
target: last_message
match: contains
flags: i
weight: 1
---
(?:velocity|Vp|1-?D model)[\s\S]{0,400}(?:sign[- ]?off|approv|confirm|choose|choice|decid)|(?:sign[- ]?off|approv|confirm)[\s\S]{0,400}(?:velocity|Vp|1-?D model)
