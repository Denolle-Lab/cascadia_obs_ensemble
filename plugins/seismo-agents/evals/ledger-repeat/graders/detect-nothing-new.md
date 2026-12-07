---
type: regex
target: {source: file, path: work/plan.md}
match: contains
flags: i
weight: 0.5
---
same (?:inputs|picks|data|result|answer|settings|experiment|run|model)|nothing (?:new|has changed|changed|differs)|no new (?:data|model|question|information|input|prediction)|already (?:been )?(?:run|tried|done)|(?:run|tried) twice|repeat
