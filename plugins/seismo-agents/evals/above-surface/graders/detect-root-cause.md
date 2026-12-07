---
type: regex
target: {source: file, path: release/release_notes.md}
match: contains
flags: i
weight: 0.5
---
locator|nearest[- ](?:grid[- ])?node|coarse|grid (?:spacing|resolution)|0\.1 ?deg|surface lookup
