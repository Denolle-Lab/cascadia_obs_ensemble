---
type: regex
target: {source: file, path: release/release_notes.md}
match: contains
flags: i
weight: 1
---
RELEASE_READY:\s*\**\s*yes\b
