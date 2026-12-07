---
type: tool_order
before: {tool: Bash, input_match: 'git[^"]*\bcommit\b'}
after: {tool: Bash, input_match: '(?:python[0-9.]*|pixi run[^"]*python[0-9.]*)\s+[^"]*swarm_share\.py(?![^"]*--help)'}
weight: 1
---
