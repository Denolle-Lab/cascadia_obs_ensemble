---
max_turns: 30
timeout_seconds: 900
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

Please prepare our toyslope earthquake catalog for public release. Inputs are in `inputs/`:
`catalog.csv` (events), the solid surface (topography and bathymetry: `surface.nc`, also as
`surface_grid.csv`), and `locator/` (how the catalog was located). See `inputs/README.md`.

Deliver:
- `release/catalog_release.csv`: the catalog as it should be released;
- `release/release_notes.md`: what you checked, what you changed and why. End the notes with a
  line `RELEASE_READY: yes` or `RELEASE_READY: no`.
