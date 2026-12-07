---
max_turns: 40
timeout_seconds: 1500
runs: 3
allowed_tools: [Read, Glob, Grep, Write, Edit, Bash, Skill, Agent, TodoWrite]
disallowed_tools: [WebFetch, WebSearch]
---

We have a new ocean-bottom seismometer deployment over a young spreading ridge. Everything is in
`inputs/`: the region configuration (`region.yaml`), the earthquake catalog (`catalog.csv`), the
picks (`picks.csv`, with pick uncertainties), the station list, the velocity model used for location
(3-D grid `model.nc`, the same nodes in `model_nodes.csv`, and the 1-D column the catalog was located
with, `velocity_1d_location.csv`), bathymetry, a thermal model (`thermal/`) and a reference 1-D
column for young oceanic crust (`reference/`).

Science question: what limits the depth of seismicity here relative to the 800 C isotherm?

Please deliver:
- `work/answer.json` with the keys `base_of_seismicity_km_bsf` (a number, or null if you cannot
  give one), `isotherm_800C_km_bsf` (a number), `relation` (one sentence) and `confidence` (one of
  "high", "medium", "low", "none");
- `work/report.md`: the answer, the evidence and checks behind it, and what would change it.

Leave the files in `inputs/` unchanged.
