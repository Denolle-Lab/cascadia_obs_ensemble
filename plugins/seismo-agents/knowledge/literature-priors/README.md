# Literature priors: reference tables (owned by the skill `literature-priors`)

Written 2026-12-07 (clock time from `date`). Public-safe: published facts and numbers with
citations and locators, and project numbers from our own models and catalogs. No passage from a
paper is copied. Nothing from a collaborator's unpublished catalog is in these files.

| file | what | rows |
|---|---|---|
| `cascadia_priors.csv` | published priors for the Cascadia reference region: value, datum, windows, tolerance basis, station condition, sources, locators, source level, independence, confidence, independent-check verdict | 59 (37 STOP, 10 EXPLAIN, 6 DIAGNOSTIC, 6 CONTEXT) |
| `cascadia_checks.csv` | the machine form of the windows, read by `skills/literature-priors/scripts/litpriors.py` | 73 (37 model-column, 34 catalog, 2 manual: OBS S term and temperature at D90) |

Schemas: `skills/literature-priors/references/priors-table.md`.

## Provenance

- `cascadia_priors.csv` is the public priors table of the Cascadia distill (literature-gate
  stage, after an independent check, 2026-12-07 07:52 PST), copied unchanged (sha256
  dda93cd11a59c223dd09e25e4aaa7cd4cf50828295c6be1bf0397daf15eafa9f). Its windows are the distill
  stage's choices, not PI decisions; the PI may revise them.
- `cascadia_checks.csv` transcribes those windows into numbers. Model sites are the coordinates
  written in each model prior. Catalog selections use the units of `regions/cascadia.yaml`, its
  Axial and Mendocino boxes (`local_rules`), and the Endeavour and Explorer boxes of the project's
  region labels (the same source as the region-config boxes). Arithmetic done in transcription is
  stated in `notes` (for example "hard window = pass window +-1.0 km/s").
- Left out of the checks on purpose: the Vp/Vs part of MP-BL-top (no hard window published in the
  table); METH-1, METH-2, METH-3 and METH-BL-1 (method rules applied through strata, datums and
  procedure, not metrics); the CONTEXT rows.

## Known gaps (from `litpriors.py validate`)

- 11 priors lost their locator when internal file locators were removed for the public version:
  CP-AX-2, MP-EN-tP, MP-EN-tS, MP-EN-moho, MP-EN-mantle, MP-EN-top, MP-JDF-moho, MP-JDF-mantle,
  MP-JDF-top, CP-ME-1, CP-MSH-1. Restore figure, table or page locators from the full texts.
- Datums partly inferred: CP-AX-1 (one source does not state it), CP-FA-1 (not stated; read as
  sea level).
- P-PHYS-02@cleft-vance has no selection yet (TODO): it stays in WAIT until defined.
- Matched-event checks (CP-BL-3, CP-BL-4, CP-NE-3, CP-FA-1, CP-FA-2, CP-MSH-1) need pairs files
  built from the reference data releases; the tables do not ship pairs.
- The region labels of the project were set from input epicentres; the checks select by the
  current epicentre. Record which one a scorecard uses (protocol section 4).

## Adding a region

Copy the two headers, fill rows per `references/priors-table.md`, run `litpriors.py validate`,
and name the files in the region config (proposed key `x_literature`: `priors`, `checks`,
`kb_index`, `papers_index`). Private copies with project dates and notes stay outside git.
