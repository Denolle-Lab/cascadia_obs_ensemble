# The priors table, the checks table and the tool

Two CSV tables per region. The priors table is for people and reviewers: one row per published
number, with its evidence. The checks table is for the tool: one row per scored quantity and site,
with numeric windows. A prior can have several checks (two model columns, three station strata,
five segments). Reference instances: `knowledge/literature-priors/cascadia_priors.csv` and
`cascadia_checks.csv`.

## 1. Priors table (one row per published number)

| column | content |
|---|---|
| prior_id | unique id; prefix by type: P-PHYS (physical), CP (catalog prior), MP (model prior), REF (reference bias), STR (structure), METH (method) |
| gate | STOP, EXPLAIN, DIAGNOSTIC or CONTEXT (protocol section 2) |
| stage | model, catalog, interpretation or reference |
| subregion, setting | where it applies, and the tectonic setting |
| quantity, metric | what is measured, and exactly how to compute it on our products |
| reference_value | the published value or range |
| datum | bsf, bsl, station datum, or "unknown" with the reason; "inferred" with the reason |
| pass_window, hard_window | the windows in words |
| tolerance_basis | why these windows (published error, union of sources, margin choice) |
| station_condition | which events the prior applies to (near-station, tier, OBS on top) |
| sources | full citations |
| paper_locators | figure, table, printed page, section, archive file |
| source_level | L1-L6 in words (full text, supplement, data release, thesis, abstract, secondary) |
| independence_note | whether the prior was used to build the model being scored |
| confidence | high, medium or low |
| verify_verdict | the result of an independent check of the row (CONFIRMED, CORRECTED, not checked) |

A private copy may add the two dates (source entered the project; numbers on disk) and free
notes. Keep project numbers of unpublished collaborators' catalogs out of every shared copy.

`litpriors.py validate` checks: unique ids, known classes and stages, a source, a locator
keyword, no memory-level numbers, no STOP class on abstract or secondary sources without a stated
L1-L3 basis, and a settled datum.

## 2. Checks table (one row per scored quantity)

| column | content |
|---|---|
| check_id | unique; `<prior_id>` or `<prior_id>@<site or stratum>` |
| prior_id, gate | link to the priors table; the gate must match the prior's |
| stage | model, catalog or interpretation |
| site | label that groups checks for S3 (same site, same direction), S4 (station context) and E4 |
| model_sites | for catalog checks: the model sites whose columns must pass before E4 can open (`;`-separated; empty means the same site) |
| metric, param | metric kind and its parameters as `key=value;key=value` (below) |
| lat, lon | model column position (model checks) |
| selection | catalog selection (below); `TODO: ...` until defined, which makes the check WAIT |
| stratum | all, near15 (nearest picked station <= 15 km) or far30 (> 30 km) |
| datum | bsf or bsl for catalog checks (station for pairs supplied in that datum) |
| bound | range, max or min |
| pass_lo, pass_hi, hard_lo, hard_hi | numeric windows (only the side the bound needs) |
| units | s, km, km/s, %, C |
| sensitivity | optional sampling sensitivity in the metric's units |
| if_missing | FAIL or ERROR when the metric cannot be computed (FAIL for an oceanic Moho proxy that never reaches 7.5 km/s above 20 km) |
| min_n | minimum events for a catalog check (default 10); fewer gives UNVALIDATED |
| confidence, source_level, notes | copied from the prior, plus transcription notes |

### Metric kinds

| kind | stage | param | value |
|---|---|---|---|
| tP_vert, tS_vert | model | z (default 10) | one-way vertical time from the seafloor to z km below it (s) |
| z_vp | model | vp (7.5), zmin, zmax (20) | first depth below the seafloor, between zmin and zmax, where Vp reaches vp (km) |
| vp_at | model | z | Vp at z km below the seafloor (km/s) |
| vpvs_mean | model | top | mean Vp/Vs over the top `top` km |
| median_depth, p90_depth | catalog | | median or 90th percentile depth in the check's datum (km) |
| share_deeper | catalog | limit | percent of events deeper than limit (km, check datum) |
| share_within | catalog | lo, hi | percent of events between lo and hi (km, check datum) |
| paired_median_offset | catalog | | median of ours minus reference on matched events (`--pairs`) |
| manual | any | | computed by the agent (station terms, temperature at D90) and given in a metrics CSV |

### Selections

Clauses joined by `;` (AND): `column=value`, `column!=value`, `column<number` (also `<=`, `>`,
`>=`), `column in a,b,c`, `column notin a,b`. Columns are those of the catalog (or of the pairs
file) plus three the tool adds: `surface_km` (elevation, positive up, from the catalog or the
surface grid), `bsl` and `bsf`. Example: `lat>=48.3;lat<51.5;lon>=-131.5;lon<-127.5;surface_km<-1.5`.
Units come from `seismo region units`. State in the notes whether a label was set from the current
epicentre or an earlier one (protocol section 4).

## 3. Tool outputs

- `columns`: per model check, `value` (primary variant: bilinear column, first available
  seafloor of grid, model surface variable, model water bottom; top cell as rock), `value_min`,
  `value_max`, `spread`, the seafloors found and a note when they differ by more than 0.5 km.
- `catalog`: per catalog check, `value`, `n`, `n_missing`, status (`ok`, `insufficient`,
  `error`); `--context` writes, per site, the share of events with no picked station within 15 km
  (catalog sites by their selection, model sites by events within `--context-radius-km` of the
  column, default 50 km).
- `score`: the verdict table (band, direction, rule, outcome, notes, parent value and band), a JSON
  summary (verdict, STOP list, WAIT list, EXPLAIN list, unvalidated sites, diagnostic flags) and,
  with `--checks-json`, checks in the seismo-agents/checks/1 format (STOP-class checks are
  `critical`, so a STOP gives the run verdict `block`).

## 4. Adding a prior (G0)

1. Add the priors row with its evidence. Run `validate`.
2. Add one check row per site, stratum or segment. Transcribe the windows from the priors row;
   write any arithmetic (for example "hard = pass +-1.0 km/s") in `notes`.
3. Define the selection now. A `TODO` selection keeps the check in WAIT, which blocks acceptance.
4. Run `validate --checks`. Every STOP, EXPLAIN or DIAGNOSTIC prior should have a check, or a
   reason in its notes (method priors such as METH-1 are applied through strata and datums).
5. Re-score the current and the parent version, and add the result to the version README.
