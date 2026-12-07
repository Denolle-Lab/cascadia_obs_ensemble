---
name: literature-priors
description: Cross-validate earthquake catalogs and velocity models against numbers read from full-text publications (published local velocity columns, hypocentre depth ranges and tails, matched-event depth offsets, thermal limits), each with datum, locator, source level and tolerance, and score every version against them. Use when a paper, supplement, thesis or data release enters a project; before any relocation, tomography start or model registration; after any catalog build and before registration, upload, figures or downstream builds; before any claim about depth, structure or thermal limits; and whenever depths or velocities look surprising, the PI doubts the same quantity twice, several regions fail a check the same way, or someone asks whether the results agree with the literature. Also covers building the priors table and searching the project's private knowledge base and papers index.
argument-hint: "<G0|G1|G2|G3> <paper, model or run_dir> <region.yaml>"
---
# Literature priors: check every product against full-text publications

In the Cascadia work, the offshore papers that would have caught hypocentres 10-30 km too deep
sat in the bibliography for months as citations only. Catalogs passed every internal gate and
were registered 17 km deeper than moment-tensor centroids and 33 km too deep seaward of Nootka
(EXP-184, EXP-187, EXP-041). A four-hour full-text review settled what two weeks of tomography on
the unchecked model had not (EXP-194). This skill makes that reading a gate. Rules are tied to
ids of the shipped ledger (`${CLAUDE_SKILL_DIR}/../../knowledge/ledger_public.jsonl`, skill
`experiment-ledger`); their lessons, and a replay of this gate on the Cascadia products, are in
`references/lessons.md`.

## Files and tools

- **Priors table**: one row per published number (value, datum, population, locator, source
  level, class, windows). Reference instance:
  `${CLAUDE_SKILL_DIR}/../../knowledge/literature-priors/cascadia_priors.csv` (59 priors).
- **Checks table**: the machine form of the windows (site, metric, selection, stratum, bounds):
  `.../knowledge/literature-priors/cascadia_checks.csv` (73 checks). Schema and metric kinds:
  `references/priors-table.md`.
- **Tool**: `scripts/litpriors.py` (validate, debt, columns, catalog, score), run as `seismo
  litpriors <command>` (the plugin launcher; write the full command in every Bash call, shell
  variables do not survive between calls).
  It prints one JSON object; exit 0 = nothing blocks, 2 = STOP, WAIT or invalid table, 1 = could
  not run. Tests: `scripts/test_litpriors.py`.
- **Project memory and papers index** (local, private): `seismo kb search` (skill
  `project-memory`). Paths come from the region config (proposed key `x_literature`:
  `priors`, `checks`, `kb_index`, `papers_index`) or from the study-lead.
- Full protocol, bands, rules and default tolerances: `references/protocol.md`. How to find and
  extract numbers: `references/finding-and-extracting.md`.

## When to run (gates)

| gate | trigger | what runs |
|---|---|---|
| G0 | a source is cited, downloaded or read for any reason | extract its numbers into the priors table in the same session (EXP-184, EXP-185) |
| G1 | before a relocation, a tomography start or a model registration | model gate on the exact grid the locator reads (EXP-076, AP-03) |
| G2 | after a catalog build, before registration, upload, figures or any downstream build | catalog gate per sub-region, stratum and segment (EXP-041, EXP-049) |
| G3 | before a claim on depth, structure or thermal limits | interpretation priors (EXP-157) |
| escalate | second PI doubt about one quantity; three regions failing one check the same way | stop building; run G1 and G2 in full; trace the shared input (EXP-047, EXP-046) |

## Procedure

**Step 0. Load what exists (always).**
1. Read the priors and checks tables named in the region config. If none exists, create one from
   the schema; never start a second compilation beside an existing one (EXP-202).
2. Search the project record for earlier literature work on the question before reading anew:
   `seismo kb search "<sub-region> depth literature" --index <kb_index> -k 8` and
   `seismo kb search "<prior id or paper>" --index <kb_index> --filter type=decision-log`.
   Read hits at their source path (the index is a snapshot). A new literature gathering is an
   experiment: check its plan with the `experiment-ledger` skill first (EXP-202).
3. `seismo litpriors validate <priors.csv> --checks <checks.csv>`. Fix errors. Read the warnings: missing
   locators, unsettled datums and TODO selections are open work, not noise.

**Step 1 (G0). Find and extract.** Follow `references/finding-and-extracting.md`:
1. Per sub-region and tectonic setting, find local OBS location models, refraction columns,
   OBS relocations with data releases, regional centroids and thermal limits, in that order.
   Search the papers index first:
   `seismo kb search "<setting> <quantity>" --index <papers_index> --filter type=paper-fulltext`
   (use the type label your papers config assigns).
2. Open the source at the hit (PDF page or text lines) and read the number there. Record value,
   spread, datum, population, locator (figure, table, printed page, archive file), source level
   L1-L6 (an abstract dump or a reading note is not full text) and the date the source entered
   the project. Compute statistics yourself from data releases.
3. Numbers and facts only, with full citation and locator. Never copy a passage into a plugin
   file, a report or git.
4. `seismo litpriors debt <priors.csv> --bib <refs.bib>` lists cited works with no row. Each region paper in
   that list is a debt; clear it or write why it has no number.
5. Send the PI one ranked list of missing full texts (most priors firmed up first), early in the
   phase (EXP-189).

**Step 2. Turn numbers into checks.** For each number add a check row: site, metric, selection,
stratum, datum, bound and windows (`references/priors-table.md`). Use the default tolerances of
`references/protocol.md` section 4 unless the PI set others, and write the basis in the prior's
`tolerance_basis`. Union the windows when several local models exist. Mark a prior that was used
to build the model as not independent, and keep one independent prior per sub-region (EXP-065;
protocol section 4). Derive model patches from published columns, never from the target they
must pass (EXP-113).

**Step 3 (G1). Model gate.**
1. `seismo litpriors columns <model.nc> --checks <checks.csv> --surface <topography grid> --out <run>/outputs/lit_model_metrics.csv`
   on the grid the locator reads (convert locator grids to the DESIGN 3.5 NetCDF first).
2. Each value comes with `value_min`, `value_max` over sampling variants (column, seafloor
   source, top-cell handling). A large spread or a seafloor mismatch note means the result
   depends on how water and rock are sampled: inspect before scoring.
3. Score (Step 5). A STOP here means the relocation does not start: fix the model, then rerun G1.
4. Also compare the model's vertical S delay under each OBS with its observed S static or Ps
   delay; stop if the model exceeds the data by more than about 0.2 s at most stations (EXP-127).
5. The gate cannot see forward-code errors. For new or patched forward code, require an
   independent forward check on the production geometry (EXP-128, EXP-081).

**Step 4 (G2). Catalog gate.**
1. Run `seismo depth above-surface` first (skill `depth-reliability`). Above-surface events are a
   computation error to trace, never to clamp (D-B055).
2. Assign units (`seismo region units`), then
   `seismo litpriors catalog <catalog> --checks <checks.csv> --surface <grid> --context <run>/outputs/lit_context.csv --out <run>/outputs/lit_catalog_metrics.csv`
   (`--surface` is not needed when the catalog has a `surface_km` elevation column). Matched-event priors need `--pairs CHECK_ID=pairs.csv` (columns `depth_ours_km`,
   `depth_ref_km` in the check's datum, plus `segment` or other selection columns). Build pairs
   from the reference's data release; state the matching rule and the datum conversion.
3. Every sub-region is scored by segment and by nearest picked station (<= 15 km and > 30 km),
   never only in aggregate (EXP-055). For each reference study, check that its stations are in
   your pick set; where they are not, depths there are model-controlled (EXP-072).

**Step 5. Score and decide.**
1. `seismo litpriors score --checks <checks.csv> --metrics <model metrics> <catalog metrics> --context <context.csv> --parent <parent version metrics> --out <run>/outputs/literature_verdicts.csv --checks-json <run>/checks/literature_checks.json`.
2. Verdicts: **STOP** (S2: a STOP-class prior fails; S3: two STOP-class priors marginal at one
   site in one direction; S4: a model prior fails where most events have no station within
   15 km; S5: a STOP-class prior the parent passed now fails or turns marginal). **WAIT**: a check
   could not run (missing metric, TODO selection, unknown datum); it never counts as a pass.
   **EXPLAIN**: write a tested explanation. **PASS**: record the table with the version.
3. A STOP blocks registration, upload, figures, paper use and downstream builds. Only the PI
   overrides it, by a decision-log entry that names each failing prior and the reason.
4. An explanation names a test and its result (near-station subset passes; relocation in the
   published local model moves the events back; a resolution test shows the cells unresolved and
   the events are excluded). "Poorly constrained" or "unconstrained" is not an explanation
   (EXP-049, EXP-011).
5. E4 (far-only failure) opens only when the near-station subset passes and every model column
   on the paths passes; confirm the neighbouring columns, then rerun with `--e4-confirmed SITE`.
   Otherwise a model-controlled label is a flag in place of a fix (EXP-046).
6. If three or more sub-regions fail in the same direction, stop regional patches and trace the
   shared inputs: start model, forward code, picks, datum, references (EXP-046, AP-06).
7. Never clamp, move, drop or floor events to pass a prior. Bounds are two-sided (EXP-157,
   AP-07).

**Step 6 (G3). Interpretation priors.** Convert depths into physical quantities before any
claim: D90 to temperature with a named cooling model of the local age, depth below the Moho, depth
against the slab and the plate interface. Outside accepted ranges, treat the depths as a
computation error and go back to G1 and G2 (EXP-157, EXP-048).

**Step 7. Record.** In the run directory: the metrics, context and verdict tables, the checks JSON
(the battery and the `html-report` skill read it), the debt list, the coverage table (sources
per sub-region, levels, gaps) and the paywall list. Put the scorecard of every catalog version
against the priors table in that version's README (EXP-074). Copy every open question and
recommendation into the status file with an owner, a test and a deadline (EXP-057, EXP-205).

## Rules (each from the ledger)

| # | rule | ledger |
|---|---|---|
| LP1 | One priors table per region. Add rows; never start a new compilation. | EXP-202 |
| LP2 | A citation without extracted numbers is a debt. Extract at G0, in the same session. | EXP-184, EXP-185 |
| LP3 | Numbers for models and gates come from full text, supplement, thesis or data release. Abstract or secondary sources can only EXPLAIN. Memory never carries a number. Resolve every DOI. | EXP-186, EXP-188 |
| LP4 | Every depth carries its datum (bsl, bsf, station datum). An unknown datum blocks acceptance until settled. | EXP-045, AP-16 |
| LP5 | Sub-regions without a pairable local catalog still get gates from published columns and depth ranges. No reference means "unvalidated", never "passed". | EXP-187, EXP-049, EXP-056 |
| LP6 | Score by sub-region, segment, station stratum and magnitude. An aggregate can hide a 10-15 km bias. | EXP-055, AP-11 |
| LP7 | Check that the reference study's stations are in your pick set. | EXP-072 |
| LP8 | Choose the judge before the scores. Biased references (offshore centroids, land-network catalogs, models of the same family) are context or regression checks, never the primary score. | EXP-065, EXP-066, AP-16 |
| LP9 | Run the model gate before any relocation: slow top, Moho depth and mantle speeds of each unit type (oceanic plate, ridge, transform, shelf and slope over overriding crust), compared from the seafloor. | EXP-076, EXP-062, EXP-088 |
| LP10 | A tested explanation or nothing. Fix the root cause; never patch the symptom. | EXP-049, EXP-046, EXP-036 |
| LP11 | Implausible physics is a computation error. Encode both bounds. | EXP-157, EXP-048 |
| LP12 | At the second PI doubt about one quantity, stop building and run G1 and G2 in full. | EXP-047, AP-19 |
| LP13 | Literature first, compute second. Rank sub-regions by expected bias, not by data convenience. | EXP-194, EXP-255 |
| LP14 | Ask the PI early for the ranked missing full texts. | EXP-189 |
| LP15 | Put method facts from papers (depth trade-offs, picking artefacts, centroid biases) in the table and use them when designing tests. | EXP-192, EXP-191 |
| LP16 | Every hypothesis or recommendation from a literature report gets an owner, a test and a deadline. | EXP-057, EXP-088, EXP-205 |
| LP17 | Map offsets against the model's provenance boundaries; a step at a boundary with shared stations points to the model. | EXP-054 |

## Privacy and copyright

- Paper full text in the papers index is copyrighted-private: quote facts and numbers with a full
  citation and locator in private files; never copy passages into plugin files, git or pages.
- A collaborator's unpublished catalog (and anything derived from it) never enters a priors row,
  a plugin file, git, a public page or an outside service. Use `--filter
  privacy!=private-unpublished` when a search feeds anything that leaves the lab.
- Project content never goes to an outside service. Web searches carry public science terms
  only (no project numbers, names or unpublished results). Never contact authors.

## What this gate does not catch

Forward-code errors (use an independent forward code), path effects for events seen only by
distant stations (sample more than one column per segment), station terms that double-count the
slow top (OBS S-term check), circular priors (independence), and weak priors where no local study
exists (the gate can only EXPLAIN there; say so in the product README). Details:
`references/protocol.md` section 7.
