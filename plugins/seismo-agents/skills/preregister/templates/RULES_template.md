# Pre-registration: {{study}}

This file is registered when it is committed to git before any result file exists (rule C1,
lesson L087). Fill every section, run `prereg stamp <this file>` to write `registered_at` from
the clock, then commit this file alone. After that commit, do not edit sections 1 to 8: record
every change, and every output that was not registered, in section 9.
`prereg check <repo> <this file> "<results glob>"` verifies the order and the registered outputs.

- Study id: {{study}}
- Drafted at: {{created_at}} (from the clock)
- Region config and its sign-off:
- Decision id that opened the study:

## 1. Question

{{question}}

## 2. Hypotheses and discriminating predictions

Each hypothesis needs a prediction that the others do not make. A prediction shared by all
hypotheses cannot decide between them.

| id | hypothesis | prediction if true | prediction under the alternatives | observable that separates them |
|---|---|---|---|---|
| H0 | | | | |
| H1 | | | | |

## 3. Data and units fixed in advance

- Catalogs and models (path, version, sha256):
- Unit of analysis (event, block, profile, node, tectonic unit) and how units are defined:
- Inclusion and exclusion rules, decided now:
- Depth datum, and the depth-reliability filter (model-controlled depths excluded, rule B5):
- Region of interest and resolution mask (interpret only inside the resolution, rule E4):
- Spatial correlation length or resolution scale used for blocking (rule C2):

## 4. Primary statistic and how it is computed

- Statistic id: S1
- Definition (formula, units, sign convention):
- Script and exact command (path, code commit at registration):
- Null distribution and how it is built (block permutation or bootstrap at the correlation
  scale, rule C2; null-truth inversion with the same geometry, rule C4):
- Seeds and number of realisations; required stability across seeds (`stats seed-spread`, C3):
- Secondary statistics, each with an id (S2, S3, ...). Anything not listed here is post hoc:

## 5. Decision table

Thresholds are fixed here and are not changed after any statistic is seen.

| outcome | condition | threshold | consequence |
|---|---|---|---|
| pass (supports H1) | | | |
| kill (rejects H1) | | | |
| inconclusive | | | |

The outcome is inconclusive by rule when the effective number of independent blocks is below 10,
when a control fails, or when the answer changes with the seed.

## 6. Controls

- Null-truth or synthetic control with the same data geometry (C4):
- Propagation of measured depth offsets against independent catalogs, median and worst case (C5):
- Held-out arms computed without the held-out data (C6):
- Self-pairs removed from nearest-neighbour results, asserted by `stats self-pairs` (C7):
- Negative control (a unit or period where no effect is expected):

## 7. Power from counts

Use counts, coverage and geometry only; no test statistic.

- Number of units and effective number of independent blocks (`stats block-n`):
- Smallest effect detectable at the chosen alpha with that n_eff:
- Expected outcome if the effect is absent:

## 8. Registered outputs (machine-readable)

`registered_outputs` lists result files (paths relative to this file's directory, globs allowed)
and statistic ids. Entries may be strings (paths) or mappings with `path` and/or `statistic`.
`registered_at` is written by `prereg stamp` just before the registering commit.

```yaml registered
study: {{study_json}}
question: {{question_json}}
registered_at: null
registered_outputs:
  - path: results/primary_statistic.json
    statistic: S1
  - results/null_distribution.csv
```

## 9. Deviations log

Append only. Every change to this file after registration needs a new entry here, in the same
commit. `kind` is `deviation` (decided without seeing a test statistic) or `post_hoc` (decided
after). List every result file that was not registered under `post_hoc_outputs`.

```yaml deviations
deviations: []
#  - id: DEV-001
#    date: "<from date>"
#    kind: deviation
#    change: ""
#    reason: ""
#    affects: []
post_hoc_outputs: []
```
