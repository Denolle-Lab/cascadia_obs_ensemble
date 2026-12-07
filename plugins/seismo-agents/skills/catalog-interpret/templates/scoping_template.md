# Scoping: {{study_id}}

Drafted at: <from `date`>. Catalog version: <version, acceptance status, acceptance document>. Region config and
sign-off: <path>. Decision that opened the study: <D-number or "proposal">.

No test statistic appears in this file. Counts, coverage, data quality, literature, external geometry and power from
counts only (skill `preregister`, step 3). A statistic seen by accident goes into the deviations log of RULES.md.

## 0. Record search (E0)

- Queries run (`seismo kb search ...`, ledger) and the top hits with their source path:
- Has essentially the same test run before? <no | yes: id, result, what is different now>
- New discriminating prediction of this study:
- Earlier PI doubts about the quantity this study uses (count, dates):

## 1. Question and hypotheses

- Question (one sentence):
- H1, H2 (each with a prediction the other does not make):
- Where the hypotheses came from; which numbers were already seen:

## 2. Novelty and published constraints (E1)

| closest prior result | DOI (resolved) | what it already shows | what would be new |
|---|---|---|---|

Per sub-region: published seismicity characteristics and earth-model numbers (rows in the priors table, with datum
and locator). Missing rows added now:

## 3. Inputs and gates (E3)

| input | used? | gate | status for this version and subset | source |
|---|---|---|---|---|
| epicentre, time | | code, origin times, epicentre check | | |
| depth | | depth gates B4-B6, per sub-region | | |
| magnitude | | per-region ML-Mw check (D-B041) | | |
| velocity | | resolution mask, null truth, resolved scale | | |

Known caveats on each input against the effect the claim needs (a larger caveat is a blocker):

## 4. Coverage and counts

| unit | deployment period | events above Mc | tier A-B | depth-reliable (station with an S pick within about 1.5 focal depths, CONSTITUTION B5) | stations per year | busiest-year share | independent catalogs (independent? why) |
|---|---|---|---|---|---|---|---|

## 5. Power from counts and reachability

- Unit of analysis and effective number of blocks (`seismo stats block-n`):
- Minimum detectable effect at these counts (framing.md, section 3):
- Best achievable effect (most favourable labels) against the PASS threshold:
- Can each hypothesis reach SUPPORTS? Can the kill condition be met?
- Depth flip (for depth-relative discriminants): smallest shift that changes the verdict against the validated depth
  error:

## 6. Circularity sketch (E5)

Shared data, model or labels between inputs, outcome and reference, and the planned control for each:

## 7. Decision

GO | NO-GO | REFRAME, with the reason in one sentence and the evidence (file and section). If REFRAME: the new claim.
