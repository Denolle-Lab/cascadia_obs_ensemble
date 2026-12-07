## A. Catalog-interpretation addendum (fill before the registering commit)

Paste this section into RULES.md after section 8 and fill it before `prereg stamp`. It records what the
`catalog-interpret` skill requires on top of the preregister template (EXP-174, EXP-263).

### A1. Frozen inputs

| input | version or file | sha256 or md5 | acceptance document and its verdict for this use |
|---|---|---|---|
| catalog | | | |
| segment or unit file (after a map review by the PI) | | | |
| velocity model and resolution mask (if used) | | | |
| magnitude table and its per-region ML-Mw check (if used) | | | |
| offsets table against independent references (for C5) | | | |

If the primary catalog is withdrawn before the run, the PI re-declares the primary catalog and its gate in writing
before any real-data statistic (Tree E9).

### A2. Origin of each hypothesis

| hypothesis | where it came from | numbers already seen | label |
|---|---|---|---|
| H1 | | | confirmatory / known before registration (EXP-162) |

### A3. Claim inputs

| statistic | inputs (epicentre, time, depth, magnitude, velocity) | gate each input passed | depth flip shift (km) against validated depth error (km) |
|---|---|---|---|

### A4. Systematic-bias controls (registered now, EXP-160)

- Depth: `interpret_tools.py depth-sensitivity` with the frozen offsets table (median and worst case per unit and
  nearest-station class), uniform shifts <list>, random draws <n>; decision: a verdict that changes under the median
  offset is reported as invalidated by input; under the worst case only, as conditional.
- Magnitude: Mc from two methods and results at Mc + 0.3; comparisons across segments only where the ML-Mw check
  passed.
- Catalog versions: the statistic is also computed on <versions>; a verdict that differs is reported as
  version-dependent.

### A5. Synthetic studies through the exact analysis code

| study | generator and settings | n catalogs | result needed before real data |
|---|---|---|---|
| null (no planted signal) | | | false-positive rate at the nominal level (EXP-177) |
| planted truth for H1 | | | SUPPORTS reachable for H1 at the real sizes (EXP-179) |
| planted truth for H2 | | | SUPPORTS reachable for H2 at the real sizes |
| each control at its own sample size | | | calibrated like the primary (EXP-178) |

### A6. Reviews before the commit

| reviewer lens | who (fresh agent or person) | must show | outcome |
|---|---|---|---|
| circularity | | any shared data, model or labels (circularity.md) | |
| domain | | physical plausibility of each prediction; published constraints | |
| statistics | | that the test can reject either hypothesis at the real sizes (EXP-176); seeds, sidedness, threshold origins (EXP-266) | |

### A7. Amendments

Every change after any interim look, including a look at synthetic results, is an amendment with date, reason and
both versions kept and reported (EXP-180).
