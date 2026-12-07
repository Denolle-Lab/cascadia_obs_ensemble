# Build plan: <catalog name> (<study_id>)

Written at: <from `date`>. Author: <agent>. Region config: <path> (signed off: yes | no, draft only).

## 1. Question
- What this build must answer or produce:
- The decision that depends on it:

## 2. What was tried before (step A0)
Searches run (`seismo kb search ...`, ledger, decision log), with the ids found:

| id | what was run | outcome | what is different now |
|---|---|---|---|

If nothing material differs from an earlier run, stop here and report the earlier result.

## 3. Discriminating prediction
- Expected result, with numbers:
- Result that would make us stop or change course:
- Rerun counter for this arm (stop after two reruns that did not change the decision, proposed): 0

## 4. Cheapest decisive check first
- Check:
- Cost:
- Result (fill before the main run):

## 5. Compute
- Estimate, measured at the production worker count (time, core-h, peak memory per worker):
- Frozen code (commit or copy path):
- Output root (one explicit path; production roots read-only during tests):

## 6. Inputs
| input | path | version | sha256 | licence | depth datum |
|---|---|---|---|---|---|

## 7. References wired into the scorecard
| reference | type | datum | stations, picker, model | independent of this build? | events per sub-region |
|---|---|---|---|---|---|

## 8. Gates
See `gates.yaml`. Every gate is blocking unless marked advisory here, with the reason.

## 9. Open defects that this build depends on
See `defect_register.csv`. A step that depends on an open item does not start.
