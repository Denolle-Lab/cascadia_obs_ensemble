---
name: method-selection
description: Choose a method or code for a seismology task and validate it before trusting its output. Covers picking, association, absolute location, relative relocation, station terms, start and velocity models, tomography, travel-time computation, magnitudes, completeness and b-values, clustering, fault surfaces and focal mechanisms. Reads the methods suitability matrix (129 verdicts from the Cascadia OBS work), audits the source code and its licence, and requires every travel-time forward operator to be checked against an exact solution and an independent code (the ray-tracer lesson). Use before adopting, swapping or reusing a method, code or check; when a code gives a surprising or impossible result; after any change of velocity-model class, grid spacing, node layout, code build or ray-tracing parameter; when choosing the check that will accept a product; and when a licence question comes up.
argument-hint: "<problem or method> [run_dir]"
---
# Method selection and validation

The Cascadia work learned two things the hard way. Offshore, the locator mattered little: three codes agreed in
one model while the model was wrong (EXP-131). And a ray-tracer error passed every test for two weeks because
every test used the same tracer; one night with an independent forward code found it (EXP-081, EXP-091,
EXP-128). So choose methods from evidence, and trust no code until something independent has checked it.

Files:
- `${CLAUDE_SKILL_DIR}/../../knowledge/methods_matrix.md`: verdicts by problem, reasons, licences, costs,
  evidence (D-Bnnn decisions, EXP-nnn ledger entries); the validation ladder (section 4); what common checks
  cannot see (section 5).
- `references/code_audit.md`, `references/forward_check.md`, `references/licences.md`.
- `templates/method_card.md`: the record of one method choice.
- `scripts/forward_check.py`: stress model, geometry, exact 1D reference, comparison (tests:
  `scripts/test_forward_check.py`).

```bash
# matrix: ${CLAUDE_SKILL_DIR}/../../knowledge/methods_matrix.md
# forward check: seismo forward <command>   (write the full command in every Bash call)
```

## Steps

1. **Clock and card.** Run `date`. Copy `templates/method_card.md` into the stage run directory. Fill it as you go.

2. **Name the problem and the claim.** Map the task to a matrix row: P01 absolute depth with sparse OBS
   offshore, P02 dense onshore location, P03 relative relocation, P04 joint Vp/Vs tomography, P05 start and
   velocity models, P06 station terms, P07 offshore magnitudes, P08 completeness and b, P09 clustering and
   sequence statistics, P10 fault surfaces, P11 focal mechanisms and polarities, P12 association, P13 picking and
   pick timing, P14 forward travel times. Write what will be claimed, at what scale, and whether it is absolute
   or relative. Relative codes and relative-fit checks cannot see an offset shared by a cluster (EXP-110,
   EXP-250).

3. **Search the record first.** Run the experiment-ledger search (skill experiment-ledger) for the method and the
   problem, in two phrasings, and `seismo kb search "<method>" --index <dir>` (skill project-memory). If the same
   method was run on the same problem with the same inputs, report that result and do not rerun it (EXP-028,
   EXP-110). If something differs, write what differs.

4. **Read the matrix.** `sed -n '1,/^## 1\./p' ${CLAUDE_SKILL_DIR}/../../knowledge/methods_matrix.md` (how to read), then `grep -n "^### P" ${CLAUDE_SKILL_DIR}/../../knowledge/methods_matrix.md` and read only your
   problem's section; for a check, also sections 4 and 5. Apply the verdict:
   - **suited**: use it, and still run steps 7-8 in your setting.
   - **partly**: use it only under the conditions in its Why column. Copy them into the card, and pair the
     method with a check that sees its stated weakness.
   - **unsuited**: do not use it for this problem. Reopen it only when the stated reason no longer holds (new
     input type, new version, a fix): name what changed and ask the PI. A "do not test again" verdict was
     refuted once because the input changed and no fair rerun followed (matrix P03, GrowClust3D).
   - **untested**: a candidate. It needs steps 5-8 and a head-to-head against the current method on independent
     references before any production use.
   - **Flags**: PRE-FIX means re-validate before reuse; SINGLE means one site or run; CIRCULAR means find an
     independent reference. The table is in the matrix header.
   - **Another region**: a design reason transfers (it is a property of the code or check). A measured offset
     does not: the cell is untested there.
   - **Checks**: pick acceptance checks from "Checks that work". A "check that misleads" never decides. For each
     check, list what it shares with the product (forward code, model, stations, picker, start). Shared parts
     are untested (EXP-129). Inject the error you fear into a copy and confirm the check sees it (EXP-250).

5. **Read the code before the paper** (`references/code_audit.md`): phases inverted jointly, station terms,
   centroid, origin times, free surface, datum, silent drops, hard-coded defaults, hidden bounds, implicit types,
   FORMAT widths, compiler flags, solver stop flags, training sets. Cite file and line (EXP-075, EXP-093,
   EXP-283). Every bound and default becomes an assertion or a count in the stage checks (EXP-296).

6. **Licence** (`references/licences.md`). Check it on disk and record it in the manifest. Restricted code
   (tomoDD and similar) is bring-your-own and never enters git, bundles, containers, deposits or logs. Code with no
   licence file is for internal tests only; the PI decides on permission (EXP-306). A licence limits reuse, not
   suitability.

7. **Validate the forward operator against an exact and an independent solution.** Required for any code that
   predicts travel times, before its first production run, and again after every change of model class, grid
   spacing, node layout, build or ray-tracing parameter, or when the PI doubts it (EXP-230).
   `references/forward_check.md` has the protocol. In short:
   ```bash
   seismo forward stress-model --water <seafloor km> --sediment <km> --out checks/forward/stress_model.csv
   seismo forward geometry --receiver-depth <seafloor km> --out checks/forward/geometry.csv
   seismo forward reference --model checks/forward/stress_model.csv --geometry checks/forward/geometry.csv --flatten \
       --out checks/forward/reference.csv
   # run the candidate code forward-only (no inversion, no station terms) -> checks/forward/candidate.csv
   seismo forward compare --candidate checks/forward/candidate.csv --reference checks/forward/reference.csv \
       --out-dir checks/forward --label "<code version> vs exact 1D, <model>"
   ```
   Repeat on the production model and real source-station paths against an independent code of a different
   algorithm family (eikonal against ray bending), and run the vertical-time and station-surface checks.
   Exit 2 means stop: a difference that trends with distance or depth is a code error, never a station term
   (EXP-081, EXP-084, EXP-094, EXP-128).

8. **Validate the method at the scale of the claim** (matrix section 4, the validation ladder):
   - known truth through the production template: synthetic events with exact times (EXP-016); synthetic swarms
     for relative codes, rejecting codes that move with sub-100 m input shifts (EXP-110);
   - at least one synthetic made with a different forward code than the inversion (EXP-091);
   - code against model: same model, two codes; same code, two models. If codes agree, work on the model
     (EXP-131);
   - a simple published baseline arm (network 1D, published local 1D); stop if the new product is worse than
     the baseline offshore by more than its uncertainty (EXP-065);
   - two or more independent absolute reference types, scored by segment and by nearest-station distance
     (EXP-069);
   - solver stop flags (EXP-002), nodes at code bounds (EXP-093), the numerical noise floor (EXP-118), physical
     assertions in every writer (EXP-116), worst-case samples next to medians (EXP-228);
   - learned classifiers: pure-noise windows, filter variants and training-set overlap (EXP-008, EXP-004);
   - held-out tests: recompute every start without the held-out stations (EXP-117).

9. **Cheap before costly.** Before a run longer than about one core-day, run the cheapest check that could
   change the decision. No ensemble or uncertainty campaign before the mean product passes external validation
   (EXP-092, EXP-028).

10. **Record and propose.** Finish the card: choice, conditions, checks, evidence paths. Record the outcome in the
    experiment ledger (skill experiment-ledger), failures included. Register each workaround with the constraint
    behind it and its reopen trigger (EXP-212). Propose the decision; only the PI adopts it. If a verdict should
    change, fill the card's "Matrix update proposal"; do not edit the matrix yourself.

## Stop rules

| when | do | ledger |
|---|---|---|
| the forward check fails on a distance or depth trend | stop; fix the code or its settings; rebuild every correction made with the old code; list downstream products | EXP-081, EXP-084, EXP-133 |
| someone proposes to absorb a code-minus-reference difference into station terms | refuse unless it is flat with distance and depth and its cause is written down | EXP-084, EXP-226 |
| only runs that share a forward code, model, start or correction agree | that is one result; add a run that shares none of them | EXP-129 |
| a check cannot detect the injected error | choose another check | EXP-250 |
| several method or model variants miss an independent reference by the same amount | stop tuning; look for the shared component | EXP-066 |
| a bug is fixed | check results the bug could not have touched before calling it the cause | EXP-073 |
| a code has no licence or an unknown one | internal tests only; tell the PI | EXP-306 |
| the constraint behind a workaround changes | reopen every workaround that cites it, in the same session | EXP-212 |
| the PI doubts a component | retest it with an independent method over the full production range before answering | EXP-230 |

## Scope and privacy

This skill chooses and validates methods. Building a catalog step by step is skill catalog-build, accepting one is
catalog-validate and depth-reliability, literature priors are literature-priors, and loop-breaking is
experiment-ledger. Matrix cells marked † rest partly on a collaborator's unpublished catalog: use their verdict
and reason, never try to rebuild their numbers, and never add private numbers to the matrix. Method cards hold
project data and stay in the run directory.
