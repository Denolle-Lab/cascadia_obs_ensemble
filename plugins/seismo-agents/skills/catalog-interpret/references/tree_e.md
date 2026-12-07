# Decision tree E: interpreting a catalog for a scientific question

Entry: a question and a catalog version. Exit: a claim with its inputs, catalog version and test, or a recorded NO-GO.

Rebuilt from the Cascadia OBS ensemble work (2026-09 to 2026-12). Every node cites the ledger entry (EXP-nnn) or
decision (D-Bnnn) that supports it. The lesson and rule of each EXP id are in `ledger_rules.md`. Thresholds marked
"(proposed)" come from the distillation, not from a PI decision.

```mermaid
flowchart TD
    E0["E0 Search the record: same test run before?<br/>EXP-123 EXP-047"] --> E1
    E1["E1 Question, novelty search, published constraints per sub-region<br/>D-B036 EXP-190 EXP-187"] --> E2{"E2 Scoping report: coverage, reliable count, power, novelty?<br/>EXP-166 EXP-171"}
    E2 -->|"insufficient"| E2x["NO-GO or reframe; record it<br/>EXP-171 EXP-173"]
    E2 -->|"sufficient"| E3{"E3 Which inputs does the claim use?<br/>EXP-142"}
    E3 -->|"epicentres and times only"| E5
    E3 -->|"depths"| E3a{"Version and subset passed the depth gates?<br/>D-B121"}
    E3a -->|"no"| E3x["Wait, or restrict to validated subsets<br/>EXP-157 EXP-175"]
    E3a -->|"yes"| E4
    E3 -->|"magnitudes"| E3b["Across segments: per-region ML-Mw check first; within a segment: state the limit<br/>D-B041 EXP-144"]
    E3 -->|"velocities"| E3c["Inside resolution masks, at a resolved scale, with a null truth<br/>D-B112 EXP-153"]
    E3b --> E4
    E3c --> E4
    E4{"E4 Physically plausible?<br/>EXP-157 EXP-151"} -->|"no"| E4x["Computation error: back to catalog validation<br/>EXP-062"]
    E4 -->|"yes"| E5{"E5 Free of circularity?<br/>EXP-167 EXP-065 EXP-263"}
    E5 -->|"no"| E5x["Redesign with a null truth or an independent reference, or call it descriptive"]
    E5 -->|"yes"| E6["E6 Preregister: rules, synthetic power, reachability, frozen inputs<br/>D-B123 EXP-176 EXP-177"]
    E6 --> E7{"E7 Testable at this catalog size?<br/>EXP-179 EXP-143"}
    E7 -->|"no"| E7x["Change the claim, not the threshold; descriptive only"]
    E7 -->|"yes"| E8["E8 Bias propagation and sensitivity<br/>EXP-262 EXP-135 EXP-155"]
    E8 --> E9["E9 Run on every catalog version; tag claims<br/>EXP-204 EXP-142"]
    E9 --> E10["E10 Skeptic with a new test; maps to the PI; science-first report<br/>EXP-238 EXP-208 D-B124"]
```

## E0. Search the record

- Search the project memory and the experiment ledger for the question and the method (skill `project-memory`).
  Repeats recorded here: in-situ Vp/Vs as a fluid indicator tried three times without a feasibility pilot (EXP-143);
  fault surfaces refit three times (EXP-140); a pilot rerun four times in 17 hours (EXP-123).
- Count the PI's earlier doubts about the quantity the claim uses. The PI doubted the offshore depths about nine times
  between 11-23 and 12-07 before a root-cause hunt ran (EXP-047). At the second doubt, stop and compare with published
  studies and independent catalogs region by region.

## E1. Question, novelty and published constraints

- Search the literature for prior results before framing anything (EXP-190).
  - "First plate-wide local-earthquake tomography" was not first: a plate-wide Pn study from local earthquakes existed,
    and a placeholder cited a paper that does not exist (D-B036; EXP-096).
  - The hot/cold swarm-share split repeats a published global classification (Zaliapin & Ben-Zion 2016,
    doi:10.1093/gji/ggw300; EXP-161). The Blanco-bends idea was already published (EXP-170).
- Collect, per sub-region, the published seismicity characteristics and earth-model numbers with their datum and page
  (`literature_context.md`). The PI's diagnosis (2026-12-07): common sense was lost because the work stopped
  cross-validating against full-text publications, where both earth models and seismicity characteristics showed the
  events were too deep (EXP-187, EXP-185).

## E2. Scoping report before any test

- Cover: coverage per unit and deployment period, the depth-reliable count, a quick power bound at the actual sizes,
  the best achievable effect, which verdicts are reachable, and novelty. The power bound is a minimum detectable effect
  from counts per segment against a stated effect size; the calibrated power study is E6, and E7 reads it.
  On 12-05 the counts were known when a paper title was adopted, but the power was not (D-B121).
- Insufficient: NO-GO or reframe, and record it.
  - Plate ends: NO-GO, because none of the 232 interior events had a reliable depth (EXP-171).
  - Ridge styles: only one ridge segment was well covered; the comparison moved to external catalogs (EXP-172).
  - A fault-end cluster: paused, because a 3 km depth error would flip the verdict (EXP-173).
  - Blanco bends: PASS was unreachable by design (EXP-170).
- Template: `../templates/scoping_template.md`. How to frame the question: `framing.md`.

## E3. Which inputs does the claim use?

Write them down with the catalog version (`../templates/claims_register.csv`).

- **Epicentres and times only.** May proceed on a catalog that passed the code and origin-time checks and an
  epicentre check (epicentres against ComCat and OBS catalogs; segment assignment stable across versions, EXP-163).
  The swarm-share split and the redrawn plate boundaries survived every catalog version (EXP-161, EXP-164, EXP-142).
- **Depths.** Only on a version and subset that passed the depth gates: start and nearest-station independence,
  per-sub-region independent references, every chain step moving toward the references (catalog validation, gates
  B4-B6; D-B121). Every depth claim on v6.1 failed, was withdrawn or is paused (EXP-142, EXP-157, EXP-175).
- **Magnitudes.** Comparisons across segments (b, Mc, moment sums) need the per-region ML-Mw check on matched events
  first (D-B041; EXP-144). Tests within one segment whose nulls resample that segment's own magnitudes may proceed
  with a stated magnitude limit when the check cannot be made (no moment tensors in the segment).
- **Velocities.** Only inside resolution masks, with a null truth (D-B037, D-B112), and only when the target feature
  is larger than the checkerboard-resolved cell at that place (EXP-153).
- **Caveat against effect.** A known caveat on an input larger than the effect under study is a blocker, not a paper
  limitation (EXP-262). Compare caveats with the claim type (depth, magnitude, epicentre), not with a paper framing,
  which changed about eight times in 14 days (EXP-203).

## E4. Is the result physically plausible?

Convert the result into physics: temperature at D90, depth against the slab top or the Moho, plate age.

- Implausible results that were read as discoveries (EXP-157, EXP-151, EXP-048):
  - brittle-base temperatures of 1064-1321 C;
  - a plate that would need to be about 15 Myr old against a 4.5 Myr grid age;
  - fault surfaces at 30-60 km; a swarm 30 km below the slab top flagged "ok" by its formal errors;
  - 20-30 km Gorda depths, beyond the published seismogenic limit of a plate about 5 Myr old, explained as a new
    deep process. Mantle earthquakes as such are normal in young oceanic plates; the depths were the error.
- Depth peaks at the locator's grid spacing are artefacts until shown otherwise (EXP-146).
- An impossible result is a computation error: go back to catalog validation (D-B119; EXP-062). Plausibility gates
  are two-sided: events above the surface were a hard gate from 11-24, events tens of km below the brittle limit had
  none until 11-30 (EXP-211).
- External physical data (plate age, heat flow, Moho depth) are the cheapest sanity check; use them as limits before
  using them as predictors (EXP-165).

## E5. Is the test free of circularity?

Four sources were met here (EXP-167), plus two more:
- a synthetic truth that carries the contrast shows only "recoverable if real"; a null truth is needed (D-B112;
  EXP-122);
- a reference built with a similar model agrees by construction (EXP-065);
- hypotheses drawn from the same data, with numbers already known at registration (EXP-162, EXP-263);
- references that share stations or pickers with the catalog (EXP-043);
- seismicity depth compared with a velocity level of the model that located it (EXP-158);
- covariate classes coded from papers that used the seismicity under test (EXP-266).
Details and the control for each: `circularity.md`.

## E6. Preregister

These practices caught a powerless test, two code bugs that raised a false-positive rate from 0.06 to 0.25, and
uncalibrated controls, all before any real data (D-B123, D-B127; EXP-176, EXP-177, EXP-178, EXP-266, EXP-270):
- rules written, reviewed by adversaries and committed before any number (skill `preregister`);
- synthetic catalogs with planted truth, for power and false-positive rates, through the exact analysis code;
- every verdict reachable, for each hypothesis (EXP-179);
- controls calibrated at their own sample size (EXP-178);
- frozen inputs: the catalog version with its acceptance report, and the segment file md5. Segments changed after two
  studies were registered (EXP-163);
- amendments after any interim look disclosed, with both versions kept (EXP-180).
Pre-registration protects the design. It cannot rescue biased inputs or make an exploratory hypothesis confirmatory
(EXP-263). Addendum to RULES.md: `../templates/rules_addendum.md`.

## E7. Is the hypothesis testable at this catalog size?

Read the answer from the power study.
- The cascade hypothesis could not be supported at v6.1 sizes: a cold segment of 250-460 events needs p >= 0.87-0.95
  (EXP-179). In-situ Vp/Vs was not testable with 27 families (EXP-143).
- Not testable: change the claim, not the threshold. Report it as descriptive. Pilot fragile measurements on a few
  cases first (EXP-143, EXP-140).

## E8. Bias propagation

- Propagate measured depth offsets against independent catalogs (median and worst case, by nearest-station class)
  through the full test (rule C5; EXP-262). For depth-relative-to-interface discriminants, compute the depth error that
  flips the verdict first (EXP-173).
- The moving array shapes Mc and rates: per deployment period (D-B111; EXP-135, EXP-138, EXP-182).
- Non-earthquakes are flagged and excluded in one loader (EXP-039).
- Mc is fragile: two methods, and results at Mc + 0.3 (EXP-155).
- Families shift between versions: claims only for families above a stable size (D-B111; EXP-154).
Details: `sensitivity.md`.

## E9. Run every claim on every catalog version, and tag it

- Withdrawing a version then downgrades the dependent claims at once (EXP-142).
- If the primary catalog is withdrawn, or never arrives, before the run, re-declare the primary catalog and its gate in
  writing, as a PI decision, before any real-data statistic (the cascade tests were tied to v6.2, D-B123).
- Interpretation chased six catalog states in 16 days and about eight paper framings in 14 days (EXP-204, EXP-203).
  A full analysis program run on a version about to change (16 of 88 claims refuted, superseded the next day) spent
  the verification cost twice (EXP-145).

## E10. Verification and reporting

- A skeptic runs a new test: a control, an ablation, another solver (EXP-238). Independent verifiers changed about two
  in five analyst claims (EXP-237).
- Counts, not quantifiers such as "all" or "every" (EXP-149, EXP-240).
- Show maps to the PI before scoring; one map look caught a segment error the rule missed (EXP-163, EXP-208).
- Lead reports with the science (D-B124; EXP-264).
- Choose the framing after acceptance, or on a depth-free lead. Apply the pre-agreed decision rule, or amend it in
  writing (EXP-265, EXP-203).
- Headline figures only after the claim passes its gate (EXP-168).
- Report verdicts in the vocabulary of `verdicts.md`.

Confidence: high. Every node is a check that caught, or would have caught, a failure recorded in the ledger.
The rerun and framing limits used in the stop rules are proposals and were never tested as rules.
