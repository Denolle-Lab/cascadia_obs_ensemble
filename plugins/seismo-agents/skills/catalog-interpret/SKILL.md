---
name: catalog-interpret
description: Interpret an earthquake catalog for a science question without being fooled by the catalog. Frames a question that can be tested at the catalog's size, decides which inputs a claim may use (epicentres and times, depths, magnitudes, velocities), converts results into physics and checks them against published constraints, removes circularity, preregisters, propagates catalog-version and depth-bias sensitivity, and reports honestly when a catalog bias may invalidate a test. Use whenever a hypothesis, paper framing, headline figure, manuscript bullet or apparent discovery rests on catalog numbers (depth limits and isotherms, swarms versus mainshock-aftershock sequences, b-values and Mc, clustering, migration, precursors, fault surfaces, seismicity against velocity structure), and whenever a catalog version changes or is withdrawn and existing claims must be re-checked. Not for building or accepting the catalog itself.
argument-hint: "<study_dir> <question> <catalog_version>"
---
# Interpret a catalog for a science question (decision tree E)

Why this order. In the Cascadia work, the claims built on epicentres and times survived every catalog version; the
claims that needed offshore depths failed, were withdrawn or are paused (EXP-142). A depth-limit headline implied
brittle-base temperatures of 1064-1321 C and was still pursued as a finding (EXP-157). Interpretation chased six
catalog states and about eight paper framings in two weeks (EXP-204, EXP-203). Each step below is a check that
caught, or would have caught, one of those failures. The tree, its evidence and the branches are in
`references/tree_e.md`; the lesson and rule behind every EXP id are in `references/ledger_rules.md` (full entries:
`${CLAUDE_SKILL_DIR}/../../knowledge/ledger_public.jsonl`).

Before you start: load `seismo-rules` (the constitution). Work in `<runs_root>/<region_id>/<study_id>/interpret/`
(docs/DESIGN.md 3.1) and keep every output there. Tools: the `seismo` command (skill `seismo-tools`) and this
skill's script, run through the plugin launcher (write the full command in every Bash call; shell variables do not
survive between calls):

```bash
seismo interpret --help        # claims-check, claims-downgrade, lint, thermal-point, thermal-d90, depth-sensitivity
```

Without pixi, any Python 3.10+ with numpy, pandas and scipy runs the script (it finds `lib/` itself). Its tests:
`pixi run --manifest-path ${CLAUDE_SKILL_DIR}/../../pixi.toml pytest -q ${CLAUDE_SKILL_DIR}/scripts`.

| output | step |
|---|---|
| `scoping.md` (from `templates/scoping_template.md`) | E0-E2 |
| `claims_register.csv` (from `templates/claims_register.csv`) | E3, E9 |
| `plausibility/` (thermal and literature checks) | E4 |
| `circularity.md` | E5 |
| `RULES.md` with the addendum (`templates/rules_addendum.md`) | E6-E7 |
| `sensitivity/` (depth-sensitivity JSON, version matrix) | E8-E9 |
| `claims.json`, `report.html`, `escalation.md` if any | E10 |

## Steps

**E0. Search the record first.** `seismo kb search "<question>"` and `"<method>"` (skill `project-memory`), and the
experiment ledger (skill `experiment-ledger`). If the same test already ran and nothing material changed, report
that result; do not rerun it. Otherwise write the new discriminating prediction in `scoping.md` (EXP-123, EXP-143).
Count earlier PI doubts about the quantity you will use: at the second, stop and escalate (EXP-047).

**E1. Novelty and literature, before any framing.** Search for the hypothesis itself and list the closest prior
results and what would be new (EXP-190, EXP-170). Resolve every DOI (EXP-188; rule E1). For each sub-region the claim
touches, collect the published seismicity characteristics (depth range or D90, centroids, mechanisms, swarm
behaviour) and earth-model numbers (Moho, slab top, plate age, thermal model) with datum and page or table. These are
the external check on the catalog, not only framing (EXP-187, EXP-185). Procedure: `references/literature_context.md`.

**E2. Scoping report, no test statistic.** Fill `templates/scoping_template.md`: events per unit, tier and deployment
period; the depth-reliable count (`seismo depth model-controlled`; share of events with a station with an S pick
within about 1.5 focal depths, CONSTITUTION B5); independent catalogs and how independent they are; a minimum detectable effect from
counts; the best achievable effect; which verdicts are reachable; novelty. Decide GO, NO-GO or REFRAME and record it
(EXP-166, EXP-171, EXP-172). Framing a testable question: `references/framing.md`.

**E3. Tag the inputs of every claim.** One row per claim and catalog version in `claims_register.csv`, with its inputs
(epicentre, time, depth, magnitude, velocity, ...) and the gate each input passed (EXP-142). Then:
- epicentres and times: may proceed on a catalog that passed the code, origin-time and epicentre checks (EXP-161,
  EXP-164);
- depths: only on a version and subset that passed the depth gates (skills `catalog-validate`,
  gates B4-B6, and `depth-reliability`). Otherwise wait, or restrict to validated subsets (EXP-262, EXP-044);
- magnitudes across segments (b, Mc, moment sums): a per-region ML-Mw check on matched events first (D-B041;
  EXP-144, EXP-150). Within one segment: state the magnitude limit;
- velocities: only inside resolution masks, at a target size the model resolves, with a null truth (EXP-153,
  EXP-158).
Compare each known caveat on an input with the effect the claim needs. A caveat larger than the effect is a blocker,
not a limitation (EXP-262). Run `seismo interpret claims-check claims_register.csv`.

**E4. Convert the result into physics and check it is possible.** Before reading any depth result as structure, use
the physics of each unit type (the region config's `tectonic_units`):
- oceanic plates: temperature at the base of seismicity, `seismo interpret thermal-d90 <catalog> --age-col <c>
  --seafloor-col <c> --group-col unit --region-config <region.yaml> --near-km 15 [--sediment-col <c>] [--bounds
  bounds.csv]` (prior P-PHYS-03: pass <= 700 C, hard <= 800 C; above 1000 C under every cooling model is beyond any
  brittle limit) (EXP-157, EXP-165). Half-space and plate cooling are model-dependent (McKenzie et al. 2005); where
  a published D90 for the unit exists (`--bounds`), it governs. With an undocumented depth datum, add `--datum both`
  and carry both readings (rule B7; EXP-045);
- ridges, transforms, slabs and crustal units: the tool reports them not_applicable with the bound to use instead
  (a ridge's published D90 window, which depends on spreading rate and on an imaged magma lens; a transform thermal
  model; a published intraslab depth range below the slab top; a crustal limit of about 350-450 C or local D90
  priors);
- depth against the unit's isotherm or published seismogenic limit, from E1. The Moho and the slab top are not
  deep bounds: young oceanic plates have mantle earthquakes and intraslab events lie below the slab top
  (EXP-151, EXP-048);
- depth peaks at the locator's grid spacing (histogram finer than the grid) (EXP-146);
- disagreement with the published seismicity characteristics of E1.
Bounds are two-sided (EXP-211). Outside them: stop. It is a computation error until a tested statement says otherwise.
Open a catalog-error ticket for the depth-reliability or catalog-validate stage; never move, clamp or drop events, and
never explain it as new geology (EXP-151; rule A1).

**E5. Remove circularity.** In `circularity.md`, list for each test the data, model and labels that built its inputs
and its outcome. Shared parts seen here: a synthetic truth that carries the contrast, a reference built with a similar
model, hypotheses drawn from the same data, references sharing stations or pickers, event depths compared with a level
of the model that located them, covariates coded from papers that used the same seismicity (EXP-167, EXP-122,
EXP-065, EXP-043, EXP-158, EXP-266). Break each link with a control (null truth with an independent forward,
relocation in an independent model, independent labels, shuffled catalogs) or label the result descriptive.
Checklist: `references/circularity.md`.

**E6. Preregister.** Run the `preregister` skill and fill `templates/rules_addendum.md` into RULES.md before the
commit (EXP-174, EXP-263):
- frozen inputs: catalog version with its acceptance report, segment file md5 after a map review (EXP-163);
- where each hypothesis came from, and "known before registration" where its numbers were seen (EXP-162);
- a systematic depth-bias control in the registered design of every depth test (EXP-160);
- three fresh reviewers (circularity, domain, statistics), one of them trying to show the test cannot reject either
  hypothesis (EXP-176);
- synthetic catalogs through the exact analysis code: null catalogs give the false-positive rate (EXP-177), planted
  truth for each hypothesis shows every verdict is reachable (EXP-179, EXP-270);
- every control calibrated at its own sample size (EXP-178); seeds (`seismo stats seed-spread`, EXP-159); blocks at the
  correlation scale (`seismo stats block-n`).

**E7. Is it testable at this catalog size?** Read the answer from the power study. If a hypothesis cannot be supported
at the real sizes: change the claim, not the threshold; report it as descriptive, and write "not rejected", never
"supported" (EXP-179). Pilot fragile measurements on three cases before planning a study on them (EXP-143).

**E8. Propagate the catalog's biases.** Get measured offsets against independent references per unit and
nearest-station class (median and worst case) from the validation stage, then
`seismo interpret depth-sensitivity <catalog> --cmd "<registered command with {catalog}>" --category-key <verdict key> --work-dir
sensitivity/<test> --offsets offsets.csv --group-cols unit,dist_class --dist-edges 15,30 --validated-error-km <e>`
(rule C5; EXP-262, EXP-173, EXP-250). Also: Mc per deployment period and region (EXP-135), two Mc methods and a test
at Mc + 0.3 (EXP-155), non-earthquakes excluded in one loader (EXP-039), families only above a size stable across
versions (EXP-154), no link shorter than an event's location error (EXP-148), migration only from relative
relocations (EXP-141). Details: `references/sensitivity.md`.

**E9. Run every claim on every catalog version, and keep the tags.** Rerun on the primary and every sensitivity
version; `seismo interpret claims-check claims_register.csv --versions <list>`. When a version or an input is withdrawn,
downgrade every dependent claim at once: `seismo interpret claims-downgrade claims_register.csv --version <v> --input depth
--reason "<decision id>" --out claims_register_<date>.csv` (EXP-142). If the primary catalog is withdrawn before the
run, the PI re-declares the primary catalog and its gate in writing before any real-data statistic (D-B123). Choose
the paper framing after acceptance, or lead with depth-free results (EXP-203).

**E10. Verify and report.** Hand the result to the `verify` skill; the skeptic must run a new test, not only recompute
(EXP-238). Show maps to the PI before scoring (EXP-163, EXP-208). Run `seismo interpret lint` on every report and bullet file:
counts, not "all" or "every" (EXP-149, EXP-240). Lead with the science (EXP-264). Tag every manuscript statement
known (report and number) or pending (EXP-181). Apply the pre-agreed decision rule, or amend it in writing (EXP-265).
Draft headline figures only after the claim passes its gate (EXP-168). Write `claims.json` for the `html-report`
skill. Verdict words and the report template for a test that a catalog bias may invalidate:
`references/verdicts.md`.

## Stop and escalate

Stop launching work, write `escalation.md` (one question, options, evidence, cost, irreversible choices marked, a
recommendation that names the external checks behind it; EXP-233) and hand it to the study-lead for the PI when:
- the same test is already in the ledger and nothing material changed (E0; EXP-123);
- the PI doubts the same quantity a second time (EXP-047);
- a result is physically impossible (E4; EXP-157);
- the catalog version changes under a running study, or a third paper framing is proposed within two weeks
  (threshold proposed; EXP-204, EXP-203);
- a gate failed and someone proposes turning it into a stated limitation (EXP-058, EXP-262).

## Reference files

- `references/tree_e.md`: decision tree E with the evidence for every node and the Cascadia outcomes.
- `references/framing.md`: testable questions at catalog size, power from counts, NO-GO examples, depth-free
  diagnostics first.
- `references/sensitivity.md`: error budget, catalog-version matrix, depth-bias propagation, magnitude and Mc
  sensitivity.
- `references/circularity.md`: the sources of circularity met here and the control that breaks each.
- `references/literature_context.md`: literature as framing and as the external check; physics conversions; priors.
- `references/verdicts.md`: verdict vocabulary; what to write when a catalog bias may invalidate a test.
- `references/worked_cases.md`: ten Cascadia cases and the node that stops each.
- `references/ledger_rules.md`: every EXP id cited here, with its outcome, lesson and rule.
