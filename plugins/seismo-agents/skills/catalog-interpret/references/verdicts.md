# Verdicts, and what to write when a catalog bias may invalidate a test

## 1. Verdict vocabulary (column `verdict` of `claims_register.csv`)

| verdict | use when | never use for |
|---|---|---|
| supports | a registered test passed its decision rule, every input passed its gate, controls passed, stable across seeds and versions | a descriptive or post hoc result (EXP-162) |
| rejects | a registered test met its kill condition under the same conditions | an underpowered non-detection |
| not_rejected | the test could not reject the hypothesis, and synthetic draws showed it could not have supported it either | "supports" (EXP-179) |
| inconclusive | the decision rule says inconclusive (too few blocks, a control failed, the answer changes with the seed) | "negative" or "no effect" (EXP-181) |
| not_testable | the power study shows no verdict is reachable at the real sizes | a reason to lower the threshold (Tree E7) |
| invalidated_by_input | the verdict changes under the measured bias of an input, or an input failed its gate after the run | a stated limitation (EXP-262) |
| pending | an input has not passed its gate yet (for example the catalog version awaits acceptance) | a known result (EXP-175) |
| descriptive | no registered test, a post hoc look, or hypotheses known before registration | evidence for a mechanism |

The register also carries `status`: known (with the source table or page and the number) or pending (with the stage
and decision that will supply it) (D-B129; EXP-181).

## 2. When a catalog bias may invalidate the test

Decide from the depth-sensitivity run (sensitivity.md, section 2) and the gates of E3:

| situation | verdict to give | can claim | cannot claim |
|---|---|---|---|
| bias measured; verdict unchanged under the median and worst offsets; flipping shift larger than the validated error | the test's verdict | the result, with the sensitivity line | nothing extra |
| unchanged under the median, changed under the worst case | the verdict, labelled conditional | the result where the near-station subset or validated sub-regions carry it | the unconditional result |
| changed under the median offset | invalidated_by_input | that the test cannot decide with this catalog | the result, in either direction |
| bias not measured (no independent reference in the sub-region) | pending, or descriptive if run anyway | what the depth-free part shows | anything that depends on depths there (EXP-156, EXP-056) |
| a known caveat larger than the effect | blocker: do not run, or invalidated_by_input | that the catalog must be fixed first | the result as a "limitation" (EXP-262) |
| a physically impossible value | no verdict; computation-error ticket | that the catalog failed a plausibility gate | any geology from the impossible values (EXP-157, EXP-151) |

A control added after registration may downgrade a verdict; it may never turn one into a pass (EXP-160).

## 3. Wording template (short sentences; numbers from tables in the run directory)

> Test T2 (registered <date> in RULES.md, commit <hash>) asks <question>. On catalog <version> it returns
> <verdict before>. In <sub-region>, catalog depths sit <median> km (near-station events) and <worst> km (worst
> stratum, n = <n>) below <reference> (sensitivity/T2_offsets.csv). Under the median offset the verdict becomes
> <verdict after> (sensitivity/T2.json). The verdict flips at a uniform shift of <x> km, below the validated depth
> error of <e> km. T2 is invalidated by its depth input. It can be decided once <sub-region> passes the depth gate,
> or on <independent catalog>.

Then list, in the same document, every claim downgraded with it (`claims-downgrade` output) and the decision id.

## 4. Writing rules

- Lead with the science learned, its numbers read from the run's own tables, and the one or two most informative
  figures; engineering checks go below (D-B124; EXP-264).
- Counts, not quantifiers: "in 7 of 9 regions", never "in every region"; list the exceptions (EXP-149, EXP-240). Run
  `interpret_tools.py lint` on every summary and bullet file.
- Name post hoc results and post-registration controls as such (rule C1; EXP-160).
- Apply the pre-agreed decision rule, or record an amendment with its reason before new work starts (EXP-265).
  Amendments after an interim look are given with both versions (EXP-180).
- Headline figures only after the claim passes its gate; before that, diagnostic figures only (EXP-168).
- Show maps (events coloured by segment over bathymetry, sections against published ranges) to the PI before scoring
  (EXP-163, EXP-208).
- Manuscript changes are bullet points unless the PI asks for prose; each bullet tagged known or pending (rule F7;
  D-B129).

## 5. Files for the html-report skill

`claims.json` in the run directory:
- `can_claim`: only claims with a confirmatory verdict on gated inputs, or results labelled descriptive;
- `cannot_claim`: every invalidated, pending and not-testable claim, each with its reason in one line;
- `limitations`: only caveats smaller than the effect (a larger caveat is a cannot-claim entry);
- `reproduce`: the exact commands, including the depth-sensitivity and claims-check runs;
- `bullets`: manuscript bullets when the PI asks, each tagged known or pending.
Attach `claims_register.csv` and the sensitivity JSON files as evidence.

## 6. Escalation note (when a stop rule fires)

One page, to the study-lead for the PI (Tree F):
- one question, with the options, the evidence and the cost of each;
- the recommended option, with the external evidence checked for it and what would make it wrong (EXP-233);
- irreversible options marked; the PI chooses them (EXP-260);
- recorded in the experiment ledger and the decision log as a proposal, never as an adopted decision (EXP-223).
