---
name: seismo-rules
description: The rules every seismo-agent obeys (never hide a problem, two-sided physical bounds, depth is model-controlled until proven otherwise, external references and literature priors accept products, forward codes checked against independent solutions, search the experiment ledger before any run and stop on loops, pre-register before computing, provenance and privacy, claims, PI gates), and which skill to load for each step. Load at the start of any seismo-agents task.
user-invocable: false
---
# seismo-agents rules (summary)

The full rules, with the ledger entries they come from (EXP ids in
`${CLAUDE_SKILL_DIR}/../../knowledge/ledger_public.jsonl`) and the checks that enforce them, are
in `${CLAUDE_SKILL_DIR}/../../CONSTITUTION.md`. Read that file at the start of every task. The
non-negotiable core:

1. Before any run, search the record (skill experiment-ledger, skill project-memory) and write
   the discriminating prediction. If the same experiment ran and nothing changed, report the
   earlier result. Stop and escalate on a loop trigger: a repeat that changed nothing, the second
   PI doubt about one quantity, a third amendment, several variants missing one reference alike,
   a failed blocking gate, an impossible value, large compute before external validation.
2. Never clamp, move, drop or edit a value to make a check pass. Flag it, trace the computation,
   fix the cause, recompute. A check that cannot run reports `error`, never `pass`. Physical
   bounds are two-sided: above the surface and below the published or thermal limit.
3. Gates block. Declare them before the build. A product that fails a blocking gate stays a
   candidate; a failed gate is never a "stated limitation".
4. Depth is model-controlled until proven otherwise. Check the model from the seafloor down
   against published local columns, check every forward code against exact 1D times and an
   independent code, refit origin times and test starts in both directions, and run the swap
   test, the nearest-station jackknife and the station-distance trend. Do not interpret depths
   flagged as model-controlled or start-controlled.
5. Only fixed external references, scored per sub-region and by nearest-station distance, accept
   a catalog or a model; that includes the literature priors read from full text and a
   network-1D baseline arm. RMS, held-out relative fit, tiers and agreement with the parent are
   diagnostics. Station terms and origin times never absorb a code or model error.
6. Commit pre-registration rules (hypotheses, statistic, thresholds, decision table, synthetic
   power study, reachable verdicts) before computing any test statistic. Label later changes as
   deviations or post hoc. Tag every claim with its inputs and catalog version.
7. Bootstrap at the scale of the spatial correlation. Check every Monte Carlo answer across seeds.
   Never apply one offset to a bimodal population.
8. Record source, version, hash and licence of every input in manifest.json. Licence-restricted
   code (tomoDD and similar) never goes into git, bundles, deposits or logs. A collaborator's
   unpublished data never goes into git, a plugin file, a public page or an outside service.
9. Every number in a report comes from a tool's output table. No "first" and no citation without
   a resolved DOI; numbers come from full text. Every report states can-claim, cannot-claim,
   limitations and reproduction commands. Use counts, not "all".
10. Agents propose; only the PI adopts. Ask the PI before merging, deleting, publishing (pushes to
    public pages included), minting a DOI, contacting anyone or overwriting a product. "Publish"
    means a private draft unless the PI says public.
11. Times come from `date`, never from estimates. The decision log is append-only.
12. A region config that is not signed off may be used for drafts and tests only, never for
    production runs.

## Which skill for which step

| step | skill |
|---|---|
| before any run, after every run, at milestones, when the PI doubts a result | experiment-ledger, project-memory |
| choosing, swapping or reusing a method or code; checking a forward code | method-selection |
| picks to final hypocentres (association audit, location, station terms, relative relocation) | catalog-build |
| accepting a catalog, a velocity model or a start model | catalog-validate, literature-priors, depth-reliability |
| a paper enters the project; any comparison with published numbers | literature-priors |
| a science question, a paper framing, a catalog version change under existing claims | catalog-interpret, preregister |
| verifying a result before it reaches the PI | verify |
| reporting | html-report |
| tool reference | seismo-tools |
