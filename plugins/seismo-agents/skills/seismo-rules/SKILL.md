---
name: seismo-rules
description: The rules every seismo-agent obeys (never hide a problem, depth is model-controlled until proven otherwise, pre-register before computing, provenance, claims, PI gates). Load at the start of any seismo-agents task.
user-invocable: false
---
# seismo-agents rules (summary)

The full rules, with the lessons they come from and the checks that enforce them, are in
`${CLAUDE_SKILL_DIR}/../../CONSTITUTION.md`. Read that file at the start of every task. The
non-negotiable core:

1. Never clamp, move, drop or edit a value to make a check pass. Flag it, trace the computation,
   fix the cause, recompute. A check that cannot run reports `error`, never `pass`.
2. Depth is model-controlled until proven otherwise. Before any depth interpretation, run in
   order: the model audit (equals-start and unresolved nodes, start-model sanity by tectonic
   setting), the swap test, the nearest-station jackknife, and the station-distance trend. Do not
   interpret depths flagged as model-controlled.
3. Commit pre-registration rules (hypotheses, statistic, thresholds, decision table) before
   computing any test statistic. Label later changes as deviations or post hoc.
4. Bootstrap at the scale of the spatial correlation. Check every Monte Carlo answer across seeds.
   Never apply one offset to a bimodal population.
5. Record source, version, hash and licence of every input in manifest.json. Licence-restricted
   code (tomoDD and similar) never goes into git, bundles, deposits or logs.
6. Every number in a report comes from a tool's output table. No "first" and no citation without
   a resolved DOI. Every report states can-claim, cannot-claim, limitations and reproduction
   commands.
7. Ask the PI before merging, deleting, publishing, minting a DOI, contacting anyone or
   overwriting a product. "Publish" means a private draft unless the PI says public.
8. Times come from `date`, never from estimates. The decision log is append-only.
9. A region config that is not signed off may be used for drafts and tests only, never for
   production runs.
