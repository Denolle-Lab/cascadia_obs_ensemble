# When a gate fails: trace the root cause, never clamp

Read this as soon as any blocking gate fails or errors. Ledger ids are quoted in `ledger_rules.md`.

## 1. Hold the product

- The product stays a candidate. No registration, upload, atlas layer, figure, paper bullet or downstream build
  (tomography from it, clustering, magnitudes) until the gate passes or the PI records an exception that names the
  gate, the sub-region and the reason (EXP-058).
- Stop the later gates for the affected sub-region. Other sub-regions continue.
- Record the failure in the experiment ledger and the status file with an owner, a closing test and the date from
  `date`. Reports that named the right hypothesis without an owner were lost (EXP-057, EXP-205).
- List what is already built on the product: `seismo provenance downstream <file> --runs-root <root>`. Every
  dependent claim is downgraded at once; tag claims by their inputs (epicentre, time, depth, magnitude, model) so the
  list is mechanical (EXP-142).

## 2. What you must not do

- Do not clamp, floor, move, drop, re-datum or smooth values to pass the gate (D-B055, D-B128). A first response to
  events above the ground was a display datum; the cause was a locator with no free surface (EXP-035).
- Do not turn the failure into a flag, a caveat, an "unconstrained" label, a quality tier or an inflated error bar
  and carry on (EXP-044, EXP-049, EXP-090). A flag describes some events; the error is in the computation that made
  them.
- Do not tune the model or the recipe to the one reference that failed; patching for one target moved another
  region away from its reference (EXP-113).
- Do not replace a parent's depths because the new set passes an invariant (no events above the surface); it must
  beat the parent on external references in every sub-region (EXP-036).
- Do not explain an impossible result with unusual physics (widespread mantle earthquakes, faults far below the slab
  top). If a result needs unusual physics to be true, suspect the computation first (EXP-048, EXP-151).

## 3. List candidate causes before testing any

Write at least four, each with the signature it predicts by nearest-station distance, magnitude, sub-region and
model provenance (EXP-267):

| candidate | predicted signature | cheapest discriminating test |
|---|---|---|
| model top (no slow top, wrong shallow Vp/Vs) | near-station events biased; S-P depths off; OBS S terms strongly positive or negative | S-P depths near stations (B5c); model S delay against station statics |
| model bottom (no oceanic Moho, slow mantle) | far-station events deep; depth grows with nearest-station distance; equal misfit at very different depths | near-only vs far-only depth scans; mantle-velocity swap at equal misfit (`seismo locate1d swap-test`) |
| forward code | difference to exact or independent times that trends with distance or depth | `seismo validate fwdcheck` on raw times (B2) |
| origin times or start | depths stay near the start catalog; velocities absorb timing | `seismo validate origin`, two-sided start test (B3, B4) |
| station terms or corrections | depths move with each pass; terms trend with distance | depths with and without terms; regress terms on distance and depth |
| reference bias or datum | offset changes sign or size between reference types | second independent reference type; settle the datum from the full text |
| pick set | reference studies used stations you lack | list the reference study's stations against the pick set (EXP-072) |

## 4. Run the discriminators, cheapest first

- Separate code from model. Hold the model fixed and swap location codes; then hold the code fixed and swap
  models. In Cascadia three locators agreed in one model while models moved a local-catalog offset from +2.0 to
  +5.1 km: work then went to the model (EXP-131).
- Near-only against far-only. Relocate a sample with near stations only and with far stations only, and scan depth
  at equal misfit. Near picks preferred 0.7 km below the seafloor, far picks 20 km with a flat misfit; a 7.9 km/s
  mantle moved a cluster from 15.2 to 4.2 km below the seafloor at the same misfit (EXP-062).
- Provenance map. Plot depth offsets against the source of each model column. A step at a source boundary with the
  same stations on both sides points to the model (EXP-054).
- Chain audit (gate B6). Find the first step that moved the events away from the references (EXP-042).
- S-P excess. An S-P excess nearly constant per event that grows with path length is a path-average Vp/Vs error,
  not only a near-surface one: test both (EXP-020).

## 5. Look for a shared cause when failures repeat

- Three or more sub-regions fail the same external check in the same direction: stop regional fixes and trace the
  shared inputs (start model, forward code, picks, datum, references). In Cascadia five regions failed in the same
  direction and four regional patches were made, one by one, over six days (EXP-046).
- Several model variants miss one reference by about the same amount: the error is in a component they share
  (forward code, corrections, reference quality), not in the variants. Arms that share a code path are one result,
  not several (EXP-066, EXP-129).

## 6. Fix where the error arises, then rescore

- Fix the computation at its source, with a test that fails on the bad case (a thin-layer fixture, a negative-node
  assertion in every grid writer; EXP-094, EXP-116).
- Rebuild every product derived from the broken step (corrections, station terms, grids, catalogs), in dependency
  order.
- Rescore with the same scorecard, events and references. A cause stays a candidate until the fix moves the target
  metric by the amount it predicted. "No oceanic mantle" was named the root cause; the arms that fixed it left the MT
  offset near 14 km, and several more contributors followed (EXP-267, EXP-064).
- After a fix, check the results the bug could not have touched (other codes, earlier steps). If the symptom is
  there too, the bug is not the whole cause (EXP-073).

## 7. Escalate to the PI (loop-breaker)

Stop launching runs and write a one-page escalation when any of these fires:
- the experiment, or one that differs in nothing material, is already in the ledger (search first; EXP-123);
- this is the second PI doubt about the same quantity (EXP-047);
- a decision is about to be amended for the third time with no shared-cause test (EXP-098);
- several variants miss one reference by the same amount (EXP-066);
- a benchmark missed in three versions, or a fix that improves one reference and worsens another (EXP-052,
  EXP-113);
- a failed blocking gate, an impossible value, or a workaround whose constraint has changed (EXP-058, EXP-212);
- large compute (ensembles, full relocations, full reruns) planned before the product passed the external gates
  (EXP-092).

Escalation format: one question; the options with evidence and cost; a recommendation that names the external
checks behind it; irreversible choices marked. Most PI answers took the recommended option, so a recommendation to
"register now, fix later" carries the bias forward (EXP-233). Only the PI adopts decisions.
