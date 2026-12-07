---
name: verify
description: Verify a result or product adversarially. Runs the deterministic check battery and the relevant acceptance gates first, then reviews under four lenses (data re-derivation, statistics, physical plausibility, novelty) with at least one new discriminating test, and writes a verification table with a verdict per issue. Use before any result reaches the PI.
argument-hint: "<run_dir> <region.yaml>"
---
# Verify

The builder never certifies its own product, and a skeptic that only recomputes confirms
(CONSTITUTION E5; EXP-237, EXP-238, EXP-244).

1. `seismo battery run <run_dir> --config <region.yaml>`. Read checks.json. A `block` verdict
   stops the review: report the blocking checks and their likely causes.
2. Product acceptance. If the run proposes a catalog, a velocity model or a start model for
   acceptance, run the catalog-validate skill (gates B1-B8 or M1-M8) and the literature-priors
   skill (gate G2 for catalogs, G1 for models). Require `checks/forward/forward_check.json` for
   any stage that predicts travel times (skill method-selection step 7) and a `gates.yaml`
   committed before the scores. Missing evidence is a blocking finding.
3. Record lens: `seismo ledger loops --ledger <project ledger>`. Was the same experiment run
   before with nothing new? Is this the second PI doubt about the same quantity? Either one is an
   escalation, not a caveat (skill experiment-ledger).
4. Data lens: re-derive the headline numbers from the raw inputs named in manifest.json with your
   own short script. Compare with the reported values. Check row counts, units, datums, joins and
   self-pairs.
5. Statistics lens: was the analysis pre-registered (`seismo prereg check`) with the
   catalog-interpret addendum (synthetic nulls, reachable verdicts, calibrated controls)? Are
   intervals from block bootstraps at the correlation scale (`seismo stats block-n`)? Is the
   answer stable across seeds (`seismo stats seed-spread`)? Are offsets applied to bimodal
   populations? Does the verdict survive the measured depth offsets
   (`seismo interpret depth-sensitivity`)?
6. Physical-plausibility lens: are any values impossible on either side (events above the
   surface, temperatures near the mantle adiabat at the base of seismicity in oceanic-plate units
   (`seismo interpret thermal-d90 --region-config`), depths far below the unit's isotherm or
   published seismogenic limit (not the Moho or the slab top: young plates have mantle earthquakes
   and intraslab events lie below the slab top), Vp/Vs out of range)?
   Impossible values are computation errors: name the computation to inspect.
7. Novelty lens: is the claim already published? Search, resolve DOIs, name the closest works.
8. New test: run at least one discriminating test the builder did not run (a control, an
   ablation, a held-out or independent reference, an independent code). List what the product's
   own checks share with it (forward code, model, start, stations, picker): shared parts are
   untested (CONSTITUTION G8).
9. Write `verification.csv` (lens, issue, evidence, severity, refuted yes/no, required action) and a
   verdict: the result stands, stands with changes, or is refuted. A product that fails a blocking
   gate stays a candidate. Run `seismo interpret lint` on the verdict text. Do not edit the
   products you verify.
