---
name: verify
description: Verify a result or product adversarially. Runs the deterministic check battery first, then reviews under four lenses (data re-derivation, statistics, physical plausibility, novelty), and writes a verification table with a verdict per issue. Use before any result reaches the PI.
argument-hint: "<run_dir> <region.yaml>"
---
# Verify

1. `seismo battery run <run_dir> --config <region.yaml>`. Read checks.json. A `block` verdict
   stops the review: report the blocking checks and their likely causes.
2. Data lens: re-derive the headline numbers from the raw inputs named in manifest.json with your
   own short script. Compare with the reported values. Check row counts, units, datums, joins and
   self-pairs.
3. Statistics lens: was the analysis pre-registered (`seismo prereg check`)? Are intervals from
   block bootstraps at the correlation scale (`seismo stats block-n`)? Is the answer stable across
   seeds (`seismo stats seed-spread`)? Are offsets applied to bimodal populations?
4. Physical-plausibility lens: are any values impossible (events above the surface, temperatures
   near the mantle adiabat at the base of seismicity, depths far below the slab, Vp/Vs out of
   range)? Impossible values are computation errors: name the computation to inspect.
5. Novelty lens: is the claim already published? Search, resolve DOIs, name the closest works.
6. Write `verification.csv` (lens, issue, evidence, severity, refuted yes/no, required action) and a
   verdict: the result stands, stands with changes, or is refuted. Do not edit the products you
   verify.
