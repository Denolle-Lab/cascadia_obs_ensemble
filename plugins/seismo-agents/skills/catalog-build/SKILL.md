---
name: catalog-build
description: Build an earthquake catalog from phase picks to final hypocentres, step by step, with the checkpoints, artefacts and stop rules learned the hard way (decision tree A). Use when starting or rerunning a picking-to-location chain; before associating picks; before relocating any catalog in a new or changed velocity model, travel-time grid or locator build (NonLinLoc, tomoDD, HypoDD, GrowClust and the like); when taking another group's catalog, hypocentres or origin times as a start; when adding station terms, SSST passes or relative relocation; when a relocation gives events above the surface or depths that drift; when choosing a locator or relocation code; and before naming, bundling or registering a catalog version. It builds a candidate; it never accepts one (validation does).
argument-hint: "<region.yaml> <study_dir> [step A0..A11]"
---
# Build a catalog: picks to final hypocentres

Entry: a pick set, a station inventory and a region config. Exit: a candidate catalog bundle with
a filled build record, handed to validation. This skill never declares a catalog accepted.

Three lessons cost the most in the work this comes from:

1. The first 3D location step made most of the offshore depth error, before any tomography. Where
   no station is close to the events, the velocity model sets the depth, not the locator
   (EXP-011, EXP-042, EXP-070, EXP-131).
2. Internal metrics never saw it: RMS, held-out relative fit, quality tiers, formal errors and
   agreement with the parent version (EXP-095, EXP-250, EXP-038, EXP-061). Every step therefore
   gets a row on one external scorecard.
3. Nuisance terms absorbed code and model errors: per-station corrections, SSST terms, origin
   times (EXP-084, EXP-024, EXP-126). Report depths with and without them.

## How to use this skill

- Load `seismo-rules` first. Get the time from `date` for every label.
- Work in `<run_dir> = <runs_root>/<region_id>/<study_id>/build/` (DESIGN.md section 3.1). Start
  the manifest with `seismo provenance manifest start`.
- The build record is `build_plan.md`, `gates.yaml` and `defect_register.csv` in `<run_dir>`, and
  `build_checks.csv`, `stage_counts.csv` and `chain_scorecard.csv` in `<run_dir>/checks/`. Copy the
  templates at A0:
  `cp ${CLAUDE_SKILL_DIR}/templates/{build_plan.md,gates.yaml,defect_register.csv} <run_dir>/`
  `mkdir -p <run_dir>/checks && cp ${CLAUDE_SKILL_DIR}/templates/{build_checks,stage_counts,chain_scorecard}.csv <run_dir>/checks/`
- Run the steps in order. Each step writes its tables to `<run_dir>/checks/` and one row per check
  to `build_checks.csv`. Status is pass, warn, fail, not_applicable or error. A step that does not
  apply (no incoming catalog, no relative stage) is recorded as not_applicable with the reason. A
  check that could not run is `error`, never `pass`.
- A **stop** means: do not start the next step. Write the escalation (section "Stop and
  escalate") and wait for the PI. Never clamp, move, drop or edit data to clear a stop
  (CONSTITUTION A1).
- Where no `seismo` tool exists for a check, write a short script under `checks/scripts/`, keep
  its output table, and list the check as a plugin gap in the build record (EXP-268).
- Details, thresholds and evidence for every step: `references/stages.md`. Failure catalogue by
  ledger id: `references/failure_modes.md`. Method pointers: `references/methods.md`.
- Ids: `EXP-nnn` are entries of the source project's experiment ledger
  (`${CLAUDE_SKILL_DIR}/../../knowledge/ledger_public.jsonl`; an old id such as CB-001 is in the
  `aliases` field); `AP-nn` its anti-patterns (`knowledge/anti_patterns.md`); `D-Bnnn` its
  decision log. "(proposed)" marks a threshold that was never
  adopted as a rule; record it in `gates.yaml` as your choice, or replace it with a better one.

## Steps

| step | question | stop if | ledger |
|---|---|---|---|
| A0 | Was this tried before? Which gates block? | same experiment, nothing new; no gates declared | EXP-123, EXP-058 |
| A1 | Is every input row accounted for? | rows lost without a reason | EXP-003, EXP-010, EXP-199 |
| A2 | Are pick times right? | drift against record headers; unreviewed clock epochs | EXP-019, EXP-023 |
| A3 | Is the incoming association catalog sound? | events above the surface; large events missing; provenance unknown | EXP-035, EXP-037, EXP-197 |
| A4 | Does the location model match published structure under every sub-region? | a column fails | EXP-076, EXP-124 |
| A5 | Are the forward times right? | error grows with distance; negative node | EXP-081, EXP-296 |
| A6 | Absolute location, with baseline arms | arrivals lost; events above the surface; worse than the network 1D baseline | EXP-010, EXP-016, EXP-065 |
| A7 | Do station terms leave depth stable? | depth drifts one way; terms follow distance | EXP-024, EXP-025 |
| A8 | Does each chain step move toward the references? | any step moves away | EXP-042, EXP-036 |
| A9 | Relative relocation adds real information? | no held-out gain; leakage | EXP-013, EXP-117 |
| A10 | Derived columns and flags | flags move or drop events; magnitudes on other hypocentres | EXP-012, EXP-253 |
| A11 | Bundle reproducible and named apart? | rebuild differs; a blocking gate failed | EXP-292, EXP-058 |

### A0. Plan before any run
1. Search the project's record for the same question and arm (`project-memory` skill,
   `seismo kb search`) and the experiment ledgers (`experiment-ledger` skill: this project's own
   and the shipped source-project ledger). Cite what you find.
   If the same experiment ran and nothing material changed, do not rerun it (EXP-123, AP-10).
   Then write the plan card (`experiment-ledger` skill, `templates/plan_card.yaml`) and run
   `seismo ledger check plan_card.yaml --ledger <project ledger> --escalation-out <run_dir>/escalation.md`;
   act on its verdict before any run (rules G2, G3).
2. Fill `build_plan.md`: the question, earlier runs, the new discriminating prediction, the
   cheapest check that could change the decision, and the compute estimate. Any run over about
   one core-day waits for that cheapest check (AP-17).
3. Fill `gates.yaml`: mark every gate blocking or advisory, with its threshold and reference,
   before the build (EXP-058). Gates are blocking by default.
4. Fill `defect_register.csv`: every known defect and workaround with its owner, the constraint
   behind it and a reopen trigger (EXP-212, EXP-080).
5. Inventory every external reference already on disk or public (network catalog, moment-tensor
   centroids, local OBS catalogs, published depth bounds) and wire each into the scorecard
   template now (EXP-030).
6. Freeze the code for long chains (fixed commit or copied scripts); run tests with production
   roots read-only (EXP-259, EXP-248).

### A1. Account for every row
Count picks, stations and events in and out of every merge, filter and stage, per sub-region and
station class, in `checks/stage_counts.csv`. Compare the archive's station list with the picked
stations, and picks per network per month. Count nulls in any column before filtering on it.
Stop if a station with data has no picks, a network month falls below 10 % of its median without a
known outage, a filter column is more than 1 % null, or rows drop without a written reason
(EXP-003, EXP-033, EXP-199, EXP-026).

### A2. Check pick timing and the picker
Re-read a sample of picks from short windows and compare with the day-trace times. Fit the
time-of-day residual slope against co-located GPS-timed stations. Scan OBS for clock drift with
differential-time residuals. Flag fragmented station-days with excess picks. On OBS, compare the
picker with a second picker on a sample. Stop if a channel-day drifts 5 ms or more from its
record headers (re-time every pick from its own record, D-B075), or if clock-epoch candidates
have no human confirmation (EXP-019, EXP-023, EXP-006, EXP-032).

### A3. Audit the incoming association catalog
Normalize it (`seismo catalog normalize`, `seismo catalog summary`). Record its code commit,
configuration, velocity model and depth datum; ask the producer for what is missing (EXP-197,
EXP-232). Check dates against picks, run `seismo depth above-surface`, and match every network
event of M >= 4.5 by time and distance. Events above the surface are a computation error to
trace (in the source project, an association locator with no free surface). Such depths are not
used, but the catalog stays a reference arm, and it is scored offshore against external
references before anything replaces it (EXP-035, EXP-036, EXP-037).

### A4. Gate the location model
Before any relocation, compare the model's columns under every sub-region with published local
location and refraction models, measured from the seafloor: slow top, Moho depth, mantle Vp. The
tomography agent and the `literature-priors` skill own that comparison; this step confirms it ran
and passed on the exact grids the locator will read. Run `seismo model audit`, but know that it
checks only the Moho and mantle and would pass a fast top (EXP-124). List the stations each
reference study used and check that they are in the pick set (EXP-072). Stop if a column fails,
or if a continental Vp(Vs) rule or a generic ocean 1D sits where a local model exists (EXP-076).

### A5. Check the forward times
For every grid and code build: compare times with exact 1D times (`seismo locate1d tt`) and with
an independent code on real paths, P and S, binned by distance; compare vertical times through
each station column; station elevation against the model surface; count negative nodes; check
the grid bottom against the deepest seismicity; relocate synthetic events with exact times in the
production template. Run `seismo forward compare ... --out-dir <run>/checks/forward` so
`checks/forward/forward_check.json` exists for `seismo validate collect` (gate B2). Tolerance:
median within 0.02 s (P) and 0.035 s (S), 95th percentile within 0.05 s (P) and 0.0875 s (S)
(D-B015, proposed; S = P x 1.75). Stop on any trend with distance, negative node, station-surface mismatch over 0.3 km,
or synthetic error over one grid cell. Fix the code or grid, never add a station constant
(EXP-081, EXP-084, EXP-116, EXP-094, EXP-016, EXP-018).

### A6. Locate, with baseline arms
Locate in the production model and, on the same events and recipe, in the network 1D model; keep
the incoming catalog as a third arm (D-B157, EXP-065). Count arrivals given against arrivals used
per event; match the locator's minimum phases to the associator's (EXP-010, EXP-017). Count
events above the surface with the locator's own surface lookup, then `seismo depth above-surface`
and `seismo depth no-clamp` (EXP-015). Histogram depths finer than the grid spacing (EXP-146).
Measure the numerical noise floor with a negligible perturbation (EXP-118). Stop if more than 1 %
of arrivals vanish without a reason, any event sits above the surface, or the production arm is
worse offshore than the network 1D arm by more than its uncertainty.

### A7. Station terms
For every pass, record the median depth change, depths with and without terms, terms regressed on
distance and depth, zero mean per network, and the term common to each event's S arrivals. Assert
no negative node in corrected grids (D-B128). Stop adding passes when absolute depth at reference
sites stops improving or depth moves one way for two passes (proposed). If terms follow distance,
or depth with and without terms differs by more than the target accuracy, fix the model, not the
terms (EXP-024, EXP-025, EXP-087).

### A8. Score every chain step on fixed references
Append one row per step to `checks/chain_scorecard.csv`: same events, same references (local OBS
catalogs event-paired, near-station S-P, vetted moment-tensor centroids, network catalog,
published bounds), per sub-region, by nearest-station distance, tier and magnitude, with medians
and 90th percentiles. Never score against the parent alone. Stop when a step moves any metric away
from the references by more than its uncertainty, and repair that step first (EXP-042, EXP-061,
EXP-055). Runs that start from another catalog: refit origin times in your own model, test a
velocity-fixed first set, and run a two-sided start test (starts 5 km down and up), checking the
realised start distribution (D-B161; EXP-126, EXP-130). Depths that return to the start are
start-controlled (EXP-070).

### A9. Relative relocation
Use waveform cross-correlation differential times; catalog differential times did not sharpen any
cluster on this pick set (EXP-114). Before a whole-catalog run, show a held-out gain on clusters, with every start
recomputed without the held-out stations (EXP-117), and run a synthetic swarm of known geometry on
the real station geometry (EXP-110). Remove self-pairs (`seismo stats self-pairs`). Check that the
cluster centroids did not shift the absolute frame, and repeat the above-surface count. A rule
drawn from one cluster stays provisional (EXP-022).

### A10. Derived columns and flags
Recompute magnitudes on this catalog's own hypocentres and record the hypocentre version (EXP-253);
assert every iterative solve converged (EXP-002). Flag non-earthquakes (EXP-039). Flag depths:
far-only, floor-limited, start-controlled, model-controlled (`seismo depth model-controlled`),
jackknife-unstable (`seismo locate1d jackknife`; unstable if the depth moves more than
max(2 km, 2 sigma_z) without the nearest station, proposed). Flags never move or drop an event
(EXP-012). Write, read back and compare ids and coordinates (EXP-196).

### A11. Bundle and hand off
Bundle the catalog with the picks, surface, model grids and recipe it was built from, md5s and a
lineage row with counts after each step (EXP-292, EXP-195). Rebuild once; stop if the md5
differs. Give the catalog a name no pick set or model uses (EXP-209). Run
`seismo provenance downstream` for any superseded input (EXP-256), `seismo provenance manifest`
and `seismo battery run`. Label the version `candidate`. Hand it to `catalog-validate` (tree B)
and to the `depth-reliability` skill. Registration and upload are the PI's steps; a version that fails a
blocking gate stays a candidate (EXP-058, EXP-041).

## Stop and escalate

Check these before every run and at every step. If one fires, stop launching runs, write the
escalation and record it in the build record (tree F; `references/stages.md` section F).

- The same experiment is already in the record and nothing material changed; or two runs of it
  changed nothing (stop at 2 runs without change; proposed) (EXP-123, AP-10).
- The PI doubts the same quantity a second time (EXP-047).
- A decision is about to be amended a third time without a shared-cause test (EXP-098).
- Several variants miss one reference by about the same amount: look for the shared component
  (forward code, corrections, start model, reference) first (EXP-066, EXP-129).
- Three or more sub-regions fail the same check in the same direction: stop regional patches and
  trace the shared inputs (EXP-046).
- A benchmark missed in three versions, or a fix that improves one benchmark and worsens another
  (EXP-052, EXP-113).
- A blocking gate fails, a value is physically impossible, or a workaround's constraint has changed
  (EXP-211, EXP-212).
- Large compute is planned before the product passed external checks (EXP-092).
- A root cause is named before a fix-and-rescore test moved the population that carries the bias
  (EXP-267, EXP-064).
- A signal already recorded comes back (for example depth growing with nearest-station distance):
  it is a stop, not a new finding (EXP-044).

Escalation: one question; the options with evidence and cost for each; a recommendation that
names the external checks behind it; irreversible choices marked (EXP-260, EXP-233). Agents
propose; only the PI adopts (EXP-223; CONSTITUTION F1).

## Never

- Accept a step on RMS, held-out relative fit, tiers or formal errors alone (EXP-095, EXP-250).
- Absorb a code-against-reference difference into station constants (EXP-084).
- Replace an upstream catalog's depths on one invariant (above-surface) without scoring both
  offshore (EXP-036).
- Call relative relocation a fix for absolute depth (methods.md, relative codes).
- Leave a known limit without an owner, a test and a gate (EXP-097).
- Register now and fix in the next version (EXP-058, AP-08).
