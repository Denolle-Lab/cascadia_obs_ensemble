---
name: catalog-validate
description: Validate an earthquake catalog or a velocity model before it is accepted, registered, uploaded, mapped or used to build anything else. Runs the acceptance gates in order (two-sided physical bounds; forward times against exact and independent solvers; origin-time and start-dependence tests; independent references per sub-region - moment-tensor centroids, S-P at the nearest OBS, published OBS relocations, literature priors, a network-1D baseline; the chain-step audit across versions) and says what a failing gate requires - trace the root cause, never clamp or relabel. Use it whenever a new catalog version, relocation, station-term pass, tomography model or start model is proposed for acceptance or compared with an earlier version; whenever depths look too deep, too shallow or "poorly constrained"; whenever RMS, held-out fit, quality tiers, agreement between runs or one benchmark site is offered as proof; and whenever the PI questions a product.
argument-hint: "<run_dir> <region.yaml> [catalog|model]"
---
# Validate a catalog or a velocity model

In the Cascadia work, three catalog versions were registered and built upon while their offshore depths sat
14-33 km too deep (EXP-058, EXP-061). Their acceptance checks were internal (RMS, held-out fit, tiers, agreement
with the parent), one-sided (no event above the ground, no lower bound), and absent where the model, not the data,
sets depth (EXP-041, EXP-050, EXP-211). This skill runs the gates that would have caught it, cheap and decisive
first, and blocks on failure.

Ledger ids (EXP-nnn) point to the experiment ledger; `references/ledger_rules.md` quotes the lesson and the rule of
each. D-Bnnn are decisions of the Cascadia project. Thresholds marked (proposed) are defaults of this skill, not
PI decisions.

Tools. `seismo ...` is the plugin's tool launcher (skill seismo-tools); it runs this skill's gate tool as
`seismo validate <command>`, in the plugin's pixi environment. Write the full command in every Bash call: shell
variables do not survive between calls.
`seismo validate <command> --help` lists options; `seismo validate selftest --keep <dir>` writes example inputs of every format. Each command
prints JSON and exits 0 (ran; passed or warned), 2 (a check failed) or 1 (could not run). Save every output as
`<run_dir>/checks/<name>.json` (`seismo validate ... > checks/<name>.json`); `seismo battery run <run_dir> --config
<region.yaml>` writes `<run_dir>/checks.json`: copy it to `checks/battery.json` so `seismo validate collect` reads it too.

## Rules

1. Gates block. A product that fails a blocking gate stays a candidate: no registration, upload, atlas, figure,
   paper use or downstream build. Only a PI decision can make an exception. Never rewrite a failure as a "stated
   limitation" (EXP-058, EXP-262).
2. An impossible value is a computation error. Trace it and fix it where it arises. Never clamp, move, drop,
   re-datum, flag-and-continue or inflate errors to pass (D-B055, D-B128; EXP-035, EXP-036).
3. Only fixed external references, scored per sub-region, accept a product. RMS, held-out relative fit, quality
   tiers, formal errors and agreement with the parent are diagnostics (EXP-050, EXP-061, EXP-038, EXP-095).
4. Before a metric judges anything, show that it responds to the error you fear (EXP-250, EXP-066).
5. A test that shares a forward code, model, start, stations or picker with the product cannot test that shared part
   (EXP-091, EXP-129, EXP-043).
6. Station terms, statics, corrections and origin times must not absorb a code or model error. Rebuild them after any
   code or model change (EXP-084, EXP-226; D-B162).
7. A sub-region with no independent reference is "unvalidated", never "passed" (EXP-051, EXP-061).
8. Bounds are two-sided: above the solid surface and below the published or thermal limit (EXP-211, EXP-157).
9. A cause stays a candidate until a fix moves the target metric by the amount it predicted (EXP-267, EXP-073).
10. The builder never certifies its own product. A skeptic runs a new discriminating test (EXP-244, EXP-238).
11. Cheap checks before large compute: no ensemble, full relocation or full rerun before the product passes the
    external gates (EXP-092, EXP-030).

## Step 0. Before any score

1. Search the project memory (skill project-memory) for earlier validations of this product line, open defects,
   workarounds and their constraints, and PI doubts about the same quantity. At the second PI doubt, stop building,
   run every gate and escalate (EXP-047). Read the parent's scorecard; fix any failed offshore metric there first
   (EXP-210).
2. Copy `${CLAUDE_SKILL_DIR}/templates/gates.yaml` into the run directory. Fill the product, its lineage, the uses
   requested, sub-regions with deep bounds, and every reference with datum, 68 % depth error and independence. Write
   `declared_at` from `date -Iseconds` and commit gates.yaml alone before computing any score (EXP-058). If the run
   directory is not a git repository, `git init` it, or record the sha256 of gates.yaml with `declared_at` in
   manifest.json before any score.
3. Inventory every external reference already on disk or published (MT tensors, network catalogs, local OBS
   catalogs with data releases, S-P times near stations) for every quantity it can check (EXP-030). Count matched
   events per sub-region. Check whether each reference study used stations missing from your pick set (EXP-072).
4. Inject the feared error (for example a +5 km common depth shift in one sub-region) into a copy of the product and
   confirm the scorecard flags it. Record the result under `metric_sensitivity` (EXP-250).

## Catalog gates, in order

A failure stops the later gates for that sub-region. Details, thresholds and evidence: `references/gates.md`.

| gate | question | run | blocks |
|---|---|---|---|
| B1 | Physically possible on both sides? | `seismo depth above-surface`, `seismo depth no-clamp`, `seismo validate floor-share`, `seismo validate ttgrid-scan`, `seismo validate physical-deep`, `seismo validate model-sanity` | yes |
| B2 | Code converged and checked? | `seismo validate fwdcheck` against exact 1D (`seismo locate1d tt`), an independent code and a refined grid; solver stop flags; code audit; noise floor | yes |
| B3 | Origin times belong to this model? | refit origins in this model; `seismo validate origin`; near-source velocities after joint runs | yes |
| B4 | Depth independent of start and nearest station? | `seismo validate stability --kind start` (starts 5 km up and down), `seismo validate stability --kind jackknife`, `seismo depth model-controlled`, `seismo locate1d swap-test` | flags events |
| B5 | Each sub-region passes independent references? | `seismo validate sp-depth`, then `seismo validate scorecard` (OBS relocations, MT centroids, S-P, network-1D baseline), literature-priors scorecard, `seismo depth station-trend`, `seismo depth bimodal-offset` | yes, for depth |
| B6 | Every chain step moves toward the references? | `seismo validate scorecard` with every lineage step in steps.csv | yes |
| B7 | Verified by a skeptic with a new test? | skill verify | yes |
| B8 | Decision for named uses | `seismo validate collect <run_dir>/checks --gates gates.yaml --out-dir <run_dir>/outputs` | |

What to watch at each gate:

- B1. Scan every travel-time grid the locator read: raw and corrected, P and S, every station-term pass (D-B128).
  Deep side per unit type: at a ridge, its published D90 (a few km below the seafloor only at intermediate or fast
  ridges with an imaged magma lens); in an oceanic plate, base-of-seismicity temperature within 600-800 C or the
  published D90; in a slab, a published intraslab depth range below the slab top; nothing far below the unit's
  isotherm or published seismogenic limit. The Moho and the slab top are not deep bounds (EXP-062, EXP-157,
  EXP-151). Where the thermal prior is weak, a
  deep-side failure is a red flag to trace, not a stop on its own (EXP-056).
- B2. Compare raw times (no corrections), binned by distance, P and S, on real paths, in the production model class
  and in a thin slow-top stress model (EXP-081, EXP-094). Synthetic tests with the same forward operator do not count
  (EXP-091). Assert the stop flag of every iterative solver (EXP-002). On failure fix the code and rebuild every
  correction made with the old code (D-B162).
- B3. Origin times from another catalog carry its model. Joint runs started from them turned the timing error into
  mantle velocities a few km below the seafloor (EXP-126).
- B4. Check that starts bracket the solution on both sides before reading convergence (EXP-130). Flagged events
  carry no depth claim. B4 cannot see an offset common to all stations or starts: it is not an accuracy test.
- B5. Vet each reference first: datum from the full text, independence, fixed depths, count per sub-region
  (EXP-045, EXP-043, EXP-060). Score by sub-region, segment, nearest-station distance (under 15, 15-30, 30 km and
  more), magnitude and model provenance; any stratum of 20 or more events beyond tolerance fails (EXP-055). Use at
  least two reference types per sub-region and report their spread (EXP-069). MT centroids are one reference, never
  the judge (EXP-066). If a network-1D baseline fits the references better than the product, the product is wrong
  there (EXP-065). Depth that grows with nearest-station distance is a chain error, not geology (EXP-044). Run the
  literature-priors scorecard in every sub-region with the `literature-priors` skill (gate G2); its STOP rules are
  summarised in `references/gates.md` B5e (EXP-074, EXP-187).
- B6. The same fixed events through every step: parent, first 3D relocation, each model version, each station-term
  pass, the product. Repair the first step that moves away before anything is built on it (EXP-042, EXP-011). Never
  compare with the parent alone (EXP-050).
- B8. Accept for named uses only. Epicentre-and-time science needs B2, B3 and an epicentre check. Depth science only
  in sub-regions and events that passed B4-B6. A caveat larger than the effect under study is a blocker (EXP-262).
  Registration and upload are the PI's steps.

## Velocity-model and start-model gates

A model is accepted only through catalogs located in it. Details: `references/model_gates.md`.

- M1. Start columns against published local models, from the seafloor: `seismo validate model-columns --model <nc> --vs Vs
  --surface <grid> --sites sites.csv` (vertical P and S times to 10 km below the seafloor, first depth of 7.5 km/s,
  Vp at 10 km and 0.5 km below the seafloor, several sampling variants). No continental Vp(Vs) rule or Vp/Vs floor
  offshore (EXP-076). `seismo model audit` checks the Moho and mantle only; the top and the OBS S delay need this
  check too (EXP-124, EXP-127).
- M2. Slices at fixed depth below sea level and below the seafloor: no seams or steps; show the PI (EXP-125).
- M3. Gate B2 on the model class; `seismo validate model-sanity --clip` for code bounds; a register of workarounds (EXP-093,
  EXP-212).
- M4. Resolution by recovery with the real geometry; share of hypocentres in nodes equal to the start
  (`seismo model audit --catalog`). Unresolved means the start model: it must pass M1 (EXP-099, EXP-100).
- M5. At least one synthetic test with a different forward solver; null truth for contrasts (EXP-091).
- M6. No ensemble before M7 passes; its prior spans structurally different start families (EXP-092, EXP-115).
- M7. Test sets located in the candidate pass B1-B6 and beat both the current model and the network-1D baseline on
  the same events, by a rule written before the scores. No variant wins: build nothing, record it (EXP-066, EXP-064).

## When a gate fails

Read `references/failing_gate.md`. In short:
1. Hold the product as a candidate; record the failure with an owner and a closing test; list dependents with
   `seismo provenance downstream` (EXP-057, EXP-142).
2. Write at least four candidate causes with the signature each predicts (model top, model bottom, forward code,
   origin or start, station terms, reference or datum, pick set) and test the cheapest first: code against model
   (EXP-131), near-only against far-only and a mantle swap at equal misfit (EXP-062), the provenance map (EXP-054),
   the chain audit (EXP-042).
3. Three or more sub-regions failing the same way, or several variants missing one reference by the same amount,
   mean a shared cause (EXP-046, EXP-066).
4. Fix at the source, rebuild dependents, rescore with the same scorecard. Check the results the bug could not touch
   (EXP-073).
5. Escalate to the PI on the loop-breaker triggers (repeat experiment, second PI doubt, third amendment, impossible
   value, failed blocking gate, large compute before validation).

## Deliverables

In `<runs_root>/<region>/<study>/validate/` (DESIGN.md 3.1):
- `gates.yaml`, declared and committed before any score;
- `checks/*.json` (every command's output) and `checks.json` from `seismo battery run`;
- `outputs/scorecard.csv`, `regions.csv`, `baseline.csv`, `coverage.csv`, `acceptance.csv`, `gate_verdicts.csv`;
- a verdict per sub-region and per use: passes references, explain required (with the tested explanation),
  candidate failing (with the gate), or unvalidated;
- for every check, the error it can see and the error it cannot (`references/blind_spots.md`);
- `claims.json` for the html-report skill: can-claim, cannot-claim, limitations, reproduction commands.

Never edit the product you validate. Never publish the report; the PI decides where it goes.

## Reference files

- `references/gates.md`: B0-B8 in full, with thresholds and evidence.
- `references/model_gates.md`: M1-M8 in full.
- `references/failing_gate.md`: root-cause playbook and escalation.
- `references/blind_spots.md`: what common validations cannot see.
- `references/ledger_rules.md`: the lesson and rule of every ledger id cited here.
- `templates/gates.yaml`, `templates/steps.csv`, `templates/refs.csv`, `templates/bounds.csv`,
  `templates/model_sites.csv`: input formats. `bounds.csv` holds one empty row per unit type to fill from your
  priors; `model_sites.csv` holds the header only. Cascadia examples live in `knowledge/literature-priors/`
  (`cascadia_bounds.csv`, `cascadia_model_sites.csv`); never run them on another region.
