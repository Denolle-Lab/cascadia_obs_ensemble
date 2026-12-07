# Catalog gates B0-B8 in detail

Read this when you run a gate and need its full content: what decides it, the commands, the thresholds, what
the gate cannot see, and what a failure requires. Ledger ids (EXP-nnn) are quoted in `ledger_rules.md`.
Decision ids (D-Bnnn) are the Cascadia project's decision register. Thresholds marked (proposed) are this
skill's defaults, not PI decisions: record any change in gates.yaml with a reason.

Commands below are written `seismo validate ...` (the plugin's launcher runs validate_gates.py in its pixi
environment). Save every JSON output under `<run_dir>/checks/` (`seismo validate ... > checks/<name>.json`);
`collect` reads every JSON file in that folder and its subfolders (the forward check writes
`checks/forward/forward_check.json`).

Contents: B0 declare | B1 physical | B2 code | B3 origin times | B4 start and station dependence |
B5 references (a vet, b MT centroids, c S-P, d OBS relocations, e literature priors, f network-1D baseline,
g station distance) | B6 chain-step audit | B7 skeptic | B8 decision | Order and scope

## B0. Declare the gates before any score

- Copy `templates/gates.yaml`. Fill the product, its lineage, the uses requested, the sub-regions with their deep
  bounds, every reference with its datum, 68 % depth error and independence, and which gates block.
- Write `declared_at` from `date -Iseconds`. Commit gates.yaml alone before computing any score, as the
  preregister skill does for RULES.md. Outside git (runs_root is usually not a repository): `git init` the study
  folder, or write the sha256 of gates.yaml and `declared_at` into manifest.json before any score. Later changes
  go under `deviations`.
- Why: three catalog versions that failed their own target were registered "with the limit stated" and then built
  upon (EXP-058). Gates chosen after seeing the scores drift toward what passes.
- Metric sensitivity (EXP-250, EXP-066). Before a metric judges anything, inject the error you fear into a copy of
  the product (a common +5 km depth shift in one sub-region; a constant 0.1 s time bias) and confirm the metric
  flags it. Held-out relative fit chose a station-term schedule that drifted one site from 82.7 % to 65.9 % of
  events within 2 km of the seafloor (EXP-024). An MT-centroid score did not respond to a change of the near-OBS
  columns at all (EXP-066).

## B1. Is the catalog physically possible, on both sides? (blocking)

Upper side.
- `seismo depth above-surface <cat> --surface <grid>`: zero events above the solid surface (D-B055; EXP-035).
- `seismo depth no-clamp <cat> --manifest <run>/manifest.json`: raw locator depth equals catalog depth after the
  documented transform. A clamp is a hidden failure.
- `seismo validate floor-share <cat> --surface <grid>`: once a locator has a topography floor, the above-surface count cannot
  fail; events piled at the floor are the same error. Pass at 1 % or less, hard at 3 % (proposed).
- `seismo validate ttgrid-scan "<grids>"` over every travel-time grid the locator read: raw and station-corrected, P and S,
  every station-term pass. Zero negative nodes (D-B128). The same class of error came back through a second grid
  writer eleven days after the first fix (EXP-116; D-B052, D-B128), so scan the output of every writer.

Lower side (it was missing for a week while events sat tens of km below the brittle limit; EXP-211).
- `seismo validate physical-deep <cat> --surface <grid> --bounds bounds.csv [--limit-grid <limit.nc>]`.
The deep bound depends on the unit type. Write each unit's bound into bounds.csv from its published priors; the
template ships no default numbers.
- Ridge axes: the bound depends on spreading rate and on whether a magma lens is imaged. On intermediate-rate
  segments with an imaged lens (Axial, Endeavour, Cleft), axial seismicity sits above the lens at 1.1-3.3 km below
  the seafloor (Cascadia prior P-PHYS-02: pass D90 <= 6 km, hard 8 km, for those segments only). Slow and
  ultraslow ridges have no steady lens, and OBS studies there find axial seismicity well below 8 km: take their
  bound from full text. A Gorda Ridge axis D90 of 10-28 km in one product was a computation error, shown by
  near-only against far-only scans (EXP-062; D-B119), not by this bound.
- Oceanic plates: convert depth below basement to temperature with a plate cooling model (`seismo interpret
  thermal-d90 --unit-type oceanic_plate`, or `--region-config` for unit types). Beyond 600-800 C is a red flag;
  an implied 1064-1321 C was once read as a finding (EXP-157). The limit is model-dependent: a published local
  bound governs where one exists.
- Transforms: a transform thermal model (both plate ages, warm ends near ridge-transform intersections,
  hydrothermal cooling as in Roland et al. 2010) or the published D90 of the transform; plate cooling of one age
  does not apply.
- Slabs: compare depth below the slab top with a published intraslab depth range or a slab thermal model.
  Intraslab events lie below the slab top by definition, and older slabs have double seismic zones tens of km
  below it. Forearc, arc and continental crust: a crustal limit (about 350-450 C from a published geotherm) or
  local D90 priors.
- The Moho is not a deep bound: young oceanic plates have mantle earthquakes, and the 600 C isotherm lies deeper
  below the Moho as the plate ages. In Cascadia's plates younger than about 10 Myr, the Moho plus 5-10 km was a
  usable proxy (setting-specific). Events far below the setting's seismogenic limit are location errors before
  they are discoveries (EXP-151).
- Where the thermal prior is weak (a sub-region with no local hypocentre study), a deep-side failure is a red flag
  to trace, not a stop on its own (EXP-056).

The model under the events.
- `seismo validate model-sanity --model <nc> --vs Vs --surface <grid> --catalog <cat> --clip Vp=..,Vs=..`.
- Vp/Vs below 1.5 warns; below sqrt(2) fails (EXP-109). Vp of 7 km/s or more within 3 km below the solid surface
  in more than 1 % of the checked nodes fails (proposed): after a joint run it is the signature of an absorbed
  origin-time error (EXP-126). A few such nodes, or any in a transform valley, fracture zone, over exposed
  ultramafic rock or on a steep escarpment, only warn: thin crust and grid interpolation can put them there
  (`--shallow-fail-share`, `--warn-units`). Nodes at a code's hard bound mean the code clipped the model (EXP-093).

What B1 cannot see: a depth bias that keeps events inside every bound. Passing B1 says nothing about accuracy.

## B2. Is the code converged and checked? (blocking)

- Forward times (EXP-081, EXP-128, EXP-080). Choose real source-receiver paths that span the distance range,
  shallow and deep sources, onshore and offshore stations, P and S. Compute raw times (no statics, no station
  terms) with the production code and with:
  - exact 1D times (`seismo locate1d tt --model column.csv --depths ... --distances ...`) in a 1D version of the
    model;
  - an independent code of a different algorithm family (eikonal or finite-difference against ray bending) on the
    production 3D model;
  - a refined grid (h against h/2);
  - a stress model with a thin slow top (a 1-2 km slow layer over a half-space): thin slow layers broke four tools
    in turn (EXP-094).
  The B2 tool is `seismo forward compare` (skill method-selection, step 7): `seismo forward compare --candidate
  code_times.csv --reference ref_times.csv --out-dir <run>/checks/forward`. It writes
  `checks/forward/forward_check.json`, which `collect` maps to B2. `seismo validate fwdcheck table.csv --ref-kind
  ...` takes one table (phase, distance_km, t_code, t_ref) with the same tolerances; save its output under
  `checks/forward/` too. Tolerance (proposed; D-B015 has status proposed): P median within 0.02 s and 95th
  percentile within 0.05 s per distance bin, S scaled by Vp/Vs = 1.75 (0.035 s and 0.0875 s), and no drift with
  distance.
- Repeat the forward check after every change of model class. A check in a smooth start model passed; the same code
  was 0.13 s (P) and 0.71 s (S) slow in a model with a slow top, from a 10 km ray-segment floor (D-B162).
- Solver convergence: assert the stop flag of every iterative solve. An LSQR solve that hit its iteration limit moved
  one region's magnitudes by 0.68 with almost no change in residual (EXP-002).
- Code audit: read the source for hard bounds, defaults, implicit types, FORMAT widths and compiler flags. A Vp
  ceiling and a Vs floor clipped models silently (EXP-093); an implicit INTEGER turned a 2.5 km setting into 2
  (D-B162); `-march=native` moved hypocentres by kilometres (EXP-283).
- Numerical noise floor: rerun with a negligible perturbation (1e-6 s). Changes below it are not results
  (EXP-118).
- Perfect-data relocation: relocate synthetic events with exact times in the production configuration. Stop if any
  ends above the surface or the median depth error exceeds one grid cell (EXP-016).
- Count arrivals in and out per event; locators drop phases silently (EXP-010).
- Synthetic tests built with the inversion's own forward operator cannot pass this gate (EXP-091).

On failure: fix the code where the error arises. Then rebuild every correction derived with the old code (station
corrections, statics, station terms, SSST grids) before any run uses it (D-B162 b; EXP-084). Never absorb a
code-against-reference difference into station constants: a per-station constant hid a path-dependent error for
two weeks (EXP-084). After the fix, list the results the bug could not have touched (other codes, earlier steps)
and check whether the symptom is there too (EXP-073).

## B3. Do the origin times belong to this model? (blocking)

- Origin times taken from another catalog carry that catalog's model. Refit them to the picks in the run's own model
  before any run (D-B161 a).
- `seismo validate origin residuals.csv [--shifts shifts.csv]`: per-pick residuals in this model with the current origin times.
  An event whose median residual exceeds 0.1 s (proposed) needs a refit.
- After a joint velocity and hypocentre run, read the velocities near the sources (`seismo validate model-sanity`). In one pilot,
  joint runs started from another catalog's origin times kept that catalog's depths only because the velocities
  absorbed most of the timing error and reached mantle values a few km below the seafloor (EXP-126).

## B4. Is depth independent of the start and of the nearest station? (flags events)

- Two-sided start test for iterative locators: the same data started from depths moved 5 km down and 5 km up
  (D-B161 d). Check the realised start distribution first: a one-sided start bug once made the test look convergent
  (EXP-130). `seismo validate stability starts.csv --kind start`.
- Nearest-station jackknife with the production locator: drop the nearest picked station.
  `seismo validate stability jk.csv --kind jackknife`. For 1D tests: `seismo locate1d jackknife`.
- `seismo depth model-controlled` and `seismo locate1d swap-test` (the depth-reliability skill runs them).
- Flag rule: the depth moves by more than max(2 km, 2 sigma_z), or keeps more than half of the start shift
  (proposed). Flagged events carry no depth claim. Report the share per sub-region and by nearest-station distance.
  On one Cascadia test arm: Gorda Ridge 15 %, Blanco 10 %, Axial 0.2 % (EXP-063; D-B139, proposed).
- Treat depth as measured only where a station with an S pick lies within about 1.5 focal depths (the one
  distance rule, CONSTITUTION B5; proposed), or where the start test passes (EXP-070; METH-1 in the priors
  table).
- B4 is not an accuracy test. Its criterion passes events with a large sigma_z, and neither test can see an offset
  common to every station or start: on that arm the jackknife would not have caught a 10-30 km common offset. A
  global search (oct-tree) needs no start test.

## B5. Does each sub-region pass independent references? (blocking for depth)

Score by sub-region and segment, by nearest-station distance (under 15 km, 15-30 km, 30 km and more), by magnitude
where large events are recorded mostly on land, and by velocity-model provenance. Catalog-wide medians are
dominated by the well-recorded events: a +1.4 km catalog-wide offset sat beside 14-33 km offshore errors (EXP-061).

Run: `seismo validate scorecard --steps steps.csv --refs refs.csv --out-dir outputs/ [--prov-col model_source]
[--mag-col magnitude --mag-edges 2,3,4]`. It writes scorecard.csv (every step, reference, region, stratum),
regions.csv (verdict per sub-region), baseline.csv and coverage.csv.

B5a. Vet each reference first.
- Settle its datum from the full text (below sea level, below the seafloor, below the station). A datum left open
  confounded one model decision for 12 days (EXP-045). An unknown datum cannot score; it blocks acceptance until
  settled.
- Independence: record its stations, picker, velocity model and locator. Mark it independent only if its model and
  its nearest stations differ from yours (EXP-043). Catalogs built with the same data and model family can agree and
  all be wrong (EXP-053).
- Rank offshore references: local OBS catalogs, then OBS studies, then regional MT centroids computed with an
  oceanic model, then global CMT, then land-network catalogs.
- Drop fixed or default depths; compare agencies (EXP-060).
- Count matched events per sub-region before scoring. Below the minimum (proposed: 10), the sub-region is
  unvalidated for that reference.
- Cheap check first: the network catalog against the MT centroids. It needed a centroid-depth fetch (the table on
  disk had none) and then minutes, and gave 3.5 km for the network catalog against 18.9 km for the 3D product on 67
  offshore events (EXP-030).
- If a reference study relied on stations missing from your pick set, your depths there are model depths
  (EXP-072).

B5b. Moment-tensor centroids. Median |z - z_MT| offshore. One reference, never the only judge: the score is
dominated by large, land-recorded events and may not respond to changes in the near-OBS columns (EXP-066).
Compare per event only below about M 5.5: for larger events the hypocentre and the centroid are apart by up to
about half the rupture width (see the Mw 6.6 example in REF-NE-1). Record the 1D model each agency used for its
centroids.

B5c. S-P at the nearest picked OBS. Clock-free and nearly free of the deep model. For events within 5 km of a
station: `seismo validate sp-depth sp.csv --model local_1d.csv --catalog <cat>`. Use the published local model with its slow
top, and check that model's vertical S delay against the station statics: a literature slow top with twice the S
delay the data allow deepened one transform (EXP-127). The output `sp_reference.csv` enters the scorecard as a
`sp_depth` reference. Stop if the median |catalog - S-P depth| exceeds 2 km (EXP-067).
OBS phase pitfalls: on OBS horizontals the P-to-S conversion at the base of the sediment (Ps) arrives before S
and is easily picked as S; it biases S-P depths and S statics. Check S picks against the sediment Ps delay of the
station before using them. Offshore the Moho is shallow, so the Pn/Pg crossover sits at short distance: label
first arrivals beyond it as Pn. A false 20 km cluster under Blanco came from picks at one station (METH-BL-1 in
the priors table; Liu & Tan 2025).

B5d. Published OBS relocations, event-paired, per segment. Stratify by segment and by model-provenance boundary.
Fail any stratum with at least 20 events beyond tolerance (EXP-055: a +1.0 km aggregate hid segments at +3.8 and
+9.6 km). Report the population behind every offset (magnitude range, nearest-station distance). Two references on
one segment can disagree (larger events against the bulk): report both and their spread (EXP-069).

B5e. Literature-priors scorecard. Score every sub-region, both sides, against a priors table built from full
texts, supplements and data releases: depth medians, deep-tail shares, paired offsets and model columns, each with a
datum, a pass window and a hard window (EXP-074, EXP-187, EXP-049). Classes: STOP (strong, independent), EXPLAIN
(weak or conflicting), DIAGNOSTIC (points to a cause), CONTEXT (reference biases). STOP rules:
- S1 physical bound violated (B1), or a reference datum unknown for the prior being scored;
- S2 a STOP-class prior fails;
- S3 two or more STOP-class priors marginal at the same site in the same direction;
- S4 a model-column prior fails where most events have no picked station within 15 km;
- S5 a STOP-class prior that the parent passed now fails or turns marginal.
An EXPLAIN needs a tested statement (the near-station subset passes; relocation in the published local model moves
the events back), never "poorly constrained". Run the `literature-priors` skill
(gate G2, `litpriors.py score`) for this step; it applies these rules to the region's priors table.

B5f. Network-1D baseline. Relocate the same events with the regional network 1D model (role `baseline` in
steps.csv). If it fits the independent references better offshore than the product, the product is wrong there
(EXP-065). Its agreement with MT centroids is partly by construction (both come from land 1D models), and it can
fail onshore and at near-OBS sites; it is a regression check, not a target.

B5g. Depth against nearest-station distance. `seismo depth station-trend <cat> --reference <ref>` and
`seismo depth bimodal-offset`. Depth that grows with distance to the nearest station is a location-chain error,
not geology; this signal was seen five times before the cause was traced (EXP-044). A near-zero near-station
offset beside a large far-station offset kills any depth claim there (EXP-169).

Coverage. A sub-region with no independent reference is "unvalidated", never "passed" (EXP-051). A sub-region with
more than 1,000 events and no reference fails coverage (EXP-061). Use at least two independent reference types per
sub-region and report their spread as the floor of validation accuracy (EXP-069).

## B6. Does every chain step move toward the references? (blocking)

- The same fixed events, through every step of the lineage, scored on the same references with the same metrics
  (the scorecard with steps = parent catalog, first 3D relocation, each model version, each station-term pass, the
  product). It was possible two weeks before it was run, and then located the deepening at the first 3D
  relocation step in 17 minutes (EXP-042, EXP-011).
- A step that moves |median offset| farther from a reference by more than the reference's error is flagged; by more
  than 3 km is marginal and by more than 6 km fails (proposed). Repair the first such step before anything is built
  on it.
- Never compare with the parent alone: two versions can share a bias (EXP-050).
- Map offsets against the model's provenance (`--prov-col`): a step in depth error at a boundary between model
  sources, with the same stations on both sides, points to the model (EXP-054).
- Station-term passes: report depths with and without terms per sub-region; terms and depth trade off (EXP-025).
  Stop adding passes when the absolute depth score stops improving, or when the median depth moves one way for two
  passes in a row (proposed).

## B7. Are the claims verified by a skeptic? (blocking)

- Builders do not certify their own product: builders said "ready" in 10 of 10 pieces and verifiers disagreed in 7
  (EXP-244).
- The verifier (verify skill) recomputes the headline numbers from raw files with its own code and runs at least one
  new discriminating test the builder did not run: a control population, an ablation, another solver. All refuted
  claims in the project came from such skeptics; recompute-only skeptics refuted none (EXP-238).
- Each verifier checks at least one external reference (EXP-237).

## B8. Decision

- `seismo validate collect <run_dir>/checks --gates gates.yaml --out-dir <run_dir>/outputs` writes acceptance.csv and
  gate_verdicts.csv. Gates with no saved output count as not run.
- Accept for named uses only:
  - epicentre-and-time science on a catalog that passed B2, B3 and an epicentre check against independent catalogs;
    a B1 grid error must be shown not to move epicentres;
  - depth science only in the sub-regions and events that passed B4-B6.
- A caveat larger than the effect under study is a blocker, not a limitation (EXP-262).
- Register only with every blocking gate passed, or with a PI exception recorded in the decision log (EXP-058).
  Registration, upload and any public release are the PI's steps.

## Order and scope

Cheap and decisive first: physics, then code, then start and origin, then external references, then the chain
audit. A failure at a gate stops the later gates for the affected sub-region; other sub-regions continue. If a
failing model column lies on the paths to another sub-region, the stop covers that sub-region too. The order is a
synthesis of the project's failures, not a tested rule (confidence medium); the gate contents are high confidence,
because each would have caught a failure seen in the project.
