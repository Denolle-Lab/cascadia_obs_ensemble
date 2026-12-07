# Velocity-model and start-model gates M1-M8 in detail

Read this when the product is a velocity model or a start model, or when a catalog gate points at the model. A
model is accepted only through the catalogs located in it: M7 sends test sets through the catalog gates. Ledger ids
are quoted in `ledger_rules.md`. `VG` is defined in `gates.md`.

The most expensive failure in the Cascadia work was an offshore start model built with a continental Vp(Vs)
conversion and a Vp/Vs floor: no slow top, no oceanic Moho. The tomography did not resolve those nodes, so six model
versions kept the start model offshore under new labels, and four full relocations ran in it (EXP-076, EXP-099).

## M1. Do the start columns match published local models, measured from the seafloor? (blocking)

- Sample the model under each sub-region and compare with published local location models and refraction studies
  of the same setting (priors table; source levels full text, supplement or data release only, never abstracts or
  memory; EXP-186). Run `seismo validate model-columns --model <nc> --vs Vs --surface <grid> --sites sites.csv` (format:
  `templates/model_sites.csv`, header only; Cascadia rows in `knowledge/literature-priors/cascadia_model_sites.csv`).
  Sites outside the model grid return an error, not an edge-column value. It samples each site's column three ways (cell values, linear, top cell as rock); a
  margin smaller than the spread between sampling variants is MARGINAL, never FAIL. It fails on a STOP prior that
  fails in every variant (S2), or on two STOP priors marginal in the same direction at one site (S3). Quantities:
  - vertical one-way P and S times from the seafloor to 10 km below it (oceanic columns; deeper for continental and
    forearc columns, see literature-priors `references/protocol.md` section 4);
  - the first depth where Vp reaches 7.5 km/s (a Moho proxy; the same 7.5 km/s as `seismo model audit`);
  - Vp at 10 km below the seafloor (`vp10`). Where the Moho is deeper than about 8 km this is still crust: compare
    it with the local crustal prior there, or use `seismo litpriors columns` with `below_moho=2`, which samples
    2 km below the column's own Moho proxy;
  - Vp and Vp/Vs in the top 0.5-1 km (diagnostic only: node models smear thin layers).
- Oceanic-plate columns need three things: a slow top (sediment and layer 2A with high Vp/Vs), a Moho where local
  models put it (about 6-7 km below the seafloor in Cascadia's plates; deeper under thick crust), and mantle Vp at
  the local prior (7.7-8.1 km/s in Cascadia; young or hydrated mantle can be 7.4-7.6 km/s). Shelf, slope and prism
  units are overriding crust, not oceanic columns: use their own priors. Reject offshore a continental
  Vp(Vs) rule, a Vp/Vs floor, or a generic young-ocean 1D where a local model exists (EXP-076).
- `seismo model audit --model <nc> --catalog <cat> --config <region.yaml>` checks the Moho and mantle only. It
  would pass a fast top that put events about 30 km too deep at one fault zone (EXP-124). Add the top: compare the
  vertical S time under every OBS with the observed S static or receiver-function delay; stop if the model's delay
  exceeds the data by more than about 0.2 s at most stations (EXP-127).
- Where no local location model exists, use refraction studies and CRUST1.0-type columns, marked as weaker
  evidence (prior class EXPLAIN).
- Extract a paper's model and depth numbers into the priors table when the paper enters the project, not when a
  problem appears. In Cascadia the papers that would have caught the bias sat in the bibliography for months
  (EXP-184, EXP-202).

## M2. Is the assembled model free of seams and steps? (blocking)

- Slices at fixed depth below sea level and below the seafloor, plus cross-sections, scanned for steps at source
  boundaries and grid edges. Show them to the PI before the model feeds anything.
- Mixing sources made a step at a grid limit, sediment across plate boundaries and a velocity inversion at the plate
  top; one patched model needed about seven fixes in a day (EXP-125). Write grid-builder unit tests for new features
  (thin slow layers, a sharp Moho: no negative times, cell-averaged slowness, convergence) before building
  (EXP-125, EXP-094).

## M3. Is the forward operator checked, and are the code's bounds known? (blocking)

- Run catalog gate B2 on the production model class with raw times, binned by distance, and again in a stress
  model with a thin slow top. A check in a smooth start model found and measured the 10 km segment floor, judged it
  constant per station and absorbed it into station corrections; the miss was absorbing it, not detecting it
  (EXP-081, EXP-084).
- `seismo validate model-sanity --model <nc> --vs Vs --surface <grid> --clip <bounds> --res-var <res>`: no resolved node at a
  code bound (EXP-093).
- Keep a register of workarounds with the constraint behind each. When a constraint lifts, or the project stops
  applying it, reopen everything it blocked in the same session (EXP-212).

## M4. Where is the model resolved? (blocking for structure claims)

- Checkerboard and spike recovery with the real station geometry; a node is resolved by recovery, not by ray count.
  Place test anomalies where stations and rays are, as well as on a regular grid; a "nothing resolved above 12 km"
  result under stations was a test-design error (EXP-100).
- `seismo model audit --catalog <cat>`: the share of hypocentres in nodes equal to the start model, and in
  unresolved nodes. If most offshore hypocentres sit there, the model there is the start model: it must pass M1,
  and relocating in a new version cannot change those depths (EXP-099).
- No structure is reported in unresolved nodes. Impossible values in unresolved nodes are traced, not interpreted
  (EXP-109).
- Before interpreting, run robustness inversions from a structurally different start (a 1D model or another
  published model) and mask nodes where the two disagree beyond tolerance (EXP-089).

## M5. Synthetic tests (blocking for uncertainty claims)

- At least one synthetic test uses a different forward solver from the inversion. Resolution tests, the ensemble
  calibration and the null truth all shared one tracer error, so it cancelled out of every test (EXP-091).
- Structure contrasts get a null-truth inversion with the contrasts removed, with the same data geometry.

## M6. Ensembles only after the mean model passes M7

- Three ensembles, with their synthetic calibration and null truth, took about 816 core-h before the mean model was
  checked against external depths, and all must be redone (EXP-092, AP-17).
- The ensemble prior must include structurally different start families for each setting (for example oceanic
  crust and mantle offshore). Perturbations of one model cannot express the uncertainty of choosing it (EXP-115).
- If the synthetic calibration fails, find the error the members share (start model, forward code, regularisation)
  before inflating spreads; inflation patched the gate instead of passing it (EXP-090).

## M7. Do test sets located in the candidate pass the catalog gates and beat both baselines? (blocking)

- Write the decision rule before any score (gates.yaml): arms on the same events, the same recipe, the same
  references.
- Locate test sets in the candidate, in the current model and in the regional network 1D model. Run catalog gates
  B1-B6 on each; the candidate must beat both baselines on independent references in every sub-region it changes.
- Show first that the score responds: shift a column in a synthetic and confirm the score moves. An MT-centroid
  rule could not respond to a near-OBS column change, so no oceanic column could win (EXP-066).
- Score on several independent depth metrics (near-station small events, MT centroids, ridge-axis depth, onshore
  reference). If the metrics disagree, look for a second cause before choosing (EXP-064).
- No variant beats the baseline: build nothing, record it, and go to the loop-breaker. If all variants miss one
  reference by about the same amount, the error is in a shared component (forward code, corrections, reference
  quality), not in the variants (EXP-066).

## M8. Register

- Version, provenance and sha256 in the model registry. Registration and any public release are the PI's steps.

Confidence: high for M1, M3, M4, M5 and M6 (each failed in the project with a measured cost). Medium for M7: the
project never accepted an offshore model by this rule, because no variant passed.
