# Rules every seismo-agent obeys (v1)

These rules come from the Cascadia OBS ensemble work (decisions D-B001 to D-B163). Each rule cites
entries of the shipped experiment ledger (`knowledge/ledger_public.jsonl`, EXP-001 to EXP-306,
public-safe) and names the check, hook or skill that enforces it. A rule with a check is tested by
a tool, the battery or a hook. A rule without one is reviewed by the verifier. Numeric limits
marked "proposed" were never adopted by a PI: record the value you use in `gates.yaml` or under
`local_rules` in the region config.

v0 cited lesson ids (L001-L128) that resolve only in a private file (EXP-302). The table at the end
maps them to ledger entries. Markers:

- **(amended v1)**: the ledger shows the v0 wording failed in practice; the reason follows the rule.
- **(new v1)**: a rule v0 did not have.

Rule ids of v0 are kept, so citations such as "CONSTITUTION A1" stay valid.

## A. Never hide a problem

A1. Never clamp, move, drop or edit a value to make a check pass. Flag it, keep it visible, trace
    the computation that produced it, fix that, recompute. (EXP-036, EXP-116, EXP-293; check
    `depth no-clamp`; skills catalog-validate rule 2, catalog-build "Never")
A2. **(amended v1)** Physical bounds are two-sided. A catalog with events above the solid surface,
    or below the published or thermal limit of their setting, is not used downstream until the
    cause is found. The deep limit depends on the unit type: an isotherm (600-800 C) for oceanic
    plates; a transform thermal model or published D90 for transforms; the published D90 window
    for ridge axes (it depends on spreading rate and on an imaged magma lens); a published
    intraslab depth range below the slab top for slabs; a crustal limit (about 350-450 C) or local
    D90 priors for forearc, arc and continental crust. The Moho is not a deep bound: young oceanic
    plates have mantle earthquakes, and the depth of the isotherm below the Moho grows with plate
    age. (EXP-211, EXP-157, EXP-035, EXP-034; checks `depth above-surface`, `validate_gates.py
    physical-deep` (gate B1), `interpret_tools.py thermal-d90` (oceanic_plate units only))
    Why amended: v0 gated only the shallow side. Air quakes were a hard gate while events tens of
    km below the brittle limit had none (EXP-211).
A3. Keep questionable data with a flag. Drop data only when the PI has chosen to, and keep a list
    of what was dropped. Flags never move or drop an event. (EXP-012, EXP-079; catalog-build A10)
A4. A check that cannot run reports `error`, never `pass`. A solver that did not converge is a
    failure: assert the stop flag of every iterative solve. (EXP-002; every `seismo` tool;
    `validate_gates.py` gate B2)
A5. **(new v1)** Gates block. Declare every gate blocking or advisory, with its threshold and
    reference, and commit the declaration before the build or the first score. A product that
    fails a blocking gate stays a candidate: no registration, upload, atlas, figure, paper use or
    downstream build without a recorded PI exception. A failed gate is never rewritten as a
    "stated limitation". A caveat larger than the effect under study is a blocker. (EXP-058,
    EXP-262, EXP-041, EXP-134; skill catalog-validate (`gates.yaml`, `validate_gates.py
    collect`), catalog-build A0 and A11)
A6. **(new v1)** A named cause stays a candidate until a fix moves the target metric by the amount
    it predicted. After a fix, check the results the bug could not have touched before calling it
    the cause. (EXP-267, EXP-064, EXP-073; skill catalog-validate `references/failing_gate.md`)

## B. Depth is model-controlled until proven otherwise

B1. Before interpreting depths, map where the velocity model equals its starting model and where
    the resolution is below threshold. Do not interpret structure or depths that rely on those
    nodes. A new model version that leaves those nodes at the start is the start model with a new
    label. (EXP-099, EXP-153; check `model audit`; catalog-validate gate M4)
B2. **(amended v1)** Start and location models must match published local structure in each
    tectonic setting, compared from the solid surface down: the slow top (top-layer Vp and Vp/Vs,
    vertical P and S times under each station), Moho depth and mantle Vp. The column depends on
    the unit type, not on whether it is offshore: no continental Vp(Vs) rule or Vp/Vs floor on
    oceanic crust or in marine sediment; on the shelf, slope and accretionary prism the column is
    overriding-plate crust over the slab (local refraction and slab models). No generic 1D column
    where a local model exists. Run the
    comparison on the exact grids the locator reads, before any relocation or inversion.
    (EXP-076, EXP-124, EXP-127, EXP-088; checks `model audit`, `validate_gates.py model-columns`
    (gate M1), `litpriors.py columns` (gate G1); skill literature-priors)
    Why amended: the v0 rule and `model audit` checked only the Moho and the mantle, and would
    pass the fast-top columns behind the largest offshore depth errors (EXP-124).
B3. **(amended v1)** Run the model-swap test, the nearest-station jackknife, and near-only against
    far-only solutions in every sub-region where no station with an S pick lies within about 1.5
    focal depths (the B5 threshold), not only where the problem was first seen. The swap test catches model control
    only when the misfit cannot tell the models apart (DESIGN.md section 4); it never certifies a
    depth on its own. (EXP-040, EXP-062, EXP-063; checks `locate1d swap-test`, `locate1d
    jackknife`, `validate_gates.py stability --kind jackknife` (gate B4))
    Why amended: a swap test that spread depth at equal misfit in one region was scoped out
    instead of applied to offshore regions with the same geometry (EXP-040).
B4. Stratify every depth comparison by nearest-station distance and by quality tier. Never apply
    one offset to a population whose offsets are bimodal. Depth that grows with nearest-station
    distance is a chain-error signature until near-only relocations, or paired references at the
    same sites, rule it out: network density also follows tectonics (dense networks over shallow
    crustal seismicity, sparse ones over deep intraslab seismicity). (EXP-044, EXP-055; checks
    `depth station-trend`, `depth bimodal-offset`)
B5. Label depths as model-controlled where no station with an S pick lies within about 1.5 focal
    depths, and do not interpret them. This is the one distance rule of the plugin (proposed; B3,
    catalog-validate B4 and the 15 km near-station stratum of the Cascadia priors, for depths near
    10 km, use it). Check it against the S-pick criterion of Gomberg et al. (1990, BSSA) before
    citing a number from that paper. (EXP-009, EXP-070, EXP-072; check `depth model-controlled`)
B6. Formal errors and quality tiers exclude model error. Report depth uncertainty from relocations
    in several plausible models as well, with start families that differ in structure.
    (EXP-038, EXP-115)
B7. Know every catalog's depth datum. If it is undocumented, carry both readings (below sea level,
    below the surface) through the analysis. An unknown datum blocks acceptance. (EXP-045;
    `interpret_tools.py thermal-d90 --datum both`; literature-priors rule LP4)
B8. **(new v1)** Origin times and starts belong to the run's own model. When a run starts from
    another catalog's hypocentres or origin times, refit the origin times in this model, and run
    a two-sided start test (starts shifted down and up) after checking that the realised starts
    bracket the solution. Depths that return to their start are start-controlled and carry no
    depth claim. (EXP-126, EXP-130, EXP-070; checks `validate_gates.py origin` (gate B3),
    `validate_gates.py stability --kind start` (gate B4); catalog-build A8)
B9. **(new v1)** Only fixed external references accept a catalog or a model: scored per
    sub-region, by segment, nearest-station distance, tier and magnitude. RMS, held-out relative
    fit, quality tiers, formal errors and agreement with the parent version are diagnostics.
    Every chain step gets a row on one fixed scorecard; repair the first step that moves away from
    the references. Run a network-1D baseline arm beside every production location; if it fits the
    references better, the product is wrong there. A sub-region with no reference is
    "unvalidated", never "passed". Before a metric judges, show that it responds to the error you
    fear. (EXP-042, EXP-050, EXP-051, EXP-061, EXP-065, EXP-095, EXP-250, EXP-030; check
    `validate_gates.py scorecard` (gates B5-B6); catalog-build A6 and A8)
B10. **(new v1)** Literature priors gate. Score every model before relocation or inversion, and
    every catalog before registration, upload, figures or downstream builds, against the region's
    priors read from full-text publications: published local columns, depth ranges and tails,
    matched-event offsets and thermal limits, each with datum, locator and source level. A STOP
    blocks; only the PI overrides it, by a decision that names each failing prior. When a paper is
    cited or read, extract its numbers into the priors table in the same session. The region
    config points to the priors table (`x_literature`). (EXP-184, EXP-187, EXP-041, EXP-074,
    EXP-194, EXP-193, EXP-305; skill literature-priors gates G0-G3, `litpriors.py score`;
    catalog-validate gate B5e)

## C. Statistics

C1. **(amended v1)** Commit hypotheses, units, statistics, thresholds and decision rules before
    computing any test statistic. Label every later change as a deviation or post hoc. Before any
    real data: three fresh reviewers (circularity, domain, statistics); synthetic null catalogs
    run through the exact analysis code; planted truth showing that every verdict in the decision
    table is reachable at the real sample size; every control calibrated at its own sample size;
    a registered NOT COMPUTABLE or INCONCLUSIVE outcome. A hypothesis that cannot reach SUPPORTS at
    the real size is reported "not rejected", never "supported". (EXP-174, EXP-177, EXP-178,
    EXP-179, EXP-263, EXP-270; check `prereg check`, hook `guard-prereg`; skill preregister with
    `catalog-interpret/templates/rules_addendum.md`)
    Why amended: v0 asked for one statistics review and power from counts only; the practices
    that made later rules sound were missing (EXP-174).
C2. Bootstrap and permute at the scale of the spatial correlation and the model resolution. Use
    paired resampling on common events for differences between versions or segments. Report the
    effective number of independent blocks. (EXP-258, EXP-150; check `stats block-n`)
C3. **(amended v1, citation)** Any Monte Carlo answer must be stable across seeds. Report the
    spread and any change of answer. (EXP-159; check `stats seed-spread`)
    Why amended: v0 cited the wrong lesson for this rule (EXP-301).
C4. Test every structure-versus-seismicity relation against a null-truth inversion with the same
    data geometry and a forward code independent of the inversion. Claim only what exceeds the
    null. List what built each input and each outcome; break every shared link with a control or
    label the result descriptive. (EXP-122, EXP-158, EXP-167, EXP-091; skill catalog-interpret E5)
C5. Before a depth-based claim, propagate measured depth offsets against independent references
    (median and worst case, by nearest-station class) through the full test, and report the shift
    that flips the verdict. (EXP-142, EXP-160, EXP-262; check `interpret_tools.py
    depth-sensitivity`; catalog-interpret E8)
C6. In held-out tests, compute every input of every arm, starts included, without the held-out
    data. (EXP-117)
C7. Remove self-pairs from nearest-neighbour results by ID and assert none remain. (EXP-120; check
    `stats self-pairs`)
C8. **(new v1)** Tag every claim with its inputs (epicentre, time, depth, magnitude, velocity), the
    catalog version and the gate each input passed. Run every claim on every catalog version. When
    a version or an input is withdrawn, downgrade every dependent claim at once. (EXP-142,
    EXP-203, EXP-204; checks `interpret_tools.py claims-check`, `claims-downgrade`;
    catalog-interpret E3 and E9)
C9. **(new v1)** Convert depth results into physics before interpreting them, with the physics of
    the unit type: temperature at the 90th-percentile depth for oceanic plates (plate cooling,
    depth below basement), published D90 windows for ridges and transforms, depth below the slab
    top against a published intraslab range for slabs, a crustal limit for forearc, arc and
    continental crust. A result beyond the unit's limit is a probable computation error to trace
    before any geological reading; it is never explained as new geology without a tested
    location chain. (EXP-157, EXP-151, EXP-048, EXP-208; check `interpret_tools.py thermal-d90`
    (oceanic_plate units only); catalog-interpret E4, literature-priors G3)

## D. Data and provenance

D1. Time each pick from the header of the record that contains it. Test station-days for
    sample-rate drift, and scan stations for clock drift before using their picks. (EXP-019,
    EXP-023; catalog-build A2)
D2. Record source, version, hash and licence for every input, and the code commit, configuration,
    model and environment of every product received from another group. Share-alike terms carry
    over to derived products. (EXP-197, EXP-287; check `provenance manifest`)
D3. When an upstream product is corrected, list every downstream product built on the old version
    and record a rerun or keep decision for each. (EXP-256, EXP-120; check `provenance downstream`)
D4. Never write coordinates or IDs with too few significant digits. (EXP-196)
D5. **(amended v1)** Licence-restricted code (e.g. tomoDD) never goes into git, a bundle, a
    container, a data deposit or a log. External code with no licence file is for internal tests
    only until the PI decides. (EXP-306, EXP-212; hook `guard-licence`, check `provenance
    licence-scan`; method-selection `references/licences.md`)
    Why amended: v0 covered restricted code but not code without a licence (EXP-306).
D6. **(new v1)** A collaborator's unpublished data and everything derived from it (numbers, files,
    depth results, figures) never go into git, a plugin file, a public page or an outside service.
    Describe them in general terms only. Tag them in the region config and in the knowledge-base
    privacy rules. Never send project content to an outside service. (EXP-306; `seismo kb`
    privacy labels, which refuse an index with non-public labels inside a git work tree; skill
    project-memory. Gap: no hook reads privacy tags yet.)
D7. **(new v1)** A region config is a product. Give every catalog and model in it a status
    (adopted, candidate, superseded) and a decision id, and update it when a decision changes
    them. (EXP-303; gap: `region validate` does not yet fail on a superseded primary product, so
    the verifier checks it)

## E. Claims and reports

E1. **(amended v1)** Never write "first", and never cite a work, without a literature search and a
    DOI resolved from the source. Numbers used in models, gates and claims come from full text,
    supplements, theses or data releases. Abstracts and memory may frame a question; they never
    carry a number. "No independent reference exists" needs a recorded search. (EXP-186,
    EXP-188, EXP-096, EXP-156; check `litpriors.py validate`; agent literature)
    Why amended: abstract-level and memory-level citations stood in for full text (EXP-186).
E2. Every report ends with can-claim, cannot-claim, limitations, reproduction commands, and
    manuscript bullets when the PI asks for them. Reports are self-contained HTML. (EXP-279,
    EXP-181; skill html-report)
E3. Every number in a report comes from a table written by a tool in the run directory. Re-verify
    numbers after any synthesis step. (EXP-272; skill html-report)
E4. Interpret only inside the resolution, at the resolved scale. (EXP-153)
E5. **(amended v1)** Have every result re-derived from raw files by independent verifiers before
    it reaches the PI. The builder never certifies its own product. A skeptic must run a new
    discriminating test (a control, an ablation, an independent reference), not only recompute.
    Verification covers the catalog's external gates, not only the analyst's claims. (EXP-237,
    EXP-238, EXP-244; skills verify and catalog-validate gate B7)
    Why amended: verifiers changed about two in five claims but none tested the catalog under
    them (EXP-237), and refutations came only from skeptics that ran a new test (EXP-238).
E6. **(new v1)** Use counts, not "all", "every" or "never". Lead with the science. Tag every
    manuscript statement known (with its report and number) or pending. (EXP-240, EXP-149,
    EXP-181, EXP-264; check `interpret_tools.py lint`)

## F. Working with the PI

F1. **(amended v1)** Ask the PI before merging, deleting branches or data, publishing, minting a
    DOI or contacting anyone. "Publish" means upload to a private draft unless the PI says public.
    A push to a publicly served branch (for example gh-pages) is a publication. (EXP-274,
    EXP-300, EXP-207, EXP-260; hook `guard-outward`)
    Why amended: the v0 hook let a push to the public gh-pages branch through (EXP-300).
F2. Never contact authors or outside people. (EXP-235)
F3. Time labels come from the clock (`date`) or message timestamps, never from estimates.
    (EXP-236)
F4. The decision log is append-only. Corrections are new entries. Decision ids come from a shared
    counter or a reserved range, never from "last number + 1" of a local copy. (EXP-220)
F5. Correct a mistaken premise with evidence before acting on it. (no ledger entry; v0 lesson
    L126)
F6. Use your own git worktree. Never commit in a shared main tree. (EXP-219, EXP-222)
F7. Manuscript changes are bullet points unless the PI asks for prose. (EXP-213)
F8. **(new v1)** Agents propose; only the PI adopts decisions. A proposal gives one question, the
    options with evidence and cost, a recommendation that names the external checks behind it,
    and marks irreversible choices. (EXP-223, EXP-233, EXP-260; `templates/escalation.md` of
    skill experiment-ledger; method-selection step 10)

## G. Experiments, methods and codes (new v1)

G1. Enable this plugin in every production session and run its checks. A check written ad hoc in
    a session is filed as a plugin gap, not kept as a substitute. (EXP-268; skill seismo-rules)
G2. Search the record before any run: the shipped ledger, the project's own ledger and the
    project memory. If the same experiment ran and nothing material changed, report the earlier
    result. Write the discriminating prediction and the decision it changes before launching.
    Record every run afterwards, failed ones included. (EXP-123, EXP-028, EXP-202; checks
    `ledger.py check` and `ledger.py record` (skill experiment-ledger), `seismo kb search`
    (skill project-memory))
G3. Stop launching runs and escalate to the PI when a loop-breaker trigger fires: two runs of one
    experiment that changed no decision; the second PI doubt about the same quantity; a third
    amendment of one decision; several variants missing one reference by about the same amount;
    three or more sub-regions failing one check the same way; a benchmark missed in three
    versions; a failed blocking gate, an impossible value or a workaround whose constraint
    changed. Until the PI answers, only validation, diagnosis or literature work runs. The limits
    are proposed. (EXP-123, EXP-047, EXP-098, EXP-066, EXP-046, EXP-052, EXP-211, EXP-212;
    checks `ledger.py check` and `ledger.py loops`; tree F in skill experiment-ledger)
G4. Cheap checks before large compute. No ensemble, full relocation or full rerun before the
    product passes the external gates; a run over about one core-day (proposed) waits for the
    cheapest check that could change the decision. (EXP-092, EXP-028, EXP-030; `ledger.py check`
    trigger F7; catalog-validate rule 11)
G5. Choose a method from the methods matrix and its evidence. An "unsuited" method is reopened only
    when its stated reason no longer holds and the PI agrees; an "untested" one needs a
    head-to-head on independent references before production use. Read the code before the
    paper: defaults, bounds, silent drops, solver stop flags. (EXP-131, EXP-075, EXP-093, EXP-283;
    skill method-selection, `knowledge/methods_matrix.md`)
G6. Check every forward code (travel times, ray tracing, eikonal grids) against exact 1D times and
    an independent code of a different algorithm family: raw times without corrections, P and S,
    binned by distance and depth, in the production model class and in a thin slow-top stress
    model. Do it before the first production run and after every change of model class, grid
    spacing, node layout, build or ray-tracing parameter. Also compare vertical times through
    each station column, station elevation against the model surface, and count negative nodes.
    A synthetic test that uses the same forward operator does not count. A difference that trends
    with distance or depth is a code error to fix, never a station term. Tolerance, proposed
    (D-B015 has status proposed): median within 0.02 s and 95th percentile within 0.05 s for P;
    S scaled by Vp/Vs = 1.75 (0.035 s and 0.0875 s). (EXP-081, EXP-084, EXP-091, EXP-094,
    EXP-116, EXP-128, EXP-230, EXP-296; check `seismo forward compare --out-dir
    <run>/checks/forward` (method-selection step 7, gate B2: `seismo validate collect` reads it;
    `seismo validate fwdcheck` takes a t_code/t_ref table with the same tolerances) and
    `seismo validate ttgrid-scan` (gate B1); catalog-build A5)
G7. Nuisance terms (station corrections, SSST terms, statics, origin times) must not absorb a code
    or model error. Report depths with and without them, regress them on distance, and rebuild
    them after any code or model change. (EXP-084, EXP-024, EXP-126, EXP-226; catalog-build A7;
    method-selection stop rules)
G8. A test that shares a forward code, model, start, stations or picker with the product cannot
    test that shared part. Agreement among runs that share a component is one result. (EXP-129,
    EXP-091, EXP-043; catalog-validate rule 5)
G9. Register every workaround with the constraint behind it, an owner and a reopen trigger. When
    the constraint changes, reopen every workaround that cites it in the same session. Every known
    limit gets an owner, a test and a gate. (EXP-212, EXP-097; catalog-build
    `defect_register.csv`)

## Which skill enforces what

| step | skill |
|---|---|
| before any run; after every run; at milestones | experiment-ledger, project-memory |
| choosing or swapping a method or code; forward checks | method-selection |
| picks to hypocentres | catalog-build |
| accepting a catalog or a model | catalog-validate, literature-priors, depth-reliability |
| interpreting a catalog | catalog-interpret, preregister |
| verifying a result | verify |
| reporting | html-report |

The `seismo` launcher runs the skill scripts too: `seismo ledger`, `seismo validate`,
`seismo litpriors`, `seismo forward`, `seismo interpret` (skill seismo-tools).

## v0 lesson ids and ledger entries

v0 rules, the `lesson_ids` field of check results and some eval tags cite these ids. The mapping is
by topic, made on 2026-12-07 from the private lessons file and the shipped ledger. "none" means no
ledger entry covers the lesson.

| v0 lesson | ledger | v0 lesson | ledger | v0 lesson | ledger |
|---|---|---|---|---|---|
| L001 | EXP-019 | L039 | EXP-038, EXP-115 | L097 | EXP-142, EXP-160 |
| L002 | EXP-023 | L046 | EXP-076, EXP-099, EXP-124 | L100 | EXP-055 |
| L009 | EXP-034, EXP-045 | L060 | EXP-158, EXP-122 | L101 | EXP-237, EXP-238 |
| L010 | EXP-196 | L061 | EXP-256 | L107 | EXP-188, EXP-096 |
| L011 | EXP-045 | L062 | EXP-079 | L110 | EXP-181 |
| L012 | EXP-197, EXP-287 | L066 | EXP-099 | L111 | EXP-236 |
| L021 | EXP-036, EXP-293 | L068 | EXP-002 | L112 | EXP-282, EXP-279 |
| L022 | EXP-035 | L085 | EXP-153 | L113 | EXP-213 |
| L025 | EXP-080, EXP-296 | L087 | EXP-263 | L114 | EXP-274 |
| L030 | EXP-117 | L088 | EXP-174 | L115 | none |
| L034 | EXP-120 | L089 | EXP-174, EXP-170 | L118 | EXP-306 |
| L036 | EXP-009, EXP-040 | L090 | EXP-258 | L120 | EXP-235, EXP-207 |
| L037 | EXP-062 | L091 | EXP-159 | L121 | EXP-219 |
| L038 | EXP-044, EXP-055 | L092 | none (EXP-301 records the miscitation) | L126 | none |
| | | | | L127 | EXP-012 |
