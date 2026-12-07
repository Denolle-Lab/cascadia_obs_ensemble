# Anti-patterns: recurring failure patterns in the Cascadia OBS catalog and tomography work

Public-safe version, built 2026-12-07 07:53 PST (date command) from the private anti-pattern file after the skeptic check, and shipped with the seismo-agents plugin on 2026-12-07 by the experiment-ledger skill. Each pattern lists ledger examples (ids point to `knowledge/ledger_public.jsonl`), the earliest signal that should have stopped it, and a stop rule an agent can apply. [withheld] marks examples whose details rest on a collaborator's unpublished catalog; their lesson and rule are public. {corrected} and {refuted ...} mark entries changed by the skeptic check. What was removed before shipping, and the edits made for the plugin copy, are listed in `skills/experiment-ledger/references/ledger_schema.md` (section Provenance).

Skeptic corrections were folded in on 2026-12-07: AP-02, AP-07, AP-09, AP-11, AP-13, AP-17 and AP-19 were rewritten in part; EXP-090 moved from AP-05 to AP-06 only.

| # | pattern | examples | earliest signal |
|---|---|---|---|
| AP-01 | Metrics that cannot see the error | 7 | 2026-11-22 |
| AP-02 | Literature read for framing, not used as a gate | 7 | 2026-11-21 |
| AP-03 | Unvalidated start model where the data do not resolve | 7 | 2026-11-22 |
| AP-04 | Tests that share the operator or the assumption they should check | 7 | 2026-11-22 |
| AP-05 | Nuisance parameters absorb the error | 5 | 2026-11-22 |
| AP-06 | Treating the symptom: flags, caveats, regional patches, inflation | 6 | 2026-11-21 |
| AP-07 | Impossible physics read as a finding; one-sided gates | 6 | 2026-11-23 |
| AP-08 | Register now, fix later | 6 | 2026-11-24 |
| AP-09 | Workarounds and follow-ups with no owner and no reopen trigger | 7 | 2026-11-22 |
| AP-10 | Rerunning without a ledger or a discriminating prediction | 7 | 2026-11-23 |
| AP-11 | Optimising one benchmark | 6 | 2026-11-24 |
| AP-12 | The same failure coming back through new code | 7 | 2026-11-24 |
| AP-13 | One root cause declared before fix-and-score | 6 | 2026-12-05 |
| AP-14 | Interpretation built on an unsettled catalog | 7 | 2026-11-21 |
| AP-15 | Silent drops and selections that remove the target | 8 | 2026-09-30 |
| AP-16 | Depth references not vetted | 8 | 2026-11-24 |
| AP-17 | Expensive compute before the cheap check | 6 | 2026-10-01 |
| AP-18 | Coordination and session loops | 9 | 2026-10-19 |
| AP-19 | The PI as the only plausibility check | 6 | 2026-11-22 |

## AP-01. Metrics that cannot see the error

Steps were accepted on internal or relative metrics (RMS, cluster tightness, tiers, held-out CC differential times, agreement with the parent version, onshore-dominated ANSS medians). These metrics improved while absolute offshore depths got worse.

**Ledger examples.**

- EXP-011 [withheld] {corrected} (failed): Track A (the first 3D NonLinLoc relocation) made most of the offshore deepening; acceptance looked offshore nowhere
- EXP-024 {corrected} (looped, runs 4): SSST station-term schedule chosen four times, three of them on held-out relative fit; most regions drifted 0.2-0.5 km deeper per schedule
- EXP-095 [withheld] {corrected} (failed): Travel-time misfit cannot tell offshore depths 10 km apart, yet models and recipes were chosen by misfit
- EXP-038 (partly): Quality tiers depend on the same model as the depths, so they cannot flag model bias
- EXP-061 (failed): Validation stage compared catalogs with their parents and with onshore-dominated ANSS medians
- EXP-250 {corrected} (failed): Validation metrics that could not see the error being feared
- EXP-117 (worked): Three-code relative-relocation comparison: first round leaked held-out stations through the start positions

**Earliest signal.** 2026-11-22: the Track A check against ANSS already showed poorly constrained events 3-11 km too deep, and the Mount Hood test gave median depths of 16.7 km (3D), and -1.0 and 8.1 km in two network 1D runs, at the same RMS, against 4.3 km in ANSS (EXP-011, EXP-040). Both were read as local limits.

**Stop rule.** Give every catalog or model step a row in one fixed external scorecard: the same events; MT centroids, local OBS catalogs, near-OBS S-P and the network catalog; one score per tectonic unit. If a step improves an internal metric while any external offshore score moves away by more than its uncertainty, stop and explain the step before anything builds on it.

## AP-02. Literature read for framing, not used as a gate

Full-text studies were read to frame the story and to check novelty. Event-paired gates existed only where a local catalog could be paired (Axial against Waldhauser 2020, Blanco against Lange 2026, Mount St Helens against Hirao 2025). Published depth ranges and velocity columns for regions without a local catalog (Explorer, Nootka, Gorda, the Juan de Fuca plate) never became acceptance tests, and an agent's 11-21 proposal of such a check was not run.

**Ledger examples.**

- EXP-185 [withheld] {corrected} (failed): Local studies read for interpretation, not as a check of where our events are
- EXP-049 {corrected} (partly): 11-24 region-by-region literature depth comparison found offshore depths far too deep; it never became an acceptance gate
- EXP-187 {refuted as first stated; rewritten} (looped, runs 9): Offshore regions without a local catalog never got a literature gate, although the PI pointed to the full-text literature repeatedly
- EXP-184 {corrected} (failed): Offshore papers sat in the bibliography for months before their numbers were used
- EXP-202 (looped, runs 7): Depth and model literature gathered seven times for different questions, with no standing reference table
- EXP-041 [withheld] (failed): Acceptance of v6.0/v6.1 used internal checks and near-station sites only (above-surface, Axial, Hirao, Lange); MT +17.1 km and Nootka seaward +33.4 km were not in it
- EXP-205 [withheld] (abandoned): A report asked the right depth question on 11-21, but nobody closed it

**Earliest signal.** 2026-11-21: the PI asked for five papers per region "for scientific interpretation", and a report asked the right depth question the same day, but nobody closed it (EXP-185, EXP-205). Offshore papers had been cited in the repository README since 2024-02-14 and in the paper bibliography since 2026-08-15, without any number extracted (EXP-184).

**Stop rule.** Before the first relocation, build a per-region priors table from full texts: velocity columns with their datum, seismicity depth ranges, and local catalogs with data releases (page or table cited). Score every version against it without being asked. A failing region blocks registration unless the PI writes an exception.

## AP-03. Unvalidated start model where the data do not resolve

Where the tomography had no resolution, every model version returned the start model. The offshore start model was built with a continental Vp(Vs) rule and was never compared with published oceanic structure, so every catalog was located in it. It had no oceanic mantle under the Gorda and Juan de Fuca plates, and a fast top (no slow sediment) at Nootka and Explorer. It reached the catalogs through its velocities, not through start hypocentres: NonLinLoc needs no start.

**Ledger examples.**

- EXP-076 (failed): Offshore start model (D-B005): continental Vp(Vs) rule with a Vp/Vs floor and a generic young-ocean 1D, never compared with published oceanic structure
- EXP-099 (looped, runs 6): Six tomography versions (v0.3.0-v0.4.2) left the unresolved offshore columns at the start model; every catalog was relocated in essentially the same offshore model
- EXP-088 (abandoned): Active-source (CASIE21) and literature priors for the shallow offshore model deferred and never taken up
- EXP-087 [withheld] {corrected} (failed, runs 3): Distance trend of offshore S residuals and terms (D-B020, D-B074): diagnosed as a start-model error, handed to a tomography with no offshore resolution, then parked as a known limit
- EXP-115 (failed): Ensemble prior did not include the offshore alternative that mattered (oceanic crust and mantle)
- EXP-158 (failed): Seismicity base vs the 7.5 km/s level: circular and untestable offshore
- EXP-121 [withheld] (unresolved, runs 2): Shallow offshore start model fixed only with Vs (Vp/Vs >= 2.1) while P stayed too fast in the top kilometres

**Earliest signal.** 2026-11-22: D-B020 called the negative deep-water OBS S terms "a starting-model error for B2 to fix" and asked whether Vp/Vs 1.76 is too high in the oceanic plate. The same day the smoothing spike test showed unresolved nodes stay at the start (EXP-087, EXP-097).

**Stop rule.** Before locating in a model, map its resolution and report the share of hypocentres in nodes that equal the start model. Compare those columns with published refraction and OBS location models, measured from the seafloor. Stop if a column has no slow top, no Moho at the published depth, or a continental conversion rule offshore.

## AP-04. Tests that share the operator or the assumption they should check

Resolution tests, ensemble calibration, null truths and pilot arms all used the inversion's own ray tracer. A reference built with a similar model was used to score that model, and validation catalogs shared stations or pickers with ours. Whatever they shared went untested. The shared tomoDD ray tracer affected tomoDD products only; NonLinLoc catalogs met it through the velocity model.

**Ledger examples.**

- EXP-091 [withheld] (failed): Inverse crime: resolution tests, ensemble calibration and the null truth used the same ray tracer as the inversion
- EXP-081 [withheld] {corrected} (failed): tomoDD ray-tracer floor (mins = 10 km) known on 11-22, absorbed into per-station corrections and not reopened; found to bias tomoDD runs on 12-06/07
- EXP-129 [withheld] {corrected} (failed): Agreement between pilot arms that shared the same ray tracer was read as confirmation; several findings reversed once the tracer was fixed
- EXP-065 (partly): Network 1D baseline arm (PI request, 12-05): beat every 3D arm on offshore MT depth, failed Axial and onshore, and agreed with centroids partly by construction
- EXP-066 {corrected} (failed, runs 2): v6.2 column arms selected on MT centroids: no 3D column beat v0.4.2 in two scoring stages; full relocation held
- EXP-043 (partly): Validation references share stations or pickers with our catalog (Axial cabled array; Niksejel & Zhang OBS catalog)
- EXP-090 {corrected} (failed, runs 2): Bayesian ensemble failed its synthetic calibration gate for Vp and Vs (v0.3.2) and was passed by inflating spreads (D-B094)

**Earliest signal.** 2026-11-22: the tomoDD build note flagged the 10 km ray segment as coarse, the forward note named mins = 10 as the cause of a station-dependent time error at deep OBS, and D-B028 P-4 absorbed it into per-station constants (EXP-081, EXP-084). On 2026-11-23 05:20 PST the PI asked directly about tomoDD ray-tracing discretisation; the answer cited that check, which was right for the smooth start model it covered, and nobody retested when the model class changed (EXP-230).

**Stop rule.** For every validation, write down what it shares with the product (forward code, model family, stations, pickers, start). Any shared part counts as untested. Add one check with an independent forward code on production paths and one reference built independently. Repeat both after every change of model class.

## AP-05. Nuisance parameters absorb the error

Station constants, SSST terms, per-station forward corrections and (in tomoDD pilot runs) origin times took up model and code errors. Residuals then looked good, and the large corrections were sometimes read as structure.

**Ledger examples.**

- EXP-084 (failed): P-4 station corrections absorbed a code error into station constants and were reused across start models
- EXP-025 [withheld] (unresolved, runs 2): Station terms and depth trade off (Pujol null space); the near-surface Vp/Vs model fix was deferred twice
- EXP-024 {corrected} (looped, runs 4): SSST station-term schedule chosen four times, three of them on held-out relative fit; most regions drifted 0.2-0.5 km deeper per schedule
- EXP-126 [withheld] (failed): Joint inversion kept the starting catalog's depths only because velocities absorbed an origin-time error
- EXP-226 (failed): Nuisance parameters absorbed computation errors and were read as structure

**Earliest signal.** 2026-11-22: OBS S terms trended with pick distance (r = -0.47, D-B020); P-4 constants absorbed the tracer error the same day (EXP-087, EXP-084).

**Stop rule.** Report depths before and after terms. Regress every set of terms on distance and depth. Refit origin times in your own model before any run that starts from another catalog. If terms trend, or move depths by more than the depth uncertainty, fix the model or the code, not the terms.

## AP-06. Treating the symptom: flags, caveats, regional patches, inflation

Each sighting of the offshore bias became a quality flag, a paper limitation, a regional patch or an inflated uncertainty. None of these is a cause.

**Ledger examples.**

- EXP-046 {corrected} (looped, runs 4): Response to the 11-24 literature flags: four regional patches and depth flags instead of a search for the shared cause
- EXP-044 (looped, runs 5): Station-distance depth signal seen five times before the root cause was traced
- EXP-035 [withheld] (worked, runs 2): Events above the surface in the input catalog: first fixed as a display datum, then traced to the association locator having no free surface (D-B055)
- EXP-262 {corrected} (superseded): Caveats became paper limitations and fixes waited for v6.2 while science was built on v6.1 depths
- EXP-090 {corrected} (failed, runs 2): Bayesian ensemble failed its synthetic calibration gate for Vp and Vs (v0.3.2) and was passed by inflating spreads (D-B094)
- EXP-109 (partly): Impossible Vp/Vs in the merged model (down to 1.275) reverted to the reference only after relocation showed the damage

**Earliest signal.** 2026-11-21: events above the ground were first fixed as a display datum on the atlas (EXP-035). 2026-11-24: the literature report was answered with flags and a fallback to the start model (EXP-046).

**Stop rule.** When three or more regions fail the same check in the same direction, stop regional fixes and trace the shared inputs (start model, forward code, picks, datum, references). Ship a flag, caveat or inflation factor only together with a written cause.

## AP-07. Impossible physics read as a finding; one-sided gates

Events above the surface were a hard gate. Events tens of km below the brittle limit had no gate. Implausible depths were explained as mantle earthquakes (11-23) and as deep fault surfaces, and a hot brittle base was pursued as a headline candidate although the Q2 report itself named depth bias as the alternative.

**Ledger examples.**

- EXP-157 {corrected} (failed): Q2 depth-limit headline failed: implied brittle-base temperatures of 1064-1321 C
- EXP-151 (failed): Implausible fault geometry read as structure: surfaces at 30-60 km, a swarm 30 km below the slab top
- EXP-048 (failed): An agent explained 20-30 km Gorda depths as mantle earthquakes instead of questioning them
- EXP-211 (partly): Air quakes were a hard gate from 11-24; events tens of km below the brittle limit had no gate until 11-30
- EXP-146 (failed): Axial '3 km pile-up' read as a feature; verifier showed integer-km spikes from the NonLinLoc grid
- EXP-208 (failed, runs 5): The PI caught physical implausibility before the agents did

**Earliest signal.** 2026-11-23: an agent explained 20-30 km Gorda depths as mantle earthquakes instead of questioning them (EXP-048).

**Stop rule.** Encode two-sided bounds for every tectonic unit: above the solid surface, and below the deepest published or thermal limit. Before any claim, convert depths into physical quantities (temperature, depth below the Moho). Outside accepted ranges, treat the result as a computation error and trace it.

## AP-08. Register now, fix later

Versions that failed their own acceptance target were registered with the failure written in the README. Later models, analyses and manuscript bullets then built on them.

**Ledger examples.**

- EXP-058 (looped, runs 4): Register now, fix later: four catalog versions registered below the 85 % Axial target and built upon
- EXP-041 [withheld] (failed): Acceptance of v6.0/v6.1 used internal checks and near-station sites only (above-surface, Axial, Hirao, Lange); MT +17.1 km and Nootka seaward +33.4 km were not in it
- EXP-262 {corrected} (superseded): Caveats became paper limitations and fixes waited for v6.2 while science was built on v6.1 depths
- EXP-210 [withheld] (abandoned): Catalog line v5.0-v6.1 withdrawn from the public atlas and depth bullets held after two weeks of relocation and tomography
- EXP-204 [withheld] (looped, runs 6): Interpretation chased catalog versions (the collaborator's catalog, then v5.1, v6.0, v6.1, held v6.2, now v6.3); the atlas went back to the collaborator's catalogs
- EXP-050 {corrected} (superseded): Catalog v5.0 acceptance compared versions with each other and with the Axial target; Explorer at 35 km bsl passed

**Earliest signal.** 2026-11-24: v5.0 failed the Axial gate (28 %) and its own table showed Explorer at 35 km below sea level. It was still added as an interim version (EXP-050).

**Stop rule.** Before the build, mark each gate as blocking or advisory. A version that fails a blocking gate stays a candidate. Downstream code refuses candidates unless the PI records an exception.

## AP-09. Workarounds and follow-ups with no owner and no reopen trigger

A ray-tracer workaround that rested on a no-source-change rule was not reopened when the project began adapting tomoDD privately for other fixes. An adopted follow-up (P-7) was never run, planned robustness inversions were never run, and a human review was never consumed.

**Ledger examples.**

- EXP-212 {refuted as first stated; rewritten} (failed): The project set aside its no-source-change rule to adapt tomoDD for other fixes (11-23 to 11-25), but the ray-tracer workaround that rested on it was never reopened
- EXP-080 (partly): Forward-consistency study (D-B028): production NonLinLoc grids 1.5-2 % too slow, fixed downstream; P-7 (effect on Track A depths) never run
- EXP-088 (abandoned): Active-source (CASIE21) and literature priors for the shallow offshore model deferred and never taken up
- EXP-059 {corrected} (abandoned): v5.1 location-review package with ComCat tensor events was never reviewed
- EXP-022 (unresolved): Coherence stage switched off for the whole Mendocino region on one test cluster
- EXP-089 (abandoned): Planned robustness inversions (1D start, Delph start, jackknife, no-OBS, restoring) were never run
- EXP-205 [withheld] (abandoned): A report asked the right depth question on 11-21, but nobody closed it

**Earliest signal.** 2026-11-22: D-B028 adopted P-7 (measure the Track A depth bias) with no owner. From 2026-11-23 the project adapted tomoDD privately (D-B034), and on 11-25 the PI approved adapting it in general (D-B081); the licence terms never changed (D-B054). The ray-tracer workaround that cited the no-source-change rule was not reopened (EXP-080, EXP-212). The group plans to re-implement the method from the original publications (Zhang & Thurber 2003; 2006) rather than build on the licensed code.

**Stop rule.** Keep one register of known defects and follow-ups: owner, the constraint behind each workaround, dependent products and a test. When a constraint changes, or the project stops applying it, reopen everything it blocked in the same session. Stages that depend on an open item cannot start.

## AP-10. Rerunning without a ledger or a discriminating prediction

Pilot rounds, model builds, ensembles and relocation designs were rerun several times. Each round found a new defect or reversed the last one, and none started by checking what had been tried.

**Ledger examples.**

- EXP-123 [withheld] (looped, runs 4): The tile pilot was rerun four times in 17 hours, each round finding a new computation defect
- EXP-125 (looped, runs 7): Model v0.4.3 (oceanic crust and mantle where unresolved): at least seven build fixes in one day, three after PI looks at slices; never registered
- EXP-092 (looped, runs 3): The ensemble ran three times before the mean model was checked against external depth references
- EXP-013 {corrected} (superseded, runs 4): Double-difference relocation stage looped through four designs; the NonLinLoc SSST coherence stage replaced the tomoDD DD stage (D-B084)
- EXP-143 (looped, runs 3): Vp/Vs as a fluid indicator attempted three times without a feasibility pilot
- EXP-102 (superseded, runs 3): All tiles launched at damping 1000 before checking conditioning; Blanco and Oregon over-damped; ~10 test pipelines superseded within a day
- EXP-105 {corrected} (failed, runs 4): ridges_north tile: nothing resolved at four dampings, used for relocation, then excluded after it pushed Axial too deep

**Earliest signal.** 2026-11-23: ridges_north was inverted at four dampings without resolving anything, and was still used for relocation (EXP-105).

**Stop rule.** Before a run, search this ledger for the same question and arm, and write the new prediction that would change the decision. After two reruns that did not change the decision, stop and take the ledger entries to the PI.

## AP-11. Optimising one benchmark

Choices were tuned to the Axial 85 % target. Gains there cost other regions, and aggregate pairing hid failing Blanco segments (the west also missed Lange with the local model). A count of paper mentions suggests attention followed the reference with the easiest data release; that motive is a hypothesis, not a finding.

**Ledger examples.**

- EXP-052 (looped, runs 6): The Axial 85 % target was chased through six catalogs and arms while the tens-of-km offshore error went unscored
- EXP-113 {corrected} (partly): Shallow-crust Vp/Vs rule (>= 2.1 in the top 2.5 km offshore) chosen to meet the Axial target; worsened Blanco
- EXP-255 {corrected} (failed): Attention followed the benchmark with the easiest data release
- EXP-055 (failed): Aggregate pairing hid segment failures at Blanco
- EXP-066 {corrected} (failed, runs 2): v6.2 column arms selected on MT centroids: no 3D column beat v0.4.2 in two scoring stages; full relocation held
- EXP-041 [withheld] (failed): Acceptance of v6.0/v6.1 used internal checks and near-station sites only (above-surface, Axial, Hirao, Lange); MT +17.1 km and Nootka seaward +33.4 km were not in it

**Earliest signal.** 2026-11-24: the D-B073 rule raised Axial from 31 % to 86 % within 2 km of the seafloor, but doubled the Blanco offset against Lange (+1.08 to +2.14 km), if Lange's depths are below sea level, which stayed open (EXP-113).

**Stop rule.** Score every choice on a fixed panel of references across tectonic units, stratified by nearest-station distance and magnitude. Reject a choice that worsens any reference by more than its uncertainty, unless the PI accepts the trade in writing.

## AP-12. The same failure coming back through new code

Grid sampling of thin layers and gradients, negative near-station times, clamps, legacy-code quirks, edits to running jobs, guessed time labels and magnitudes on the wrong hypocentres each came back after a local fix.

**Ledger examples.**

- EXP-094 [withheld] {corrected} (looped, runs 4): Grid sampling of thin slow layers and of gradients caused errors four times in different tools
- EXP-116 (worked, runs 2): Near-station travel-time errors: negative times in 101 of 1,392 grids, fixed at the source
- EXP-283 (looped, runs 4): tomoDD code fragility: FORMAT truncation, -march=native, implicit integers
- EXP-296 {corrected} (looped, runs 4): v0 never turned its forward-model lessons into a rule or a tool; forward and grid failures recurred four times after D-B120
- EXP-259 (looped, runs 2): Edits to code that running jobs read broke them
- EXP-236 (looped, runs 3): Time labels from the clock: guessed times had to be corrected at least three times
- EXP-253 (worked, runs 2): Magnitudes not tied to each catalog's own hypocentres until D-B102/D-B105

**Earliest signal.** 2026-11-24: D-B052 fixed negative near-station times in one grid writer; the same class came back through the SSST grids on 12-05 (D-B128) (EXP-116).

**Stop rule.** Turn each invariant into a failing test that runs in every writer and loader (no negative node, no event above the surface, thin-layer fixture against exact 1D times). Search new code for clamp, clip and max(0, ...) on physical quantities, and justify each one.

## AP-13. One root cause declared before fix-and-score

The missing oceanic mantle was declared the depth root cause and frozen into the v0 plugin. Fixing it moved small near-station events but not the large MT-matched events. Later work found several more contributors, and the ~14 km MT offset of the 3D NonLinLoc columns is still unexplained. The ray-tracer error found on 12-07 is not that missing cause: it biased tomoDD depths, most in slow-top models, and reached NonLinLoc catalogs only through the velocity model.

**Ledger examples.**

- EXP-267 {corrected} (superseded): A single 'depth root cause' was declared before a fix-and-score test
- EXP-064 {corrected} (partly): Correcting the oceanic column fixed small-event ridge depths but not the +14 km moment-tensor offset; a network 1D model did
- EXP-062 (worked): Root cause found 11-30 (D-B119): impossible ridge-axis depths treated as a computation error; near-only vs far-only scans and a mantle swap showed the unresolved start model has no oceanic Moho
- EXP-133 [withheld] (unresolved): Rebuild with mins 1 (D-B162) in dependency order: P-4, M0 and tiles (v0.4.4), resolution tests, v0.5.1, catalog v6.3
- EXP-299 {corrected} (partly): Depth-diagnosis graders reward one cause; no case plants a fast top, a forward-code error, start dependence or origin-time absorption
- EXP-027 [withheld] {corrected} (looped, runs 6): Magnitude chain: about six hypotheses in sequence over five months for the large-event deficit

**Earliest signal.** 2026-12-05: the oceanic column fixed small ridge events near stations but left MT-matched events about 14 km deep (EXP-064).

**Stop rule.** Before naming a root cause, list at least four candidates (model top, model bottom, forward code, start dependence, reference bias) with the signature each predicts by station distance and magnitude. Fix and score each on the population that carries the bias. Call it the cause only if that population moves to the references.

## AP-14. Interpretation built on an unsettled catalog

Papers, framings and headline figures followed each new catalog version. Depth-based claims failed or were withdrawn. Depth-free claims survived.

**Ledger examples.**

- EXP-203 {corrected} (looped, runs 8): About eight paper framings in 14 days, each set by the latest results on an unsettled catalog
- EXP-204 [withheld] (looped, runs 6): Interpretation chased catalog versions (the collaborator's catalog, then v5.1, v6.0, v6.1, held v6.2, now v6.3); the atlas went back to the collaborator's catalogs
- EXP-134 [withheld] (superseded): Science Advances paper drafted on input-catalog depths, then those depths ruled unpublishable
- EXP-157 {corrected} (failed): Q2 depth-limit headline failed: implied brittle-base temperatures of 1064-1321 C
- EXP-145 (superseded): v5.1 analysis program with builder-verifier pairs: 16 of 88 claims refuted, none ready, superseded by v6.0 next day
- EXP-168 (superseded): Headline figures drafted before the gate verdict was final
- EXP-142 {corrected} (worked): Dependence audit: depth-free results survived; depth-based results failed, were withdrawn or are paused

**Earliest signal.** 2026-11-21: the Science Advances paper was drafted on depths of the input catalog although an audit of the same day listed events with negative depth (EXP-134, EXP-034).

**Stop rule.** Tag every claim with its inputs (epicentre, time, depth, magnitude, model) and catalog version. Make no depth-dependent claim or figure until the depth gate passes. Lead with depth-free results.

## AP-15. Silent drops and selections that remove the target

Picks, stations, events and whole regions dropped out without a message: merges, station reach, probability filters, phase minimums and balancing rules.

**Ledger examples.**

- EXP-026 [withheld] (worked): ver3 pick merge left out 9.94 M picks before association
- EXP-003 (worked): Station coverage review found 63 of 65 western OBS never picked; offshore gap fill became ver5
- EXP-199 {corrected} (worked): max_prob filter silently drops 17.1 M v1 picks that have no max_prob
- EXP-010 (worked): Track A silently dropped 6.75 % of arrivals beyond the tile's grid box
- EXP-079 (worked, runs 2): Balanced tomography dataset dropped whole regions twice before the rule was softened
- EXP-017 (worked): 5-pick events skipped by the 6-phase minimum kept old hypocentres (tier U)
- EXP-037 [withheld] (partly): The input catalog missed large ComCat events, including the 2016 Mw 6.6, and held one spurious event
- EXP-101 (partly): Adding 2,387 shallow events to Mendocino-Gorda helped only slightly; not adopted

**Earliest signal.** 2026-09-30: the coverage review found that 63 of 65 western OBS had never been picked (EXP-003).

**Stop rule.** At every step, count picks, events and stations in and out per region and per station class. Stop if a region or class loses all of its data, or more than half, without a written reason. Match all large ComCat events before release.

## AP-16. Depth references not vetted

MT centroids, local catalogs and network 1D locations were used as truth without measuring their bias, datum or independence. The references disagree by 2-8 km offshore.

**Ledger examples.**

- EXP-060 (partly): MT centroid depths need vetting as a reference: catalog-specific offsets and default depths
- EXP-069 [withheld] (unresolved): Independent depth references disagree by several km offshore, and each has a known bias
- EXP-045 [withheld] (looped, runs 2): Benchmark datum ambiguity confounded decisions (Lange, the collaborator's catalog, Hypoinverse station datum)
- EXP-065 (partly): Network 1D baseline arm (PI request, 12-05): beat every 3D arm on offshore MT depth, failed Axial and onshore, and agreed with centroids partly by construction
- EXP-066 {corrected} (failed, runs 2): v6.2 column arms selected on MT centroids: no 3D column beat v0.4.2 in two scoring stages; full relocation held
- EXP-043 (partly): Validation references share stations or pickers with our catalog (Axial cabled array; Niksejel & Zhang OBS catalog)
- EXP-056 (unresolved): The Gorda depth prior is genuinely weak
- EXP-156 {corrected} (failed): Q2 report said "no local catalog exists" at Gorda while the Niksejel & Zhang (2026) catalog was arriving on disk

**Earliest signal.** 2026-11-24: the D-B073 choice depended on whether Lange depths are below sea level or below the seafloor, and that stayed open for 12 days (EXP-045).

**Stop rule.** Keep a reference registry: datum, location model, stations and pickers, known bias. Use at least two independent reference types per region, and report their spread as the floor of validation accuracy. A reference built with the same assumption as one candidate cannot score that candidate.

## AP-17. Expensive compute before the cheap check

Full reruns, ensembles and multi-tile launches ran before the cheapest check that could have changed the decision. 816 of the 1,163 tomoDD core-h went into ensembles, their calibration and the null truth, all around a mean model that had not been validated (project compute inventory, rows A11-A15).

**Ledger examples.**

- EXP-092 (looped, runs 3): The ensemble ran three times before the mean model was checked against external depth references
- EXP-028 (failed): 0.5 Hz high-pass rerun made magnitudes worse and lost 21 % of events
- EXP-102 (superseded, runs 3): All tiles launched at damping 1000 before checking conditioning; Blanco and Oregon over-damped; ~10 test pipelines superseded within a day
- EXP-114 (failed): Whole-catalog tomoDD relative relocation (B5 on v0.3.1) did not improve the catalog and put 869 events above the surface
- EXP-030 {corrected} (worked): ComCat hypocentres sat 3.5 km from MT centroids where our 3D catalog sat 18.9 km: a cheap check possible from 09-29 with a centroid fetch
- EXP-013 {corrected} (superseded, runs 4): Double-difference relocation stage looped through four designs; the NonLinLoc SSST coherence stage replaced the tomoDD DD stage (D-B084)

**Earliest signal.** 2026-10-01 to 10-05: all amplitudes were rerun to test a 0.5 Hz high-pass; the rerun made magnitudes worse and lost 21 % of events. A first run on the largest matched events is the cheap test this rule proposes; it was not tried, so whether it would have shown the result is untested (EXP-028).

**Stop rule.** Before any run longer than about one core-day, write down the cheapest test that could change the decision and run it first. Compare against free references, such as ComCat against MT centroids, before tuning anything.

## AP-18. Coordination and session loops

Parallel sessions collided, IDs clashed, unattended sessions stalled on prompts, and restarts killed jobs. The PI spent many messages on status, recovery and finding deliverables.

**Ledger examples.**

- EXP-285 {corrected} (partly, runs 6): Several parallel sessions confused the PI and each other
- EXP-220 {corrected} (partly, runs 3): Decision IDs collided between parallel sessions
- EXP-261 {corrected} (partly, runs 3): Unattended sessions stalled on tools that wait for a person
- EXP-217 (failed, runs 6): Session restarts killed in-session jobs and workflows
- EXP-219 {corrected} (failed): Parallel sessions collided in the shared main working tree
- EXP-200 {corrected} (partly, runs 19): Status polling: the PI asked for updates about nineteen times
- EXP-284 {corrected} (partly, runs 14): Context recovery: 'where are we?' asked about fourteen times
- EXP-277 {corrected} (looped, runs 13): Deliverables must be where the PI looks: figures and reports were not found about thirteen times
- EXP-218 [withheld] {corrected} (failed): Watchers that never fired and repeated blocked sleep loops

**Earliest signal.** 2026-10-19: the PI first asked that work survive disconnects; this was asked about 14 times in all (mined count, not reproduced) (EXP-276).

**Stop rule.** Keep a registry of sessions (owner, branch, worktree, ID block). Take IDs from a locked counter. Run detached jobs with step markers and a status file. Never use a waiting tool in unattended work. Every reply that names a deliverable gives its absolute path or URL.

## AP-19. The PI as the only plausibility check

The PI doubted the offshore depths about nine times between 11-23 and 12-07, about six of them before the 11-30 root-cause step and four before v6.1 was registered, and pointed to the full-text literature repeatedly. About 65 of 71 parsed multiple-choice answers (92 %) took the option marked Recommended. Agents ran no routine sanity panel.

**Ledger examples.**

- EXP-208 (failed, runs 5): The PI caught physical implausibility before the agents did
- EXP-233 {corrected} (partly): Agent recommendations decided most PI multiple-choice answers (about 65 of 71 parsed, 92 %)
- EXP-047 {corrected} (looped, runs 9): Offshore depths: the PI doubted the depths about nine times between 11-23 and 12-07, about six of them before the 11-30 root-cause step
- EXP-187 {refuted as first stated; rewritten} (looped, runs 9): Offshore regions without a local catalog never got a literature gate, although the PI pointed to the full-text literature repeatedly
- EXP-100 (worked): Resolution-test design artefact caught by the PI: sensors sit above sources
- EXP-048 (failed): An agent explained 20-30 km Gorda depths as mantle earthquakes instead of questioning them

**Earliest signal.** 2026-11-22 06:46 PST: the PI asked whether the depths had been corrected or only the display datum (EXP-211); 2026-11-23 05:18-05:20 PST the PI asked why nothing above 12 km is resolved and whether tomoDD ray tracing has a discretisation problem (EXP-100, EXP-230). Track A notes of 11-22 already showed the deep bias (EXP-047).

**Stop rule.** At the second PI doubt about the same quantity, stop building. Compare against published studies and independent catalogs region by region, and trace the cause. At every new version, produce and read a sanity panel without being asked: above-surface count, depth sections against literature ranges, model velocities at standard depths against published columns.

