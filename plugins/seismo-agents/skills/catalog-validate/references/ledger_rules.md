# Ledger entries cited by this skill

Lesson and agent rule of every experiment-ledger entry that `SKILL.md` and the reference files cite, copied from
the public-safe Cascadia experiment ledger (distill workflow, 2026-12-07). Use it to see why a rule exists. Search
the full ledger (project-memory skill) before rerunning anything similar. Fields: outcome (worked, failed, looped,
superseded, abandoned, paused, partly, unresolved), times repeated when known, confidence, decisions.

**EXP-002. Magnitude station-term inversion had stopped unconverged (LSQR istop 7)** (worked; confidence high; D-B091)
- Lesson: Check the convergence flag of every iterative solve, because an unconverged solve can shift weakly tied parameters a lot with almost no change in residual.
- Rule: After every iterative least-squares solve, assert the stop flag means convergence; stop and rerun if it hit the iteration limit.

**EXP-010. Track A silently dropped 6.75 % of arrivals beyond the tile's grid box** (worked; confidence high; D-B009, D-B012, D-B074)
- Lesson: Count arrivals given and arrivals used per event, because locators can skip phases without warning.
- Rule: After every relocation run, compare arrivals in the input with arrivals in the output per event; stop if more than 1 % are missing without a recorded reason.

**EXP-011. Track A (the first 3D NonLinLoc relocation) made most of the offshore deepening; acceptance looked offshore nowhere** (failed; confidence high; D-B004, D-B024, D-B028, D-B049, D-B057, D-B119, D-B122, D-B158, D-B159)
- Lesson: The location step, not the tomography, made most of the offshore deepening; the ANSS check saw it and it was read as 'poorly constrained'.
- Rule: When a relocation makes poorly constrained events deeper than both the input catalog and the network catalog, treat it as model bias: score that step against MT centroids and published local catalogs per region before it becomes the start of anything.

**EXP-016. LOCGAU2 model error pulled events toward short travel times** (worked; confidence high; D-B065, D-B069)
- Lesson: Run the locator on synthetic perfect data in the exact production configuration before trusting its depths.
- Rule: Before a production relocation, relocate synthetic events with exact times in the production template; stop if any ends above the surface or the median depth error exceeds one grid cell.

**EXP-020. S-P 0.5 s longer than the model offshore pointed to a path-average Vp/Vs error; it was patched only in the top 2.5 km** (partly; confidence medium; D-B051, D-B065, D-B070, D-B073, D-B159)
- Lesson: An S-P excess that is nearly constant per event and grows with path length is a path-average model error, not only a near-surface one.
- Rule: When observed S-P exceeds the model's, test both a near-surface and a path-average Vp/Vs change and score each on distant-station events as well as near-station ones.

**EXP-024. SSST station-term schedule chosen four times, three of them on held-out relative fit; most regions drifted 0.2-0.5 km deeper per schedule** (looped; repeated 4x; confidence high; D-B093, D-B095, D-B096, D-B100, D-B103)
- Lesson: A score that cannot see the error you care about will optimise it away; add an absolute reference to every station-term choice.
- Rule: Score every station-term or SSST schedule on both relative fit and an absolute depth reference (local catalogs, S-P near stations); stop iterations when absolute depths drift.

**EXP-025. Station terms and depth trade off (Pujol null space); the near-surface Vp/Vs model fix was deferred twice** (unresolved; repeated 2x; confidence high; D-B085, D-B096, D-B100, D-B103, D-B157, D-B161)
- Lesson: Station terms can move depths systematically when the shallow model is wrong; a pre-registered test exposed it, but the model fix was deferred.
- Rule: Whenever station terms are used, report depth with and without terms per region; if they differ by more than the target accuracy, fix the near-surface model before registering the catalog.

**EXP-030. ComCat hypocentres sat 3.5 km from MT centroids where our 3D catalog sat 18.9 km: a cheap check possible from 09-29 with a centroid fetch** (worked; confidence medium; D-B118, D-B122, D-B157)
- Lesson: A table fetched for one purpose can be the cheapest validation for another.
- Rule: At project start, inventory every external reference on disk (MT tensors, network catalogs, local catalogs) and wire each into the acceptance report for every quantity it can check (depth, magnitude, epicentre).

**EXP-035. Events above the surface in the input catalog: first fixed as a display datum, then traced to the association locator having no free surface (D-B055)** (worked; repeated 2x; confidence high; D-B055, D-B056, D-B057)
- Lesson: Check whether a locator can represent the free surface and test the above-surface fraction at every stage of a catalog chain.
- Rule: At every location stage, compute the fraction of events above the solid surface; stop if it is above 0 and trace the cause before the next stage.

**EXP-036. A collaborator catalog's depths were replaced on the above-surface invariant alone (D-B057), without scoring old and new offshore** (failed; confidence high; D-B055, D-B057, D-B158)
- Lesson: An above-surface share describes the shallow tail of a catalog, not its bulk; replace depths only after the new set beats the old one on external references.
- Rule: Before adopting a relocation that replaces an upstream catalog's depths, compute both catalogs' offsets against MT centroids and published local catalogs per region; stop if the new catalog is farther in any region.

**EXP-038. Quality tiers depend on the same model as the depths, so they cannot flag model bias** (partly; confidence high; D-B003, D-B122)
- Lesson: Depth-quality labels from the same model as the locations cannot detect model bias; use independent data or perturbation tests.
- Rule: When assigning depth quality, add at least one model-independent test (S-P at nearest station, jackknife, alternative model); stop calling a depth reliable if only model-internal criteria support it.

**EXP-041. Acceptance of v6.0/v6.1 used internal checks and near-station sites only (above-surface, Axial, Hirao, Lange); MT +17.1 km and Nootka seaward +33.4 km were not in it** (failed; confidence high; D-B049, D-B050, D-B085, D-B100, D-B103, D-B104, D-B110, D-B118, D-B157, D-B158, D-B159, D-B163)
- Lesson: A catalog can pass every gate and sit 17 km too deep offshore if no gate looks offshore.
- Rule: Do not register a catalog until its acceptance includes MT-centroid offsets and published-bound checks for every region with seismicity; a region failing beyond its uncertainty blocks registration or is excluded from depth claims in writing.

**EXP-042. Per-step scorecard of every catalog step against fixed external references (12-06) located the deepening at the first 3D NonLinLoc step** (worked; confidence high; D-B158, D-B159, D-B160, D-B161, D-B162)
- Lesson: A per-step scorecard against fixed external references is the cheapest way to find where a chain goes wrong, and it costs minutes.
- Rule: Keep one scorecard (fixed events, fixed references, fixed metrics) and append a row for every catalog step; stop the chain when a step moves any offshore metric away from the references by more than its uncertainty.

**EXP-043. Validation references share stations or pickers with our catalog (Axial cabled array; Niksejel & Zhang OBS catalog)** (partly; confidence high; D-B042, D-B118)
- Lesson: Agreement with a catalog that shares our stations, picker or model is not validation. Shared geometry shares the same depth trade-offs.
- Rule: For every reference catalog, record stations, picker, velocity model, locator and datum; mark it 'independent' only if it differs in model and in at least the nearest stations, and weight validation verdicts accordingly.

**EXP-044. Station-distance depth signal seen five times before the root cause was traced** (looped; repeated 5x; confidence high; D-B057, D-B110, D-B111, D-B119, D-B122)
- Lesson: Depth that grows with distance to the nearest station is a location-chain error, not geology. Flagging the events does not remove the cause.
- Rule: If depth increases with nearest-station distance in any region (bootstrap interval excluding zero), mark all depths in that region unvalidated, stop depth interpretation, and test the velocity model (mantle velocity, Moho depth) and station terms before going on.

**EXP-045. Benchmark datum ambiguity confounded decisions (Lange, the collaborator's catalog, Hypoinverse station datum)** (looped; repeated 2x; confidence high; D-B057, D-B073)
- Lesson: Offshore, a depth without a datum is unusable: water depth is 2-3 km.
- Rule: Every depth prior and every catalog must carry its datum (bsl, bsf, station datum, or model top) and the evidence for it. If it is unknown, settle it before the number enters any decision.

**EXP-046. Response to the 11-24 literature flags: four regional patches and depth flags instead of a search for the shared cause** (looped; repeated 4x; confidence medium; D-B049, D-B050, D-B051, D-B052, D-B055, D-B057, D-B058, D-B073, D-B085, D-B100, D-B103, D-B110, D-B119, D-B122, D-B163)
- Lesson: When an external check fails the same way in several regions, look for a shared upstream cause before regional patches.
- Rule: If three or more regions fail the same external check in the same direction, stop regional fixes and trace the shared inputs (start model, forward code, picks, datum).

**EXP-047. Offshore depths: the PI doubted the depths about nine times between 11-23 and 12-07, about six of them before the 11-30 root-cause step** (looped; repeated 9x; confidence medium; D-B055, D-B057, D-B103, D-B122, D-B158, D-B159, D-B162, D-B163)
- Lesson: When the PI doubts the same quantity more than once, treat it as a stop signal for a root-cause hunt against external evidence, not as a prompt for another local patch.
- Rule: Keep a count of PI doubts per quantity; at the second doubt about the same quantity, pause new builds, compare the quantity region by region with published studies and independent catalogs, and trace the cause before building another version.

**EXP-048. An agent explained 20-30 km Gorda depths as mantle earthquakes instead of questioning them** (failed; confidence high; D-B122, D-B159)
- Lesson: If a result needs unusual physics to be true, suspect the computation first.
- Rule: When an explanation needs depths beyond the setting's thermal or published seismogenic limit, check the published depth ranges for that setting before offering it; if the depths lie outside, report a probable computation error. Mantle earthquakes as such are normal in young oceanic plates (Gorda, Juan de Fuca bend faults): the error here was 20-30 km depths in a plate about 5 Myr old whose published limit is 9.5-15 km below the seafloor.

**EXP-049. 11-24 region-by-region literature depth comparison found offshore depths far too deep; it never became an acceptance gate** (partly; confidence high; D-B049, D-B050, D-B051, D-B057, D-B085, D-B119, D-B122, D-B157)
- Lesson: A literature comparison that is not turned into gates fades within days, and the label 'unconstrained' hid a systematic model bias.
- Rule: Turn each published depth range into a per-region acceptance check (median and p90 against the published bound, datum stated); when a region fails and lacks near stations, label it 'model-controlled' and test alternative models, not just 'unconstrained'.

**EXP-050. Catalog v5.0 acceptance compared versions with each other and with the Axial target; Explorer at 35 km bsl passed** (superseded; confidence high; D-B058, D-B059)
- Lesson: Comparing a catalog only with its predecessors cannot detect a bias they share.
- Rule: Every acceptance report needs at least one external reference per region (published bound, local catalog or MT centroid); version-to-version tables are diagnostics, not acceptance.

**EXP-051. Catalog v5.1: Axial 81 % and paired Hirao and Lange checks; MT offset +14.2 km and Nootka seaward +30.5 km never computed** (superseded; confidence high; D-B058, D-B065, D-B069, D-B080)
- Lesson: Paired literature checks covered the well-recorded regions; the worst regions were the ones with no local catalog, where a bound or MT check was needed.
- Rule: List the regions without a paired reference and give each a published-bound or MT-centroid check; a region with neither cannot pass acceptance for depth.

**EXP-052. The Axial 85 % target was chased through six catalogs and arms while the tens-of-km offshore error went unscored** (looped; repeated 6x; confidence high; D-B073, D-B085, D-B100, D-B103)
- Lesson: Effort followed the gate, not the size of the error.
- Rule: Rank depth problems by size times the number of events affected before choosing what to fix; a sub-km miss at one site must not hold the queue while other regions are off by more than 10 km.

**EXP-053. Gorda plate depths sit below the published brittle layer in every catalog, including the collaborator's** (unresolved; confidence medium; D-B118, D-B122)
- Lesson: Agreement among catalogs built with similar data and model families is not validation.
- Rule: Where all catalogs agree but no independent local reference exists, treat the agreement as possible shared bias until an independent reference (near-OBS S-P, depth phases, MT centroids of small events) decides.

**EXP-054. Blanco east vs west of 128.6 W isolated the start model as the cause (same OBS, picks and code)** (worked; confidence high; D-B005, D-B158, D-B159)
- Lesson: A step in depth error at a boundary of the start model's sources, with the same stations on both sides, points to the model.
- Rule: Map depth offsets against the provenance map of the location model; a step at a provenance boundary with shared stations means the model, not the data or the code.

**EXP-055. Aggregate pairing hid segment failures at Blanco** (failed; confidence medium; D-B085)
- Lesson: An aggregate offset within tolerance can hide a 10-15 km bias in one segment.
- Rule: Stratify every literature pairing by sub-segment and by velocity-model provenance boundary. Fail if any stratum with n >= 20 exceeds the tolerance.

**EXP-056. The Gorda depth prior is genuinely weak** (unresolved; confidence medium; D-B118, D-B119)
- Lesson: Where priors are weak, the gate must say so.
- Rule: Attach a confidence to each sub-region prior. A low-confidence prior triggers an investigation, not a rejection.

**EXP-057. The Explorer sediment hypothesis of 11-24 was never tested** (abandoned; confidence high; D-B049)
- Lesson: A plausible hypothesis in a report is worthless until someone runs its test.
- Rule: Give every recommendation in a report an owner, a test and a deadline in the status file; review open items before each version registration.

**EXP-058. Register now, fix later: four catalog versions registered below the 85 % Axial target and built upon** (looped; repeated 4x; confidence high; D-B059, D-B085, D-B100, D-B108, D-B110, D-B111, D-B163)
- Lesson: A version that fails its acceptance target should stay a candidate.
- Rule: Do not recommend registering a catalog that fails any acceptance target; label it a candidate, state the failure, and fix the cause before release.

**EXP-060. MT centroid depths need vetting as a reference: catalog-specific offsets and default depths** (partly; confidence medium; D-B122, D-B157)
- Lesson: Depth references themselves carry fixed depths and agency biases, so they must be filtered before use.
- Rule: Before using MT centroids or network depths as a reference, drop fixed or default depths and compare agencies; state which reference and filter each score uses.

**EXP-061. Validation stage compared catalogs with their parents and with onshore-dominated ANSS medians** (failed; confidence high; D-B110)
- Lesson: Compare every catalog version with fixed independent references by region, and report reference coverage, rather than comparing with the previous version.
- Rule: When validating a catalog, compute offsets per region against the same independent references used for earlier versions; stop if any region with more than 1,000 events has no reference.

**EXP-062. Root cause found 11-30 (D-B119): impossible ridge-axis depths treated as a computation error; near-only vs far-only scans and a mantle swap showed the unresolved start model has no oceanic Moho** (worked; confidence high; D-B055, D-B119, D-B122)
- Lesson: When near and far picks prefer different depths, the model along the long paths is wrong.
- Rule: For any population with implausible depths, run near-only and far-only depth scans and a mantle-velocity swap; if near and far disagree or depth moves more than 5 km at equal misfit, the depths are model-controlled.

**EXP-063. Acceptance redesigned for v6.2: MT centroids, axis D90, jackknife depth flag, independent catalogs** (partly; confidence medium; D-B122, D-B139, D-B162)
- Lesson: Depth reliability should come from data perturbation and independent references, not from model-internal quality labels.
- Rule: When flagging depth reliability, rerun each event with stations left out; stop calling a depth reliable if it moves more than 2 km.

**EXP-064. Correcting the oceanic column fixed small-event ridge depths but not the +14 km moment-tensor offset; a network 1D model did** (partly; confidence high; D-B119, D-B120, D-B122, D-B137, D-B138, D-B155, D-B156, D-B157, D-B162)
- Lesson: Several depth metrics disagreed, which pointed to more than one cause. A simple published 1D model is a needed baseline: it beat every 3-D column on large-event centroids.
- Rule: Score every candidate model on several independent depth metrics (near-station small events, moment-tensor centroids, ridge-axis depth, onshore reference) and always include a published 1D baseline; if the metrics disagree, look for a second cause before choosing.

**EXP-065. Network 1D baseline arm (PI request, 12-05): beat every 3D arm on offshore MT depth, failed Axial and onshore, and agreed with centroids partly by construction** (partly; confidence high; D-B122, D-B137, D-B157)
- Lesson: A complex 3D product that is far worse offshore than the network 1D locations is wrong somewhere.
- Rule: For every catalog version, report median |z - z_MT| and |z - z_ComCat| per region next to a network-1D baseline; stop if the new product is worse than the baseline offshore by more than its stated uncertainty.

**EXP-066. v6.2 column arms selected on MT centroids: no 3D column beat v0.4.2 in two scoring stages; full relocation held** (failed; repeated 2x; confidence high; D-B137, D-B138, D-B155, D-B156, D-B157)
- Lesson: Changing offshore columns did not close the gap to independent depths, which pointed to an error outside the column choice.
- Rule: If several plausible model variants all miss an independent reference by a similar amount, stop tuning the model and look for a shared error (forward code, corrections, reference quality).

**EXP-067. S-P at the nearest OBS: a model-light depth check run only on 12-06** (partly; confidence medium; D-B158, D-B161)
- Lesson: Run an S-P-at-nearest-station depth check and a station-elevation-versus-model-surface check at the first relocation.
- Rule: Before accepting any relocation, compute S-P depths for events within 5 km of a station and station depth minus model surface for every station; stop if the mismatch exceeds 0.3 km or S-P depths differ by more than 2 km.

**EXP-069. Independent depth references disagree by several km offshore, and each has a known bias** (unresolved; confidence high; D-B157, D-B161)
- Lesson: Choose references by independence and know their biases; report the spread, not one winner.
- Rule: Use at least two independent reference types per region (local OBS catalog, MT centroid, near-OBS S-P, depth phases) and report their spread; never tune the catalog to a single reference.

**EXP-070. Beyond about 20 km from a picked OBS our picks do not fix depth: the start or the model sets it** (worked; confidence high; D-B161, D-B162)
- Lesson: Depth reliability depends on the distance to the nearest picked station, not on tier labels.
- Rule: Treat depth as measured only where a station with an S pick lies within about 1.5 focal depths (CONSTITUTION B5) or a start-dependence test passes; elsewhere report the across-model spread and keep those depths out of depth science.

**EXP-072. Our pick set lacked the stations that published studies relied on** (unresolved; confidence high; D-B159)
- Lesson: If the reference study used stations you lack, your depths there are model depths.
- Rule: For each reference study, list its stations and check whether they are in the pick set; where they are not, label the sub-region model-controlled and ask for the data (here SeaJade picks).

**EXP-073. After the ray-tracer fix, codes that never used it still put Blanco events too deep against a published local catalog: the model remains the main cause** (unresolved; confidence high; D-B162)
- Lesson: A found bug is rarely the whole cause; check the results the bug could not have touched.
- Rule: After fixing a bug, list the results it cannot have affected (other codes, earlier steps) and check whether the symptom is there too before calling it the cause.

**EXP-074. Priors scorecard of catalog versions (this audit)** (worked; confidence high; D-B085, D-B122)
- Lesson: The drift from the collaborator's catalog to v6.1 is visible in one table, which was never computed until now.
- Rule: Keep a scorecard for each catalog version against the priors table and show it in the version README.

**EXP-076. Offshore start model (D-B005): continental Vp(Vs) rule with a Vp/Vs floor and a generic young-ocean 1D, never compared with published oceanic structure** (failed; confidence high; D-B001, D-B004, D-B005, D-B119, D-B122, D-B159)
- Lesson: An offshore start model taken from a continental conversion carried no slow top and no oceanic Moho, and every later step kept it where the data did not resolve.
- Rule: Before adopting any start model, tabulate its columns at each tectonic setting against published refraction and OBS location models (seafloor-referenced); stop if a continental Vp(Vs) rule or a Vp/Vs floor is applied to oceanic crust, or if the Moho or slow top is missing.

**EXP-080. Forward-consistency study (D-B028): production NonLinLoc grids 1.5-2 % too slow, fixed downstream; P-7 (effect on Track A depths) never run** (partly; confidence medium; D-B004, D-B028, D-B031, D-B158, D-B162)
- Lesson: Checking travel-time grids against a converged reference found a 1.5-2 % bias in production grids; the follow-up that would have measured its depth effect on the start catalog was dropped.
- Rule: Before using any travel-time grid in production, compare it with a grid-converged reference and exact 1D times; when a bias is found, measure its depth effect on catalogs already built with it before moving on.

**EXP-081. tomoDD ray-tracer floor (mins = 10 km) known on 11-22, absorbed into per-station corrections and not reopened; found to bias tomoDD runs on 12-06/07** (failed; confidence high; D-B015, D-B026, D-B028, D-B031, D-B046, D-B054, D-B081, D-B162)
- Lesson: A forward-code error absorbed into station constants after a check in a smooth model biased every later tomoDD inversion and relocation, because every later test used the same code; catalogs located with another code met it only through the velocity model.
- Rule: At adoption and after every change of model class, compare the forward code against exact 1D times and an independent solver on production paths, P and S by distance; never absorb a code-vs-reference difference into station constants.

**EXP-084. P-4 station corrections absorbed a code error into station constants and were reused across start models** (failed; confidence high; D-B028, D-B031, D-B046, D-B162)
- Lesson: Station constants fitted to a forward-code error hide its distance dependence and go stale when the code or model changes.
- Rule: Do not correct a forward-code error with station constants; fix the code. If a correction is unavoidable, store the code version and model it was built in, and rebuild it whenever either changes.

**EXP-089. Planned robustness inversions (1D start, Delph start, jackknife, no-OBS, restoring) were never run** (abandoned; confidence medium; D-B018, D-B030)
- Lesson: The one test designed to expose start-model dependence, an inversion from an independent 1D start, was planned and never run.
- Rule: Before interpreting a tomography model, run at least one inversion from a structurally different start (1D or another published model) and mask nodes where the two disagree beyond the stated tolerance.

**EXP-090. Bayesian ensemble failed its synthetic calibration gate for Vp and Vs (v0.3.2) and was passed by inflating spreads (D-B094)** (failed; repeated 2x; confidence high; D-B030, D-B032, D-B076, D-B094, D-B099, D-B111)
- Lesson: The ensemble spread did not cover the truth for Vp and Vs in its own synthetic test because every member under-recovered the truth (regularisation bias); inflating the spread patched the gate rather than passing it.
- Rule: Before a full ensemble, run a 10-member synthetic coverage pilot; if coverage fails, find which error (start model, forward, regularisation) the members share before scaling up.

**EXP-091. Inverse crime: resolution tests, ensemble calibration and the null truth used the same ray tracer as the inversion** (failed; confidence high; D-B030, D-B094, D-B111, D-B112, D-B162)
- Lesson: Synthetic tests made with the inversion's own forward operator cannot reveal errors in that operator.
- Rule: Generate at least one synthetic test with a different forward solver (eikonal, finite difference, or a finer tracer) than the inversion uses; report its recovery separately.

**EXP-092. The ensemble ran three times before the mean model was checked against external depth references** (looped; repeated 3x; confidence high; D-B030, D-B032, D-B094, D-B099, D-B111, D-B112, D-B162)
- Lesson: Most of the compute went into quantifying uncertainty around a model whose mean had not been validated, and all of it must be redone.
- Rule: Do not start an ensemble until the mean model passes the external validation gate (independent depths, literature columns, forward check); spend compute on validation first.

**EXP-093. tomoDD silently clips velocities (Vp at most 8.7, Vs at least 0.8 km/s); seen on day one, understood on day fifteen** (partly; confidence high; D-B160)
- Lesson: A velocity sitting exactly on a round value was a code bound, not geology.
- Rule: List every hard bound in an inversion code at adoption; after each run, count nodes at a bound and stop if any resolved node sits there.

**EXP-094. Grid sampling of thin slow layers and of gradients caused errors four times in different tools** (looped; repeated 4x; confidence medium; D-B028, D-B076, D-B128, D-B160, D-B161)
- Lesson: The same class of error (point sampling of thin layers) came back in every tool because there was no shared test for it.
- Rule: Keep one thin-layer test (a 1-2 km slow layer over a half-space, exact 1D times) and run it for every grid builder and inversion code at its production spacing.

**EXP-095. Travel-time misfit cannot tell offshore depths 10 km apart, yet models and recipes were chosen by misfit** (failed; confidence medium; D-B001, D-B046, D-B119, D-B160)
- Lesson: Travel-time misfit could not distinguish depths that differed by 10 km, so depth needs external constraints.
- Rule: Never select a velocity model or depth solution by misfit alone where station spacing exceeds about twice the focal depth; use independent depth references or depth phases.

**EXP-098. Superseded decision chains in Track B** (superseded; confidence high; D-B007, D-B010, D-B019, D-B020, D-B021, D-B028, D-B029, D-B030, D-B031, D-B032, D-B048, D-B053, D-B078, D-B084, D-B085, D-B094, D-B099, D-B103, D-B122, D-B157, D-B159, D-B162)
- Lesson: The longest chain (offshore depth) had six links because each fix targeted a symptom (Axial target, terms, columns) before the shared causes.
- Rule: When a decision is amended for the second time, write down the shared cause hypothesis and test it before the third amendment.

**EXP-099. Six tomography versions (v0.3.0-v0.4.2) left the unresolved offshore columns at the start model; every catalog was relocated in essentially the same offshore model** (looped; repeated 6x; confidence high; D-B038, D-B044, D-B046, D-B049, D-B077, D-B082, D-B083, D-B099, D-B107, D-B109, D-B119, D-B122, D-B159)
- Lesson: Where the tomography has no resolution, a new model version is the start model with a new label; relocating in it cannot change depths there.
- Rule: For every model version, report the share of hypocentres that sit in nodes equal to the start model; if most offshore hypocentres do, check the start model against published structure before relocating in the new version.

**EXP-100. Resolution-test design artefact caught by the PI: sensors sit above sources** (worked; confidence high; D-B029)
- Lesson: A resolution claim that contradicts the geometry is a test-design error until shown otherwise.
- Rule: Place spikes or checkers where stations and rays are (under stations, at DWS-passing nodes) as well as on a regular grid; before reporting 'unresolved', check each test node's DWS and nearest-station distance.

**EXP-106. Checkerboard recovery is zero at 9, 12, 21 and 25 km in every tile: a likely test-design artefact never verified** (unresolved; confidence medium; D-B018, D-B049, D-B109)
- Lesson: Resolution masks with identical depth gaps in every tile were used without checking whether the gaps came from the test pattern.
- Rule: When resolution is zero at the same depths in every region, shift the test pattern by half a cell in depth and rerun before using the mask.

**EXP-109. Impossible Vp/Vs in the merged model (down to 1.275) reverted to the reference only after relocation showed the damage** (partly; confidence high; D-B046, D-B049, D-B050, D-B051)
- Lesson: Physically impossible Vp/Vs values were documented but not acted on until relocations in that model went wrong.
- Rule: Before a velocity model is used for relocation, check every node against physical bounds (Vp/Vs 1.6-3 in crust, Vp 1.5-8.5 km/s); stop and trace the cause if any resolved or ray-sampled node violates them.

**EXP-113. Shallow-crust Vp/Vs rule (>= 2.1 in the top 2.5 km offshore) chosen to meet the Axial target; worsened Blanco** (partly; confidence high; D-B069, D-B070, D-B073, D-B076)
- Lesson: Patching a model to pass one acceptance target moved another region away from its reference.
- Rule: Score every model patch against all independent references at once (local catalogs, MT centroids, ComCat) and derive the patch from published columns, not from the target it must pass.

**EXP-115. Ensemble prior did not include the offshore alternative that mattered (oceanic crust and mantle)** (failed; confidence high; D-B030, D-B032, D-B122)
- Lesson: An ensemble whose priors are variants of one model cannot express the uncertainty of choosing that model.
- Rule: Build ensemble priors from structurally different published models for each setting (including oceanic crust/mantle offshore), and check that the prior spread covers the published range at each depth.

**EXP-116. Near-station travel-time errors: negative times in 101 of 1,392 grids, fixed at the source** (worked; repeated 2x; confidence high; D-B052, D-B128)
- Lesson: Impossible travel times were fixed where they arose, with assertions that fail on any negative node.
- Rule: Assert physical bounds (times >= 0, monotonic with distance) on every grid written; when one fails, trace it to the step that produced it and never clamp.

**EXP-118. Re-inversion with re-timed picks (v0.4.0): small changes, and a 1e-6 s perturbation moved 5.7 % of Blanco events by more than 1 km** (worked; confidence high; D-B077, D-B082)
- Lesson: Comparing model changes against a measured numerical noise floor separated real changes from solver noise, and showed some event depths were unstable to tiny perturbations.
- Rule: With every model change, rerun with a negligible perturbation and report changes relative to that noise floor; flag events that move more than 1 km under it as unstable.

**EXP-123. The tile pilot was rerun four times in 17 hours, each round finding a new computation defect** (looped; repeated 4x; confidence high; D-B155, D-B156, D-B157, D-B158, D-B160, D-B161, D-B162)
- Lesson: Verify the forward and the inputs before running many arms; otherwise each round re-argues the previous one.
- Rule: Before a multi-arm pilot, check forward times against exact 1D or an independent code, origin-time consistency with the picks, and the start construction; launch arms only when all three pass.

**EXP-124. v0 model audit checks only Moho depth and mantle Vp; it would pass the fast-top columns that put Nootka events about 30 km too deep** (partly; confidence high; D-B119, D-B159)
- Lesson: A start-model audit that tests only the bottom of the crust misses the shallow layers that control near-station times and therefore depth.
- Rule: Audit every offshore column from the seafloor down: top-layer Vp and Vp/Vs, vertical P and S times to 2, 5 and 12 km below the seafloor, Moho depth and mantle Vp, and the model seafloor at each station, each against published local location models of the same setting; fail any column outside the published range.

**EXP-125. Model v0.4.3 (oceanic crust and mantle where unresolved): at least seven build fixes in one day, three after PI looks at slices; never registered** (looped; repeated 7x; confidence medium; D-B122, D-B128, D-B155, D-B156, D-B157)
- Lesson: A model patch built under pressure needed about seven fixes in one day because the grid builder had never been tested on thin slow layers.
- Rule: Before building a model class with new features (thin slow layers, sharp Moho), write grid-builder unit tests for them (no negative times, cell-averaged slowness, convergence) and run them first.

**EXP-126. Joint inversion kept the starting catalog's depths only because velocities absorbed an origin-time error** (failed; confidence high; D-B158, D-B160, D-B161)
- Lesson: A joint inversion that agrees with a reference may be turning a timing error into velocity.
- Rule: Refit origin times to the picks in the run's own model before any run started from another catalog; reject any joint result with Vp above about 7 km/s within 3 km of the seafloor or Vp/Vs below sqrt(2).

**EXP-127. Corrected start model v0.5.0 fixed Nootka but deepened Blanco: its slow-top S delay was about twice what the data allow** (partly; confidence high; D-B159, D-B160, D-B161, D-B162)
- Lesson: A literature slow top must still match each OBS's observed S delay.
- Rule: Before adopting a slow-top model, compare its vertical S delay under every OBS with the observed S static or Ps delay; stop if it exceeds the data by more than about 0.2 s at most stations.

**EXP-128. An independent forward code (TomoATT) exposed the tomoDD ray-tracer error in one night** (worked; confidence high; D-B021, D-B162)
- Lesson: Cross-code comparison catches what self-consistency tests cannot.
- Rule: Run every production forward against an independent code with a different algorithm on the real geometry before the first inversion and after every change of model class.

**EXP-129. Agreement between pilot arms that shared the same ray tracer was read as confirmation; several findings reversed once the tracer was fixed** (failed; confidence high; D-B161, D-B162)
- Lesson: Arms that share a code path, model or correction are not independent witnesses.
- Rule: Treat agreement among arms that share a forward code, model, start catalog or correction as one result; confirm with at least one arm that shares none of them before calling a depth data-held.

**EXP-130. Two-sided start test exposed a one-sided start bug (P16) that had biased earlier convergence results** (worked; confidence medium; D-B161)
- Lesson: A start test is only informative if starts bracket the answer on both sides.
- Rule: In start-convergence tests, place starts on both sides of the current solution and check the realised start distribution before reading convergence.

**EXP-131. Locator comparison in one model (NonLinLoc, tomoDD, ADLoc, TomoATT grid search): the code matters little for absolute depth; the model and corrections set it** (worked; confidence high; D-B158, D-B160, D-B161, D-B162)
- Lesson: Changing the location code did not change depths much; the velocity model and corrections did, and a second code was valuable mainly as a forward check.
- Rule: When depths are wrong, compare at least two location codes on the same model first; if they agree, work on the model and corrections, not the code.

**EXP-142. Dependence audit: depth-free results survived; depth-based results failed, were withdrawn or are paused** (worked; confidence medium; D-B057, D-B111, D-B121, D-B122, D-B162, D-B163)
- Lesson: The divide between surviving and failed claims is exactly depth dependence.
- Rule: Tag every claim with its inputs (epicentre, time, depth, magnitude, model) and its catalog version; when an input is invalidated, list and downgrade every dependent claim at once.

**EXP-151. Implausible fault geometry read as structure: surfaces at 30-60 km, a swarm 30 km below the slab top** (failed; confidence high; D-B111, D-B122)
- Lesson: Faulting far below the setting's seismogenic limit (well below the brittle limit of a young plate, or far deeper than a slab's seismogenic thickness) is a location error before it is a discovery. Formal-error quality flags can say 'ok' for a model-biased depth.
- Rule: When a result implies faulting far below the setting's isotherm or published seismogenic limit (for a slab: far below its published intraslab depth range), or a ridge axis tens of km deep, stop the interpretation and open a catalog-error ticket with a location-chain test.

**EXP-157. Q2 depth-limit headline failed: implied brittle-base temperatures of 1064-1321 C** (failed; confidence high; D-B055, D-B115, D-B118, D-B119, D-B121, D-B122)
- Lesson: An implied brittle-base temperature far above 600-800 C is a location red flag. 'Robust under every control' meant robust to choices made on the same biased depths.
- Rule: Before any depth-limit claim, convert D90 to temperature with a cooling model; if it exceeds the accepted brittle limit by more than the thermal-model uncertainty, stop and audit the depths.

**EXP-169. Gorda depth gate (D-B118): INCONCLUSIVE/FAIL; M >= 4 depths 19.6-23.0 km below MT centroids and a near/far split showed location bias** (failed; confidence high; D-B118, D-B119, D-B122)
- Lesson: The gate worked as a kill switch. A bimodal offset with near-station events at zero and far events far off is a location bias, and should have redirected work to the location chain at once.
- Rule: In every depth comparison, split offsets by nearest-station distance and tier; a near-zero near-station offset with a large far-station offset kills the claim and opens a location-chain ticket.

**EXP-184. Offshore papers sat in the bibliography for months before their numbers were used** (failed; confidence high; D-B005, D-B085)
- Lesson: A paper in the bibliography is not a prior. It becomes useful only when its velocity model and depth statistics are extracted, with datum and locator, into a table the pipeline checks.
- Rule: When a paper about the study region enters a bibliography, extract its velocity model and hypocentre-depth statistics (value, datum, figure/table locator) into the priors table in the same session. Flag every sub-region that has no numeric prior.

**EXP-186. Abstract-level and memory-level citations stood in for full text** (failed; confidence high; D-B005)
- Lesson: Abstract-level and memory-level facts look like evidence but cannot carry numbers.
- Rule: Mark each literature fact with its source level (full text with locator, supplement, data release, abstract, memory). Numbers used in a model or a gate must come from full text, supplement or data release.

**EXP-187. Offshore regions without a local catalog never got a literature gate, although the PI pointed to the full-text literature repeatedly** (looped; repeated 9x; confidence high; D-B035, D-B036, D-B100, D-B103, D-B157, D-B158, D-B159)
- Lesson: Full-text studies are the external truth for both earth models and seismicity characteristics; regions without a pairable local catalog need gates built from published velocity columns and depth ranges.
- Rule: Before accepting any catalog, relocation or velocity model, fill a per-region table of published velocity columns (sediment, crust, Moho, mantle) and depth ranges or centroids with their datums; stop if the product violates them beyond the stated tolerance.

**EXP-202. Depth and model literature gathered seven times for different questions, with no standing reference table** (looped; repeated 7x; confidence medium; D-B049, D-B100, D-B115, D-B118, D-B122, D-B157, D-B159)
- Lesson: Without a registry, literature is read for the question of the day and its constraints are lost.
- Rule: Keep one reference registry per region (depth ranges, location models, catalogs with datum, MT centroids, source and page) that every acceptance report reads; add to it instead of searching again.

**EXP-205. A report asked the right depth question on 11-21, but nobody closed it** (abandoned; confidence high)
- Lesson: A good question in a report is lost unless it is tracked to closure.
- Rule: Copy every open question from a report into the status file with an owner and a closing test, and review them before each version registration.

**EXP-210. Catalog line v5.0-v6.1 withdrawn from the public atlas and depth bullets held after two weeks of relocation and tomography** (abandoned; confidence high; D-B104, D-B126, D-B162, D-B163)
- Lesson: The cost of a missing external check grows with every product built on top of it.
- Rule: Before building a new product version on a catalog, re-read the scorecard; if any offshore metric failed in the previous version, fix that first.

**EXP-211. Air quakes were a hard gate from 11-24; events tens of km below the brittle limit had no gate until 11-30** (partly; confidence high; D-B055, D-B056, D-B080, D-B119, D-B122)
- Lesson: Plausibility gates must be two-sided.
- Rule: Encode both bounds for each tectonic unit: above the solid surface, and below the deepest published or thermal limit of that unit (an isotherm, 600-800 C for oceanic lithosphere, or the published seismogenic thickness; for slabs, a published intraslab depth range below the slab top). In Cascadia's plates younger than about 10 Myr, the Moho plus 5-10 km was a usable proxy; it is not a general bound. A population beyond either bound is a computation error to trace.

**EXP-212. The project set aside its no-source-change rule to adapt tomoDD for other fixes (11-23 to 11-25), but the ray-tracer workaround that rested on it was never reopened** (failed; confidence medium; D-B028, D-B031, D-B034, D-B054, D-B081, D-B099, D-B162)
- Lesson: When a decision sets aside a constraint, the fixes it blocked stay blocked unless someone lists and reopens them.
- Rule: Record every constraint that blocks a fix as an assumption with its dependent workarounds; when a decision changes that constraint, list every dependent workaround and reopen it in the same session.

**EXP-226. Nuisance parameters absorbed computation errors and were read as structure** (failed; confidence high; D-B031, D-B103, D-B161, D-B162)
- Lesson: A large nuisance term is first a symptom to explain, then possibly structure.
- Rule: When a nuisance parameter (station term, static, origin time, correction) exceeds its physical prior, test with synthetics or an independent forward whether a computation defect produces it before interpreting it.

**EXP-233. Agent recommendations decided most PI multiple-choice answers (about 65 of 71 parsed, 92 %)** (partly; confidence medium; D-B049, D-B085, D-B100, D-B103, D-B108)
- Lesson: In practice the recommendation is the decision; it must carry the external evidence.
- Rule: In every multiple-choice question to the PI, state for the recommended option which external evidence (literature, independent catalogs) was checked and what would make it wrong, and mark irreversible options.

**EXP-237. Independent skeptics and verifiers changed about 40 % of analyst claims, but none tested the catalog against the literature** (worked; confidence high; D-B056, D-B096, D-B103, D-B118, D-B123, D-B137)
- Lesson: About two in five analyst claims needed a correction or a qualifier, so no analyst claim should reach the PI unverified.
- Rule: Before any result reaches the PI, run one independent skeptic per analyst with a per-claim verdict schema; if any claim is refuted or uncertain, fix the report and re-verify before sending.

**EXP-238. Refutations came only from skeptics that ran a new test, not from recomputation alone** (worked; confidence medium)
- Lesson: A skeptic that only recomputes numbers confirms; a skeptic that runs its own control or ablation refutes when it should.
- Rule: A skeptic must (1) recompute headline numbers with its own code from raw files and (2) run at least one new discriminating test the analyst did not run (control population, ablation, alternative solver, off-node control); without (2) it may not return 'confirmed' on a mechanism claim.

**EXP-244. Builders declared themselves ready; verifiers disagreed in 7 of 10 pieces** (failed; confidence medium)
- Lesson: 'Ready' from the author is not evidence; plan the fix and recheck round from the start.
- Rule: Treat a builder's ready flag as advisory; readiness is set only by an independent verifier, and every build workflow includes a fix + recheck round before results are reported.

**EXP-250. Validation metrics that could not see the error being feared** (failed; confidence high; D-B095, D-B096, D-B100, D-B103)
- Lesson: A metric that cancels common-mode errors cannot certify absolute depths or times.
- Rule: Before adopting an acceptance metric, inject the error you fear (a common depth shift, a constant time bias) into a copy and confirm the metric detects it; reject metrics that do not.

**EXP-262. Caveats became paper limitations and fixes waited for v6.2 while science was built on v6.1 depths** (superseded; confidence high; D-B110, D-B111, D-B115, D-B122, D-B163)
- Lesson: A depth caveat larger than the effect being studied is a blocker, not a limitation.
- Rule: Before an analysis uses depths, compare each known depth caveat with the effect size the analysis needs; if the caveat is larger, stop and fix the catalog first.

**EXP-267. A single 'depth root cause' was declared before a fix-and-score test** (superseded; confidence high; D-B119, D-B122, D-B137, D-B157, D-B161, D-B162)
- Lesson: Several errors stacked; naming one root cause early hid the others, and naming the next candidate (the ray tracer) as the cause would repeat the error.
- Rule: Call a cause 'candidate' until a fix-and-rescore test moves the target metric by its predicted amount; keep a list of competing causes with predicted effect sizes and run the cheapest discriminating test first (for depth: a 1D network-model arm).

**EXP-283. tomoDD code fragility: FORMAT truncation, -march=native, implicit integers** (looped; repeated 4x; confidence high; D-B026, D-B027, D-B034, D-B054, D-B099, D-B162)
- Lesson: Legacy codes need a full audit (formats, flags, implicit types, defaults).
- Rule: Audit a legacy Fortran code once for FORMAT widths, implicit types, hard-coded defaults and compiler flags before production.
