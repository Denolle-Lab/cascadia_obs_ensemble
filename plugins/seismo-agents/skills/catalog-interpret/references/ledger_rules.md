# Ledger entries behind this skill

Generated 2026-12-07 08:10 PST (date command) from the public experiment ledger of the distillation (306 entries, built 2026-12-07). Each entry below is cited by SKILL.md or a reference file. Aliases are the ids of the mining ledgers used in the decision trees (IN interpretation, CB catalog, DS depth, LT literature, TB tomography, PI PI messages, WF workflow journals, MT and MTM methods, GP gaps). Outcome vocabulary: worked, failed, looped, superseded, abandoned, paused, partly, unresolved; "runs" is the number of times essentially the same experiment was repeated.

Entries marked "details withheld" rest on a collaborator's unpublished catalog; only their title, lesson and rule are given, and some titles were rewritten in general terms.

## EXP-002 (CB-062, MT-040)

Magnitude station-term inversion had stopped unconverged (LSQR istop 7). Track catalog-build; outcome worked; confidence high.

- Lesson: Check the convergence flag of every iterative solve, because an unconverged solve can shift weakly tied parameters a lot with almost no change in residual.
- Rule: After every iterative least-squares solve, assert the stop flag means convergence; stop and rerun if it hit the iteration limit.
- Decisions: D-B091

## EXP-038 (CB-029)

Quality tiers depend on the same model as the depths, so they cannot flag model bias. Track catalog-validate; outcome partly; confidence high.

- Lesson: Depth-quality labels from the same model as the locations cannot detect model bias; use independent data or perturbation tests.
- Rule: When assigning depth quality, add at least one model-independent test (S-P at nearest station, jackknife, alternative model); stop calling a depth reliable if only model-internal criteria support it.
- Decisions: D-B003, D-B122
- Anti-patterns: AP-01

## EXP-039 (CB-057, CB-056, MT-044, PI-020, IN-062)

Non-earthquakes (ANSS blasts, a weekly analog test pulse near Mount St Helens) flagged and kept out of Mc, b and clustering. Track catalog-validate; outcome worked, runs 2; confidence high.

- Lesson: Match onshore events to known explosion types before computing Mc, b or clusters.
- Rule: Before computing Mc or clusters, flag events matched to ANSS explosion or quarry types; stop if flagged events are still in the input.
- Decisions: D-B071, D-B097, D-B105, D-B106, D-B108, D-B111

## EXP-043 (IN-004)

Validation references share stations or pickers with our catalog (a cabled-array catalog; an OBS catalog). Track catalog-validate; outcome partly; confidence high.

- Lesson: Agreement with a catalog that shares our stations, picker or model is not validation. Shared geometry shares the same depth trade-offs.
- Rule: For every reference catalog, record stations, picker, velocity model, locator and datum; mark it 'independent' only if it differs in model and in at least the nearest stations, and weight validation verdicts accordingly.
- Decisions: D-B042, D-B118
- Anti-patterns: AP-04, AP-16

## EXP-044 (IN-016, DS-011)

Station-distance depth signal seen five times before the root cause was traced. Track catalog-validate; outcome looped, runs 5; confidence high.

- Lesson: Depth that grows with distance to the nearest station is a location-chain error, not geology. Flagging the events does not remove the cause.
- Rule: If depth increases with nearest-station distance in any region (bootstrap interval excluding zero), mark all depths in that region unvalidated, stop depth interpretation, and test the velocity model (mantle velocity, Moho depth) and station terms before going on.
- Decisions: D-B057, D-B110, D-B111, D-B119, D-B122
- Anti-patterns: AP-06

## EXP-045 (LT-007, PI-021)

Benchmark datum ambiguity confounded decisions. Track catalog-validate; outcome looped, runs 2; confidence high; details withheld.

- Lesson: Offshore, a depth without a datum is unusable: water depth is 2-3 km.
- Rule: Every depth prior and every catalog must carry its datum (bsl, bsf, station datum, or model top) and the evidence for it. If it is unknown, settle it before the number enters any decision.
- Decisions: D-B057, D-B073
- Anti-patterns: AP-16

## EXP-047 (PI-001)

Offshore depths: the PI doubted the depths about nine times between 11-23 and 12-07, about six of them before the 11-30 root-cause step. Track catalog-validate; outcome looped, runs 9; confidence medium.

- Lesson: When the PI doubts the same quantity more than once, treat it as a stop signal for a root-cause hunt against external evidence, not as a prompt for another local patch.
- Rule: Keep a count of PI doubts per quantity; at the second doubt about the same quantity, pause new builds, compare the quantity region by region with published studies and independent catalogs, and trace the cause before building another version.
- Decisions: D-B055, D-B057, D-B103, D-B122, D-B158, D-B159, D-B162, D-B163
- Anti-patterns: AP-19

## EXP-048 (PI-007)

An agent explained 20-30 km Gorda depths as mantle earthquakes instead of questioning them. Track catalog-validate; outcome failed; confidence high.

- Lesson: If a result needs unusual physics to be true, suspect the computation first.
- Rule: When an explanation needs depths beyond the setting's thermal or published seismogenic limit, check the published depth ranges for that setting before offering it; if the depths lie outside, report a probable computation error. Mantle earthquakes as such are normal in young oceanic plates (Gorda, Juan de Fuca bend faults): the error here was 20-30 km depths in a plate about 5 Myr old whose published limit is 9.5-15 km below the seafloor.
- Decisions: D-B122, D-B159
- Anti-patterns: AP-07, AP-19

## EXP-055 (LT-006)

Aggregate pairing hid segment failures at Blanco. Track catalog-validate; outcome failed; confidence medium.

- Lesson: An aggregate offset within tolerance can hide a 10-15 km bias in one segment.
- Rule: Stratify every literature pairing by sub-segment and by velocity-model provenance boundary. Fail if any stratum with n >= 20 exceeds the tolerance.
- Decisions: D-B085
- Anti-patterns: AP-11

## EXP-056 (LT-023)

The Gorda depth prior is genuinely weak. Track catalog-validate; outcome unresolved; confidence medium.

- Lesson: Where priors are weak, the gate must say so.
- Rule: Attach a confidence to each sub-region prior. A low-confidence prior triggers an investigation, not a rejection.
- Decisions: D-B118, D-B119
- Anti-patterns: AP-16

## EXP-058 (PI-023, CB-038, WF-032)

Register now, fix later: four catalog versions registered below the 85 % Axial target and built upon. Track catalog-validate; outcome looped, runs 4; confidence high.

- Lesson: A version that fails its acceptance target should stay a candidate.
- Rule: Do not recommend registering a catalog that fails any acceptance target; label it a candidate, state the failure, and fix the cause before release.
- Decisions: D-B059, D-B085, D-B100, D-B108, D-B110, D-B111, D-B163
- Anti-patterns: AP-08

## EXP-060 (TB-051, IN-024)

MT centroid depths need vetting as a reference: catalog-specific offsets and default depths. Track catalog-validate; outcome partly; confidence medium.

- Lesson: Depth references themselves carry fixed depths and agency biases, so they must be filtered before use.
- Rule: Before using MT centroids or network depths as a reference, drop fixed or default depths and compare agencies; state which reference and filter each score uses.
- Decisions: D-B122, D-B157
- Anti-patterns: AP-16

## EXP-062 (DS-031, TB-047, IN-022, LT-010)

Root cause found 11-30 (D-B119): impossible ridge-axis depths treated as a computation error; near-only vs far-only scans and a mantle swap showed the unresolved start model has no oceanic Moho. Track catalog-validate; outcome worked; confidence high.

- Lesson: When near and far picks prefer different depths, the model along the long paths is wrong.
- Rule: For any population with implausible depths, run near-only and far-only depth scans and a mantle-velocity swap; if near and far disagree or depth moves more than 5 km at equal misfit, the depths are model-controlled.
- Decisions: D-B055, D-B119, D-B122
- Anti-patterns: AP-13

## EXP-065 (PI-005, GP-014, CB-044, MT-031, DS-034, LT-012)

Network 1D baseline arm (PI request, 12-05): beat every 3D arm on offshore MT depth, failed Axial and onshore, and agreed with centroids partly by construction. Track catalog-validate; outcome partly; confidence high.

- Lesson: A complex 3D product that is far worse offshore than the network 1D locations is wrong somewhere.
- Rule: For every catalog version, report median |z - z_MT| and |z - z_ComCat| per region next to a network-1D baseline; stop if the new product is worse than the baseline offshore by more than its stated uncertainty.
- Decisions: D-B122, D-B137, D-B157
- Anti-patterns: AP-04, AP-16

## EXP-096 (TB-069, PI-041)

Novelty claim checked against the literature before writing: 'first plate-wide local-earthquake tomography' rejected. Track tomography; outcome worked; confidence high.

- Lesson: A literature check before writing caught an over-claim and a citation to a paper that does not exist.
- Rule: Check every novelty claim and citation against the full-text literature before it enters a manuscript; verify each DOI resolves to the cited work.
- Decisions: D-B036

## EXP-122 (TB-043, IN-034)

Null-truth circularity test: a well-designed control, but null zones built on PB2002 traces made only single-zone contrasts true nulls. Track tomography; outcome partly; confidence medium.

- Lesson: A null-truth test is only as good as the geometry of the zones it removes and the forward it uses.
- Rule: When designing a null truth, build zones from the best-located features, not generic plate traces, and use a forward solver independent of the inversion.
- Decisions: D-B111, D-B112, D-B113, D-B117

## EXP-123 (DS-040, GP-030)

The tile pilot was rerun four times in 17 hours, each round finding a new computation defect. Track tomography; outcome looped, runs 4; confidence high; details withheld.

- Lesson: Verify the forward and the inputs before running many arms; otherwise each round re-argues the previous one.
- Rule: Before a multi-arm pilot, check forward times against exact 1D or an independent code, origin-time consistency with the picks, and the start construction; launch arms only when all three pass.
- Decisions: D-B155, D-B156, D-B157, D-B158, D-B160, D-B161, D-B162
- Anti-patterns: AP-10

## EXP-129 (GP-015)

Agreement between pilot arms that shared the same ray tracer was read as confirmation; several findings reversed once the tracer was fixed. Track tomography; outcome failed; confidence high.

- Lesson: Arms that share a code path, model or correction are not independent witnesses.
- Rule: Treat agreement among arms that share a forward code, model, start catalog or correction as one result; confirm with at least one arm that shares none of them before calling a depth data-held.
- Decisions: D-B161, D-B162
- Anti-patterns: AP-04

## EXP-135 (IN-065, PI-038)

Network changes shape Mc and rates; Mc maps by period. Track interpretation; outcome worked; confidence high.

- Lesson: On temporary networks, Mc and rates must be computed per deployment period.
- Rule: Compute Mc and rates per deployment period and per region; never pool across periods with different station sets.
- Decisions: D-B104, D-B105, D-B111

## EXP-136 (MT-047, PI-039)

Fault surfaces: density clustering replaced by planes; dip rule added after reassignment. Track interpretation; outcome worked, runs 3; confidence high.

- Lesson: Re-check constraints after every update step.
- Rule: Apply geometric constraints after every reassignment step, not only at detection.
- Decisions: D-B109

## EXP-137 (IN-002)

Escanaba '10 km/day migration' dropped as an artefact at the figure check. Track interpretation; outcome failed; confidence medium.

- Lesson: Re-plotting each claim from the data before writing it caught a false migration. Migration claims need relative relocation and location errors smaller than the migration distance.
- Rule: Claim swarm migration only from relatively relocated events, with a permutation test and location errors smaller than the migration length; re-draw the claim from the data before writing it.

## EXP-138 (IN-003)

Mendocino transform 2015 precursor dropped at the figure check. Track interpretation; outcome failed; confidence medium.

- Lesson: Precursor and rate-change claims on a moving OBS network must be checked against station operation and Mc per period first.
- Rule: Before claiming a rate change or precursor, overlay station operation intervals and Mc per period on the rate curve, and repeat the count above a Mc valid for the whole window.

## EXP-139 (IN-006)

Gorda 41.85 N source plane left ambiguous (WNW vs NE). Track interpretation; outcome unresolved; confidence medium.

- Lesson: Fault-plane choices from aftershock clouds need relative relocation; stating the ambiguity was the right call.
- Rule: Pick a rupture plane from seismicity only after waveform relative relocation; otherwise report both planes as possible.
- Decisions: D-B040

## EXP-140 (IN-058)

Fault surfaces v0 -> v1 -> v6.1 refit: geometry and membership unstable across catalog versions. Track interpretation; outcome looped, runs 3; confidence high.

- Lesson: Fault surfaces from seismicity are mostly unstable; only a minority survive resampling and location perturbation.
- Rule: Fit fault surfaces only on a frozen, depth-accepted catalog; report a surface only if it survives detection reruns, an 80 % subsample and perturbation by the event errors; label the rest exploratory.
- Decisions: D-B109, D-B111

## EXP-141 (IN-064)

Swarm migration remains provisional without a waveform double-difference catalog. Track interpretation; outcome unresolved; confidence high.

- Lesson: Migration science needs relative relocation; absolute catalogs give few and fragile cases.
- Rule: Plan cross-correlation differential times and relative relocation before any migration or dike-diffusion claim.
- Decisions: D-B040, D-B121

## EXP-142 (IN-074, PI-046)

Dependence audit: depth-free results survived; depth-based results failed, were withdrawn or are paused. Track interpretation; outcome worked; confidence medium.

- Lesson: The divide between surviving and failed claims is exactly depth dependence.
- Rule: Tag every claim with its inputs (epicentre, time, depth, magnitude, model) and its catalog version; when an input is invalidated, list and downgrade every dependent claim at once.
- Decisions: D-B057, D-B111, D-B121, D-B122, D-B162, D-B163
- Anti-patterns: AP-14

## EXP-143 (IN-032, MT-046)

Vp/Vs as a fluid indicator attempted three times without a feasibility pilot. Track interpretation; outcome looped, runs 3; confidence high.

- Lesson: Vp/Vs from catalogs failed for data-quality reasons each time. Count usable families after S-window screening and an errors-in-variables check before planning.
- Rule: Before any in-situ Vp/Vs study, pilot three families: check that S windows are free of P energy at each station, estimate slope dilution from differential-time errors, and count families that pass in each group; proceed only if every compared group has enough.
- Decisions: D-B036, D-B111, D-B112, D-B115, D-B121
- Anti-patterns: AP-10

## EXP-144 (IN-060)

b per segment does not split hot from cold, and the per-region ML-Mw check (D-B041) is not found. Track interpretation; outcome unresolved; confidence medium.

- Lesson: b comparisons across tectonic settings depend on magnitude scale ties that differ by region; the hot/cold story did not appear in b.
- Rule: Before comparing b or Mc between regions, produce a per-region ML-Mw table on matched events in the magnitude range used; compare only where offsets are smaller than what would change b beyond its interval.
- Decisions: D-B041, D-B123, D-B124

## EXP-145 (IN-010)

v5.1 analysis program with builder-verifier pairs: 16 of 88 claims refuted, none ready, superseded by v6.0 next day. Track interpretation; outcome superseded; confidence high.

- Lesson: Independent verifiers refuted about one claim in five; they are worth their cost. Running the whole program on a catalog that is about to change spends that cost twice.
- Rule: Start a full analysis program only on a registered, depth-accepted catalog version; pair every builder with a refuting verifier and do not release a piece until its verifier says ready.
- Decisions: D-B091
- Anti-patterns: AP-14

## EXP-146 (IN-011)

Axial '3 km pile-up' read as a feature; verifier showed integer-km spikes from the NonLinLoc grid. Track interpretation; outcome failed; confidence high.

- Lesson: Depth peaks at grid-node spacing are locator artefacts until shown otherwise.
- Rule: Before interpreting any depth peak, histogram depths at bins finer than the grid spacing and test for spikes on grid nodes; confirm with a finer grid or a second locator.
- Anti-patterns: AP-07

## EXP-147 (IN-012)

ZBZ bimodality 'pass' refuted; offshore Oregon split unstable under time shuffles. Track interpretation; outcome failed; confidence high.

- Lesson: An eta split needs a shuffled-catalog control; if shuffled catalogs are also 'bimodal', the split is not real.
- Rule: Accept a ZBZ background/clustered split in a region only if time-shuffled catalogs fail the same bimodality test; report the sample size above Mc with the verdict.

## EXP-148 (IN-013)

Vancouver Island foreshock link rested on one tier D event. Track interpretation; outcome failed; confidence high.

- Lesson: A link shorter than the location error of one of its events is not a link.
- Rule: Exclude tier D events (or any event whose error exceeds the link distance) from foreshock, trigger or migration links.

## EXP-149 (IN-014)

Universal claims refuted: 'swarms shallower in every region', 'on no surface', fault-swarm ranking. Track interpretation; outcome failed; confidence high.

- Lesson: Universal quantifiers fail first under verification.
- Rule: Rewrite 'every', 'none' and 'always' claims as counts (k of n regions, with intervals) before release, and list the exceptions.

## EXP-150 (IN-015)

A b-value change between two catalog versions was refuted by a paired bootstrap. Track interpretation; outcome failed; confidence high; details withheld.

- Lesson: b differences between versions or segments need paired resampling on common events and a common Mc.
- Rule: Compare b-values only with a paired (or block) bootstrap at a common Mc, and only after a per-region ML-Mw check (D-B041).
- Decisions: D-B041

## EXP-151 (IN-059)

Implausible fault geometry read as structure: surfaces at 30-60 km, a swarm 30 km below the slab top. Track interpretation; outcome failed; confidence high.

- Lesson: Faulting far below the setting's seismogenic limit (well below the brittle limit of a young plate, or far deeper than a slab's seismogenic thickness) is a location error before it is a discovery. Formal-error quality flags can say 'ok' for a model-biased depth.
- Rule: When a result implies faulting far below the setting's isotherm or published seismogenic limit (for a slab: far below its published intraslab depth range), or a ridge axis tens of km deep, stop the interpretation and open a catalog-error ticket with a location-chain test.
- Decisions: D-B111, D-B122
- Anti-patterns: AP-07

## EXP-152 (IN-069)

Tidal stress meter and Q3 (faults and water into subduction) dropped or deferred without a test. Track interpretation; outcome abandoned; confidence medium.

- Lesson: A power estimate per region made the tidal idea easy to rank; it was not tested, so nothing is known about its feasibility beyond the estimate.
- Rule: When proposing directions, attach a quick power estimate and the main confound for each so the PI can rank them.
- Decisions: D-B115

## EXP-153 (IN-033, TB-074)

Fault-zone structure versus seismicity style: framed before the resolution matched the target scale. Track interpretation; outcome abandoned; confidence high.

- Lesson: Frame a structure claim at the scale the model resolves; 40 km cells cannot speak to fault-zone properties.
- Rule: Before framing a claim on velocity structure, state the target feature size and the checkerboard-resolved cell size at that place; if the cell is larger, drop or rescale the claim.
- Decisions: D-B037, D-B107, D-B109, D-B111, D-B112, D-B117, D-B121

## EXP-154 (IN-063)

Earthquake families shift between catalog versions; claims kept to large sequences. Track interpretation; outcome worked; confidence high.

- Lesson: Large families survive version changes; small ones do not, and magnitude changes matter as much as location changes.
- Rule: Interpret single families only if they persist across catalog versions and magnitude recomputations; restrict claims to families above a size shown to be stable.
- Decisions: D-B111

## EXP-155 (IN-066)

Mc rule is fragile: a small magnitude change moves Mc one or two bins and shrinks sets. Track interpretation; outcome partly; confidence high.

- Lesson: Mc from maximum curvature is unstable where the distribution peak is flat; results near Mc move with it.
- Rule: Report Mc from at least two methods with bootstrap spread, and test key results at Mc + 0.3.

## EXP-156 (IN-019, TB-046)

A depth study said "no local catalog exists" for a region while an independent OBS catalog was arriving on disk. Track interpretation; outcome failed; confidence high.

- Lesson: 'No reference exists' is a claim that needs a search of the local inventory and the literature.
- Rule: Before writing that no independent data exist for a region, search the data registry and the downloaded literature, and record the search.
- Decisions: D-B115, D-B118
- Anti-patterns: AP-16

## EXP-157 (IN-026, DS-029, LT-009, MT-048)

Q2 depth-limit headline failed: implied brittle-base temperatures of 1064-1321 C. Track interpretation; outcome failed; confidence high.

- Lesson: An implied brittle-base temperature far above 600-800 C is a location red flag. 'Robust under every control' meant robust to choices made on the same biased depths.
- Rule: Before any depth-limit claim, convert D90 to temperature with a cooling model; if it exceeds the accepted brittle limit by more than the thermal-model uncertainty, stop and audit the depths.
- Decisions: D-B055, D-B115, D-B118, D-B119, D-B121, D-B122
- Anti-patterns: AP-07, AP-14

## EXP-158 (IN-027, TB-044)

Seismicity base vs the 7.5 km/s level: circular and untestable offshore. Track interpretation; outcome failed; confidence high.

- Lesson: Comparing event depths with a velocity level of the model that located them is circular, and meaningless where the model is the starting model.
- Rule: Relate seismicity to velocity levels only where the model is resolved by checkerboard (not ray count) and only if the relation persists after relocation in an independent model.
- Decisions: D-B109, D-B111, D-B112, D-B115, D-B118, D-B119
- Anti-patterns: AP-03

## EXP-159 (IN-028)

Q2 verdict flipped with the Monte Carlo seed (14 of 20 vs 6 of 20). Track interpretation; outcome partly; confidence high.

- Lesson: A verdict that changes with the seed is not a result.
- Rule: Check Monte Carlo precision near every decision threshold with several seeds; raise the draw count until verdicts agree across seeds or report the verdict as unstable.

## EXP-160 (IN-029)

Q2 control L added after registration; the headline did not survive as stated. Track interpretation; outcome partly; confidence high.

- Lesson: A control for systematic depth bias belongs in the registered design of any depth test; added later, it is exploratory.
- Rule: Include a systematic-depth-bias control in every pre-registered depth test; label any control added after registration as post-registration and do not let it turn a verdict into PASS.
- Decisions: D-B115

## EXP-161 (IN-030)

Q1 swarm-share split between hot and cold boundaries is robust because it is depth-free. Track interpretation; outcome worked; confidence high.

- Lesson: Statistics built on epicentres and times survived every catalog change; depth-based ones did not. The editor review later noted that the split itself repeats Zaliapin & Ben-Zion (2016).
- Rule: When depths are not validated, lead with epicentre- and time-based statistics (with network-change and Mc checks) and keep depth as a supporting result in validated subsets.
- Decisions: D-B115, D-B117, D-B121

## EXP-162 (IN-031)

Q1 thermal control inconclusive; the pre-registration listed numbers already known. Track interpretation; outcome partly; confidence high.

- Lesson: With a handful of segments, a correlation that looks strong can have a block interval that crosses zero. Pre-registration after seeing the motivating numbers is honest but not confirmatory.
- Rule: With few spatial units, report block-bootstrap or permutation intervals and call results descriptive; mark each registered hypothesis 'known before registration' when its numbers were seen.
- Decisions: D-B115

## EXP-163 (IN-035)

Segment definitions changed after the analyses began (PI map catch, boundaries v2). Track interpretation; outcome partly, runs 2; confidence high.

- Lesson: Segmentation is an analysis choice that moves results. One map look by a human caught what the rule missed.
- Rule: Before any per-segment statistic, plot every event coloured by segment over bathymetry and the traces for review, then freeze the segment file (with md5) in the pre-registration.
- Decisions: D-B113, D-B116, D-B117

## EXP-164 (IN-036, PI-040, IN-037)

Redrawn plate boundaries v2 are robust because they rest on epicentres tested for location bias. Track interpretation; outcome worked; confidence high.

- Lesson: Horizontal products survive when their offsets exceed the measured location bias.
- Rule: When proposing a boundary or fault offset, measure location bias across catalog versions, independent catalogs and station geometry, and adopt only offsets larger than it.
- Decisions: D-B113, D-B116, D-B117

## EXP-165 (IN-068)

Physical covariates with provenance (plate age, heat flow, isotherms) made the implausibility visible. Track interpretation; outcome partly; confidence high.

- Lesson: External physical data are the cheapest sanity check on depths; their use as alarms must be explicit.
- Rule: Use external physical data (plate age, heat flow, Moho depth) as plausibility limits on catalog results before using them as predictors.
- Decisions: D-B114, D-B115

## EXP-166 (IN-077)

Untestable hypotheses found: most by feasibility and power steps, some only after registration. Track interpretation; outcome partly; confidence high.

- Lesson: A scoping step with a coverage inventory and power estimate identifies untestable hypotheses cheaply.
- Rule: Require a scoping report (coverage, depth-reliable count, power, best achievable effect) before any hypothesis is registered.
- Decisions: D-B115, D-B118, D-B119, D-B123

## EXP-167 (IN-078)

Circularity sources met in interpretation. Track interpretation; outcome partly; confidence high.

- Lesson: Circularity enters through models, labels and references, not only through statistics.
- Rule: For each test, list the data, model and labels used to build its inputs and its outcome; if any is shared, add a control that breaks the link (null truth, independent model, independent labels) or call the result descriptive.
- Decisions: D-B111, D-B112

## EXP-168 (IN-041)

Headline figures drafted before the gate verdict was final. Track interpretation; outcome superseded; confidence medium.

- Lesson: Drafting headline figures for an untested claim builds commitment to it.
- Rule: Draft headline figures only after a claim passes its gate; before that, make diagnostic figures only.
- Decisions: D-B118, D-B124
- Anti-patterns: AP-14

## EXP-169 (IN-038, DS-030, CB-043)

Gorda depth gate (D-B118): INCONCLUSIVE/FAIL; M >= 4 depths 19.6-23.0 km below MT centroids and a near/far split showed location bias. Track interpretation; outcome failed; confidence high.

- Lesson: The gate worked as a kill switch. A bimodal offset with near-station events at zero and far events far off is a location bias, and should have redirected work to the location chain at once.
- Rule: In every depth comparison, split offsets by nearest-station distance and tier; a near-zero near-station offset with a large far-station offset kills the claim and opens a location-chain ticket.
- Decisions: D-B118, D-B119, D-B122

## EXP-170 (IN-039)

Nature Geoscience gate 2 (Blanco bends): INCONCLUSIVE; PASS was unreachable by design and the idea was not new. Track interpretation; outcome failed; confidence high.

- Lesson: A test that cannot pass with the available sample wastes its slot; a literature check would also have shown the idea was published.
- Rule: Before committing rules, compute the best achievable effect and power with the real sample (label-free bound) and search the literature for the hypothesis; do not run a test whose PASS is unreachable or whose answer is published.
- Decisions: D-B118, D-B119

## EXP-171 (IN-046)

Plate ends (Gorda vs Endeavour side of the JdF plate): NO-GO as posed after a coverage inventory. Track interpretation; outcome abandoned; confidence high.

- Lesson: A coverage inventory killed a doomed test before any statistic was computed.
- Rule: Start every new comparison with an inventory: events per tier, depth-reliable count, stations per zone and year, external catalogs; decide GO or NO-GO before writing rules.
- Decisions: D-B119

## EXP-172 (IN-047)

Ridge styles (Axial vs Endeavour vs Gorda Ridge): only Axial well covered; comparison needs external catalogs. Track interpretation; outcome partly; confidence high.

- Lesson: Scoping turned a weak comparison into a feasible one on external data and, as a side effect, found a catalog error.
- Rule: When our coverage of a target is thin, scope the comparison on external catalogs before relying on ours.
- Decisions: D-B119, D-B122

## EXP-173 (IN-048)

Alvin Canyon fault cluster: post-hoc coincidence, depth-sensitive; paused with a staged plan. Track interpretation; outcome paused; confidence high.

- Lesson: A hypothesis born from a map coincidence needs a check of how much depth error flips the verdict.
- Rule: For discriminants based on depth relative to an interface, compute the depth error that would flip the verdict; if it is below the catalog's validated depth error, do not run the test.
- Decisions: D-B119

## EXP-174 (GP-019)

Practices that made the S1 cascade-vs-driven rules sound are missing from v0's preregister skill. Track interpretation; outcome worked; confidence high.

- Lesson: Rules are ready only when independent reviewers and a synthetic study through the exact code show every verdict is reachable at the real sample size.
- Rule: Before real data: have three fresh reviewers (circularity, domain, statistics) read the draft rules, run a synthetic power and false-positive study through the exact analysis code, show that every verdict in the decision table is reachable at the real sizes, and pass every control through the same calibration as the primary.
- Decisions: D-B123, D-B127

## EXP-175 (IN-049)

Cascade-vs-driven paper (D-B121) paused: every stage waits on a catalog fix that is held. Track interpretation; outcome paused; confidence high.

- Lesson: Starting the paper and the rules in parallel with the catalog fix saved time on design, but nothing can be confirmed until the catalog is accepted.
- Rule: Allow design work (rules, synthetics, bullet outline) before catalog acceptance, but mark every catalog-derived number 'pending' until the acceptance report passes.
- Decisions: D-B121, D-B122, D-B123, D-B129, D-B157, D-B162

## EXP-176 (IN-050, MT-045)

S1 test T1 as drafted was powerless; three reviewers caught it before the RULES commit. Track interpretation; outcome worked; confidence high.

- Lesson: Asking 'can this test reject either hypothesis with our sample?' before committing rules saves a wasted real-data run.
- Rule: Every test in a rules file gets a reviewer whose only job is to show it cannot reject either hypothesis with the real sample; rewrite tests that fail this.
- Decisions: D-B123, D-B127

## EXP-177 (IN-051)

Synthetic null catalogs found two code bugs that inflated the T2 false-positive rate (0.25 vs 0.06). Track interpretation; outcome worked; confidence high.

- Lesson: Only catalogs with known truth reveal bugs that make a test fire too often.
- Rule: Run every statistical test on synthetic catalogs with no planted signal and check the false-positive rate is nominal before applying it to real data.
- Decisions: D-B123

## EXP-178 (IN-052)

S1 controls skipped their own calibration check; fixed at about 20 h of compute. Track interpretation; outcome worked; confidence high.

- Lesson: A control with a different sample size or unit needs its own calibration.
- Rule: Calibrate every control at its own sample size and unit; do not inherit calibration from the main test.
- Decisions: D-B127

## EXP-179 (IN-053)

H-cascade cannot be supported by the S1 design; non-rejection is not support. Track interpretation; outcome partly; confidence high.

- Lesson: A two-hypothesis paper needs a test that can support each hypothesis; otherwise it is a one-sided test and the title overclaims.
- Rule: For each hypothesis, run synthetic draws where it is true and check the rules can return SUPPORTS for it; if not, report 'not rejected' and remove that half from titles and claims.
- Decisions: D-B123

## EXP-180 (IN-054)

Rule mapping changed after an interim look at the synthetic study; disclosed and both versions kept. Track interpretation; outcome partly; confidence high.

- Lesson: Changes made after any interim look must be disclosed and both versions reported; the project did this.
- Rule: Record every rule change made after an interim look as an amendment, keep the old version as a sensitivity result, and report both.
- Decisions: D-B123, D-B127

## EXP-181 (IN-055)

Bullet manuscript reviews: claims stronger than results, known/pending mislabelled. Track interpretation; outcome partly; confidence high.

- Lesson: A known/pending tag per bullet and a consistency pass expose overclaiming; 'inconclusive' must not become 'negative'.
- Rule: Tag every manuscript statement known (source report and number) or pending; run a consistency check that inconclusive results are never written as negative or positive, and that no unvalidated depth is tagged known.
- Decisions: D-B121, D-B129

## EXP-182 (IN-061)

Uneven time coverage: offshore 2012-2015, Axial dominated by 2015, many Axial events without magnitude. Track interpretation; outcome partly; confidence high.

- Lesson: Per-segment sequence statistics mix different time windows and one exceptional year.
- Rule: Report each segment's observation window, station count per year and the share of events from its busiest year next to any sequence statistic; compare segments on common windows where possible.
- Decisions: D-B121, D-B123

## EXP-183 (PI-050)

Heavy follow-on science (stress drop, triggering, time-lapse Vp/Vs) recorded with go gates. Track interpretation; outcome paused; confidence medium.

- Lesson: Do not start heavy waveform work before the catalog is accepted.
- Rule: Record follow-on stages with prerequisites and a go gate; start them only after catalog acceptance.
- Decisions: D-B121

## EXP-184 (LT-001)

Offshore papers sat in the bibliography for months before their numbers were used. Track literature; outcome failed; confidence high.

- Lesson: A paper in the bibliography is not a prior. It becomes useful only when its velocity model and depth statistics are extracted, with datum and locator, into a table the pipeline checks.
- Rule: When a paper about the study region enters a bibliography, extract its velocity model and hypocentre-depth statistics (value, datum, figure/table locator) into the priors table in the same session. Flag every sub-region that has no numeric prior.
- Decisions: D-B005, D-B085
- Anti-patterns: AP-02

## EXP-185 (DS-002, IN-045, PI-043)

Local studies read for interpretation, not as a check of where our events are. Track literature; outcome failed; confidence high; details withheld.

- Lesson: The papers that frame interpretation are also the strongest validation of the catalog; a depth check proposed from them has to be run, not only listed.
- Rule: When a paper is read for interpretation, extract any depth range, location model or event catalog it reports into the region's reference registry (with datum, page or table) and check the current catalog against it the same day.
- Decisions: D-B036, D-B042, D-B114
- Anti-patterns: AP-02

## EXP-187 (PI-003, LT-020)

Offshore regions without a local catalog never got a literature gate, although the PI pointed to the full-text literature repeatedly. Track literature; outcome looped, runs 9; confidence high.

- Lesson: Full-text studies are the external truth for both earth models and seismicity characteristics; regions without a pairable local catalog need gates built from published velocity columns and depth ranges.
- Rule: Before accepting any catalog, relocation or velocity model, fill a per-region table of published velocity columns (sediment, crust, Moho, mantle) and depth ranges or centroids with their datums; stop if the product violates them beyond the stated tolerance.
- Decisions: D-B035, D-B036, D-B100, D-B103, D-B157, D-B158, D-B159
- Anti-patterns: AP-02, AP-19

## EXP-188 (IN-056, PI-042)

First-guess citations and numbers were wrong (4 DOIs, one wrong paper, a wrong count, a wrong swarm). Track literature; outcome worked; confidence high.

- Lesson: Recalled citations are wrong often enough that every one must be resolved.
- Rule: Resolve every DOI and check title and authors before citing; read every number in a manuscript from its source table at writing time.
- Decisions: D-B036, D-B129

## EXP-190 (IN-057)

Novelty claims checked late: 'first plate-wide', the Q1 split, Blanco bends were already published. Track literature; outcome partly; confidence high.

- Lesson: Checking novelty after investing in a framing costs a reframe; checking first costs an hour.
- Rule: Before proposing a hypothesis or a framing, search the literature for it and list the closest prior results with what would be new.
- Decisions: D-B036, D-B118

## EXP-203 (IN-043, PI-045, PI-049)

About eight paper framings in 14 days, each set by the latest results on an unsettled catalog. Track process; outcome looped, runs 8; confidence medium.

- Lesson: Picking a story before the catalog is accepted makes the story follow catalog churn.
- Rule: Before proposing a framing, list each claim's dependence on depth and catalog version; propose only framings whose lead claim is depth-free or rests on validated depths.
- Decisions: D-B036, D-B107, D-B109, D-B115, D-B118, D-B119, D-B121
- Anti-patterns: AP-14

## EXP-204 (IN-073)

Interpretation chased catalog versions: six catalog states in 16 days. Track process; outcome looped, runs 6; confidence high; details withheld.

- Lesson: Interpretation that starts before the catalog is accepted is redone at every version.
- Rule: Interpretation starts only on a catalog version whose acceptance report passed; until then only depth-free, version-robust descriptive work is allowed.
- Decisions: D-B057, D-B085, D-B104, D-B122, D-B162, D-B163
- Anti-patterns: AP-08, AP-14

## EXP-208 (WF-045, IN-072)

The PI caught physical implausibility before the agents did. Track process; outcome failed, runs 5; confidence high.

- Lesson: The human was the plausibility check; agents should run it themselves.
- Rule: At every new catalog or model version, produce and read, unprompted, a sanity panel (above-surface count, depth slices and sections against literature ranges, velocities at standard depths against published models) before reporting anything else.
- Decisions: D-B055, D-B113, D-B116, D-B155
- Anti-patterns: AP-07, AP-19

## EXP-211 (DS-022, CB-039, IN-009)

Air quakes were a hard gate from 11-24; events tens of km below the brittle limit had no gate until 11-30. Track process; outcome partly; confidence high.

- Lesson: Plausibility gates must be two-sided.
- Rule: Encode both bounds for each tectonic unit: above the solid surface, and below the deepest published or thermal limit of that unit (an isotherm, 600-800 C for oceanic lithosphere, or the published seismogenic thickness; for slabs, a published intraslab depth range below the slab top). In Cascadia's plates younger than about 10 Myr, the Moho plus 5-10 km was a usable proxy; it is not a general bound. A population beyond either bound is a computation error to trace.
- Decisions: D-B055, D-B056, D-B080, D-B119, D-B122
- Anti-patterns: AP-07

## EXP-223 (WF-026)

Decisions adopted by agents or coordinators without a PI quote. Track process; outcome partly; confidence high.

- Lesson: Agent-adopted decisions entered the record with the same weight as PI decisions.
- Rule: Agents write proposals with evidence; only the PI adopts, and the log entry quotes the PI's words with a clock time; the log is append-only and an automatic rule may only propose.
- Decisions: D-B009, D-B010, D-B011, D-B012, D-B020, D-B026, D-B031, D-B034, D-B096

## EXP-233 (PI-052)

Agent recommendations decided most PI multiple-choice answers (about 65 of 71 parsed, 92 %). Track process; outcome partly; confidence medium.

- Lesson: In practice the recommendation is the decision; it must carry the external evidence.
- Rule: In every multiple-choice question to the PI, state for the recommended option which external evidence (literature, independent catalogs) was checked and what would make it wrong, and mark irreversible options.
- Decisions: D-B049, D-B085, D-B100, D-B103, D-B108
- Anti-patterns: AP-19

## EXP-237 (WF-001, IN-076, CB-074)

Independent skeptics and verifiers changed about 40 % of analyst claims, but none tested the catalog against the literature. Track process; outcome worked; confidence high.

- Lesson: About two in five analyst claims needed a correction or a qualifier, so no analyst claim should reach the PI unverified.
- Rule: Before any result reaches the PI, run one independent skeptic per analyst with a per-claim verdict schema; if any claim is refuted or uncertain, fix the report and re-verify before sending.
- Decisions: D-B056, D-B096, D-B103, D-B118, D-B123, D-B137

## EXP-238 (WF-002)

Refutations came only from skeptics that ran a new test, not from recomputation alone. Track process; outcome worked; confidence medium.

- Lesson: A skeptic that only recomputes numbers confirms; a skeptic that runs its own control or ablation refutes when it should.
- Rule: A skeptic must (1) recompute headline numbers with its own code from raw files and (2) run at least one new discriminating test the analyst did not run (control population, ablation, alternative solver, off-node control); without (2) it may not return 'confirmed' on a mechanism claim.

## EXP-240 (WF-004)

Quantifiers such as 'all', 'every', 'never' and 'mostly' were refuted by counts. Track process; outcome failed; confidence high.

- Lesson: Every quantifier in a summary is a testable claim and often a wrong one.
- Rule: Replace 'all/every/never/mostly' with n of N computed by code; a report linter flags these words unless a count follows them.

## EXP-250 (WF-031)

Validation metrics that could not see the error being feared. Track process; outcome failed; confidence high.

- Lesson: A metric that cancels common-mode errors cannot certify absolute depths or times.
- Rule: Before adopting an acceptance metric, inject the error you fear (a common depth shift, a constant time bias) into a copy and confirm the metric detects it; reject metrics that do not.
- Decisions: D-B095, D-B096, D-B100, D-B103
- Anti-patterns: AP-01

## EXP-260 (PI-063)

Large-consequence and irreversible choices go to the PI with options. Track process; outcome worked; confidence high.

- Lesson: Irreversible steps belong to the PI.
- Rule: For deletions, public releases, registrations, merges to main and unattended launchers, write options with a recommendation and wait for the PI; never pick the irreversible option yourself.
- Decisions: D-B122, D-B125

## EXP-262 (DS-028, IN-020)

Caveats became paper limitations and fixes waited for v6.2 while science was built on v6.1 depths. Track process; outcome superseded; confidence high.

- Lesson: A depth caveat larger than the effect being studied is a blocker, not a limitation.
- Rule: Before an analysis uses depths, compare each known depth caveat with the effect size the analysis needs; if the caveat is larger, stop and fix the catalog first.
- Decisions: D-B110, D-B111, D-B115, D-B122, D-B163
- Anti-patterns: AP-06, AP-08

## EXP-263 (IN-075)

Pre-registration: strong at catching bad designs, weak when hypotheses came from the same data. Track process; outcome partly; confidence high.

- Lesson: Pre-registration protects test design; it cannot rescue biased inputs or make an exploratory hypothesis confirmatory.
- Rule: A pre-registration must freeze inputs (catalog version with acceptance report, segment file md5), state where the hypothesis came from, include a power analysis and a systematic-bias control, before any statistic.
- Decisions: D-B112, D-B115, D-B118, D-B123, D-B137

## EXP-264 (PI-055, IN-044, GP-020, PI-037)

Science first, less engineering. Track process; outcome partly, runs 3; confidence high.

- Lesson: Readers need the science answer first.
- Rule: Open every report and reply with the science learned (numbers from its own tables) and the one or two most informative figures; put engineering checks below.
- Decisions: D-B041, D-B124

## EXP-265 (IN-042, PI-047)

The pre-agreed journal rule (D-B118) was not applied when both gates failed. Track process; outcome looped, runs 2; confidence high.

- Lesson: A decision rule set before a test is only useful if it is applied or amended in writing.
- Rule: When a pre-agreed decision rule's condition is met, apply it, or record an explicit amendment with the reason before starting new work.
- Decisions: D-B118, D-B119, D-B121

## EXP-266 (IN-040, WF-014)

Gate reviews caught circular coding, post-hoc thresholds, a seed collision and sidedness errors before real data. Track process; outcome worked; confidence high.

- Lesson: Covariates coded from papers that used the same seismicity are circular. Review before data catches design errors cheaply.
- Rule: Code covariate classes only from sources that do not use the seismicity under test, with a coding table committed before metrics; have an independent reviewer check seeds, test sidedness and every threshold's origin.
- Decisions: D-B118, D-B119

## EXP-270 (WF-015, PI-048)

Synthetic power study and a pre-written stop rule caught design flaws before real data. Track process; outcome worked; confidence high.

- Lesson: Simulating the decision rule first shows which verdicts the data can reach.
- Rule: Before any real-data test, run the decision rule on synthetic data with known truth for each hypothesis; redesign if a verdict branch is unreachable or the null generator fails a known-answer check; write the stop rule for each fork before scoring.
- Decisions: D-B115, D-B123, D-B127, D-B137

