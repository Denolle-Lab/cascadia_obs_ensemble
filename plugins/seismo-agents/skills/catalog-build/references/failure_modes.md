# Catalog build: known failure modes

Each row is an experiment from the source project's ledger (public-safe version) that bears on
building a catalog. Outcome is the ledger's (worked, failed, looped, superseded, abandoned, paused,
partly, unresolved); "xN" is the number of times essentially the same experiment was run. Conf. is
the ledger's confidence. The check column is what an agent runs to catch the failure; it follows
the ledger's agent rule. AP ids name the recurring anti-pattern.

Use this file two ways: before a step, read its rows; when a check fails, find the row with the
same signature before inventing a new diagnosis.

## A0. Planning, compute and engineering

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-123 | looped x4 | A multi-arm pilot was rerun four times in 17 hours; each round found a new computation defect (AP-10). | Before a multi-arm run: forward times checked, origin times consistent with the picks, start construction checked; launch only when all three pass. | high |
| EXP-092 | looped x3 | An ensemble ran three times before its mean model was checked against external depths (AP-17). | No ensemble or full rerun before the mean product passes the external gates. | high |
| EXP-030 | worked | A minutes-long comparison of network depths with moment-tensor centroids showed the offshore bias; it needed only a fetch of centroid depths (the 09-29 table had none). | At project start, inventory every external reference and wire it into the scorecard. | medium |
| EXP-058 | looped x4 | Catalog versions that failed their acceptance target were registered and built upon (AP-08). | Gates declared blocking before the build; a failing version stays a candidate. | high |
| EXP-097 | failed | Most root causes were visible in notes from the first three days; none blocked the next step. | Every anomaly or "known limit" gets an owner, a test and a gate in the defect register. | medium |
| EXP-080 | partly | Production grids were found 1.5-2 % too slow; the follow-up to measure the depth effect on the catalog already built was never run (AP-09). | When a bias is found in an input, measure its effect on every product built with it before moving on. | medium |
| EXP-212 | failed | A workaround justified by one constraint was not reopened when the project stopped applying that constraint (AP-09). | Each workaround lists its constraint; when the constraint changes, reopen everything it blocked in the same session. | medium |
| EXP-259 | looped x2 | Edits to code that running jobs read broke them. | Launch long chains from a frozen copy; never edit code a running job uses. | high |
| EXP-248 | failed | A test run wrote into production data because scripts read output paths from config. | Production roots read-only during tests; one explicit output root; log every output path. | medium |
| EXP-273 | partly | A picking run took four times the estimate; workers ran out of memory and a pool hung. | Dry-run at the production worker count; record peak memory; detect killed workers. | high |
| EXP-228 | failed | Benchmarks and accuracy checks on easy samples hid the tails. | Test on worst-case samples; report max and p99 next to medians. | medium |
| EXP-268 | abandoned | The v0 plugin's checks were not used by the sessions that followed; checks were rewritten ad hoc. | Run the plugin's checks; file any ad hoc check as a plugin gap. | high |

## A1. Row accounting

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-026 | worked | A pick merge left out millions of picks before association (AP-15). | Reconcile the merged table with the per-station-day picker outputs; no file still open. | high |
| EXP-003 | worked | 63 of 65 western OBS were never picked; found by a coverage review (AP-15). | Stations with data against stations with picks; stop on any station with data and no picks. | high |
| EXP-199 | worked | A probability filter would have dropped 17.1 M picks whose probability column was empty (AP-15). | Count nulls by source before filtering on a column; stop above 1 %. | medium |
| EXP-033 | unresolved | Two networks had almost no picks in parts of the period; never traced. | Picks per network per month; stop below 10 % of the median without a known outage. | medium |
| EXP-079 | worked x2 | A balancing rule dropped whole regions from a data set twice (AP-15). | After every selection rule, counts per region and network type; stop if a region loses more than half or all its OBS picks. | high |
| EXP-275 | worked | A derived inventory built from an older pick set lacked 160 stations; millions of rows had no response. | Rebuild derived inventories from the pick set in use; response valid at each pick time; coverage at least 99 %. | high |

## A2. Pick timing and picker

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-019 | worked | Day-merged traces drifted from their record headers on analog channels; picks re-timed from short reads. | Compare a sample of picks with short-window reads; stop if they differ by more than one sample. | high |
| EXP-023 | partly | Free-running OBS clocks corrected with a reviewed toolkit; 129 candidate epochs left for later. | Scan cross-correlation residuals for drift per station; send slopes over 1 ms/day to a person. | high |
| EXP-006 | worked | Fragmented station-days created false picks at data joins. | Picks and fragments per station-day; flag days above the 99th percentile pick rate with fragments. | high |
| EXP-007 | unresolved | An older pick set carried the same fragment artefact; the fix waited. | Run every new artefact rule on all earlier data versions. | medium |
| EXP-032 | partly | Two OBS pickers matched on few picks and differed by a common 0.1 s. | Compare with a second picker on a sample; report a median difference over 0.05 s or a match rate under 50 %. | medium |
| EXP-004 | worked | A candidate picker had the target network in its training set. | Check training sets against target networks before using a picker for evaluation. | medium |

## A3. Incoming association catalog

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-034 | partly | An audit fixed dates but only listed impossible depths and travel times. | Physical possibility tests block release; counts go to the PI. | high |
| EXP-035 | worked x2 | Events above the surface were first treated as a display datum, then traced to an association locator with no free surface (AP-06). | Above-surface share at every location stage; above zero means stop and trace. | high |
| EXP-036 | failed | Depths were replaced on the above-surface invariant alone, without scoring old and new offshore. | Before replacing a catalog's depths, score both against external references per region. | high |
| EXP-037 | partly | Large network events were missing from the incoming catalog (AP-15). | Match every network event of M >= 4.5 by time and distance; trace each miss. | high |
| EXP-197 | unresolved | The incoming catalog's code commit, configuration and model were never recorded. | Provenance file at hand-off; stop and ask if any item is unknown. | high |
| EXP-232 | superseded | The producer was not asked for the datum and model before a rebuild. | Ask the producer first (through the PI); keep the producer's locations as a reference arm. | high |
| EXP-014 | abandoned | A "frame transfer" moved an older catalog's events by fitted offsets; it was not a relocation. | State the physical quantity a location procedure estimates and the data test, before running it. | high |

## A4. Location model

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-076 | failed | The offshore start model used a continental Vp(Vs) rule, a Vp/Vs floor and a generic young-ocean 1D; no slow top and no oceanic Moho in places (AP-03). | Tabulate columns per tectonic setting against published refraction and OBS location models from the seafloor; stop on a continental rule offshore or a missing Moho or slow top. | high |
| EXP-099 | looped x6 | Six model versions left the unresolved offshore columns at the start model; every catalog was located in essentially the same offshore model (AP-03). | Report the share of hypocentres in nodes equal to the start; if most offshore events are there, the start model decides their depth. | high |
| EXP-124 | partly | The v0 model audit checks only Moho and mantle; it would pass a fast top. | Audit from the seafloor down: top Vp and Vp/Vs, vertical P and S times, Moho, mantle Vp, model seafloor at each station. | high |
| EXP-127 | partly | A corrected model fixed one region and deepened another: its slow-top S delay was about twice what the data allow. | Compare the model's vertical S delay under each OBS with the observed S static or Ps delay; stop if it exceeds the data by more than about 0.2 s at most stations. | high |
| EXP-072 | unresolved | The pick set lacked the stations that published studies relied on. | List each reference study's stations; where missing, the sub-region is model-controlled. | high |
| EXP-040 | partly | A model-swap test gave median depths of -1.0, 8.1 and 16.7 km at equal RMS at a sparse site; the lesson was scoped out instead of applied offshore. | Run the swap test wherever no station with an S pick lies within about 1.5 focal depths (CONSTITUTION B5). | high |
| EXP-054 | worked | A depth step at a boundary between model sources, with the same stations on both sides, isolated the model as the cause. | Map depth offsets against the model's provenance map. | high |

## A5. Forward times and grids

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-081 | failed | A ray tracer's 10 km segment floor made times too slow; noted on day one, judged constant per station in a smooth model, absorbed into corrections; found by an independent code two weeks later (AP-04). | Exact 1D and an independent solver on production paths, P and S by distance, at adoption and after every change of model class. | high |
| EXP-084 | failed | Per-station corrections absorbed a code error and were reused across start models (AP-05). | Never fit station constants to a code error; if a correction is unavoidable, store its code and model version and rebuild it when either changes. | high |
| EXP-091 | failed | Resolution tests, ensemble calibration and the null truth used the same ray tracer as the inversion (AP-04). | At least one synthetic test with a different forward solver. | high |
| EXP-128 | worked | An independent eikonal code exposed the ray-tracer error in one night. | Independent forward code on the real geometry before the first run. | high |
| EXP-116 | worked x2 | Negative times next to stations in 101 of 1,392 grids, then in station-corrected grids (AP-12). | Assert times >= 0 and increasing with distance in every grid writer; trace, never clamp. | high |
| EXP-094 | looped x4 | Point sampling of thin slow layers and gradients caused errors four times in different tools (AP-12). | One thin-layer fixture (1-2 km slow layer over a half-space, exact 1D times) for every grid builder at production spacing. | medium |
| EXP-018 | worked | Grids stopped at 80 km and pinned intraslab events. | Grid bottom against the deepest catalog and slab; stop if any event is within 5 km of the bottom. | high |
| EXP-016 | worked | A distance-dependent model-error setting pulled events toward short paths. | Relocate synthetic events with exact times in the production template; stop on any event above the surface or median error over one grid cell. | high |
| EXP-093 | partly | A code silently clipped velocities at hard bounds; seen on day one, understood on day fifteen. | List every hard bound at adoption; count nodes at a bound after each run. | high |
| EXP-283 | looped x4 | Legacy-code fragility: FORMAT truncation, compiler flags that moved hypocentres, implicit integers. | One audit of formats, implicit types, defaults and flags before production. | high |
| EXP-118 | worked | A 1e-6 s perturbation moved 5.7 % of events by more than 1 km. | Rerun with a negligible perturbation at each model change; flag events that move more than 1 km. | high |
| EXP-296 | looped x4 | Forward and grid failures recurred four times because no rule or tool encoded the lesson (AP-12). | Before any run with a new model, grid or build: code against exact 1D or an independent code (median within 0.02 s P, p95 within 0.05 s), vertical times per station column, station elevation against the model surface, no negative node. | medium |

## A6. Absolute location

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-131 | worked | In one model, several locators agreed on depth; the model and corrections set the depth, not the code. | When depths are wrong, compare two codes in the same model first; if they agree, work on the model. | high |
| EXP-065 | partly | The network 1D baseline beat every 3D arm on offshore centroid depth, failed onshore, and agreed with centroids partly by construction (AP-04, AP-16). | A network-1D arm beside every production arm; stop if the product is worse offshore than the baseline by more than its uncertainty. | high |
| EXP-064 | partly | Fixing the oceanic column fixed small near-station events but not the large-event offset; a network 1D did (AP-13). | Score candidates on several independent depth metrics; disagreement means a second cause. | high |
| EXP-015 | worked | The locator read topography by nearest node; above-surface counts depended on the lookup. | Reproduce the locator's own surface lookup; fix the input surface, not the events. | high |
| EXP-146 | failed | A depth pile-up was integer-km grid nodes (AP-07). | Histogram depths finer than the grid spacing; test for spikes on nodes. | high |
| EXP-095 | failed | Misfit could not tell offshore depths 10 km apart, yet models and recipes were chosen by misfit (AP-01). | Never choose a model or depth by misfit alone where stations are farther than about twice the focal depth. | medium |
| EXP-011 | failed | The first 3D location step made most of the offshore deepening; the network-catalog check saw it and it was read as "poorly constrained" (AP-01). | When a relocation makes poorly constrained events deeper than both the input and the network catalog, score that step per region before it feeds anything. | high |
| EXP-062 | worked | Near-only picks put ridge events just below the seafloor, far-only picks about 20 km deep at flat misfit; the long-path model was wrong. | Near-only and far-only depth scans and a mantle-velocity swap for any population with implausible depths. | high |
| EXP-010 | worked | A tile's grid box silently dropped 6.75 % of arrivals (AP-15). | Arrivals in against arrivals used per event; stop above 1 % missing without a reason. | high |
| EXP-017 | worked | Five-pick events were skipped by a six-phase minimum and kept old positions (AP-15). | Match the locator's minimum phases to the associator's, or report the skipped events. | high |

## A7. Station terms

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-024 | looped x4 | The station-term schedule was chosen four times, three on held-out relative fit; most regions drifted 0.2-0.5 km deeper (AP-01, AP-05). | Score every schedule on relative fit and on absolute depth; stop passes when absolute depths drift. | high |
| EXP-025 | unresolved x2 | Terms traded off with depth; the near-surface model fix was deferred twice (AP-05). | Depths with and without terms per region; a difference over the target accuracy means fix the near-surface model. | high |
| EXP-087 | failed x3 | Offshore S residuals and terms grew with distance; diagnosed as a model error, handed to a tomography that could not resolve it, then parked (AP-03). | A residual trend with distance is a model error to trace now; test its depth effect by dropping the trending arrivals. | high |
| EXP-250 | failed | Relative-fit metrics chose recipes and cleared codes; they cancel common-mode errors (AP-01). | Inject the feared error (a common depth shift, a constant time bias) into a copy and confirm the metric sees it. | high |

## A8. Chain-step scorecard and runs from another catalog

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-042 | worked | A per-step scorecard on fixed references, built in 17 minutes, located the deepening at the first 3D location step. | One scorecard; one row per step; stop when a step moves a metric away from the references. | high |
| EXP-061 | failed | Validation compared catalogs with their parents and with onshore-dominated network medians (AP-01). | Offsets per region against the same independent references for every version. | high |
| EXP-050 | superseded | An acceptance table compared versions with each other; a sub-region at 35 km below sea level passed (AP-08). | At least one external reference per region; version tables are diagnostics only. | high |
| EXP-055 | failed | An aggregate pairing of about +1 km hid failing segments of +3.8 to +9.6 km (AP-11). | Stratify by segment and model-provenance boundary; fail any stratum with n >= 20 outside tolerance. | medium |
| EXP-126 | failed | A joint inversion matched its start catalog only because velocities absorbed an origin-time error (AP-05). | Refit origin times in your own model before any run from another catalog; reject Vp above about 7 km/s within 3 km of the seafloor or Vp/Vs below sqrt(2). | high |
| EXP-130 | worked | A two-sided start test exposed a one-sided start bug that had made earlier tests look convergent. | Starts on both sides; check the realised start distribution first. | medium |
| EXP-070 | worked | Beyond about 20 km from a picked OBS, the picks did not fix depth; the start or the model did. | Depth counts as measured only near a picked station or where the start test passes. | high |
| EXP-132 | partly | One-change arms separated several small depth biases that no single model change had shown. | When depths miss references, run each correction alone with bootstrap intervals before combining. | high |
| EXP-060 | partly | Centroid depths carried default depths and agency offsets. | Drop fixed depths, compare agencies, state the filter behind each score. | medium |
| EXP-045 | looped x2 | Reference datums (below sea level or below the seafloor) stayed ambiguous and confounded decisions (AP-16). | Every reference carries its datum and the evidence; unknown blocks the decision. | high |
| EXP-043 | partly | Validation references shared stations or pickers with the catalog (AP-04, AP-16). | Record each reference's stations, picker, model and datum; independent only if model and nearest stations differ. | high |
| EXP-044 | looped x5 | Depth growing with nearest-station distance was seen five times before the cause was traced (AP-06). | Depth trend with nearest-station distance (interval excluding zero): stop, mark the region unvalidated, test the model and terms. | high |
| EXP-046 | looped x4 | Literature flags in several regions were answered with regional patches instead of a shared-cause search (AP-06). | Three or more regions failing one check in one direction: trace shared inputs. | medium |

## A9. Relative relocation

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-013 | superseded x4 | The relative stage looped through four designs before testing whether it adds information (AP-10, AP-17). | Test on synthetic and real clusters whether the differential times improve on the absolute locator; skip the stage if not. | high |
| EXP-114 | failed | A whole-catalog run with catalog differential times added nothing and put 869 events above the surface (AP-17). | Cluster-scale held-out gain first; phase weights checked against measured residual ratios. | high |
| EXP-117 | worked | A code comparison first started each code from positions computed with the held-out stations. | Recompute every start without the held-out stations. | high |
| EXP-110 | worked x2 | No code recovered a synthetic swarm's depth from catalog differential times; one code changed with a 90 m input shift. | Synthetic swarm of known geometry on the real stations; reject codes unstable to sub-100 m shifts. | medium |
| EXP-120 | partly | Crashed members traced to a coordinate NaN; the same diagnosis found self-paired differential times that pulled events 10-31 km. | Diagnose every failed run to its cause and grep sibling code; assert no self-pairs. | medium |
| EXP-022 | unresolved | A stage was switched off for a whole region on one test cluster (AP-09). | A rule from one cluster stays provisional until retested on a second. | high |
| EXP-293 | worked | A code with no topography bound produced impossible locations; a logged bound in the code fixed them. | Find the missing bound, add it in the code with a log line; never move events afterwards. | high |

## A10. Derived columns and flags

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-253 | worked x2 | A catalog kept magnitudes computed on an earlier catalog's hypocentres (AP-12). | The magnitude table records the hypocentre version; stop if it differs. | high |
| EXP-002 | worked | A magnitude station-term solve had stopped unconverged. | Assert convergence of every iterative solve. | high |
| EXP-001 | worked x2 | Amplitudes were measured on hydrophones and on channels without responses. | List channels per station; each has a response; no hydrophone. | high |
| EXP-039 | worked x2 | Blasts and an analog test pulse entered completeness and clustering. | Flag known explosion and quarry types before Mc or clustering. | high |
| EXP-196 | worked | Float formats rounded coordinates and event ids. | Write, read back, compare. | high |
| EXP-254 | worked | A boolean cast turned missing values into True in an acceptance script. | Count NaN before any boolean cast. | high |
| EXP-038 | partly | Quality tiers come from the same model as the depths and cannot flag model bias (AP-01). | Add a model-independent test (near-station S-P, jackknife, alternative model) before calling a depth reliable. | high |
| EXP-063 | partly | A station jackknife found depths that rest on one station (15 % at one ridge) but not the shared offset. | Rerun each event without the nearest station; unstable beyond about 2 km. | medium |
| EXP-012 | worked | Keep every event; tier and flag rather than drop. | Flags never move or drop events. | high |

## A11. Bundle and hand-off

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-292 | worked | Pinned inputs and md5s let versions be rebuilt byte for byte. | md5 of all inputs; rebuild once; stop if it differs. | high |
| EXP-195 | worked | A lineage table with counts after each filter explained later differences. | Append inputs, filters and counts per version. | high |
| EXP-209 | partly | Pick sets and catalogs had near-identical version labels. | Check that a new label is not used by another product type. | high |
| EXP-256 | worked | Upstream fixes left downstream products stale until the PI noticed. | Dependency list; mark dependants stale when an input changes. | high |
| EXP-041 | failed | Acceptance used internal checks and near-station sites only; the catalog sat far too deep offshore where no gate looked (AP-02, AP-08). | No registration until acceptance includes centroid offsets and published-bound checks for every region with seismicity. | high |
| EXP-244 | failed | Builders declared their pieces ready; verifiers disagreed in 7 of 10. | Readiness is set by an independent verifier. | medium |
| EXP-238 | worked | Refutations came only from skeptics that ran a new test, not from recomputation alone. | The verifier runs at least one new discriminating test. | medium |

## Loop-breaker signals

| id | outcome | what happened | check that catches it | conf. |
|---|---|---|---|---|
| EXP-047 | looped x9 | The PI doubted the offshore depths about nine times; about six came before the root-cause step (AP-19). | Count PI doubts per quantity; at the second, stop building and compare with published studies. | medium |
| EXP-098 | superseded | Decision chains were amended again and again, each aimed at a symptom. | Before a third amendment, write and test the shared-cause hypothesis. | high |
| EXP-066 | failed x2 | No 3D column variant beat the baseline on centroids in two scoring stages; all missed by a similar amount (AP-04, AP-11). | Several variants missing one reference by a similar amount: look for a shared error. | high |
| EXP-129 | failed | Agreement between arms that shared one ray tracer was read as confirmation; findings reversed after the fix (AP-04). | Arms that share code, model, start or corrections are one result. | high |
| EXP-052 | looped x6 | A sub-km target at one site was chased through six catalogs while other regions were off by more than 10 km (AP-11). | Rank problems by size times events affected. | high |
| EXP-113 | partly | A shallow Vp/Vs rule chosen to meet one site's target worsened another (AP-11). | Score every patch on all references at once; derive patches from published columns. | high |
| EXP-211 | partly | Events above the surface were a hard gate; events tens of km below the brittle limit had none (AP-07). | Two-sided bounds per tectonic unit; beyond either is a computation error. | high |
| EXP-267 | superseded | A single depth root cause was declared before a fix-and-score test (AP-13). | A cause stays a candidate until a fix moves the target metric by the predicted amount. | high |
| EXP-073 | unresolved | After a bug fix, codes that never used the buggy part still showed the symptom. | List results the bug cannot have touched and check them before calling it the cause. | high |
| EXP-233 | partly | About 92 % of the PI's multiple-choice answers took the recommended option (AP-19). | State the external evidence behind every recommendation and what would make it wrong. | medium |
